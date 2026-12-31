#!/bin/bash
# Install / remove the hardened gumi worker as a dedicated, non-login service account (_gumi).
#
#   attest/install_worker.sh install
#   attest/install_worker.sh uninstall
#
# UNTESTED ON A MAC: written on Linux, never run. The commands follow the same pattern as
# guard/README.md's AWDL helper install (sudo install + launchctl bootstrap). Read it before you
# run it; it creates a user account and a LaunchDaemon that runs the node as that account.
#
# WHY: a worker run by a dedicated non-login user cannot have its memory read, or a debugger
# attached, by an ORDINARY (non-admin) user of the Mac — macOS denies task-for-pid across users,
# and a Hardened-Runtime binary without get-task-allow denies it even for the same user.
#
# WHAT IT DOES NOT DO: it does not stop root or an administrator. An admin can su to _gumi, edit
# the plist, or use SIP exceptions. This is for MANAGED Macs where users are not admins. On such a
# fleet, deploy this from the MDM as a root script/package instead of running it by hand.
#
# Design choice: the node runs under _gumi, so this Mac serves even with no one logged in. The
# console user interacts with it only through the local control API / app (loopback), never by
# sharing the worker's process. If you would rather the app launch the worker in the user session,
# do not use this; this is the stricter, fleet-oriented option.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
GUMI_DIR="$(cd "$HERE/.." && pwd)"             # the folder that contains ./gumi
PLIST_SRC="$HERE/macos/com.gumi.worker.plist"
PLIST_DST="/Library/LaunchDaemons/com.gumi.worker.plist"
ACCOUNT="_gumi"
HOME_DIR="/var/db/gumi"

die() { printf '\ninstall_worker.sh: %s\n' "$*" >&2; exit 1; }
need_mac() { [[ "$(uname -s)" == "Darwin" ]] || die "this configures a macOS service; run it on a Mac."; }
need_root() { [[ "$(id -u)" == "0" ]] || die "run with sudo: sudo $0 $*"; }

# Pick an unused UID/GID in the system range (< 500) for a hidden service account.
pick_id() {
  local id=449
  while dscl . -list /Users UniqueID 2>/dev/null | awk '{print $2}' | grep -qx "$id"; do id=$((id-1)); done
  echo "$id"
}

install_account() {
  if dscl . -read "/Users/$ACCOUNT" >/dev/null 2>&1; then
    echo "Service account $ACCOUNT already exists."
    return
  fi
  local uid; uid="$(pick_id)"
  echo "Creating hidden service account $ACCOUNT (uid $uid)..."
  dscl . -create "/Groups/$ACCOUNT"
  dscl . -create "/Groups/$ACCOUNT" PrimaryGroupID "$uid"
  dscl . -create "/Users/$ACCOUNT"
  dscl . -create "/Users/$ACCOUNT" UniqueID "$uid"
  dscl . -create "/Users/$ACCOUNT" PrimaryGroupID "$uid"
  dscl . -create "/Users/$ACCOUNT" UserShell /usr/bin/false      # no login shell
  dscl . -create "/Users/$ACCOUNT" NFSHomeDirectory "$HOME_DIR"
  dscl . -create "/Users/$ACCOUNT" RealName "Gumi Worker Service"
  dscl . -create "/Users/$ACCOUNT" IsHidden 1                    # not shown on the login screen
  # No password is set, so the account cannot be logged into interactively.
  mkdir -p "$HOME_DIR"
  chown "$ACCOUNT:$ACCOUNT" "$HOME_DIR"
  chmod 700 "$HOME_DIR"
}

install_daemon() {
  [[ -f "$PLIST_SRC" ]] || die "cannot find $PLIST_SRC"
  echo "Installing the LaunchDaemon..."
  # Fill in the gumi folder path, keeping the file root-owned.
  sed "s#__GUMI_DIR__#$GUMI_DIR#g" "$PLIST_SRC" > "$PLIST_DST"
  chown root:wheel "$PLIST_DST"
  chmod 644 "$PLIST_DST"
  # The service account must be able to read the gumi folder and write its own home/logs.
  touch /var/log/gumi-worker.log /var/log/gumi-worker.err.log
  chown "$ACCOUNT:$ACCOUNT" /var/log/gumi-worker.log /var/log/gumi-worker.err.log
  launchctl bootstrap system "$PLIST_DST"
  echo "Bootstrapped. Status: sudo launchctl print system/com.gumi.worker | head"
}

do_install() {
  need_mac; need_root install
  echo "Gumi folder: $GUMI_DIR"
  echo "NOTE: this does NOT protect against an administrator or root on this Mac. It is meant for"
  echo "managed Macs whose users are not administrators. (Ctrl-C within 5 s to abort.)"
  sleep 5
  install_account
  install_daemon
  echo "Done. The worker runs as $ACCOUNT. Before it can serve, this Mac must have joined a network"
  echo "and have the model files (./gumi join ... ; ./gumi get-model), with GUMI_HOME=$HOME_DIR"
  echo "readable/writable by $ACCOUNT. See attest/README.md."
}

do_uninstall() {
  need_mac; need_root uninstall
  echo "Removing the LaunchDaemon..."
  launchctl bootout system/com.gumi.worker 2>/dev/null || true
  rm -f "$PLIST_DST"
  echo "The service account $ACCOUNT and $HOME_DIR are left in place (data/identity live there)."
  echo "To remove them too:"
  echo "    sudo dscl . -delete /Users/$ACCOUNT"
  echo "    sudo dscl . -delete /Groups/$ACCOUNT"
  echo "    sudo rm -rf $HOME_DIR /var/log/gumi-worker.log /var/log/gumi-worker.err.log"
}

case "${1:-}" in
  install)   do_install ;;
  uninstall) do_uninstall ;;
  *) die "usage: $0 {install | uninstall}" ;;
esac
