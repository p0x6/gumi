#!/bin/bash
# Builds macapp/build/Gumi.app without opening Xcode.
#   ./macapp/build.sh            (from the gumi folder, or from anywhere)
# Needs the Swift compiler and the macOS SDK that come with Xcode (or the command line tools).
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(cd "$HERE/.." && pwd)"
APP="$HERE/build/Gumi.app"

say() { printf '%s\n' "$*"; }
die() { printf '\nbuild.sh: %s\n' "$*" >&2; exit 1; }

[[ "$(uname -s)" == "Darwin" ]] || die "this builds a macOS app, so it has to run on a Mac."
DEV_DIR="$(xcode-select -p 2>/dev/null)" || die "no developer tools are selected. Install Xcode, open it once, then run:
    sudo xcode-select -s /Applications/Xcode.app/Contents/Developer"
command -v swift >/dev/null 2>&1 || die "the 'swift' command was not found. Install Xcode (or run: xcode-select --install)."
SDK="$(xcrun --sdk macosx --show-sdk-path 2>/dev/null)" || die "the macOS SDK was not found (developer folder: $DEV_DIR).
If Xcode was just installed or updated, open it once and accept the licence, or run:
    sudo xcodebuild -license accept"
[[ -d "$SDK" ]] || die "the macOS SDK folder does not exist: $SDK"
[[ -f "$PROJECT/scripts/dev" ]] || say "Note: $PROJECT does not contain 'scripts/dev'; the app will ask for the Gumi folder."

say "Swift:  $(swift --version 2>&1 | head -n 1)"
say "SDK:    $SDK"
say "Folder: $PROJECT"
mkdir -p "$HERE/build"
LOG="$HERE/build/build-log.txt"
# A .build folder copied from another Mac or another path confuses the compiler: start clean.
if [[ -d "$HERE/.build" && "$(cat "$HERE/.build/.built-at" 2>/dev/null)" != "$HERE" ]]; then
  say "Removing a build cache made somewhere else"
  rm -rf "$HERE/.build"
fi
say "Compiling (the first time takes a minute or two)..."
if ! swift build -c release --package-path "$HERE" 2>&1 | tee "$LOG"; then
  die "the compile failed. The full output is in $LOG (send that file back)."
fi
printf '%s' "$HERE" > "$HERE/.build/.built-at"
BIN_DIR="$(swift build -c release --package-path "$HERE" --show-bin-path)"
[[ -x "$BIN_DIR/Gumi" ]] || die "the compiler finished but $BIN_DIR/Gumi is missing."

say "Assembling $APP"
rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN_DIR/Gumi" "$APP/Contents/MacOS/Gumi"
cp "$HERE/Resources/Info.plist" "$APP/Contents/Info.plist"
printf 'APPL????' > "$APP/Contents/PkgInfo"
# So the app finds the Gumi folder without asking (the app reads this key).
plutil -replace GumiProjectFolder -string "$PROJECT" "$APP/Contents/Info.plist"
plutil -lint "$APP/Contents/Info.plist" >/dev/null || die "the Info.plist is not valid."

# Icon: optional. Any failure here only means the app has the generic icon.
make_icon() {
  local work="$HERE/build/icon" iconset
  iconset="$work/AppIcon.iconset"
  rm -rf "$work"; mkdir -p "$iconset"
  swiftc -swift-version 5 -O "$HERE/Tools/make-icon.swift" -o "$work/make-icon" >/dev/null 2>&1 || return 1
  "$work/make-icon" "$work/icon-1024.png" >/dev/null || return 1
  local s d
  for s in 16 32 128 256 512; do
    d=$((s * 2))
    sips -z "$s" "$s" "$work/icon-1024.png" --out "$iconset/icon_${s}x${s}.png" >/dev/null || return 1
    sips -z "$d" "$d" "$work/icon-1024.png" --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null || return 1
  done
  iconutil -c icns "$iconset" -o "$APP/Contents/Resources/AppIcon.icns" || return 1
  plutil -replace CFBundleIconFile -string AppIcon "$APP/Contents/Info.plist"
  rm -rf "$work"
}
if make_icon; then say "Icon:   made"; else say "Icon:   skipped (not needed)"; rm -rf "$HERE/build/icon"; fi

# Ad-hoc signature: enough to run on the Mac that built it. See SIGNING.md for more.
codesign --force --deep --sign - "$APP" || die "codesign failed."
codesign --verify --deep --strict "$APP" || die "the signature did not verify."

say
say "Built:  $APP"
say "Open it with:"
say "    open \"$APP\""
say "A small icon appears at the right of the menu bar. To stop it, choose Quit Gumi from that menu."
