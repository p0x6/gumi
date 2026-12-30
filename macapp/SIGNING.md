# Signing

## What works with no Apple Developer account

- `build.sh` signs the app **ad hoc** (`codesign --sign -`). An ad-hoc-signed app that was
  built on a Mac runs on that Mac with no warning.
- **Build on each Mac.** A built `Swarm.app` copied to another Mac (AirDrop, a zip, a download)
  is marked as quarantined and Gatekeeper refuses it or warns. Either build there, or remove
  the mark on the receiving Mac:

      xattr -dr com.apple.quarantine /path/to/Swarm.app

  (A copy over a USB stick or `scp` is usually not marked. On a company Mac, device management
  may block unsigned apps whatever you do.)
- Start at Login may or may not be accepted for an ad-hoc app (see `NOTES.md` B3). An ad-hoc
  signature changes on every build, so after rebuilding switch Start at Login off and on.
- The Wi-Fi helper is installed with the administrator password prompt, as in
  `guard/README.md`.

## What an Apple Developer ID buys (99 USD a year, Apple Developer Program)

- **No Gatekeeper warning for other people**: the app is signed with a "Developer ID
  Application" certificate and **notarised** by Apple, so it opens on any Mac.
- **A stable identity**: start-at-login and any privacy permissions survive updates.
- **`SMAppService.daemon` for the Wi-Fi helper**: the helper's LaunchDaemon plist ships inside
  the app (`Contents/Library/LaunchDaemons/`), macOS shows it under System Settings > General >
  Login Items with the developer's name, the owner approves it once, and removing the app
  removes it. No password prompt and no `osascript`. This needs a Developer ID signature; it
  cannot be done ad hoc. It also needs the helper as a signed program inside the bundle
  rather than a Python script run by `/usr/bin/python3`.

## Commands (replace the words in capitals)

    # 1. Build
    ./macapp/build.sh

    # 2. Sign with the hardened runtime. No sandbox entitlement: the app is not sandboxed.
    codesign --force --options runtime --timestamp \
      --entitlements macapp/Resources/Swarm.entitlements \
      --sign "Developer ID Application: YOUR NAME (TEAMID)" \
      macapp/build/Swarm.app
    codesign --verify --deep --strict --verbose=2 macapp/build/Swarm.app

    # 3. Store notarisation credentials once (an app-specific password from appleid.apple.com)
    xcrun notarytool store-credentials swarm-notary \
      --apple-id "YOU@EXAMPLE.COM" --team-id "TEAMID" --password "APP-SPECIFIC-PASSWORD"

    # 4. Zip, notarise, staple
    ditto -c -k --keepParent macapp/build/Swarm.app macapp/build/Swarm.zip
    xcrun notarytool submit macapp/build/Swarm.zip --keychain-profile swarm-notary --wait
    xcrun stapler staple macapp/build/Swarm.app
    spctl --assess --type execute --verbose macapp/build/Swarm.app     # expect: accepted, Notarized Developer ID

    # 5. Zip again for sending (the stapled app)
    ditto -c -k --keepParent macapp/build/Swarm.app macapp/build/Swarm.zip

To list the signing identities on a Mac: `security find-identity -v -p codesigning`.
If notarisation fails: `xcrun notarytool log SUBMISSION-ID --keychain-profile swarm-notary`.

Before signing for other people, change `CFBundleIdentifier` in `Resources/Info.plist` from
`local.swarm.app` to an identifier you own, and remove the `SwarmProjectFolder` key that
`build.sh` writes (it is a path on the build Mac; the app then asks for the folder, or the
folder has to be shipped another way).

## Not done here

A distributed app would have to carry the Python service and its environment inside the
bundle, or download them. This version expects the swarm folder next to it, which is right for
a developer build and wrong for a product.
