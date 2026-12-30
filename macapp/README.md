# Swarm for Mac (the menu bar app)

A small native app that is the front door for Swarm on a Mac. It starts and stops the Swarm
service, shows its state in the menu bar, shows the dashboard in a window, can start at login,
and installs the Wi-Fi helper. All the real work is done by the Python service in the folder
above this one; the app only launches it and talks to it on `127.0.0.1`.

**Status: written on Linux and never compiled.** Expect a compile error or two on the first
build. `NOTES.md` lists the likely ones with their fixes, and what to send back.

## Build and run without opening Xcode

Copy the whole `swarm` folder to the Mac, then in Terminal:

    cd ~/Downloads/swarm            # wherever the swarm folder is
    ./setup.sh                      # once, if not done yet (the app can also run it for you)
    ./macapp/build.sh
    open macapp/build/Swarm.app

`build.sh` compiles with `swift build -c release`, assembles `macapp/build/Swarm.app`, records
the swarm folder inside the app so it does not have to ask, makes an icon, and signs the app
ad hoc so it runs on this Mac. It needs Xcode (or the command line tools) and says so plainly
if they are missing. Build on each Mac; do not copy the built app between Macs (see `SIGNING.md`).

If the build fails, send back `macapp/build/build-log.txt`.

Optional: drag `macapp/build/Swarm.app` into Applications (start at login works best from
there). The app remembers the swarm folder, so it still finds it. If you later move the
swarm folder, choose **Choose Project Folder…** from the menu.

## Build and run in Xcode

1. In Xcode: File > Open…, choose `macapp/Package.swift` (or `open macapp/Package.swift`).
2. Pick the scheme **Swarm** and the destination **My Mac**, then Run (Cmd-R).

Run this way, the app is a bare program without a bundle or an `Info.plist`. What differs:

- It still shows only a menu bar icon (set in code), and finds the swarm folder by walking up
  from where Xcode built it only if that is inside the swarm folder; otherwise it asks once.
- **Start at Login** is disabled (macOS needs a real `.app` for that).
- There is no App Transport Security entry. Loading `http://127.0.0.1` normally still works;
  if the window stays blank in an Xcode run, use `build.sh` instead (see `NOTES.md` B4).
- Xcode stops the app with a kill, not a quit. The service notices its parent has gone and
  exits by itself; check with `pgrep -fl app-serve`.

For everyday use, build with `build.sh`.

## What it does

- **Menu bar icon** that changes with the state. The menu shows the state in words, the
  network, up to three warnings, Open Swarm…, Pause / Resume, Copy Local API Address (when the
  service reports one), Start at Login, Install or Uninstall Wi-Fi Helper…, Show Logs,
  Choose Project Folder…, Quit Swarm.
- **Window** with the dashboard. While a window is open the app has a Dock icon and behaves
  like any app; when the last one closes it is menu bar only again.
- **First launch**: finds the swarm folder (saved choice, the folder it was built from, the
  folders above the app, `~/Downloads/swarm`, `~/swarm`), otherwise asks for it. If
  `./setup.sh` has not been run it offers to run it and shows the output.
- **Quit Swarm** stops the service and waits for it (at most about ten seconds). Nothing is
  left running.
- **If the service stops by itself** the icon becomes a warning triangle and the app tries
  again after 2, 5 and 15 seconds, then waits for you (Try Again).

The service's output goes to `~/Library/Logs/Swarm/service.log` (about the last 1 MB is kept;
**Show Logs** opens it). The app writes nothing else, sends no analytics, and talks only to
`127.0.0.1`.

The app is **not sandboxed**: it has to run the scripts in the swarm folder and read `~/.swarm`.

## Hidden switch

    defaults write local.swarm.app SwarmDebug -bool YES     # full right-click menu and web inspector
    defaults delete local.swarm.app SwarmDebug

## Files

| File | What |
|---|---|
| `Package.swift` | Swift package, one program called Swarm, macOS 13 or later, Swift 5 mode |
| `build.sh` | builds `build/Swarm.app` |
| `Resources/Info.plist` | the app's Info.plist (`build.sh` adds the folder path and the icon) |
| `Resources/Swarm.entitlements` | empty on purpose (not sandboxed); only for Developer ID signing |
| `Tools/make-icon.swift` | draws the icon during the build |
| `Sources/Swarm/main.swift` | start-up |
| `Sources/Swarm/AppDelegate.swift` | wiring, main menu, start at login, quit |
| `Sources/Swarm/ServiceAPI.swift` | **the whole contract with the service**: launch command, `control.json`, URLs, header, JSON keys |
| `Sources/Swarm/ServiceController.swift` | child process, attach, polling, retries, stop |
| `Sources/Swarm/StatusMenuController.swift` | menu bar icon and menu |
| `Sources/Swarm/DashboardWindowController.swift` | window, web view, placeholder |
| `Sources/Swarm/FolderLocator.swift` | finding the swarm folder; start-at-login wrapper |
| `Sources/Swarm/LoginItemBridge.swift` | the only file that uses ServiceManagement |
| `Sources/Swarm/SetupWindowController.swift` | runs `setup.sh` and shows its output |
| `Sources/Swarm/HelperInstaller.swift` | installs / removes the Wi-Fi (AWDL) helper as in `guard/README.md` |
| `Sources/Swarm/Support.swift` | main-thread helpers, log file, small UI helpers |
| `NOTES.md` | uncertain APIs and their fixes, test checklist, what to send back |
| `SIGNING.md` | what a Developer ID adds, and the commands |
