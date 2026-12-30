# Notes for the first build

**This code was written on Linux and has never been compiled or run.** No Swift compiler was
available, so not even a syntax check was done (only bracket balance and "every selector has
an `@objc` method" were checked by script). Treat the first build as a review. The list below
is ordered by how likely each item is to be the error you see.

The package uses tools version 5.9, so every compiler builds it in **Swift 5 language mode**
(concurrency problems are warnings, not errors). Warnings are expected and can be ignored;
only errors need fixing.

## A. Things that may not compile, with the fix

**A1. `onMain` / `onMainAfter` (Support.swift).** Every hop to the main thread goes through
these two functions, which use `Task { @MainActor in ... }`. If the compiler complains inside
them, replace their bodies with

    DispatchQueue.main.async { MainActor.assumeIsolated { block() } }                        // onMain
    DispatchQueue.main.asyncAfter(deadline: .now() + seconds) { MainActor.assumeIsolated { block() } }   // onMainAfter

If it complains at a *call site* ("call to main actor-isolated ... in a synchronous
nonisolated context", "capture of non-sendable ..."), send the message back; the usual fix is
removing `@Sendable` from the parameter type of the function being called.

**A2. `main.swift`: `let swarmDelegate: AppDelegate = AppDelegate()`.** If it says the
initialiser is main-actor-isolated and cannot be called here: delete `main.swift`, and in
`AppDelegate.swift` put `@main` on the line above `@MainActor`, and add inside the class:

    static func main() {
        signal(SIGPIPE, SIG_IGN)
        let app = NSApplication.shared
        let delegate = AppDelegate()
        app.delegate = delegate
        app.run()
    }

**A3. Stored properties with default values in `@MainActor` classes** (for example
`private let service: ServiceController = ServiceController()` in AppDelegate, `NSMenu()`,
`NSProgressIndicator()`, `NSTextField(wrappingLabelWithString:)`). If one is rejected as
"main actor-isolated initializer in a nonisolated context", make the property
`private lazy var x: T = T()`.

**A4. `webView(_:decidePolicyFor:decisionHandler:)` (DashboardWindowController.swift).**
Newer SDKs declare the handler as `@escaping @MainActor @Sendable (WKNavigationActionPolicy) -> Void`.
The plain form used here normally gives at most a warning. If it is an error, or if links
are *not* being restricted (the method is silently not called), change the parameter type to
exactly that.

**A5. `DashboardWebView.willOpenMenu(_:with:)`.** This is an `NSView` method, overridden to
trim the right-click menu. If the override is rejected, delete the whole method (the menu
then shows Reload etc.; harmless). The identifiers it keeps (`WKMenuItemIdentifierCopy`, ...)
are WebKit's internal names: if the right-click menu is empty where Copy should be, that
list is what needs adjusting (run with `SwarmDebug` to see the full menu).

**A6. `web.isInspectable = true`** (macOS 13.3+, inside `if #available`). If unknown to the
SDK, delete those three lines. `configuration.preferences.setValue(true, forKey: "developerExtrasEnabled")`
is a private key that has worked for years; delete if it throws at run time with SwarmDebug set.

**A7. `SMAppService` (LoginItemBridge.swift, the only file that imports ServiceManagement).**
Used: `SMAppService.mainApp.status == SMAppService.Status.enabled`, `.register()`,
`.unregister()` (both `throws`). If the enum spelling is wrong, try `.status == .enabled`.

**A8. `FileHandle` calls (Support.swift):** `try h.seekToEnd()`, `try h.write(contentsOf:)`,
`try h.close()` (macOS 10.15.4+). Fallbacks: `h.seekToEndOfFile()`, `h.write(data)`,
`h.closeFile()` (no `try`).

**A9. `NSRunningApplication.activate(options: [])`** (AppDelegate). Deprecated on macOS 14
(warning). If it is an error on a new SDK, use `other.activate()`.

**A10. `NSApp.activate(ignoringOtherApps: true)`** (Support.swift, FolderLocator.swift,
AppDelegate.swift). Deprecated on macOS 14 (warning). Do not replace it with `NSApp.activate()`
unless forced to: the old call is the one that reliably brings a menu-bar-only app forward.

**A11. SF Symbol names** (StatusMenuController.swift). Each state tries a list and falls back
to a name that exists since macOS 11 (`circle`, `circle.fill`, `ellipsis.circle`,
`pause.circle`, `exclamationmark.triangle`), then to the text "Swarm". Unsure names that are
only *first choices*: `circle.hexagongrid.fill`, `circle.hexagongrid`, `circle.dashed`. A wrong
name cannot break the build, only select the fallback.

**A12. `NSTextView.scrollableTextView()`** (Support.swift): class method returning an
`NSScrollView` whose `documentView` is the text view (macOS 10.14+).

**A13. `Tools/make-icon.swift`** is compiled separately by `build.sh`; if it fails the build
continues without an icon ("Icon: skipped"). To see why: `swiftc macapp/Tools/make-icon.swift -o /tmp/mi`.

**A14. `build.sh`:** `swift build --show-bin-path`, `plutil -replace KEY -string VALUE FILE`,
`sips -z H W in --out out`, `iconutil -c icns DIR -o FILE`, `codesign --force --deep --sign -`
are written from memory. Any failure prints which step.

## B. Things that compile but may behave differently than intended

**B1. Quit sequence.** Quit returns "terminate later", closes the service's stdin, sends
SIGTERM after 3 s and SIGKILL after 8 s, and exits when the child has gone (hard limit 11 s).
The delays use `Task.sleep` because ordinary timers do not fire while an app is terminating.
If Quit hangs: `pgrep -fl app-serve`, and send the log.

**B2. Attached service.** If `~/.swarm/control.json` names a live process that answers, the
app attaches instead of starting its own (for example `./swarm up` in Terminal). **Quit Swarm
then stops that service too** (SIGTERM, SIGKILL after 8 s), because the rule is that Quit
leaves nothing running. "Quit and keep serving" is not implemented: the service exits when
its parent goes away, by design.

**B3. Start at Login with an ad-hoc signature.** `SMAppService.mainApp.register()` may fail
or need approval in System Settings > General > Login Items for an unsigned build, and the
registration is tied to the app's path and signature (rebuild or move = toggle off and on).
The menu shows the error text macOS gives. The app and the service's `start_at_login`
setting follow each other: a change in the dashboard is applied to macOS within 2 s; a
change in the menu or in System Settings is written to the service (the latter within ~30 s).

**B4. App Transport Security.** The built app has `NSAllowsLocalNetworking`. A bare run
(Xcode / `swift run`) has no Info.plist; plain HTTP to the IP address 127.0.0.1 is normally
exempt anyway. If the window stays on "Starting…" forever while the menu shows a normal
state, this is the cause: use the built app.

**B5. Menu while open.** The menu is rebuilt each time it opens and does not change while
it is open. The icon updates every 2 s.

**B6. Wi-Fi helper install.** Runs, as one `do shell script ... with administrator privileges`:
`mkdir -p /usr/local/libexec`, `launchctl bootout system/com.swarm.awdl-helper` (ignored if
not loaded), then the three commands from `guard/README.md` unchanged. The first two are
additions: `/usr/local/libexec` does not exist on a fresh Apple Silicon Mac and `install`
does not create it; and a second install would otherwise fail at `bootstrap`. Uninstall is
the documented `bootout` and `rm` (with `-f`). **Install Wi-Fi Helper…** appears only when the
service reports `awdl_helper: "missing"` (it reports that only while its node is running);
**Uninstall Wi-Fi Helper…** appears whenever `/Library/LaunchDaemons/com.swarm.awdl-helper.plist`
exists. The helper itself has never run on a Mac (see `guard/README.md`); the plist uses
`/usr/bin/python3`, present with Xcode installed. The helper script is copied from the swarm
folder, which you can write to, into a root-owned place: install only from a folder you trust.
A signed release should use `SMAppService.daemon` instead (see `SIGNING.md`).

**B7. The CONTROL line and the log.** The service's stdout and stderr go to
`~/Library/Logs/Swarm/service.log`, except that the `CONTROL {...}` line is written as
`CONTROL port N` so the token is not stored in a log. The file rotates at 512 KB to
`service.previous.log` (so about the last 1 MB is kept).

**B8. Setup from the app.** `setup.sh` is run with no terminal, so its "download uv?" question
is answered from the checkbox in the setup window (off by default; on = it downloads and runs
the installer from astral.sh, exactly as `setup.sh` would after a "y").

**B9. Dock icon.** The app switches to a normal app (Dock icon, menu bar) while one of its
windows is open and back to menu-bar-only about 0.2 s after the last one closes. Alerts do
not count as windows.

**B10. Size.** About 2,200 lines of Swift, above the 1,500 aimed for: explicit types on
everything and one statement per line were preferred over brevity.

**B11. Result alert after the helper install.** It is shown from a main-thread callback; while
it is on screen the status polling waits. Harmless; it resumes when the alert is dismissed.

## C. Contract with the service: what was assumed

Checked against `node/CONTROL_API.md` and `node/swarmnode/control.py` as they stood when this
was finished; nothing in them contradicts the app. Everything the app assumes is in
`Sources/Swarm/ServiceAPI.swift`.

- Launch `./swarm app-serve --foreground`, stdin a pipe that stays open. (The launcher
  `exec`s Python, so the child's pid is the service's pid.)
- Ready when stdout has `CONTROL {"port":N,"token":"..."}`; fallback: a `control.json` newer
  than the launch whose pid is alive (checked every second; gives up after 2 minutes).
- Status keys used: `state`, `state_detail`, `me.layers`, `me.awdl_helper`, `network.name`,
  `network.members`, `network.online` (number or list), `last_answer.tokens_per_s`,
  `warnings[].text`, `settings.start_at_login`, and `api.openai_url` for Copy Local API
  Address (null on a Mac that has not heard from the coordinator: the item is then hidden).
- `start_at_login` is read from the status's embedded `settings`; only if that is absent does
  the app call `GET /api/settings` (accepting `{"settings": {...}}` or a flat object).
  It is written with `POST /api/settings {"start_at_login": bool}` (one key).
- Menu extras not in the brief: **Start Serving** (`POST /api/start`) when the state is
  `stopped`; the `state_detail` sentence as a second line for `error`, `ineligible`,
  `not_set_up`, `waiting_for_peers`, `stopped`. `POST /api/stop` is not used by the app.
- A second control process for the same `SWARM_HOME` exits with status 5. The app attaches
  first, so it should not meet this; if it does, it shows as a failed start with that message
  in the log lines.
- `GET /api/events` is not used; the app polls `/api/status` every 2 s and once on wake.

## D. Test checklist

Before each: `pgrep -fl app-serve` prints nothing; the app is not running.

1. **No folder.** `defaults delete local.swarm.app SwarmProjectFolder`, copy `Swarm.app` alone
   to the Desktop (away from the swarm folder; temporarily rename `~/Downloads/swarm` and
   `~/swarm` if they exist), open it. Note: `build.sh` records the folder in the app, so for
   this test also run `plutil -remove SwarmProjectFolder ~/Desktop/Swarm.app/Contents/Info.plist && codesign --force --deep --sign - ~/Desktop/Swarm.app`.
   Expect: an open panel "Choose the Swarm folder". Cancel: menu says "Swarm folder not chosen".
   Choosing a wrong folder: an alert, and it asks again.
2. **Folder but no setup.** Rename `.venv` to `.venv-off`, open the app. Expect: the Swarm Setup
   window; Run Setup streams output; on success the dashboard opens. (Or rename back and quit.)
3. **Normal start.** Open the app. Icon appears; menu first line goes Starting… then a state.
   `pgrep -fl app-serve` shows one process. `ls -l ~/Library/Logs/Swarm/`.
4. **Window.** Open Swarm…: dashboard appears, Dock icon appears. Close it: Dock icon goes.
   Open again: same size and position.
5. **Copy and paste in the web view**: Cmd-A, Cmd-C, Cmd-V, Cmd-X in a text field of the
   dashboard; right-click shows only Cut/Copy/Paste-type items.
6. **Links.** An external link in the dashboard (if any) opens in the browser, not in the window.
7. **Pause / Resume** from the menu; the first line and the icon follow within ~2 s.
8. **Quit.** Quit Swarm, then `pgrep -fl app-serve` prints nothing within ~10 s. Repeat with
   the window open and Cmd-Q.
9. **Crash recovery.** `pkill -f app-serve`. Icon becomes a triangle, then it restarts after
   2 s. Kill it four times quickly: after the third retry it stops and the menu offers Try Again;
   the window shows the last log lines and a Try Again button.
10. **Attach.** With the app running, run a second copy: `macapp/build/Swarm.app/Contents/MacOS/Swarm`
    from Terminal should just bring the first to the front and exit. Then quit the app, run
    `./swarm app-serve` in Terminal (without `--foreground`), open the app: `pgrep -fl app-serve`
    still shows one process, and the dashboard works. Quit Swarm stops that Terminal one too (B2).
11. **Start at Login.** Tick it; check System Settings > General > Login Items; log out and in.
    Untick; it disappears. Toggle it in the dashboard's settings and check the menu follows.
12. **Wi-Fi helper.** When the menu shows Install Wi-Fi Helper…: read the explanation, Install,
    enter the password. Then `sudo launchctl print system/com.swarm.awdl-helper | head` and
    `ls -l /usr/local/libexec/swarm-awdl-helper /var/run/swarm-awdl-helper.sock`. Cancel at the
    password prompt: nothing happens, no error. Uninstall Wi-Fi Helper…: both files gone.
13. **Sleep / wake.** Sleep the Mac for a minute, wake: menu is correct within a few seconds.
14. **Show Logs** reveals `service.log` in Finder. **Choose Project Folder…** restarts the
    service from the chosen folder.
15. **Dark mode**: switch appearance; icon and placeholder follow.

## E. What to send back when something is wrong

- Build failure: `macapp/build/build-log.txt` (whole file), plus `swift --version` and `sw_vers`.
- Run-time problem:

      log show --last 5m --predicate 'process == "Swarm"' > ~/Desktop/swarm-app-log.txt
      cp ~/Library/Logs/Swarm/service.log ~/Desktop/
      pgrep -fl "app-serve" > ~/Desktop/swarm-processes.txt
      ls -l ~/.swarm/control.json >> ~/Desktop/swarm-processes.txt 2>&1

  Do **not** send `~/.swarm/control.json` itself: it holds the access token.
- A crash: the newest `Swarm-*.ips` in `~/Library/Logs/DiagnosticReports/`.
- To see the app's own complaints live, run it from Terminal:
  `macapp/build/Swarm.app/Contents/MacOS/Swarm` (AppKit and WebKit print there).
- Which step of section D failed and what you saw instead.
