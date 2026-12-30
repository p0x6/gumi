import Cocoa

@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    private let service: ServiceController = ServiceController()
    private let helper: HelperInstaller = HelperInstaller()
    private var statusMenu: StatusMenuController?
    private var dashboard: DashboardWindowController?
    private var setupWindow: SetupWindowController?
    private var quitting: Bool = false
    private var lastServiceLoginValue: Bool?
    private var loginSyncHoldUntil: Date = Date.distantPast
    private var loginSyncCount: Int = 0

    // MARK: - Launch

    func applicationDidFinishLaunching(_ notification: Notification) {
        // Menu bar only until a window opens. (The built app also has LSUIElement in its
        // Info.plist; a bare development run has no Info.plist, so it is set here too.)
        NSApp.setActivationPolicy(.accessory)

        if anotherCopyIsRunning() {
            NSApp.terminate(nil)
            return
        }

        NSApp.mainMenu = MainMenu.build()
        statusMenu = StatusMenuController(service: service, app: self)

        service.onChange = { [weak self] in
            self?.serviceChanged()
        }
        service.onStartAtLogin = { [weak self] (stored: Bool) in
            self?.syncLoginItem(stored: stored)
        }

        NSWorkspace.shared.notificationCenter.addObserver(self, selector: #selector(didWake(_:)),
                                                          name: NSWorkspace.didWakeNotification, object: nil)
        startUp(askIfMissing: true)
    }

    private func anotherCopyIsRunning() -> Bool {
        guard let identifier: String = Bundle.main.bundleIdentifier else { return false }
        let mine: pid_t = ProcessInfo.processInfo.processIdentifier
        for other: NSRunningApplication in NSRunningApplication.runningApplications(withBundleIdentifier: identifier) {
            if other.processIdentifier != mine {
                _ = other.activate(options: [])
                return true
            }
        }
        return false
    }

    /// Find the folder, check it, then start the service (or show what is missing).
    private func startUp(askIfMissing: Bool) {
        var folder: URL? = FolderLocator.resolve()
        if folder == nil && askIfMissing {
            folder = FolderLocator.ask()
        }
        guard let found: URL = folder else {
            service.markNeedsFolder()
            return
        }
        use(folder: found)
    }

    private func use(folder: URL) {
        FolderLocator.save(folder)
        switch FolderLocator.check(folder) {
        case .noLauncher:
            service.markNeedsFolder()
        case .noSetup:
            service.markNeedsSetup(folder: folder)
            openSetup()
        case .ok:
            service.start(folder: folder)
        }
    }

    private func serviceChanged() {
        statusMenu?.refreshIcon()
        dashboard?.refresh()
    }

    @objc private func didWake(_ notification: Notification) {
        service.pollNow()
    }

    // MARK: - Actions (from the menu and the windows)

    func openDashboard() {
        if dashboard == nil {
            dashboard = DashboardWindowController(service: service, app: self)
        }
        becomeRegularApp()
        dashboard?.show()
    }

    func openSetup() {
        guard let folder: URL = service.folder else { return }
        if setupWindow == nil {
            setupWindow = SetupWindowController(folder: folder, app: self)
        }
        becomeRegularApp()
        setupWindow?.show()
    }

    func setupSucceeded(folder: URL) {
        setupWindow?.close()
        setupWindow = nil
        use(folder: folder)
        openDashboard()
    }

    func retry() {
        switch service.phase {
        case .needsFolder:
            chooseFolder()
        case .needsSetup:
            openSetup()
        case .failed:
            service.retryNow()
        case .idle:
            startUp(askIfMissing: true)
        case .starting, .running, .stopping:
            break
        }
    }

    func chooseFolder() {
        guard let chosen: URL = FolderLocator.ask() else {
            restoreAccessoryIfNoWindows()
            return
        }
        setupWindow?.close()
        setupWindow = nil
        service.stop { [weak self] in
            self?.use(folder: chosen)
        }
    }

    func showLogs() {
        let log: LogFile = service.log
        if FileManager.default.fileExists(atPath: log.url.path) {
            NSWorkspace.shared.activateFileViewerSelecting([log.url])
        } else {
            try? FileManager.default.createDirectory(at: log.directory, withIntermediateDirectories: true, attributes: nil)
            NSWorkspace.shared.open(log.directory)
        }
    }

    func installHelper() {
        guard let folder: URL = service.folder else { return }
        helper.install(folder: folder) { [weak self] in
            self?.service.pollNow()
            self?.restoreAccessoryIfNoWindows()
        }
        restoreAccessoryIfNoWindows()
    }

    func uninstallHelper() {
        helper.uninstall { [weak self] in
            self?.service.pollNow()
            self?.restoreAccessoryIfNoWindows()
        }
        restoreAccessoryIfNoWindows()
    }

    // MARK: - Start at login

    func toggleStartAtLogin() {
        let wanted: Bool = !LoginItem.isEnabled
        if let problem: String = LoginItem.set(wanted) {
            UI.alert("Start at login could not be changed", problem, style: .warning)
        } else if wanted && !LoginItem.isInApplications && !UserDefaults.standard.bool(forKey: "SwarmLoginHintShown") {
            UserDefaults.standard.set(true, forKey: "SwarmLoginHintShown")
            UI.alert("Start at login is on",
                     "It works best when Swarm.app is in the Applications folder. If you move or rebuild the app, switch this off and on again.")
        }
        tellService(startAtLogin: LoginItem.isEnabled)
        restoreAccessoryIfNoWindows()
    }

    private func tellService(startAtLogin value: Bool) {
        lastServiceLoginValue = value
        // A status that was already on its way may still carry the old value: ignore those.
        loginSyncHoldUntil = Date().addingTimeInterval(6)
        service.postSettings([Contract.startAtLoginKey: value])
    }

    /// Keep macOS's login item and the service's "start_at_login" setting the same.
    /// The service only stores the value; the dashboard may change it.
    private func syncLoginItem(stored: Bool) {
        guard LoginItem.isAvailable else { return }
        if Date() < loginSyncHoldUntil { return }
        loginSyncCount += 1
        if let last: Bool = lastServiceLoginValue {
            if stored != last {
                // Changed in the dashboard since we last looked: act on it.
                _ = LoginItem.set(stored)
                let actual: Bool = LoginItem.isEnabled
                if actual != stored {
                    tellService(startAtLogin: actual)   // macOS refused: say what is really the case
                } else {
                    lastServiceLoginValue = stored
                }
                return
            }
            // Nothing changed in the service. Look at macOS only now and then (every ~30 s).
            if loginSyncCount % 15 != 0 { return }
        }
        // First look, or the user changed it in System Settings: macOS is the truth.
        let actual: Bool = LoginItem.isEnabled
        if stored != actual {
            tellService(startAtLogin: actual)
        } else {
            lastServiceLoginValue = actual
        }
    }

    // MARK: - Dock icon while a window is open

    private func becomeRegularApp() {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    /// Called by our windows from windowWillClose.
    func windowClosed(_ closing: NSWindow?) {
        // The window is still on screen at this moment, so look again a little later.
        onMainAfter(0.2) { [weak self] in
            self?.restoreAccessoryIfNoWindows()
        }
    }

    private func restoreAccessoryIfNoWindows() {
        if quitting { return }
        for window: NSWindow in NSApp.windows {
            if window.isVisible && window.styleMask.contains(.titled) && !(window is NSPanel) {
                return
            }
        }
        NSApp.setActivationPolicy(.accessory)
    }

    // MARK: - Reopen and quit

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        openDashboard()
        return false
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        return false
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if quitting { return .terminateLater }
        if service.phase == .idle || service.phase == .needsFolder || service.phase == .needsSetup {
            return .terminateNow
        }
        quitting = true
        service.stop {
            NSApp.reply(toApplicationShouldTerminate: true)
        }
        return .terminateLater
    }

    func applicationWillTerminate(_ notification: Notification) {
        service.killImmediately()
    }
}

/// The main menu. An Edit menu is what makes Cmd-C/V/X/A work in the web view.
@MainActor
enum MainMenu {
    static func build() -> NSMenu {
        let main: NSMenu = NSMenu()

        let appItem: NSMenuItem = NSMenuItem()
        let appMenu: NSMenu = NSMenu()
        appMenu.addItem(NSMenuItem(title: "About Swarm", action: #selector(NSApplication.orderFrontStandardAboutPanel(_:)), keyEquivalent: ""))
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(NSMenuItem(title: "Hide Swarm", action: #selector(NSApplication.hide(_:)), keyEquivalent: "h"))
        appMenu.addItem(NSMenuItem.separator())
        appMenu.addItem(NSMenuItem(title: "Quit Swarm", action: #selector(NSApplication.terminate(_:)), keyEquivalent: "q"))
        appItem.submenu = appMenu
        main.addItem(appItem)

        let editItem: NSMenuItem = NSMenuItem()
        let editMenu: NSMenu = NSMenu(title: "Edit")
        editMenu.addItem(NSMenuItem(title: "Undo", action: Selector(("undo:")), keyEquivalent: "z"))
        let redo: NSMenuItem = NSMenuItem(title: "Redo", action: Selector(("redo:")), keyEquivalent: "z")
        redo.keyEquivalentModifierMask = [.command, .shift]
        editMenu.addItem(redo)
        editMenu.addItem(NSMenuItem.separator())
        editMenu.addItem(NSMenuItem(title: "Cut", action: #selector(NSText.cut(_:)), keyEquivalent: "x"))
        editMenu.addItem(NSMenuItem(title: "Copy", action: #selector(NSText.copy(_:)), keyEquivalent: "c"))
        editMenu.addItem(NSMenuItem(title: "Paste", action: #selector(NSText.paste(_:)), keyEquivalent: "v"))
        editMenu.addItem(NSMenuItem(title: "Select All", action: #selector(NSText.selectAll(_:)), keyEquivalent: "a"))
        editItem.submenu = editMenu
        main.addItem(editItem)

        let windowItem: NSMenuItem = NSMenuItem()
        let windowMenu: NSMenu = NSMenu(title: "Window")
        windowMenu.addItem(NSMenuItem(title: "Close", action: #selector(NSWindow.performClose(_:)), keyEquivalent: "w"))
        windowMenu.addItem(NSMenuItem(title: "Minimize", action: #selector(NSWindow.performMiniaturize(_:)), keyEquivalent: "m"))
        windowItem.submenu = windowMenu
        main.addItem(windowItem)
        NSApp.windowsMenu = windowMenu

        return main
    }
}
