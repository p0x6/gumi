import Cocoa

/// The menu bar icon and its menu. The menu is rebuilt every time it opens.
@MainActor
final class StatusMenuController: NSObject, NSMenuDelegate {
    private let statusItem: NSStatusItem
    private let menu: NSMenu = NSMenu()
    private let service: ServiceController
    private weak var app: AppDelegate?
    private var shownSymbolKey: String = ""

    init(service: ServiceController, app: AppDelegate) {
        self.service = service
        self.app = app
        self.statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        super.init()
        menu.autoenablesItems = false
        menu.delegate = self
        statusItem.menu = menu
        refreshIcon()
    }

    // MARK: - Icon

    /// Symbol names to try, best first. All of the last ones exist since macOS 11.
    private func symbolNames() -> [String] {
        switch service.phase {
        case .needsFolder, .needsSetup, .idle:
            return ["circle.dashed", "circle"]
        case .starting, .stopping:
            return ["ellipsis.circle", "circle"]
        case .failed:
            return ["exclamationmark.triangle"]
        case .running:
            guard let s: ServiceStatus = service.status else { return ["ellipsis.circle", "circle"] }
            switch s.state {
            case "serving": return ["circle.hexagongrid.fill", "circle.fill"]
            case "standby": return ["circle.hexagongrid", "largecircle.fill.circle", "circle.fill"]
            case "paused": return ["pause.circle"]
            case "error": return ["exclamationmark.triangle"]
            case "starting", "loading", "waiting_for_peers": return ["ellipsis.circle", "circle"]
            default: return ["circle"]
            }
        }
    }

    func refreshIcon() {
        guard let button: NSStatusBarButton = statusItem.button else { return }
        let names: [String] = symbolNames()
        let key: String = names.joined(separator: ",")
        let summary: String = headline()
        button.toolTip = "Swarm: " + summary
        button.setAccessibilityLabel("Swarm: " + summary)
        if key == shownSymbolKey { return }
        shownSymbolKey = key
        for name: String in names {
            if let image: NSImage = NSImage(systemSymbolName: name, accessibilityDescription: "Swarm") {
                image.isTemplate = true
                button.image = image
                button.title = ""
                return
            }
        }
        button.image = nil
        button.title = "Swarm"
    }

    // MARK: - Text

    private func headline() -> String {
        switch service.phase {
        case .idle: return "Not running"
        case .needsFolder: return "Swarm folder not chosen"
        case .needsSetup: return "Setup has not been run"
        case .starting: return "Starting\u{2026}"
        case .stopping: return "Stopping\u{2026}"
        case .failed: return service.retryPending ? "Service stopped \u{00B7} trying again\u{2026}" : "Service stopped"
        case .running:
            if let s: ServiceStatus = service.status { return Contract.summary(s) }
            return "Waiting for the service\u{2026}"
        }
    }

    // MARK: - Menu

    func menuNeedsUpdate(_ menu: NSMenu) {
        rebuild()
    }

    @discardableResult
    private func add(_ title: String, _ action: Selector?, key: String = "") -> NSMenuItem {
        let item: NSMenuItem = NSMenuItem(title: title, action: action, keyEquivalent: key)
        item.target = self
        item.isEnabled = action != nil
        menu.addItem(item)
        return item
    }

    private func shortened(_ text: String) -> String {
        if text.count <= 90 { return text }
        return String(text.prefix(88)) + "\u{2026}"
    }

    private func rebuild() {
        menu.removeAllItems()
        let status: ServiceStatus? = service.phase == .running ? service.status : nil

        add(headline(), nil)
        if let s: ServiceStatus = status, let network: String = Contract.networkSummary(s) {
            add(network, nil)
        }
        if let s: ServiceStatus = status, !s.stateDetail.isEmpty,
           ["error", "ineligible", "not_set_up", "waiting_for_peers", "stopped"].contains(s.state) {
            let item: NSMenuItem = add(shortened(s.stateDetail), nil)
            item.toolTip = s.stateDetail
        }
        if service.phase == .failed, !service.failureText.isEmpty {
            add(shortened(service.failureText), nil)
        }
        if let s: ServiceStatus = status {
            for text: String in s.warnings.prefix(3) {
                let item: NSMenuItem = add(shortened(text), nil)
                item.toolTip = text
                if let image: NSImage = NSImage(systemSymbolName: "exclamationmark.triangle", accessibilityDescription: "Warning") {
                    item.image = image
                } else {
                    item.title = "Warning: " + text
                }
            }
        }

        menu.addItem(NSMenuItem.separator())

        switch service.phase {
        case .needsFolder:
            add("Choose Swarm Folder\u{2026}", #selector(chooseFolder(_:)))
        case .needsSetup:
            add("Run Setup\u{2026}", #selector(openSetup(_:)))
        case .failed, .idle:
            add("Try Again", #selector(retry(_:)))
            add("Open Swarm\u{2026}", #selector(openDashboard(_:)))
        default:
            add("Open Swarm\u{2026}", #selector(openDashboard(_:)))
        }

        if let s: ServiceStatus = status {
            switch s.state {
            case "paused":
                add("Resume", #selector(resume(_:)))
            case "stopped":
                add("Start Serving", #selector(startServing(_:)))
            case "serving", "standby", "loading", "waiting_for_peers", "starting", "ineligible":
                add("Pause", #selector(pause(_:)))
            default:
                break
            }
            if s.apiAddress != nil {
                add("Copy Local API Address", #selector(copyAPIAddress(_:)))
            }
        }

        menu.addItem(NSMenuItem.separator())

        if LoginItem.isAvailable {
            let item: NSMenuItem = add("Start at Login", #selector(toggleStartAtLogin(_:)))
            item.state = LoginItem.isEnabled ? .on : .off
        } else {
            let item: NSMenuItem = add("Start at Login (needs the built app)", nil)
            item.toolTip = "Start at login works only for Swarm.app made by macapp/build.sh, not for a bare development run."
        }
        if let s: ServiceStatus = status, s.awdlHelper == "missing" {
            add("Install Wi-Fi Helper\u{2026}", #selector(installHelper(_:)))
        } else if HelperInstaller.looksInstalled {
            add("Uninstall Wi-Fi Helper\u{2026}", #selector(uninstallHelper(_:)))
        }
        add("Show Logs", #selector(showLogs(_:)))
        add("Choose Project Folder\u{2026}", #selector(chooseFolder(_:)))

        menu.addItem(NSMenuItem.separator())
        add("Quit Swarm", #selector(quit(_:)), key: "q")
    }

    // MARK: - Actions

    @objc private func openDashboard(_ sender: Any?) { app?.openDashboard() }
    @objc private func openSetup(_ sender: Any?) { app?.openSetup() }
    @objc private func retry(_ sender: Any?) { app?.retry() }
    @objc private func chooseFolder(_ sender: Any?) { app?.chooseFolder() }
    @objc private func pause(_ sender: Any?) { service.command(Contract.pausePath) }
    @objc private func resume(_ sender: Any?) { service.command(Contract.resumePath) }
    @objc private func startServing(_ sender: Any?) { service.command(Contract.startPath) }
    @objc private func toggleStartAtLogin(_ sender: Any?) { app?.toggleStartAtLogin() }
    @objc private func installHelper(_ sender: Any?) { app?.installHelper() }
    @objc private func uninstallHelper(_ sender: Any?) { app?.uninstallHelper() }
    @objc private func showLogs(_ sender: Any?) { app?.showLogs() }
    @objc private func quit(_ sender: Any?) { NSApp.terminate(nil) }

    @objc private func copyAPIAddress(_ sender: Any?) {
        guard let address: String = service.status?.apiAddress else { return }
        let pasteboard: NSPasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(address, forType: NSPasteboard.PasteboardType.string)
    }
}
