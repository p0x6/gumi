import Cocoa
import WebKit

/// A web view whose right-click menu keeps only the text-editing items
/// (no Reload, Back, Inspect ...) unless the hidden default `SwarmDebug` is set.
final class DashboardWebView: WKWebView {
    var allowFullContextMenu: Bool = false

    override func willOpenMenu(_ menu: NSMenu, with event: NSEvent) {
        super.willOpenMenu(menu, with: event)
        if allowFullContextMenu { return }
        let allowed: [String] = ["WKMenuItemIdentifierCopy", "WKMenuItemIdentifierCut", "WKMenuItemIdentifierPaste",
                                 "WKMenuItemIdentifierSelectAll", "WKMenuItemIdentifierCopyLink"]
        for item: NSMenuItem in menu.items {
            let identifier: String = item.identifier?.rawValue ?? ""
            if !allowed.contains(identifier) {
                menu.removeItem(item)
            }
        }
    }
}

/// The dashboard window: the service's own web page, or a native placeholder while
/// the service is starting or has failed.
@MainActor
final class DashboardWindowController: NSWindowController, NSWindowDelegate, WKNavigationDelegate, WKUIDelegate {
    private let service: ServiceController
    private weak var app: AppDelegate?
    private let debug: Bool = UserDefaults.standard.bool(forKey: "SwarmDebug")

    private var webView: DashboardWebView?
    private let placeholder: NSView = NSView()
    private let spinner: NSProgressIndicator = NSProgressIndicator()
    private let messageLabel: NSTextField = NSTextField(wrappingLabelWithString: "")
    private let detailLabel: NSTextField = NSTextField(wrappingLabelWithString: "")
    private var logScroll: NSScrollView?
    private var logText: NSTextView?
    private var actionButton: NSButton?
    private var loadedControl: ControlInfo?
    private var pageFailed: Bool = false

    init(service: ServiceController, app: AppDelegate) {
        self.service = service
        self.app = app
        let window: NSWindow = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 460, height: 680),
                                        styleMask: [.titled, .closable, .miniaturizable, .resizable],
                                        backing: .buffered, defer: false)
        window.title = "Swarm"
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 360, height: 420)
        window.center()
        super.init(window: window)
        window.delegate = self
        buildContent(in: window)
        // After the content is in place, so a remembered frame wins over the default size.
        shouldCascadeWindows = false
        _ = window.setFrameAutosaveName("SwarmDashboardWindow")
        refresh()
    }

    required init?(coder: NSCoder) {
        return nil
    }

    // MARK: - Building

    private func buildContent(in window: NSWindow) {
        guard let content: NSView = window.contentView else { return }

        let configuration: WKWebViewConfiguration = WKWebViewConfiguration()
        configuration.websiteDataStore = WKWebsiteDataStore.nonPersistent()
        if debug {
            // Well-known private preference key; only used with `defaults write ... SwarmDebug -bool YES`.
            configuration.preferences.setValue(true, forKey: "developerExtrasEnabled")
        }
        let web: DashboardWebView = DashboardWebView(frame: content.bounds, configuration: configuration)
        web.allowFullContextMenu = debug
        if debug {
            if #available(macOS 13.3, *) {
                web.isInspectable = true
            }
        }
        web.navigationDelegate = self
        web.uiDelegate = self
        web.allowsBackForwardNavigationGestures = false
        web.translatesAutoresizingMaskIntoConstraints = false
        web.isHidden = true
        content.addSubview(web)
        webView = web

        placeholder.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(placeholder)

        spinner.style = .spinning
        spinner.controlSize = .regular
        spinner.isIndeterminate = true
        spinner.isDisplayedWhenStopped = false
        spinner.translatesAutoresizingMaskIntoConstraints = false
        messageLabel.font = NSFont.boldSystemFont(ofSize: 15)
        messageLabel.isSelectable = false
        messageLabel.translatesAutoresizingMaskIntoConstraints = false
        messageLabel.alignment = .center
        detailLabel.font = NSFont.systemFont(ofSize: 12)
        detailLabel.isSelectable = true
        detailLabel.translatesAutoresizingMaskIntoConstraints = false
        detailLabel.alignment = .center
        detailLabel.textColor = NSColor.secondaryLabelColor

        let (scroll, text): (NSScrollView, NSTextView?) = UI.logView()
        scroll.isHidden = true
        logScroll = scroll
        logText = text

        let button: NSButton = UI.button("Try Again", target: self, action: #selector(tryAgain(_:)))
        button.isHidden = true
        actionButton = button

        let stack: NSStackView = NSStackView(views: [spinner, messageLabel, detailLabel, scroll, button])
        stack.orientation = .vertical
        stack.alignment = .centerX
        stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        placeholder.addSubview(stack)

        NSLayoutConstraint.activate([
            web.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            web.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            web.topAnchor.constraint(equalTo: content.topAnchor),
            web.bottomAnchor.constraint(equalTo: content.bottomAnchor),

            placeholder.leadingAnchor.constraint(equalTo: content.leadingAnchor),
            placeholder.trailingAnchor.constraint(equalTo: content.trailingAnchor),
            placeholder.topAnchor.constraint(equalTo: content.topAnchor),
            placeholder.bottomAnchor.constraint(equalTo: content.bottomAnchor),

            stack.leadingAnchor.constraint(equalTo: placeholder.leadingAnchor, constant: 24),
            stack.trailingAnchor.constraint(equalTo: placeholder.trailingAnchor, constant: -24),
            stack.centerYAnchor.constraint(equalTo: placeholder.centerYAnchor),
            stack.topAnchor.constraint(greaterThanOrEqualTo: placeholder.topAnchor, constant: 24),

            messageLabel.widthAnchor.constraint(equalTo: stack.widthAnchor),
            detailLabel.widthAnchor.constraint(equalTo: stack.widthAnchor),
            scroll.widthAnchor.constraint(equalTo: stack.widthAnchor),
            scroll.heightAnchor.constraint(equalToConstant: 260)
        ])
    }

    // MARK: - Showing

    func show() {
        refresh()
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
    }

    /// Bring the window in line with the service's state. Cheap; called on every status change.
    func refresh() {
        switch service.phase {
        case .running:
            if let info: ControlInfo = service.control, !pageFailed {
                showPage(info)
            } else {
                showPlaceholder("Starting\u{2026}", detail: "", busy: true, log: false, button: nil)
            }
        case .starting:
            pageFailed = false
            showPlaceholder("Starting\u{2026}", detail: "The first start can take a little while.", busy: true, log: false, button: nil)
        case .stopping:
            showPlaceholder("Stopping\u{2026}", detail: "", busy: true, log: false, button: nil)
        case .failed:
            pageFailed = false
            let detail: String = service.failureText + (service.retryPending ? " Trying again\u{2026}" : "")
            showPlaceholder("Swarm could not start", detail: detail, busy: service.retryPending, log: true, button: "Try Again")
        case .needsFolder:
            showPlaceholder("Choose the Swarm folder", detail: "Swarm needs the folder that contains the file named \u{201C}swarm\u{201D}.",
                            busy: false, log: false, button: "Choose Folder\u{2026}")
        case .needsSetup:
            showPlaceholder("Setup has not been run", detail: "The one-time setup installs what Swarm needs inside its own folder.",
                            busy: false, log: false, button: "Run Setup\u{2026}")
        case .idle:
            showPlaceholder("Swarm is not running", detail: "", busy: false, log: false, button: "Start")
        }
    }

    private func showPage(_ info: ControlInfo) {
        guard let web: DashboardWebView = webView else { return }
        if loadedControl != info {
            guard let url: URL = Contract.dashboardURL(info) else { return }
            loadedControl = info
            web.load(URLRequest(url: url))
        }
        placeholder.isHidden = true
        spinner.stopAnimation(nil)
        web.isHidden = false
    }

    private func showPlaceholder(_ message: String, detail: String, busy: Bool, log: Bool, button: String?) {
        if loadedControl != nil {
            loadedControl = nil
            webView?.loadHTMLString("", baseURL: nil)   // drop the old page and its token
        }
        webView?.isHidden = true
        placeholder.isHidden = false
        messageLabel.stringValue = message
        detailLabel.stringValue = detail
        detailLabel.isHidden = detail.isEmpty
        if busy { spinner.startAnimation(nil) } else { spinner.stopAnimation(nil) }
        logScroll?.isHidden = !log
        if log {
            let lines: [String] = service.log.tail(50)
            UI.setText(logText, lines.isEmpty ? "(The service printed nothing.)" : lines.joined(separator: "\n"))
        }
        if let title: String = button {
            actionButton?.title = title
            actionButton?.isHidden = false
        } else {
            actionButton?.isHidden = true
        }
    }

    @objc private func tryAgain(_ sender: Any?) {
        switch service.phase {
        case .needsFolder: app?.chooseFolder()
        case .needsSetup: app?.openSetup()
        default:
            pageFailed = false
            app?.retry()
        }
    }

    // MARK: - Window

    func windowWillClose(_ notification: Notification) {
        app?.windowClosed(window)
    }

    // MARK: - Web view: only the local dashboard may load here

    func webView(_ webView: WKWebView, decidePolicyFor navigationAction: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url: URL = navigationAction.request.url else {
            decisionHandler(.cancel)
            return
        }
        if url.absoluteString == "about:blank" {
            decisionHandler(.allow)
            return
        }
        if let info: ControlInfo = loadedControl, Contract.isDashboardURL(url, info) {
            decisionHandler(.allow)
            return
        }
        openExternally(url)
        decisionHandler(.cancel)
    }

    /// Links that ask for a new window (target="_blank", window.open).
    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for navigationAction: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url: URL = navigationAction.request.url {
            if let info: ControlInfo = loadedControl, Contract.isDashboardURL(url, info) {
                webView.load(URLRequest(url: url))
            } else {
                openExternally(url)
            }
        }
        return nil
    }

    /// Web links go to the default browser; anything else (file:, custom schemes) is dropped.
    private func openExternally(_ url: URL) {
        let scheme: String = url.scheme?.lowercased() ?? ""
        if scheme == "http" || scheme == "https" || scheme == "mailto" {
            NSWorkspace.shared.open(url)
        }
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        pageDidFail()
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        pageDidFail()
    }

    /// Show the placeholder and load the page again shortly.
    private func pageDidFail() {
        guard loadedControl != nil else { return }
        pageFailed = true
        refresh()
        onMainAfter(2) { [weak self] in
            guard let me: DashboardWindowController = self else { return }
            if me.pageFailed {
                me.pageFailed = false
                me.refresh()
            }
        }
    }
}
