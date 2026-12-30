import Cocoa

/// Shown when the Swarm folder is known but ./setup.sh has not been run.
/// Runs setup.sh as a child process and shows what it prints.
@MainActor
final class SetupWindowController: NSWindowController, NSWindowDelegate {
    private let folder: URL
    private weak var app: AppDelegate?
    private var outputText: NSTextView?
    private var runButton: NSButton?
    private var uvCheckbox: NSButton?
    private let spinner: NSProgressIndicator = NSProgressIndicator()
    private var process: Process?
    private var collected: String = ""

    init(folder: URL, app: AppDelegate) {
        self.folder = folder
        self.app = app
        let window: NSWindow = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 560, height: 460),
                                        styleMask: [.titled, .closable, .miniaturizable, .resizable],
                                        backing: .buffered, defer: false)
        window.title = "Swarm Setup"
        window.isReleasedWhenClosed = false
        window.minSize = NSSize(width: 420, height: 320)
        window.center()
        super.init(window: window)
        shouldCascadeWindows = false
        window.delegate = self
        buildContent(in: window)
    }

    required init?(coder: NSCoder) {
        return nil
    }

    private func buildContent(in window: NSWindow) {
        guard let content: NSView = window.contentView else { return }

        let title: NSTextField = UI.label("Setup has not been run in this folder yet", size: 15, bold: true)
        let note: NSTextField = UI.label(
            "Folder: \(folder.path)\n\nSetup creates a private Python environment inside this folder (.venv). "
            + "The first run downloads Python packages from the internet and can take a few minutes. "
            + "Nothing is installed outside the folder.", size: 12)
        note.isSelectable = true

        let checkbox: NSButton = NSButton(checkboxWithTitle: "If no suitable Python is found, download the \u{201C}uv\u{201D} tool from astral.sh to get one",
                                          target: nil, action: nil)
        checkbox.state = .off
        checkbox.translatesAutoresizingMaskIntoConstraints = false
        uvCheckbox = checkbox

        let (scroll, text): (NSScrollView, NSTextView?) = UI.logView()
        outputText = text

        let button: NSButton = UI.button("Run Setup", target: self, action: #selector(runSetup(_:)))
        button.keyEquivalent = "\r"
        runButton = button

        spinner.style = .spinning
        spinner.controlSize = .small
        spinner.isDisplayedWhenStopped = false
        spinner.translatesAutoresizingMaskIntoConstraints = false

        let buttonRow: NSStackView = NSStackView(views: [button, spinner])
        buttonRow.orientation = .horizontal
        buttonRow.spacing = 8
        buttonRow.translatesAutoresizingMaskIntoConstraints = false

        let stack: NSStackView = NSStackView(views: [title, note, checkbox, scroll, buttonRow])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 12
        stack.translatesAutoresizingMaskIntoConstraints = false
        content.addSubview(stack)

        NSLayoutConstraint.activate([
            stack.leadingAnchor.constraint(equalTo: content.leadingAnchor, constant: 20),
            stack.trailingAnchor.constraint(equalTo: content.trailingAnchor, constant: -20),
            stack.topAnchor.constraint(equalTo: content.topAnchor, constant: 20),
            stack.bottomAnchor.constraint(equalTo: content.bottomAnchor, constant: -20),
            title.widthAnchor.constraint(equalTo: stack.widthAnchor),
            note.widthAnchor.constraint(equalTo: stack.widthAnchor),
            scroll.widthAnchor.constraint(equalTo: stack.widthAnchor),
            scroll.heightAnchor.constraint(greaterThanOrEqualToConstant: 140)
        ])
    }

    func show() {
        showWindow(nil)
        window?.makeKeyAndOrderFront(nil)
    }

    @objc private func runSetup(_ sender: Any?) {
        if process != nil { return }
        collected = ""
        UI.setText(outputText, "Running setup.sh\u{2026}\n")

        let proc: Process = Process()
        proc.executableURL = URL(fileURLWithPath: "/bin/bash")
        proc.arguments = [folder.appendingPathComponent("setup.sh").path]
        proc.currentDirectoryURL = folder
        var env: [String: String] = Contract.childEnvironment()
        if let box: NSButton = uvCheckbox, box.state == NSControl.StateValue.on {
            env["SWARM_INSTALL_UV"] = "y"   // setup.sh reads this when it cannot ask on a terminal
        }
        proc.environment = env
        let pipe: Pipe = Pipe()
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = pipe
        proc.standardError = pipe

        pipe.fileHandleForReading.readabilityHandler = { [weak self] (handle: FileHandle) in
            let data: Data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                return
            }
            let chunk: String = String(decoding: data, as: UTF8.self)
            onMain { [weak self] in
                self?.appendOutput(chunk)
            }
        }
        proc.terminationHandler = { [weak self] (finished: Process) in
            let code: Int32 = finished.terminationStatus
            // A little later, so the last output has been shown first.
            onMainAfter(0.3) { [weak self] in
                self?.setupFinished(code: code)
            }
        }
        do {
            try proc.run()
        } catch {
            pipe.fileHandleForReading.readabilityHandler = nil
            appendOutput("Could not run setup.sh: \(error.localizedDescription)\n")
            return
        }
        process = proc
        runButton?.isEnabled = false
        spinner.startAnimation(nil)
    }

    private func appendOutput(_ chunk: String) {
        collected += chunk
        if collected.count > 200_000 {
            collected = String(collected.suffix(150_000))
        }
        UI.setText(outputText, collected)
    }

    private func setupFinished(code: Int32) {
        process = nil
        spinner.stopAnimation(nil)
        runButton?.isEnabled = true
        let ready: Bool = FolderLocator.check(folder) == .ok
        if code == 0 && ready {
            appendOutput("\nSetup finished. Starting Swarm\u{2026}\n")
            let finishedFolder: URL = folder
            onMainAfter(1.0) { [weak self] in
                guard let me: SetupWindowController = self else { return }
                me.app?.setupSucceeded(folder: finishedFolder)
            }
        } else {
            appendOutput("\nSetup did not finish (exit code \(code)). Read the lines above, fix the problem, then press Run Setup again.\n")
            runButton?.title = "Run Setup Again"
        }
    }

    func windowWillClose(_ notification: Notification) {
        if let proc: Process = process, proc.isRunning {
            proc.terminate()
        }
        app?.windowClosed(window)
    }
}
