import Cocoa

/// Installs and removes the root helper that lets the service switch AWDL off while serving.
/// The steps are exactly those in guard/README.md, run through the system's administrator
/// prompt (osascript). The app never sees the password.
@MainActor
final class HelperInstaller {
    // From guard/README.md and guard/com.swarm.awdl-helper.plist. Do not change here only.
    static let label: String = "com.swarm.awdl-helper"
    static let helperSource: String = "guard/awdl_helper.py"
    static let plistSource: String = "guard/com.swarm.awdl-helper.plist"
    static let helperDestination: String = "/usr/local/libexec/swarm-awdl-helper"
    static let daemonFolder: String = "/Library/LaunchDaemons/"
    static let plistDestination: String = "/Library/LaunchDaemons/com.swarm.awdl-helper.plist"

    private var running: Process?

    static var looksInstalled: Bool {
        return FileManager.default.fileExists(atPath: plistDestination)
    }

    /// 'text' -> a single shell word, whatever characters the path contains.
    static func shellQuote(_ text: String) -> String {
        return "'" + text.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    /// Text -> the inside of an AppleScript string literal.
    static func appleScriptEscape(_ text: String) -> String {
        return text.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
    }

    static func installCommand(folder: URL) -> String {
        let helper: String = shellQuote(folder.appendingPathComponent(helperSource).path)
        let plist: String = shellQuote(folder.appendingPathComponent(plistSource).path)
        let steps: [String] = [
            // Not in guard/README.md: the folder does not exist on a fresh Mac, and a second
            // install must first unload the old copy. Both are harmless otherwise.
            "/bin/mkdir -p /usr/local/libexec",
            "{ /bin/launchctl bootout system/\(label) 2>/dev/null || true; }",
            // The three documented steps:
            "/usr/bin/install -o root -g wheel -m 755 \(helper) \(helperDestination)",
            "/usr/bin/install -o root -g wheel -m 644 \(plist) \(daemonFolder)",
            "/bin/launchctl bootstrap system \(plistDestination)"
        ]
        return steps.joined(separator: " && ")
    }

    static func uninstallCommand() -> String {
        return "/bin/launchctl bootout system/\(label) 2>/dev/null; /bin/rm -f \(plistDestination) \(helperDestination)"
    }

    func install(folder: URL, done: @escaping @MainActor @Sendable () -> Void) {
        let fm: FileManager = FileManager.default
        let helperPath: String = folder.appendingPathComponent(HelperInstaller.helperSource).path
        let plistPath: String = folder.appendingPathComponent(HelperInstaller.plistSource).path
        guard fm.fileExists(atPath: helperPath), fm.fileExists(atPath: plistPath) else {
            UI.alert("The helper files are missing",
                     "Expected \(HelperInstaller.helperSource) and \(HelperInstaller.plistSource) in \(folder.path).",
                     style: .warning)
            return
        }
        let text: String = """
        While this Mac is serving over Wi-Fi, Swarm can switch off the second Wi-Fi interface \
        that macOS uses for AirDrop and similar features (AWDL). That removes the short network \
        stalls it causes. It is switched back on the moment this Mac stops serving, is paused, \
        or Swarm quits.

        While this Mac is serving you lose, on this Mac only: AirDrop, AirPlay, Handoff and \
        Universal Clipboard, Universal Control, and Sidecar. Ordinary Wi-Fi and Bluetooth are \
        not affected.

        Switching an interface off needs administrator rights, so a very small helper is \
        installed that runs as root and can do only that:
          \(HelperInstaller.helperDestination)
          \(HelperInstaller.plistDestination)

        macOS will now ask for an administrator password. Swarm never sees it.
        """
        let choice: Int = UI.alert("Install the Wi-Fi helper?", text, buttons: ["Install", "Cancel"])
        if choice != 0 { return }
        runPrivileged(HelperInstaller.installCommand(folder: folder),
                      successTitle: "The Wi-Fi helper is installed",
                      successText: "Swarm will use it the next time this Mac serves over Wi-Fi. You can remove it from the Swarm menu.",
                      done: done)
    }

    func uninstall(done: @escaping @MainActor @Sendable () -> Void) {
        let text: String = """
        This removes the root helper and its launch entry:
          \(HelperInstaller.helperDestination)
          \(HelperInstaller.plistDestination)

        AirDrop, AirPlay, Handoff, Universal Control and Sidecar then stay available while \
        this Mac serves, and serving over Wi-Fi may stall briefly now and then.

        macOS will ask for an administrator password.
        """
        let choice: Int = UI.alert("Uninstall the Wi-Fi helper?", text, buttons: ["Uninstall", "Cancel"])
        if choice != 0 { return }
        runPrivileged(HelperInstaller.uninstallCommand(),
                      successTitle: "The Wi-Fi helper was removed",
                      successText: "AWDL is no longer touched by Swarm on this Mac.",
                      done: done)
    }

    private func runPrivileged(_ command: String, successTitle: String, successText: String,
                               done: @escaping @MainActor @Sendable () -> Void) {
        if running != nil { return }
        let script: String = "do shell script \"" + HelperInstaller.appleScriptEscape(command) + "\" with administrator privileges"
        let proc: Process = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/osascript")
        proc.arguments = ["-e", script]
        let outPipe: Pipe = Pipe()
        let errPipe: Pipe = Pipe()
        proc.standardInput = FileHandle.nullDevice
        proc.standardOutput = outPipe
        proc.standardError = errPipe
        proc.terminationHandler = { [weak self] (finished: Process) in
            // The output is a few lines at most, so reading it here cannot block for long.
            let outData: Data = outPipe.fileHandleForReading.readDataToEndOfFile()
            let errData: Data = errPipe.fileHandleForReading.readDataToEndOfFile()
            let code: Int32 = finished.terminationStatus
            let output: String = String(decoding: outData, as: UTF8.self) + String(decoding: errData, as: UTF8.self)
            onMain { [weak self] in
                self?.running = nil
                let trimmed: String = output.trimmingCharacters(in: .whitespacesAndNewlines)
                if code == 0 {
                    UI.alert(successTitle, successText)
                } else if trimmed.contains("-128") {
                    // The user pressed Cancel in the password prompt: nothing to report.
                } else {
                    UI.alert("That did not work", trimmed.isEmpty ? "The command ended with code \(code)." : trimmed, style: .warning)
                }
                done()
            }
        }
        do {
            try proc.run()
            running = proc
        } catch {
            UI.alert("That did not work", error.localizedDescription, style: .warning)
        }
    }
}
