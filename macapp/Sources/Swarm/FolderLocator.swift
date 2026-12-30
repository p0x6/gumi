import Cocoa

/// Finds and checks the project folder (the one that holds `swarm` and `.venv`).
@MainActor
enum FolderLocator {
    enum Check {
        case ok
        case noLauncher   // not the Swarm folder
        case noSetup      // the Swarm folder, but ./setup.sh has not been run
    }

    static let defaultsKey: String = "SwarmProjectFolder"
    /// build.sh writes the folder it was run from into Info.plist under this key.
    static let infoPlistKey: String = "SwarmProjectFolder"

    static func check(_ folder: URL) -> Check {
        let fm: FileManager = FileManager.default
        let launcher: String = folder.appendingPathComponent(Contract.launcherName).path
        var isDirectory: ObjCBool = false
        guard fm.fileExists(atPath: launcher, isDirectory: &isDirectory), !isDirectory.boolValue else {
            return .noLauncher
        }
        // Make sure it is this project's launcher and not some other program called "swarm".
        guard fm.fileExists(atPath: folder.appendingPathComponent("setup.sh").path) else {
            return .noLauncher
        }
        if !fm.isExecutableFile(atPath: launcher) {
            // Copying a folder can lose the "executable" mark; setup.sh would restore it too.
            let permissions: [FileAttributeKey: Any] = [FileAttributeKey.posixPermissions: NSNumber(value: 0o755)]
            try? fm.setAttributes(permissions, ofItemAtPath: launcher)
            if !fm.isExecutableFile(atPath: launcher) { return .noLauncher }
        }
        let python: String = folder.appendingPathComponent(".venv/bin/python").path
        if !fm.fileExists(atPath: python) {
            return .noSetup
        }
        return .ok
    }

    static func isSwarmFolder(_ folder: URL) -> Bool {
        switch check(folder) {
        case .noLauncher: return false
        case .ok, .noSetup: return true
        }
    }

    static func save(_ folder: URL) {
        UserDefaults.standard.set(folder.path, forKey: defaultsKey)
    }

    /// Saved choice, then the folder recorded at build time, then the folders above the
    /// app, then ~/Downloads/swarm, then ~/swarm. Returns nil if none is the Swarm folder.
    static func resolve() -> URL? {
        var candidates: [URL] = []
        if let saved: String = UserDefaults.standard.string(forKey: defaultsKey), !saved.isEmpty {
            candidates.append(URL(fileURLWithPath: saved, isDirectory: true))
        }
        if let built: String = Bundle.main.object(forInfoDictionaryKey: infoPlistKey) as? String, !built.isEmpty {
            candidates.append(URL(fileURLWithPath: built, isDirectory: true))
        }
        // The folder the app sits in, and a few levels up (the built app is at
        // <project>/macapp/build/Swarm.app; a development run is deeper still).
        var up: URL = Bundle.main.bundleURL.standardizedFileURL
        for _ in 0..<6 {
            let parent: URL = up.deletingLastPathComponent()
            if parent.path == up.path { break }
            candidates.append(parent)
            up = parent
        }
        let home: URL = FileManager.default.homeDirectoryForCurrentUser
        candidates.append(home.appendingPathComponent("Downloads/swarm", isDirectory: true))
        candidates.append(home.appendingPathComponent("swarm", isDirectory: true))

        for candidate: URL in candidates {
            if isSwarmFolder(candidate) { return candidate }
        }
        return nil
    }

    /// Ask the user. Returns nil if they cancel. Keeps asking while the choice is not the Swarm folder.
    static func ask() -> URL? {
        NSApp.activate(ignoringOtherApps: true)
        for _ in 0..<10 {
            let panel: NSOpenPanel = NSOpenPanel()
            panel.title = "Choose the Swarm folder"
            panel.message = "Choose the Swarm folder (the one that contains the file named \u{201C}swarm\u{201D})."
            panel.prompt = "Choose"
            panel.canChooseDirectories = true
            panel.canChooseFiles = false
            panel.allowsMultipleSelection = false
            panel.canCreateDirectories = false
            let response: NSApplication.ModalResponse = panel.runModal()
            guard response == NSApplication.ModalResponse.OK, let url: URL = panel.url else { return nil }
            if isSwarmFolder(url) { return url }
            let again: Int = UI.alert("That is not the Swarm folder",
                                      "The folder must contain the files \u{201C}swarm\u{201D} and \u{201C}setup.sh\u{201D}.",
                                      buttons: ["Choose Again", "Cancel"], style: .warning)
            if again != 0 { return nil }
        }
        return nil
    }
}

/// "Start at login", through SMAppService (macOS 13+). Only works for the built .app.
@MainActor
enum LoginItem {
    /// False when run as a bare executable (swift run / Xcode package scheme).
    static var isAvailable: Bool {
        return Bundle.main.bundleURL.pathExtension == "app" && Bundle.main.bundleIdentifier != nil
    }

    static var isEnabled: Bool {
        guard isAvailable else { return false }
        return LoginItemBridge.isEnabled()
    }

    /// Returns nil on success, or a sentence describing the failure.
    static func set(_ enabled: Bool) -> String? {
        guard isAvailable else { return "Start at login needs the built Swarm.app (run macapp/build.sh)." }
        return LoginItemBridge.set(enabled)
    }

    static var isInApplications: Bool {
        return Bundle.main.bundleURL.path.hasPrefix("/Applications/")
    }
}
