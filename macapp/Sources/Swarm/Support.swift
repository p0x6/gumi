import Cocoa

/// Run a block on the main thread, from any thread.
/// (All hops to the UI go through these two functions; see NOTES.md §A1 for the fallback.)
func onMain(_ block: @escaping @MainActor @Sendable () -> Void) {
    Task { @MainActor in
        block()
    }
}

/// Run a block on the main thread after a delay. Works while the app is terminating
/// and while a menu is open (a plain Timer would not fire then).
func onMainAfter(_ seconds: Double, _ block: @escaping @MainActor @Sendable () -> Void) {
    let nanos: UInt64 = UInt64(max(0.0, seconds) * 1_000_000_000.0)
    Task { @MainActor in
        _ = try? await Task.sleep(nanoseconds: nanos)
        block()
    }
}

/// A JSON object carried between threads.
struct JSONBox: @unchecked Sendable {
    let value: [String: Any]?
}

/// Collects bytes from a pipe and hands back whole lines.
final class LineSplitter: @unchecked Sendable {
    private var buffer: Data = Data()

    func feed(_ data: Data) -> [String] {
        buffer.append(data)
        var lines: [String] = []
        while let newline = buffer.firstIndex(of: 0x0A) {
            let lineData: Data = buffer.subdata(in: buffer.startIndex..<newline)
            buffer.removeSubrange(buffer.startIndex...newline)
            lines.append(LineSplitter.text(lineData))
        }
        if buffer.count > 65_536 {
            lines.append(contentsOf: flush())
        }
        return lines
    }

    func flush() -> [String] {
        if buffer.isEmpty { return [] }
        let line: String = LineSplitter.text(buffer)
        buffer = Data()
        return [line]
    }

    private static func text(_ data: Data) -> String {
        var s: String = String(decoding: data, as: UTF8.self)
        if s.hasSuffix("\r") { s.removeLast() }
        return s
    }
}

/// The service's output, kept in ~/Library/Logs/Swarm/. Two files of at most
/// 512 KB each (current and previous), so about the last 1 MB is kept.
/// Only lines printed by the service (and by nothing else) are written.
final class LogFile: @unchecked Sendable {
    let directory: URL
    let url: URL
    private let previousURL: URL
    private let lock: NSLock = NSLock()
    private var handle: FileHandle?
    private var size: UInt64 = 0
    private var recent: [String] = []
    private let maxBytes: UInt64 = 512 * 1024
    private let maxRecent: Int = 200

    init() {
        let home: URL = FileManager.default.homeDirectoryForCurrentUser
        directory = home.appendingPathComponent("Library/Logs/Swarm", isDirectory: true)
        url = directory.appendingPathComponent("service.log")
        previousURL = directory.appendingPathComponent("service.previous.log")
    }

    func append(_ line: String) {
        lock.lock()
        defer { lock.unlock() }
        recent.append(line)
        if recent.count > maxRecent {
            recent.removeFirst(recent.count - maxRecent)
        }
        guard let data: Data = (line + "\n").data(using: .utf8) else { return }
        if handle == nil { openFile() }
        guard let h: FileHandle = handle else { return }
        do {
            try h.write(contentsOf: data)
            size += UInt64(data.count)
        } catch {
            handle = nil
            return
        }
        if size > maxBytes { rotate() }
    }

    /// The last `count` lines seen since the app started.
    func tail(_ count: Int) -> [String] {
        lock.lock()
        defer { lock.unlock() }
        return Array(recent.suffix(count))
    }

    func clearRecent() {
        lock.lock()
        recent.removeAll()
        lock.unlock()
    }

    private func openFile() {
        let fm: FileManager = FileManager.default
        try? fm.createDirectory(at: directory, withIntermediateDirectories: true, attributes: nil)
        if !fm.fileExists(atPath: url.path) {
            _ = fm.createFile(atPath: url.path, contents: nil, attributes: nil)
        }
        guard let h: FileHandle = FileHandle(forWritingAtPath: url.path) else { return }
        do {
            size = try h.seekToEnd()
            handle = h
        } catch {
            handle = nil
        }
    }

    private func rotate() {
        let fm: FileManager = FileManager.default
        if let h: FileHandle = handle { try? h.close() }
        handle = nil
        size = 0
        try? fm.removeItem(at: previousURL)
        try? fm.moveItem(at: url, to: previousURL)
    }
}

/// Small helpers for windows and alerts.
@MainActor
enum UI {
    static func label(_ text: String, size: CGFloat = 13, bold: Bool = false) -> NSTextField {
        let field: NSTextField = NSTextField(wrappingLabelWithString: text)
        field.font = bold ? NSFont.boldSystemFont(ofSize: size) : NSFont.systemFont(ofSize: size)
        field.isSelectable = false
        field.translatesAutoresizingMaskIntoConstraints = false
        return field
    }

    static func button(_ title: String, target: AnyObject, action: Selector) -> NSButton {
        let button: NSButton = NSButton(title: title, target: target, action: action)
        button.translatesAutoresizingMaskIntoConstraints = false
        return button
    }

    /// A read-only scrolling text area. Returns the scroll view and the text view inside it.
    static func logView() -> (NSScrollView, NSTextView?) {
        let scroll: NSScrollView = NSTextView.scrollableTextView()
        scroll.translatesAutoresizingMaskIntoConstraints = false
        scroll.borderType = .bezelBorder
        let text: NSTextView? = scroll.documentView as? NSTextView
        text?.isEditable = false
        text?.isSelectable = true
        text?.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        text?.textContainerInset = NSSize(width: 4, height: 4)
        return (scroll, text)
    }

    static func setText(_ textView: NSTextView?, _ string: String) {
        guard let tv: NSTextView = textView else { return }
        tv.string = string
        tv.scrollToEndOfDocument(nil)
    }

    @discardableResult
    static func alert(_ title: String, _ text: String, buttons: [String] = ["OK"], style: NSAlert.Style = .informational) -> Int {
        NSApp.activate(ignoringOtherApps: true)
        let alert: NSAlert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        alert.alertStyle = style
        for name: String in buttons {
            alert.addButton(withTitle: name)
        }
        let response: NSApplication.ModalResponse = alert.runModal()
        // First button = 1000, second = 1001, ...
        return response.rawValue - NSApplication.ModalResponse.alertFirstButtonReturn.rawValue
    }
}
