import Cocoa

/// Starts, watches and stops the Python service, and polls its status.
@MainActor
final class ServiceController: NSObject {
    enum Phase {
        case idle          // nothing running, nothing asked yet
        case needsFolder   // the project folder is not known
        case needsSetup    // the folder is known but ./setup.sh has not been run
        case starting      // launched (or probing a running service), not ready yet
        case running       // the control API answers
        case failed        // the service stopped or could not start
        case stopping      // the user asked to stop or quit
    }

    private(set) var phase: Phase = .idle
    private(set) var failureText: String = ""
    private(set) var retryPending: Bool = false
    private(set) var control: ControlInfo?
    private(set) var status: ServiceStatus?
    private(set) var folder: URL?
    let log: LogFile = LogFile()

    /// Called on the main thread whenever anything above changes.
    var onChange: (() -> Void)?
    /// Called with the service's stored "start_at_login" value whenever it is read.
    var onStartAtLogin: ((Bool) -> Void)?

    private var process: Process?
    private var stdinPipe: Pipe?
    private var client: ServiceClient?
    private var timer: Timer?
    private var generation: Int = 0       // one per start attempt
    private var retryIndex: Int = 0
    private var retryToken: Int = 0
    private var launchedAt: Date = Date()
    private var runningSince: Date?
    private var tickCount: Int = 0
    private var pollFailures: Int = 0
    private var stopCompletion: (@MainActor @Sendable () -> Void)?

    private let retryDelays: [Double] = [2, 5, 15]
    private let startTimeout: TimeInterval = 120

    var ownsChild: Bool { return process != nil }

    // MARK: - Phases set from outside

    func markNeedsFolder() { setIdlePhase(.needsFolder) }
    func markNeedsSetup(folder: URL) {
        self.folder = folder
        setIdlePhase(.needsSetup)
    }

    private func setIdlePhase(_ newPhase: Phase) {
        guard process == nil else { return }
        retryToken += 1
        retryPending = false
        control = nil
        client = nil
        status = nil
        phase = newPhase
        onChange?()
    }

    // MARK: - Start

    func start(folder: URL) {
        guard process == nil else { return }
        self.folder = folder
        retryIndex = 0
        startTimerIfNeeded()
        beginStart()
    }

    /// "Try again" after a failure.
    func retryNow() {
        guard process == nil, folder != nil else { return }
        if phase == .starting || phase == .stopping { return }
        retryIndex = 0
        beginStart()
    }

    private func startTimerIfNeeded() {
        if timer != nil { return }
        let t: Timer = Timer(timeInterval: 1.0, target: self, selector: #selector(tick(_:)), userInfo: nil, repeats: true)
        RunLoop.main.add(t, forMode: RunLoop.Mode.common)
        timer = t
    }

    private func beginStart() {
        generation += 1
        retryToken += 1
        retryPending = false
        let gen: Int = generation
        control = nil
        client = nil
        status = nil
        runningSince = nil
        pollFailures = 0
        failureText = ""
        launchedAt = Date()
        phase = .starting
        onChange?()

        // Is a service already running (for example started from Terminal)? Then attach to it.
        guard let info: ControlInfo = Contract.readControlFile(), let pid: Int32 = info.pid, Contract.pidAlive(pid) else {
            launchChild()
            return
        }
        let probe: ServiceClient = ServiceClient(info: info)
        probe.get(Contract.statusPath) { [weak self] (box: JSONBox) in
            guard let me: ServiceController = self else { return }
            guard me.generation == gen, me.phase == .starting, me.process == nil else { return }
            if box.value != nil {
                me.becomeRunning(info)
            } else {
                me.launchChild()
            }
        }
    }

    private func launchChild() {
        guard let folder: URL = folder else { return }
        let gen: Int = generation
        let log: LogFile = self.log
        log.clearRecent()

        let proc: Process = Process()
        proc.executableURL = folder.appendingPathComponent(Contract.launcherName)
        proc.arguments = Contract.launchArguments
        proc.currentDirectoryURL = folder
        proc.environment = Contract.childEnvironment()

        let inPipe: Pipe = Pipe()
        let outPipe: Pipe = Pipe()
        let errPipe: Pipe = Pipe()
        proc.standardInput = inPipe
        proc.standardOutput = outPipe
        proc.standardError = errPipe

        let outLines: LineSplitter = LineSplitter()
        outPipe.fileHandleForReading.readabilityHandler = { [weak self] (handle: FileHandle) in
            let data: Data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                for line: String in outLines.flush() { log.append(line) }
                return
            }
            for line: String in outLines.feed(data) {
                if let info: ControlInfo = Contract.parseControlLine(line) {
                    // The token is a secret: it is not written to the log.
                    log.append("CONTROL port \(info.port)")
                    onMain { [weak self] in
                        self?.childAnnounced(info, generation: gen)
                    }
                } else {
                    log.append(line)
                }
            }
        }

        let errLines: LineSplitter = LineSplitter()
        errPipe.fileHandleForReading.readabilityHandler = { (handle: FileHandle) in
            let data: Data = handle.availableData
            if data.isEmpty {
                handle.readabilityHandler = nil
                for line: String in errLines.flush() { log.append(line) }
                return
            }
            for line: String in errLines.feed(data) { log.append(line) }
        }

        proc.terminationHandler = { [weak self] (finished: Process) in
            let code: Int32 = finished.terminationStatus
            onMain { [weak self] in
                self?.childExited(code: code, generation: gen)
            }
        }

        do {
            try proc.run()
        } catch {
            outPipe.fileHandleForReading.readabilityHandler = nil
            errPipe.fileHandleForReading.readabilityHandler = nil
            fail("Could not start the service: \(error.localizedDescription)")
            return
        }
        process = proc
        stdinPipe = inPipe
        launchedAt = Date()
    }

    private func childAnnounced(_ info: ControlInfo, generation gen: Int) {
        guard gen == generation, phase == .starting else { return }
        // The pid in control.json is the service's own; keep it if the file is already there.
        var full: ControlInfo = info
        if let fromFile: ControlInfo = Contract.readControlFile(), fromFile.port == info.port, fromFile.token == info.token {
            full = fromFile
        }
        becomeRunning(full)
    }

    private func becomeRunning(_ info: ControlInfo) {
        control = info
        client = ServiceClient(info: info)
        runningSince = Date()
        pollFailures = 0
        tickCount = 0
        phase = .running
        onChange?()
        pollNow()
    }

    // MARK: - Watching

    @objc private func tick(_ sender: Timer) {
        tickCount += 1
        switch phase {
        case .starting:
            guard process != nil else { return }
            // Fallback if the CONTROL line was missed: a fresh control.json from a live process.
            if let info: ControlInfo = Contract.readControlFile(), let pid: Int32 = info.pid, Contract.pidAlive(pid),
               let modified: Date = Contract.controlFileModified(), modified >= launchedAt.addingTimeInterval(-1) {
                becomeRunning(info)
                return
            }
            if Date().timeIntervalSince(launchedAt) > startTimeout {
                failureText = "The service did not become ready within two minutes."
                if let pipe: Pipe = stdinPipe {
                    try? pipe.fileHandleForWriting.close()
                }
                killChild(SIGKILL)   // childExited() then reports the failure and schedules the retry
            }
        case .running:
            if tickCount % 2 == 0 { pollNow() }
        default:
            break
        }
    }

    /// Ask for the status now (also used after wake and after a command).
    func pollNow() {
        guard phase == .running, let client: ServiceClient = client else { return }
        let gen: Int = generation
        client.get(Contract.statusPath) { [weak self] (box: JSONBox) in
            guard let me: ServiceController = self else { return }
            guard me.generation == gen, me.phase == .running else { return }
            me.handleStatus(box.value)
        }
        // Normally the status includes the settings. If it does not, ask for them now and then.
        if let known: ServiceStatus = status, known.startAtLogin == nil, tickCount % 6 == 0 {
            client.get(Contract.settingsPath) { [weak self] (box: JSONBox) in
                guard let me: ServiceController = self else { return }
                guard me.generation == gen, me.phase == .running else { return }
                if let json: [String: Any] = box.value, let stored: Bool = Contract.startAtLogin(inSettings: json) {
                    me.onStartAtLogin?(stored)
                }
            }
        }
    }

    private func handleStatus(_ json: [String: Any]?) {
        if let json: [String: Any] = json {
            pollFailures = 0
            let parsed: ServiceStatus = Contract.parseStatus(json)
            status = parsed
            onChange?()
            if let stored: Bool = parsed.startAtLogin {
                onStartAtLogin?(stored)
            }
            return
        }
        pollFailures += 1
        if pollFailures == 3 {
            if process == nil {
                // We were attached to a service we did not start, and it has gone.
                fail("The Swarm service that was already running has stopped.")
            } else {
                status = nil
                onChange?()
            }
        }
    }

    private func childExited(code: Int32, generation gen: Int) {
        guard gen == generation else { return }
        process = nil
        stdinPipe = nil
        if phase == .stopping {
            finishStop()
            return
        }
        if let since: Date = runningSince, Date().timeIntervalSince(since) > 60 {
            retryIndex = 0   // it ran properly for a while: start the back-off again
        }
        let text: String = failureText.isEmpty ? "The service stopped unexpectedly (exit code \(code))." : failureText
        fail(text)
    }

    /// Record a failure and retry after 2 s, 5 s, 15 s; then wait for the user.
    private func fail(_ text: String) {
        failureText = text
        control = nil
        client = nil
        status = nil
        runningSince = nil
        phase = .failed
        retryToken += 1
        if retryIndex < retryDelays.count {
            let delay: Double = retryDelays[retryIndex]
            retryIndex += 1
            retryPending = true
            let token: Int = retryToken
            onMainAfter(delay) { [weak self] in
                guard let me: ServiceController = self else { return }
                guard me.retryToken == token, me.phase == .failed, me.process == nil else { return }
                me.beginStart()
            }
        } else {
            retryPending = false
        }
        onChange?()
    }

    // MARK: - Commands

    func command(_ path: String) {
        guard let client: ServiceClient = client else { return }
        client.post(path) { [weak self] (box: JSONBox) in
            self?.pollNow()
        }
    }

    func postSettings(_ body: [String: Any]) {
        guard let client: ServiceClient = client else { return }
        client.post(Contract.settingsPath, body: body) { (box: JSONBox) in }
    }

    // MARK: - Stop

    /// Stop the service: close its stdin, SIGTERM after 3 s, SIGKILL after 8 s.
    /// `completion` runs on the main thread when it has gone.
    func stop(completion: @escaping @MainActor @Sendable () -> Void) {
        retryToken += 1
        retryPending = false
        if phase == .stopping {
            let previous: (@MainActor @Sendable () -> Void)? = stopCompletion
            stopCompletion = {
                previous?()
                completion()
            }
            return
        }
        let attachedPid: Int32? = control?.pid
        let hadControl: Bool = control != nil
        control = nil
        client = nil
        status = nil

        if process != nil {
            phase = .stopping
            stopCompletion = completion
            onChange?()
            if let pipe: Pipe = stdinPipe {
                try? pipe.fileHandleForWriting.close()
            }
            let gen: Int = generation
            onMainAfter(3) { [weak self] in self?.escalate(SIGTERM, generation: gen, alsoPid: attachedPid) }
            onMainAfter(8) { [weak self] in self?.escalate(SIGKILL, generation: gen, alsoPid: attachedPid) }
            onMainAfter(11) { [weak self] in
                guard let me: ServiceController = self else { return }
                if me.generation == gen, me.phase == .stopping { me.finishStop() }
            }
            return
        }

        if hadControl, let pid: Int32 = attachedPid, Contract.pidAlive(pid) {
            // Attached to a service started elsewhere: there is no stdin to close, so signal it.
            phase = .stopping
            stopCompletion = completion
            onChange?()
            _ = kill(pid, SIGTERM)
            waitForExit(pid: pid, checksLeft: 16)   // 16 x 0.5 s = 8 s, then SIGKILL
            return
        }

        phase = .idle
        onChange?()
        onMain(completion)   // always later, never before stop() returns
    }

    private func escalate(_ signalNumber: Int32, generation gen: Int, alsoPid: Int32?) {
        guard gen == generation, phase == .stopping else { return }
        killChild(signalNumber)
        // If the launcher did not `exec`, the service itself has another pid (from control.json).
        if let pid: Int32 = alsoPid, Contract.pidAlive(pid) {
            _ = kill(pid, signalNumber)
        }
    }

    private func killChild(_ signalNumber: Int32) {
        guard let proc: Process = process, proc.isRunning else { return }
        _ = kill(proc.processIdentifier, signalNumber)
    }

    private func waitForExit(pid: Int32, checksLeft: Int) {
        guard phase == .stopping else { return }
        if !Contract.pidAlive(pid) {
            finishStop()
            return
        }
        if checksLeft <= 0 {
            _ = kill(pid, SIGKILL)
            onMainAfter(0.5) { [weak self] in self?.finishStop() }
            return
        }
        onMainAfter(0.5) { [weak self] in
            self?.waitForExit(pid: pid, checksLeft: checksLeft - 1)
        }
    }

    private func finishStop() {
        guard phase == .stopping else { return }
        process = nil
        stdinPipe = nil
        phase = .idle
        let done: (@MainActor @Sendable () -> Void)? = stopCompletion
        stopCompletion = nil
        onChange?()
        done?()
    }

    /// Last resort while the app is exiting: make sure no child is left behind.
    func killImmediately() {
        if let pipe: Pipe = stdinPipe {
            try? pipe.fileHandleForWriting.close()
        }
        if let proc: Process = process, proc.isRunning {
            _ = kill(proc.processIdentifier, SIGKILL)
        }
    }
}
