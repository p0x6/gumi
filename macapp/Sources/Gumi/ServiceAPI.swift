import Cocoa

// Everything the app knows about the Python service's contract lives in this file:
// how it is launched, where control.json is, the URLs, the header, and the JSON keys.
// See ../../node/CONTROL_API.md (authoritative).

/// Where the running service listens, and the secret that every request must carry.
struct ControlInfo: Sendable, Equatable {
    let port: Int
    let token: String
    let pid: Int32?
}

/// What the app uses from GET /api/status. Every field is optional or has a default.
struct ServiceStatus: Sendable {
    var state: String = "unknown"
    var stateDetail: String = ""
    var name: String = ""
    var layerFirst: Int? = nil
    var layerLast: Int? = nil
    var awdl: String = "unknown"
    var awdlHelper: String = "unknown"
    var networkName: String? = nil
    var members: Int? = nil
    var online: Int? = nil
    var tokensPerSecond: Double? = nil
    var warnings: [String] = []
    var busy: Bool = false
    var apiAddress: String? = nil
    var startAtLogin: Bool? = nil
}

enum Contract {
    /// Runs `gumi` with the code in the project folder. (Later: the installed `gumi` command.)
    static let launcherName: String = "scripts/dev"
    static let launchArguments: [String] = ["app-serve", "--foreground"]
    static let controlLinePrefix: String = "CONTROL "
    static let tokenHeader: String = "X-Gumi-Token"
    static let host: String = "127.0.0.1"
    static let startAtLoginKey: String = "start_at_login"

    static let statusPath: String = "/api/status"
    static let settingsPath: String = "/api/settings"
    static let pausePath: String = "/api/pause"
    static let resumePath: String = "/api/resume"
    static let startPath: String = "/api/start"
    static let stopPath: String = "/api/stop"

    /// $GUMI_HOME, default ~/.gumi
    static func gumiHome() -> URL {
        if let custom: String = ProcessInfo.processInfo.environment["GUMI_HOME"], !custom.isEmpty {
            let expanded: String = (custom as NSString).expandingTildeInPath
            return URL(fileURLWithPath: expanded, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".gumi", isDirectory: true)
    }

    static func controlFileURL() -> URL {
        return gumiHome().appendingPathComponent("control.json")
    }

    /// PATH for the service and for setup.sh: the app's own PATH plus the usual places.
    static func childEnvironment() -> [String: String] {
        var env: [String: String] = ProcessInfo.processInfo.environment
        let extra: String = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
        if let path: String = env["PATH"], !path.isEmpty {
            env["PATH"] = path + ":" + extra
        } else {
            env["PATH"] = extra
        }
        return env
    }

    static func controlInfo(from object: [String: Any]) -> ControlInfo? {
        guard let port: Int = intValue(object["port"]), port > 0, port < 65_536 else { return nil }
        guard let token: String = object["token"] as? String, !token.isEmpty else { return nil }
        var pid: Int32? = nil
        if let p: Int = intValue(object["pid"]), p > 1, p < Int(Int32.max) {
            pid = Int32(p)
        }
        return ControlInfo(port: port, token: token, pid: pid)
    }

    /// Parses `CONTROL {"port":N,"token":"<hex>"}`. Returns nil for any other line.
    static func parseControlLine(_ line: String) -> ControlInfo? {
        guard line.hasPrefix(controlLinePrefix) else { return nil }
        let jsonText: String = String(line.dropFirst(controlLinePrefix.count))
        guard let data: Data = jsonText.data(using: .utf8) else { return nil }
        guard let object: [String: Any] = jsonObject(data) else { return nil }
        return controlInfo(from: object)
    }

    static func readControlFile() -> ControlInfo? {
        guard let data: Data = try? Data(contentsOf: controlFileURL()) else { return nil }
        guard let object: [String: Any] = jsonObject(data) else { return nil }
        return controlInfo(from: object)
    }

    static func controlFileModified() -> Date? {
        let attributes: [FileAttributeKey: Any]? = try? FileManager.default.attributesOfItem(atPath: controlFileURL().path)
        return attributes?[FileAttributeKey.modificationDate] as? Date
    }

    static func pidAlive(_ pid: Int32) -> Bool {
        if pid <= 1 { return false }
        if kill(pid, 0) == 0 { return true }
        return errno == EPERM
    }

    static func baseURLString(_ info: ControlInfo) -> String {
        return "http://\(host):\(info.port)"
    }

    static func dashboardURL(_ info: ControlInfo) -> URL? {
        return URL(string: baseURLString(info) + "/#token=" + info.token)
    }

    /// True for pages of the local dashboard, and for nothing else.
    static func isDashboardURL(_ url: URL, _ info: ControlInfo) -> Bool {
        guard let scheme: String = url.scheme?.lowercased(), scheme == "http" else { return false }
        guard let urlHost: String = url.host, urlHost == host else { return false }
        return url.port == info.port
    }

    static func jsonObject(_ data: Data) -> [String: Any]? {
        guard let parsed: Any = try? JSONSerialization.jsonObject(with: data, options: []) else { return nil }
        return parsed as? [String: Any]
    }

    static func intValue(_ value: Any?) -> Int? {
        if let number: NSNumber = value as? NSNumber { return number.intValue }
        return nil
    }

    static func doubleValue(_ value: Any?) -> Double? {
        if let number: NSNumber = value as? NSNumber { return number.doubleValue }
        return nil
    }

    /// A count that may arrive as a number or as a list.
    static func countValue(_ value: Any?) -> Int? {
        if let list: [Any] = value as? [Any] { return list.count }
        return intValue(value)
    }

    static func parseStatus(_ json: [String: Any]) -> ServiceStatus {
        var s: ServiceStatus = ServiceStatus()
        if let state: String = json["state"] as? String { s.state = state }
        if let detail: String = json["state_detail"] as? String { s.stateDetail = detail }
        if let busy: Bool = json["busy"] as? Bool { s.busy = busy }

        if let me: [String: Any] = json["me"] as? [String: Any] {
            if let name: String = me["name"] as? String { s.name = name }
            if let layers: [Any] = me["layers"] as? [Any], layers.count >= 2 {
                s.layerFirst = intValue(layers[0])
                s.layerLast = intValue(layers[1])
            }
            if let awdl: String = me["awdl"] as? String { s.awdl = awdl }
            if let helper: String = me["awdl_helper"] as? String { s.awdlHelper = helper }
        }

        if let network: [String: Any] = json["network"] as? [String: Any] {
            s.networkName = network["name"] as? String
            s.members = countValue(network["members"])
            s.online = countValue(network["online"])
        }

        if let last: [String: Any] = json["last_answer"] as? [String: Any] {
            s.tokensPerSecond = doubleValue(last["tokens_per_s"])
        }

        if let warnings: [Any] = json["warnings"] as? [Any] {
            for item: Any in warnings {
                if let w: [String: Any] = item as? [String: Any], let text: String = w["text"] as? String, !text.isEmpty {
                    s.warnings.append(text)
                } else if let text: String = item as? String, !text.isEmpty {
                    s.warnings.append(text)
                }
            }
        }

        // The address other programs on this Mac can use (OpenAI-style API), if the service says.
        if let api: [String: Any] = json["api"] as? [String: Any] {
            for key: String in ["openai_url", "url", "base_url"] {
                if let url: String = api[key] as? String, !url.isEmpty {
                    s.apiAddress = url
                    break
                }
            }
        }

        // The status carries a copy of the settings; the app only needs one of them.
        s.startAtLogin = startAtLogin(inSettings: json)
        return s
    }

    /// Reads "start_at_login" from the answer of GET /api/settings ({"settings": {...}}),
    /// from a status that embeds the settings, or from a flat object.
    static func startAtLogin(inSettings json: [String: Any]) -> Bool? {
        if let settings: [String: Any] = json["settings"] as? [String: Any] {
            return settings[startAtLoginKey] as? Bool
        }
        return json[startAtLoginKey] as? Bool
    }

    /// The first line of the menu, in plain words.
    static func summary(_ s: ServiceStatus) -> String {
        var parts: [String] = [stateWords(s.state)]
        if let a: Int = s.layerFirst, let b: Int = s.layerLast {
            parts.append("layers \(a)\u{2013}\(b)")
        }
        if s.state == "serving", let rate: Double = s.tokensPerSecond, rate > 0 {
            parts.append(String(format: "%.1f tok/s", rate))
        }
        return parts.joined(separator: " \u{00B7} ")
    }

    static func stateWords(_ state: String) -> String {
        switch state {
        case "not_set_up": return "Not set up yet"
        case "stopped": return "Stopped"
        case "starting": return "Starting"
        case "waiting_for_peers": return "Waiting for the other Macs"
        case "loading": return "Loading the model"
        case "serving": return "Serving"
        case "standby": return "Standing by"
        case "paused": return "Paused"
        case "ineligible": return "Not serving right now"
        case "error": return "Problem"
        default: return state.replacingOccurrences(of: "_", with: " ").capitalized
        }
    }

    /// The second line of the menu, or nil when this Mac is in no network.
    static func networkSummary(_ s: ServiceStatus) -> String? {
        guard let name: String = s.networkName else { return nil }
        if let online: Int = s.online, let members: Int = s.members {
            let noun: String = members == 1 ? "Mac" : "Macs"
            return "\(name) \u{00B7} \(online) of \(members) \(noun) online"
        }
        return name
    }
}

/// Talks to the service's JSON API on 127.0.0.1. Results arrive on the main thread.
final class ServiceClient: @unchecked Sendable {
    let info: ControlInfo
    private let session: URLSession

    init(info: ControlInfo) {
        self.info = info
        let config: URLSessionConfiguration = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 4
        config.timeoutIntervalForResource = 8
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.connectionProxyDictionary = [:]   // never through a proxy
        session = URLSession(configuration: config)
    }

    deinit {
        session.finishTasksAndInvalidate()
    }

    func get(_ path: String, completion: @escaping @MainActor @Sendable (JSONBox) -> Void) {
        send(method: "GET", path: path, body: nil, completion: completion)
    }

    func post(_ path: String, body: [String: Any] = [:], completion: @escaping @MainActor @Sendable (JSONBox) -> Void) {
        send(method: "POST", path: path, body: body, completion: completion)
    }

    /// The completion receives the decoded JSON object, or a box holding nil on any failure.
    private func send(method: String, path: String, body: [String: Any]?, completion: @escaping @MainActor @Sendable (JSONBox) -> Void) {
        guard let url: URL = URL(string: Contract.baseURLString(info) + path) else {
            onMain { completion(JSONBox(value: nil)) }
            return
        }
        var request: URLRequest = URLRequest(url: url)
        request.httpMethod = method
        request.setValue(info.token, forHTTPHeaderField: Contract.tokenHeader)
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        // URLSession sets "Host: 127.0.0.1:<port>" from the URL.
        if let body: [String: Any] = body {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = (try? JSONSerialization.data(withJSONObject: body, options: [])) ?? Data("{}".utf8)
        }
        let task: URLSessionDataTask = session.dataTask(with: request) { (data: Data?, response: URLResponse?, error: Error?) in
            var result: [String: Any]? = nil
            if error == nil, let http: HTTPURLResponse = response as? HTTPURLResponse, http.statusCode >= 200, http.statusCode < 300 {
                if let data: Data = data, let object: [String: Any] = Contract.jsonObject(data) {
                    result = object
                } else {
                    result = [:]   // success with an empty or non-object body
                }
            }
            let box: JSONBox = JSONBox(value: result)
            onMain { completion(box) }
        }
        task.resume()
    }
}
