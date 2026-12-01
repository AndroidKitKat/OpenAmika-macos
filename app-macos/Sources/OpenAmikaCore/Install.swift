// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// The OpenAmika folder the app manages: where launch.py, settings.json and the logs are, and what settings.json says
// about her services (their health URLs and ports). Parsed once at the boundary; the rest of the app trusts it.
import Foundation

/// An OpenAmika folder on disk: the checkout the app was built from, or the one chosen in the app.
public struct InstallFolder: Equatable, Sendable {
    public let root: URL

    public init(root: URL) {
        self.root = root.standardizedFileURL
    }

    public func file(_ path: String) -> URL { root.appendingPathComponent(path) }
    public var launcher: URL { file("launch.py") }
    public var settings: URL { file("settings.json") }
    public var logs: URL { file("logs") }
    public var instanceRecord: URL { file("logs/instance.json") }
    public var preflight: URL { file("logs/preflight.json") }
    public var launcherLog: URL { file("logs/launcher.log") }
    public var appLog: URL { file("logs/app.log") }
    public var setupCore: URL { file("scripts/setup_macos.sh") }
    public var setupVoice: URL { file("scripts/setup_tts.py") }
}

/// Why a folder cannot run her yet.
public enum InstallProblem: Error, Equatable, Sendable {
    case missingFolder(String)
    case notOpenAmika(String)
    case notSetUp
    case unreadableSettings(String)
    case missingBrainPython(String)

    public var message: String {
        switch self {
        case .missingFolder(let path): return "The OpenAmika folder \(path) does not exist."
        case .notOpenAmika(let path): return "\(path) is not an OpenAmika folder: it has no launch.py."
        case .notSetUp: return "OpenAmika is not set up in this folder yet: settings.json is missing."
        case .unreadableSettings(let why): return "settings.json cannot be read: \(why)"
        case .missingBrainPython(let path):
            return "The Python environment settings.json names is missing: \(path)."
        }
    }

    /// The core setup (scripts/setup_macos.sh) makes settings.json and the environments.
    public var setupFixes: Bool {
        switch self {
        case .notSetUp, .missingBrainPython: return true
        case .missingFolder, .notOpenAmika, .unreadableSettings: return false
        }
    }
}

/// How a health URL says "up" (launch.py Service.is_up).
public enum HealthExpectation: Equatable, Sendable {
    case anyJSON           // any JSON answer
    case app               // {"app": "OpenAmika"}
    case ok                // {"ok": true}
}

public struct ServiceSpec: Equatable, Sendable {
    public let name: String
    public let health: URL
    public let expectation: HealthExpectation
    public let core: Bool

    public init(name: String, health: URL, expectation: HealthExpectation, core: Bool) {
        self.name = name
        self.health = health
        self.expectation = expectation
        self.core = core
    }

    public var log: String { "logs/\(name).log" }
}

/// A folder that is set up: what the app starts, watches and opens.
public struct Install: Equatable, Sendable {
    public let folder: InstallFolder
    public let brainPython: URL
    public let chatPort: Int
    public let services: [ServiceSpec]       // in launch.py's start order
    public let ports: [Int]                  // every port of hers; free again once she has stopped

    /// The address her pages use (launch.py opens http://localhost:<chat_port>).
    public var base: URL { URL(string: "http://localhost:\(chatPort)")! }
    public var page: URL { base.appendingPathComponent("use") }
}

public enum Settings {
    static let smartHome: Set<String> = ["mqtt", "zigbee2mqtt"]   // held back until the IoT statement is accepted

    /// A path from settings.json as macOS reads it (launch.py PosixHost.native_path, macos_lib.sh oa_native): Windows
    /// separators, a venv's Scripts\python.exe as its bin/python, relative to the folder.
    public static func nativePath(_ text: String, root: URL) -> URL {
        var path = text.replacingOccurrences(of: "\\", with: "/")
        if let range = path.range(of: #"(^|/)Scripts/pythonw?(\.exe)?$"#, options: [.regularExpression, .caseInsensitive]) {
            let lead = path[range].hasPrefix("/") ? "/" : ""
            path.replaceSubrange(range, with: lead + "bin/python")
        }
        return path.hasPrefix("/") ? URL(fileURLWithPath: path) : root.appendingPathComponent(path)
    }

    /// settings.json (launch.py core_services, configured_services, embedder_settings, vision_settings) as an Install.
    public static func parse(_ data: Data, folder: InstallFolder) -> Result<Install, InstallProblem> {
        var bytes = data
        if bytes.starts(with: [0xEF, 0xBB, 0xBF]) { bytes.removeFirst(3) }
        let object: [String: Any]
        do {
            guard let parsed = try JSONSerialization.jsonObject(with: bytes) as? [String: Any] else {
                return .failure(.unreadableSettings("it is not a JSON object"))
            }
            object = parsed
        } catch {
            return .failure(.unreadableSettings("it is not valid JSON"))
        }
        func int(_ value: Any?, _ fallback: Int) -> Int {
            if let number = value as? NSNumber { return number.intValue }
            if let text = value as? String, let number = Int(text) { return number }
            return fallback
        }
        guard let brain = object["brain_python"] as? String, !brain.trimmingCharacters(in: .whitespaces).isEmpty else {
            return .failure(.unreadableSettings("it names no brain_python"))
        }
        let chat = int(object["chat_port"], 53000)
        let brainPort = int(object["brain_port"], 5202)
        let messengers = int(object["messengers_port"], 5215)
        func local(_ port: Int, _ path: String) -> URL { URL(string: "http://127.0.0.1:\(port)\(path)")! }

        var services: [ServiceSpec] = []
        var ports: [Int] = []
        for (name, raw) in (object["services"] as? [String: Any] ?? [:]).sorted(by: { $0.key < $1.key }) {
            guard let spec = raw as? [String: Any], (spec["enabled"] as? Bool) ?? true, spec["command"] != nil,
                  !smartHome.contains(name), let text = spec["health"] as? String, let url = URL(string: text),
                  url.host != nil else { continue }
            services.append(ServiceSpec(name: name, health: url, expectation: .anyJSON, core: false))
            if let port = url.port { ports.append(port) }
        }
        if let embedder = object["embedder"] as? [String: Any], !embedder.isEmpty {
            let port = int(embedder["port"], 8011)
            services.append(ServiceSpec(name: "embedder", health: local(port, "/health"), expectation: .ok, core: true))
            ports.append(port)
        }
        services.append(ServiceSpec(name: "brain", health: local(brainPort, "/api/evo/health"), expectation: .app,
                                    core: true))
        if let vision = object["vision"] as? [String: Any], !vision.isEmpty, (vision["enabled"] as? Bool) ?? true {
            let port = int(vision["port"], 8014)
            services.append(ServiceSpec(name: "vision", health: local(port, "/api/health"), expectation: .ok, core: true))
            ports.append(port)
        }
        services.append(ServiceSpec(name: "speech", health: local(chat, "/health"), expectation: .app, core: true))
        services.append(ServiceSpec(name: "messengers", health: local(messengers, "/health"), expectation: .app,
                                    core: true))
        ports += [brainPort, chat, messengers]
        return .success(Install(folder: folder, brainPython: nativePath(brain, root: folder.root), chatPort: chat,
                                services: services, ports: Array(Set(ports)).sorted()))
    }

    /// The folder as the app finds it: an OpenAmika folder with settings.json and the brain's Python.
    public static func inspect(_ folder: InstallFolder,
                               exists: (URL) -> Bool = { FileManager.default.fileExists(atPath: $0.path) },
                               read: (URL) -> Data? = { try? Data(contentsOf: $0) }) -> Result<Install, InstallProblem> {
        guard exists(folder.root) else { return .failure(.missingFolder(folder.root.path)) }
        guard exists(folder.launcher) else { return .failure(.notOpenAmika(folder.root.path)) }
        guard let data = read(folder.settings) else { return .failure(.notSetUp) }
        let parsed = parse(data, folder: folder)
        if case .success(let install) = parsed, !exists(install.brainPython) {
            return .failure(.missingBrainPython(install.brainPython.path))
        }
        return parsed
    }

    /// Whether a health answer means "up" (launch.py Service.is_up).
    public static func answers(_ body: Data, _ expectation: HealthExpectation) -> Bool {
        guard let object = try? JSONSerialization.jsonObject(with: body, options: .fragmentsAllowed) else {
            return false
        }
        switch expectation {
        case .anyJSON: return true
        case .app: return (object as? [String: Any])?["app"] as? String == "OpenAmika"
        case .ok: return ((object as? [String: Any])?["ok"] as? Bool) == true
        }
    }
}
