// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// One row per service while she comes up and while she runs. Two sources: each service's health URL (the truth about
// "up"), and logs/launcher.log, where launch.py writes every start, failure and late answer of the launcher the app
// started (`<date> <time> [<launcher pid>] <service>: <what happened>`).
import Foundation

public enum LauncherEvent: Equatable, Sendable {
    case started(String)
    case up(String)
    case failed(String, detail: String)      // exited, or could not start
    case late(String, detail: String)        // no answer after its timeout, still running
    case launcherFailed(String)              // launch.py itself stopped with an error
}

public enum LauncherLog {
    /// The events of the launcher with pid `launcher` in launcher.log's text (other launchers' lines are skipped).
    public static func events(_ text: String, launcher: Int32) -> [LauncherEvent] {
        let tag = "[\(launcher)] "
        var out: [LauncherEvent] = []
        for line in text.split(separator: "\n", omittingEmptySubsequences: true) {
            guard let mark = line.range(of: tag), line.distance(from: line.startIndex, to: mark.lowerBound) == 20 else {
                continue                                    // "2026-12-01 10:00:00 " is 20 characters
            }
            let message = String(line[mark.upperBound...])
            if message.hasPrefix("could not start: ") {
                out.append(.launcherFailed(String(message.dropFirst("could not start: ".count))))
                continue
            }
            guard let colon = message.range(of: ": ") else { continue }
            let name = String(message[..<colon.lowerBound])
            let what = String(message[colon.upperBound...])
            if what == "up" {
                out.append(.up(name))
            } else if what.hasPrefix("started pid ") {
                out.append(.started(name))
            } else if what.hasPrefix("exited with code ") || what.hasPrefix("could not start: ")
                        || what.hasPrefix("stopped answering") {
                out.append(.failed(name, detail: what))
            } else if what.hasPrefix("no answer after ") {
                out.append(.late(name, detail: what))
            }
        }
        return out
    }
}

public enum ServiceState: Equatable, Sendable {
    case waiting
    case starting
    case up
    case late(String)
    case failed(String)

    public var settled: Bool {
        switch self {
        case .waiting, .starting: return false
        case .up, .late, .failed: return true
        }
    }
}

public struct ServiceRow: Equatable, Sendable {
    public let name: String
    public let state: ServiceState
    public let core: Bool

    public var log: String { "logs/\(name).log" }
}

public struct Board: Equatable, Sendable {
    public let rows: [ServiceRow]

    public init(rows: [ServiceRow]) {
        self.rows = rows
    }

    /// Before anything answers: every expected service waits.
    public static func waiting(_ specs: [ServiceSpec]) -> Board {
        Board(rows: specs.map { ServiceRow(name: $0.name, state: .waiting, core: $0.core) })
    }

    /// The rows for `specs` (in order, then any other service the launcher started: an agent, say), from which of
    /// them answer and what the launcher said. An answer wins: a service that answers is up.
    public static func make(_ specs: [ServiceSpec], answering: Set<String>, events: [LauncherEvent]) -> Board {
        var said: [String: ServiceState] = [:]
        var order = specs.map(\.name)
        for event in events {
            let (name, state): (String, ServiceState)
            switch event {
            case .started(let service): (name, state) = (service, .starting)
            case .up(let service): (name, state) = (service, .up)
            case .failed(let service, let detail): (name, state) = (service, .failed(detail))
            case .late(let service, let detail): (name, state) = (service, .late(detail))
            case .launcherFailed: continue
            }
            if !order.contains(name) { order.append(name) }
            said[name] = state
        }
        let core = Dictionary(uniqueKeysWithValues: specs.map { ($0.name, $0.core) })
        let health = Set(specs.map(\.name))
        return Board(rows: order.map { name in
            let state: ServiceState
            if answering.contains(name) {
                state = .up
            } else if health.contains(name), said[name] == .up {
                state = .failed("stopped answering")     // the launcher saw it up; its health URL is silent now
            } else {
                state = said[name] ?? .waiting
            }
            return ServiceRow(name: name, state: state, core: core[name] ?? false)
        })
    }

    public func row(_ name: String) -> ServiceRow? { rows.first { $0.name == name } }
    public var speechUp: Bool { row("speech")?.state == .up }
    /// Every row has an outcome: up, late or failed.
    public var settled: Bool { rows.allSatisfy { $0.state.settled } }
    public var troubles: [ServiceRow] {
        rows.filter { if case .up = $0.state { return false } else { return $0.state.settled } }
    }
    public var upCount: Int { rows.filter { $0.state == .up }.count }
}

public enum RunningInstance {
    /// logs/instance.json's launcher_pid (launch.py write_instance), when it names one.
    public static func launcherPID(_ data: Data) -> Int32? {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let pid = object["launcher_pid"] as? NSNumber, pid.int32Value > 1 else { return nil }
        return pid.int32Value
    }

    /// pids of launchers of this folder in `ps -A -ww -o pid=,args=` output: `<python> … <root>/launch.py` that
    /// starts her (not --check, --stop, --diagnose or --wipe-memory, which start nothing).
    public static func launchers(psOutput: String, root: URL) -> [Int32] {
        let script = root.standardizedFileURL.appendingPathComponent("launch.py").path
        let oneShot = ["--check", "--stop", "--diagnose", "--wipe-memory"]
        return psOutput.split(separator: "\n").compactMap { line in
            let parts = line.trimmingCharacters(in: .whitespaces).split(separator: " ", maxSplits: 1)
            guard parts.count == 2, let pid = Int32(parts[0]) else { return nil }
            let command = parts[1]
            guard let at = command.range(of: " " + script),
                  command[..<at.lowerBound].lowercased().contains("python") else { return nil }
            let rest = command[at.upperBound...]
            guard rest.isEmpty || rest.hasPrefix(" ") else { return nil }      // launch.py.bak and the like
            return rest.split(separator: " ").contains { oneShot.contains(String($0)) } ? nil : pid
        }
    }
}
