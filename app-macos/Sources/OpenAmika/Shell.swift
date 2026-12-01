// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// The app's side effects, kept small: its log, the processes it runs (launch.py, the setups) and the health checks.
import Foundation
import OpenAmikaCore

/// logs/app.log in her folder (next to launcher.log), and stderr.
final class AppLog {
    private let queue = DispatchQueue(label: "org.openamika.app.log")
    private var url: URL?
    private let stamp: DateFormatter = {
        let format = DateFormatter()
        format.locale = Locale(identifier: "en_US_POSIX")
        format.dateFormat = "yyyy-MM-dd HH:mm:ss"
        return format
    }()

    func use(_ folder: InstallFolder) {
        queue.sync { url = FileManager.default.fileExists(atPath: folder.root.path) ? folder.appLog : nil }
    }

    func write(_ text: String) {
        let line = "\(stamp.string(from: Date())) [\(getpid())] \(text)\n"
        FileHandle.standardError.write(Data(line.utf8))
        queue.async { [url] in
            guard let url else { return }
            try? FileManager.default.createDirectory(at: url.deletingLastPathComponent(),
                                                     withIntermediateDirectories: true)
            if let handle = try? FileHandle(forWritingTo: url) {
                handle.seekToEndOfFile()
                handle.write(Data(line.utf8))
                try? handle.close()
            } else {
                try? Data(line.utf8).write(to: url)
            }
        }
    }
}

/// Run `block` on the main thread in every run-loop mode the app waits in: while it waits to quit
/// (applicationShouldTerminate's .terminateLater runs the modal-panel mode, where the main dispatch queue is not
/// served) and while a menu is open.
func onMain(_ block: @escaping () -> Void) {
    RunLoop.main.perform(inModes: [.common, .modalPanel, .eventTracking], block: block)
    CFRunLoopWakeUp(CFRunLoopGetMain())
}

enum Processes {
    /// What every child gets: the environment of a login shell would have Homebrew's folders on PATH; an app opened
    /// from Finder has only the system's. The app's own executable goes along, so pet.py hands over to this app.
    static func environment(extra: [String: String] = [:]) -> [String: String] {
        var env = ProcessInfo.processInfo.environment
        let path = env["PATH"] ?? "/usr/bin:/bin:/usr/sbin:/sbin"
        let wanted = ["/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin"]
            .filter { !path.split(separator: ":").contains(Substring($0)) }
        env["PATH"] = (wanted + [path]).joined(separator: ":")
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        if let me = Bundle.main.executablePath { env["OPENAMIKA_APP"] = me }
        env.removeValue(forKey: "OPENAMIKA_PAUSE_ON_ERROR")
        for (key, value) in extra { env[key] = value }
        return env
    }

    /// A process in `folder`, its output line by line to `output` (on the main queue) and its exit code to `exited`.
    static func run(_ executable: URL, _ arguments: [String], in folder: URL,
                    output: @escaping (String) -> Void, exited: @escaping (Int32) -> Void) throws -> Process {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = folder
        process.environment = environment()
        process.standardInput = FileHandle.nullDevice
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        var pending = Data()
        pipe.fileHandleForReading.readabilityHandler = { handle in
            let chunk = handle.availableData
            if chunk.isEmpty {
                handle.readabilityHandler = nil
                if !pending.isEmpty, let text = String(data: pending, encoding: .utf8) {
                    onMain { output(text) }
                }
                return
            }
            pending.append(chunk)
            while let newline = pending.firstIndex(of: 0x0A) {
                let line = String(decoding: pending[pending.startIndex..<newline], as: UTF8.self)
                pending.removeSubrange(pending.startIndex...newline)
                onMain { output(line) }
            }
        }
        process.terminationHandler = { finished in
            let code = finished.terminationStatus
            DispatchQueue.global().asyncAfter(deadline: .now() + 0.2) { onMain { exited(code) } }   // after its last lines
        }
        try process.run()
        return process
    }

    /// Run to the end and return (exit code, output); for short commands only (launch.py --check, --stop).
    static func capture(_ executable: URL, _ arguments: [String], in folder: URL, timeout: TimeInterval = 120)
        -> (Int32, String) {
        let process = Process()
        process.executableURL = executable
        process.arguments = arguments
        process.currentDirectoryURL = folder
        process.environment = environment()
        process.standardInput = FileHandle.nullDevice
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("openamika-\(UUID().uuidString).out")
        FileManager.default.createFile(atPath: file.path, contents: nil)
        defer { try? FileManager.default.removeItem(at: file) }
        guard let handle = try? FileHandle(forWritingTo: file) else { return (-1, "") }
        process.standardOutput = handle
        process.standardError = handle
        do {
            try process.run()
        } catch {
            return (-1, "could not run \(executable.path): \(error.localizedDescription)")
        }
        let deadline = Date().addingTimeInterval(timeout)
        while process.isRunning && Date() < deadline { usleep(100_000) }
        if process.isRunning {
            process.terminate()
            process.waitUntilExit()
        }
        try? handle.close()
        let text = (try? String(contentsOf: file, encoding: .utf8)) ?? ""
        return (process.terminationStatus, text)
    }

    static func alive(_ pid: Int32) -> Bool {
        kill(pid, 0) == 0 || errno == EPERM
    }

    /// The command line of a process (ps), or "".
    static func command(_ pid: Int32) -> String {
        capture(URL(fileURLWithPath: "/bin/ps"), ["-ww", "-o", "args=", "-p", String(pid)],
                in: URL(fileURLWithPath: "/"), timeout: 10).1.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    static func table() -> String {
        capture(URL(fileURLWithPath: "/bin/ps"), ["-A", "-ww", "-o", "pid=,args="], in: URL(fileURLWithPath: "/"),
                timeout: 20).1
    }

    /// Whether something listens on 127.0.0.1:port (a connect, like launch.py port_open).
    static func listening(_ port: Int) -> Bool {
        let fd = socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { return false }
        defer { close(fd) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = in_port_t(UInt16(port).bigEndian)
        address.sin_addr.s_addr = inet_addr("127.0.0.1")
        return withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                connect(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size)) == 0
            }
        }
    }
}

/// Health checks for her services, as launch.py makes them.
enum Health {
    static let session: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 2
        configuration.timeoutIntervalForResource = 3
        configuration.connectionProxyDictionary = [:]
        return URLSession(configuration: configuration)
    }()

    /// The names of the services that answer now.
    static func answering(_ specs: [ServiceSpec], done: @escaping (Set<String>) -> Void) {
        let group = DispatchGroup()
        let lock = NSLock()
        var up = Set<String>()
        for spec in specs {
            group.enter()
            session.dataTask(with: spec.health) { data, response, _ in
                if let data, (response as? HTTPURLResponse)?.statusCode ?? 0 < 500,
                   Settings.answers(data, spec.expectation) {
                    lock.lock()
                    up.insert(spec.name)
                    lock.unlock()
                }
                group.leave()
            }.resume()
        }
        group.notify(queue: .global()) { onMain { done(up) } }
    }
}
