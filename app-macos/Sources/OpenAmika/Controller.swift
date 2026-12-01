// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// The shell around the Lifecycle state machine: every event goes through send(), which hands the new phase to the
// window and the menu-bar item and carries out the effects. launch.py does the real work (start order, health,
// cleanup); this file only starts it, watches it and stops it.
import AppKit
import OpenAmikaCore

final class Controller {
    private(set) var lifecycle = Lifecycle()
    let log = AppLog()
    private(set) var folder: InstallFolder
    var onChange: ((Lifecycle) -> Void)?
    var onOutput: ((String) -> Void)?           // a setup's output, line by line
    var onShowPage: ((URL) -> Void)?
    var onTerminate: (() -> Void)?

    private var launcher: Process?               // the launch.py this app started
    private var adopted: DispatchSourceProcess?  // the exit of a launcher started by an earlier run of this app
    private var setup: Process?
    private var watching: (install: Install, owner: Owner, offset: UInt64)?
    private var poll: Timer?
    private var answering = Set<String>()
    private var misses: [String: Int] = [:]

    static let launcherKey = "LauncherPID"       // the pid this app started, for an app that crashed and starts again
    static let launcherFolderKey = "LauncherFolder"

    init() {
        folder = InstallFolder(root: Controller.storedFolder())
        log.use(folder)
    }

    // MARK: the folder (a stored setting; the default is the checkout the app was built from)

    static func storedFolder() -> URL {
        if let path = UserDefaults.standard.string(forKey: "InstallFolder"), !path.isEmpty {
            return URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        }
        if let path = Bundle.main.object(forInfoDictionaryKey: "OpenAmikaInstallFolder") as? String, !path.isEmpty {
            return URL(fileURLWithPath: path)
        }
        return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("OpenAmika")
    }

    func choose(folder url: URL) {
        UserDefaults.standard.set(url.path, forKey: "InstallFolder")
        folder = InstallFolder(root: url)
        log.use(folder)
        log.write("folder: \(url.path)")
    }

    /// Changing the folder is allowed while nothing of hers runs from the old one.
    var canChangeFolder: Bool {
        switch lifecycle.phase {
        case .idle, .notInstalled, .needsSetup, .voiceLicense: return true
        case .failed: return lifecycle.owner == nil
        default: return false
        }
    }

    // MARK: events

    func send(_ event: Event) {
        dispatchPrecondition(condition: .onQueue(.main))
        let before = lifecycle.phase
        let effects = lifecycle.handle(event)
        if lifecycle.phase != before { log.write("phase: \(Controller.describe(lifecycle.phase))") }
        onChange?(lifecycle)
        for effect in effects { perform(effect) }
    }

    static func describe(_ phase: Phase) -> String {
        switch phase {
        case .idle: return "idle"
        case .inspecting: return "inspecting"
        case .notInstalled(let problem): return "not installed (\(problem.message))"
        case .checking: return "checking (launch.py --check)"
        case .needsSetup(let advice):
            return "needs setup: " + advice.problems.map { "\($0.name): \($0.detail)" }.joined(separator: " | ")
        case .voiceLicense(let terms): return terms == nil ? "reading her license" : "her license on screen"
        case .settingUp(let kind): return "setting up (\(kind))"
        case .starting(let owner, let board): return "starting (\(describe(owner))): \(describe(board))"
        case .running(let owner, let board): return "running (\(describe(owner))): \(describe(board))"
        case .stopping(let next): return "stopping, then \(next)"
        case .failed(let failure): return "failed: \(failure.title): \(failure.detail)"
        }
    }

    static func describe(_ owner: Owner?) -> String {
        switch owner {
        case .ours(let pid): return "launcher pid \(pid), started by this app"
        case .attached: return "attached: started elsewhere"
        case nil: return "launcher spawning"
        }
    }

    static func describe(_ board: Board) -> String {
        board.rows.map { row in
            switch row.state {
            case .waiting: return "\(row.name) waiting"
            case .starting: return "\(row.name) starting"
            case .up: return "\(row.name) up"
            case .late(let why): return "\(row.name) late (\(why))"
            case .failed(let why): return "\(row.name) failed (\(why))"
            }
        }.joined(separator: ", ")
    }

    // MARK: effects

    private func perform(_ effect: Effect) {
        switch effect {
        case .inspect: inspect()
        case .runPreflight(let install): preflight(install)
        case .launch(let install): launch(install)
        case .watch(let install, let owner): watch(install, owner)
        case .showPage(let url): onShowPage?(url)
        case .readLicenseTerms: readLicenseTerms()
        case .runSetup(let kind, let accept): runSetup(kind, acceptLicense: accept)
        case .cancelSetup:
            if let setup, setup.isRunning {
                log.write("setup: stopping it")
                setup.interrupt()
            }
        case .stop(let owner): stop(owner)
        case .terminate: onTerminate?()
        }
    }

    private func inspect() {
        let folder = self.folder
        DispatchQueue.global().async {
            let result = Settings.inspect(folder)
            var inspection: Inspection
            switch result {
            case .failure(let problem): inspection = .problem(problem)
            case .success(let install): inspection = Controller.running(install).map { .running(install, $0) }
                ?? .ready(install)
            }
            onMain { self.send(.inspected(inspection)) }
        }
    }

    /// A copy of her that runs from this folder already: its launcher (logs/instance.json, or by its path), or her
    /// page answering. One this app started before it crashed is ours again.
    private static func running(_ install: Install) -> Owner? {
        var pids: [Int32] = []
        if let data = try? Data(contentsOf: install.folder.instanceRecord), let pid = RunningInstance.launcherPID(data),
           Processes.alive(pid), Processes.command(pid).contains("launch.py") {
            pids.append(pid)
        }
        pids += RunningInstance.launchers(psOutput: Processes.table(), root: install.folder.root)
        let defaults = UserDefaults.standard
        let mine = Int32(defaults.integer(forKey: launcherKey))
        if mine > 1, defaults.string(forKey: launcherFolderKey) == install.folder.root.path, pids.contains(mine) {
            return .ours(pid: mine)
        }
        if !pids.isEmpty { return .attached }
        let speech = install.services.filter { $0.name == "speech" }
        let semaphore = DispatchSemaphore(value: 0)
        var up = false
        Health.answering(speech) { names in
            up = !names.isEmpty
            semaphore.signal()
        }
        // Health.answering reports on the main queue, which this background call must not wait for
        _ = semaphore.wait(timeout: .now() + 4)
        return up ? .attached : nil
    }

    private func preflight(_ install: Install) {
        log.write("pre-flight: \(install.brainPython.path) launch.py --check")
        DispatchQueue.global().async {
            let started = Date()
            let (code, output) = Processes.capture(install.brainPython, ["-X", "utf8", "launch.py", "--check"],
                                                   in: install.folder.root, timeout: 180)
            let fresh = (try? install.folder.preflight.resourceValues(forKeys: [.contentModificationDateKey]))?
                .contentModificationDate.map { $0 >= started.addingTimeInterval(-1) } ?? false
            let checks = fresh ? (try? Data(contentsOf: install.folder.preflight)).flatMap(Preflight.parse) : nil
            onMain {
                self.log.write("pre-flight: exit \(code)\n" + output.split(separator: "\n").map { "  | " + $0 }
                    .joined(separator: "\n"))
                self.send(.preflight(checks))
            }
        }
    }

    private func launch(_ install: Install) {
        let offset = (try? FileManager.default.attributesOfItem(atPath: install.folder.launcherLog.path)[.size]
                      as? NSNumber)?.uint64Value ?? 0
        do {
            let process = try Processes.run(Controller.loginShell, ["-l", "-c", "exec \"$@\"", "zsh",
                                                                    install.brainPython.path, "-X", "utf8",
                                                                    "launch.py", "--no-browser"],
                                            in: install.folder.root,
                                            output: { [weak self] line in self?.log.write("launch.py: " + line) },
                                            exited: { [weak self] code in self?.launcherExited(code) })
            launcher = process
            let pid = process.processIdentifier
            UserDefaults.standard.set(Int(pid), forKey: Controller.launcherKey)
            UserDefaults.standard.set(install.folder.root.path, forKey: Controller.launcherFolderKey)
            log.write("launch.py started: pid \(pid)")
            watching = (install, .ours(pid: pid), offset)
            send(.launcherStarted(pid: pid))
        } catch {
            send(.launcherNotStarted("launch.py could not be run with \(install.brainPython.path): "
                                     + error.localizedDescription))
        }
    }

    static let loginShell = URL(fileURLWithPath: "/bin/zsh")

    private func launcherExited(_ code: Int32) {
        log.write("launch.py ended: exit \(code)")
        launcher = nil
        forgetLauncher()
        send(.launcherExited(code: code))
    }

    private func forgetLauncher() {
        UserDefaults.standard.removeObject(forKey: Controller.launcherKey)
        UserDefaults.standard.removeObject(forKey: Controller.launcherFolderKey)
    }

    // MARK: watching: health URLs and the launcher's log

    private func watch(_ install: Install, _ owner: Owner) {
        if watching == nil || watching?.owner != owner {
            watching = (install, owner, 0)      // adopted or attached: its events from the log's tail
        }
        if case .ours(let pid) = owner, launcher == nil, adopted == nil {
            let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .global())
            source.setEventHandler { [weak self] in onMain {
                self?.adopted?.cancel()
                self?.adopted = nil
                self?.launcherExited(-1)
            } }
            source.resume()
            adopted = source
            log.write("adopted launch.py pid \(pid), which an earlier run of this app started")
        }
        answering = []
        misses = [:]
        schedule(0.7)
        tick()
    }

    private func schedule(_ interval: TimeInterval) {
        guard poll?.timeInterval != interval else { return }
        poll?.invalidate()
        let timer = Timer(timeInterval: interval, repeats: true) { [weak self] _ in self?.tick() }
        RunLoop.main.add(timer, forMode: .common)        // also while a menu is open or the app waits to quit
        RunLoop.main.add(timer, forMode: .modalPanel)
        poll = timer
    }

    private func stopWatching() {
        poll?.invalidate()
        poll = nil
        watching = nil
    }

    private func tick() {
        guard let watching else { return }
        Health.answering(watching.install.services) { [weak self] up in
            guard let self, let current = self.watching, current.install == watching.install else { return }
            self.send(.board(self.board(current, answers: up)))
            if case .running = self.lifecycle.phase { self.schedule(3) }
        }
    }

    /// A service that answered counts as up until it misses three checks in a row (a busy moment is no failure).
    private func board(_ watching: (install: Install, owner: Owner, offset: UInt64), answers: Set<String>) -> Board {
        for name in watching.install.services.map(\.name) {
            if answers.contains(name) {
                answering.insert(name)
                misses[name] = 0
            } else if answering.contains(name) {
                misses[name, default: 0] += 1
                if misses[name]! >= 3 { answering.remove(name) }
            }
        }
        var events: [LauncherEvent] = []
        if case .ours(let pid) = watching.owner {
            events = LauncherLog.events(Controller.tail(watching.install.folder.launcherLog, from: watching.offset),
                                        launcher: pid)
        }
        return Board.make(watching.install.services, answering: answering, events: events)
    }

    /// launcher.log from `offset` on (its last 256 KB when the offset is 0).
    static func tail(_ url: URL, from offset: UInt64) -> String {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return "" }
        defer { try? handle.close() }
        let end = (try? handle.seekToEnd()) ?? 0
        let start = offset > 0 && offset <= end ? offset : (end > 262_144 ? end - 262_144 : 0)
        try? handle.seek(toOffset: start)
        return String(decoding: handle.readDataToEndOfFile(), as: UTF8.self)
    }

    /// After a sleep: is her launcher still there, and does her page answer?
    func woke() {
        guard let watching else { return }
        log.write("woke up: checking her")
        Health.answering(watching.install.services) { [weak self] up in
            guard let self, let current = self.watching else { return }
            var alive = true
            if case .ours(let pid) = current.owner { alive = Processes.alive(pid) }
            self.answering = up
            self.misses = [:]
            let board = self.board(current, answers: up)
            self.log.write("woke up: launcher \(alive ? "alive" : "gone"); \(Controller.describe(board))")
            self.send(.woke(board, launcherAlive: alive))
        }
    }

    // MARK: setups

    private func readLicenseTerms() {
        guard let install = lifecycle.install ?? (try? Settings.inspect(folder).get()) else {
            send(.licenseTerms(Controller.licenseFallback))
            return
        }
        DispatchQueue.global().async {
            let (code, text) = Processes.capture(install.brainPython,
                                                 ["-X", "utf8", "scripts/setup_tts.py", "--print-voice-license"],
                                                 in: install.folder.root, timeout: 60)
            let terms = code == 0 && !text.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
                ? text.trimmingCharacters(in: .newlines) : Controller.licenseFallback
            onMain { self.send(.licenseTerms(terms)) }
        }
    }

    static let licenseFallback = """
    Amika's voice, her Live2D model and the paper doll that stands in for her helpers are free under MekaHime's \
    personal-use license. Read it in full before you accept:
    https://huggingface.co/MekaHime/MekaHime_Amika/blob/main/LICENSE
    """

    private func runSetup(_ kind: SetupKind, acceptLicense: Bool) {
        let root = folder.root
        let command: (URL, [String])
        switch kind {
        case .core:
            command = (Controller.loginShell, ["-l", "-c", "exec \"$@\"", "zsh", "/bin/sh", "scripts/setup_macos.sh"])
        case .voice:
            guard acceptLicense, let install = try? Settings.inspect(folder).get() else {
                send(.setupFinished(kind, code: 1))
                return
            }
            command = (Controller.loginShell, ["-l", "-c", "exec \"$@\"", "zsh", install.brainPython.path, "-X", "utf8",
                                               "scripts/setup_tts.py", "--accept-voice-license"])
        }
        log.write("setup: " + command.1.dropFirst(4).joined(separator: " "))
        do {
            setup = try Processes.run(command.0, command.1, in: root, output: { [weak self] line in
                self?.log.write("setup: " + line)
                self?.onOutput?(line)
            }, exited: { [weak self] code in
                self?.log.write("setup: exit \(code)")
                self?.setup = nil
                self?.send(.setupFinished(kind, code: code))
            })
        } catch {
            onOutput?("The setup could not be started: \(error.localizedDescription)")
            send(.setupFinished(kind, code: 1))
        }
    }

    // MARK: stop: the launcher stops what it started; launch.py --stop sweeps what is left; then her ports are free

    private func stop(_ owner: Owner) {
        stopWatching()
        let install = lifecycle.install
        let process = launcher
        var pid: Int32? = nil
        if case .ours(let ours) = owner { pid = ours } else if let process, process.isRunning {
            pid = process.processIdentifier
        }
        log.write("stopping: \(Controller.describe(owner))")
        DispatchQueue.global().async {
            if let pid {
                Controller.end(pid, log: self.log)
            }
            if let install {
                let (code, output) = Processes.capture(install.brainPython, ["-X", "utf8", "launch.py", "--stop"],
                                                       in: install.folder.root, timeout: 90)
                self.log.write("launch.py --stop: exit \(code)\n" + output.split(separator: "\n")
                    .map { "  | " + $0 }.joined(separator: "\n"))
                let deadline = Date().addingTimeInterval(15)
                var held = install.ports.filter(Processes.listening)
                while !held.isEmpty && Date() < deadline {
                    usleep(300_000)
                    held = held.filter(Processes.listening)
                }
                self.log.write(held.isEmpty ? "stopped: ports \(install.ports.map(String.init).joined(separator: ", ")) are free"
                               : "stopped, but these ports are still held: \(held.map(String.init).joined(separator: ", "))")
            }
            onMain {
                self.adopted?.cancel()
                self.adopted = nil
                self.launcher = nil
                self.forgetLauncher()
                self.send(.stopped)
            }
        }
    }

    /// Ctrl+C for the launcher (it stops everything it started, in order); SIGTERM if it takes too long (it then
    /// stops them all at once); SIGKILL last.
    private static func end(_ pid: Int32, log: AppLog) {
        for (signal, wait) in [(SIGINT, 40.0), (SIGTERM, 8.0), (SIGKILL, 2.0)] {
            guard Processes.alive(pid) else { return }
            log.write("launch.py pid \(pid): signal \(signal)")
            kill(pid, signal)
            let deadline = Date().addingTimeInterval(wait)
            while Processes.alive(pid) && Date() < deadline { usleep(200_000) }
        }
    }
}
