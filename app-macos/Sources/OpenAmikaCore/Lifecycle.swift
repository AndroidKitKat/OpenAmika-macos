// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// Her lifecycle as the app sees it, as a state machine: every event goes through Lifecycle.handle, which moves to the
// next phase and returns the effects the app's shell carries out (run a script, start or stop the launcher, show her
// page, quit). No AppKit and no processes here, so every transition is tested without a window.
import Foundation

/// Who owns the running stack, and so who stops it.
public enum Owner: Equatable, Sendable {
    case ours(pid: Int32)      // the launcher this app started (or adopted after a crash of the app): Quit stops it
    case attached              // started elsewhere (Start_OpenAmika.command, a terminal): Quit leaves it running
}

public enum AfterStop: Equatable, Sendable {
    case idle, restart, quit
}

public struct Failure: Equatable, Sendable {
    public let title: String
    public let detail: String
    public let log: String?          // a path inside the folder: logs/launcher.log, logs/speech.log
    public let owner: Owner?         // what may still run, so Stop and Quit still reach it

    public init(title: String, detail: String, log: String?, owner: Owner?) {
        self.title = title
        self.detail = detail
        self.log = log
        self.owner = owner
    }
}

public enum Phase: Equatable, Sendable {
    case idle                                      // nothing runs; Start starts her
    case inspecting                                // reading the folder, looking for a copy of her that runs
    case notInstalled(InstallProblem)
    case checking                                  // launch.py --check
    case needsSetup(SetupAdvice)                   // the person picks a setup, or starts her anyway
    case voiceLicense(terms: String?)              // her license on screen (nil while it is read); the person decides
    case settingUp(SetupKind)
    case starting(Owner?, Board)                   // nil: the launcher is being spawned
    case running(Owner, Board)
    case stopping(AfterStop)
    case failed(Failure)
}

/// The folder as the shell found it.
public enum Inspection: Equatable, Sendable {
    case problem(InstallProblem)
    case ready(Install)
    case running(Install, Owner)
}

public enum Event: Equatable, Sendable {
    case start                                     // the app opened, Start, Retry
    case inspected(Inspection)
    case preflight([PreflightCheck]?)              // nil: the pre-flight could not run
    case startAnyway
    case setup(SetupKind)
    case licenseTerms(String)
    case licenseAnswer(accepted: Bool)
    case setupFinished(SetupKind, code: Int32)
    case launcherStarted(pid: Int32)
    case launcherNotStarted(String)
    case board(Board)
    case launcherExited(code: Int32)
    case stop, restart, quit
    case stopped                                   // the shell stopped what it had to and her ports are free
    case woke(Board, launcherAlive: Bool)
}

public enum Effect: Equatable, Sendable {
    case inspect
    case runPreflight(Install)
    case launch(Install)
    case watch(Install, Owner)
    case showPage(URL)
    case readLicenseTerms
    case runSetup(SetupKind, acceptLicense: Bool)
    case cancelSetup
    case stop(Owner)
    case terminate
}

public struct Lifecycle: Equatable, Sendable {
    public private(set) var phase: Phase = .idle
    public private(set) var install: Install?
    private var advice: SetupAdvice?

    public init() {}

    /// What runs now, if anything: the owner Stop and Quit act on.
    public var owner: Owner? {
        switch phase {
        case .starting(let owner, _): return owner
        case .running(let owner, _): return owner
        case .failed(let failure): return failure.owner
        default: return nil
        }
    }

    public mutating func handle(_ event: Event) -> [Effect] {
        switch (phase, event) {

        // ── start: look at the folder, attach to a copy that runs, else check it, then launch ──
        case (.idle, .start), (.notInstalled, .start), (.needsSetup, .start), (.failed, .start):
            if case .failed(let failure) = phase, failure.owner != nil { return [] }   // Stop or Restart first
            phase = .inspecting
            return [.inspect]
        case (.inspecting, .inspected(.problem(let problem))):
            install = nil
            phase = .notInstalled(problem)
            return []
        case (.inspecting, .inspected(.running(let found, let owner))):
            install = found
            phase = .starting(owner, Board.waiting(found.services))
            return [.watch(found, owner)]
        case (.inspecting, .inspected(.ready(let found))):
            install = found
            phase = .checking
            return [.runPreflight(found)]
        case (.checking, .preflight(let checks)):
            guard let install else { return [] }
            let found = checks.map(Preflight.advise) ?? SetupAdvice(
                problems: [PreflightCheck(level: .err, name: "pre-flight",
                                          detail: "launch.py --check could not run with the brain's Python")],
                fixes: [.core])
            guard let found else { return launch(install) }
            advice = found
            phase = .needsSetup(found)
            return []
        case (.needsSetup, .startAnyway):
            guard let install else { return [] }
            return launch(install)
        case (.starting(nil, let board), .launcherStarted(let pid)):
            guard let install else { return [] }
            phase = .starting(.ours(pid: pid), board)
            return [.watch(install, .ours(pid: pid))]
        case (.starting(nil, _), .launcherNotStarted(let why)):
            phase = .failed(Failure(title: "OpenAmika could not be started", detail: why, log: "logs/app.log",
                                    owner: nil))
            return []

        // ── the setups; her voice only after the person accepts her license ──
        case (.idle, .setup(let kind)), (.notInstalled, .setup(let kind)), (.needsSetup, .setup(let kind)),
             (.failed, .setup(let kind)):
            if owner != nil { return [] }           // never set up under a running copy of her: Stop first
            if kind == .voice {
                phase = .voiceLicense(terms: nil)
                return [.readLicenseTerms]
            }
            phase = .settingUp(.core)
            return [.runSetup(.core, acceptLicense: false)]
        case (.voiceLicense(nil), .licenseTerms(let terms)):
            phase = .voiceLicense(terms: terms)
            return []
        case (.voiceLicense(terms: .some(_)), .licenseAnswer(let accepted)):
            if accepted {
                phase = .settingUp(.voice)
                return [.runSetup(.voice, acceptLicense: true)]
            }
            phase = advice.map(Phase.needsSetup) ?? .idle
            return []
        case (.settingUp(let kind), .setupFinished(let finished, let code)) where kind == finished:
            if code == 0 {
                phase = .inspecting
                return [.inspect]
            }
            phase = .failed(Failure(title: "The setup stopped with exit code \(code)",
                                    detail: "Its output above says what went wrong. Running it again is safe: what is "
                                        + "installed is kept and downloads resume.", log: nil, owner: nil))
            return []

        // ── coming up and running ──
        case (.starting(let owner?, _), .board(let board)):
            guard let install else { return [] }
            if board.speechUp {
                phase = .running(owner, board)
                return [.showPage(install.page)]
            }
            if let speech = board.row("speech"), case .failed(let why) = speech.state {
                phase = .failed(Failure(title: "Her page did not come up",
                                        detail: "speech: \(why)" + troubleText(board, except: "speech"),
                                        log: speech.log, owner: owner))
                return []
            }
            phase = .starting(owner, board)
            return []
        case (.running(let owner, _), .board(let board)):
            if board.speechUp {
                phase = .running(owner, board)
                return []
            }
            phase = .failed(Failure(title: "Her page stopped answering",
                                    detail: "The speech gateway does not answer any more." + troubleText(board,
                                                                                                         except: ""),
                                    log: "logs/speech.log", owner: owner))
            return []
        case (.starting(.ours, _), .launcherExited(let code)), (.running(.ours, _), .launcherExited(let code)):
            phase = .failed(Failure(title: "OpenAmika stopped",
                                    detail: "Her launcher ended with exit code \(code); everything it started was "
                                        + "stopped with it.", log: "logs/launcher.log", owner: nil))
            return []
        case (.failed(let failure), .launcherExited):
            if case .ours = failure.owner {
                phase = .failed(Failure(title: failure.title, detail: failure.detail, log: failure.log, owner: nil))
            }
            return []
        case (.running(let owner, _), .woke(let board, let alive)), (.starting(let owner?, _), .woke(let board, let alive)):
            if case .ours = owner, !alive {
                phase = .failed(Failure(title: "OpenAmika stopped while your Mac was asleep",
                                        detail: "Her launcher is gone. Restart starts her again.",
                                        log: "logs/launcher.log", owner: nil))
                return []
            }
            if case .running = phase, !board.speechUp {
                phase = .failed(Failure(title: "She did not come back after your Mac woke up",
                                        detail: "Her page does not answer." + troubleText(board, except: ""),
                                        log: "logs/speech.log", owner: owner))
            }
            return []

        // ── stop, restart, quit ──
        case (.starting, .stop), (.running, .stop), (.failed, .stop):
            return stop(then: .idle)
        case (.starting, .restart), (.running, .restart), (.failed, .restart):
            return stop(then: .restart)
        case (.idle, .restart), (.notInstalled, .restart), (.needsSetup, .restart):
            return handle(.start)
        case (.settingUp, .stop):
            return [.cancelSetup]
        case (.starting, .quit), (.running, .quit), (.failed, .quit):
            if case .ours = owner { return stop(then: .quit) }
            if case .starting(nil, _) = phase { return stop(then: .quit) }
            return [.terminate]                     // started elsewhere: she keeps running
        case (.settingUp, .quit):
            return [.cancelSetup, .terminate]
        case (.stopping, .quit):
            phase = .stopping(.quit)
            return []
        case (.stopping(let next), .stopped):
            switch next {
            case .idle:
                phase = .idle
                return []
            case .restart:
                phase = .inspecting
                return [.inspect]
            case .quit:
                return [.terminate]
            }
        case (.stopping, .launcherExited), (.stopping, .board), (.stopping, .woke):
            return []                               // the shell sends .stopped once her ports are free
        case (_, .quit):
            return [.terminate]
        default:
            return []
        }
    }

    private mutating func launch(_ install: Install) -> [Effect] {
        phase = .starting(nil, Board.waiting(install.services))
        return [.launch(install)]
    }

    private mutating func stop(then next: AfterStop) -> [Effect] {
        let target = owner ?? .attached             // nil: a launcher being spawned; --stop finds it by its path
        phase = .stopping(next)
        return [.stop(target)]
    }

    private func troubleText(_ board: Board, except name: String) -> String {
        let others = board.troubles.filter { $0.name != name }
        guard !others.isEmpty else { return "" }
        return " Also: " + others.map { row -> String in
            switch row.state {
            case .failed(let why), .late(let why): return "\(row.name): \(why)"
            default: return row.name
            }
        }.joined(separator: "; ")
    }
}
