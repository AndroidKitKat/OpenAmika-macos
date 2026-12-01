// Her lifecycle: each test drives the state machine with the events the app's shell sends and checks the phase the
// window shows and the effects the shell must carry out.
import Foundation
import Testing
@testable import OpenAmikaCore

let install = try! Settings.parse(Data(#"{"brain_python": "envs/brain/bin/python", "embedder": {"port": 8011}}"#.utf8),
                                  folder: folder).get()

func board(_ up: Set<String>, _ events: [LauncherEvent] = []) -> Board {
    Board.make(install.services, answering: up, events: events)
}

/// A machine that has inspected a set-up folder and passed the pre-flight: the launcher is being spawned.
func launching() -> Lifecycle {
    var machine = Lifecycle()
    #expect(machine.handle(.start) == [.inspect])
    #expect(machine.handle(.inspected(.ready(install))) == [.runPreflight(install)])
    #expect(machine.phase == .checking)
    #expect(machine.handle(.preflight([PreflightCheck(level: .warn, name: "API keys", detail: "none")]))
            == [.launch(install)])
    return machine
}

func running(_ pid: Int32 = 700) -> Lifecycle {
    var machine = launching()
    #expect(machine.handle(.launcherStarted(pid: pid)) == [.watch(install, .ours(pid: pid))])
    #expect(machine.handle(.board(board(["embedder", "brain", "speech", "messengers"]))) == [.showPage(install.page)])
    return machine
}

@Test func doubleClickStartsHerAndShowsHerPageOnceSpeechAnswers() {
    var machine = launching()
    #expect(machine.phase == .starting(nil, Board.waiting(install.services)))
    _ = machine.handle(.launcherStarted(pid: 700))
    #expect(machine.handle(.board(board(["embedder"], [.started("brain")]))) == [])
    guard case .starting(.ours(pid: 700), let progress) = machine.phase else {
        Issue.record("not starting: \(machine.phase)")
        return
    }
    #expect(progress.row("brain")?.state == .starting)
    #expect(machine.handle(.board(board(["embedder", "brain", "speech"]))) == [.showPage(install.page)])
    guard case .running(.ours(pid: 700), _) = machine.phase else {
        Issue.record("not running: \(machine.phase)")
        return
    }
    #expect(machine.handle(.board(board(["embedder", "brain", "speech", "messengers"]))) == [])   // no second page
}

@Test func aRunningCopyIsAttachedNotStartedAgain() {
    var machine = Lifecycle()
    _ = machine.handle(.start)
    #expect(machine.handle(.inspected(.running(install, .attached))) == [.watch(install, .attached)])
    #expect(machine.handle(.board(board(["speech"]))) == [.showPage(install.page)])
    #expect(machine.handle(.quit) == [.terminate])            // started elsewhere: quitting leaves her running
}

@Test func quittingStopsWhatTheAppStartedThenQuits() {
    var machine = running()
    #expect(machine.handle(.quit) == [.stop(.ours(pid: 700))])
    #expect(machine.phase == .stopping(.quit))
    #expect(machine.handle(.launcherExited(code: 130)) == [])     // the launcher ends as asked
    #expect(machine.handle(.stopped) == [.terminate])
}

@Test func quitWhileTheLauncherIsBeingSpawnedStillStopsIt() {
    var machine = launching()
    #expect(machine.handle(.quit) == [.stop(.attached)])           // --stop finds it by its path
}

@Test func stopAndRestart() {
    var machine = running()
    #expect(machine.handle(.restart) == [.stop(.ours(pid: 700))])
    #expect(machine.handle(.stopped) == [.inspect])
    #expect(machine.phase == .inspecting)
    machine = running()
    #expect(machine.handle(.stop) == [.stop(.ours(pid: 700))])
    #expect(machine.handle(.stopped) == [])
    #expect(machine.phase == .idle)
    #expect(machine.handle(.restart) == [.inspect])                // Restart from rest is Start
}

@Test func aFolderThatIsNotSetUpOffersTheSetup() {
    var machine = Lifecycle()
    _ = machine.handle(.start)
    #expect(machine.handle(.inspected(.problem(.notSetUp))) == [])
    #expect(machine.phase == .notInstalled(.notSetUp))
    #expect(machine.handle(.setup(.core)) == [.runSetup(.core, acceptLicense: false)])
    #expect(machine.phase == .settingUp(.core))
    #expect(machine.handle(.setupFinished(.core, code: 0)) == [.inspect])     // then everything is looked at again
}

@Test func herVoiceIsInstalledOnlyAfterThePersonAccepts() {
    var machine = Lifecycle()
    _ = machine.handle(.start)
    _ = machine.handle(.inspected(.ready(install)))
    let red = PreflightCheck(level: .err, name: "her voice", detail: "run scripts/setup_tts.py")
    #expect(machine.handle(.preflight([red])) == [])
    #expect(machine.phase == .needsSetup(SetupAdvice(problems: [red], fixes: [.voice])))
    #expect(machine.handle(.setup(.voice)) == [.readLicenseTerms])
    #expect(machine.handle(.licenseAnswer(accepted: true)) == [])  // nothing to accept before the terms are shown
    #expect(machine.handle(.licenseTerms("personal use only")) == [])
    #expect(machine.phase == .voiceLicense(terms: "personal use only"))
    #expect(machine.handle(.licenseAnswer(accepted: false)) == [])
    #expect(machine.phase == .needsSetup(SetupAdvice(problems: [red], fixes: [.voice])))
    _ = machine.handle(.setup(.voice))
    _ = machine.handle(.licenseTerms("personal use only"))
    #expect(machine.handle(.licenseAnswer(accepted: true)) == [.runSetup(.voice, acceptLicense: true)])
    #expect(machine.handle(.setupFinished(.voice, code: 2)) == [])
    guard case .failed(let failure) = machine.phase else {
        Issue.record("a failed setup is not shown: \(machine.phase)")
        return
    }
    #expect(failure.title == "The setup stopped with exit code 2" && failure.owner == nil)
    #expect(machine.handle(.start) == [.inspect])
}

@Test func theCoreSetupNeverRunsWithoutAskingForTheLicense() {
    var machine = Lifecycle()
    _ = machine.handle(.start)
    _ = machine.handle(.inspected(.problem(.notSetUp)))
    let effects = machine.handle(.setup(.core))
    #expect(!effects.contains(.runSetup(.voice, acceptLicense: true)))
    #expect(effects == [.runSetup(.core, acceptLicense: false)])
}

@Test func startAnywayLaunchesWithProblemsLeft() {
    var machine = Lifecycle()
    _ = machine.handle(.start)
    _ = machine.handle(.inspected(.ready(install)))
    _ = machine.handle(.preflight([PreflightCheck(level: .err, name: "web/speech port", detail: "in use")]))
    guard case .needsSetup(let advice) = machine.phase else {
        Issue.record("no advice: \(machine.phase)")
        return
    }
    #expect(advice.fixes.isEmpty)
    #expect(machine.handle(.startAnyway) == [.launch(install)])
}

@Test func aPreflightThatCannotRunAsksForTheSetup() {
    var machine = Lifecycle()
    _ = machine.handle(.start)
    _ = machine.handle(.inspected(.ready(install)))
    _ = machine.handle(.preflight(nil))
    guard case .needsSetup(let advice) = machine.phase else {
        Issue.record("no advice: \(machine.phase)")
        return
    }
    #expect(advice.fixes == [.core])
}

@Test func aSpeechFailureIsAReadableFailureWithItsLog() {
    var machine = launching()
    _ = machine.handle(.launcherStarted(pid: 700))
    _ = machine.handle(.board(board(["embedder"], [.failed("speech", detail: "exited with code 1 — see logs/speech.log"),
                                                   .failed("brain", detail: "exited with code 3")])))
    guard case .failed(let failure) = machine.phase else {
        Issue.record("not failed: \(machine.phase)")
        return
    }
    #expect(failure.log == "logs/speech.log")
    #expect(failure.detail.contains("speech: exited with code 1") && failure.detail.contains("brain: exited with code 3"))
    #expect(failure.owner == .ours(pid: 700))                      // the launcher still runs: Stop and Quit reach it
    #expect(machine.handle(.start) == [])                          // not a second copy
    #expect(machine.handle(.quit) == [.stop(.ours(pid: 700))])
}

@Test func theLauncherEndingIsAFailureThatNamesItsLog() {
    var machine = running()
    #expect(machine.handle(.launcherExited(code: 1)) == [])
    #expect(machine.phase == .failed(Failure(title: "OpenAmika stopped", detail: "Her launcher ended with exit code 1; "
        + "everything it started was stopped with it.", log: "logs/launcher.log", owner: nil)))
    #expect(machine.handle(.start) == [.inspect])
}

@Test func aBrokenPartWhileRunningIsShownButHerPageStays() {
    var machine = running()
    #expect(machine.handle(.board(board(["embedder", "brain", "speech"], [.failed("messengers", detail: "exited")])))
            == [])
    guard case .running(_, let now) = machine.phase else {
        Issue.record("not running: \(machine.phase)")
        return
    }
    #expect(now.troubles.map(\.name) == ["messengers"])
    _ = machine.handle(.board(board(["embedder", "brain"])))
    guard case .failed(let failure) = machine.phase else {
        Issue.record("her page is gone but nothing says so: \(machine.phase)")
        return
    }
    #expect(failure.title == "Her page stopped answering" && failure.log == "logs/speech.log")
}

@Test func afterSleepSheComesBackOrSaysPlainlyThatSheStopped() {
    var machine = running()
    #expect(machine.handle(.woke(board(["embedder", "brain", "speech", "messengers"]), launcherAlive: true)) == [])
    guard case .running = machine.phase else {
        Issue.record("a healthy wake changed the phase: \(machine.phase)")
        return
    }
    _ = machine.handle(.woke(board([]), launcherAlive: false))
    guard case .failed(let gone) = machine.phase else {
        Issue.record("a dead launcher after sleep is not shown: \(machine.phase)")
        return
    }
    #expect(gone.title == "OpenAmika stopped while your Mac was asleep" && gone.owner == nil)

    machine = running()
    _ = machine.handle(.woke(board(["embedder", "brain"]), launcherAlive: true))
    guard case .failed(let silent) = machine.phase else {
        Issue.record("a silent page after sleep is not shown: \(machine.phase)")
        return
    }
    #expect(silent.title == "She did not come back after your Mac woke up" && silent.owner == .ours(pid: 700))
}

@Test func noSetupUnderARunningCopy() {
    var machine = running()
    #expect(machine.handle(.setup(.core)) == [])
}
