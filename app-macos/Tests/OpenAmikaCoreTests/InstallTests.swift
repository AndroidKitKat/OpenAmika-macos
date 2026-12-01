// The folder and settings.json as the app reads them (launch.py's rules), the pre-flight, the launcher's log and the
// running-instance lookup.
import Foundation
import Testing
@testable import OpenAmikaCore

let root = URL(fileURLWithPath: "/Users/someone/OpenAmika")
let folder = InstallFolder(root: root)

func settings(_ json: String) -> Result<Install, InstallProblem> {
    Settings.parse(Data(json.utf8), folder: folder)
}

@Test func macSettingsGiveServicesInStartOrder() throws {
    let install = try settings("""
    {"brain_python": "envs/brain/bin/python", "chat_port": 53000, "brain_port": 5202, "messengers_port": 5215,
     "embedder": {"python": "envs/embed/bin/python", "port": 8011},
     "vision": {"enabled": true, "port": 8014},
     "services": {"tts": {"enabled": true, "command": ["x"], "health": "http://127.0.0.1:8002/ping"},
                  "mqtt": {"enabled": true, "command": ["mosquitto"], "port": 1883}}}
    """).get()
    #expect(install.services.map(\.name) == ["tts", "embedder", "brain", "vision", "speech", "messengers"])
    #expect(install.brainPython.path == "/Users/someone/OpenAmika/envs/brain/bin/python")
    #expect(install.page.absoluteString == "http://localhost:53000/use")
    #expect(install.ports == [5202, 5215, 8002, 8011, 8014, 53000])
    #expect(install.services.first { $0.name == "speech" }?.health.absoluteString == "http://127.0.0.1:53000/health")
    #expect(install.services.first { $0.name == "brain" }?.expectation == .app)
    #expect(install.services.first { $0.name == "embedder" }?.expectation == .ok)
}

@Test func windowsSettingsAreReadTheMacWay() throws {
    let install = try settings(#"{"brain_python": "envs\\brain\\Scripts\\python.exe", "vision": {"enabled": false}}"#)
        .get()
    #expect(install.brainPython.path == "/Users/someone/OpenAmika/envs/brain/bin/python")
    #expect(install.services.map(\.name) == ["brain", "speech", "messengers"])      // her eyes off, no embedder block
    #expect(install.ports == [5202, 5215, 53000])
}

@Test func settingsWithABOMAndAbsolutePython() throws {
    let data = Data([0xEF, 0xBB, 0xBF]) + Data(#"{"brain_python": "/opt/py/bin/python3", "chat_port": "53050"}"#.utf8)
    let install = try Settings.parse(data, folder: folder).get()
    #expect(install.brainPython.path == "/opt/py/bin/python3")
    #expect(install.chatPort == 53050)
}

@Test func brokenSettingsSayWhy() {
    #expect(settings("{nope") == .failure(.unreadableSettings("it is not valid JSON")))
    #expect(settings("{}") == .failure(.unreadableSettings("it names no brain_python")))
}

@Test func inspectNamesWhatIsMissing() {
    let files: Set<String> = [root.path, folder.launcher.path]
    let exists = { (url: URL) in files.contains(url.path) }
    #expect(Settings.inspect(InstallFolder(root: URL(fileURLWithPath: "/nowhere")), exists: exists, read: { _ in nil })
            == .failure(.missingFolder("/nowhere")))
    #expect(Settings.inspect(folder, exists: { $0 == root }, read: { _ in nil }) == .failure(.notOpenAmika(root.path)))
    #expect(Settings.inspect(folder, exists: exists, read: { _ in nil }) == .failure(.notSetUp))
    let data = Data(#"{"brain_python": "envs/brain/bin/python"}"#.utf8)
    let missing = Settings.inspect(folder, exists: exists, read: { _ in data })
    #expect(missing == .failure(.missingBrainPython(root.path + "/envs/brain/bin/python")))
    #expect(InstallProblem.notSetUp.setupFixes && !InstallProblem.notOpenAmika("x").setupFixes)
    let ready = Settings.inspect(folder, exists: { files.contains($0.path) || $0.path.hasSuffix("bin/python") },
                                 read: { _ in data })
    #expect((try? ready.get())?.chatPort == 53000)
}

@Test func healthAnswersAsTheLauncherReadsThem() {
    #expect(Settings.answers(Data(#"{"app": "OpenAmika"}"#.utf8), .app))
    #expect(!Settings.answers(Data(#"{"app": "other"}"#.utf8), .app))
    #expect(Settings.answers(Data(#"{"ok": true}"#.utf8), .ok))
    #expect(!Settings.answers(Data(#"{"ok": false}"#.utf8), .ok))
    #expect(Settings.answers(Data("\"ok\"".utf8), .anyJSON))
    #expect(!Settings.answers(Data("loading".utf8), .anyJSON))
}

@Test func preflightAdviceNamesTheSetupThatFixesIt() throws {
    let report = Data("""
    {"at": "2026-12-01T10:00:00", "summary": {}, "checks": [
      {"level": "ok", "name": "brain python", "detail": "envs/brain/bin/python"},
      {"level": "warn", "name": "API keys", "detail": "no OpenRouter key yet"},
      {"level": "err", "name": "speech python", "detail": "missing — run bash scripts/setup_macos.sh"},
      {"level": "err", "name": "her voice", "detail": "not installed — run envs/brain/bin/python scripts/setup_tts.py"},
      {"level": "err", "name": "web/speech port", "detail": "53000 is in use by pid 12 (nginx)"}]}
    """.utf8)
    let checks = try #require(Preflight.parse(report))
    #expect(checks.count == 5)
    let advice = try #require(Preflight.advise(checks))
    #expect(advice.problems.map(\.name) == ["speech python", "her voice", "web/speech port"])
    #expect(advice.fixes == [.core, .voice])
    #expect(Preflight.advise(Array(checks.prefix(2))) == nil)            // nothing red: she starts
    #expect(Preflight.fix(for: PreflightCheck(level: .err, name: "embedder imports", detail: "missing modules: x"))
            == .core)
    #expect(Preflight.parse(Data("[]".utf8)) == nil)
}

@Test func launcherLogEventsOfOneLauncher() {
    let text = """
    2026-12-01 10:00:00 [500] launcher started (/Users/someone/OpenAmika)
    2026-12-01 10:00:01 [500] tts: started pid 501: python main.py
    2026-12-01 10:00:01 [999] brain: started pid 9: another launcher
    2026-12-01 10:00:02 [500] embedder: started pid 502: python embed_server.py
    2026-12-01 10:00:20 [500] embedder: up
    2026-12-01 10:00:21 [500] brain: exited with code 1 — see logs/brain.log
    2026-12-01 10:01:51 [500] vision: no answer after 90s — still running, see logs/vision.log
    2026-12-01 10:02:00 [500] grace: stopping previous core (pid 4)
    2026-12-01 10:02:01 [500] could not start: RuntimeError: settings.json not found
    """
    #expect(LauncherLog.events(text, launcher: 500) == [
        .started("tts"), .started("embedder"), .up("embedder"),
        .failed("brain", detail: "exited with code 1 — see logs/brain.log"),
        .late("vision", detail: "no answer after 90s — still running, see logs/vision.log"),
        .launcherFailed("RuntimeError: settings.json not found"),
    ])
}

@Test func boardPrefersAnswersAndKeepsUnknownServices() throws {
    let install = try settings(#"{"brain_python": "p", "embedder": {"port": 8011}}"#).get()
    let board = Board.make(install.services, answering: ["embedder", "speech"],
                           events: [.started("embedder"), .started("brain"), .failed("messengers", detail: "exited"),
                                    .started("hermes"), .up("hermes")])
    #expect(board.rows.map(\.name) == ["embedder", "brain", "speech", "messengers", "hermes"])
    #expect(board.rows.map(\.state) == [.up, .starting, .up, .failed("exited"), .up])
    #expect(board.speechUp && !board.settled)
    #expect(board.troubles.map(\.name) == ["messengers"])
    let silent = Board.make(install.services, answering: [], events: [.up("brain")])
    #expect(silent.row("brain")?.state == .failed("stopped answering"))
    #expect(Board.waiting(install.services).rows.allSatisfy { $0.state == .waiting })
}

@Test func runningInstanceFromRecordAndProcessTable() {
    #expect(RunningInstance.launcherPID(Data(#"{"app": "OpenAmika", "launcher_pid": 4242}"#.utf8)) == 4242)
    #expect(RunningInstance.launcherPID(Data(#"{"launcher_pid": 0}"#.utf8)) == nil)
    let ps = """
      101 /Users/someone/OpenAmika/envs/brain/bin/python -X utf8 /Users/someone/OpenAmika/launch.py
      102 /Users/someone/OpenAmika/envs/brain/bin/python /Users/someone/OpenAmika/launch.py --check
      103 /usr/bin/python3 /Users/someone/Other/launch.py
      104 vim /Users/someone/OpenAmika/launch.py
      105 /Users/someone/OpenAmika/envs/brain/bin/python /Users/someone/OpenAmika/launch.py --no-browser
      106 /Users/someone/OpenAmika/envs/brain/bin/python /Users/someone/OpenAmika/launch.py.bak
    """
    #expect(RunningInstance.launchers(psOutput: ps, root: root) == [101, 105])
}
