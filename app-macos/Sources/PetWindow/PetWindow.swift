// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// Her desktop pet window on macOS: the Use page with ?pet=1 in a WKWebView, in a borderless, see-through panel that
// floats over every Space and over full-screen apps. It is the OpenAmika app's own executable in pet mode (one app,
// one bundle id, so macOS asks for the microphone once). pet.py starts it (it hands its own process over to this
// executable, so the launcher and the speech gateway see the same process they started) with the options it takes
// itself:
//
//   OpenAmika pet --url http://localhost:53000 --root <OpenAmika folder> --instance <pet.py instance_name()>
//                 [--power] [--mic] [--voice-output | --no-voice-output] [--close-with PID] [--debug]
//
// The contract is pet.py's (see its docstring and README_IF_YOU_ARE_AI_AGENT.md §8.2):
// - while the window lives this process holds an flock on ~/Library/Caches/OpenAmika/<instance>.lock (the flag that
//   speech/pet_window.py looks at); a write to that file closes the window; a second start finds it held and leaves
//   with exit code 0. "<instance>-ready.lock" is held from her page's hand-over on.
// - --close-with PID: the window closes when that process ends.
// - window.pywebview.api in the page: handover(), handover_done(error), zoom(factor), full_page(), close(), and the
//   "pywebviewready" event; dragging an element with the class pywebview-drag-region moves the window.
// - logs/pet-window/window.json keeps x, y, width, height (points, y down from the primary screen's top edge).
// - output goes to stderr (logs/pet.log); exit code 0 when the window was closed, 1 when it failed, 2 for bad options.
import AppKit
import Darwin
import WebKit

func say(_ text: String) {
    FileHandle.standardError.write((text + "\n").data(using: .utf8)!)
}

let defaultSize = NSSize(width: 320, height: 560)   // she stands at 85 % of the window's height
let minSize = NSSize(width: 160, height: 240)
let margin: CGFloat = 24

// MARK: options

struct Options {
    var url = ""
    var root = ""
    var instance = ""
    var debug = false
    var power = false
    var mic = false
    var voiceOutput: Bool? = nil
    var closeWith: pid_t? = nil

    static func parse(_ argv: ArraySlice<String>) -> Options? {
        var options = Options()
        var rest = argv.makeIterator()
        while let arg = rest.next() {
            switch arg {
            case "--url": options.url = rest.next() ?? ""
            case "--root": options.root = rest.next() ?? ""
            case "--instance": options.instance = rest.next() ?? ""
            case "--close-with":
                guard let pid = rest.next().flatMap({ pid_t($0) }) else { return nil }
                options.closeWith = pid
            case "--debug": options.debug = true
            case "--power": options.power = true
            case "--mic": options.mic = true
            case "--voice-output": options.voiceOutput = true
            case "--no-voice-output": options.voiceOutput = false
            default: return nil
            }
        }
        return options.url.isEmpty || options.root.isEmpty || options.instance.isEmpty ? nil : options
    }
}

// MARK: the flags (speech/pet_window.py _MacOS, pet.py flag_path)

final class Flag {
    static let folder = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches/OpenAmika")

    enum Raised { case up(Flag), held, refused }

    let fd: Int32
    let path: String

    private init(fd: Int32, path: String) {
        self.fd = fd
        self.path = path
    }

    static func path(_ name: String) -> String {
        let leaf = name.components(separatedBy: "\\").last ?? name
        return folder.appendingPathComponent(leaf + ".lock").path
    }

    /// An exclusive flock on the flag's file. A look from the gateway holds a shared lock for a moment, so a held lock
    /// is asked again for a little while before it counts as held.
    static func raise(_ name: String) -> Raised {
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        } catch {
            return .refused
        }
        let path = path(name)
        let fd = open(path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        if fd < 0 {
            return errno == EACCES ? .held : .refused        // EACCES: another user's window holds it
        }
        for attempt in 0..<20 {
            if flock(fd, LOCK_EX | LOCK_NB) == 0 {
                _ = ftruncate(fd, 0)                          // "close now" requests meant for an earlier window
                return .up(Flag(fd: fd, path: path))
            }
            if errno != EWOULDBLOCK { break }
            usleep(useconds_t(5000 * (attempt + 1)))
        }
        close(fd)
        return .held
    }

    func lower() {
        close(fd)                                             // the lock goes with it
    }
}

// MARK: geometry (pet.py load_geometry, save_geometry, zoomed)

struct Geometry: Equatable {
    var x: Int, y: Int, width: Int, height: Int

    static func load(_ url: URL) -> Geometry? {
        guard let data = try? Data(contentsOf: url),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { return nil }
        func int(_ key: String) -> Int? {
            if let number = object[key] as? NSNumber { return number.intValue }
            if let text = object[key] as? String { return Int(text.trimmingCharacters(in: .whitespaces)) }
            return nil
        }
        guard let x = int("x"), let y = int("y"), let width = int("width"), let height = int("height"),
              width >= Int(minSize.width), height >= Int(minSize.height), width <= 20000, height <= 20000 else {
            return nil
        }
        return Geometry(x: x, y: y, width: width, height: height)
    }

    func save(_ url: URL) {
        let text = "{\"x\": \(x), \"y\": \(y), \"width\": \(width), \"height\": \(height)}"
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            try text.data(using: .utf8)!.write(to: url, options: .atomic)
        } catch {
            say("pet: could not save the window position (\(error.localizedDescription))")
        }
    }
}

/// Cocoa's global points have y going up from the primary screen's bottom edge; the saved geometry (like pywebview's
/// on Windows) has it going down from that screen's top edge.
enum Screens {
    static var top: CGFloat { NSScreen.screens.first?.frame.height ?? 0 }

    static func cocoa(_ geo: Geometry) -> NSRect {
        NSRect(x: CGFloat(geo.x), y: top - CGFloat(geo.y) - CGFloat(geo.height), width: CGFloat(geo.width),
               height: CGFloat(geo.height))
    }

    static func geometry(_ frame: NSRect) -> Geometry {
        Geometry(x: Int(frame.origin.x.rounded()), y: Int((top - frame.origin.y - frame.height).rounded()),
                 width: Int(frame.width.rounded()), height: Int(frame.height.rounded()))
    }

    /// The saved geometry while its centre is on a screen, else the default size at the bottom right of the primary
    /// screen's work area (pet.py placed()).
    static func placed(_ saved: Geometry?) -> NSRect {
        if let saved {
            let rect = cocoa(saved)
            let centre = NSPoint(x: rect.midX, y: rect.midY)
            if NSScreen.screens.contains(where: { $0.frame.contains(centre) }) { return rect }
        }
        let work = NSScreen.screens.first?.visibleFrame ?? NSRect(origin: .zero, size: defaultSize)
        return NSRect(x: work.maxX - defaultSize.width - margin, y: work.minY + margin, width: defaultSize.width,
                      height: defaultSize.height)
    }

    /// frame scaled by factor around its bottom centre (she keeps standing on the same spot), the aspect kept, no
    /// smaller than minSize and no taller than maxHeight (pet.py zoomed()).
    static func zoomed(_ frame: NSRect, _ factor: Double, maxHeight: CGFloat) -> NSRect {
        let scale = max(minSize.width / frame.width, minSize.height / frame.height,
                        min(CGFloat(factor), maxHeight / frame.height))
        let width = (frame.width * scale).rounded(), height = (frame.height * scale).rounded()
        return NSRect(x: frame.origin.x + ((frame.width - width) / 2).rounded(.down), y: frame.origin.y,
                      width: width, height: height)
    }
}

// MARK: the window

final class PetPanel: NSPanel {
    override var canBecomeKey: Bool { true }
    override var canBecomeMain: Bool { true }
}

/// The page's side of the bridge: what pywebview injects on Windows, here posted to WebKit's message handler.
let bridgeScript = """
(() => {
  const post = (call, args) => window.webkit.messageHandlers.openamikaPet.postMessage({call, args});
  const api = {};
  for (const name of ["handover", "handover_done", "zoom", "full_page", "close"]) {
    api[name] = (...args) => post(name, args.map((arg) => arg === undefined ? null : arg));
  }
  window.pywebview = {api};
  const ready = () => window.dispatchEvent(new CustomEvent("pywebviewready"));
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", ready, {once: true});
  else ready();
  document.addEventListener("mousedown", (event) => {
    if (event.button === 0 && event.target instanceof Element && event.target.closest(".pywebview-drag-region")) {
      post("drag", []);
    }
  }, true);
})();
"""

final class Pet: NSObject, NSApplicationDelegate, NSWindowDelegate, WKUIDelegate, WKNavigationDelegate,
                 WKScriptMessageHandlerWithReply {
    let options: Options
    let base: URL
    let held: Flag?
    var ready: Flag?
    let geometryFile: URL
    var panel: PetPanel!
    var webView: WKWebView!
    var sources: [DispatchSourceProtocol] = []
    var handoverState: [String: Any]
    var needsAudio: Bool
    var readySignalled = false
    var openPage = false
    var exitCode: Int32 = 0
    var saveLater: DispatchWorkItem?
    var lastGeometry: Geometry?

    init(options: Options, base: URL, held: Flag?, audio: [String: Any]?) {
        self.options = options
        self.base = base
        self.held = held
        geometryFile = URL(fileURLWithPath: options.root).appendingPathComponent("logs/pet-window/window.json")
        var state: [String: Any] = ["power": options.power, "mic": options.mic]
        if let voice = options.voiceOutput { state["voice_output"] = voice }
        if let audio { state["audio"] = audio }
        handoverState = state
        needsAudio = audio != nil
    }

    /// Her window runs from the app's bundle, so macOS takes it for the running app: a double-click on OpenAmika.app
    /// (or its Dock icon) reaches this process instead of starting the app. Start the app for it; when the app runs
    /// already, it brings its own window forward and the new copy leaves.
    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        say("pet: OpenAmika.app was opened while her window holds it: starting the app")
        let configuration = NSWorkspace.OpenConfiguration()
        configuration.createsNewApplicationInstance = true
        NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: configuration) { _, error in
            if let error { say("pet: could not start the OpenAmika app: \(error.localizedDescription)") }
        }
        return false
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        let frame = Screens.placed(Geometry.load(geometryFile))
        panel = PetPanel(contentRect: frame, styleMask: [.borderless, .nonactivatingPanel], backing: .buffered,
                         defer: false)
        panel.title = "OpenAmika"
        panel.isFloatingPanel = true
        panel.level = .statusBar
        panel.collectionBehavior = [.canJoinAllSpaces, .fullScreenAuxiliary, .stationary, .ignoresCycle]
        panel.hidesOnDeactivate = false
        panel.becomesKeyOnlyIfNeeded = false
        panel.isOpaque = false
        panel.backgroundColor = .clear
        panel.hasShadow = false
        panel.minSize = minSize
        panel.isReleasedWhenClosed = false
        panel.delegate = self

        let configuration = WKWebViewConfiguration()
        if #available(macOS 14.0, *) {                        // her own profile per OpenAmika folder, like WebView2's
            configuration.websiteDataStore = WKWebsiteDataStore(forIdentifier: profileID())
        }
        configuration.mediaTypesRequiringUserActionForPlayback = []    // her voice needs no click on the window
        let controller = configuration.userContentController
        controller.addUserScript(WKUserScript(source: bridgeScript, injectionTime: .atDocumentStart,
                                              forMainFrameOnly: true))
        controller.addScriptMessageHandler(self, contentWorld: .page, name: "openamikaPet")
        let preferences = configuration.preferences
        if options.debug { preferences.setValue(true, forKey: "developerExtrasEnabled") }
        // Her page asks for the microphone when it takes over from the browser tab, before anyone clicks the window;
        // WebKit otherwise holds a capture request until the page has focus. A private setting: used where it exists.
        let requiresFocus = NSSelectorFromString("_setGetUserMediaRequiresFocus:")
        if preferences.responds(to: requiresFocus) {
            typealias Setter = @convention(c) (AnyObject, Selector, Bool) -> Void
            unsafeBitCast(preferences.method(for: requiresFocus), to: Setter.self)(preferences, requiresFocus, false)
        }

        webView = WKWebView(frame: NSRect(origin: .zero, size: frame.size), configuration: configuration)
        webView.autoresizingMask = [.width, .height]
        webView.setValue(false, forKey: "drawsBackground")    // see-through wherever her page is
        webView.underPageBackgroundColor = .clear
        webView.uiDelegate = self
        webView.navigationDelegate = self
        if #available(macOS 13.3, *) { webView.isInspectable = options.debug }
        panel.contentView = webView

        watch()
        lastGeometry = Screens.geometry(panel.frame)
        var page = URLComponents(url: base.appendingPathComponent("use"), resolvingAgainstBaseURL: false)!
        page.queryItems = [URLQueryItem(name: "pet", value: "1")]
        webView.load(URLRequest(url: page.url!))
        panel.orderFrontRegardless()
        panel.makeKey()
        if #available(macOS 14.0, *) { NSApp.activate() } else { NSApp.activate(ignoringOtherApps: true) }
    }

    /// A stable profile per instance name: the 16 hex digits of pet.py's instance_name() and a fixed tail.
    func profileID() -> UUID {
        let hex = String(options.instance.suffix(16)).padding(toLength: 16, withPad: "0", startingAt: 0)
        let text = hex.prefix(8) + "-" + hex.dropFirst(8).prefix(4) + "-4" + hex.dropFirst(13).prefix(3) + "-8000-"
            + "0a6d1a5e7000"
        return UUID(uuidString: String(text)) ?? UUID(uuidString: "00000000-0000-4000-8000-0a6d1a5e7000")!
    }

    /// Close when the flag's file is written ("Bring her back here") or when --close-with's process ends.
    func watch() {
        if let held {
            let fd = open(held.path, O_EVTONLY | O_CLOEXEC)
            if fd >= 0 {
                let source = DispatchSource.makeFileSystemObjectSource(fileDescriptor: fd, eventMask: [.write, .extend],
                                                                       queue: .main)
                source.setEventHandler { [weak self] in self?.close() }
                source.setCancelHandler { Darwin.close(fd) }
                source.resume()
                sources.append(source)
            }
        }
        if let pid = options.closeWith {
            if kill(pid, 0) == 0 || errno == EPERM {
                let source = DispatchSource.makeProcessSource(identifier: pid, eventMask: .exit, queue: .main)
                source.setEventHandler { [weak self] in self?.close() }
                source.resume()
                sources.append(source)
            }
        }
    }

    // MARK: the bridge (pet.py PetApi)

    func userContentController(_ userContentController: WKUserContentController, didReceive message: WKScriptMessage,
                               replyHandler: @escaping (Any?, String?) -> Void) {
        guard message.frameInfo.isMainFrame, sameOrigin(message.frameInfo.securityOrigin),
              let body = message.body as? [String: Any], let call = body["call"] as? String else {
            replyHandler(nil, "not allowed")
            return
        }
        let args = body["args"] as? [Any] ?? []
        switch call {
        case "handover": handover { replyHandler($0, nil) }
        case "handover_done":
            handoverDone(error: args.first as? String)
            replyHandler(nil, nil)
        case "zoom":
            if let number = args.first as? NSNumber { zoom(number.doubleValue) }
            else if let text = args.first as? String, let factor = Double(text) { zoom(factor) }
            replyHandler(nil, nil)
        case "full_page":
            openPage = true
            replyHandler(nil, nil)
            close()
        case "close":
            replyHandler(nil, nil)
            close()
        case "drag":
            replyHandler(nil, nil)
            drag()
        default: replyHandler(nil, "no such call: \(call)")
        }
    }

    /// What the page that sent her here had on, once: a reload gets power and microphone off (the voice-output choice
    /// stays). The first call says her page is alive, unless an audio-device transfer waits for handover_done().
    /// A transfer that names a microphone or a speaker first lets her page see the devices by name (revealDevices).
    func handover(reply: @escaping ([String: Any]) -> Void) {
        var state = handoverState
        var next: [String: Any] = ["power": false, "mic": false]
        if let voice = state["voice_output"] { next["voice_output"] = voice }
        handoverState = next
        if !needsAudio { signalReady() }
        let named = (state["audio"] as? [String: Any])?.values.contains { ($0 as? String)?.isEmpty == false } ?? false
        guard named else { return reply(state) }
        revealDevices { error in
            if let error { state["audio_error"] = error }
            reply(state)
        }
    }

    /// WebKit hides device labels and ids from a page until it has captured once (enumerateDevices() then lists one
    /// unnamed microphone and no speaker), so her page could not find the device the browser tab named. When they are
    /// hidden, her page captures the microphone once and stops it at once (her own origin is granted it, below); then
    /// every device is listed by name. macOS asks once whether OpenAmika may use the microphone: an answer that does
    /// not come within revealSeconds, or a refusal, is the hand-over's error, and the browser tab keeps her.
    static let revealSeconds = 15.0
    static let revealScript = """
    const devices = await navigator.mediaDevices.enumerateDevices();
    if (devices.some((device) => device.label)) return "named";
    const stream = await navigator.mediaDevices.getUserMedia({audio: true});
    stream.getTracks().forEach((track) => track.stop());
    return "captured";
    """

    func revealDevices(_ done: @escaping (String?) -> Void) {
        var finished = false
        let finish = { (error: String?) in
            guard !finished else { return }
            finished = true
            done(error)
        }
        let unseen = "Her desktop window cannot see your audio devices by name until macOS lets OpenAmika use the "
            + "microphone"
        DispatchQueue.main.asyncAfter(deadline: .now() + Pet.revealSeconds) {
            finish(unseen + ", and macOS did not answer within \(Int(Pet.revealSeconds)) s. Allow it in System "
                   + "Settings > Privacy & Security > Microphone, then try again.")
        }
        webView.callAsyncJavaScript(Pet.revealScript, arguments: [:], in: nil, in: .page) { result in
            switch result {
            case .success: finish(nil)
            case .failure(let error):
                let reason = (error as NSError).userInfo["WKJavaScriptExceptionMessage"] as? String
                    ?? error.localizedDescription
                say("pet: the device list stays hidden: " + reason)
                finish(unseen + " (\(reason)). Allow it in System Settings > Privacy & Security > Microphone, then "
                       + "try again.")
            }
        }
    }

    func handoverDone(error: String?) {
        if let error, !error.isEmpty {
            say("pet: " + String(error.prefix(500)))
            close()
            return
        }
        needsAudio = false
        signalReady()
    }

    func signalReady() {
        guard !readySignalled else { return }
        readySignalled = true
        if case .up(let flag) = Flag.raise(options.instance + "-ready") { ready = flag }
    }

    /// Bigger or smaller around her feet, within her screen's work area.
    func zoom(_ factor: Double) {
        guard factor.isFinite, factor > 0 else { return }
        let screen = panel.screen ?? NSScreen.main
        let maxHeight = screen?.visibleFrame.height ?? panel.frame.height
        panel.setFrame(Screens.zoomed(panel.frame, factor, maxHeight: maxHeight), display: true)
    }

    /// Her page saw a press on her (pywebview-drag-region): the window follows the mouse until it is released.
    func drag() {
        guard NSEvent.pressedMouseButtons & 1 == 1 else { return }
        let start = NSEvent.mouseLocation, origin = panel.frame.origin
        while let event = NSApp.nextEvent(matching: [.leftMouseDragged, .leftMouseUp], until: .distantFuture,
                                          inMode: .eventTracking, dequeue: true), event.type == .leftMouseDragged {
            let now = NSEvent.mouseLocation
            panel.setFrameOrigin(NSPoint(x: origin.x + now.x - start.x, y: origin.y + now.y - start.y))
        }
    }

    func sameOrigin(_ origin: WKSecurityOrigin) -> Bool {
        let port = base.port ?? 0
        return origin.protocol.lowercased() == (base.scheme ?? "").lowercased()
            && origin.host.lowercased() == (base.host ?? "").lowercased() && origin.port == port && !origin.host.isEmpty
    }

    // MARK: the microphone: her own page only; anything else keeps WebKit's prompt. macOS asks once for this app.

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        decisionHandler(type == .microphone && sameOrigin(origin) ? .grant : .prompt)
    }

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        say("Her page could not be loaded from \(base.absoluteString): \(error.localizedDescription)")
        exitCode = 1
        close()
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        say("pet: her page's web process ended; loading it again")
        webView.reload()
    }

    // MARK: position memory and the way out

    func windowDidMove(_ notification: Notification) { changed() }
    func windowDidResize(_ notification: Notification) { changed() }

    func changed() {
        lastGeometry = Screens.geometry(panel.frame)
        saveLater?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.save() }
        saveLater = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6, execute: work)
    }

    func save() {
        saveLater?.cancel()
        saveLater = nil
        lastGeometry?.save(geometryFile)
    }

    func close() {
        panel?.close()
    }

    func windowWillClose(_ notification: Notification) {
        if lastGeometry != Geometry.load(geometryFile) { save() }
        sources.forEach { $0.cancel() }
        ready?.lower()                       // before the browser page below opens: it asks "is her window open?"
        held?.lower()
        if openPage, exitCode == 0 {
            if ProcessInfo.processInfo.environment[PetWindow.appEnvironment] != nil {
                // the app started her (its launcher, its gateway, then pet.py): its own window takes her back
                DistributedNotificationCenter.default().postNotificationName(
                    PetWindow.showPage, object: URL(fileURLWithPath: options.root).standardizedFileURL.path,
                    userInfo: nil, deliverImmediately: true)
            } else {
                NSWorkspace.shared.open(base.appendingPathComponent("use"))
            }
        }
        exit(exitCode)
    }
}

// MARK: main

public enum PetWindow {
    /// Set by the app for everything it starts: its own executable, which pet.py hands over to.
    public static let appEnvironment = "OPENAMIKA_APP"
    /// Her pet window's "full page": the app that started her shows her page in its window (object: the folder).
    public static let showPage = Notification.Name("org.openamika.app.show-page")
    /// A second copy of the app (a double-click while it runs) asks the running one to show its window.
    public static let showWindow = Notification.Name("org.openamika.app.show-window")

    /// Her desktop pet window for `arguments` (what follows `pet` on the command line); never returns.
    public static func run(_ arguments: ArraySlice<String>) -> Never {
        guard let options = Options.parse(arguments), let base = URL(string: options.url), base.scheme != nil,
              base.host != nil else {
            say("usage: OpenAmika pet --url URL --root FOLDER --instance NAME [--power] [--mic] "
                + "[--voice-output|--no-voice-output] [--close-with PID] [--debug]  (pet.py starts it)")
            exit(2)
        }
        var audio: [String: Any]? = nil
        if let text = ProcessInfo.processInfo.environment["AMIKA_PET_AUDIO"], text != "null" {
            guard let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] else {
                say("Invalid desktop audio selections.")
                exit(2)
            }
            audio = object
        }
        var held: Flag? = nil
        switch Flag.raise(options.instance) {
        case .up(let flag): held = flag
        case .held:
            say("Her desktop pet window is already open.")
            exit(0)
        case .refused: break                 // she opens all the same, unseen by the web UI's button
        }
        let app = NSApplication.shared
        app.setActivationPolicy(.accessory)
        let pet = Pet(options: options, base: base, held: held, audio: audio)
        app.delegate = pet
        app.run()
        exit(0)
    }
}
