// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// Her window: while she comes up (and for setup, her license and failures) a panel that says what happens; once her
// page answers, the Use page in a WKWebView with the microphone and the camera granted to her own origin, audio that
// starts without a click, and links to other sites opened in the default browser.
import AppKit
import CryptoKit
import OpenAmikaCore
import WebKit

final class MainWindow: NSObject, NSWindowDelegate, WKUIDelegate, WKNavigationDelegate {
    let controller: Controller
    let window: NSWindow
    private let panel = Panel()
    private let web = NSView()
    private let banner = NSTextField(wrappingLabelWithString: "")
    private var webView: WKWebView?
    private var page: URL?
    private var startedAt: Date?
    private var clock: Timer?
    private var consolePhase: String?

    init(controller: Controller) {
        self.controller = controller
        window = NSWindow(contentRect: NSRect(x: 0, y: 0, width: 1100, height: 780),
                          styleMask: [.titled, .closable, .miniaturizable, .resizable, .fullSizeContentView],
                          backing: .buffered, defer: false)
        super.init()
        window.title = "OpenAmika"
        window.minSize = NSSize(width: 560, height: 460)
        window.isReleasedWhenClosed = false
        window.collectionBehavior = [.fullScreenPrimary]
        window.tabbingMode = .disallowed
        window.delegate = self
        window.center()
        window.setFrameAutosaveName("OpenAmikaMain")      // her window opens where it was left

        let content = NSView()
        window.contentView = content
        for view in [panel, web] as [NSView] {
            view.translatesAutoresizingMaskIntoConstraints = false
            content.addSubview(view)
            NSLayoutConstraint.activate([
                view.leadingAnchor.constraint(equalTo: content.leadingAnchor),
                view.trailingAnchor.constraint(equalTo: content.trailingAnchor),
                view.topAnchor.constraint(equalTo: content.safeAreaLayoutGuide.topAnchor),
                view.bottomAnchor.constraint(equalTo: content.bottomAnchor),
            ])
        }
        banner.translatesAutoresizingMaskIntoConstraints = false
        banner.drawsBackground = true
        banner.backgroundColor = NSColor.systemOrange.withAlphaComponent(0.18)
        banner.font = NSFont.systemFont(ofSize: NSFont.smallSystemFontSize)
        banner.isHidden = true
        web.addSubview(banner)
        NSLayoutConstraint.activate([
            banner.leadingAnchor.constraint(equalTo: web.leadingAnchor),
            banner.trailingAnchor.constraint(equalTo: web.trailingAnchor),
            banner.topAnchor.constraint(equalTo: web.topAnchor),
        ])
        web.isHidden = true
        panel.owner = self
    }

    func show() {
        window.makeKeyAndOrderFront(nil)
        NSApp.activate(ignoringOtherApps: true)
    }

    // MARK: rendering a phase

    static func headline(_ phase: Phase) -> String {
        switch phase {
        case .idle: return "resting"
        case .inspecting: return "looking at her folder"
        case .notInstalled: return "not set up"
        case .checking: return "checking her installation"
        case .needsSetup: return "needs setup"
        case .voiceLicense: return "waiting for your answer on her license"
        case .settingUp: return "setting up"
        case .starting(_, let board): return "waking up (\(board.upCount) of \(board.rows.count) ready)"
        case .running(let owner, let board):
            let trouble = board.troubles.isEmpty ? "" : ", \(board.troubles.count) part(s) not working"
            return (owner == .attached ? "running (started elsewhere)" : "running") + trouble
        case .stopping: return "stopping"
        case .failed(let failure): return failure.title
        }
    }

    func render(_ lifecycle: Lifecycle) {
        let phase = lifecycle.phase
        if case .running(_, let board) = phase {
            panel.isHidden = true
            web.isHidden = false
            let troubles = board.troubles.map { row -> String in
                switch row.state {
                case .failed(let why), .late(let why): return "\(row.name): \(why) (\(row.log))"
                default: return row.name
                }
            }
            banner.stringValue = troubles.isEmpty ? "" : "  Not working: " + troubles.joined(separator: " · ")
            banner.isHidden = troubles.isEmpty
            stopClock()
            return
        }
        web.isHidden = true
        panel.isHidden = false
        let folder = controller.folder.root.path
        switch phase {
        case .idle:
            panel.configure(title: "Amika is resting", message: "Start her when you want to talk with her.\n\(folder)",
                            buttons: [.init("Start", #selector(start), primary: true)])
        case .inspecting:
            panel.configure(title: "Looking at your OpenAmika folder…", message: folder, busy: true)
        case .notInstalled(let problem):
            var buttons: [Panel.Button] = []
            if problem.setupFixes { buttons.append(.init("Run the Setup", #selector(setupCore), primary: true)) }
            buttons += [.init("Choose Folder…", #selector(AppDelegate.chooseFolder), toApp: true),
                        .init("Try Again", #selector(start), primary: !problem.setupFixes)]
            panel.configure(title: "OpenAmika is not set up here", message: problem.message
                                + (problem.setupFixes ? "\n\nThe setup (scripts/setup_macos.sh) makes her environments, "
                                    + "downloads her models and writes settings.json. It takes 30 to 60 minutes the "
                                    + "first time and can run again safely." : ""), buttons: buttons)
        case .checking:
            panel.configure(title: "Checking her installation…",
                            message: "launch.py --check looks at her environments, models, ports and files.",
                            busy: true)
        case .needsSetup(let advice):
            var buttons: [Panel.Button] = []
            if advice.fixes.contains(.core) {
                buttons.append(.init("Run the Setup", #selector(setupCore), primary: true))
            }
            if advice.fixes.contains(.voice) {
                buttons.append(.init("Install Her Voice…", #selector(setupVoice), primary: !advice.fixes.contains(.core)))
            }
            buttons += [.init("Start Anyway", #selector(startAnyway), primary: advice.fixes.isEmpty),
                        .init("Open Logs", #selector(AppDelegate.openLogs), toApp: true)]
            panel.configure(title: "Something she needs is missing",
                            message: "The pre-flight found \(advice.problems.count) problem(s). "
                                + (advice.fixes.isEmpty ? "No setup fixes these; the lines say what to do."
                                   : "The setup can fix them.") + " She can start anyway; the parts named here will "
                                + "not work.",
                            rows: advice.problems.map { Panel.Row(color: .systemRed, name: $0.name, detail: $0.detail) },
                            buttons: buttons)
        case .voiceLicense(let terms):
            guard let terms else {
                panel.configure(title: "Reading her license…", message: "", busy: true)
                break
            }
            panel.configure(title: "Her voice and her Live2D model", message: "They are MekaHime's, under this "
                                + "license. They are installed only if you accept it. Nobody accepts it for you.",
                            console: terms,
                            consent: "I have read these terms, I am 18 or older, and I accept them",
                            buttons: [.init("Not Now", #selector(declineLicense), cancel: true),
                                      .init("Read the Full License", #selector(readLicense)),
                                      .init("Accept and Install", #selector(acceptLicense), needsConsent: true)])
        case .settingUp(let kind):
            let fresh = consolePhase != "\(kind)"
            consolePhase = "\(kind)"
            panel.configure(title: kind.title + "…", message: kind == .core
                                ? "scripts/setup_macos.sh. Running it again later is safe: what is installed is kept."
                                : "scripts/setup_tts.py --accept-voice-license (you accepted her license).",
                            busy: true, console: fresh ? "" : nil,
                            buttons: [.init("Stop the Setup", #selector(AppDelegate.startOrStop), toApp: true)])
            return
        case .starting(let owner, let board):
            if startedAt == nil { startedAt = Date() }
            startClock()
            panel.configure(title: "Amika is waking up…",
                            message: (owner == .attached ? "She was started elsewhere; this window follows her. "
                                      : "Her parts start one after another; this takes about half a minute. ")
                                + elapsed(),
                            busy: true, rows: board.rows.map(MainWindow.row),
                            buttons: [.init("Stop", #selector(AppDelegate.startOrStop), toApp: true)])
            consolePhase = nil
            return
        case .stopping(let next):
            panel.configure(title: next == .quit ? "Stopping her before OpenAmika quits…" : "Stopping her…",
                            message: "Everything this app started is stopped, and her ports are freed.", busy: true)
        case .failed(let failure):
            let path = failure.log.map { controller.folder.file($0).path }
            var buttons: [Panel.Button] = []
            if let path { buttons.append(.init("Open the Log", #selector(openFailureLog), info: path)) }
            buttons.append(.init("Open Logs Folder", #selector(AppDelegate.openLogs), toApp: true))
            if failure.owner != nil { buttons.append(.init("Stop", #selector(AppDelegate.startOrStop), toApp: true)) }
            buttons.append(.init(failure.owner == nil ? "Start Again" : "Restart", #selector(AppDelegate.restart),
                                 primary: true, toApp: true))
            panel.configure(title: failure.title,
                            message: failure.detail + (path.map { "\n\nThe log says more: \($0)" } ?? ""),
                            buttons: buttons)
        case .running:
            break
        }
        consolePhase = nil
        startedAt = nil
        stopClock()
    }

    private static func row(_ row: ServiceRow) -> Panel.Row {
        switch row.state {
        case .waiting: return Panel.Row(color: .tertiaryLabelColor, name: row.name, detail: "waiting")
        case .starting: return Panel.Row(color: .systemYellow, name: row.name, detail: "starting…")
        case .up: return Panel.Row(color: .systemGreen, name: row.name, detail: "ready")
        case .late(let why): return Panel.Row(color: .systemOrange, name: row.name, detail: why)
        case .failed(let why): return Panel.Row(color: .systemRed, name: row.name, detail: why)
        }
    }

    private func elapsed() -> String {
        guard let startedAt else { return "" }
        return "\(Int(Date().timeIntervalSince(startedAt))) s"
    }

    private func startClock() {
        guard clock == nil else { return }
        clock = Timer.scheduledTimer(withTimeInterval: 1, repeats: true) { [weak self] _ in
            guard let self else { return }
            self.render(self.controller.lifecycle)
        }
    }

    private func stopClock() {
        clock?.invalidate()
        clock = nil
    }

    func append(_ line: String) {
        panel.append(line)
    }

    // MARK: panel actions

    @objc func start() { controller.send(.start) }
    @objc func startAnyway() { controller.send(.startAnyway) }
    @objc func setupCore() { controller.send(.setup(.core)) }
    @objc func setupVoice() { controller.send(.setup(.voice)) }
    @objc func declineLicense() { controller.send(.licenseAnswer(accepted: false)) }
    @objc func acceptLicense() {
        guard panel.consented else { return }            // the button is off until the box is ticked; twice sure
        controller.log.write("her license: accepted by the person in the app")
        controller.send(.licenseAnswer(accepted: true))
    }
    @objc func readLicense() {
        NSWorkspace.shared.open(URL(string: "https://huggingface.co/MekaHime/MekaHime_Amika/blob/main/LICENSE")!)
    }
    @objc func openFailureLog(_ sender: NSButton) {
        guard let path = sender.identifier?.rawValue else { return }
        let url = URL(fileURLWithPath: path)
        if FileManager.default.fileExists(atPath: path) {
            NSWorkspace.shared.activateFileViewerSelecting([url])
            NSWorkspace.shared.open(url)
        } else {
            NSWorkspace.shared.open(url.deletingLastPathComponent())
        }
    }

    /// Check Installation (Amika menu): what the setups' own checks say, in the panel; nothing is changed.
    func runCheck() {
        guard case .idle = controller.lifecycle.phase else {
            if case .running = controller.lifecycle.phase {} else {
                NSSound.beep()
                return
            }
            show()
            let alert = NSAlert()
            alert.messageText = "She is running"
            alert.informativeText = "The installation check runs while she rests: Stop her first."
            alert.runModal()
            return
        }
        show()
        panel.configure(title: "Checking her installation…", message: "scripts/setup_macos.sh --check, then "
                            + "scripts/setup_tts.py --verify. Nothing is installed or changed.", busy: true, console: "")
        let root = controller.folder.root
        let brain = try? Settings.inspect(controller.folder).get().brainPython
        DispatchQueue.global().async {
            var codes: [Int32] = []
            for (exe, args) in [(URL(fileURLWithPath: "/bin/sh"), ["scripts/setup_macos.sh", "--check"])]
                + (brain.map { [($0, ["-X", "utf8", "scripts/setup_tts.py", "--verify"])] } ?? []) {
                let (code, text) = Processes.capture(exe, args, in: root, timeout: 600)
                codes.append(code)
                DispatchQueue.main.async {
                    self.panel.append("$ " + ([exe.lastPathComponent] + args).joined(separator: " "))
                    text.split(separator: "\n", omittingEmptySubsequences: false).forEach { self.panel.append(String($0)) }
                }
            }
            DispatchQueue.main.async {
                let good = codes.allSatisfy { $0 == 0 }
                self.panel.configure(title: good ? "Her installation is complete" : "Something is missing",
                                     message: good ? "Both checks passed." : "The lines marked !! say what; the setup "
                                        + "fixes them.", console: nil,
                                     buttons: [.init("Done", #selector(self.start), primary: true)]
                                        + (good ? [] : [.init("Run the Setup", #selector(self.setupCore))]))
            }
        }
    }

    // MARK: her page

    func showPage(_ url: URL) {
        page = url
        let view = webView ?? makeWebView()
        if view.url == nil || view.url?.host != url.host || view.url?.port != url.port {
            view.load(URLRequest(url: url))
        }
        web.isHidden = false
        panel.isHidden = true
        show()
    }

    func reloadPage() {
        guard let webView else { return }
        if webView.url == nil, let page { webView.load(URLRequest(url: page)) } else { webView.reload() }
    }

    /// Her page's own "Desktop pet" button: the page hands her session over to her pet window the way it always does.
    func showPet() {
        guard let webView, webView.url != nil else { return }
        let script = """
        (() => { const b = document.getElementById("petBtn"); if (!b || b.hidden || b.disabled) return "hidden"; \
        b.click(); return "clicked"; })()
        """
        webView.evaluateJavaScript(script) { [weak self] result, error in
            self?.controller.log.write("desktop pet: \(result as? String ?? error?.localizedDescription ?? "?")")
            if (result as? String) == "hidden" {
                let alert = NSAlert()
                alert.messageText = "Her page does not offer the desktop pet right now"
                alert.informativeText = "It shows only once her page is loaded on this Mac and her desktop window "
                    + "is installed."
                alert.runModal()
            }
        }
    }

    var currentWebView: WKWebView? { webView }

    private func makeWebView() -> WKWebView {
        let configuration = WKWebViewConfiguration()
        if #available(macOS 14.0, *) {                    // her own website data per OpenAmika folder
            configuration.websiteDataStore = WKWebsiteDataStore(forIdentifier: profile())
        }
        configuration.mediaTypesRequiringUserActionForPlayback = []
        configuration.preferences.isElementFullscreenEnabled = true
        if UserDefaults.standard.bool(forKey: "WebInspector") {
            configuration.preferences.setValue(true, forKey: "developerExtrasEnabled")
        }
        let view = WKWebView(frame: web.bounds, configuration: configuration)
        view.translatesAutoresizingMaskIntoConstraints = false
        view.uiDelegate = self
        view.navigationDelegate = self
        view.allowsBackForwardNavigationGestures = true
        view.allowsMagnification = true
        if #available(macOS 13.3, *) { view.isInspectable = UserDefaults.standard.bool(forKey: "WebInspector") }
        web.addSubview(view, positioned: .below, relativeTo: banner)
        NSLayoutConstraint.activate([
            view.leadingAnchor.constraint(equalTo: web.leadingAnchor),
            view.trailingAnchor.constraint(equalTo: web.trailingAnchor),
            view.topAnchor.constraint(equalTo: web.topAnchor),
            view.bottomAnchor.constraint(equalTo: web.bottomAnchor),
        ])
        webView = view
        return view
    }

    private func profile() -> UUID {
        let digest = Array(SHA256.hash(data: Data(("window:" + controller.folder.root.path).utf8)))
        var bytes = Array(digest.prefix(16))
        bytes[6] = (bytes[6] & 0x0F) | 0x40
        bytes[8] = (bytes[8] & 0x3F) | 0x80
        return UUID(uuid: (bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7], bytes[8],
                           bytes[9], bytes[10], bytes[11], bytes[12], bytes[13], bytes[14], bytes[15]))
    }

    /// Her own origin: the address she runs at, by any loopback name.
    private func own(_ url: URL?) -> Bool {
        guard let url, let page, ["http", "https"].contains(url.scheme ?? "") else { return false }
        let local: Set<String> = ["localhost", "127.0.0.1", "::1", "[::1]"]
        return local.contains(url.host ?? "") && url.port == page.port
    }

    private func own(_ origin: WKSecurityOrigin) -> Bool {
        var parts = URLComponents()
        parts.scheme = origin.protocol
        parts.host = origin.host
        parts.port = origin.port
        return own(parts.url)
    }

    func webView(_ webView: WKWebView, requestMediaCapturePermissionFor origin: WKSecurityOrigin,
                 initiatedByFrame frame: WKFrameInfo, type: WKMediaCaptureType,
                 decisionHandler: @escaping (WKPermissionDecision) -> Void) {
        decisionHandler(own(origin) ? .grant : .prompt)      // macOS still asks once whether OpenAmika may use them
    }

    func webView(_ webView: WKWebView, decidePolicyFor action: WKNavigationAction,
                 decisionHandler: @escaping (WKNavigationActionPolicy) -> Void) {
        guard let url = action.request.url else { return decisionHandler(.allow) }
        let mainFrame = action.targetFrame?.isMainFrame ?? true
        if own(url) || ["about", "blob", "data"].contains(url.scheme ?? "") || !mainFrame {
            return decisionHandler(.allow)
        }
        NSWorkspace.shared.open(url)                          // another site: the default browser
        decisionHandler(.cancel)
    }

    func webView(_ webView: WKWebView, createWebViewWith configuration: WKWebViewConfiguration,
                 for action: WKNavigationAction, windowFeatures: WKWindowFeatures) -> WKWebView? {
        if let url = action.request.url {
            if own(url) { webView.load(URLRequest(url: url)) } else { NSWorkspace.shared.open(url) }
        }
        return nil
    }

    func webView(_ webView: WKWebView, didFinish navigation: WKNavigation!) {
        controller.log.write("her page loaded: \(webView.url?.absoluteString ?? "?")")
        NotificationCenter.default.post(name: MainWindow.pageLoaded, object: self)
    }

    static let pageLoaded = Notification.Name("OpenAmikaPageLoaded")

    func webView(_ webView: WKWebView, didFailProvisionalNavigation navigation: WKNavigation!, withError error: Error) {
        controller.log.write("her page did not load: \(error.localizedDescription); trying again in 2 s")
        DispatchQueue.main.asyncAfter(deadline: .now() + 2) { [weak self] in
            guard let self, case .running = self.controller.lifecycle.phase, let page = self.page else { return }
            webView.load(URLRequest(url: page))
        }
    }

    func webViewWebContentProcessDidTerminate(_ webView: WKWebView) {
        controller.log.write("her page's web process ended; loading it again")
        webView.reload()
    }

    func webView(_ webView: WKWebView, runJavaScriptAlertPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping () -> Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.beginSheetModal(for: window) { _ in completionHandler() }
    }

    func webView(_ webView: WKWebView, runJavaScriptConfirmPanelWithMessage message: String,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (Bool) -> Void) {
        let alert = NSAlert()
        alert.messageText = message
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { completionHandler($0 == .alertFirstButtonReturn) }
    }

    func webView(_ webView: WKWebView, runJavaScriptTextInputPanelWithPrompt prompt: String, defaultText: String?,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping (String?) -> Void) {
        let alert = NSAlert()
        alert.messageText = prompt
        let field = NSTextField(frame: NSRect(x: 0, y: 0, width: 320, height: 24))
        field.stringValue = defaultText ?? ""
        alert.accessoryView = field
        alert.addButton(withTitle: "OK")
        alert.addButton(withTitle: "Cancel")
        alert.beginSheetModal(for: window) { completionHandler($0 == .alertFirstButtonReturn ? field.stringValue : nil) }
    }

    func webView(_ webView: WKWebView, runOpenPanelWith parameters: WKOpenPanelParameters,
                 initiatedByFrame frame: WKFrameInfo, completionHandler: @escaping ([URL]?) -> Void) {
        let panel = NSOpenPanel()
        panel.allowsMultipleSelection = parameters.allowsMultipleSelection
        panel.canChooseDirectories = parameters.allowsDirectories
        panel.beginSheetModal(for: window) { completionHandler($0 == .OK ? panel.urls : nil) }
    }

    // MARK: View menu

    @objc func actualSize(_ sender: Any?) { webView?.pageZoom = 1 }
    @objc func zoomIn(_ sender: Any?) { webView.map { $0.pageZoom = min(3, $0.pageZoom + 0.1) } }
    @objc func zoomOut(_ sender: Any?) { webView.map { $0.pageZoom = max(0.5, $0.pageZoom - 0.1) } }
}

/// The panel: a title, a message, rows with a coloured dot, an output console, a consent box and buttons.
final class Panel: NSView {
    struct Row {
        let color: NSColor
        let name: String
        let detail: String
    }

    struct Button {
        let title: String
        let action: Selector
        var primary = false
        var cancel = false
        var toApp = false
        var needsConsent = false
        var info: String? = nil

        init(_ title: String, _ action: Selector, primary: Bool = false, cancel: Bool = false, toApp: Bool = false,
             needsConsent: Bool = false, info: String? = nil) {
            self.title = title
            self.action = action
            self.primary = primary
            self.cancel = cancel
            self.toApp = toApp
            self.needsConsent = needsConsent
            self.info = info
        }
    }

    weak var owner: AnyObject?
    private let icon = NSImageView()
    private let spinner = NSProgressIndicator()
    private let title = NSTextField(labelWithString: "")
    private let message = NSTextField(wrappingLabelWithString: "")
    private let rows = NSStackView()
    private let consoleScroll = NSTextView.scrollableTextView()
    private var console: NSTextView { consoleScroll.documentView as! NSTextView }
    private let consent = NSButton(checkboxWithTitle: "", target: nil, action: nil)
    private let buttons = NSStackView()
    private var consentButtons: [NSButton] = []

    var consented: Bool { !consent.isHidden && consent.state == .on }

    override init(frame: NSRect) {
        super.init(frame: frame)
        icon.image = NSApp.applicationIconImage
        icon.imageScaling = .scaleProportionallyUpOrDown
        spinner.style = .spinning
        spinner.controlSize = .small
        title.font = NSFont.systemFont(ofSize: 22, weight: .semibold)
        title.lineBreakMode = .byTruncatingTail
        message.font = NSFont.systemFont(ofSize: 13)
        message.textColor = .secondaryLabelColor
        message.isSelectable = true
        rows.orientation = .vertical
        rows.alignment = .leading
        rows.spacing = 6
        console.isEditable = false
        console.font = NSFont.monospacedSystemFont(ofSize: 11, weight: .regular)
        console.textContainerInset = NSSize(width: 6, height: 6)
        consoleScroll.borderType = .bezelBorder
        consent.target = self
        consent.action = #selector(consentChanged)
        buttons.orientation = .horizontal
        buttons.spacing = 10

        let heading = NSStackView(views: [title, spinner])
        heading.spacing = 10
        let stack = NSStackView(views: [icon, heading, message, rows, consoleScroll, consent, buttons])
        stack.orientation = .vertical
        stack.alignment = .leading
        stack.spacing = 14
        stack.translatesAutoresizingMaskIntoConstraints = false
        addSubview(stack)
        NSLayoutConstraint.activate([
            icon.widthAnchor.constraint(equalToConstant: 72),
            icon.heightAnchor.constraint(equalToConstant: 72),
            stack.leadingAnchor.constraint(equalTo: leadingAnchor, constant: 40),
            stack.trailingAnchor.constraint(equalTo: trailingAnchor, constant: -40),
            stack.topAnchor.constraint(equalTo: topAnchor, constant: 32),
            stack.bottomAnchor.constraint(lessThanOrEqualTo: bottomAnchor, constant: -28),
            message.widthAnchor.constraint(equalTo: stack.widthAnchor),
            consoleScroll.widthAnchor.constraint(equalTo: stack.widthAnchor),
            consoleScroll.heightAnchor.constraint(greaterThanOrEqualToConstant: 220),
        ])
        let fill = consoleScroll.bottomAnchor.constraint(equalTo: bottomAnchor, constant: -110)
        fill.priority = .defaultLow
        fill.isActive = true
    }

    required init?(coder: NSCoder) { fatalError("not from a nib") }

    /// console: nil keeps it as it is (hidden unless it was shown); "" shows it empty; text replaces it.
    func configure(title: String, message: String, busy: Bool = false, rows: [Row] = [], console: String? = nil,
                   consent: String? = nil, buttons: [Button] = []) {
        self.title.stringValue = title
        self.message.stringValue = message
        self.message.isHidden = message.isEmpty
        busy ? spinner.startAnimation(nil) : spinner.stopAnimation(nil)
        spinner.isHidden = !busy
        self.rows.arrangedSubviews.forEach { $0.removeFromSuperview() }
        for row in rows { self.rows.addArrangedSubview(Panel.view(row)) }
        self.rows.isHidden = rows.isEmpty
        if let console {
            self.console.string = console
            consoleScroll.isHidden = false
        } else if consent != nil || !rows.isEmpty {
            consoleScroll.isHidden = true
        }
        if rows.isEmpty, console == nil, self.console.string.isEmpty { consoleScroll.isHidden = true }
        self.consent.title = consent ?? ""
        self.consent.state = .off
        self.consent.isHidden = consent == nil
        self.buttons.arrangedSubviews.forEach { $0.removeFromSuperview() }
        consentButtons = []
        for spec in buttons {
            let button = NSButton(title: spec.title, target: spec.toApp ? NSApp.delegate : owner, action: spec.action)
            button.bezelStyle = .rounded
            if spec.primary { button.keyEquivalent = "\r" }
            if spec.cancel { button.keyEquivalent = "\u{1b}" }
            if let info = spec.info { button.identifier = NSUserInterfaceItemIdentifier(info) }
            if spec.needsConsent {
                button.isEnabled = false
                consentButtons.append(button)
            }
            self.buttons.addArrangedSubview(button)
        }
    }

    @objc private func consentChanged() {
        consentButtons.forEach { $0.isEnabled = consent.state == .on }
    }

    func append(_ line: String) {
        consoleScroll.isHidden = false
        let atEnd = console.visibleRect.maxY >= console.bounds.maxY - 20
        console.textStorage?.append(NSAttributedString(string: line + "\n", attributes: [
            .font: NSFont.monospacedSystemFont(ofSize: 11, weight: .regular), .foregroundColor: NSColor.textColor]))
        if atEnd { console.scrollToEndOfDocument(nil) }
    }

    private static func view(_ row: Row) -> NSView {
        let dot = NSTextField(labelWithString: "●")
        dot.textColor = row.color
        let name = NSTextField(labelWithString: row.name)
        name.font = NSFont.systemFont(ofSize: 13, weight: .medium)
        name.widthAnchor.constraint(equalToConstant: 130).isActive = true
        let detail = NSTextField(wrappingLabelWithString: row.detail)
        detail.textColor = .secondaryLabelColor
        detail.isSelectable = true
        let line = NSStackView(views: [dot, name, detail])
        line.alignment = .firstBaseline
        line.spacing = 8
        return line
    }
}
