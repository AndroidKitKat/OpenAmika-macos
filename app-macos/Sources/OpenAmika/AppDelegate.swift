// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// The app: its menus (the standard ones, so copy, paste and the usual shortcuts work in her page), the menu-bar item,
// start at login, sleep and wake, and quitting (which stops what the app started).
import AppKit
import OpenAmikaCore
import PetWindow
import ServiceManagement

final class AppDelegate: NSObject, NSApplicationDelegate, NSMenuDelegate, NSMenuItemValidation {
    let controller = Controller()
    var window: MainWindow!
    var statusItem: NSStatusItem!
    let statusMenu = NSMenu()
    var quitting: (pending: Bool, now: Bool) = (false, false)
    var debug: Debug?

    /// One app: the app holds an flock on ~/Library/Caches/OpenAmika/app.lock while it runs (her pet windows, the same
    /// executable and bundle, never take it). A second copy (a double-click while it runs) asks the first one to show
    /// its window and leaves before it touches anything. The kernel drops the lock with the process.
    func applicationWillFinishLaunching(_ notification: Notification) {
        let folder = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Caches/OpenAmika")
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let fd = open(folder.appendingPathComponent("app.lock").path, O_RDWR | O_CREAT | O_CLOEXEC, 0o600)
        guard fd >= 0, flock(fd, LOCK_EX | LOCK_NB) != 0 else { return }     // ours now (kept open until exit)
        DistributedNotificationCenter.default().postNotificationName(PetWindow.showWindow, object: nil, userInfo: nil,
                                                                     deliverImmediately: true)
        exit(0)
    }

    func applicationDidFinishLaunching(_ notification: Notification) {
        controller.log.write("OpenAmika.app \(AppDelegate.version) started: \(Bundle.main.bundlePath); folder "
                             + controller.folder.root.path)
        window = MainWindow(controller: controller)
        NSApp.mainMenu = mainMenu()
        statusItem = NSStatusBar.system.statusItem(withLength: NSStatusItem.variableLength)
        statusItem.button?.image = NSImage(systemSymbolName: "sparkles", accessibilityDescription: "OpenAmika")
        statusItem.button?.image?.isTemplate = true
        statusMenu.delegate = self
        statusItem.menu = statusMenu

        controller.onChange = { [weak self] lifecycle in
            self?.window.render(lifecycle)
            self?.renderStatus(lifecycle)
        }
        controller.onOutput = { [weak self] line in self?.window.append(line) }
        controller.onShowPage = { [weak self] url in self?.window.showPage(url) }
        controller.onTerminate = { [weak self] in self?.terminate() }

        let center = NSWorkspace.shared.notificationCenter
        center.addObserver(forName: NSWorkspace.didWakeNotification, object: nil, queue: .main) { [weak self] _ in
            self?.controller.log.write("the Mac woke up")
            DispatchQueue.main.asyncAfter(deadline: .now() + 4) { self?.controller.woke() }
        }
        center.addObserver(forName: NSWorkspace.willSleepNotification, object: nil, queue: .main) { [weak self] _ in
            self?.controller.log.write("the Mac goes to sleep")
        }
        DistributedNotificationCenter.default().addObserver(forName: PetWindow.showPage, object: nil, queue: .main) {
            [weak self] note in
            guard let self, note.object as? String == self.controller.folder.root.path else { return }
            self.openWindow(nil)
            self.window.reloadPage()
        }
        DistributedNotificationCenter.default().addObserver(forName: PetWindow.showWindow, object: nil, queue: .main) {
            [weak self] _ in
            self?.controller.log.write("another copy of the app was opened: showing this one")
            self?.openWindow(nil)
        }
        debug = Debug(delegate: self)
        window.show()
        controller.send(.start)
    }

    static var version: String {
        let info = Bundle.main.infoDictionary ?? [:]
        return "\(info["CFBundleShortVersionString"] as? String ?? "?") (\(info["CFBundleVersion"] as? String ?? "?"))"
    }

    func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows flag: Bool) -> Bool {
        window.show()
        return true
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }

    /// Quit stops what this app started (she keeps running when she was started elsewhere); the app waits for it.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        if quitting.now { return .terminateNow }
        quitting.pending = true
        controller.send(.quit)
        if quitting.now { return .terminateNow }
        window.show()
        return .terminateLater
    }

    private func terminate() {
        if quitting.pending {
            quitting.now = true
            quitting.pending = false
            NSApp.reply(toApplicationShouldTerminate: true)
        } else {
            quitting.now = true
            NSApp.terminate(nil)
        }
    }

    func applicationWillTerminate(_ notification: Notification) {
        controller.log.write("OpenAmika.app quits")
    }

    // MARK: actions (the menus and the menu-bar item)

    @objc func openWindow(_ sender: Any?) {
        window.show()
    }

    @objc func startOrStop(_ sender: Any?) {
        switch controller.lifecycle.phase {
        case .starting, .running, .settingUp: controller.send(.stop)
        case .failed: controller.send(controller.lifecycle.owner == nil ? .start : .stop)
        default: controller.send(.start)
        }
    }

    @objc func restart(_ sender: Any?) {
        controller.send(.restart)
    }

    @objc func showPet(_ sender: Any?) {
        window.showPet()
    }

    @objc func openLogs(_ sender: Any?) {
        let logs = controller.folder.logs
        try? FileManager.default.createDirectory(at: logs, withIntermediateDirectories: true)
        NSWorkspace.shared.open(logs)
    }

    @objc func checkInstallation(_ sender: Any?) {
        window.runCheck()
    }

    @objc func reloadPage(_ sender: Any?) {
        window.reloadPage()
    }

    @objc func chooseFolder(_ sender: Any?) {
        guard controller.canChangeFolder else {
            alert("Stop her first", "OpenAmika runs from \(controller.folder.root.path). Stop her, then choose "
                  + "another folder.")
            return
        }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.allowsMultipleSelection = false
        panel.directoryURL = controller.folder.root
        panel.message = "Choose the OpenAmika folder (the one with launch.py and settings.json)."
        panel.prompt = "Use This Folder"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        controller.choose(folder: url)
        controller.send(.start)
    }

    @objc func toggleLogin(_ sender: Any?) {
        let service = SMAppService.mainApp
        do {
            if service.status == .enabled {
                try service.unregister()
                controller.log.write("start at login: off")
            } else {
                try service.register()
                controller.log.write("start at login: \(service.status == .enabled ? "on" : "waits for approval")")
                if service.status == .requiresApproval {
                    alert("Allow OpenAmika in Login Items",
                          "macOS asks you to allow it once: System Settings > General > Login Items.")
                    SMAppService.openSystemSettingsLoginItems()
                }
            }
        } catch {
            alert("Start at login could not be changed", error.localizedDescription)
        }
    }

    @objc func about(_ sender: Any?) {
        let credits = NSAttributedString(
            string: "Her desktop companion: this app starts, watches and stops her services and shows her page.\n\n"
                + "Amika's voice, her Live2D model and her art belong to MekaHime Inc. under a personal-use license. "
                + "They are installed in your OpenAmika folder and are not part of this app.\n\n"
                + "Folder: \(controller.folder.root.path)",
            attributes: [.font: NSFont.systemFont(ofSize: NSFont.smallSystemFontSize),
                         .foregroundColor: NSColor.labelColor])
        NSApp.orderFrontStandardAboutPanel(options: [.credits: credits])
        NSApp.activate(ignoringOtherApps: true)
    }

    @objc func openReadme(_ sender: Any?) {
        NSWorkspace.shared.open(controller.folder.file("README.md"))
    }

    func alert(_ title: String, _ text: String) {
        let alert = NSAlert()
        alert.messageText = title
        alert.informativeText = text
        alert.runModal()
    }

    // MARK: the menu-bar item

    func renderStatus(_ lifecycle: Lifecycle) {
        statusItem.button?.toolTip = "OpenAmika: " + MainWindow.headline(lifecycle.phase)
        statusItem.button?.appearsDisabled = !{ if case .running = lifecycle.phase { return true } else { return false } }()
    }

    func menuNeedsUpdate(_ menu: NSMenu) {
        guard menu === statusMenu else { return }
        menu.removeAllItems()
        let phase = controller.lifecycle.phase
        let status = NSMenuItem(title: "Amika: " + MainWindow.headline(phase), action: nil, keyEquivalent: "")
        status.isEnabled = false
        menu.addItem(status)
        menu.addItem(.separator())
        menu.addItem(item("Open Window", #selector(openWindow)))
        let pet = item("Show Desktop Pet", #selector(showPet))
        if case .running = phase {} else { pet.action = nil }
        menu.addItem(pet)
        menu.addItem(.separator())
        menu.addItem(item(AppDelegate.startStopTitle(phase), #selector(startOrStop)))
        menu.addItem(item("Restart", #selector(restart)))
        menu.addItem(item("Open Logs", #selector(openLogs)))
        menu.addItem(.separator())
        let login = item("Start at Login", #selector(toggleLogin))
        login.state = SMAppService.mainApp.status == .enabled ? .on : .off
        menu.addItem(login)
        menu.addItem(.separator())
        menu.addItem(item("Quit OpenAmika", #selector(NSApplication.terminate(_:)), target: NSApp))
    }

    static func startStopTitle(_ phase: Phase) -> String {
        switch phase {
        case .starting, .running: return "Stop"
        case .settingUp: return "Stop the Setup"
        case .failed(let failure): return failure.owner == nil ? "Start" : "Stop"
        case .stopping: return "Stopping…"
        default: return "Start"
        }
    }

    private func item(_ title: String, _ action: Selector, key: String = "", target: AnyObject? = nil) -> NSMenuItem {
        let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
        item.target = target ?? self
        return item
    }

    // MARK: the main menu: the standard App, Edit, View and Window menus, and hers

    private func mainMenu() -> NSMenu {
        let bar = NSMenu()
        func submenu(_ title: String, _ items: [NSMenuItem]) -> NSMenu {
            let menu = NSMenu(title: title)
            items.forEach(menu.addItem)
            let holder = NSMenuItem(title: title, action: nil, keyEquivalent: "")
            holder.submenu = menu
            bar.addItem(holder)
            return menu
        }
        func std(_ title: String, _ action: Selector?, _ key: String = "",
                 _ modifiers: NSEvent.ModifierFlags = [.command]) -> NSMenuItem {
            let item = NSMenuItem(title: title, action: action, keyEquivalent: key)
            item.keyEquivalentModifierMask = modifiers
            return item
        }
        let login = item("Start at Login", #selector(toggleLogin))
        _ = submenu("OpenAmika", [
            item("About OpenAmika", #selector(about)), .separator(),
            login,
            item("Choose OpenAmika Folder…", #selector(chooseFolder)), .separator(),
            std("Hide OpenAmika", #selector(NSApplication.hide(_:)), "h"),
            std("Hide Others", #selector(NSApplication.hideOtherApplications(_:)), "h", [.command, .option]),
            std("Show All", #selector(NSApplication.unhideAllApplications(_:))), .separator(),
            std("Quit OpenAmika", #selector(NSApplication.terminate(_:)), "q"),
        ])
        _ = submenu("Edit", [
            std("Undo", Selector(("undo:")), "z"),
            std("Redo", Selector(("redo:")), "z", [.command, .shift]), .separator(),
            std("Cut", #selector(NSText.cut(_:)), "x"),
            std("Copy", #selector(NSText.copy(_:)), "c"),
            std("Paste", #selector(NSText.paste(_:)), "v"),
            std("Paste and Match Style", #selector(NSTextView.pasteAsPlainText(_:)), "v", [.command, .option, .shift]),
            std("Delete", #selector(NSText.delete(_:))),
            std("Select All", #selector(NSText.selectAll(_:)), "a"), .separator(),
            std("Find…", #selector(NSResponder.performTextFinderAction(_:)), "f"),
        ])
        _ = submenu("View", [
            item("Reload Page", #selector(reloadPage), key: "r"),
            std("Actual Size", #selector(MainWindow.actualSize(_:)), "0"),
            std("Zoom In", #selector(MainWindow.zoomIn(_:)), "+"),
            std("Zoom Out", #selector(MainWindow.zoomOut(_:)), "-"), .separator(),
            std("Enter Full Screen", #selector(NSWindow.toggleFullScreen(_:)), "f", [.command, .control]),
        ])
        _ = submenu("Amika", [
            item("Start / Stop", #selector(startOrStop), key: "s"),
            item("Restart", #selector(restart)),
            item("Show Desktop Pet", #selector(showPet), key: "p"), .separator(),
            item("Check Installation", #selector(checkInstallation)),
            item("Open Logs", #selector(openLogs), key: "l"),
        ])
        let windowMenu = submenu("Window", [
            std("Minimize", #selector(NSWindow.performMiniaturize(_:)), "m"),
            std("Zoom", #selector(NSWindow.performZoom(_:))), .separator(),
            item("OpenAmika", #selector(openWindow), key: "1"), .separator(),
            std("Bring All to Front", #selector(NSApplication.arrangeInFront(_:))),
        ])
        NSApp.windowsMenu = windowMenu
        let helpMenu = submenu("Help", [item("OpenAmika README", #selector(openReadme))])
        NSApp.helpMenu = helpMenu
        return bar
    }

    func validateMenuItem(_ item: NSMenuItem) -> Bool {
        switch item.action {
        case #selector(startOrStop):
            item.title = AppDelegate.startStopTitle(controller.lifecycle.phase)
            if case .stopping = controller.lifecycle.phase { return false }
            return true
        case #selector(showPet):
            if case .running = controller.lifecycle.phase { return true }
            return false
        case #selector(restart):
            switch controller.lifecycle.phase {
            case .stopping, .settingUp, .checking, .inspecting: return false
            default: return true
            }
        case #selector(toggleLogin):
            item.state = SMAppService.mainApp.status == .enabled ? .on : .off
            return true
        case #selector(chooseFolder):
            return controller.canChangeFolder
        default:
            return true
        }
    }
}
