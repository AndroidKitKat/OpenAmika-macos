// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// A debug mode for checking the app where nobody can look at the screen (a locked Mac, no Screen Recording
// permission): with the SnapshotFolder default set (`open OpenAmika.app --args -SnapshotFolder /some/folder`), the app
// saves a PNG of its own window at every phase and once her page has loaded, and takes the menu-bar item's actions
// from the distributed notification "org.openamika.app.debug" (object: open-window, show-pet, start-stop, restart,
// open-logs, setup-voice and not-now (her license on screen and declined; never accepted), snapshot, quit). Off unless
// that default is set.
import AppKit
import OpenAmikaCore

final class Debug {
    static let action = Notification.Name("org.openamika.app.debug")
    private let folder: URL
    private weak var delegate: AppDelegate?
    private var count = 0
    private var pending: DispatchWorkItem?
    private var observers: [NSObjectProtocol] = []

    init?(delegate: AppDelegate) {
        guard let path = UserDefaults.standard.string(forKey: "SnapshotFolder"), !path.isEmpty else { return nil }
        folder = URL(fileURLWithPath: (path as NSString).expandingTildeInPath)
        try? FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        self.delegate = delegate
        delegate.controller.log.write("debug: snapshots to \(folder.path); actions from \(Debug.action.rawValue)")
        let previous = delegate.controller.onChange
        var shown = ""
        delegate.controller.onChange = { [weak self] lifecycle in
            previous?(lifecycle)
            let now = Controller.describe(lifecycle.phase)
            guard now != shown else { return }               // a new phase or a changed row, not every health check
            shown = now
            self?.later(String(now.prefix { $0.isLetter }))
        }
        observers.append(NotificationCenter.default.addObserver(forName: MainWindow.pageLoaded, object: nil,
                                                                queue: .main) { [weak self] _ in
            DispatchQueue.main.asyncAfter(deadline: .now() + 6) { self?.snapshot("page") }   // her model loads after
        })
        observers.append(DistributedNotificationCenter.default().addObserver(forName: Debug.action, object: nil,
                                                                             queue: .main) { [weak self] note in
            self?.perform(note.object as? String ?? "")
        })
    }

    private func perform(_ action: String) {
        guard let delegate else { return }
        delegate.controller.log.write("debug: action \(action)")
        switch action {
        case "open-window": delegate.openWindow(nil)
        case "show-pet": delegate.showPet(nil)
        case "start-stop": delegate.startOrStop(nil)
        case "restart": delegate.restart(nil)
        case "open-logs": delegate.openLogs(nil)
        case "setup-voice": delegate.controller.send(.setup(.voice))      // shows her license; never accepts it
        case "not-now": delegate.controller.send(.licenseAnswer(accepted: false))
        case "snapshot": snapshot("asked")
        case "quit": NSApp.terminate(nil)
        default: delegate.controller.log.write("debug: no such action")
        }
    }

    private func later(_ name: String) {
        pending?.cancel()
        let work = DispatchWorkItem { [weak self] in self?.snapshot(name) }
        pending = work
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.8, execute: work)
    }

    /// The window as it is drawn: her page through WebKit's own snapshot, the panel through AppKit's.
    func snapshot(_ name: String) {
        guard let window = delegate?.window else { return }
        count += 1
        let file = folder.appendingPathComponent(String(format: "%02d-%@.png", count, name))
        let log = delegate?.controller.log
        if let web = window.currentWebView, !web.isHidden, web.superview?.isHidden == false {
            web.takeSnapshot(with: nil) { image, error in
                guard let image, let tiff = image.tiffRepresentation, let rep = NSBitmapImageRep(data: tiff),
                      let png = rep.representation(using: .png, properties: [:]) else {
                    log?.write("debug: no snapshot of her page: \(error?.localizedDescription ?? "?")")
                    return
                }
                try? png.write(to: file)
                log?.write("debug: snapshot \(file.path)")
            }
            return
        }
        guard let view = window.window.contentView,
              let rep = view.bitmapImageRepForCachingDisplay(in: view.bounds) else { return }
        view.cacheDisplay(in: view.bounds, to: rep)
        if let png = rep.representation(using: .png, properties: [:]) {
            try? png.write(to: file)
            log?.write("debug: snapshot \(file.path)")
        }
    }
}
