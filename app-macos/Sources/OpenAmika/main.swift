// Copyright (c) 2026 MekaHime Inc.
// SPDX-License-Identifier: MIT
//
// OpenAmika.app: double-click starts her. `OpenAmika pet …` (what pet.py hands its process over to) is her desktop pet
// window, the same executable and so the same app to macOS: one bundle id, one microphone permission.
import AppKit
import PetWindow

let arguments = CommandLine.arguments
if arguments.count > 1, arguments[1] == "pet" {
    PetWindow.run(arguments.dropFirst(2))
}

let app = NSApplication.shared
let delegate = AppDelegate()
app.delegate = delegate
app.setActivationPolicy(.regular)
app.run()
