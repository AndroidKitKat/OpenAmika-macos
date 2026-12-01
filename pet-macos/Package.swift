// swift-tools-version:5.9
// Her desktop pet window on macOS (pet.py hands over to it): AppKit + WebKit, nothing else.
// Built into envs/pet/OpenAmika.app by scripts/build_pet_macos.py.
import PackageDescription

let package = Package(
    name: "OpenAmikaPet",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(name: "OpenAmikaPet", path: "Sources/OpenAmikaPet"),
    ]
)
