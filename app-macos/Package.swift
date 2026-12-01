// swift-tools-version:5.9
// OpenAmika for macOS: one app that starts, watches and stops her (launch.py does the work) and shows her page, and,
// started as `OpenAmika pet …` by pet.py, her desktop pet window. AppKit, WebKit and ServiceManagement, nothing else.
// Built into envs/app/OpenAmika.app by app-macos/build.py; design in app-macos/README.md.
import PackageDescription

let package = Package(
    name: "OpenAmika",
    platforms: [.macOS(.v13)],
    targets: [
        // her lifecycle, the folder, the launcher's log and the pre-flight: Foundation only, tested by `swift test`
        .target(name: "OpenAmikaCore", path: "Sources/OpenAmikaCore"),
        // her desktop pet window (pet.py's contract)
        .target(name: "PetWindow", path: "Sources/PetWindow"),
        .executableTarget(name: "OpenAmika", dependencies: ["OpenAmikaCore", "PetWindow"], path: "Sources/OpenAmika"),
        .testTarget(name: "OpenAmikaCoreTests", dependencies: ["OpenAmikaCore"], path: "Tests/OpenAmikaCoreTests"),
    ]
)
