// swift-tools-version:5.9
// Tools version 5.9 keeps the Swift 5 language mode, also with newer compilers.
import PackageDescription

let package = Package(
    name: "Swarm",
    platforms: [.macOS(.v13)],
    targets: [
        .executableTarget(
            name: "Swarm",
            path: "Sources/Swarm"
        )
    ]
)
