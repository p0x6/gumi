// swift-tools-version:5.9
// UNTESTED ON A MAC: written on Linux, never compiled. See NOTES.md.
import PackageDescription

let package = Package(
    name: "attest-helper",
    platforms: [.macOS(.v13)],          // builds on macOS 13+; App Attest paths are guarded to 27 at run time
    targets: [
        .executableTarget(
            name: "attest-helper",
            path: "Sources/attest-helper"
        )
    ]
)
