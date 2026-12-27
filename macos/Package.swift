// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "MonLearner",
    defaultLocalization: "ru",
    platforms: [
        .macOS(.v15),
        .iOS(.v18),
    ],
    products: [
        .library(name: "MonLearnerCore", targets: ["MonLearnerCore"]),
        .library(name: "MonLearnerUI", targets: ["MonLearnerUI"]),
        .executable(name: "MonLearnerApp", targets: ["MonLearnerApp"]),
    ],
    targets: [
        .target(
            name: "MonLearnerCore",
            path: "Sources/MonLearnerCore",
            swiftSettings: [
                .enableUpcomingFeature("StrictConcurrency")
            ]
        ),
        .target(
            name: "MonLearnerUI",
            dependencies: ["MonLearnerCore"],
            path: "Sources/MonLearnerUI",
            swiftSettings: [
                .enableUpcomingFeature("StrictConcurrency")
            ]
        ),
        .executableTarget(
            name: "MonLearnerApp",
            dependencies: ["MonLearnerCore", "MonLearnerUI"],
            path: "Sources/MonLearnerApp",
            swiftSettings: [
                .enableUpcomingFeature("StrictConcurrency")
            ]
        ),
        .testTarget(
            name: "MonLearnerCoreTests",
            dependencies: ["MonLearnerCore"],
            path: "Tests/MonLearnerCoreTests",
            swiftSettings: [
                .enableUpcomingFeature("StrictConcurrency")
            ]
        ),
    ]
)
