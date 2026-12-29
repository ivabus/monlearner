import AppKit
import MonLearnerCore
import MonLearnerUI
import SwiftUI

final class AppDelegate: NSObject, NSApplicationDelegate {
    var onTerminate: (() -> Void)?

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.setActivationPolicy(.regular)
        NSApp.activate(ignoringOtherApps: true)
    }

    func applicationWillTerminate(_ notification: Notification) {
        onTerminate?()
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }
}

@main
struct MonLearnerApplication: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ViewState private var appState = AppState()

    var body: some Scene {
        WindowGroup("MonLearner") {
            AppShellView()
                .environment(appState)
                .frame(minWidth: 960, minHeight: 640)
                .onAppear {
                    appDelegate.onTerminate = { [appState] in
                        MainActor.assumeIsolated {
                            appState.shutdown()
                        }
                    }
                }
        }
        .defaultSize(width: 1320, height: 860)
        .commands {
            SidebarCommands()
            CommandGroup(after: .sidebar) {
                Button(appState.showInspector ? "Скрыть инспектор" : "Показать инспектор") {
                    withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
                        appState.showInspector.toggle()
                    }
                }
                .keyboardShortcut("i", modifiers: [.command, .option])
                .disabled(appState.suppressInspector)
            }
            CommandMenu("Навигация") {
                ForEach(AppWorkspace.allCases) { workspace in
                    Button(workspace.title) {
                        appState.selectWorkspace(workspace)
                    }
                    .keyboardShortcut(workspace.shortcutDigit, modifiers: .command)
                }
                Menu("Перейти к разделу") {
                    ForEach(AppWorkspace.exploreWorkspaces) { workspace in
                        Section(workspace.title) {
                            ForEach(workspace.sections) { section in
                                Button(section.title, systemImage: section.symbol) {
                                    appState.selectedSection = section
                                }
                                .keyboardShortcut(section == .viewer
                                    ? KeyboardShortcut("v", modifiers: [.command, .shift]) : nil)
                            }
                        }
                    }
                }
                Divider()
                Button(appState.sfw ? "Выключить режим SFW" : "Включить режим SFW") {
                    Task { await appState.toggleSfw() }
                }
                .keyboardShortcut("s", modifiers: [.command, .option])
                .disabled(appState.isTogglingSfw)

                Button("Обновить конфигурацию") {
                    Task { await appState.refreshConfig() }
                }
                .keyboardShortcut("r", modifiers: .command)
            }
        }

        Settings {
            SettingsView()
                .environment(appState)
        }
    }
}
