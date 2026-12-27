import MonLearnerCore
import MonLearnerUI
import SwiftUI

@main
struct MonLearnerIOSApp: App {
    @ViewState private var appState = AppState()

    var body: some Scene {
        WindowGroup {
            AppShellView()
                .environment(appState)
        }
    }
}
