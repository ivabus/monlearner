import SwiftUI

public struct SettingsView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var urlDraft: String = ""

    public init() {}

    public var body: some View {
        @Bindable var state = appState
        let validURL = AppState.validatedServerURL(urlDraft) != nil

        Form {
            Section("Сервер MonLearner") {
                TextField("Адрес API", text: $urlDraft)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit {
                        guard validURL else { return }
                        Task { await appState.updateServerURLAndReconnect(urlDraft) }
                    }
                if !validURL {
                    Label("Укажите полный адрес, например http://127.0.0.1:8766", systemImage: "exclamationmark.triangle")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                Toggle("Автоматически запускать локальный Deno-сервер", isOn: $state.autoStartServer)
                Button("Применить и переподключиться") {
                    Task { await appState.updateServerURLAndReconnect(urlDraft) }
                }
                .buttonStyle(.borderedProminent)
                .disabled(!validURL)
            }

            Section("Кэш изображений") {
                Picker("Лимит кэша в памяти", selection: $state.imageCacheLimitMB) {
                    Text("128 МБ (экономный)").tag(128)
                    Text("256 МБ (рекомендуется для 8 ГБ RAM)").tag(256)
                    Text("512 МБ").tag(512)
                    if ![128, 256, 512].contains(appState.imageCacheLimitMB) {
                        Text("\(appState.imageCacheLimitMB) МБ").tag(appState.imageCacheLimitMB)
                    }
                }
                Button("Очистить кэш изображений", role: .destructive) {
                    appState.imageCache.purgeAll()
                    appState.showToast("Кэш изображений очищен")
                }
            }
        }
        .formStyle(.grouped)
        .frame(minWidth: 440, idealWidth: 480)
        .onAppear {
            urlDraft = appState.serverURLString
        }
    }
}
