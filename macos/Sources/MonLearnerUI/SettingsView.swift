import MonLearnerCore
import SwiftUI

public struct SettingsView: View {
    @Environment(AppState.self) private var appState
    #if os(iOS)
    @Environment(\.dismiss) private var dismiss
    #endif
    @ViewState private var urlDraft = ""
    @ViewState private var token = ""

    public init() {}

    public var body: some View {
        @Bindable var state = appState
        let validURL = AppState.validatedServerURL(urlDraft) != nil

        Form {
            Section("Сервер MonLearner") {
                TextField("Адрес API", text: Binding(
                    get: { urlDraft },
                    set: { draft in
                        if Self.origin(urlDraft) != Self.origin(draft) { token = "" }
                        urlDraft = draft
                    }
                ))
                    #if os(macOS)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { if validURL { apply() } }
                    #elseif os(iOS)
                    .keyboardType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    #endif
                if !validURL {
                    Label("Укажите полный адрес сервера с http:// или https://", systemImage: "exclamationmark.triangle")
                        .font(.callout)
                        .foregroundStyle(.secondary)
                }
                SecureField("API-токен (если включён --api-token)", text: $token)
                    #if os(macOS)
                    .textFieldStyle(.roundedBorder)
                    #elseif os(iOS)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    #endif
                    .onSubmit { if validURL { apply() } }
                #if os(macOS)
                Toggle("Автоматически запускать локальный Deno-сервер", isOn: $state.autoStartServer)
                #elseif os(iOS)
                Text("Запустите сервер на Mac и укажите его адрес в локальной сети (например, http://celerrime-x.local:8766) или IP-адрес Tailscale с портом 8766.")
                    .font(.footnote)
                    .foregroundStyle(.secondary)
                #endif
                Button("Применить и переподключиться", action: apply)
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
        #if os(macOS)
        .frame(minWidth: 440, idealWidth: 480)
        #elseif os(iOS)
        .navigationTitle("Настройки")
        .navigationBarTitleDisplayMode(.inline)
        #endif
        .onAppear {
            urlDraft = appState.serverURLString
            token = appState.apiToken
        }
    }

    private static func origin(_ draft: String) -> String? {
        AppState.validatedServerURL(draft).flatMap { APIClient.origin(of: $0) }
    }

    private func apply() {
        Task { [urlDraft, token] in
            await appState.updateServerURLAndReconnect(urlDraft, apiToken: token)
        }
        #if os(iOS)
        dismiss()
        #endif
    }
}
