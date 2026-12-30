import MonLearnerCore
import SwiftUI

public struct SettingsView: View {
    @Environment(AppState.self) private var appState
    #if os(iOS)
    @Environment(\.dynamicTypeSize) private var textSize
    @Environment(\.dismiss) private var dismiss
    #endif
    @ViewState private var urlDraft = ""
    @ViewState private var token = ""

    public init() {}

    public var body: some View {
        @Bindable var state = appState
        let validURL = AppState.validatedServerURL(urlDraft) != nil

        let address = Binding(
            get: { urlDraft },
            set: { draft in
                if Self.origin(urlDraft) != Self.origin(draft) { token = "" }
                urlDraft = draft
            }
        )
        Form {
            Section("Сервер MonLearner") {
                #if os(macOS)
                TextField("Адрес API", text: address)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { if validURL { apply() } }
                #elseif os(iOS)
                VStack(alignment: .leading, spacing: 6) {
                    Text("Адрес сервера")
                        .font(.subheadline)
                        .foregroundStyle(HIGColor.detailText)
                        .accessibilityHidden(true)
                    TextField("Адрес сервера", text: address, prompt: Text("http://mac.local:8766"),
                              axis: textSize.isAccessibilitySize ? .vertical : .horizontal)
                        .fontWidth(textSize >= .accessibility3 ? .condensed : .standard)
                        .lineLimit(1...4)
                        .keyboardType(.URL)
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                }
                #endif
                if !validURL {
                    Label("Укажите полный адрес сервера с http:// или https://", systemImage: "exclamationmark.triangle")
                        .font(.callout)
                        .foregroundStyle(HIGColor.detailText)
                }
                #if os(iOS)
                VStack(alignment: .leading, spacing: 6) {
                    Text("API-токен")
                        .font(.subheadline)
                        .foregroundStyle(HIGColor.detailText)
                        .accessibilityHidden(true)
                    SecureField("API-токен", text: $token, prompt: Text("Необязательно"))
                        .textInputAutocapitalization(.never)
                        .autocorrectionDisabled()
                        .onSubmit { if validURL { apply() } }
                }
                #else
                SecureField("API-токен", text: $token, prompt: Text("Необязательно"))
                    .textFieldStyle(.roundedBorder)
                    .onSubmit { if validURL { apply() } }
                #endif
                #if os(macOS)
                Toggle("Автоматически запускать локальный Deno-сервер", isOn: $state.autoStartServer)
                #elseif os(iOS)
                Text("Укажите адрес Mac в локальной сети или Tailscale и порт сервера. Токен вводится без префикса Bearer.")
                    .font(.footnote)
                    .foregroundStyle(HIGColor.detailText)
                #endif
                Button(action: apply) {
                    Text("Применить и переподключиться")
                        .multilineTextAlignment(.center)
                        .fixedSize(horizontal: false, vertical: true)
                        #if os(iOS)
                        .frame(maxWidth: .infinity, minHeight: 44)
                        #endif
                }
                .buttonStyle(.borderedProminent)
                .tint(HIGColor.filledAction)
                .disabled(!validURL)
            }

            Section("Кэш изображений") {
                Picker("Лимит в памяти", selection: $state.imageCacheLimitMB) {
                    Text("128 МБ").tag(128)
                    Text("256 МБ").tag(256)
                    Text("512 МБ").tag(512)
                    if ![128, 256, 512].contains(appState.imageCacheLimitMB) {
                        Text("\(appState.imageCacheLimitMB) МБ").tag(appState.imageCacheLimitMB)
                    }
                }
                Button(role: .destructive) {
                    appState.imageCache.purgeAll()
                    appState.showToast("Кэш изображений очищен")
                } label: {
                    Label("Очистить кэш", systemImage: "trash")
                        .foregroundStyle(HIGColor.destructiveText)
                        #if os(iOS)
                        .frame(minHeight: 44)
                        #endif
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
