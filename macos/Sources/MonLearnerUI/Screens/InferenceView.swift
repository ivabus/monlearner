#if os(macOS)
import AppKit
#elseif os(iOS)
import PhotosUI
import UIKit
#endif
import MonLearnerCore
import SwiftUI
import UniformTypeIdentifiers

public struct InferenceView: View {
    @Environment(AppState.self) private var appState

    public init() {}

    public var body: some View {
        // A privacy change invalidates the entire session, including drops still being
        // materialized, cached heatmaps, and the server-filtered comparison rows.
        if appState.isTogglingSfw {
            ProgressView("Изменение режима SFW…")
        } else {
            InferenceWorkspace()
                .id(appState.sfwNonce)
                .id(ObjectIdentifier(appState.client))
        }
    }
}

// MARK: - Prediction and image input

private enum PredictionHead: String, CaseIterable, Sendable {
    case x, y, recommendation = "import"

    var title: String {
        switch self {
        case .x: "X"
        case .y: "Y"
        case .recommendation: "Import"
        }
    }
}

private enum HeatmapHead: String, CaseIterable, Sendable {
    case x, y, recommendation = "import", rank

    var title: String {
        switch self {
        case .x: "X"
        case .y: "Y"
        case .recommendation: "Import"
        case .rank: "Rank"
        }
    }
}

private struct Prediction: Decodable, Sendable {
    struct Recommendation: Decodable, Sendable {
        let mode: String?
        let score: Double
        let threshold, std, rank, rank_std: Double?
        let calibrated: Bool
        let category, revision: String
        let import_architecture: String?

        var title: String {
            switch category {
            case "recommended": "Рекомендуется"
            case "uncertain": "Сомнительно"
            case "rejected": "Не рекомендуется"
            default: category
            }
        }

        func format(_ value: Double) -> String {
            mode == "regression" ? signed(value) : percent(value)
        }
    }

    struct AxisNames: Decodable, Sendable {
        let x, y: String

        init(from decoder: Decoder) throws {
            let value = try decoder.singleValueContainer()
            if let axes = try? value.decode(Axes.self) {
                (x, y) = (axes.x, axes.y)
            } else {
                let names = try value.decode([String].self)
                x = names.first ?? "X"
                y = names.dropFirst().first ?? "Y"
            }
        }
    }

    let x, y: Double?
    let has_xy: Bool?
    let axes: AxisNames?
    let md5, name, encoder_name: String
    let model_revision: String?
    let gallery, image_id, page, recommendation_error: String?
    let image_size: Int
    let preview: Data
    let recommendation: Recommendation?
    let activations: [String: [Tensor]]?

    var hasXY: Bool { has_xy != false && (x != nil || y != nil) }

    func revision(for head: PredictionHead) -> String? {
        head == .recommendation ? recommendation?.revision : model_revision
    }

    func heatmapRevision(for head: HeatmapHead) -> String? {
        let revision: String? = switch head {
        case .x: x != nil ? model_revision : nil
        case .y: y != nil ? model_revision : nil
        case .recommendation: recommendation?.revision
        case .rank: recommendation?.rank != nil ? recommendation?.revision : nil
        }
        return revision?.isEmpty == false ? revision : nil
    }

    func inspected(sfwVerified: Bool) -> InspectedImage {
        var path = ""
        if let image_id {
            if let gallery, gallery == "default" || gallery == "streaming" {
                path = "/api/import-outliers/thumbnail/\(image_id)/\(md5)?gallery=\(gallery)"
            } else {
                path = "/api/map/thumbnail/\(image_id)/\(md5)"
            }
        }
        return InspectedImage(
            md5: md5, imageID: image_id ?? name, gallery: gallery ?? "",
            previewURL: path, pageURL: page, modelScore: recommendation?.score, modelRank: recommendation?.rank,
            sfwVerified: sfwVerified
        )
    }
}

private struct PredictionResult: Identifiable, Sendable {
    let id = UUID()
    let prediction: Prediction
    let image: CGImage
    let original: Data?

    static func load(
        client: APIClient, query: String, gallery: String, upload: Upload?
    ) async throws -> Self {
        let prediction: Prediction
        if let upload {
            prediction = try await client.postRawData(
                "/api/inference/file", data: upload.data, contentType: "application/octet-stream",
                query: [URLQueryItem(name: "name", value: upload.name)]
            )
        } else {
            prediction = try await client.post(
                "/api/inference/predict", body: ["query": query],
                query: gallery.isEmpty ? [] : [URLQueryItem(name: "gallery", value: gallery)]
            )
        }
        try Task.checkCancellation()
        guard let image = ImageCache.decode(data: prediction.preview, maxPixelSize: 1440) else {
            throw APIError(status: 200, message: "Не удалось открыть предпросмотр изображения.")
        }
        return Self(prediction: prediction, image: image, original: upload?.data)
    }
}

private struct Upload: Sendable {
    let name: String
    let data: Data
    private static let limit = 64 * 1024 * 1024

    init(name: String, data: Data) throws {
        guard !data.isEmpty, data.count <= Self.limit else {
            throw APIError(status: 413, message: "Выберите непустое изображение размером до 64 МБ.")
        }
        self.name = name
        self.data = data
    }

    static func read(_ url: URL) async throws -> Self {
        guard url.isFileURL else { throw CocoaError(.fileReadUnsupportedScheme) }
        let scoped = url.startAccessingSecurityScopedResource()
        defer { if scoped { url.stopAccessingSecurityScopedResource() } }
        let info = try url.resourceValues(forKeys: [.isRegularFileKey, .contentTypeKey, .fileSizeKey])
        guard info.isRegularFile == true,
              info.contentType?.conforms(to: .image) == true || url.pathExtension.lowercased() == "jxl" else {
            throw APIError(status: 400, message: "Выберите файл изображения.")
        }
        guard (info.fileSize ?? 0) <= limit else {
            throw APIError(status: 413, message: "Изображение превышает 64 МБ.")
        }
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        return try Self(name: url.lastPathComponent, data: handle.read(upToCount: limit + 1) ?? Data())
    }

    @MainActor
    static func pasted() async throws -> Self {
        #if os(macOS)
        if let image = HIGClipboard.readImageData() {
            return try Self(name: image.name, data: image.data)
        }
        #elseif os(iOS)
        let board = UIPasteboard.general
        // Prefer the provider's original file bytes. Re-encoding changes the MD5 used by SFW.
        if let provider = board.itemProviders.first(where: { $0.hasItemConformingToTypeIdentifier(UTType.image.identifier) }) {
            let registered = provider.registeredTypeIdentifiers.compactMap { UTType($0) }
                .filter { $0.conforms(to: .image) && $0 != .image }
            // Some providers also advertise a converted PNG or TIFF alongside the source.
            let formats: [UTType] = [.jpeg, .webP, .heic, .png]
            let preferred = formats.filter { registered.contains($0) }
            let others = registered.filter { !formats.contains($0) }
            for type in preferred + others + [.image] {
                if let data = try? await representation(type, from: provider) {
                    return try Self(name: "clipboard.\(type.preferredFilenameExtension ?? "image")", data: data)
                }
                try Task.checkCancellation()
            }
        }
        if let image = board.image,
           let data = await Task.detached(priority: .userInitiated, operation: { image.pngData() }).value {
            return try Self(name: "clipboard.png", data: data)
        }
        #endif
        throw APIError(status: 400, message: "В буфере обмена нет изображения.")
    }

    #if os(iOS)
    static func photo(_ item: PhotosPickerItem) async throws -> Self {
        guard let data = try await item.loadTransferable(type: Data.self) else {
            throw APIError(status: 400, message: "Не удалось загрузить изображение из Фото.")
        }
        let type = item.supportedContentTypes.first { $0.conforms(to: .image) }
        return try Self(name: "photo.\(type?.preferredFilenameExtension ?? "image")", data: data)
    }
    #endif

    @MainActor
    static func dropped(_ provider: NSItemProvider) async throws -> Self {
        let imageType = provider.registeredTypeIdentifiers
            .compactMap { UTType($0) }.first { $0.conforms(to: .image) }
        // Prefer the original bytes from Finder. A Photos or Safari drag can
        // advertise an inaccessible file URL and offer image data as well.
        if provider.hasItemConformingToTypeIdentifier(UTType.fileURL.identifier) {
            do {
                let bytes = try await representation(.fileURL, from: provider)
                guard let url = URL(dataRepresentation: bytes, relativeTo: nil) else {
                    throw CocoaError(.fileReadInvalidFileName)
                }
                return try await read(url)
            } catch {
                guard imageType != nil, !(error is APIError) else { throw error }
                try Task.checkCancellation()
            }
        }
        let bytes = try await representation(imageType ?? .image, from: provider)
        return try Self(name: provider.suggestedName ?? "Изображение", data: bytes)
    }

    @MainActor
    private static func representation(_ type: UTType, from provider: NSItemProvider) async throws -> Data {
        let data: Data = try await withCheckedThrowingContinuation { continuation in
            provider.loadDataRepresentation(forTypeIdentifier: type.identifier) { bytes, error in
                if let bytes {
                    continuation.resume(returning: bytes)
                } else {
                    continuation.resume(throwing: error ?? CocoaError(.fileReadCorruptFile))
                }
            }
        }
        try Task.checkCancellation()
        return data
    }
}

private enum InferenceTab: String, CaseIterable {
    case result = "Результат и хитмап"
    case layers = "Активации и веса"
    case compare = "Сравнение моделей"
}

private struct InferenceWorkspace: View {
    private static let galleryDefaultsKey = "monlearner.inference.gallery"
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ViewState private var query = UserDefaults.standard.string(forKey: "monlearner.inference.query") ?? ""
    @ViewState private var gallery = ""
    private enum InputField { case gallery, query }
    @FocusState private var focusedField: InputField?
    @ViewState private var targeted = false
    @ViewState private var tab = InferenceTab(rawValue: UserDefaults.standard.string(forKey: "monlearner.inference.tab") ?? "") ?? .result
    @ViewState private var result: PredictionResult?
    @ViewState private var request: Task<Void, Never>?
    @ViewState private var problem: String?
    @ViewState private var refresh = 0
    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var sizeClass
    @ViewState private var photoItem: PhotosPickerItem?
    @ViewState private var importingFile = false
    #endif

    private var isCompactPhone: Bool {
        #if os(iOS)
        UIDevice.current.userInterfaceIdiom == .phone || sizeClass == .compact
        #else
        false
        #endif
    }

    private var pendingTargetKey: String? {
        guard appState.selectedSection == .inference else { return nil }
        return appState.pendingInferenceTarget.map { "\($0.gallery)/\($0.md5)" }
    }

    private var hasXY: Bool {
        if let prediction = result?.prediction {
            return prediction.hasXY && appState.config?.hasXY != false
        }
        return appState.config?.hasXY == true
    }

    private var predictionMessage: String {
        hasXY ? "После расчёта здесь появятся оценки X и Y и рекомендация к импорту."
            : "После расчёта здесь появятся оценки Import и Rank."
    }

    var body: some View {
        Group {
            if isCompactPhone {
                compactBody
            } else {
                regularBody
            }
        }
        .onChange(of: query) { UserDefaults.standard.set(query, forKey: "monlearner.inference.query") }
        .onChange(of: isCompactPhone, initial: true) {
            #if os(iOS)
            if UIDevice.current.userInterfaceIdiom == .phone {
                UserDefaults.standard.removeObject(forKey: Self.galleryDefaultsKey)
            }
            #endif
            gallery = isCompactPhone ? "" : UserDefaults.standard.string(forKey: Self.galleryDefaultsKey) ?? ""
        }
        .onChange(of: gallery) {
            if !isCompactPhone {
                UserDefaults.standard.set(gallery, forKey: Self.galleryDefaultsKey)
            }
        }
        .onChange(of: result?.id, initial: true) { _, _ in syncInspector() }
        .onChange(of: appState.showInspector) { _, _ in syncInspector() }
        .onChange(of: appState.selectedSection) { _, _ in syncInspector() }
        .task(id: pendingTargetKey) {
            guard !Task.isCancelled, pendingTargetKey != nil, let target = appState.pendingInferenceTarget else { return }
            appState.pendingInferenceTarget = nil
            cancelPrediction()
            query = target.md5
            UserDefaults.standard.set(true, forKey: "monlearner.inference.heatmapVisible")
            predict(in: target.gallery)
        }
        .onDrop(of: [.fileURL, .image], isTargeted: $targeted, perform: drop)
        #if os(iOS)
        .onChange(of: photoItem) { _, item in
            guard let item else { return }
            photoItem = nil
            predict { try await Upload.photo(item) }
        }
        .fileImporter(isPresented: $importingFile, allowedContentTypes: imageTypes) { result in
            switch result {
            case .success(let url):
                predict { try await Upload.read(url) }
            case .failure(let error):
                problem = error.localizedDescription
            }
        }
        #endif
        .onDisappear { cancelPrediction() }
    }

    private var regularBody: some View {
        VStack(spacing: 12) {
            HStack {
                HStack {
                    Text("Инференс").font(.title2.bold())
                    Spacer()
                    RuntimePill(refresh: refresh)
                }
                inputActions.disabled(request != nil)
            }
            ViewThatFits(in: .horizontal) {
                HStack {
                    galleryField.frame(width: 145)
                    queryField.frame(minWidth: 200)
                    submit
                }
                VStack {
                    queryField
                    HStack { galleryField; submit }
                }
            }
            .disabled(request != nil)
            if let problem {
                Label(problem, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.red)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
            GeometryReader { proxy in
                let wide = proxy.size.width >= 880
                let layout = wide ? AnyLayout(HStackLayout(spacing: 16)) : AnyLayout(VStackLayout(spacing: 12))
                layout {
                    stage
                        .frame(height: wide ? nil : max(155, proxy.size.height * 0.48))
                    details
                        .frame(width: wide ? min(510, max(440, proxy.size.width * 0.42)) : nil)
                }
            }
        }
        .padding(16)
    }

    private var compactBody: some View {
        ScrollViewReader { reader in
            compactBody(reader)
        }
    }

    private func compactBody(_ reader: ScrollViewProxy) -> some View {
        ScrollView {
            VStack(spacing: 10) {
                HStack(spacing: 8) {
                    inputActions
                        .controlSize(.small)
                        .disabled(request != nil)
                    Spacer(minLength: 0)
                    RuntimePill(refresh: refresh)
                }

                HStack(spacing: 6) {
                    queryField
                        .textFieldStyle(.roundedBorder)
                    submit
                        .controlSize(.small)
                }
                .disabled(request != nil)

                if let problem {
                    Label(problem, systemImage: "exclamationmark.triangle")
                        .font(.caption).foregroundStyle(.red)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

                stage
                    .frame(minHeight: 320)

                if request != nil {
                    predictionProgress
                }

                detailsCompact(reader)
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
        }
    }

    private func detailsCompact(_ reader: ScrollViewProxy) -> some View {
        VStack(spacing: 10) {
            Picker("Раздел", selection: tabSelection) {
                ForEach(InferenceTab.allCases, id: \.self) { Text($0.rawValue).tag($0) }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .controlSize(.small)

            switch tab {
            case .result:
                if let result {
                    PredictionSummary(prediction: result.prediction, hasXY: hasXY)
                } else {
                    HIGEmptyState("Нет прогноза", symbol: "chart.xyaxis.line",
                                  message: predictionMessage)
                }
            case .layers:
                NetworkPanel(prediction: result?.prediction, hasXY: hasXY) {
                    reader.scrollTo("inference.inspector", anchor: .top)
                }
            case .compare:
                ComparisonPanel(hasXY: hasXY, forbidden: forbidden)
            }
        }
    }

    private func syncInspector() {
        guard appState.selectedSection == .inference, !appState.isTogglingSfw else { return }
        if let prediction = result?.prediction {
            let item = prediction.inspected(sfwVerified: appState.sfw)
            if appState.inspectedImage != item {
                appState.inspect(item, openPanel: false)
            }
        } else if appState.inspectedImage != nil {
            appState.clearInspector()
        }
    }

    private var inputActions: some View {
        HStack {
            Button("Вставить", systemImage: "doc.on.clipboard") {
                predict { try await Upload.pasted() }
            }
            .keyboardShortcut(focusedField == nil ? KeyboardShortcut("v", modifiers: .command) : nil)
            .help("Вставить изображение из буфера обмена (⌘V)")
            #if os(macOS)
            Button("Выбрать файл…", systemImage: "folder", action: chooseFile)
            #elseif os(iOS)
            PhotosPicker(selection: $photoItem, matching: .images, preferredItemEncoding: .current) {
                Label("Фото", systemImage: "photo.on.rectangle")
            }
            Button("Файлы", systemImage: "folder") { importingFile = true }
            #endif
        }
    }

    private var galleryField: some View {
        TextField("Галерея (любая)", text: $gallery)
            .focused($focusedField, equals: .gallery)
            .help("Искать только в указанной галерее Monbooru")
            .onSubmit { predict() }
    }

    private var queryField: some View {
        TextField("ID, MD5 или запрос Monbooru", text: $query)
            .focused($focusedField, equals: .query)
            .help("Оставьте поле пустым для случайного изображения")
            .onSubmit { predict() }
    }

    private var submit: some View {
        Button(query.isEmpty ? "Случайное" : "Рассчитать", systemImage: query.isEmpty ? "shuffle" : "play.fill") {
            predict()
        }
        .buttonStyle(.borderedProminent)
    }

    private var stage: some View {
        ZStack {
            if let result {
                PreviewStage(result: result, hasXY: hasXY, loading: request != nil,
                             editing: focusedField != nil, forbidden: forbidden)
                    .id(result.id)
            } else if request == nil {
                VStack(spacing: 10) {
                    Image(systemName: "photo.badge.plus")
                        .font(.system(size: 36)).foregroundStyle(Color.accentColor)
                        .symbolEffect(.bounce, value: !reduceMotion && targeted)
                    #if os(macOS)
                    Text("Перетащите изображение").font(.headline)
                    #elseif os(iOS)
                    Text("Выберите изображение").font(.headline)
                    #endif
                    Text(appState.sfw ? "В режиме SFW доступны только проверенные изображения general."
                         : "Или найдите изображение в Monbooru по ID или MD5.")
                        .font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
                }
                .padding()
            }
            if request != nil && !isCompactPhone {
                predictionProgress
                    .padding(12)
                    .floatingGlassChrome(in: Capsule())
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(HIGColor.controlBackground, in: RoundedRectangle(cornerRadius: 14))
        .overlay {
            RoundedRectangle(cornerRadius: 14)
                .strokeBorder(targeted ? Color.accentColor : Color.secondary.opacity(0.25),
                              style: StrokeStyle(lineWidth: targeted ? 2 : 1, dash: result == nil ? [6, 4] : []))
                .allowsHitTesting(false)
                .animation(reduceMotion ? nil : HIGMotion.snappy, value: targeted)
        }
        .contentShape(Rectangle())
    }

    private var predictionProgress: some View {
        HStack {
            ProgressView().controlSize(.small)
            Text("Расчёт прогноза…")
            Button("Отменить", role: .cancel) { cancelPrediction() }
                .keyboardShortcut(.cancelAction)
        }
    }

    private var tabSelection: Binding<InferenceTab> {
        Binding(get: { tab }, set: { choice in
            tab = choice
            UserDefaults.standard.set(choice.rawValue, forKey: "monlearner.inference.tab")
        })
    }

    private var details: some View {
        VStack(spacing: 12) {
            ViewThatFits(in: .horizontal) {
                tabPicker.fixedSize(horizontal: true, vertical: false)
                Picker("Раздел", selection: tabSelection) {
                    ForEach(InferenceTab.allCases, id: \.self) { Text($0.rawValue).tag($0) }
                }
                .labelsHidden()
            }
            ScrollViewReader { reader in
                ScrollView {
                    switch tab {
                    case .result:
                        if let result {
                            PredictionSummary(prediction: result.prediction, hasXY: hasXY)
                        } else {
                            HIGEmptyState("Нет прогноза", symbol: "chart.xyaxis.line",
                                          message: predictionMessage)
                        }
                    case .layers:
                        NetworkPanel(prediction: result?.prediction, hasXY: hasXY) { reader.scrollTo("inference.inspector") }
                    case .compare:
                        ComparisonPanel(hasXY: hasXY, forbidden: forbidden)
                    }
                }
            }
            .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
    }

    private var tabPicker: some View {
        Picker("Раздел", selection: tabSelection) {
            ForEach(InferenceTab.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        .pickerStyle(.segmented).labelsHidden().controlSize(.small)
    }

    private var imageTypes: [UTType] {
        [.image] + [UTType(filenameExtension: "jxl")].compactMap { $0 }
    }

    #if os(macOS)
    private func chooseFile() {
        let panel = NSOpenPanel()
        panel.allowedContentTypes = imageTypes
        panel.canChooseDirectories = false
        panel.allowsMultipleSelection = false
        if panel.runModal() == .OK, let url = panel.url {
            predict { try await Upload.read(url) }
        }
    }
    #endif

    private func drop(_ providers: [NSItemProvider]) -> Bool {
        guard request == nil, let provider = providers.first else { return false }
        guard providers.count == 1 else {
            problem = "Перетащите одно изображение."
            return false
        }
        predict { try await Upload.dropped(provider) }
        return true
    }

    private func predict(
        in targetGallery: String? = nil,
        upload: @escaping @MainActor () async throws -> Upload? = { nil }
    ) {
        guard request == nil, !appState.isTogglingSfw else { return }
        focusedField = nil
        let nonce = appState.sfwNonce
        let client = appState.client
        let name = (targetGallery ?? (isCompactPhone ? "" : gallery)).trimmingCharacters(in: .whitespacesAndNewlines)
        let search = query.trimmingCharacters(in: .whitespacesAndNewlines)
        problem = nil
        request = Task {
            defer {
                if !Task.isCancelled {
                    request = nil
                    refresh += 1
                }
            }
            do {
                let file = try await upload()
                try Task.checkCancellation()
                let next = try await PredictionResult.load(client: client, query: search, gallery: name, upload: file)
                guard !Task.isCancelled, nonce == appState.sfwNonce,
                      client === appState.client, !appState.isTogglingSfw else { return }
                result = next
                tab = .result
            } catch {
                guard !Task.isCancelled, nonce == appState.sfwNonce,
                      client === appState.client, !appState.isTogglingSfw else { return }
                if (error as? APIError)?.status == 403 {
                    forbidden(error.localizedDescription)
                } else {
                    problem = error.localizedDescription + (result == nil ? "" : " Показан предыдущий прогноз.")
                }
            }
        }
    }

    private func cancelPrediction() {
        request?.cancel()
        request = nil
    }

    private func forbidden(_ message: String) {
        cancelPrediction()
        result = nil
        problem = message
        Task { await appState.refreshConfig() }
    }
}

// MARK: - Patch attribution

private enum AttributionLayer: String, CaseIterable, Sendable {
    case combined = "Суммарно"
    case dino = "DINOv3"
    case siglip = "SigLIP 2"
}

private enum HeatmapStyle: String, Sendable {
    case vivid, spotlight
}

private struct PatchRequest: Encodable, Sendable {
    let head, expected_revision: String
    let data: Data?
    let gallery, image_id, md5: String?
    let subpixel: Int

    init(_ result: PredictionResult, head: HeatmapHead, revision: String, subpixel: Int = 2) {
        self.head = head.rawValue
        expected_revision = revision
        self.subpixel = subpixel
        // JSONEncoder encodes Data as base64 and omits the nil selectors.
        data = result.original
        gallery = data == nil ? result.prediction.gallery : nil
        image_id = data == nil ? result.prediction.image_id : nil
        md5 = data == nil ? result.prediction.md5 : nil
    }

    func fetch(using client: APIClient) async throws -> PatchMap {
        // The size limit allows base64 plus 4 KiB. Escaped slashes in a large
        // upload would exceed that allowance even for a valid original.
        let encoder = JSONEncoder()
        encoder.outputFormatting = .withoutEscapingSlashes
        let payload = try encoder.encode(self)
        try Task.checkCancellation()
        let map: PatchMap = try await client.postRawData(
            "/api/inference/heatmap", data: payload, contentType: "application/json"
        )
        try map.validate(self)
        return map
    }
}

private struct PatchMap: Decodable, Sendable {
    let available: Bool
    let problem, model_revision: String?
    let head: String
    let grid_rows, grid_cols: Int
    let content_box, combined: [Double]
    let dino, siglip: [Double]?
    let dino_share, siglip_share: Double

    func validate(_ request: PatchRequest) throws {
        guard available else {
            throw APIError(status: 422, message: problem ?? "Карта влияния недоступна.")
        }
        guard model_revision == nil || model_revision == request.expected_revision else {
            throw APIError(status: 409, message: "Версия модели изменилась. Рассчитайте прогноз заново.")
        }
        let box = content_box
        guard head == request.head, grid_rows > 0, grid_cols > 0,
              combined.count / grid_rows == grid_cols, combined.count % grid_rows == 0,
              box.count == 4, box[0] >= 0, box[0] < box[2], box[2] <= 1,
              box[1] >= 0, box[1] < box[3], box[3] <= 1 else {
            throw APIError(status: 200, message: "Некорректная геометрия карты влияния.")
        }
    }

    func values(_ layer: AttributionLayer) -> [Double]? {
        switch layer {
        case .combined: combined
        case .dino: dino?.count == combined.count ? dino : nil
        case .siglip: siglip?.count == combined.count ? siglip : nil
        }
    }

    /// Monotonic C² Cubic B-Spline interpolation (zero ringing / overshoot, silky smooth).
    private static func bSpline(_ p0: Double, _ p1: Double, _ p2: Double, _ p3: Double, _ t: Double) -> Double {
        let t2 = t * t
        let t3 = t2 * t
        let b0 = (-t3 + 3.0 * t2 - 3.0 * t + 1.0) / 6.0
        let b1 = (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0
        let b2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0
        let b3 = t3 / 6.0
        return b0 * p0 + b1 * p1 + b2 * p2 + b3 * p3
    }

    private struct CubicTap {
        let i0, i1, i2, i3: Int
        let t: Double
    }

    private func cubicTap(_ unit: Double, _ start: Double, _ end: Double, _ count: Int) -> CubicTap {
        let first = Int(floor(start * Double(count)))
        let last = max(first, Int(ceil(end * Double(count))) - 1)
        func clampIdx(_ idx: Int) -> Int { min(last, max(first, idx)) }
        let pos = (start + unit * (end - start)) * Double(count) - 0.5
        let base = Int(floor(pos))
        return CubicTap(i0: clampIdx(base - 1), i1: clampIdx(base),
                        i2: clampIdx(base + 1), i3: clampIdx(base + 2), t: pos - Double(base))
    }

    private func cubicSamples(_ start: Double, _ end: Double, _ count: Int) -> [CubicTap] {
        let span = max(1.0, (end - start) * Double(count))
        let mult = count >= 192 ? 4.0 : count >= 96 ? 6.0 : 12.0
        let length = max(64, Int(min(1024, (span * mult).rounded())))
        return (0..<length).map { index in
            cubicTap((Double(index) + 0.5) / Double(length), start, end, count)
        }
    }

    private func sample(_ values: [Double], x: CubicTap, y: CubicTap) -> Double {
        func row(_ index: Int) -> Double {
            let offset = index * grid_cols
            return Self.bSpline(values[offset + x.i0], values[offset + x.i1],
                                values[offset + x.i2], values[offset + x.i3], x.t)
        }
        return max(-1, min(1, Self.bSpline(row(y.i0), row(y.i1), row(y.i2), row(y.i3), y.t)))
    }

    func value(_ layer: AttributionLayer, at unitPoint: CGPoint) -> Double? {
        guard let values = values(layer) else { return nil }
        let x = cubicTap(unitPoint.x, content_box[0], content_box[2], grid_cols)
        let y = cubicTap(unitPoint.y, content_box[1], content_box[3], grid_rows)
        return sample(values, x: x, y: y)
    }

    private static func extractLuminance(from guide: CGImage, width: Int, height: Int) throws -> [Float]? {
        var bytes = [UInt8](repeating: 0, count: width * height * 4)
        guard let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        let drawn = bytes.withUnsafeMutableBytes { rawBuf -> Bool in
            guard let ctx = CGContext(
                data: rawBuf.baseAddress, width: width, height: height, bitsPerComponent: 8,
                bytesPerRow: width * 4, space: space, bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
            ) else { return false }
            ctx.interpolationQuality = .medium
            ctx.draw(guide, in: CGRect(x: 0, y: 0, width: width, height: height))
            return true
        }
        guard drawn else { return nil }
        var lum = [Float](repeating: 0, count: width * height)
        for i in 0..<(width * height) {
            if i.isMultiple(of: 4096) { try Task.checkCancellation() }
            let b = i * 4
            let r = Float(bytes[b]) / 255.0
            let g = Float(bytes[b + 1]) / 255.0
            let bl = Float(bytes[b + 2]) / 255.0
            lum[i] = 0.299 * r + 0.587 * g + 0.114 * bl
        }
        return lum
    }

    private static func smoothstep(_ edge0: Float, _ edge1: Float, _ x: Float) -> Float {
        let t = max(0, min(1, (x - edge0) / max(1e-5, edge1 - edge0)))
        return t * t * (3 - 2 * t)
    }

    struct Peak: Sendable {
        let center: CGPoint
        let positive: Bool
    }

    private func peaks(in values: [Double]) throws -> [Peak] {
        // Suppress neighbours in patch space, before undoing the encoder's letterbox.
        var selected: [Bool: [Int]] = [:]
        var result: [Peak] = []
        let candidates = values.indices.filter { abs(values[$0]) >= 0.45 }
            .sorted { abs(values[$0]) > abs(values[$1]) }
        for index in candidates {
            try Task.checkCancellation()
            let positive = values[index] > 0
            let neighbours = selected[positive, default: []]
            guard neighbours.count < 3 else { continue }
            let col = index % grid_cols, row = index / grid_cols
            let left = max(content_box[0], Double(col) / Double(grid_cols))
            let right = min(content_box[2], Double(col + 1) / Double(grid_cols))
            let top = max(content_box[1], Double(row) / Double(grid_rows))
            let bottom = min(content_box[3], Double(row + 1) / Double(grid_rows))
            guard left < right, top < bottom, neighbours.allSatisfy({ other in
                let dx = col - other % grid_cols, dy = row - other / grid_cols
                return dx * dx + dy * dy >= 36
            }) else { continue }
            let x = ((left + right) / 2 - content_box[0]) / (content_box[2] - content_box[0])
            let y = ((top + bottom) / 2 - content_box[1]) / (content_box[3] - content_box[1])
            selected[positive, default: []].append(index)
            result.append(Peak(center: CGPoint(x: x, y: y), positive: positive))
            if result.count == 6 { break }
        }
        return result
    }

    struct Raster: Sendable {
        let image: CGImage
        let peaks: [Peak]
    }

    @concurrent
    func raster(
        layer: AttributionLayer, guideImage: CGImage?, preserveLineArt: Bool, style: HeatmapStyle
    ) async throws -> Raster? {
        let values = values(layer) ?? combined
        let xs = cubicSamples(content_box[0], content_box[2], grid_cols)
        let ys = cubicSamples(content_box[1], content_box[3], grid_rows)
        let width = xs.count, height = ys.count
        var field = [Float](repeating: 0, count: width * height)
        var maxAbs: Float = 0

        // Stage 1: Monotonic C² Cubic B-Spline upsampling (silky smooth, zero diamond/ringing artifacts).
        for (yi, y) in ys.enumerated() {
            try Task.checkCancellation()
            let rowOffset = yi * width
            for (xi, x) in xs.enumerated() {
                let value = Float(sample(values, x: x, y: y))
                field[rowOffset + xi] = value
                maxAbs = max(maxAbs, abs(value))
            }
        }

        // Restore contrast lost to smoothing without promoting sub-threshold noise.
        let gain: Float = maxAbs > 0.08 ? min(1.35, 1 / maxAbs) : 1
        try Task.checkCancellation()

        // Stage 2: Extract artwork luminance so dark ink / eyes / hair line-art never gets muddied over.
        let lum: [Float]? = preserveLineArt ? try guideImage.flatMap {
            try Self.extractLuminance(from: $0, width: width, height: height)
        } : nil

        try Task.checkCancellation()

        // Premultiply the luminous cores and the optional neutral veil separately.
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        func toByte(_ v: Float) -> UInt8 { UInt8(clamping: Int((max(0, min(1, v)) * 255).rounded())) }
        for i in field.indices {
            if i.isMultiple(of: 4096) { try Task.checkCancellation() }
            let v = field[i], mag = abs(v)
            let veil: Float = style == .spotlight ? 0.48 * (1 - Self.smoothstep(0, 0.18, mag)) : 0
            if mag <= 0.08 && veil == 0 { continue }
            let lifted = 0.08 + (mag - 0.08) * gain
            let strength = pow(Self.smoothstep(0.08, 0.94, lifted), 0.82)
            let peak = Self.smoothstep(0.34, 0.86, lifted)
            let core = Self.smoothstep(0.72, 0.99, lifted)
            let r: Float = v >= 0 ? 0.01 + 0.36 * core : 0.91 + 0.09 * peak
            let g: Float = v >= 0 ? 0.76 + 0.24 * peak : 0.03 + 0.12 * peak + 0.22 * core
            let b: Float = v >= 0 ? 0.43 + 0.37 * peak : 0.22 + 0.27 * peak - 0.09 * core
            var alpha = strength * 0.86
            if let lum {
                alpha *= 0.55 + 0.45 * Self.smoothstep(0.02, 0.25, lum[i])
            }
            let p = i * 4
            pixels[p] = toByte(r * alpha)
            pixels[p + 1] = toByte(g * alpha)
            pixels[p + 2] = toByte(b * alpha)
            pixels[p + 3] = toByte(alpha + veil * (1 - alpha))
        }
        try Task.checkCancellation()
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        guard let image = CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: space,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        ) else { return nil }
        return Raster(image: image, peaks: try peaks(in: values))
    }
}

private struct PatchOverlay: View {
    @ViewState private var raster: PatchMap.Raster?
    let map: PatchMap
    let layer: AttributionLayer
    let guideImage: CGImage
    let preserveLineArt: Bool
    let style: HeatmapStyle
    let showPeaks: Bool
    @Binding var hoveredPoint: CGPoint?

    var body: some View {
        GeometryReader { proxy in
            Canvas { context, size in
                guard let raster else { return }
                context.draw(Image(decorative: raster.image, scale: 1), in: CGRect(origin: .zero, size: size))
                guard showPeaks else { return }
                for peak in raster.peaks {
                    let center = CGPoint(x: peak.center.x * size.width, y: peak.center.y * size.height)
                    let ring = Path(ellipseIn: CGRect(x: center.x - 9, y: center.y - 9, width: 18, height: 18))
                    let tint: Color = peak.positive ? .green : .red
                    context.fill(ring, with: .color(.black.opacity(0.58)))
                    context.stroke(ring, with: .color(.black.opacity(0.25)), lineWidth: 3)
                    context.stroke(ring, with: .color(tint), lineWidth: 1.5)
                    let sign = Text(peak.positive ? "+" : "−").font(.system(size: 14, weight: .bold)).foregroundStyle(.white)
                    context.draw(sign, at: center)
                }
            }
            #if os(macOS)
            .contentShape(Rectangle())
            .onContinuousHover { phase in
                let size = proxy.size
                guard case .active(let point) = phase, size.width > 0, size.height > 0,
                      CGRect(origin: .zero, size: size).contains(point) else { hoveredPoint = nil; return }
                hoveredPoint = CGPoint(x: point.x / size.width, y: point.y / size.height)
            }
            .onDisappear { hoveredPoint = nil }
            #else
            .allowsHitTesting(false)
            #endif
        }
        .accessibilityHidden(true)
        .task(id: style) {
            let image = try? await map.raster(layer: layer, guideImage: guideImage, preserveLineArt: preserveLineArt, style: style)
            if !Task.isCancelled { raster = image }
        }
    }
}

private struct PreviewStage: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var sizeClass
    #endif
    let result: PredictionResult
    let hasXY: Bool
    let loading: Bool
    let editing: Bool
    let forbidden: (String) -> Void
    @ViewState private var visible = UserDefaults.standard.bool(forKey: "monlearner.inference.heatmapVisible")
    @AppStorage("monlearner.inference.head") private var preferredHead = HeatmapHead.x
    @ViewState private var preferredLayer: AttributionLayer = AttributionLayer(rawValue: UserDefaults.standard.string(forKey: "monlearner.inference.layer") ?? "") ?? .combined
    @ViewState private var opacity: Double = {
        let saved = UserDefaults.standard.object(forKey: "monlearner.inference.opacity") as? Double
        return saved ?? 0.72
    }()
    @ViewState private var edgeGuided: Bool = UserDefaults.standard.object(forKey: "monlearner.inference.edgeGuided") as? Bool ?? true
    @AppStorage("monlearner.inference.heatmapStyle") private var style = HeatmapStyle.vivid
    @AppStorage("monlearner.inference.showPeaks") private var showPeaks = true
    @ViewState private var hoveredPoint: CGPoint?
    @ViewState private var maps: [HeatmapHead: PatchMap] = [:]
    @ViewState private var problem: String?
    @ViewState private var retry = 0

    private var displayedHeads: [HeatmapHead] {
        hasXY ? HeatmapHead.allCases : [.recommendation, .rank]
    }

    private var availableHeads: [HeatmapHead] {
        displayedHeads.filter { result.prediction.heatmapRevision(for: $0) != nil }
    }

    private var head: HeatmapHead {
        availableHeads.contains(preferredHead) ? preferredHead : availableHeads.first ?? .recommendation
    }

    private var headSelection: Binding<HeatmapHead> {
        Binding(get: { head }, set: { preferredHead = $0 })
    }

    private var map: PatchMap? { maps[head] }
    private var layer: AttributionLayer {
        map?.values(preferredLayer) == nil ? .combined : preferredLayer
    }

    private var layerSelection: Binding<AttributionLayer> {
        Binding(get: { layer }, set: { choice in
            preferredLayer = choice
            UserDefaults.standard.set(choice.rawValue, forKey: "monlearner.inference.layer")
        })
    }

    private var isCompactPhone: Bool {
        #if os(iOS)
        UIDevice.current.userInterfaceIdiom == .phone || sizeClass == .compact
        #else
        false
        #endif
    }

    var body: some View {
        VStack(spacing: 8) {
            Image(decorative: result.image, scale: 1)
                .resizable()
                .scaledToFit()
                .overlay {
                    if visible, let map {
                        PatchOverlay(map: map, layer: layer, guideImage: result.image, preserveLineArt: edgeGuided,
                                     style: style, showPeaks: showPeaks, hoveredPoint: $hoveredPoint)
                            .id("\(head.rawValue)|\(layer.rawValue)|\(edgeGuided)")
                            .opacity(opacity)
                    }
                }
                .accessibilityLabel(result.prediction.name)
                .frame(maxWidth: .infinity, minHeight: isCompactPhone ? 240 : nil, maxHeight: isCompactPhone ? 360 : .infinity)
                .overlay(alignment: .bottom) {
                    if !loading && !isCompactPhone && !availableHeads.isEmpty { controls.padding(.bottom, 8) }
                }
            if !loading && isCompactPhone && !availableHeads.isEmpty {
                compactControls
            }
            if visible && !loading && !availableHeads.isEmpty { feedback }
        }
        .padding(8)
        .onChange(of: visible) { UserDefaults.standard.set(visible, forKey: "monlearner.inference.heatmapVisible") }
        .onChange(of: opacity) { UserDefaults.standard.set(opacity, forKey: "monlearner.inference.opacity") }
        .onChange(of: edgeGuided) { UserDefaults.standard.set(edgeGuided, forKey: "monlearner.inference.edgeGuided") }
        .task(id: "\(visible && !loading && !availableHeads.isEmpty)-\(head)-\(retry)") {
            if visible && !loading && !availableHeads.isEmpty { await load() }
        }
    }

    private var compactControls: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                headPicker

                Picker("Слой", selection: layerSelection) {
                    ForEach(AttributionLayer.allCases, id: \.self) { item in
                        Text(item.rawValue).tag(item).disabled(map?.values(item) == nil)
                    }
                }
                .labelsHidden()
                .fixedSize()
                .disabled(!visible || map == nil)
            }
            HStack(spacing: 8) {
                visibility.labelStyle(.iconOnly)
                lineArt.labelStyle(.iconOnly)
                Slider(value: $opacity, in: 0...1) { Text("Непрозрачность") }
                    .labelsHidden()
                    .disabled(!visible || map == nil)
                Text(percent(opacity, digits: 0))
                    .font(.caption.monospacedDigit())
                    .frame(width: 38, alignment: .trailing)
                    .foregroundStyle(.secondary)
            }
            HStack {
                palette
                peaks
            }
        }
        .controlSize(.small)
        .padding(.horizontal, 10)
        .padding(.vertical, 8)
        .higContentCard(cornerRadius: 10)
    }

    private var controls: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                visibility
                selectors
                refinementToggles
                strength
            }
            .fixedSize()
            VStack(spacing: 5) {
                HStack(spacing: 6) {
                    visibility
                    selectors
                }
                HStack(spacing: 8) {
                    refinementToggles
                    strength
                }
            }
            VStack(spacing: 5) {
                HStack(spacing: 6) { selectors }
                HStack(spacing: 6) {
                    visibility
                    lineArt
                    peaks
                    strength
                }
                .labelStyle(.iconOnly)
                palette.fixedSize()
            }
        }
        .controlSize(.small)
        .padding(.horizontal, 12).padding(.vertical, 7)
        .floatingGlassChrome(in: RoundedRectangle(cornerRadius: 19))
        .background {
            if !editing {
                Button("Переключить хитмап", action: cycleHeatmap)
                    .keyboardShortcut("h", modifiers: [])
                    .focusable(false)
                    .opacity(0)
                    .accessibilityHidden(true)
                    .allowsHitTesting(false)
            }
        }
    }

    private var palette: some View {
        Picker("Палитра", selection: $style) {
            Text("Яркая").tag(HeatmapStyle.vivid)
            Text("Фокус").tag(HeatmapStyle.spotlight)
        }
        .labelsHidden()
        .pickerStyle(.segmented)
        .disabled(!visible || map == nil)
        .help("В режиме «Фокус» участки со слабым влиянием затемняются")
    }

    private var peaks: some View {
        Toggle(isOn: $showPeaks) { Label("Пики", systemImage: "scope") }
            .toggleStyle(.button)
            .disabled(!visible || map == nil)
            .help("Отметить самые сильные положительные и отрицательные точки")
    }

    @ViewBuilder private var refinementToggles: some View {
        lineArt
        peaks
        palette.fixedSize()
    }

    private var lineArt: some View {
        Toggle(isOn: $edgeGuided) {
            Label("Лайн-арт", systemImage: "pencil.and.outline")
        }
        .toggleStyle(.button)
        .disabled(!visible || map == nil)
        .help("Сохранять чёткость тёмных линий и деталей поверх хитмапа")
    }

    private var visibility: some View {
        Toggle(isOn: $visible) {
            Label("Хитмап", systemImage: visible ? "eye.fill" : "eye.slash")
        }
        .toggleStyle(.button)
        .help("Показать или скрыть хитмап. Клавиша H переключает прогнозы.")
    }

    private func cycleHeatmap() {
        #if os(macOS)
        guard !(NSApp.keyWindow?.firstResponder is NSTextView) else { return }
        #endif
        let available = availableHeads
        guard let first = available.first else { return }
        if !visible {
            preferredHead = first
            visible = true
        } else if let idx = available.firstIndex(of: head), idx + 1 < available.count {
            preferredHead = available[idx + 1]
        } else {
            visible = false
        }
    }

    private var headPicker: some View {
        Picker("Прогноз", selection: headSelection) {
            ForEach(displayedHeads, id: \.self) { target in
                Text(target.title).tag(target).disabled(!availableHeads.contains(target))
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .onChange(of: head) { visible = true }
    }

    private var selectors: some View {
        Group {
            headPicker.fixedSize()
            Picker("Слой хитмапа", selection: layerSelection) {
                ForEach(AttributionLayer.allCases, id: \.self) { item in
                    Text(item.rawValue).tag(item).disabled(map?.values(item) == nil)
                }
            }
            .frame(width: 103).disabled(!visible || map == nil)
        }
        .labelsHidden()
    }

    private var strength: some View {
        HStack(spacing: 5) {
            Slider(value: $opacity, in: 0...1) { Text("Непрозрачность") }
                .labelsHidden().frame(width: 76)
            Text(percent(opacity, digits: 0)).monospacedDigit().frame(width: 36)
                .contentTransition(reduceMotion ? .identity : .numericText())
        }
        .disabled(!visible || map == nil)
    }

    @ViewBuilder private var feedback: some View {
        if let map {
            if let hoveredPoint, let value = map.value(layer, at: hoveredPoint) {
                let point = "Точка: " + signed(value)
                let dino = map.value(.dino, at: hoveredPoint).map { "DINOv3 " + signed($0) }
                let siglip = map.value(.siglip, at: hoveredPoint).map { "SigLIP 2 " + signed($0) }
                let parts = [dino, siglip].compactMap { $0 }.joined(separator: " · ")
                Text(parts.isEmpty ? point : "\(point) (\(parts))")
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(value < 0 ? Color.red : Color.green)
            } else {
                summary(map)
            }
        } else if let problem {
            HStack {
                Text(problem).foregroundStyle(.secondary).font(.caption)
                Button("Повторить") { retry += 1 }.controlSize(.small)
            }
        } else {
            ProgressView("Расчёт карты влияния…").controlSize(.small)
        }
    }

    private func summary(_ map: PatchMap) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack {
                shares(map)
                Divider().frame(height: 12)
                legend
            }
            VStack(spacing: 3) {
                shares(map)
                legend
            }
        }
        .font(.caption.monospacedDigit())
    }

    private func shares(_ map: PatchMap) -> some View {
        let staleNote = map.grid_cols < 48 ? " (перезапустите сервер для 48×48)" : ""
        return Text("\(map.grid_cols)×\(map.grid_rows)\(staleNote) · DINOv3 \(percent(map.dino_share)) · SigLIP 2 \(percent(map.siglip_share))")
            .foregroundStyle(map.grid_cols < 48 ? Color.orange : Color.secondary)
    }

    private var legend: some View {
        HStack(spacing: 8) {
            Label("Повышает", systemImage: "plus.circle.fill").foregroundStyle(.green)
            Label("Снижает", systemImage: "minus.circle.fill").foregroundStyle(.red)
        }
    }

    private func load() async {
        problem = nil
        let target = head
        guard let revision = result.prediction.heatmapRevision(for: target) else {
            problem = "Нет прогноза для этой модели."
            return
        }
        do {
            if maps[target] == nil {
                let body = PatchRequest(result, head: target, revision: revision, subpixel: 2)
                let response = try await body.fetch(using: appState.client)
                try Task.checkCancellation()
                maps[target] = response
            }
        } catch {
            guard !Task.isCancelled else { return }
            if (error as? APIError)?.status == 403 {
                forbidden(error.localizedDescription)
            } else {
                problem = error.localizedDescription
            }
        }
    }
}

// MARK: - Prediction summary and runtime

private func percent(_ value: Double, digits: Int = 1) -> String {
    value.formatted(.percent.precision(.fractionLength(0...digits)))
}

private func signed(_ value: Double, digits: Int = 2) -> String {
    value.formatted(.number.sign(strategy: .always(includingZero: false)).precision(.fractionLength(digits)))
}

private func decimal(_ value: Double) -> String {
    value.formatted(.number.precision(.significantDigits(1...4)))
}

private struct PredictionSummary: View {
    @Environment(AppState.self) private var appState
    let prediction: Prediction
    let hasXY: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(spacing: 8) {
                Text(prediction.name)
                    .font(.headline)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .minimumScaleFactor(0.85)
                    .help(prediction.name)
                Spacer(minLength: 4)
                if let page = prediction.page, let url = URL(string: page),
                   url.scheme == "https" || url.scheme == "http" {
                    Link(destination: url) { Image(systemName: "arrow.up.right.square") }
                        .help("Открыть в Monbooru")
                        .accessibilityLabel("Открыть в Monbooru")
                }
                Button("Инспектор", systemImage: "info.circle") {
                    appState.inspect(prediction.inspected(sfwVerified: appState.sfw))
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .fixedSize()
                .layoutPriority(1)
            }
            if hasXY {
                HStack(spacing: 24) {
                    if let x = prediction.x, let y = prediction.y {
                        plane(x: x, y: y).frame(width: 142, height: 142)
                    }
                    VStack(alignment: .leading, spacing: 14) {
                        if let x = prediction.x {
                            score("X", prediction.axes?.x ?? "X", x)
                        }
                        if let y = prediction.y {
                            score("Y", prediction.axes?.y ?? "Y", y)
                        }
                    }
                    Spacer(minLength: 0)
                }
                .padding(12)
                .higContentCard()
            }
            if let recommendation = prediction.recommendation {
                recommendationCard(recommendation)
            } else {
                Label(prediction.recommendation_error ?? "Модель импорта не загружена.",
                      systemImage: "info.circle")
                    .foregroundStyle(.secondary)
            }
            Divider()
            VStack(alignment: .leading, spacing: 6) {
                LabeledContent("Энкодер", value: "\(prediction.encoder_name) · \(prediction.image_size)×\(prediction.image_size)")
                if hasXY, let revision = prediction.model_revision {
                    LabeledContent("Версия X/Y", value: revision)
                }
                if let recommendation = prediction.recommendation {
                    LabeledContent(hasXY ? "Версия импорта" : "Версия Rank / Import", value: recommendation.revision)
                    if let architecture = recommendation.import_architecture {
                        LabeledContent("Архитектура", value: architecture)
                    }
                }
                LabeledContent("MD5", value: prediction.md5)
            }
            .font(.caption.monospacedDigit())
            .textSelection(.enabled)
        }
        .padding(.horizontal, 4)
    }

    private func score(_ axis: String, _ name: String, _ value: Double) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(name == axis ? axis : "\(axis) · \(name)")
                .foregroundStyle(.secondary).font(.subheadline)
            Text(signed(value)).font(.title.monospacedDigit().weight(.medium))
        }
    }

    private func recommendationCard(_ recommendation: Prediction.Recommendation) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            HStack {
                Text(recommendation.rank != nil ? "Rank / Import" : "Импорт").font(.headline)
                Spacer()
                MetricPill(recommendation.title, tint: HIGScoreColor.forCategory(recommendation.category),
                           monospaced: false)
            }
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                Text(recommendation.calibrated && recommendation.mode != "regression" ? "Вероятность" : "Import")
                    .foregroundStyle(.secondary)
                Text(recommendation.format(recommendation.score)).font(.title3.weight(.semibold))
                if let std = recommendation.std {
                    Text("± \(decimal(std))").foregroundStyle(.secondary)
                }
                Spacer()
                if let threshold = recommendation.threshold {
                    Text("Порог \(recommendation.format(threshold))")
                        .font(.callout).foregroundStyle(.secondary)
                }
            }
            .monospacedDigit()
            if let rank = recommendation.rank {
                HStack(alignment: .firstTextBaseline, spacing: 8) {
                    Text("Rank").foregroundStyle(.secondary)
                    Text(signed(rank)).font(.title3.weight(.semibold)).foregroundStyle(.purple)
                    if let rankStd = recommendation.rank_std {
                        Text("± \(decimal(rankStd))").foregroundStyle(.secondary)
                    }
                    Spacer()
                }
                .monospacedDigit()
            }
        }
        .padding(12)
        .higContentCard()
    }

    private func plane(x xValue: Double, y yValue: Double) -> some View {
        Canvas { context, size in
            let side = min(size.width, size.height) - 16
            let mid = side / 2 + 8
            for index in 0...4 {
                let t = 8 + CGFloat(index) * side / 4
                var path = Path()
                path.move(to: CGPoint(x: 8, y: t))
                path.addLine(to: CGPoint(x: side + 8, y: t))
                path.move(to: CGPoint(x: t, y: 8))
                path.addLine(to: CGPoint(x: t, y: side + 8))
                context.stroke(path, with: .color(.secondary.opacity(index == 2 ? 0.65 : 0.22)))
            }
            context.draw(Text("X").font(.caption2), at: CGPoint(x: side + 2, y: mid + 9))
            context.draw(Text("Y").font(.caption2), at: CGPoint(x: mid - 9, y: 14))
            let x = mid + min(10, max(-10, xValue)) * side / 20
            let y = mid - min(10, max(-10, yValue)) * side / 20
            let dot = Path(ellipseIn: CGRect(x: x - 5, y: y - 5, width: 10, height: 10))
            context.fill(dot, with: .color(.accentColor))
            context.stroke(dot, with: .color(.primary.opacity(0.5)))
        }
        .accessibilityLabel("Плоскость X и Y от −10 до +10")
        .accessibilityValue("X \(signed(xValue)), Y \(signed(yValue))")
    }
}

private struct RuntimeMetrics: Decodable, Sendable {
    struct Queue: Decodable, Sendable { let interactive, background: Int }
    struct Timing: Decodable, Sendable { let samples, wait_p95_ms, work_p95_ms: Int }
    let queued: Queue
    let operations: [String: Timing]

    var summary: String {
        var title = "Очередь \(queued.interactive + queued.background)"
        if let inspect = operations["interactive:inspect"] {
            title += " · p95 \(inspect.work_p95_ms) мс"
        }
        return title
    }

    var detail: String {
        let queue = "В очереди \(queued.interactive) интерактивных и \(queued.background) фоновых задач"
        let lines = operations.keys.sorted().compactMap { key -> String? in
            guard let timing = operations[key] else { return nil }
            return "\(key) ×\(timing.samples) · p95 ожидания \(timing.wait_p95_ms) мс, работы \(timing.work_p95_ms) мс"
        }
        return ([queue] + lines).joined(separator: "\n")
    }
}

private struct RuntimePill: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ViewState private var metrics: RuntimeMetrics?
    @ViewState private var errorText: String?
    let refresh: Int

    var body: some View {
        MetricPill(metrics?.summary ?? (errorText == nil ? "Очередь …" : "Метрики недоступны"))
            .lineLimit(1)
            .help(metrics?.detail ?? errorText ?? "Загрузка метрик")
            .animation(reduceMotion ? nil : HIGMotion.snappy, value: metrics?.summary)
            .task(id: refresh) {
                while !Task.isCancelled {
                    do {
                        let value: RuntimeMetrics = try await appState.client.get("/api/inference/metrics")
                        guard !Task.isCancelled else { return }
                        metrics = value
                        errorText = nil
                    } catch {
                        guard !Task.isCancelled else { return }
                        metrics = nil
                        errorText = error.localizedDescription
                    }
                    do { try await Task.sleep(for: .seconds(10)) } catch { return }
                }
            }
    }
}

// MARK: - Activations and weights

private struct Tensor: Decodable, Sendable {
    let name: String
    let operation: String?
    let shape, grid: [Int]
    let range, values: [Double]
    let limit: Double
    struct Input: Decodable, Sendable {
        let values: [Double]
    }
    let input: Input?

    var rms: Double {
        sqrt(values.reduce(0) { $0 + $1 * $1 } / Double(max(1, values.count)))
    }

    var title: String {
        if let operation { return "\(name) · \(operation)" }
        return name
    }
}

private struct ModelGraphNode: Decodable, Identifiable, Sendable {
    struct Layer: Decodable, Sendable {
        let label, detail: String
        let name: String?
        let width: Int?
        let sources: [String]

        static func operation(_ label: String, _ detail: String = "") -> Self {
            Self(label: label, detail: detail, name: nil, width: nil, sources: [])
        }
    }

    let id, label, detail, tone: String
    let inputs: [String]
    let layers: [Layer]

    init(_ id: String, _ label: String, detail: String = "", tone: String = "layer",
         inputs: [String] = [], layers: [Layer] = []) {
        self.id = id
        self.label = label
        self.detail = detail
        self.tone = tone
        self.inputs = inputs
        self.layers = layers
    }
}

private struct ModelWeights: Decodable, Sendable {
    struct Snapshot: Decodable, Sendable {
        let revision: String
        let layers: [String: [Tensor]]
        let graphs: [String: [ModelGraphNode]]?
    }
    let xy, recommender: Snapshot?
    let has_xy: Bool?
    private enum CodingKeys: String, CodingKey {
        case xy, recommender = "import", has_xy
    }
}

/// A trace can contain repeated forward passes. Match tensors by module path, never by position.
private struct ModelFlow: Sendable {
    let head: PredictionHead
    let prediction: Prediction?
    let activations, weights: [String: Tensor]
    let nodes: [ModelGraphNode]
    let members: [String]
    let dinoShare: Double?

    init(head: PredictionHead, prediction: Prediction?, snapshot: ModelWeights.Snapshot?, hasXY: Bool) {
        self.head = head
        self.prediction = prediction
        let pure = head == .recommendation && !hasXY
        let trace = prediction?.activations?[head.rawValue] ?? []
        let parameters = snapshot?.layers[head.rawValue] ?? []
        activations = Dictionary(trace.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })
        weights = Dictionary(parameters.map { ($0.name, $0) }, uniquingKeysWith: { first, _ in first })

        var seen = Set<String>()
        let tensors = (trace + parameters).filter { seen.insert($0.name).inserted }
        let graph = snapshot?.graphs?[head.rawValue] ?? []
        let reported = Set(graph.flatMap { $0.layers.compactMap(\.name) })
        let pureGraph = graph.contains { $0.id == "rankOutput" } && !graph.contains { node in
            ([node.id] + node.inputs).contains { $0 == "score.x" || $0 == "score.y" }
        }
        if graph.isEmpty || (pure ? !pureGraph : !seen.isSubset(of: reported)) {
            nodes = Self.inferredNodes(tensors, head: head, prediction: prediction, pure: pure)
        } else {
            var pipeline = graph.filter { $0.id != "image" }
            if head == .recommendation, prediction?.recommendation?.rank != nil,
               !pipeline.contains(where: { $0.id == "rankOutput" }) {
                let rank = pipeline.filter { node in node.layers.contains { $0.name?.hasSuffix(".rank_head") == true } }
                let inputs = rank.isEmpty ? pipeline.first(where: { $0.id == "output" })?.inputs : rank.map(\.id)
                pipeline.append(.init("rankOutput", "Rank", tone: "io", inputs: inputs ?? []))
            }
            nodes = pipeline
        }
        members = nodes.map(\.id).filter { $0.hasPrefix("members.") && $0.split(separator: ".").count == 2 }

        let contextWidth = pure ? 1792 : 1794
        let vector = trace.first(where: { $0.name == "context" && $0.values.count == contextWidth })?.values
            ?? trace.lazy.compactMap { $0.input?.values }.first(where: { $0.count >= 1792 })
        if let vector, nodes.contains(where: { $0.id == "dino" && $0.detail.contains("768") }),
           nodes.contains(where: { $0.id == "siglip" && $0.detail.contains("1024") }) {
            let dino = vector.prefix(768).reduce(0) { $0 + abs($1) }
            let siglip = vector[768..<1792].reduce(0) { $0 + abs($1) }
            dinoShare = dino + siglip > 0 ? dino / (dino + siglip) : nil
        } else {
            dinoShare = nil
        }
    }

    private static func inferredNodes(
        _ tensors: [Tensor], head: PredictionHead, prediction: Prediction?, pure: Bool
    ) -> [ModelGraphNode] {
        guard pure || !tensors.isEmpty else { return [] }
        var result: [ModelGraphNode] = []
        let fusion = pure || tensors.contains { tensor in
            let count = tensor.input?.values.count ?? tensor.shape.last ?? 0
            return count >= 1792
        }
        if fusion {
            result.append(.init("dino", "DINOv3 ViT-B/16", detail: "768d", tone: "encoder"))
            result.append(.init("siglip", "SigLIP 2 Large", detail: "1024d", tone: "encoder"))
            if !pure {
                result.append(.init("features", "LayerNorm + Concat", detail: "1792", tone: "merge",
                                    inputs: ["dino", "siglip"]))
            }
        } else {
            result.append(.init("features", prediction?.encoder_name ?? "Эмбеддинг", tone: "encoder"))
        }

        func layer(_ tensor: Tensor) -> ModelGraphNode.Layer {
            let label = tensor.operation ?? (tensor.name.hasSuffix(".rating") ? "Embedding" : "Linear")
            let width = tensor.operation == nil ? tensor.shape.first : tensor.values.count
            let input = tensor.operation == nil ? tensor.shape.last : tensor.input?.values.count
            let detail: String
            if label == "Linear", let input, let width {
                detail = "\(input) → \(width)"
            } else {
                detail = ""
            }
            return .init(label: label, detail: detail, name: tensor.name, width: width, sources: [])
        }

        let grouped = Dictionary(grouping: tensors) { tensor -> String in
            let parts = tensor.name.split(separator: ".")
            return parts.count > 2 && parts[0] == "members" ? parts.prefix(2).joined(separator: ".") : ""
        }
        let ids = grouped.keys.filter { !$0.isEmpty }.sorted { $0.localizedStandardCompare($1) == .orderedAscending }
        let sharedTensors = grouped["", default: []]
        if pure {
            let memberIDs = ids.isEmpty ? ["trunk"] : ids
            var ranks: [String] = [], imports: [String] = []
            for (index, id) in memberIDs.enumerated() {
                let member = ids.isEmpty ? sharedTensors : grouped[id, default: []]
                let rank = member.filter { $0.name.split(separator: ".").contains("rank_head") }
                let importer = member.filter {
                    let path = $0.name.split(separator: ".")
                    return path.contains("import_head") || path.contains("import_residual") || path.contains("meta_head")
                }
                let trunk = member.filter { $0.name.split(separator: ".").contains("trunk") }
                let title = memberIDs.count == 1 ? "Trunk" : "Trunk \(index + 1)"
                result.append(.init(id, title, inputs: ["dino", "siglip"],
                                    layers: [.operation("LayerNorm + Concat", "1792")] + trunk.map(layer)))
                let rankID = memberIDs.count == 1 ? "rankOutput" : id + ".rank"
                let importID = memberIDs.count == 1 ? "output" : id + ".import"
                result.append(.init(rankID, "Rank", tone: "io", inputs: [id], layers: rank.map(layer)))
                result.append(.init(importID, "Import", tone: "io", inputs: [id], layers: importer.map(layer)))
                ranks.append(rankID)
                imports.append(importID)
            }
            if memberIDs.count > 1 {
                result.append(.init("rankOutput", "Rank", tone: "io", inputs: ranks))
                result.append(.init("output", "Import", tone: "io", inputs: imports))
            }
            return result
        }
        let context = sharedTensors.filter { $0.name == "context" }
        let classifier = sharedTensors.filter { $0.name.hasPrefix("image_rating.") }
        let hasRating = !classifier.isEmpty || tensors.contains { $0.name.hasSuffix(".rating") || $0.name.hasSuffix(".rank_head") }
        var source = "features"
        if head == .recommendation, !context.isEmpty || !ids.isEmpty {
            result.append(.init("score.x", "Модель X", tone: "encoder", inputs: ["features"]))
            result.append(.init("score.y", "Модель Y", tone: "encoder", inputs: ["features"]))
            result.append(.init("context", "Признаки импорта", tone: "merge",
                                inputs: ["features", "score.x", "score.y"], layers: context.map(layer)))
            source = "context"
        }
        if hasRating {
            if classifier.isEmpty {
                result.append(.init("rating", "Rating", detail: "Неизвестный класс", tone: "io"))
            } else {
                result.append(.init("rating", "Классификатор rating", inputs: ["features"],
                                    layers: classifier.map(layer) + [.operation("Argmax")]))
            }
        }
        let shared = sharedTensors.filter {
            $0.name != "output" && $0.name != "context" && !$0.name.hasPrefix("image_rating.")
        }
        for start in stride(from: 0, to: shared.count, by: 3) {
            let id = "stage.\(start)"
            let layers = shared.dropFirst(start).prefix(3).map(layer)
            let inputs = start == 0 && hasRating && ids.isEmpty ? [source, "rating"] : [source]
            result.append(.init(id, "Блок \(start / 3 + 1)", inputs: inputs, layers: layers))
            source = id
        }

        var imports: [String] = [], ranks: [String] = []
        for (index, id) in ids.enumerated() {
            let member = grouped[id, default: []]
            let split = member.contains { $0.name.hasSuffix(".rank_head") }
            let trunk: [ModelGraphNode.Layer]
            if split {
                let embedding = member.filter { $0.name.hasSuffix(".rating") }.map(layer)
                let hidden = member.filter { $0.name.contains(".trunk.") }.map(layer)
                trunk = embedding + [.operation("Concat + one-hot")] + hidden
            } else {
                trunk = member.map(layer)
            }
            result.append(.init(id, split ? "Trunk \(index + 1)" : "Участник \(index + 1)",
                                inputs: hasRating ? [source, "rating"] : [source], layers: trunk))
            if split {
                let rank = member.filter { $0.name.hasSuffix(".rank_head") }
                let meta = member.filter { $0.name.contains(".meta_head.") }
                let residual = member.filter { $0.name.hasSuffix(".import_residual") }
                result.append(.init(id + ".rank", "Логит Rank", inputs: [id], layers: rank.map(layer)))
                result.append(.init(id + ".residual", "Остаток импорта", inputs: [id], layers: residual.map(layer)))
                result.append(.init(id + ".meta", "MetaMLP", inputs: ["score.x", "score.y", id + ".rank", "rating"],
                                    layers: [.operation("Concat", "X/Y + логит Rank + one-hot rating")] + meta.map(layer)))
                result.append(.init(id + ".sum", "Импорт", tone: "merge", inputs: [id + ".meta", id + ".residual"],
                                    layers: [.operation("Сумма логитов"), .operation("Sigmoid", "0…1")]))
                result.append(.init(id + ".rankScore", "Rank", inputs: [id + ".rank"],
                                    layers: [.operation("Sigmoid", "0…1")]))
                imports.append(id + ".sum")
                ranks.append(id + ".rankScore")
            } else {
                imports.append(id)
            }
        }
        if !imports.isEmpty {
            result.append(.init("aggregate", "Ансамбль", detail: "\(imports.count)", tone: "merge", inputs: imports))
            source = "aggregate"
        }
        var output = tensors.filter { $0.name == "output" }.map(layer)
        if !ranks.isEmpty {
            let scale = ModelGraphNode.Layer.operation("Шкала оценки", "−10…+10")
            output.append(scale)
            result.append(.init("rankAggregate", "Ансамбль Rank", detail: "\(ranks.count)", tone: "merge", inputs: ranks))
            result.append(.init("rankOutput", "Rank", tone: "io", inputs: ["rankAggregate"], layers: [scale]))
        } else if head == .recommendation && prediction?.recommendation?.rank != nil {
            result.append(.init("rankOutput", "Rank", tone: "io", inputs: [source]))
        }
        result.append(.init("output", head.title, tone: "io", inputs: [source], layers: output))
        return result
    }

    func stages(member: String?) -> [[ModelGraphNode]] {
        var depths: [String: Int] = [:]
        var stages: [[ModelGraphNode]] = []
        for node in nodes {
            if let member, node.id.hasPrefix("members."), node.id != member, !node.id.hasPrefix(member + ".") { continue }
            var depth = (node.inputs.compactMap { depths[$0] }.max() ?? -1) + 1
            // Place both trunk inputs side by side, keeping X/Y readable on narrow screens.
            if node.id == "rating", let contextDepth = depths["context"] {
                depth = max(depth, contextDepth)
            }
            if stages.count == depth { stages.append([]) }
            stages[depth].append(node)
            depths[node.id] = depth
        }
        return stages
    }
}

private struct NetworkPanel: View {
    @Environment(AppState.self) private var appState
    let prediction: Prediction?
    let hasXY: Bool
    let revealInspector: () -> Void
    @AppStorage("monlearner.inference.networkHead") private var preferredHead = PredictionHead.x
    @ViewState private var weights: ModelWeights?
    @ViewState private var problem: String?
    @ViewState private var retry = 0

    private var showXY: Bool { hasXY && weights?.has_xy != false }
    private var head: PredictionHead { showXY ? preferredHead : .recommendation }

    private var snapshot: ModelWeights.Snapshot? {
        head == .recommendation ? weights?.recommender : weights?.xy
    }

    var body: some View {
        let stale = snapshot.map { snapshot in
            prediction?.revision(for: head).map { $0 != snapshot.revision } ?? false
        } ?? false
        let flow = ModelFlow(head: head, prediction: prediction, snapshot: stale ? nil : snapshot, hasXY: showXY)
        VStack(alignment: .leading, spacing: 12) {
            HStack {
                if showXY {
                    Picker("Прогноз", selection: $preferredHead) {
                        ForEach(PredictionHead.allCases, id: \.self) { Text($0.title).tag($0) }
                    }
                    .pickerStyle(.segmented).labelsHidden()
                } else {
                    Spacer()
                }
                Button("Обновить веса", systemImage: "arrow.clockwise") { retry += 1 }
                    .labelStyle(.iconOnly)
                    .help("Обновить веса")
            }
            if let problem {
                Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary)
            } else if weights == nil {
                ProgressView("Загрузка весов…").controlSize(.small)
            } else if stale {
                Label("Модель обновлена. Пересчитайте прогноз, чтобы сопоставить активации и веса.",
                      systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
            } else if flow.weights.isEmpty {
                Text("Нет весов для этой модели.").foregroundStyle(.secondary)
            }
            if flow.activations.isEmpty {
                Text(prediction == nil ? "Рассчитайте прогноз, чтобы увидеть активации." : "Нет активаций для этой модели.")
                    .foregroundStyle(.secondary)
            }
            if !flow.nodes.isEmpty, prediction != nil || snapshot != nil {
                ModelArchitectureCanvas(flow: flow, revealInspector: revealInspector)
                    .id(head)
            }
            if let snapshot, !stale {
                Text("Версия \(snapshot.revision)").font(.caption.monospaced())
                    .foregroundStyle(.secondary).textSelection(.enabled)
            }
        }
        .padding(.horizontal, 4)
        .task(id: retry) {
            problem = nil
            do {
                let response: ModelWeights = try await appState.client.get("/api/inference/weights")
                if !Task.isCancelled { weights = response }
            } catch {
                if !Task.isCancelled { problem = error.localizedDescription }
            }
        }
    }
}

private struct NodeBounds: PreferenceKey {
    static var defaultValue: [String: Anchor<CGRect>] { [:] }

    static func reduce(value: inout [String: Anchor<CGRect>], nextValue: () -> [String: Anchor<CGRect>]) {
        value.merge(nextValue(), uniquingKeysWith: { _, latest in latest })
    }
}

private struct ModelArchitectureCanvas: View {
    let flow: ModelFlow
    let revealInspector: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var sizeClass
    #endif
    @ViewState private var selected: String?
    @ViewState private var member: String?

    private var compact: Bool {
        #if os(iOS)
        sizeClass == .compact || UIDevice.current.userInterfaceIdiom == .phone
        #else
        false
        #endif
    }

    var body: some View {
        let current = member.flatMap { flow.members.contains($0) ? $0 : nil } ?? flow.members.first
        let stages = flow.stages(member: current)
        let layers = stages.flatMap { $0 }.flatMap(\.layers)
        let names = layers.compactMap(\.name)
        let choice = selected.flatMap { names.contains($0) ? $0 : nil }
            ?? names.first(where: { flow.weights[$0] != nil && flow.activations[$0] != nil })
            ?? names.first(where: { flow.weights[$0] != nil || flow.activations[$0] != nil })
        HStack {
            Label("Архитектура", systemImage: "point.3.connected.trianglepath.dotted").font(.headline)
            Spacer()
            if flow.members.count > 1, let current {
                Picker("Участник", selection: Binding(get: { current }, set: { member = $0 })) {
                    ForEach(Array(flow.members.enumerated()), id: \.element) { index, id in
                        Text("Участник \(index + 1) из \(flow.members.count)").tag(id)
                    }
                }
                .pickerStyle(.menu).labelsHidden().controlSize(.small)
            }
        }
        if compact {
            diagram(stages, choice: choice)
        } else {
            ScrollView(.horizontal) {
                diagram(stages, choice: choice)
            }
            .scrollIndicatorsFlash(onAppear: true)
        }
        if let choice {
            HStack(alignment: .firstTextBaseline) {
                Text(layers.first(where: { $0.name == choice })?.label ?? "Слой").font(.headline)
                Spacer()
                Text(choice).font(.caption.monospaced()).foregroundStyle(.secondary).textSelection(.enabled)
            }
            .id("inference.inspector")
            VStack(alignment: .leading, spacing: 10) {
                if let activation = flow.activations[choice] {
                    TensorPanel(title: "Активации", tensor: activation, activation: true)
                }
                if let weight = flow.weights[choice] {
                    TensorPanel(title: "Веса", tensor: weight, activation: false)
                } else if flow.activations[choice] == nil {
                    Text("Для этого слоя нет значений.").foregroundStyle(.secondary)
                }
            }
            .id(choice)
            .transition(.opacity)
        }
    }

    private func diagram(_ stages: [[ModelGraphNode]], choice: String?) -> some View {
        let pipeline = compact ? AnyLayout(VStackLayout(spacing: 24)) : AnyLayout(HStackLayout(spacing: 32))
        let parallel = compact ? AnyLayout(HStackLayout(spacing: 8)) : AnyLayout(VStackLayout(spacing: 12))
        return pipeline {
            ForEach(stages.indices, id: \.self) { index in
                parallel {
                    ForEach(stages[index]) { node in
                        card(node, choice: choice)
                            .frame(width: compact ? nil : 174)
                            .anchorPreference(key: NodeBounds.self, value: .bounds) { [node.id: $0] }
                    }
                }
            }
        }
        .backgroundPreferenceValue(NodeBounds.self) { bounds in
            GeometryReader { proxy in
                let frames = bounds.mapValues { proxy[$0] }
                links(frames)
            }
        }
        .padding(.horizontal, 3)
        .padding(.vertical, 10)
    }

    private func links(_ frames: [String: CGRect]) -> some View {
        let vertical = compact
        return Canvas { context, _ in
            for node in flow.nodes {
                guard let target = frames[node.id] else { continue }
                let incoming = node.layers.lazy.compactMap { $0.name }.compactMap { flow.activations[$0] }.first
                for input in node.inputs {
                    guard let source = frames[input] else { continue }
                    let sourceNode = flow.nodes.first { $0.id == input }
                    let outgoing = sourceNode?.layers.reversed().compactMap { $0.name }.compactMap { flow.activations[$0] }.first
                    let rms = (outgoing ?? incoming)?.rms ?? 0
                    let encoder = input == "dino" || input == "siglip"
                    let share = flow.dinoShare.map { input == "dino" ? $0 : 1 - $0 }
                    let energy = encoder ? share ?? 0 : rms / (1 + rms)
                    let tint: Color = input == "dino" ? .teal : input == "siglip" ? .purple : .accentColor
                    let from = vertical ? CGPoint(x: source.midX, y: source.maxY) : CGPoint(x: source.maxX, y: source.midY)
                    let to = vertical ? CGPoint(x: target.midX, y: target.minY) : CGPoint(x: target.minX, y: target.midY)
                    let mid = CGPoint(x: (from.x + to.x) / 2, y: (from.y + to.y) / 2)
                    var curve = Path()
                    curve.move(to: from)
                    curve.addCurve(to: to, control1: vertical ? CGPoint(x: from.x, y: mid.y) : CGPoint(x: mid.x, y: from.y),
                                   control2: vertical ? CGPoint(x: to.x, y: mid.y) : CGPoint(x: mid.x, y: to.y))
                    context.stroke(curve, with: .color(tint.opacity(0.06 + 0.12 * energy)), lineWidth: 5 + 5 * energy)
                    context.stroke(curve, with: .color(tint.opacity(0.40 + 0.55 * energy)), lineWidth: 1.2 + 3 * energy)
                    context.fill(Path(ellipseIn: CGRect(x: to.x - 3, y: to.y - 3, width: 6, height: 6)), with: .color(tint))
                }
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
    }

    @ViewBuilder private func card(_ node: ModelGraphNode, choice: String?) -> some View {
        let encoder = node.id == "dino" || node.id == "siglip"
        let tint: Color = node.id == "siglip" ? .purple : encoder ? .teal : node.tone == "merge" ? .indigo : .accentColor
        let output = node.id == "output" || node.id == "rankOutput"
        VStack(alignment: .leading, spacing: 6) {
            if output {
                outputPill(rank: node.id == "rankOutput")
            } else {
                Text(node.label).font(.subheadline.weight(.semibold))
                    .fixedSize(horizontal: false, vertical: true)
                if !node.detail.isEmpty {
                    Text(node.detail).font(.caption).foregroundStyle(.secondary)
                }
                if encoder, let dino = flow.dinoShare {
                    let share = node.id == "dino" ? dino : 1 - dino
                    GeometryReader { proxy in
                        Capsule().fill(tint.opacity(0.15))
                            .overlay(alignment: .leading) {
                                Capsule().fill(tint.gradient).frame(width: proxy.size.width * share)
                            }
                    }
                    .frame(height: 5)
                    .accessibilityHidden(true)
                    Text("Вход · \(percent(share))").font(.caption.monospacedDigit()).foregroundStyle(tint)
                        .help("Доля суммы модулей входных признаков")
                }
            }
            ForEach(node.layers.indices, id: \.self) { i in
                let layer = node.layers[i]
                if let name = layer.name {
                    Button {
                        withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
                            selected = name
                            revealInspector()
                        }
                    } label: {
                        layerRow(layer, name: name, chosen: choice == name)
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(choice == name ? .isSelected : [])
                    .help(name)
                } else {
                    Text([layer.label, layer.detail].filter { !$0.isEmpty }.joined(separator: " · "))
                        .font(.caption).foregroundStyle(.secondary)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(tint.opacity(encoder ? 0.08 : 0.035), in: RoundedRectangle(cornerRadius: 16))
        .floatingGlassChrome(in: RoundedRectangle(cornerRadius: 16))
    }

    private func layerRow(_ layer: ModelGraphNode.Layer, name: String, chosen: Bool) -> some View {
        let activation = flow.activations[name]
        let detail = layer.detail.isEmpty ? layer.width.map(String.init) ?? "" : layer.detail
        return VStack(alignment: .leading, spacing: 4) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 4) {
                    Text(layer.label).fontWeight(.medium)
                    Spacer(minLength: 0)
                    Text(detail).foregroundStyle(.secondary)
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text(layer.label).fontWeight(.medium)
                    Text(detail).foregroundStyle(.secondary)
                }
            }
            if let activation {
                ActivationStrip(tensor: activation).frame(height: 17)
            }
        }
        .font(.caption.monospacedDigit())
        .padding(.horizontal, 7)
        .frame(maxWidth: .infinity, minHeight: 44, alignment: .leading)
        .background(chosen ? Color.accentColor.opacity(0.15) : Color.secondary.opacity(0.07), in: RoundedRectangle(cornerRadius: 9))
        .overlay {
            if chosen { RoundedRectangle(cornerRadius: 9).strokeBorder(Color.accentColor, lineWidth: 1.5) }
        }
        .contentShape(Rectangle())
    }

    private func outputPill(rank: Bool) -> some View {
        let recommendation = flow.prediction?.recommendation
        let value: Double? = switch flow.head {
        case .x: flow.prediction?.x
        case .y: flow.prediction?.y
        case .recommendation: rank ? recommendation?.rank : recommendation?.score
        }
        let score = value.map { flow.head == .recommendation && !rank ? recommendation?.format($0) ?? signed($0) : signed($0) }
        let color: Color
        if flow.head == .recommendation && !rank {
            color = HIGScoreColor.forCategory(recommendation?.category)
        } else if let value, value != 0 {
            color = value > 0 ? .green : .red
        } else {
            color = .secondary
        }
        return Text("\(rank ? "Rank" : flow.head.title)  \(score ?? "—")")
            .font(.headline.monospacedDigit())
            .foregroundStyle(color)
            .frame(maxWidth: .infinity)
            .padding(.vertical, 7)
            .background(color.opacity(0.13), in: Capsule())
    }
}

private struct ActivationStrip: View {
    let tensor: Tensor

    var body: some View {
        Canvas { context, size in
            let count = min(36, tensor.values.count)
            guard count > 0 else { return }
            let step = size.width / CGFloat(count)
            let mid = size.height / 2
            let limit = tensor.limit > 0 ? tensor.limit : 1
            for i in 0..<count {
                let start = i * tensor.values.count / count
                let end = (i + 1) * tensor.values.count / count
                let values = tensor.values[start..<end]
                let high = min(1, max(0, values.max() ?? 0) / limit) * mid
                let low = min(1, max(0, -(values.min() ?? 0)) / limit) * mid
                let x = CGFloat(i) * step
                context.fill(Path(CGRect(x: x, y: mid - high, width: step * 0.8, height: high)), with: .color(.green))
                context.fill(Path(CGRect(x: x, y: mid, width: step * 0.8, height: low)), with: .color(.red))
            }
        }
        .accessibilityLabel("RMS \(decimal(tensor.rms))")
    }
}

private struct TensorPanel: View {
    let title: String
    let tensor: Tensor
    let activation: Bool
    private let topIndices: [Int]
    @ViewState private var hover: Int?

    init(title: String, tensor: Tensor, activation: Bool) {
        self.title = title
        self.tensor = tensor
        self.activation = activation
        // Hover updates the readout without sorting the vector again.
        topIndices = activation ? Array(tensor.values.indices.sorted {
            abs(tensor.values[$0]) > abs(tensor.values[$1])
        }.prefix(5)) : []
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(title).font(.headline)
                Spacer()
                Text(tensor.shape.map(String.init).joined(separator: " × "))
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            if tensor.grid.count == 2, !tensor.values.isEmpty,
               tensor.grid[0] > 0, tensor.grid[1] > 0,
               tensor.values.count / tensor.grid[0] == tensor.grid[1],
               tensor.values.count % tensor.grid[0] == 0 {
                let columns = activation ? min(64, tensor.values.count) : tensor.grid[1]
                let rows = (tensor.values.count - 1) / columns + 1
                heatGrid(tensor, rows: rows, columns: columns)
                    .clipShape(RoundedRectangle(cornerRadius: 6))
                HStack {
                    if let hover, tensor.values.indices.contains(hover) {
                        let position = activation ? "№ \(hover + 1)" : weightPosition(hover, rows: rows, columns: columns)
                        Text("\(position)  \(signed(tensor.values[hover], digits: 4))")
                    } else if !activation, tensor.shape != tensor.grid {
                        Text("Сетка \(rows) × \(columns)")
                    } else {
                        Text("RMS \(decimal(tensor.rms))")
                    }
                    Spacer(minLength: 2)
                    if let low = tensor.range.first, let high = tensor.range.last {
                        Text(decimal(low)).foregroundStyle(.red)
                        Text("…")
                        Text(decimal(high)).foregroundStyle(.green)
                    }
                }
                .font(.caption.monospacedDigit())
                if activation { strongest }
            } else {
                Text("Нет данных слоя.").foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .higContentCard()
    }

    private func weightPosition(_ index: Int, rows: Int, columns: Int) -> String {
        // Adaptive pooling uses overlapping bins. Keep the inspector's one-based numbering.
        func coordinate(_ i: Int, original: Int, grid: Int) -> String {
            guard original > grid else { return String(i + 1) }
            let start = i * original / grid
            let end = max(start, ((i + 1) * original - 1) / grid)
            return "\(start + 1)…\(end + 1)"
        }
        guard tensor.shape.count == 2 else { return "Ячейка № \(index + 1)" }
        let row = coordinate(index / columns, original: tensor.shape[0], grid: rows)
        let column = coordinate(index % columns, original: tensor.shape[1], grid: columns)
        return "[\(row), \(column)]"
    }

    private var strongest: some View {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 98), spacing: 5)], alignment: .leading, spacing: 5) {
            ForEach(topIndices, id: \.self) { index in
                let value = tensor.values[index]
                let tint: Color = value < 0 ? .red : .green
                Button {
                    hover = hover == index ? nil : index
                } label: {
                    Text("№\(index + 1)  \(signed(value))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(tint)
                        .padding(.vertical, 5)
                        .frame(maxWidth: .infinity)
                        .background(tint.opacity(hover == index ? 0.22 : 0.09), in: Capsule())
                }
                .buttonStyle(.plain)
            }
        }
        .accessibilityLabel("Самые сильные активации")
    }

    private func heatGrid(_ tensor: Tensor, rows: Int, columns: Int) -> some View {
        GeometryReader { proxy in
            let width = proxy.size.width / CGFloat(columns)
            let height = proxy.size.height / CGFloat(rows)
            Canvas { context, _ in
                let limit = tensor.limit > 0 ? tensor.limit : 1
                for (index, value) in tensor.values.enumerated() {
                    let rect = CGRect(x: CGFloat(index % columns) * width, y: CGFloat(index / columns) * height,
                                      width: width, height: height)
                    let level = asinh(4 * min(1, abs(value) / limit)) / asinh(4.0)
                    let color = value < 0 ? Color(red: 1, green: 0.18, blue: 0.34) : Color(red: 0, green: 0.78, blue: 0.52)
                    context.fill(Path(rect), with: .color(color.opacity(level)),
                                 style: FillStyle(antialiased: false))
                }
            }
            .background(Color.secondary.opacity(0.08))
            .overlay(alignment: .topLeading) {
                if let hover {
                    Rectangle().strokeBorder(.primary, lineWidth: 1)
                        .frame(width: width, height: height)
                        .offset(x: CGFloat(hover % columns) * width, y: CGFloat(hover / columns) * height)
                        .allowsHitTesting(false)
                }
            }
            .contentShape(Rectangle())
            #if os(macOS)
            .onContinuousHover { phase in
                guard case .active(let point) = phase else { hover = nil; return }
                inspect(point, in: tensor, size: proxy.size, rows: rows, columns: columns)
            }
            #elseif os(iOS)
            .onTapGesture { point in
                inspect(point, in: tensor, size: proxy.size, rows: rows, columns: columns)
            }
            #endif
        }
        .frame(height: min(170, max(32, CGFloat(rows) * 8)))
        .accessibilityLabel("\(title), \(tensor.title), сетка \(rows) на \(columns)")
    }

    private func inspect(_ point: CGPoint, in tensor: Tensor, size: CGSize, rows: Int, columns: Int) {
        guard size.width > 0, size.height > 0, CGRect(origin: .zero, size: size).contains(point) else {
            hover = nil
            return
        }
        let row = Int(point.y / size.height * CGFloat(rows))
        let column = Int(point.x / size.width * CGFloat(columns))
        let index = row * columns + column
        hover = tensor.values.indices.contains(index) ? index : nil
    }
}

// MARK: - Active model vs. trained checkpoint

private struct Comparison: Decodable, Sendable {
    struct Flips: Decodable, Sendable {
        let total, to_recommended, to_rejected: Int
    }
    struct Mover: Decodable, Sendable {
        let md5: String
        let image_id, gallery: String?
        let active_score, candidate_score, delta: Double
        let flip: Int?
    }
    let kind: String
    let available: Bool
    let problem, active_revision, candidate_revision: String?
    let compared: Int
    let active_metrics, candidate_metrics, delta_metrics: [String: Double?]
    let threshold_flips: Flips?
    let top_movers: [Mover]
    let top_flips: [Mover]?

    var keys: [String] {
        Set(active_metrics.keys).union(candidate_metrics.keys).union(delta_metrics.keys).sorted()
    }
}

private struct ComparisonPanel: View {
    @Environment(AppState.self) private var appState
    let hasXY: Bool
    let forbidden: (String) -> Void
    @ViewState private var preferredKind = "import"
    private var kind: String { hasXY ? preferredKind : "import" }
    @ViewState private var comparison: Comparison?
    @ViewState private var problem: String?
    @ViewState private var retry = 0
    @ViewState private var flipsOnly = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                if hasXY {
                    Picker("Модель", selection: $preferredKind) {
                        Text("Импорт").tag("import")
                        Text("X/Y").tag("xy")
                    }
                    .pickerStyle(.segmented).labelsHidden()
                } else {
                    Text("Rank / Import").font(.headline)
                    Spacer()
                }
                Button("Обновить сравнение", systemImage: "arrow.clockwise") { retry += 1 }
                    .labelStyle(.iconOnly)
                    .help("Обновить сравнение")
            }
            if let problem {
                Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary)
            } else if let comparison, comparison.kind == kind {
                if comparison.available {
                    summary(comparison)
                    metricTable(comparison)
                    movers(comparison)
                } else {
                    HIGEmptyState("Сравнение недоступно", symbol: "square.stack.3d.up",
                                  message: comparison.problem ?? "Нет обученного чекпойнта в .trained/.")
                }
            } else {
                ProgressView("Сравнение моделей…").controlSize(.small)
            }
        }
        .padding(.horizontal, 4)
        .task(id: "\(kind)-\(retry)") {
            let target = kind
            comparison = nil
            flipsOnly = false
            problem = nil
            do {
                let response: Comparison = try await appState.client.get(
                    "/api/models/compare", query: [URLQueryItem(name: "kind", value: target)]
                )
                guard !Task.isCancelled else { return }
                guard response.kind == target else {
                    throw APIError(status: 200, message: "Сервер вернул сравнение другой модели.")
                }
                comparison = response
            } catch {
                guard !Task.isCancelled else { return }
                if (error as? APIError)?.status == 403 { forbidden(error.localizedDescription) }
                problem = error.localizedDescription
            }
        }
    }

    private func summary(_ value: Comparison) -> some View {
        VStack(alignment: .leading, spacing: 7) {
            Text("Сравнено изображений · \(value.compared)").font(.headline)
            LabeledContent("Активная", value: value.active_revision ?? "—")
            LabeledContent("Кандидат .trained/", value: value.candidate_revision ?? "—")
            if let flips = value.threshold_flips {
                HStack {
                    Text("Смена решения · \(flips.total)")
                    Spacer()
                    MetricPill("К импорту \(flips.to_recommended)", tint: .green)
                    MetricPill("Отказ \(flips.to_rejected)", tint: .red)
                }
            }
        }
        .textSelection(.enabled)
        .font(.callout.monospacedDigit())
    }

    private func metricTable(_ value: Comparison) -> some View {
        Grid(alignment: .trailing, horizontalSpacing: 12, verticalSpacing: 7) {
            GridRow {
                Text("Метрика").gridColumnAlignment(.leading)
                Text("Активная")
                Text(".trained/")
                Text("Δ")
            }
            .foregroundStyle(.secondary)
            Divider()
            ForEach(value.keys, id: \.self) { key in
                GridRow {
                    Text(key).frame(maxWidth: .infinity, alignment: .leading)
                        .lineLimit(2).help(key)
                    Text((value.active_metrics[key] ?? nil).map(decimal) ?? "—")
                    Text((value.candidate_metrics[key] ?? nil).map(decimal) ?? "—")
                    Text((value.delta_metrics[key] ?? nil).map { signed($0, digits: 4) } ?? "—")
                }
            }
        }
        .font(.caption.monospacedDigit())
        .textSelection(.enabled)
        .padding(12)
        .higContentCard()
    }

    private func movers(_ value: Comparison) -> some View {
        let rows = flipsOnly ? value.top_flips ?? [] : value.top_movers
        return VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Наибольшие изменения").font(.headline)
                Spacer()
                if value.top_flips?.isEmpty == false {
                    Toggle("Смена решения", isOn: $flipsOnly).controlSize(.small)
                }
            }
            if value.kind == "xy" {
                Text("Для каждого изображения показана ось с наибольшим изменением.")
                    .font(.caption).foregroundStyle(.secondary)
            }
            if rows.isEmpty {
                Text("Нет доступных изображений.").foregroundStyle(.secondary)
            }
            ForEach(rows, id: \.md5) { mover in
                Divider()
                HStack {
                    VStack(alignment: .leading, spacing: 2) {
                        if let id = mover.image_id {
                            Text("\(mover.gallery ?? "") #\(id)").lineLimit(1)
                        }
                        Text(mover.md5).font(.caption.monospaced()).foregroundStyle(.secondary)
                            .lineLimit(1).truncationMode(.middle).help(mover.md5)
                    }
                    Spacer()
                    if let flip = mover.flip, flip != 0 {
                        Image(systemName: flip > 0 ? "arrow.up.circle.fill" : "arrow.down.circle.fill")
                            .foregroundStyle(flip > 0 ? Color.green : Color.red)
                            .accessibilityLabel(flip > 0 ? "К импорту" : "Отказ")
                    }
                    Text("\(decimal(mover.active_score)) → \(decimal(mover.candidate_score))")
                    MetricPill(signed(mover.delta, digits: 3))
                }
                .font(.callout.monospacedDigit()).textSelection(.enabled)
            }
        }
    }
}
