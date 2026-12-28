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

    let x, y: Double
    let axes: AxisNames
    let md5, name, encoder_name, model_revision: String
    let gallery, image_id, page, recommendation_error: String?
    let image_size: Int
    let preview: Data
    let recommendation: Recommendation?
    let activations: [String: [Tensor]]

    func revision(for head: PredictionHead) -> String? {
        head == .recommendation ? recommendation?.revision : model_revision
    }

    func heatmapRevision(for head: HeatmapHead) -> String? {
        switch head {
        case .x, .y: model_revision
        case .recommendation: recommendation?.revision
        case .rank: recommendation?.rank != nil ? recommendation?.revision : nil
        }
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
            previewURL: path, pageURL: page, modelScore: recommendation?.score,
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
    static func pasted() throws -> Self {
        guard let image = HIGClipboard.readImageData() else {
            throw APIError(status: 400, message: "В буфере обмена нет изображения.")
        }
        return try Self(name: image.name, data: image.data)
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

                detailsCompact
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
        }
    }

    private var detailsCompact: some View {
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
                    PredictionSummary(prediction: result.prediction)
                } else {
                    HIGEmptyState("Нет прогноза", symbol: "chart.xyaxis.line",
                                  message: "После расчёта здесь появятся оценки X и Y и рекомендация к импорту.")
                }
            case .layers:
                NetworkPanel(prediction: result?.prediction)
            case .compare:
                ComparisonPanel(forbidden: forbidden)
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
                predict { try Upload.pasted() }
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
                PreviewStage(result: result, loading: request != nil, editing: focusedField != nil, forbidden: forbidden)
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
            ScrollView {
                switch tab {
                case .result:
                    if let result {
                        PredictionSummary(prediction: result.prediction)
                    } else {
                        HIGEmptyState("Нет прогноза", symbol: "chart.xyaxis.line",
                                      message: "После расчёта здесь появятся оценки X и Y и рекомендация к импорту.")
                    }
                case .layers:
                    NetworkPanel(prediction: result?.prediction)
                case .compare:
                    ComparisonPanel(forbidden: forbidden)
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

    private func cubicSamples(_ start: Double, _ end: Double, _ count: Int) -> [CubicTap] {
        let first = Int(floor(start * Double(count)))
        let last = max(first, Int(ceil(end * Double(count))) - 1)
        let span = max(1.0, (end - start) * Double(count))
        let mult = count >= 192 ? 4.0 : count >= 96 ? 6.0 : 12.0
        let length = max(64, Int(min(1024, (span * mult).rounded())))
        func clampIdx(_ idx: Int) -> Int { min(last, max(first, idx)) }
        return (0..<length).map { index in
            let unit = (Double(index) + 0.5) / Double(length)
            let pos = (start + unit * (end - start)) * Double(count) - 0.5
            let base = Int(floor(pos))
            return CubicTap(
                i0: clampIdx(base - 1),
                i1: clampIdx(base),
                i2: clampIdx(base + 1),
                i3: clampIdx(base + 2),
                t: pos - Double(base)
            )
        }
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

    func raster(
        layer: AttributionLayer,
        guideImage: CGImage?,
        preserveLineArt: Bool
    ) async throws -> CGImage? {
        let values = values(layer) ?? combined
        let xs = cubicSamples(content_box[0], content_box[2], grid_cols)
        let ys = cubicSamples(content_box[1], content_box[3], grid_rows)
        let width = xs.count, height = ys.count
        var field = [Float](repeating: 0, count: width * height)
        var maxAbs: Float = 0

        // Stage 1: Monotonic C² Cubic B-Spline upsampling (silky smooth, zero diamond/ringing artifacts).
        for (yi, y) in ys.enumerated() {
            try Task.checkCancellation()
            let r0 = y.i0 * grid_cols, r1 = y.i1 * grid_cols, r2 = y.i2 * grid_cols, r3 = y.i3 * grid_cols
            let rowOffset = yi * width
            for (xi, x) in xs.enumerated() {
                let c0 = Self.bSpline(values[r0 + x.i0], values[r0 + x.i1], values[r0 + x.i2], values[r0 + x.i3], x.t)
                let c1 = Self.bSpline(values[r1 + x.i0], values[r1 + x.i1], values[r1 + x.i2], values[r1 + x.i3], x.t)
                let c2 = Self.bSpline(values[r2 + x.i0], values[r2 + x.i1], values[r2 + x.i2], values[r2 + x.i3], x.t)
                let c3 = Self.bSpline(values[r3 + x.i0], values[r3 + x.i1], values[r3 + x.i2], values[r3 + x.i3], x.t)
                let v = Self.bSpline(c0, c1, c2, c3, y.t)
                let sample = Float(max(-1.0, min(1.0, v)))
                field[rowOffset + xi] = sample
                maxAbs = max(maxAbs, abs(sample))
            }
        }

        // Normalize smoothly back after B-spline smoothing so peaks stay expressive without clipping.
        if maxAbs > 0.05 && maxAbs < 0.98 {
            let inv = min(1.35, 1.0 / maxAbs)
            for i in field.indices {
                if i.isMultiple(of: 4096) { try Task.checkCancellation() }
                field[i] = max(-1.0, min(1.0, field[i] * inv))
            }
        }

        try Task.checkCancellation()

        // Stage 2: Extract artwork luminance so dark ink / eyes / hair line-art never gets muddied over.
        let lum: [Float]? = preserveLineArt ? try guideImage.flatMap {
            try Self.extractLuminance(from: $0, width: width, height: height)
        } : nil

        try Task.checkCancellation()

        // Stage 3: Clean perceptual emerald/crimson watercolor wash (zero neon lime, zero dotted rings).
        var pixels = [UInt8](repeating: 0, count: width * height * 4)
        func toByte(_ v: Float) -> UInt8 { UInt8(clamping: Int((max(0, min(1, v)) * 255.0).rounded())) }
        for i in 0..<(width * height) {
            if i.isMultiple(of: 4096) { try Task.checkCancellation() }
            let v = field[i]
            let mag = abs(v)
            let soft = Self.smoothstep(0.06, 0.96, mag)
            if soft <= 0.002 { continue }
            let strength = pow(soft, 1.28)
            let peak = Self.smoothstep(0.42, 0.96, mag)

            var r: Float, g: Float, b: Float
            if v >= 0 {
                // Deep sea-teal -> rich emerald -> fresh luminous jade (never radioactive yellow-lime)
                r = 0.04 + 0.14 * peak
                g = 0.68 + 0.20 * peak
                b = 0.56 - 0.10 * peak
            } else {
                // Deep ruby -> rich crimson -> soft vivid coral-rose
                r = 0.86 + 0.12 * peak
                g = 0.16 + 0.14 * peak
                b = 0.30 + 0.04 * peak
            }

            // Preserve crisp dark line-art & facial details right through the colored glaze.
            var outAlpha = strength * 0.68
            if let lum {
                let l = lum[i]
                // Dark strokes (l < 0.38) stay crisp and dark instead of getting fogged over with bright paint
                let lineKeep = Self.smoothstep(0.06, 0.44, l)
                outAlpha *= (0.28 + 0.72 * lineKeep)
                let inkShade: Float = 0.45 + 0.55 * lineKeep
                r *= inkShade
                g *= inkShade
                b *= inkShade
            }

            let p = i * 4
            // Premultiplied RGBA
            pixels[p] = toByte(r * outAlpha)
            pixels[p + 1] = toByte(g * outAlpha)
            pixels[p + 2] = toByte(b * outAlpha)
            pixels[p + 3] = toByte(outAlpha)
        }
        try Task.checkCancellation()
        guard let provider = CGDataProvider(data: Data(pixels) as CFData),
              let space = CGColorSpace(name: CGColorSpace.sRGB) else { return nil }
        return CGImage(
            width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 32,
            bytesPerRow: width * 4, space: space,
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.premultipliedLast.rawValue),
            provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
        )
    }
}

private struct PatchOverlay: View {
    @ViewState private var raster: CGImage?
    let map: PatchMap
    let layer: AttributionLayer
    let guideImage: CGImage
    let preserveLineArt: Bool

    var body: some View {
        Canvas { context, size in
            if let raster {
                context.draw(Image(decorative: raster, scale: 1), in: CGRect(origin: .zero, size: size))
            }
        }
        .allowsHitTesting(false)
        .accessibilityHidden(true)
        .task(id: "\(map.head)|\(map.grid_rows)|\(layer.rawValue)|\(preserveLineArt)") {
            let image = try? await map.raster(layer: layer, guideImage: guideImage, preserveLineArt: preserveLineArt)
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
    let loading: Bool
    let editing: Bool
    let forbidden: (String) -> Void
    @ViewState private var visible = UserDefaults.standard.bool(forKey: "monlearner.inference.heatmapVisible")
    @ViewState private var head: HeatmapHead = HeatmapHead(rawValue: UserDefaults.standard.string(forKey: "monlearner.inference.head") ?? "") ?? .x
    @ViewState private var preferredLayer: AttributionLayer = AttributionLayer(rawValue: UserDefaults.standard.string(forKey: "monlearner.inference.layer") ?? "") ?? .combined
    @ViewState private var opacity: Double = {
        let saved = UserDefaults.standard.object(forKey: "monlearner.inference.opacity") as? Double
        return saved ?? 0.72
    }()
    @ViewState private var edgeGuided: Bool = UserDefaults.standard.object(forKey: "monlearner.inference.edgeGuided") as? Bool ?? true
    @ViewState private var maps: [HeatmapHead: PatchMap] = [:]
    @ViewState private var problem: String?
    @ViewState private var retry = 0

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
                        PatchOverlay(map: map, layer: layer, guideImage: result.image, preserveLineArt: edgeGuided)
                            .id("\(head.rawValue)|\(layer.rawValue)|\(edgeGuided)")
                            .opacity(opacity)
                    }
                }
                .accessibilityLabel(result.prediction.name)
                .frame(maxWidth: .infinity, minHeight: isCompactPhone ? 240 : nil, maxHeight: isCompactPhone ? 360 : .infinity)
                .overlay(alignment: .bottom) {
                    if !loading && !isCompactPhone { controls.padding(.bottom, 8) }
                }
            if !loading && isCompactPhone {
                compactControls
            }
            if visible && !loading { feedback }
        }
        .padding(8)
        .onChange(of: visible) { UserDefaults.standard.set(visible, forKey: "monlearner.inference.heatmapVisible") }
        .onChange(of: head) { UserDefaults.standard.set(head.rawValue, forKey: "monlearner.inference.head") }
        .onChange(of: opacity) { UserDefaults.standard.set(opacity, forKey: "monlearner.inference.opacity") }
        .onChange(of: edgeGuided) { UserDefaults.standard.set(edgeGuided, forKey: "monlearner.inference.edgeGuided") }
        .task(id: "\(visible && !loading)-\(head)-\(retry)") {
            if visible && !loading { await load() }
        }
    }

    private var compactControls: some View {
        VStack(spacing: 8) {
            HStack(spacing: 8) {
                Picker("Прогноз", selection: $head) {
                    ForEach(HeatmapHead.allCases, id: \.self) { target in
                        Text(target.title).tag(target).disabled(result.prediction.heatmapRevision(for: target) == nil)
                    }
                }
                .pickerStyle(.segmented)
                .labelsHidden()
                .onChange(of: head) { visible = true }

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
                refinementToggles.labelStyle(.iconOnly)
                Slider(value: $opacity, in: 0...1) { Text("Непрозрачность") }
                    .labelsHidden()
                    .disabled(!visible || map == nil)
                Text(percent(opacity, digits: 0))
                    .font(.caption.monospacedDigit())
                    .frame(width: 38, alignment: .trailing)
                    .foregroundStyle(.secondary)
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
                HStack(spacing: 8) {
                    visibility
                    refinementToggles
                    strength
                }
                .labelStyle(.iconOnly)
            }
        }
        .controlSize(.small)
        .padding(.horizontal, 12).padding(.vertical, 7)
        .floatingGlassChrome(in: Capsule())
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

    private var refinementToggles: some View {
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
        let available = HeatmapHead.allCases.filter { result.prediction.heatmapRevision(for: $0) != nil }
        guard !available.isEmpty else { visible = false; return }
        if !visible {
            head = available[0]
            visible = true
        } else if let idx = available.firstIndex(of: head), idx + 1 < available.count {
            head = available[idx + 1]
        } else {
            visible = false
        }
    }

    private var selectors: some View {
        Group {
            Picker("Прогноз", selection: $head) {
                ForEach(HeatmapHead.allCases, id: \.self) { target in
                    Text(target.title).tag(target).disabled(result.prediction.heatmapRevision(for: target) == nil)
                }
            }
            .pickerStyle(.segmented).fixedSize()
            .onChange(of: head) { visible = true }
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
        } else if let problem {
            HStack {
                Text(problem).foregroundStyle(.secondary).font(.caption)
                Button("Повторить") { retry += 1 }.controlSize(.small)
            }
        } else {
            ProgressView("Расчёт карты влияния…").controlSize(.small)
        }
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
        guard let revision = result.prediction.heatmapRevision(for: target), !revision.isEmpty else {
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
            HStack(spacing: 24) {
                plane.frame(width: 142, height: 142)
                VStack(alignment: .leading, spacing: 14) {
                    score("X", prediction.axes.x, prediction.x)
                    score("Y", prediction.axes.y, prediction.y)
                }
                Spacer(minLength: 0)
            }
            .padding(12)
            .higContentCard()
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
                LabeledContent("Версия X/Y", value: prediction.model_revision)
                if let recommendation = prediction.recommendation {
                    LabeledContent("Версия импорта", value: recommendation.revision)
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
                Text("Импорт").font(.headline)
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
                    Text(recommendation.format(rank)).font(.title3.weight(.semibold)).foregroundStyle(.purple)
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

    private var plane: some View {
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
            let x = mid + min(10, max(-10, prediction.x)) * side / 20
            let y = mid - min(10, max(-10, prediction.y)) * side / 20
            let dot = Path(ellipseIn: CGRect(x: x - 5, y: y - 5, width: 10, height: 10))
            context.fill(dot, with: .color(.accentColor))
            context.stroke(dot, with: .color(.primary.opacity(0.5)))
        }
        .accessibilityLabel("Плоскость X и Y от −10 до +10")
        .accessibilityValue("X \(signed(prediction.x)), Y \(signed(prediction.y))")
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

    var title: String {
        if let operation { return "\(name) · \(operation)" }
        return name
    }
}

private struct ModelWeights: Decodable, Sendable {
    struct Snapshot: Decodable, Sendable {
        let revision: String
        let layers: [String: [Tensor]]
    }
    let xy, recommender: Snapshot?
    private enum CodingKeys: String, CodingKey {
        case xy, recommender = "import"
    }
}

private struct NetworkPanel: View {
    @Environment(AppState.self) private var appState
    let prediction: Prediction?
    @ViewState private var head = PredictionHead(rawValue: UserDefaults.standard.string(forKey: "monlearner.inference.networkHead") ?? "") ?? .x
    @ViewState private var weights: ModelWeights?
    @ViewState private var problem: String?
    @ViewState private var retry = 0

    private var snapshot: ModelWeights.Snapshot? {
        head == .recommendation ? weights?.recommender : weights?.xy
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Picker("Прогноз", selection: $head) {
                    ForEach(PredictionHead.allCases, id: \.self) { Text($0.title).tag($0) }
                }
                .pickerStyle(.segmented).labelsHidden()
                Button("Обновить веса", systemImage: "arrow.clockwise") { retry += 1 }
                    .labelStyle(.iconOnly)
                    .help("Обновить веса")
            }
            if let layers = prediction?.activations[head.rawValue], !layers.isEmpty {
                TensorPanel(title: "Активации", layers: layers, activation: true)
                    .id(head)
            } else {
                Text(prediction == nil ? "Рассчитайте прогноз, чтобы увидеть активации." : "Нет активаций для этой модели.")
                    .foregroundStyle(.secondary)
            }
            Divider()
            if let problem {
                Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary)
            } else if weights == nil {
                ProgressView("Загрузка весов…").controlSize(.small)
            } else if let snapshot, let layers = snapshot.layers[head.rawValue], !layers.isEmpty {
                if let revision = prediction?.revision(for: head), revision != snapshot.revision {
                    Label("Модель обновлена. Пересчитайте прогноз, чтобы сопоставить активации и веса.",
                          systemImage: "exclamationmark.triangle").foregroundStyle(.orange)
                } else {
                    TensorPanel(title: "Веса", layers: layers, activation: false)
                        .id(head)
                    Text("Версия \(snapshot.revision)").font(.caption.monospaced())
                        .foregroundStyle(.secondary).textSelection(.enabled)
                }
            } else {
                Text("Нет весов для этой модели.").foregroundStyle(.secondary)
            }
        }
        .padding(.horizontal, 4)
        .onChange(of: head) { UserDefaults.standard.set(head.rawValue, forKey: "monlearner.inference.networkHead") }
        .task(id: retry) {
            weights = nil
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

private struct TensorPanel: View {
    let title: String
    let layers: [Tensor]
    let activation: Bool
    @ViewState private var selected = 0
    @ViewState private var hover: Int?

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text(title).font(.headline)
                Spacer()
                Picker("Слой", selection: $selected) {
                    ForEach(layers.indices, id: \.self) { index in
                        Text(layers[index].title).tag(index)
                    }
                }
                .labelsHidden()
                .onChange(of: selected) { hover = nil }
            }
            if layers.indices.contains(selected) {
                let tensor = layers[selected]
                if tensor.grid.count == 2, !tensor.values.isEmpty,
                   tensor.grid[0] > 0, tensor.grid[1] > 0,
                   tensor.values.count / tensor.grid[0] == tensor.grid[1],
                   tensor.values.count % tensor.grid[0] == 0 {
                    let columns = activation ? min(64, tensor.values.count) : tensor.grid[1]
                    let rows = (tensor.values.count - 1) / columns + 1
                    heatGrid(tensor, rows: rows, columns: columns)
                    HStack {
                        if let hover, tensor.values.indices.contains(hover) {
                            Text("№ \(hover + 1) · \(decimal(tensor.values[hover]))")
                        } else {
                            Text(tensor.shape.map(String.init).joined(separator: " × "))
                            if !activation, tensor.shape != tensor.grid {
                                Text("· сетка \(rows) × \(columns)")
                            }
                        }
                        Spacer()
                        if let low = tensor.range.first, let high = tensor.range.last {
                            Text("Мин. \(decimal(low))").foregroundStyle(.red)
                            Text("Макс. \(decimal(high))").foregroundStyle(.green)
                        }
                    }
                    .font(.caption.monospacedDigit())
                } else {
                    Text("Нет данных слоя.").foregroundStyle(.secondary)
                }
            }
        }
        .padding(12)
        .higContentCard()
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
                    let color = value < 0 ? Color.red : Color.green
                    context.fill(Path(rect), with: .color(color.opacity(min(1, abs(value) / limit))),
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
    let forbidden: (String) -> Void
    @ViewState private var kind = "import"
    @ViewState private var comparison: Comparison?
    @ViewState private var problem: String?
    @ViewState private var retry = 0
    @ViewState private var flipsOnly = false

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                Picker("Модель", selection: $kind) {
                    Text("Импорт").tag("import")
                    Text("X/Y").tag("xy")
                }
                .pickerStyle(.segmented).labelsHidden()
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
