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

    // Keep the stored values and the full VoiceOver labels independent of segment width.
    var title: String {
        switch self {
        case .result: "Прогноз"
        case .layers: "Слои"
        case .compare: "Сравнение"
        }
    }
}

private struct InferenceWorkspace: View {
    private static let galleryDefaultsKey = "monlearner.inference.gallery"
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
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
    @Environment(\.colorScheme) private var colorScheme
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

    private var compactAccessibility: Bool {
        isCompactPhone && typeSize.isAccessibilitySize
    }

    private var predictionMessage: String {
        hasXY ? "После расчёта здесь появятся оценки X и Y и рекомендация к импорту."
            : "После расчёта здесь появятся оценки Import и Rank."
    }

    var body: some View {
        GeometryReader { proxy in
            workspace(size: proxy.size)
        }
        .contentShape(Rectangle())
        .overlay {
            if targeted {
                RoundedRectangle(cornerRadius: 16)
                    .strokeBorder(Color.accentColor, lineWidth: 3)
                    .padding(4)
                    .allowsHitTesting(false)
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

    private func workspace(size: CGSize) -> some View {
        let inset: CGFloat = isCompactPhone ? 12 : 16
        let split = result != nil && !isCompactPhone && !typeSize.isAccessibilitySize
            && size.width >= 780 && size.height >= 440
        let narrow = split || isCompactPhone || size.width < 780
        let landscape = isCompactPhone && size.width >= 680 && size.width > size.height && typeSize < .xxLarge
        let spacing: CGFloat = isCompactPhone && result != nil ? 8 : 12
        let layout = split
            ? AnyLayout(HStackLayout(alignment: .top, spacing: 16))
            : AnyLayout(VStackLayout(spacing: spacing))
        // Keep the preview and details mounted as the inspector changes the available width.
        // In two columns only the details scroll. In one column the whole workspace scrolls.
        return ScrollViewReader { reader in
            ScrollView(split ? [] : .vertical) {
                VStack(spacing: spacing) {
                    if let result {
                        sourceBar
                        status
                        let ratio = CGFloat(result.image.height) / CGFloat(result.image.width)
                        let imageWidth = landscape
                            ? max(0, (size.width - 2 * inset - 12) / 2)
                            : max(0, size.width - 2 * inset)
                        let fit = imageWidth * ratio
                        let limit = max(150, size.height * (landscape ? 0.70 : 0.63))
                        layout {
                            preview(result, maxHeight: split ? nil : min(fit, limit), controlsBesideImage: landscape)
                                .frame(maxWidth: .infinity, maxHeight: split ? .infinity : nil)
                            VStack(spacing: spacing) {
                                if !landscape { tabPicker }
                                resultDetails(reader, narrow: narrow, split: split)
                            }
                            .frame(width: split ? min(460, max(352, size.width * 0.39)) : nil)
                        }
                    } else {
                        tabPicker
                        if tab == .result {
                            if !compactAccessibility { Spacer(minLength: 0) }
                            sourceSelection
                            if !compactAccessibility { Spacer(minLength: 0) }
                        } else {
                            sourceBar
                            status
                            details(reader, narrow: narrow)
                        }
                    }
                }
                .frame(maxWidth: .infinity, minHeight: max(0, size.height - 2 * inset), alignment: .top)
                .padding(inset)
            }
            #if os(iOS)
            .tint(HIGColor.link(in: colorScheme))
            #endif
        }
    }

    @ViewBuilder private func resultDetails(_ reader: ScrollViewProxy, narrow: Bool, split: Bool) -> some View {
        let panel = details(reader, narrow: narrow)
        let column = ScrollView(split ? .vertical : []) {
            panel.frame(maxWidth: .infinity, alignment: .leading)
        }
        #if os(iOS)
        // On iPhone the workspace is always the only scroll target, even in landscape.
        if UIDevice.current.userInterfaceIdiom == .phone { panel } else { column }
        #else
        column
        #endif
    }

    private var sourceSelection: some View {
        VStack(spacing: 20) {
            VStack(spacing: compactAccessibility ? 8 : 12) {
                if !compactAccessibility {
                    Image(systemName: "photo.badge.plus")
                        .font(.system(size: 44, weight: .medium))
                        .symbolRenderingMode(.hierarchical)
                        .foregroundStyle(Color.accentColor)
                        .symbolEffect(.bounce, value: !reduceMotion && targeted)
                        .accessibilityHidden(true)
                }
                #if os(macOS)
                Text("Перетащите изображение")
                    .font(.title2.bold())
                #elseif os(iOS)
                Text(compactAccessibility ? "Источник" : "Выберите изображение")
                    .font(.title2.bold())
                    .accessibilityLabel("Выберите изображение")
                    .accessibilityAddTraits(.isHeader)
                #endif
                Text(appState.sfw ? "В режиме SFW доступны только проверенные изображения general." : predictionMessage)
                    .font(.callout)
                    .foregroundStyle(.primary.opacity(0.82))
                    .fixedSize(horizontal: false, vertical: true)
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) { sourceButtons }.fixedSize()
                    HStack(spacing: 8) { sourceButtons }.labelStyle(.titleOnly).fixedSize()
                    VStack(spacing: 10) { sourceButtons }
                }
                .buttonStyle(.bordered)
                .disabled(request != nil)
                .padding(.top, compactAccessibility ? 0 : 4)
            }
            .multilineTextAlignment(.center)
            .frame(maxWidth: .infinity)
            .padding(.vertical, compactAccessibility ? 0 : (isCompactPhone ? 16 : 36))
            #if os(macOS)
            .padding(.horizontal, 16)
            .controlSize(.large)
            .background(HIGColor.controlBackground, in: RoundedRectangle(cornerRadius: 16))
            .overlay {
                RoundedRectangle(cornerRadius: 16)
                    .strokeBorder(Color.secondary.opacity(0.35), style: StrokeStyle(lineWidth: 1, dash: [6, 4]))
                    .allowsHitTesting(false)
            }
            #endif

            VStack(alignment: .leading, spacing: 8) {
                let heading = typeSize.isAccessibilitySize
                    ? AnyLayout(VStackLayout(alignment: .leading)) : AnyLayout(HStackLayout())
                heading {
                    Text("Monbooru").font(.headline)
                    if !typeSize.isAccessibilitySize { Spacer(minLength: 4) }
                    RuntimePill(refresh: refresh)
                }
                lookup
                    .disabled(request != nil)
            }
            status
        }
        .frame(maxWidth: 580)
    }

    private func details(_ reader: ScrollViewProxy, narrow: Bool) -> some View {
        VStack(spacing: 16) {
            switch tab {
            case .result:
                if let result {
                    PredictionSummary(prediction: result.prediction, hasXY: hasXY, compact: isCompactPhone)
                }
            case .layers:
                NetworkPanel(prediction: result?.prediction, hasXY: hasXY,
                             verticalDiagram: narrow) {
                    if isCompactPhone {
                        reader.scrollTo("inference.inspector", anchor: .top)
                    } else {
                        reader.scrollTo("inference.inspector")
                    }
                }
            case .compare:
                ComparisonPanel(hasXY: hasXY, forbidden: forbidden)
                    .frame(maxWidth: 780)
            }
            RuntimePill(refresh: refresh)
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

    private func actionLabel(_ title: LocalizedStringKey, icon: String) -> some View {
        Label(title, systemImage: icon)
            #if os(iOS)
            // The regular bordered style adds its own vertical insets.
            .frame(minWidth: 20, minHeight: 30)
            #endif
    }

    @ViewBuilder private var sourceButtons: some View {
        Button {
            predict { try await Upload.pasted() }
        } label: {
            actionLabel("Вставить", icon: "doc.on.clipboard")
        }
        .keyboardShortcut(focusedField == nil ? KeyboardShortcut("v", modifiers: .command) : nil)
        .help("Вставить изображение из буфера обмена (⌘V)")
        #if os(macOS)
        Button("Выбрать файл…", systemImage: "folder", action: chooseFile)
            .fixedSize()
            .help("Выбрать изображение на диске")
        #elseif os(iOS)
        PhotosPicker(selection: $photoItem, matching: .images, preferredItemEncoding: .current) {
            Label("Фото", systemImage: "photo.on.rectangle")
                .frame(minWidth: 20, minHeight: 30)
        }
        Button { importingFile = true } label: { actionLabel("Файлы", icon: "folder") }
        #endif
    }

    private var sourceBar: some View {
        Group {
            if isCompactPhone {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 6) {
                        sourceButtons
                        queryField.frame(minWidth: 132)
                        submit
                    }
                    .labelStyle(.iconOnly)
                    VStack(spacing: 8) {
                        HStack(spacing: 8) { sourceButtons }.labelStyle(.iconOnly)
                        lookup
                    }
                }
                .buttonStyle(.bordered)
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 10) {
                        lookup.frame(minWidth: 448)
                        Divider().frame(height: 20)
                        sourceButtons
                    }
                    HStack(spacing: 8) {
                        lookup
                        HStack { sourceButtons }.labelStyle(.iconOnly)
                    }
                }
            }
        }
        .frame(maxWidth: 1100)
        .disabled(request != nil)
    }

    @ViewBuilder private var lookup: some View {
        if isCompactPhone {
            if typeSize >= .xxLarge {
                VStack(spacing: 8) {
                    queryField
                    ViewThatFits(in: .horizontal) {
                        submit.fixedSize()
                        submit.labelStyle(.titleOnly)
                    }
                }
            } else {
                HStack(spacing: 8) {
                    queryField
                    submit.fixedSize()
                }
            }
        } else {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    galleryField.frame(width: 142)
                    queryField.frame(minWidth: 164)
                    submit.fixedSize()
                }
                VStack(spacing: 8) {
                    queryField
                    HStack { galleryField; submit }
                }
            }
        }
    }

    private var galleryField: some View {
        TextField("Галерея (любая)", text: $gallery,
                  prompt: Text("Галерея (любая)").foregroundStyle(HIGColor.detailText))
            .textFieldStyle(.roundedBorder)
            .focused($focusedField, equals: .gallery)
            .help("Искать только в указанной галерее Monbooru")
            .onSubmit { predict() }
    }

    private var queryField: some View {
        TextField("ID, MD5 или запрос Monbooru", text: $query,
                  prompt: Text("ID, MD5 или теги").foregroundStyle(HIGColor.detailText))
            .textFieldStyle(.roundedBorder)
            #if os(iOS)
            .frame(minHeight: 44)
            #endif
            .focused($focusedField, equals: .query)
            .help("Оставьте поле пустым для случайного изображения")
            .onSubmit { predict() }
    }

    private var submit: some View {
        Button {
            predict()
        } label: {
            actionLabel(query.isEmpty ? "Случайное" : "Рассчитать", icon: query.isEmpty ? "shuffle" : "play.fill")
        }
        .buttonStyle(.borderedProminent)
        .tint(HIGColor.filledAction)
    }

    private func preview(_ result: PredictionResult, maxHeight: CGFloat?, controlsBesideImage: Bool = false) -> some View {
        PreviewStage(result: result, hasXY: hasXY, loading: request != nil,
                     editing: focusedField != nil, maxImageHeight: maxHeight,
                     sideTabs: controlsBesideImage ? tabPicker : nil, forbidden: forbidden)
            .id(result.id)
    }

    @ViewBuilder private var status: some View {
        if request != nil {
            let layout = typeSize.isAccessibilitySize
                ? AnyLayout(VStackLayout()) : AnyLayout(HStackLayout())
            layout {
                HStack {
                    ProgressView().controlSize(.small)
                    Text("Расчёт прогноза…")
                }
                Button("Отменить", role: .cancel) { cancelPrediction() }
                    .keyboardShortcut(.cancelAction)
            }
        } else if let problem {
            Label(problem, systemImage: "exclamationmark.triangle")
                .font(.callout)
                .foregroundStyle(HIGColor.destructiveText)
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
                .textSelection(.enabled)
        }
    }

    private var tabSelection: Binding<InferenceTab> {
        Binding(get: { tab }, set: { choice in
            tab = choice
            UserDefaults.standard.set(choice.rawValue, forKey: "monlearner.inference.tab")
        })
    }

    @ViewBuilder private var tabPicker: some View {
        if typeSize.isAccessibilitySize {
            Picker("Раздел", selection: tabSelection) {
                ForEach(InferenceTab.allCases, id: \.self) {
                    Text($0.title).tag($0).accessibilityLabel($0.rawValue)
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
        } else {
            Picker("Раздел", selection: tabSelection) {
                ForEach(InferenceTab.allCases, id: \.self) { item in
                    Text(item.title).tag(item)
                        .accessibilityLabel(item.rawValue)
                        .help(item.rawValue)
                }
            }
            .higSegmentedPicker()
            .labelsHidden()
            .frame(maxWidth: 440)
        }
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
                // Inset only the badges. The heatmap raster and point sampling
                // stay registered to the full extent of the original image.
                let radius = min(9, max(6, min(size.width, size.height) / 28))
                let inset = radius + 3
                guard showPeaks, min(size.width, size.height) >= 2 * inset else { return }
                for peak in raster.peaks {
                    let center = CGPoint(
                        x: min(size.width - inset, max(inset, peak.center.x * size.width)),
                        y: min(size.height - inset, max(inset, peak.center.y * size.height))
                    )
                    let ring = Path(ellipseIn: CGRect(x: center.x - radius, y: center.y - radius,
                                                      width: 2 * radius, height: 2 * radius))
                    let tint: Color = peak.positive ? .green : .red
                    context.fill(ring, with: .color(.black.opacity(0.58)))
                    context.stroke(ring, with: .color(.black.opacity(0.25)), lineWidth: radius / 3)
                    context.stroke(ring, with: .color(tint), lineWidth: 1.5)
                    let sign = Text(peak.positive ? "+" : "−")
                        .font(.system(size: max(11, radius + 5), weight: .bold))
                        .foregroundStyle(.white)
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

private struct PreviewStage<SectionPicker: View>: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var sizeClass
    #endif
    let result: PredictionResult
    let hasXY: Bool
    let loading: Bool
    let editing: Bool
    let maxImageHeight: CGFloat?
    let sideTabs: SectionPicker?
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
        // Keep the tabs above the Home indicator without shrinking the photo.
        // AnyLayout preserves the preview's identity on rotation.
        let controlsBesideImage = sideTabs != nil
        let layout = controlsBesideImage ? AnyLayout(HStackLayout(spacing: 12)) : AnyLayout(VStackLayout(spacing: 8))
        layout {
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
                .frame(maxWidth: .infinity)
                .frame(height: maxImageHeight)
                .background(HIGColor.controlBackground, in: RoundedRectangle(cornerRadius: 12, style: .continuous))
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))

            if controlsBesideImage || (!loading && !availableHeads.isEmpty) {
                VStack(spacing: 8) {
                    if !loading && !availableHeads.isEmpty {
                        if isCompactPhone {
                            compactControls
                        } else {
                            controls
                        }
                        if visible { feedback }
                    }
                    if let sideTabs { sideTabs }
                }
                .frame(maxWidth: controlsBesideImage ? .infinity : nil)
                .fixedSize(horizontal: false, vertical: true)
            }
        }
        .onChange(of: visible) { UserDefaults.standard.set(visible, forKey: "monlearner.inference.heatmapVisible") }
        .onChange(of: opacity) { UserDefaults.standard.set(opacity, forKey: "monlearner.inference.opacity") }
        .onChange(of: edgeGuided) { UserDefaults.standard.set(edgeGuided, forKey: "monlearner.inference.edgeGuided") }
        .task(id: "\(visible && !loading && !availableHeads.isEmpty)-\(head)-\(retry)") {
            if visible && !loading && !availableHeads.isEmpty { await load() }
        }
    }

    private var compactControls: some View {
        VStack(spacing: 6) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) {
                    compactToggle(visibility).labelStyle(.iconOnly)
                    headPicker
                    compactLayerPicker
                }
                VStack(spacing: 6) {
                    headPicker
                    HStack {
                        compactToggle(visibility)
                        Spacer(minLength: 4)
                        compactLayerPicker
                    }
                }
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) {
                    compactToggle(lineArt)
                    compactToggle(peaks)
                    palette.fixedSize()
                    strength.frame(minWidth: 110)
                }
                .labelStyle(.iconOnly)
                VStack(spacing: 6) {
                    HStack(spacing: 6) {
                        compactToggle(lineArt)
                        compactToggle(peaks)
                        palette
                    }
                    .labelStyle(.iconOnly)
                    strength
                }
            }
        }
    }

    private func compactToggle<V: View>(_ control: V) -> some View {
        control
            #if os(iOS)
            .frame(minWidth: 44, minHeight: 44)
            .contentShape(Rectangle())
            #endif
    }

    private var compactLayerPicker: some View {
        Picker("Слой", selection: layerSelection) {
            ForEach(AttributionLayer.allCases, id: \.self) { item in
                Text(item.rawValue).tag(item).disabled(map?.values(item) == nil)
            }
        }
        .labelsHidden()
        .fixedSize()
        .disabled(!visible || map == nil)
        .frame(minHeight: 44)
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
        .higContentCard(cornerRadius: 12)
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

    @ViewBuilder private var palette: some View {
        if typeSize.isAccessibilitySize {
            Picker("Палитра", selection: $style) {
                Text("Яркая").tag(HeatmapStyle.vivid)
                Text("Фокус").tag(HeatmapStyle.spotlight)
            }
            .labelsHidden()
            .pickerStyle(.menu)
            #if os(iOS)
            .frame(minHeight: 44)
            #endif
            .disabled(!visible || map == nil)
            .help("В режиме «Фокус» участки со слабым влиянием затемняются")
        } else {
            Picker("Палитра", selection: $style) {
                Text("Яркая").tag(HeatmapStyle.vivid)
                Text("Фокус").tag(HeatmapStyle.spotlight)
            }
            .labelsHidden()
            .higSegmentedPicker()
            .disabled(!visible || map == nil)
            .help("В режиме «Фокус» участки со слабым влиянием затемняются")
        }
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

    @ViewBuilder private var headPicker: some View {
        if typeSize.isAccessibilitySize {
            Picker("Прогноз", selection: headSelection) {
                ForEach(displayedHeads, id: \.self) { target in
                    Text(target.title).tag(target).disabled(!availableHeads.contains(target))
                }
            }
            .pickerStyle(.menu)
            .labelsHidden()
            #if os(iOS)
            .frame(minHeight: 44)
            #endif
            .onChange(of: head) { visible = true }
        } else {
            Picker("Прогноз", selection: headSelection) {
                ForEach(displayedHeads, id: \.self) { target in
                    Text(target.title).tag(target).disabled(!availableHeads.contains(target))
                }
            }
            .higSegmentedPicker()
            .labelsHidden()
            .onChange(of: head) { visible = true }
        }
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

    private var feedbackFont: Font {
        #if os(macOS)
        .subheadline.monospacedDigit()
        #else
        .caption.monospacedDigit()
        #endif
    }

    private var strength: some View {
        HStack(spacing: 6) {
            Slider(value: $opacity, in: 0...1) { Text("Непрозрачность") }
                .labelsHidden()
                .frame(minWidth: 60, idealWidth: 90, maxWidth: isCompactPhone ? .infinity : 150)
            Text(percent(opacity, digits: 0))
                .font(feedbackFont)
                .fixedSize()
                .foregroundStyle(Color.primary.opacity(0.82))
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
                    .font(feedbackFont)
                    .foregroundStyle((value < 0 ? Color.red : Color.green).mix(with: .primary, by: 0.5))
                    .multilineTextAlignment(.center)
            } else {
                summary(map)
            }
        } else if let problem {
            HStack {
                Text(problem).foregroundStyle(HIGColor.detailText).font(.caption)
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
        .font(feedbackFont)
    }

    private func shares(_ map: PatchMap) -> some View {
        let staleNote = map.grid_cols < 48 ? " (перезапустите сервер для 48×48)" : ""
        return Text("\(map.grid_cols)×\(map.grid_rows)\(staleNote) · DINOv3 \(percent(map.dino_share)) · SigLIP 2 \(percent(map.siglip_share))")
            .foregroundStyle(map.grid_cols < 48 ? Color.orange.mix(with: .primary, by: 0.5) : Color.primary.opacity(0.82))
    }

    private var legend: some View {
        HStack(spacing: 8) {
            Label { Text("Повышает") } icon: {
                Image(systemName: "plus.circle.fill").foregroundStyle(.green).accessibilityHidden(true)
            }
            Label { Text("Снижает") } icon: {
                Image(systemName: "minus.circle.fill").foregroundStyle(.red).accessibilityHidden(true)
            }
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Зелёный плюс повышает оценку, красный минус снижает")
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
    @Environment(\.dynamicTypeSize) private var typeSize
    let prediction: Prediction
    let hasXY: Bool
    let compact: Bool

    var body: some View {
        VStack(alignment: .leading, spacing: compact ? 10 : 14) {
            let layout = typeSize >= .xxLarge
                ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8)) : AnyLayout(HStackLayout(spacing: 12))
            layout {
                Text(prediction.name)
                    .font(.headline)
                    .lineLimit(2)
                    .truncationMode(.middle)
                    .help(prediction.name)
                    .frame(maxWidth: .infinity, alignment: .leading)
                HStack(spacing: 10) {
                    if let page = prediction.page, let url = URL(string: page),
                       url.scheme == "https" || url.scheme == "http" {
                        Link(destination: url) {
                            Image(systemName: "arrow.up.right.square")
                                #if os(iOS)
                                .frame(minWidth: 44, minHeight: 44)
                                #else
                                .frame(minWidth: 22, minHeight: 22)
                                #endif
                                .contentShape(Rectangle())
                        }
                        .help("Открыть в Monbooru")
                        .accessibilityLabel("Открыть в Monbooru")
                    }
                    Button {
                        appState.inspect(prediction.inspected(sfwVerified: appState.sfw))
                    } label: {
                        Label("Инспектор", systemImage: "info.circle")
                            #if os(iOS)
                            .frame(minHeight: 30)
                            #endif
                    }
                    .buttonStyle(.bordered)
                }
                .layoutPriority(1)
            }
            if hasXY {
                layout {
                    if let x = prediction.x, let y = prediction.y {
                        plane(x: x, y: y).frame(width: 132, height: 132)
                    }
                    VStack(alignment: .leading, spacing: 14) {
                        if let x = prediction.x {
                            score("X", prediction.axes?.x ?? "X", x)
                        }
                        if let y = prediction.y {
                            score("Y", prediction.axes?.y ?? "Y", y)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(12)
                .higContentCard()
            }
            if let recommendation = prediction.recommendation {
                recommendationCard(recommendation)
            } else {
                Label(prediction.recommendation_error ?? "Модель импорта не загружена.",
                      systemImage: "info.circle")
                    .foregroundStyle(HIGColor.detailText)
            }
            Divider()
            metadata
        }
        .padding(.horizontal, 4)
    }

    private var fields: [(label: String, value: String)] {
        var rows: [(label: String, value: String)] = [
            ("Энкодер", "\(prediction.encoder_name) · \(prediction.image_size)×\(prediction.image_size)")
        ]
        if hasXY, let revision = prediction.model_revision {
            rows.append(("Версия X/Y", revision))
        }
        if let recommendation = prediction.recommendation {
            rows.append((hasXY ? "Версия импорта" : "Версия Rank / Import", recommendation.revision))
            if let architecture = recommendation.import_architecture {
                rows.append(("Архитектура", architecture))
            }
        }
        rows.append(("MD5", prediction.md5))
        return rows
    }

    private var metadata: some View {
        let rows = fields
        return ViewThatFits(in: .horizontal) {
            Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 7) {
                ForEach(rows.indices, id: \.self) { i in
                    GridRow {
                        Text(rows[i].label)
                        metadataValue(rows[i].value)
                    }
                }
            }
            .fixedSize()
            VStack(alignment: .leading, spacing: 10) {
                ForEach(rows.indices, id: \.self) { i in
                    VStack(alignment: .leading, spacing: 2) {
                        Text(rows[i].label)
                        metadataValue(rows[i].value)
                    }
                }
            }
        }
        .font(.caption.weight(.medium))
        .textSelection(.enabled)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func metadataValue(_ value: String) -> some View {
        Text(value)
            .font(.caption.monospaced())
            .fixedSize(horizontal: false, vertical: true)
    }

    private func score(_ axis: String, _ name: String, _ value: Double) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(name == axis ? axis : "\(axis) · \(name)")
                .foregroundStyle(.primary.opacity(0.82)).font(.subheadline)
            Text(signed(value)).font(.title.monospacedDigit().weight(.medium))
        }
    }

    private func recommendationCard(_ recommendation: Prediction.Recommendation) -> some View {
        let probability = recommendation.calibrated && recommendation.mode != "regression"
        let layout = typeSize >= .xxLarge
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 8))
            : AnyLayout(HStackLayout(alignment: .top, spacing: 12))
        return VStack(alignment: .leading, spacing: compact ? 8 : 12) {
            layout {
                MetricPill(recommendation.title, tint: HIGScoreColor.forCategory(recommendation.category),
                           monospaced: false)
                if let threshold = recommendation.threshold {
                    if typeSize < .xxLarge { Spacer(minLength: 0) }
                    Text("Порог \(recommendation.format(threshold))")
                        .font(.callout.monospacedDigit()).foregroundStyle(.primary.opacity(0.82))
                }
            }
            layout {
                metric(probability ? "Вероятность" : "Import", value: recommendation.format(recommendation.score),
                       deviation: recommendation.std)
                if let rank = recommendation.rank {
                    metric("Rank", value: signed(rank), deviation: recommendation.rank_std)
                }
            }
        }
        .padding(compact ? 10 : 12)
        .higContentCard()
    }

    private func metric(_ name: String, value: String, deviation: Double?) -> some View {
        let score = Text(value).font(.title2.monospacedDigit().weight(.semibold))
        return VStack(alignment: .leading, spacing: 3) {
            Text(name).font(.subheadline).foregroundStyle(.primary.opacity(0.82))
            if let deviation {
                let spread = Text("± \(decimal(deviation))")
                    .font(.caption.monospacedDigit()).foregroundStyle(.primary.opacity(0.82))
                if compact {
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .firstTextBaseline, spacing: 5) { score; spread }
                            .fixedSize()
                        VStack(alignment: .leading, spacing: 3) { score; spread }
                    }
                } else {
                    score
                    spread
                }
            } else {
                score
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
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
    @Environment(\.dynamicTypeSize) private var typeSize
    @ViewState private var metrics: RuntimeMetrics?
    @ViewState private var errorText: String?
    let refresh: Int

    @ViewBuilder private var summary: some View {
        let label = metrics?.summary ?? (errorText == nil ? "Очередь …" : "Метрики недоступны")
        if typeSize.isAccessibilitySize {
            Text(label)
                .font(.caption.monospacedDigit())
                .foregroundStyle(HIGColor.detailText)
                .fixedSize(horizontal: false, vertical: true)
        } else {
            MetricPill(label).lineLimit(1)
        }
    }

    var body: some View {
        summary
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
    @Environment(\.dynamicTypeSize) private var typeSize
    let prediction: Prediction?
    let hasXY: Bool
    let verticalDiagram: Bool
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
                    if typeSize.isAccessibilitySize {
                        Picker("Прогноз", selection: $preferredHead) {
                            ForEach(PredictionHead.allCases, id: \.self) { Text($0.title).tag($0) }
                        }
                        .pickerStyle(.menu).labelsHidden()
                        #if os(iOS)
                        .frame(minHeight: 44)
                        #endif
                        Spacer(minLength: 0)
                    } else {
                        Picker("Прогноз", selection: $preferredHead) {
                            ForEach(PredictionHead.allCases, id: \.self) { Text($0.title).tag($0) }
                        }
                        .higSegmentedPicker().labelsHidden()
                    }
                } else {
                    Text("Активации и веса").font(.headline)
                    Spacer()
                }
                Button { retry += 1 } label: {
                    Label("Обновить веса", systemImage: "arrow.clockwise")
                        .labelStyle(.iconOnly)
                        #if os(iOS)
                        // The regular bordered style adds 12 pt per side and 7 pt vertically.
                        .frame(minWidth: 20, minHeight: 30)
                        #endif
                }
                .buttonStyle(.bordered)
                .help("Обновить веса")
            }
            if let problem {
                Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(HIGColor.detailText)
            } else if weights == nil {
                ProgressView("Загрузка весов…").controlSize(.small)
            } else if stale {
                Label("Модель обновлена. Пересчитайте прогноз, чтобы сопоставить активации и веса.",
                      systemImage: "exclamationmark.triangle").foregroundStyle(Color.orange.mix(with: .primary, by: 0.5))
            } else if flow.weights.isEmpty {
                Text("Нет весов для этой модели.").foregroundStyle(HIGColor.detailText)
            }
            if flow.activations.isEmpty {
                Text(prediction == nil ? "Рассчитайте прогноз, чтобы увидеть активации." : "Нет активаций для этой модели.")
                    .foregroundStyle(HIGColor.detailText)
            }
            if !flow.nodes.isEmpty, prediction != nil || snapshot != nil {
                ModelArchitectureCanvas(flow: flow, compact: verticalDiagram, revealInspector: revealInspector)
                    .id(head)
            }
            if let snapshot, !stale {
                Text("Версия \(snapshot.revision)").font(.caption.monospaced())
                    .foregroundStyle(HIGColor.detailText).textSelection(.enabled)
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
    let compact: Bool
    let revealInspector: () -> Void
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.dynamicTypeSize) private var typeSize
    @ViewState private var selected: String?
    @ViewState private var member: String?

    var body: some View {
        let current = member.flatMap { flow.members.contains($0) ? $0 : nil } ?? flow.members.first
        let stages = flow.stages(member: current)
        let layers = stages.flatMap { $0 }.flatMap(\.layers)
        let names = layers.compactMap(\.name)
        let choice = selected.flatMap { names.contains($0) ? $0 : nil }
            ?? names.first(where: { flow.weights[$0] != nil && flow.activations[$0] != nil })
            ?? names.first(where: { flow.weights[$0] != nil || flow.activations[$0] != nil })
        let heading = typeSize >= .xxLarge
            ? AnyLayout(VStackLayout(alignment: .leading)) : AnyLayout(HStackLayout())
        heading {
            Label("Архитектура", systemImage: "point.3.connected.trianglepath.dotted").font(.headline)
            if typeSize < .xxLarge { Spacer(minLength: 0) }
            if flow.members.count > 1, let current {
                Picker("Участник", selection: Binding(get: { current }, set: { member = $0 })) {
                    ForEach(Array(flow.members.enumerated()), id: \.element) { index, id in
                        Text("Участник \(index + 1) из \(flow.members.count)").tag(id)
                    }
                }
                .pickerStyle(.menu).labelsHidden()
                #if os(iOS)
                .frame(minHeight: 44)
                .contentShape(Rectangle())
                #else
                .controlSize(.small)
                #endif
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
            heading {
                Text(layers.first(where: { $0.name == choice })?.label ?? "Слой").font(.headline)
                if typeSize < .xxLarge { Spacer(minLength: 0) }
                Text("Слой \(choice)").font(.caption.monospaced()).foregroundStyle(HIGColor.detailText).textSelection(.enabled)
            }
            .id("inference.inspector")
            VStack(alignment: .leading, spacing: 10) {
                if let activation = flow.activations[choice] {
                    TensorPanel(title: "Активации", tensor: activation, activation: true)
                }
                if let weight = flow.weights[choice] {
                    TensorPanel(title: "Веса", tensor: weight, activation: false)
                } else if flow.activations[choice] == nil {
                    Text("Для этого слоя нет значений.").foregroundStyle(HIGColor.detailText)
                }
            }
            .id(choice)
            .transition(.opacity)
        }
    }

    private func diagram(_ stages: [[ModelGraphNode]], choice: String?) -> some View {
        let gap: CGFloat = 20
        let inset: CGFloat = 3
        let count = CGFloat(max(1, stages.count))
        let accessibility = typeSize.isAccessibilitySize
        let pipeline = compact ? AnyLayout(VStackLayout(spacing: 24)) : AnyLayout(HStackLayout(spacing: gap))
        let parallel = compact && !accessibility
            ? AnyLayout(HStackLayout(spacing: 8))
            : AnyLayout(VStackLayout(spacing: compact ? 8 : 12))
        return pipeline {
            ForEach(stages.indices, id: \.self) { index in
                parallel {
                    ForEach(stages[index]) { node in
                        card(node, choice: choice)
                            .anchorPreference(key: NodeBounds.self, value: .bounds) { [node.id: $0] }
                    }
                }
                // Fit all stages when possible. Keep longer graphs scrollable
                // instead of squeezing the labels into illegible columns.
                .containerRelativeFrame(compact ? [] : .horizontal) { width, _ in
                    if typeSize >= .xxLarge { return 258 }
                    let available = width - 2 * inset - (count - 1) * gap
                    return min(184, max(148, floor(available / count)))
                }
            }
        }
        .backgroundPreferenceValue(NodeBounds.self) { bounds in
            GeometryReader { proxy in
                let frames = bounds.mapValues { proxy[$0] }
                links(frames)
            }
        }
        .padding(.horizontal, inset)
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
                    Text(node.detail).font(.caption).foregroundStyle(HIGColor.detailText)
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
                    Text("Вход · \(percent(share))").font(.caption.monospacedDigit().weight(.medium))
                        .foregroundStyle(.primary)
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
                    let parts = [layer.label, layer.detail].filter { !$0.isEmpty }
                    ViewThatFits(in: .horizontal) {
                        Text(parts.joined(separator: " · ")).fixedSize()
                        Text(parts.joined(separator: "\n"))
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .font(.caption).foregroundStyle(HIGColor.detailText)
                }
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(10)
        .background(tint.opacity(encoder ? 0.08 : 0.035), in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        .higContentCard(cornerRadius: 16)
    }

    private func layerRow(_ layer: ModelGraphNode.Layer, name: String, chosen: Bool) -> some View {
        let activation = flow.activations[name]
        let detail = layer.detail.isEmpty ? layer.width.map(String.init) ?? "" : layer.detail
        return VStack(alignment: .leading, spacing: 4) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 4) {
                    Text(layer.label).fontWeight(.medium)
                    Spacer(minLength: 0)
                    Text(detail).foregroundStyle(HIGColor.detailText)
                }
                VStack(alignment: .leading, spacing: 1) {
                    Text(layer.label).fontWeight(.medium)
                    Text(detail).foregroundStyle(HIGColor.detailText)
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
            .foregroundStyle(.primary)
            .frame(maxWidth: .infinity)
            .padding(.horizontal, 8)
            .padding(.vertical, 7)
            .background(color.opacity(0.13), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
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
    @Environment(\.accessibilityDifferentiateWithoutColor) private var differentiate
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.displayScale) private var displayScale
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .caption) private var activationWidth: CGFloat = 100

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
            let heading = Text(title).font(.headline)
            let shape = Text(tensor.shape.map(String.init).joined(separator: " × "))
                .font(.caption.monospacedDigit())
                .foregroundStyle(contrast == .increased ? Color.primary : HIGColor.detailText)
            ViewThatFits(in: .horizontal) {
                HStack {
                    heading
                    Spacer()
                    shape
                }
                VStack(alignment: .leading) {
                    heading
                    shape
                }
            }
            if tensor.grid.count == 2, !tensor.values.isEmpty,
               tensor.grid[0] > 0, tensor.grid[1] > 0,
               tensor.values.count / tensor.grid[0] == tensor.grid[1],
               tensor.values.count % tensor.grid[0] == 0 {
                let columns = activation ? min(64, tensor.values.count) : tensor.grid[1]
                let rows = (tensor.values.count - 1) / columns + 1
                heatGrid(tensor, rows: rows, columns: columns)
                let info = readout(rows: rows, columns: columns)
                ViewThatFits(in: .horizontal) {
                    HStack {
                        info
                        Spacer(minLength: 2)
                        limits
                    }
                    VStack(alignment: .leading) {
                        info
                        limits
                    }
                }
                .font(.caption.monospacedDigit())
                .fixedSize(horizontal: false, vertical: true)
                if activation { strongest }
            } else {
                Text("Нет данных слоя.").foregroundStyle(HIGColor.detailText)
            }
        }
        .padding(12)
        .higContentCard()
    }

    @ViewBuilder private func readout(rows: Int, columns: Int) -> some View {
        if let hover, tensor.values.indices.contains(hover) {
            let position = activation ? "№ \(hover + 1)" : weightPosition(hover, rows: rows, columns: columns)
            Text("\(position)  \(signed(tensor.values[hover], digits: 4))")
        } else if !activation, tensor.shape != tensor.grid {
            Text("Сетка \(rows) × \(columns)")
        } else {
            Text("RMS \(decimal(tensor.rms))")
        }
    }

    private var negative: Color { differentiate ? .orange : Color(red: 1, green: 0.18, blue: 0.34) }
    private var positive: Color { differentiate ? .blue : Color(red: 0, green: 0.78, blue: 0.52) }

    @ViewBuilder private var limits: some View {
        if let low = tensor.range.first, let high = tensor.range.last {
            ViewThatFits(in: .horizontal) {
                HStack {
                    bound(low)
                    Text("…")
                    bound(high)
                }
                VStack(alignment: .leading) {
                    HStack {
                        Text("От")
                        bound(low)
                    }
                    HStack {
                        Text("До")
                        bound(high)
                    }
                }
            }
        }
    }

    private func bound(_ value: Double) -> some View {
        let tint = value < 0 ? negative : positive
        return HStack(spacing: 4) {
            if differentiate && value != 0 {
                Canvas { context, size in
                    let rect = CGRect(origin: .zero, size: size)
                    context.fill(Path(rect), with: .color(tint))
                    if value < 0 {
                        var line = Path()
                        addDiagonal(to: &line, in: rect)
                        context.stroke(line, with: .color(.black), lineWidth: 1.5)
                    }
                }
                .frame(width: 11, height: 11)
                .accessibilityHidden(true)
            }
            Text(decimal(value))
                .foregroundStyle(contrast == .increased || value == 0 ? Color.primary : tint.mix(with: .primary, by: 0.5))
        }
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
        let size: GridItem.Size = typeSize.isAccessibilitySize ? .flexible() : .adaptive(minimum: activationWidth)
        return LazyVGrid(columns: [GridItem(size, spacing: 6)], alignment: .leading, spacing: 6) {
            ForEach(topIndices, id: \.self) { index in
                let value = tensor.values[index]
                let tint = value < 0 ? negative : positive
                Button {
                    hover = hover == index ? nil : index
                } label: {
                    Text("№\(index + 1)  \(signed(value))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.primary)
                        .padding(.horizontal, 8)
                        .padding(.vertical, 5)
                        .frame(maxWidth: .infinity)
                        .background(tint.opacity(hover == index ? 0.22 : 0.09), in: RoundedRectangle(cornerRadius: 10, style: .continuous))
                        #if os(iOS)
                        .frame(minHeight: 44)
                        .contentShape(Rectangle())
                        #endif
                }
                .buttonStyle(.plain)
            }
        }
        .accessibilityLabel("Самые сильные активации")
    }

    private func addDiagonal(to path: inout Path, in rect: CGRect) {
        let line = rect.insetBy(dx: rect.width * 0.18, dy: rect.height * 0.18)
        path.move(to: CGPoint(x: line.minX, y: line.maxY))
        path.addLine(to: CGPoint(x: line.maxX, y: line.minY))
    }

    private func selectionOutline(index: Int, columns: Int, width: CGFloat, height: CGFloat) -> (rect: CGRect, line: CGFloat) {
        let cell = CGRect(x: CGFloat(index % columns) * width, y: CGFloat(index / columns) * height,
                          width: width, height: height)
        // Reserve the cell's center for its color and diagonal. At low resolution both lines go outside.
        let scale = max(1, displayScale)
        let pixels = min(width, height) * scale
        let line = min(1, max(1, floor(pixels / 6)) / scale)
        let outset = pixels < 6 ? 2 * line : line
        // Snap both edges independently so a fractional cell width cannot consume a line of the outline.
        func snap(_ value: CGFloat) -> CGFloat { (value * scale).rounded() / scale }
        let left = snap(cell.minX), top = snap(cell.minY)
        let bounds = CGRect(x: left, y: top, width: snap(cell.maxX) - left, height: snap(cell.maxY) - top)
        return (bounds.insetBy(dx: -outset, dy: -outset), line)
    }

    private func heatGrid(_ tensor: Tensor, rows: Int, columns: Int) -> some View {
        #if os(iOS)
        let minimumHeight: CGFloat = 44
        #else
        let minimumHeight: CGFloat = 32
        #endif
        let hatch = differentiate
        let highContrast = contrast == .increased
        let low = negative, high = positive
        return GeometryReader { proxy in
            let width = proxy.size.width / CGFloat(columns)
            let height = proxy.size.height / CGFloat(rows)
            Canvas { context, _ in
                let limit = tensor.limit > 0 ? tensor.limit : 1
                var diagonals = Path()
                for (index, value) in tensor.values.enumerated() {
                    let rect = CGRect(x: CGFloat(index % columns) * width, y: CGFloat(index / columns) * height,
                                      width: width, height: height)
                    let level = asinh(4 * min(1, abs(value) / limit)) / asinh(4.0)
                    let color = value < 0 ? low : high
                    context.fill(Path(rect), with: .color(color.opacity(level)),
                                 style: FillStyle(antialiased: false))
                    if hatch && value < 0 { addDiagonal(to: &diagonals, in: rect) }
                }
                if hatch {
                    // Batch all marks. A light edge keeps the dark line visible on near-zero cells in dark mode.
                    let stroke = min(1.5, min(width, height) * (highContrast ? 0.32 : 0.23))
                    context.stroke(diagonals, with: .color(.white), lineWidth: stroke * 1.7)
                    context.stroke(diagonals, with: .color(.black), lineWidth: stroke)
                }
            }
            .background(Color.secondary.opacity(0.08))
            .clipShape(RoundedRectangle(cornerRadius: min(6, min(width, height) / 2)))
            .overlay(alignment: .topLeading) {
                if let hover, tensor.values.indices.contains(hover) {
                    let outline = selectionOutline(index: hover, columns: columns, width: width, height: height)
                    Rectangle()
                        .strokeBorder(.white, lineWidth: 2 * outline.line, antialiased: false)
                        .overlay {
                            Rectangle().strokeBorder(.black, lineWidth: outline.line, antialiased: false)
                        }
                        .frame(width: outline.rect.width, height: outline.rect.height)
                        .offset(x: outline.rect.minX, y: outline.rect.minY)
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
        .frame(height: min(170, max(minimumHeight, CGFloat(rows) * 8)))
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
    @Environment(\.dynamicTypeSize) private var typeSize
    let hasXY: Bool
    let forbidden: (String) -> Void
    @ViewState private var preferredKind = "import"
    private var kind: String { hasXY ? preferredKind : "import" }
    @ViewState private var comparison: Comparison?
    @ViewState private var problem: String?
    @ViewState private var retry = 0
    @ViewState private var flipsOnly = false

    private var rowLayout: AnyLayout {
        typeSize >= .xxLarge
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 6))
            : AnyLayout(HStackLayout(spacing: 8))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack {
                if hasXY {
                    if typeSize.isAccessibilitySize {
                        Picker("Модель", selection: $preferredKind) {
                            Text("Импорт").tag("import")
                            Text("X/Y").tag("xy")
                        }
                        .pickerStyle(.menu).labelsHidden()
                        #if os(iOS)
                        .frame(minHeight: 44)
                        #endif
                        Spacer(minLength: 0)
                    } else {
                        Picker("Модель", selection: $preferredKind) {
                            Text("Импорт").tag("import")
                            Text("X/Y").tag("xy")
                        }
                        .higSegmentedPicker().labelsHidden()
                    }
                } else {
                    Text("Rank / Import").font(.headline)
                    Spacer()
                }
                Button { retry += 1 } label: {
                    Label("Обновить сравнение", systemImage: "arrow.clockwise")
                        .labelStyle(.iconOnly)
                        #if os(iOS)
                        // The regular bordered style adds 12 pt per side and 7 pt vertically.
                        .frame(minWidth: 20, minHeight: 30)
                        #endif
                }
                .buttonStyle(.bordered)
                .help("Обновить сравнение")
            }
            if let problem {
                Label(problem, systemImage: "exclamationmark.triangle").foregroundStyle(HIGColor.detailText)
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
                rowLayout {
                    Text("Смена решения · \(flips.total)")
                    if typeSize < .xxLarge { Spacer(minLength: 0) }
                    MetricPill("К импорту \(flips.to_recommended)", tint: .green)
                    MetricPill("Отказ \(flips.to_rejected)", tint: .red)
                }
            }
        }
        .textSelection(.enabled)
        .font(.callout.monospacedDigit())
    }

    private func metricTable(_ value: Comparison) -> some View {
        let keys = value.keys
        return ViewThatFits(in: .horizontal) {
            Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 7) {
                GridRow {
                    Text("Метрика").gridColumnAlignment(.leading)
                    Text("Активная")
                    Text(".trained/")
                    Text("Δ")
                }
                .foregroundStyle(HIGColor.detailText)
                Divider()
                ForEach(keys, id: \.self) { key in
                    GridRow {
                        Text(key).frame(maxWidth: .infinity, alignment: .leading)
                        Text((value.active_metrics[key] ?? nil).map(decimal) ?? "—")
                        Text((value.candidate_metrics[key] ?? nil).map(decimal) ?? "—")
                        Text((value.delta_metrics[key] ?? nil).map { signed($0, digits: 4) } ?? "—")
                    }
                }
            }
            VStack(alignment: .leading, spacing: 6) {
                ForEach(keys, id: \.self) { key in
                    if key != keys.first { Divider() }
                    Text(key).fontWeight(.semibold)
                    LabeledContent("Активная", value: (value.active_metrics[key] ?? nil).map(decimal) ?? "—")
                    LabeledContent(".trained/", value: (value.candidate_metrics[key] ?? nil).map(decimal) ?? "—")
                    LabeledContent("Δ", value: (value.delta_metrics[key] ?? nil).map { signed($0, digits: 4) } ?? "—")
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
            rowLayout {
                Text("Наибольшие изменения").font(.headline)
                if typeSize < .xxLarge { Spacer(minLength: 0) }
                if value.top_flips?.isEmpty == false {
                    Toggle("Смена решения", isOn: $flipsOnly)
                }
            }
            if value.kind == "xy" {
                Text("Для каждого изображения показана ось с наибольшим изменением.")
                    .font(.caption).foregroundStyle(HIGColor.detailText)
            }
            if rows.isEmpty {
                Text("Нет доступных изображений.").foregroundStyle(HIGColor.detailText)
            }
            ForEach(rows, id: \.md5) { mover in
                Divider()
                rowLayout {
                    VStack(alignment: .leading, spacing: 2) {
                        if let id = mover.image_id {
                            Text("\(mover.gallery ?? "") #\(id)").lineLimit(1)
                        }
                        Text(mover.md5).font(.caption.monospaced()).foregroundStyle(HIGColor.detailText)
                            .lineLimit(1).truncationMode(.middle).help(mover.md5)
                    }
                    if typeSize < .xxLarge { Spacer(minLength: 0) }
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
