#if os(macOS)
import AppKit
private typealias PlatformColor = NSColor
private typealias PlatformFont = NSFont
#elseif os(iOS)
import UIKit
import simd
private typealias PlatformColor = UIColor
private typealias PlatformFont = UIFont
#endif
import Metal
import MonLearnerCore
import SceneKit
import SwiftUI

// MARK: - Wire formats

private struct MapRating: Decodable, Sendable {
    let image_id, md5: String
    let x, y, import_score, rank: Double?
    let gallery, name, phash, timestamp, rating: String?
    let label: Int?

    var image: MapImage { MapImage(imageID: image_id, md5: md5, gallery: gallery, rating: rating) }

    func scores(_ prediction: MapImport.Prediction?) -> (importScore: Double?, rank: Double?) {
        (prediction?.score ?? import_score, prediction?.rank ?? rank)
    }

    func position(hasXY: Bool, model: MapImport?) -> SIMD2<Double>? {
        if let x, let y, x.isFinite, y.isFinite {
            return hasXY ? SIMD2(x, y) : SIMD2(MapImport.bounded(x), MapImport.bounded(y))
        }
        guard !hasXY else { return nil }
        let scores = scores(model?.prediction(for: md5))
        guard let x = x ?? scores.importScore, let y = y ?? scores.rank, x.isFinite, y.isFinite else { return nil }
        return SIMD2(MapImport.bounded(x), MapImport.bounded(y))
    }
}

private struct MapData: Decodable, Sendable {
    var ratings: [MapRating]
    let axes, model_axes: Axes?
    let has_xy: Bool?
    let total, gallery_count: Int?
    let warning: String?
    let recommendations: MapImport?
}

private struct MapImport: Decodable, Sendable {
    struct Prediction: Decodable, Sendable {
        let score: Double
        let std: Double?
        let rank: Double?
        let rank_std: Double?
        let category: String
    }

    let available: Bool
    let has_rank: Bool?
    let mode, model_revision, problem: String?
    let threshold: Double?
    let score_range, uncertainty: [Double]?
    let predictions: [String: Prediction]?

    var hasRank: Bool {
        guard available else { return false }
        if has_rank == true { return true }
        return predictions?.values.contains { $0.rank?.isFinite == true } == true
    }

    func prediction(for md5: String) -> Prediction? {
        available ? predictions?[md5] : nil
    }

    func depth(_ score: Double?) -> Double {
        guard available, let score, score.isFinite else { return 0 }
        let range = score_range ?? (mode == "regression" ? [-10.0, 10.0] : [0.0, 1.0])
        guard range.count == 2, range[1] > range[0] else { return 0 }
        return Self.bounded((score - range[0]) / (range[1] - range[0]) * 20 - 10)
    }

    static func bounded(_ value: Double) -> Double {
        guard value.isFinite else { return 0 }
        return max(-10, min(10, value))
    }
}

private struct SemanticQuery: Sendable, Equatable {
    let query: String
    let negative_query: String?
}

private struct SemanticRequest: Encodable, Sendable {
    let query: String
    let negative_query: String?
    let candidate_md5s: [String]
    let top_k = 100
}

private struct SemanticSearchResult: Decodable, Sendable {
    struct Hit: Decodable, Sendable {
        let md5: String
        let score: Double
    }
    let available: Bool
    let problem: String?
    let scores: [String: Double]
    let ranked: [Hit]
}

private struct TasteVocabularyResult: Decodable, Sendable {
    struct Concept: Decodable, Sendable {
        let positive, negative: String
        let x_corr, y_corr, import_corr: Double?
        let support: Int
    }
    let available: Bool
    let problem: String?
    let coverage: Int
    let concepts: [Concept]
}

private enum DiscoveryAxis: String, Codable, CaseIterable, Sendable {
    case recommendation = "import", x, y, difference = "x-y"
    var head: String { self == .recommendation ? "import" : "xy" }

    func title(_ axes: Axes) -> String {
        switch self {
        case .recommendation: "Импорт"
        case .x: axes.styleAxisTitle
        case .y: axes.qualityAxisTitle
        case .difference: "X − Y · \(axes.x) − \(axes.y)"
        }
    }
}

private struct DiscoveryRequest: Encodable, Sendable {
    let head: String
    let axis: DiscoveryAxis
}

private struct AxisRequest: Encodable, Sendable {
    let head: String
    let axis: DiscoveryAxis
    let axis_id: String
    let direction: Int
}

private struct ConceptImage: Decodable, Sendable {
    let md5: String
    let image_id, gallery, preview_url, page, artist, rating: String?
    let projection, score, similarity: Double?

    var image: MapImage {
        MapImage(imageID: image_id, md5: md5, gallery: gallery, rating: rating, preview: preview_url, page: page)
    }
}

private struct ConceptAxis: Decodable, Sendable {
    struct Tag: Decodable, Sendable, Identifiable {
        let tag, category: String
        var id: String { "\(category):\(tag)" }
        let log_odds: Double
        let top_count, bottom_count, artists: Int
        let heldout_consistent: Bool?
    }
    let axis_id, label_status: String
    let index: Int
    let variance_ratio, dino_share, siglip_share: Double
    let score_corr: Double?
    let steerable: Bool
    let positive_tags, negative_tags: [Tag]
    let positive_exemplars, negative_exemplars: [ConceptImage]
}

private struct BlindSpotCluster: Decodable, Sendable {
    let cluster_id, count: Int
    let mae, overall_mae, signed_bias: Double
    let replicated: Bool
    let eval_mae, eval_bias: Double?
    let exemplars: [ConceptImage]
}

private struct ConceptDiscoveryResult: Decodable, Sendable {
    struct Shares: Decodable, Sendable {
        let dino, siglip: Double
        let xy, rating: Double?
    }
    let available: Bool
    let problem, revision: String?
    let head: String
    let axis: DiscoveryAxis
    let analyzed: Int
    let global_r2, mean_grad_cosine, effective_rank: Double?
    let encoder_share: Shares
    let axes: [ConceptAxis]
    let blind_spots: [BlindSpotCluster]
}

private struct ConceptAxisSearchResult: Decodable, Sendable {
    let available: Bool
    let problem: String?
    let axis_id: String
    let direction: Int
    let results: [ConceptImage]
}

private struct MapImage: Hashable, Sendable {
    let imageID: String?
    let md5: String
    let gallery: String?
    var rating: String?
    var preview: String?
    var page: String?

    var title: String { imageID.map { "#\($0)" } ?? String(md5.prefix(8)) }
    var thumbnail: String? { preview ?? path("thumbnail") }

    func path(_ kind: String) -> String? {
        guard let imageID else { return nil }
        if let gallery, gallery == "default" || gallery == "streaming" {
            return "/api/import-outliers/\(kind)/\(imageID)/\(md5)?gallery=\(gallery)"
        }
        return "/api/map/\(kind)/\(imageID)/\(md5)"
    }

    // Map and concept responses can omit rating. Check only the selected point
    // or a strip of exemplars, matching the gallery, image ID and digest.
    private struct RatingLookup: Decodable, Sendable {
        struct Row: Decodable, Sendable {
            let id, md5, gallery: String
            let rating: String?
        }
        let results: [Row]
    }

    static func verifyGeneral(_ images: [MapImage], client: APIClient) async -> Set<MapImage> {
        let missing = images.filter { $0.rating == nil && $0.imageID != nil && $0.thumbnail != nil }
        var verified = Set<MapImage>()
        for (gallery, group) in Dictionary(grouping: missing, by: { $0.gallery ?? "" }) {
            for name in gallery.isEmpty ? ["default", "streaming"] : [gallery] {
                let pending = group.filter { !verified.contains($0) }
                for start in stride(from: 0, to: pending.count, by: 40) {
                    guard !Task.isCancelled else { return [] }
                    let batch = pending.dropFirst(start).prefix(40)
                    let query = batch.map { "md5:\($0.md5)" }.joined(separator: " OR ")
                    guard let reply: RatingLookup = try? await client.get("/api/viewer/search", query: [
                        URLQueryItem(name: "gallery", value: name),
                        URLQueryItem(name: "q", value: query),
                        URLQueryItem(name: "max_rating", value: "general"),
                        URLQueryItem(name: "limit", value: String(batch.count)),
                    ]) else { continue }
                    for image in batch where reply.results.contains(where: {
                        $0.rating == "general" && $0.gallery == name && $0.id == image.imageID && $0.md5 == image.md5
                    }) {
                        verified.insert(image)
                    }
                }
            }
        }
        return verified
    }

    func resolved(using verified: Set<MapImage>) -> MapImage {
        guard rating == nil, verified.contains(self) else { return self }
        var image = self
        image.rating = "general"
        return image
    }

    @MainActor
    func inspection(in app: AppState, prediction: Double? = nil, rank: Double? = nil, label: Int? = nil) -> InspectedImage? {
        guard !app.isTogglingSfw, !app.sfw || rating == "general", let thumbnail else { return nil }
        return InspectedImage(
            md5: md5, imageID: imageID ?? title, gallery: gallery ?? "",
            previewURL: thumbnail, originalURL: path("image"), pageURL: page,
            rating: rating, modelScore: prediction, modelRank: rank, label: label, sfwVerified: rating == "general"
        )
    }

    @MainActor
    func inspect(in app: AppState, prediction: Double? = nil, rank: Double? = nil, label: Int? = nil) {
        if let item = inspection(in: app, prediction: prediction, rank: rank, label: label) { app.inspect(item) }
    }
}

private func metric(_ value: Double?) -> String {
    value?.formatted(.number.precision(.fractionLength(0...3))) ?? "—"
}

private func percent(_ value: Double) -> String {
    value.formatted(.percent.precision(.fractionLength(0...1)))
}

// MARK: - Map session

private enum MapMode: String, CaseIterable {
    case flat, space, concepts

    var shortTitle: String {
        switch self {
        case .flat: "2D"
        case .space: "3D"
        case .concepts: "Концепты"
        }
    }

    var title: String {
        switch self {
        case .flat: "2D Карта"
        case .space: "3D Пространство"
        case .concepts: "Концепты"
        }
    }
}

private enum MapDataset: String, CaseIterable {
    case manual, recommender, gallery

    var title: String {
        switch self {
        case .manual: "Ручные оценки"
        case .recommender: "Рекомендатель"
        case .gallery: "Галерея default"
        }
    }

    var path: String {
        switch self {
        case .manual: "/api/map"
        case .recommender: "/api/map/recommender"
        case .gallery: "/api/map/default"
        }
    }
}

private enum MapHeightAxis: String, CaseIterable, Sendable {
    case importScore = "import"
    case rank = "rank"

    var title: String {
        switch self {
        case .importScore: "Import"
        case .rank: "Rank"
        }
    }

    var axisLabel: String {
        switch self {
        case .importScore: "Z · Import"
        case .rank: "Z · Rank"
        }
    }
}

private enum MapColor: String, CaseIterable, Sendable {
    case recommendation, label, semantic, density

    func title(hasXY: Bool) -> String {
        switch self {
        case .recommendation: "Рекомендация (Z)"
        case .label: "Метка (import/no_import)"
        case .semantic: "Семантический поиск"
        case .density: hasXY ? "Плотность / X−Y" : "Плотность / разность"
        }
    }
}

private extension View {
    func mapIconTarget() -> some View {
        self
            .labelStyle(.iconOnly)
            #if os(iOS)
            .dynamicTypeSize(...DynamicTypeSize.accessibility1)
            #endif
            .mapControlTarget()
    }

    func mapControlTarget() -> some View {
        self
            #if os(iOS)
            .frame(minWidth: 44, minHeight: 44)
            #else
            .frame(minWidth: 26, minHeight: 26)
            #endif
    }
}

private struct FloatingHUDChrome: ViewModifier {
    let vertical: Bool

    func body(content: Content) -> some View {
        if vertical {
            content.floatingGlassChrome(in: RoundedRectangle(cornerRadius: 16, style: .continuous))
        } else {
            content.floatingGlassChrome(in: Capsule())
        }
    }
}

private struct MapProgress: View {
    let title: LocalizedStringKey

    var body: some View {
        ProgressView {
            Text(title)
                .foregroundStyle(HIGColor.detailText)
                .multilineTextAlignment(.center)
        }
    }
}

public struct MapConceptsView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var mode = MapMode(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.map.mode") ?? ""
    ) ?? .flat
    @ViewState private var dataset = MapDataset(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.map.dataset") ?? ""
    ) ?? .manual
    @ViewState private var axis = DiscoveryAxis(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.map.axis") ?? ""
    ) ?? .recommendation
    @ViewState private var refreshID = UUID()

    public init() {}

    private var hasXY: Bool { appState.config?.hasXY == true }
    private var effectiveDataset: MapDataset { !hasXY && dataset == .manual ? .recommender : dataset }

    public var body: some View {
        // Replacing the whole session also removes outstanding popovers, native scenes,
        // image views and their structured tasks in the same SFW update.
        if appState.isTogglingSfw {
            MapProgress(title: "Изменение режима SFW…")
        } else {
            MapSession(
                mode: $mode,
                dataset: Binding(get: { effectiveDataset }, set: { dataset = $0 }),
                axis: $axis,
                refresh: {
                    if appState.selectedSection == .map { appState.clearInspector() }
                    refreshID = UUID()
                }
            )
            .id("\(appState.sfwNonce)|\(appState.serverURLString)|\(effectiveDataset.rawValue)|\(hasXY)|\(refreshID)")
            .onChange(of: mode) { UserDefaults.standard.set(mode.rawValue, forKey: "monlearner.map.mode") }
            .onChange(of: dataset) { UserDefaults.standard.set(dataset.rawValue, forKey: "monlearner.map.dataset") }
            .onChange(of: axis) { UserDefaults.standard.set(axis.rawValue, forKey: "monlearner.map.axis") }
        }
    }
}

private struct MapSession: View {
    @Environment(AppState.self) private var app
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.dynamicTypeSize) private var typeSize
    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var sizeClass
    #endif
    @ScaledMetric(relativeTo: .caption) private var legendDot: CGFloat = 9
    @Binding var mode: MapMode
    @Binding var dataset: MapDataset
    @Binding var axis: DiscoveryAxis
    let refresh: () -> Void

    @ViewState private var data: MapData?
    @ViewState private var predictions: MapImport?
    @ViewState private var hasRank = false
    @ViewState private var loading = true
    @ViewState private var mapError: String?
    @ViewState private var color = MapColor(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.map.color") ?? ""
    ) ?? .recommendation
    @ViewState private var heightAxis = MapHeightAxis(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.map.heightAxis") ?? ""
    ) ?? .importScore
    @ViewState private var selected: Int?
    @ViewState private var verifiedSelection = Set<MapImage>()
    @ViewState private var cameraReset = 0
    @ViewState private var showTerrain: Bool = UserDefaults.standard.object(forKey: "monlearner.map.showTerrain") as? Bool ?? true
    @ViewState private var showShadows: Bool = UserDefaults.standard.object(forKey: "monlearner.map.showShadows") as? Bool ?? true
    @ViewState private var query = ""
    @ViewState private var negative = ""
    @ViewState private var excluding = UserDefaults.standard.bool(forKey: "monlearner.map.excluding")
    @ViewState private var vocabulary = false
    @ViewState private var request: SemanticQuery?
    @ViewState private var semantic: [String: Double]?
    @ViewState private var searchError: String?
    @ViewState private var discoveryID: UUID?
    @ViewState private var discovering = false
    @ViewState private var discovery: ConceptDiscoveryResult?
    @ViewState private var discoveryError: String?
    @ViewState private var plot: MapPlot?
    @ViewState private var revision = 0

    private var searching: Bool { request != nil && semantic == nil && searchError == nil }
    private var readyRequest: SemanticQuery? { data != nil || !loading ? request : nil }
    private var hasXY: Bool { data?.has_xy ?? app.config?.hasXY ?? (data?.axes != nil) }
    private var axes: Axes { data?.axes ?? (hasXY ? app.axes : Axes(x: "Import", y: "Rank")) }
    private var sceneAxes: Axes {
        hasXY ? Axes(x: axes.styleAxisTitle, y: axes.qualityAxisTitle) : axes
    }
    private var axisSymbols: Axes { hasXY ? Axes() : axes }
    private var discoveryAxis: DiscoveryAxis { hasXY ? axis : .recommendation }
    private var effectiveHeightAxis: MapHeightAxis { hasRank ? heightAxis : .importScore }

    var body: some View {
        VStack(spacing: 0) {
            controls
                .padding(.horizontal, 12)
                .padding(.vertical, 5)
            Divider()
            if mode == .concepts {
                conceptPanel
            } else {
                mapPanel
            }
        }
        .onChange(of: color) { UserDefaults.standard.set(color.rawValue, forKey: "monlearner.map.color") }
        .onChange(of: heightAxis) { UserDefaults.standard.set(heightAxis.rawValue, forKey: "monlearner.map.heightAxis") }
        .onChange(of: excluding) { UserDefaults.standard.set(excluding, forKey: "monlearner.map.excluding") }
        .onChange(of: showTerrain) { UserDefaults.standard.set(showTerrain, forKey: "monlearner.map.showTerrain") }
        .onChange(of: showShadows) { UserDefaults.standard.set(showShadows, forKey: "monlearner.map.showShadows") }
        .task { await loadMap() }
        .task(id: readyRequest) { if let readyRequest { await search(readyRequest) } }
        .onChange(of: app.selectedSection, initial: true) { syncMapInspector() }
        .onChange(of: app.showInspector) { syncMapInspector() }
        .onChange(of: mode) {
            if mode == .concepts {
                clearInspector()
            } else {
                discoveryID = nil
                discovering = false
                syncMapInspector()
            }
        }
        .task(id: discoveryID) {
            guard mode == .concepts, let discoveryID else { return }
            await discover(discoveryID)
        }
        .task(id: PlotKey(revision: revision, color: color, heightAxis: effectiveHeightAxis)) {
            guard let data else { return }
            guard let updated = await MapPlot.prepare(
                data.ratings, predictions, semantic, color, effectiveHeightAxis, hasXY: hasXY
            ), !Task.isCancelled else { return }
            plot = updated
            syncMapInspector()
        }
    }

    private var preferCompactModeMenu: Bool {
        #if os(iOS)
        sizeClass == .compact || typeSize.isAccessibilitySize
        #else
        typeSize.isAccessibilitySize
        #endif
    }

    private var controls: some View {
        VStack(spacing: 5) {
            ViewThatFits(in: .horizontal) {
                if !typeSize.isAccessibilitySize {
                    HStack {
                        modePicker.higSegmentedPicker().fixedSize()
                        Spacer(minLength: 10)
                        searchBar.frame(minWidth: 270)
                        if mode != .concepts { colorPicker }
                        refreshButton
                    }
                }
                #if os(iOS)
                if preferCompactModeMenu {
                    HStack(spacing: 6) {
                        compactModePicker.fixedSize()
                        searchBar.frame(minWidth: 295)
                        if mode != .concepts { compactColorPicker }
                        refreshButton
                    }
                }
                #endif
                if !typeSize.isAccessibilitySize {
                    VStack(spacing: 5) {
                        HStack { modePicker.higSegmentedPicker().fixedSize(); Spacer(); refreshButton }
                        HStack { searchBar.frame(minWidth: 250); if mode != .concepts { colorPicker } }
                    }
                }
                VStack(spacing: 4) {
                    HStack(spacing: 6) {
                        compactModePicker
                        Spacer(minLength: 0)
                        if mode != .concepts { compactColorPicker }
                        refreshButton
                    }
                    searchBar
                }
            }
            if excluding {
                TextField("Исключить из поиска", text: $negative)
                    .textFieldStyle(.roundedBorder)
                    .onSubmit(submit)
                    .onChange(of: negative) { invalidateSearch() }
            }
            if let searchError {
                Label(searchError, systemImage: "exclamationmark.triangle")
                    .foregroundStyle(HIGColor.destructiveText)
                    .font(.callout)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .textSelection(.enabled)
            }
        }
        .controlSize(.regular)
    }

    private var compactModePicker: some View {
        Menu {
            modePicker.pickerStyle(.inline)
        } label: {
            HStack(spacing: 4) {
                Text(mode.shortTitle).lineLimit(1)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.caption2.weight(.medium))
                    .accessibilityHidden(true)
            }
            .mapControlTarget()
        }
        .accessibilityLabel("Режим карты, \(mode.title)")
    }

    private var compactColorPicker: some View {
        Menu {
            colorOptions.pickerStyle(.inline)
        } label: {
            Label("Цвет точек", systemImage: "paintpalette").mapIconTarget()
        }
        .accessibilityValue(color.title(hasXY: hasXY))
    }

    private var modePicker: some View {
        Picker("Режим", selection: $mode) {
            ForEach(MapMode.allCases, id: \.self) { Text($0.title).tag($0) }
        }
        .labelsHidden()
    }

    private var colorOptions: some View {
        Picker("Цвет", selection: $color) {
            ForEach(MapColor.allCases, id: \.self) { item in
                if item != .semantic || semantic != nil || color == .semantic {
                    Text(item.title(hasXY: hasXY)).tag(item)
                }
            }
        }
        .labelsHidden()
    }

    private var colorPicker: some View {
        colorOptions.fixedSize()
            .help("Цвет точек")
    }

    private var refreshButton: some View {
        Button(action: refresh) {
            Label("Обновить данные", systemImage: "arrow.clockwise")
                .symbolEffect(.bounce, options: .nonRepeating, value: !reduceMotion && loading)
                .mapIconTarget()
        }
        .buttonStyle(.borderless)
        .help("Обновить данные")
        .accessibilityLabel("Обновить данные")
    }

    private var searchBar: some View {
        HStack(spacing: 4) {
            HStack(spacing: 2) {
                TextField("Поиск по смыслу", text: $query)
                    .textFieldStyle(.plain)
                    .onSubmit(submit)
                    .onChange(of: query) { invalidateSearch() }
                    .padding(.leading, 9)
                    .padding(.trailing, query.isEmpty ? 9 : 0)
                    .padding(.vertical, 6)
                if !query.isEmpty {
                    Button {
                        query = ""
                        negative = ""
                        invalidateSearch()
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(HIGColor.detailText)
                            .mapIconTarget()
                    }
                    .buttonStyle(.plain).help("Очистить поиск")
                }
            }
            #if os(iOS)
            .frame(minHeight: 44)
            #endif
            .background(.quaternary, in: RoundedRectangle(cornerRadius: 9))
            if searching {
                ProgressView().controlSize(.small).mapControlTarget()
            } else {
                Button(action: submit) { Image(systemName: "magnifyingglass").mapIconTarget() }
                    .buttonStyle(.borderless)
                    .disabled(query.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    .help("Найти изображения")
            }
            Toggle(isOn: $excluding) {
                Image(systemName: excluding ? "minus.circle.fill" : "minus.circle").mapIconTarget()
            }
            .toggleStyle(.button).buttonStyle(.borderless).help("Добавить исключающий запрос")
            .onChange(of: excluding) { invalidateSearch() }
            Button { vocabulary.toggle() } label: { Image(systemName: "book").mapIconTarget() }
                .buttonStyle(.borderless)
                .help("Словарь вкуса").accessibilityLabel("Словарь вкуса")
                .popover(isPresented: $vocabulary) {
                    TasteVocabulary(hasXY: hasXY) { pair in
                        vocabulary = false
                        query = pair.positive
                        negative = pair.negative
                        excluding = true
                        submit()
                    }
                }
        }
    }

    private var currentRequest: SemanticQuery? {
        let text = query.trimmingCharacters(in: .whitespacesAndNewlines)
        let omit = negative.trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : SemanticQuery(query: text, negative_query: excluding && !omit.isEmpty ? omit : nil)
    }

    private func invalidateSearch() {
        guard request != currentRequest || searchError != nil else { return }
        request = nil
        searchError = nil
        guard semantic != nil else { return }
        semantic = nil
        if color == .semantic { color = .recommendation }
        revision += 1
    }

    private func submit() {
        guard let next = currentRequest else { return }
        if mode == .concepts { mode = .flat }
        if request == next, semantic != nil {
            color = .semantic
            return
        }
        request = next
        searchError = nil
        if semantic != nil {
            semantic = nil
            revision += 1
        }
        if color == .semantic { color = .recommendation }
    }

    private func loadMap() async {
        guard !app.isTogglingSfw, !Task.isCancelled else { return }
        let nonce = app.sfwNonce
        let source = dataset
        let client = app.client
        defer { if !Task.isCancelled { loading = false } }
        do {
            var response: MapData = try await client.get(source.path)
            guard !Task.isCancelled, !app.isTogglingSfw, nonce == app.sfwNonce else { return }
            if source == .manual, response.has_xy == false {
                dataset = .recommender
                return
            }
            if app.sfw { response.ratings.removeAll { $0.rating != nil && $0.rating != "general" } }
            data = response
            predictions = response.recommendations
            let useXY = hasXY
            hasRank = predictions?.hasRank == true || response.ratings.contains(where: {
                $0.rank != nil || (!useXY && $0.y != nil)
            })
            revision += 1
            if source == .manual, !response.ratings.isEmpty {
                let scores: MapImport = try await client.get("/api/map/import")
                guard !Task.isCancelled, !app.isTogglingSfw, nonce == app.sfwNonce else { return }
                predictions = scores
                hasRank = hasRank || scores.hasRank
                revision += 1
            }
        } catch {
            if !Task.isCancelled { mapError = error.localizedDescription }
        }
    }

    private func search(_ input: SemanticQuery) async {
        let model = predictions
        let useXY = hasXY
        let candidates = Set((data?.ratings ?? []).lazy.filter { row in
            row.position(hasXY: useXY, model: model) != nil
        }.map(\.md5)).sorted()
        guard !candidates.isEmpty else {
            searchError = "Нет точек для поиска в текущей выборке."
            request = nil
            return
        }

        let client = app.client
        let batchSize = 25_000
        var scores: [String: Double] = [:]
        do {
            for start in stride(from: 0, to: candidates.count, by: batchSize) {
                guard !Task.isCancelled, request == input else { return }
                let end = min(start + batchSize, candidates.count)
                let body = SemanticRequest(
                    query: input.query, negative_query: input.negative_query,
                    candidate_md5s: Array(candidates[start..<end])
                )
                let result: SemanticSearchResult = try await client.post("/api/search/semantic", body: body)
                guard !Task.isCancelled, request == input else { return }
                guard result.available else {
                    searchError = result.problem ?? "Семантический поиск недоступен."
                    request = nil
                    return
                }
                scores.merge(result.scores) { _, latest in latest }
                for hit in result.ranked { scores[hit.md5] = hit.score }
            }
            guard !scores.isEmpty else {
                searchError = "Для этой выборки нет эмбеддингов."
                request = nil
                return
            }
            semantic = scores
            color = .semantic
            revision += 1
        } catch {
            guard !Task.isCancelled, request == input else { return }
            searchError = error.localizedDescription
            request = nil
        }
    }

    private func discover(_ id: UUID) async {
        clearInspector()
        discovering = true
        discovery = nil
        discoveryError = nil
        defer {
            if discoveryID == id {
                discovering = false
                discoveryID = nil
            }
        }
        do {
            let requestedAxis = discoveryAxis
            let result: ConceptDiscoveryResult = try await app.client.post(
                "/api/concepts/discover", body: DiscoveryRequest(head: requestedAxis.head, axis: requestedAxis)
            )
            guard !Task.isCancelled, mode == .concepts, discoveryID == id, result.axis == discoveryAxis else { return }
            if result.available { discovery = result }
            else { discoveryError = result.problem ?? "Анализ модели недоступен." }
        } catch {
            if !Task.isCancelled, discoveryID == id { discoveryError = error.localizedDescription }
        }
    }

    private var datasetControls: some View {
        MapAdaptiveRow {
            Picker("Выборка", selection: $dataset) {
                ForEach(MapDataset.allCases.filter { hasXY || $0 != .manual }, id: \.self) { Text($0.title).tag($0) }
            }
            .labelsHidden()
            #if os(iOS)
            .tint(HIGColor.detailText)
            .frame(minHeight: 44)
            .contentShape(Rectangle())
            #endif
            .help("Выборка изображений")
            if let data {
                let total = data.total ?? data.gallery_count ?? data.ratings.count
                MetricPill("\(data.ratings.count) из \(total)")
            }
            if loading { ProgressView().controlSize(.small) }
        }
    }

    private var mapPanel: some View {
        VStack(spacing: 0) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) {
                    datasetControls.fixedSize()
                    Spacer(minLength: 0)
                    if let plot { legend(plot).fixedSize() }
                }
                VStack(alignment: .leading, spacing: 4) {
                    datasetControls
                    if let plot {
                        ViewThatFits(in: .horizontal) {
                            legend(plot).fixedSize()
                            ScrollView(.horizontal) { legend(plot).fixedSize() }
                                .scrollIndicators(.hidden)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .font(.caption).controlSize(.regular)
            .padding(.horizontal, 12).padding(.vertical, 4)
            if let message = data?.warning ?? mapError ?? predictions?.problem, data != nil {
                Label(message, systemImage: "exclamationmark.triangle")
                    .font(.caption).foregroundStyle(HIGColor.detailText)
                    .textSelection(.enabled).padding(.horizontal, 12).padding(.bottom, 6)
            }
            if let plot, !plot.points.isEmpty {
                map(plot)
            } else if loading || (data != nil && plot == nil) {
                MapProgress(title: "Загрузка карты…").frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                HIGEmptyState(
                    mapError == nil ? "Нет оценок" : "Не удалось загрузить карту",
                    symbol: "chart.xyaxis.line", message: mapError ?? data?.warning ?? "Выберите другую выборку или оцените изображения.",
                    actionTitle: "Обновить", action: refresh
                )
            }
        }
    }

    @ViewBuilder
    private func legend(_ plot: MapPlot) -> some View {
        switch color {
        case .recommendation:
            if predictions?.available == true || plot.hasHeight {
                HStack(spacing: 8) {
                    if mode == .space {
                        HStack(spacing: 5) {
                            Text("−10")
                            Capsule()
                                .fill(elevationGradient(plot.thresholdZ))
                                .frame(width: 82, height: 8)
                            Text("+10")
                        }
                        .monospacedDigit()
                        .accessibilityElement(children: .ignore)
                        .accessibilityLabel("Цвет по высоте \(plot.heightAxis.title) от −10 до +10")
                    } else if plot.heightAxis == .rank {
                        key("Ниже", .rejected)
                        key("Средний", .uncertain)
                        key("Топ", .recommended)
                    } else {
                        key("Нет", .rejected)
                        if predictions?.uncertainty != nil { key("Неясно", .uncertain) }
                        key("Импорт", .recommended)
                    }
                    if mode == .space {
                        Text(plot.heightAxis.axisLabel).fontWeight(.medium)
                    }
                    if plot.heightAxis == .importScore, let threshold = predictions?.threshold {
                        Text("Порог \(metric(threshold))").foregroundStyle(HIGColor.detailText)
                    } else if mode == .flat && plot.heightAxis == .rank {
                        Text("Rank −10…+10").foregroundStyle(Color.mapCaption)
                    }
                }
            } else {
                Text(loading ? "Расчёт прогноза…" : "Нет прогноза · Z = 0").foregroundStyle(HIGColor.detailText)
            }
        case .label:
            if plot.hasLabels {
                HStack { key("no_import", .rejected); key("import", .recommended) }
            } else {
                Button("Показать метки рекомендателя") { dataset = .recommender }
                    .buttonStyle(.borderless).disabled(dataset == .recommender)
                    #if os(iOS)
                    .frame(minHeight: 44)
                    #endif
            }
        case .semantic where semantic == nil:
            Text("Введите запрос, чтобы выделить совпадения").foregroundStyle(HIGColor.detailText)
        case .semantic:
            HStack {
                Text("Совпадений \(plot.matches) из \(plot.points.count)")
                    .help("Охват поиска · \(semantic?.count ?? 0)")
                if !plot.topMatches.isEmpty {
                    Menu("Лучшие") {
                        ForEach(plot.topMatches, id: \.self) { index in
                            let point = plot.points[index]
                            Button("\(point.rating.image.title) · \(metric(point.similarity))") { select(index) }
                        }
                    }
                    .fixedSize()
                    #if os(iOS)
                    .frame(minHeight: 44)
                    #endif
                }
                key("Ниже", .low)
                key("Выше", .highest)
            }
        case .density:
            HStack {
                key("\(axisSymbols.x) < \(axisSymbols.y)", .less)
                key("\(axisSymbols.x) ≈ \(axisSymbols.y)", .equal)
                key("\(axisSymbols.x) > \(axisSymbols.y)", .greater)
            }
            .help("Чем насыщеннее цвет, тем больше точек в ячейке.")
        }
    }

    private func elevationGradient(_ thresholdZ: Double) -> LinearGradient {
        let colors = (0...40).map { step in
            let z = Double(step) / 2 - 10
            let rgb = MapPlot.recommendationTint(z: z, thresholdZ: thresholdZ, hasPrediction: true)
            return Color(.sRGB, red: Double(rgb.x), green: Double(rgb.y), blue: Double(rgb.z))
        }
        return LinearGradient(colors: colors, startPoint: .leading, endPoint: .trailing)
    }

    private func key(_ title: String, _ ink: Ink) -> some View {
        HStack(spacing: 4) {
            Circle().fill(ink.color(in: colorScheme)).frame(width: legendDot, height: legendDot)
            Text(title)
        }
    }

    private func map(_ plot: MapPlot) -> some View {
        GeometryReader { proxy in
            let size = proxy.size
            let sideBySide = size.width > size.height + 245
            let compact = size.height < 360 || size.width < 520
            let stage = Group {
                if mode == .flat {
                    RatingCanvas(plot: plot, axes: axes, selected: selected) { select($0) }
                } else {
                    MapStage {
                        TasteScene(
                            plot: plot, axes: sceneAxes, hasXY: hasXY, selected: selected, reset: cameraReset,
                            showTerrain: showTerrain, showShadows: showShadows
                        ) { select($0) }
                        .accessibilityLabel("3D-карта. \(sceneAxes.x), \(sceneAxes.y), \(plot.heightAxis.axisLabel)")
                    } controls: { vertical in
                        if size.height < 250 || (size.width < 620 && size.height < size.width + 90) {
                            sceneOptionsMenu
                        } else {
                            sceneControls(vertical: vertical)
                        }
                    }
                }
            }
            VStack(spacing: 0) {
                stage
                if !sideBySide, let selected, plot.points.indices.contains(selected) {
                    preview(plot.points[selected], height: plot.heightAxis, compact: compact)
                        .padding(.horizontal, 8)
                        .padding(.bottom, 8)
                        .transition(reduceMotion ? .identity : .opacity)
                }
            }
            .overlay(alignment: .bottomTrailing) {
                if sideBySide, let selected, plot.points.indices.contains(selected) {
                    let card = preview(plot.points[selected], height: plot.heightAxis, compact: compact)
                    Group {
                        #if os(iOS)
                        if UIDevice.current.userInterfaceIdiom == .phone {
                            ViewThatFits(in: .vertical) {
                                card
                                ScrollView { card }
                            }
                        } else {
                            card
                        }
                        #else
                        card
                        #endif
                    }
                    .frame(maxWidth: min(compact ? 300 : 360, size.width * 0.45), alignment: .trailing)
                    .padding(12)
                    .transition(reduceMotion ? .identity : .opacity)
                }
            }
            #if os(iOS)
            // Move the plot and its zoom bar into their final frames before
            // the card becomes interactive. Point-to-point changes still animate.
            .transaction(value: selected != nil) { transaction in
                guard !sideBySide, UIDevice.current.userInterfaceIdiom == .phone else { return }
                transaction.animation = nil
                transaction.disablesAnimations = true
            }
            #endif
            .background(HIGColor.controlBackground)
            .clipped()
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    private var heightPicker: some View {
        Picker("Высота Z", selection: $heightAxis) {
            ForEach(MapHeightAxis.allCases, id: \.self) { axis in
                Text(axis.title).tag(axis)
            }
        }
    }

    private func sceneLabel(_ title: String, symbol: String, inMenu: Bool) -> some View {
        Label(title, systemImage: symbol)
            #if os(iOS)
            .frame(minWidth: inMenu ? nil : 44, minHeight: inMenu ? nil : 44)
            #else
            .frame(minWidth: inMenu ? nil : 28, minHeight: inMenu ? nil : 26)
            #endif
            .contentShape(Rectangle())
    }

    @ViewBuilder
    private func sceneOptions(inMenu: Bool) -> some View {
        Toggle(isOn: $showTerrain) {
            sceneLabel("Рельеф", symbol: "mountain.2", inMenu: inMenu)
        }
        .help(effectiveHeightAxis == .rank ? "Поверхность среднего ранга" : "Поверхность среднего импорта")
        Toggle(isOn: $showShadows) {
            sceneLabel("Тени", symbol: "shadow", inMenu: inMenu)
        }
        .help("Тени на плоскости \(axisSymbols.x) × \(axisSymbols.y)")
        Button { cameraReset += 1 } label: {
            sceneLabel("Сбросить камеру", symbol: "viewfinder", inMenu: inMenu)
        }
        .help("Сбросить камеру")
    }

    private var sceneOptionsMenu: some View {
        Menu {
            if hasRank {
                heightPicker.pickerStyle(.inline)
                Divider()
            }
            sceneOptions(inMenu: true)
        } label: {
            Label("Настройки 3D-карты", systemImage: "slider.horizontal.3")
                .mapIconTarget()
        }
        .menuStyle(.button)
        .menuIndicator(.hidden)
        .higGlassButton()
        .accessibilityValue(effectiveHeightAxis.axisLabel)
        .help("Настройки 3D-карты")
    }

    private func sceneControls(vertical: Bool) -> some View {
        let layout = vertical ? AnyLayout(VStackLayout(spacing: 3)) : AnyLayout(HStackLayout(spacing: 3))
        return ViewThatFits(in: vertical ? .vertical : .horizontal) {
            layout {
                if hasRank {
                    heightPicker.higSegmentedPicker().labelsHidden().fixedSize()
                    if !vertical { Divider().frame(height: 18) }
                }
                Group { sceneOptions(inMenu: false) }
                    .toggleStyle(.button)
                    .buttonStyle(.borderless)
                    .labelStyle(.iconOnly)
                    #if os(iOS)
                    .controlSize(.regular)
                    #else
                    .controlSize(.small)
                    #endif
            }
            .fixedSize()
            .padding(.horizontal, 8).padding(.vertical, vertical ? 8 : 4)
            .modifier(FloatingHUDChrome(vertical: vertical))
            sceneOptionsMenu
        }
    }

    private func select(_ index: Int?) {
        withAnimation(reduceMotion ? nil : HIGMotion.snappy) { selected = index }
        syncMapInspector(openPanel: index != nil)
    }

    private func syncMapInspector(openPanel: Bool = false) {
        guard mode != .concepts, app.selectedSection == .map, !app.isTogglingSfw else { return }
        guard let plot, let selected, plot.points.indices.contains(selected) else {
            clearInspector()
            return
        }
        let point = plot.points[selected]
        let source = point.rating.image.resolved(using: verifiedSelection)
        guard let image = source.inspection(
            in: app, prediction: point.importScore, rank: point.rank, label: point.rating.label
        ) else {
            clearInspector()
            return
        }
        if openPanel || app.inspectedImage != image {
            app.inspect(image, openPanel: openPanel)
        }
    }

    private func clearInspector() {
        guard app.selectedSection == .map, app.inspectedImage != nil else { return }
        app.clearInspector()
    }

    private func preview(_ point: MapPlot.Point, height: MapHeightAxis, compact: Bool) -> some View {
        let row = point.rating
        let image = row.image.resolved(using: verifiedSelection)
        let side: CGFloat = compact ? 60 : 80
        let z = height == .rank ? point.rank : point.importScore
        return HStack(spacing: 8) {
            if let path = image.thumbnail, !app.sfw || image.rating == "general" {
                Button {
                    image.inspect(in: app, prediction: point.importScore, rank: point.rank, label: row.label)
                } label: {
                    RemoteImageView(path: path, maxPixelSize: 200)
                        .id(row.md5)
                        .frame(width: side, height: side)
                        .background(HIGColor.windowBackground, in: RoundedRectangle(cornerRadius: 9))
                        .clipShape(RoundedRectangle(cornerRadius: 9))
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Открыть \(image.title) в инспекторе")
                .help("Открыть в инспекторе")
            } else {
                Image(systemName: "eye.slash")
                    .frame(width: side, height: side)
                    .accessibilityLabel("Превью недоступно")
                    .task(id: row.image) {
                        guard app.sfw, image.rating == nil else { return }
                        let nonce = app.sfwNonce
                        let verified = await MapImage.verifyGeneral([row.image], client: app.client)
                        guard !Task.isCancelled, nonce == app.sfwNonce, !app.isTogglingSfw,
                              let plot, let selected, plot.points.indices.contains(selected),
                              plot.points[selected].rating.image == row.image else { return }
                        verifiedSelection = verified
                        syncMapInspector(openPanel: true)
                    }
            }
            VStack(alignment: .leading, spacing: 3) {
                Text(compact ? row.image.title : row.name ?? row.image.title)
                    .font(.subheadline.weight(.semibold)).lineLimit(1)
                if hasXY {
                    Text("X \(metric(point.horizontal.x))   Y \(metric(point.horizontal.y))").lineLimit(1)
                }
                if compact {
                    Text("\(height.title) \(metric(z))").lineLimit(1)
                    if !hasXY {
                        Text(height == .rank ? "Import \(metric(point.importScore))" : "Rank \(metric(point.rank))")
                            .lineLimit(1)
                    }
                    if let similarity = point.similarity { Text("Сходство \(metric(similarity))").lineLimit(1) }
                } else {
                    if let score = point.importScore {
                        let categoryTint: Color = if let category = point.prediction?.category, !category.isEmpty {
                            HIGScoreColor.forCategory(category).conceptInk(in: colorScheme)
                        } else {
                            HIGColor.detailText
                        }
                        Text("Import \(metric(score))" + (point.prediction?.std.map { " ± \(metric($0))" } ?? ""))
                            .foregroundStyle(categoryTint)
                    }
                    if let rank = point.rank {
                        Text("Rank \(metric(rank))" + (point.prediction?.rank_std.map { " ± \(metric($0))" } ?? ""))
                            .foregroundStyle(HIGColor.detailText)
                    }
                    if point.importScore == nil, point.rank == nil {
                        Text("Без прогноза").foregroundStyle(HIGColor.detailText)
                    }
                    if let similarity = point.similarity { Text("Сходство \(metric(similarity))") }
                    if let label = row.label { Text(label == 1 ? "Принято" : "Отклонено") }
                }
            }
            .font(.caption.monospacedDigit())
            .frame(maxWidth: compact ? 200 : 240, alignment: .leading)
            Button { select(nil) } label: {
                Label("Закрыть карточку", systemImage: "xmark.circle.fill")
                    .labelStyle(.iconOnly)
                    .foregroundStyle(HIGColor.detailText)
                    #if os(iOS)
                    .frame(width: 44, height: 44)
                    #endif
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain).help("Закрыть карточку")
        }
        .padding(compact ? 8 : 10)
        .higContentCard(cornerRadius: 14)
        .shadow(color: .black.opacity(0.10), radius: 6, y: 2)
    }

    private var conceptPanel: some View {
        VStack(spacing: 8) {
            MapAdaptiveRow {
                Picker("Ось", selection: Binding(get: { discoveryAxis }, set: { axis = $0 })) {
                    ForEach(hasXY ? DiscoveryAxis.allCases : [.recommendation], id: \.self) {
                        Text($0.title(app.axes)).tag($0)
                    }
                }
                .frame(maxWidth: 310)
                .onChange(of: discoveryAxis) {
                    clearInspector()
                    discoveryID = nil
                    discovery = nil
                    discoveryError = nil
                    discovering = false
                }
                Button("Найти концепты", systemImage: "sparkle.magnifyingglass") { discoveryID = UUID() }
                    .buttonStyle(.borderedProminent)
                    .tint(HIGColor.filledAction)
                    .disabled(discovering)
            }
            .padding(.horizontal, 12).padding(.top, 6)
            if discovering {
                MapProgress(title: "Поиск концептов и кластеров ошибок…")
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if let result = discovery {
                ConceptReport(result: result)
            } else {
                HIGEmptyState(
                    discoveryError == nil ? "Концепты модели" : "Анализ недоступен",
                    symbol: "point.3.connected.trianglepath.dotted",
                    message: discoveryError ?? "Выберите ось, чтобы сравнить примеры и найти группы с высокой ошибкой модели."
                )
            }
        }
    }
}

private struct PlotKey: Equatable {
    let revision: Int
    let color: MapColor
    let heightAxis: MapHeightAxis
}

// MARK: - Shared spatial index and colors

private extension Color {
    static var mapCaption: Color { .primary.opacity(0.68) }

    func conceptInk(in scheme: ColorScheme) -> Color {
        scheme == .light ? mix(with: .black, by: 0.42) : mix(with: .white, by: 0.30)
    }
}

private enum Ink: Int, CaseIterable, Sendable {
    case unknown, rejected, uncertain, recommended, low, medium, high, highest, less, equal, greater

    func color(in scheme: ColorScheme) -> Color {
        let tint: Color = switch self {
        case .unknown: .primary
        case .rejected: .red
        case .uncertain, .highest: .orange
        case .recommended, .high, .greater: .green
        case .low, .equal: .blue
        case .medium: .accentColor
        case .less: .purple
        }
        // Small, semitransparent dots need more contrast on a white chart.
        return scheme == .light && self != .unknown ? tint.mix(with: .black, by: 0.24) : tint
    }
}

private struct MapPlot: Sendable {
    struct Point: Sendable {
        let rating: MapRating
        let horizontal: SIMD2<Double>
        let prediction: MapImport.Prediction?
        let importScore: Double?
        let rank: Double?
        let similarity: Double?
        let z: Double
        let hasHeight: Bool
        let ink: Ink
        let opacity: Double
        /// Smooth sRGB perceptual color (0...1) for rich 3D gradient rendering.
        let tint: SIMD3<Float>
        let sizeScale: Float

        // SceneKit's +Y is the Import or Rank height above the horizontal axes.
        var position: SCNVector3 { SCNVector3(horizontal.x, z, -horizontal.y) }
    }

    let id = UUID()
    let points: [Point]
    let cells: [[Int]]
    let hasLabels: Bool
    let matches: Int
    let topMatches: [Int]
    let thresholdZ: Double
    let heightAxis: MapHeightAxis
    let hasHeight: Bool

    // Half-unit cells serve both viewport culling and spatial picking.
    static func bin(_ value: Double) -> Int { Int(max(0, min(39, floor((value + 10) * 2)))) }

    static func cell(_ horizontal: SIMD2<Double>) -> Int { bin(horizontal.y) * 40 + bin(horizontal.x) }

    private static func mix3(_ a: SIMD3<Float>, _ b: SIMD3<Float>, _ t: Float) -> SIMD3<Float> {
        let k = max(0, min(1, t))
        return a + (b - a) * k
    }

    private static func gradientStop(_ stops: [(Float, SIMD3<Float>)], at value: Float) -> SIMD3<Float> {
        guard let first = stops.first, let last = stops.last else { return SIMD3(0.5, 0.5, 0.5) }
        if value <= first.0 { return first.1 }
        if value >= last.0 { return last.1 }
        for i in 0..<(stops.count - 1) {
            let (t0, c0) = stops[i]
            let (t1, c1) = stops[i + 1]
            if value <= t1 {
                let u = (value - t0) / max(1e-5, t1 - t0)
                // Smoothstep easing between stops for silky transitions
                let s = u * u * (3 - 2 * u)
                return mix3(c0, c1, s)
            }
        }
        return last.1
    }

    static func recommendationTint(z: Double, thresholdZ: Double, hasPrediction: Bool) -> SIMD3<Float> {
        guard hasPrediction else { return SIMD3(0.50, 0.54, 0.62) }
        // Anchor the golden-amber midpoint right at thresholdZ so positive/negative divide cleanly.
        let norm: Float
        if z >= thresholdZ {
            let span = max(0.5, 10.0 - thresholdZ)
            norm = 0.5 + 0.5 * Float(max(0.0, min(1.0, (z - thresholdZ) / span)))
        } else {
            let span = max(0.5, thresholdZ + 10.0)
            norm = 0.5 * Float(max(0.0, min(1.0, (z + 10.0) / span)))
        }
        return gradientStop([
            (0.00, SIMD3(0.86, 0.16, 0.40)),
            (0.32, SIMD3(1.00, 0.36, 0.22)),
            (0.50, SIMD3(1.00, 0.72, 0.12)),
            (0.63, SIMD3(0.12, 0.78, 0.42)),
            (0.83, SIMD3(0.04, 0.82, 0.78)),
            (1.00, SIMD3(0.14, 0.76, 1.00)),
        ], at: norm)
    }

    @concurrent
    static func prepare(
        _ rows: [MapRating], _ model: MapImport?, _ semantic: [String: Double]?, _ color: MapColor,
        _ heightAxis: MapHeightAxis, hasXY: Bool
    ) async -> MapPlot? {
        var cells = [[Int]](repeating: [], count: 40 * 40)
        let values = semantic ?? [:]
        var valid: [(row: Int, horizontal: SIMD2<Double>)] = []
        valid.reserveCapacity(rows.count)
        var matches = [(index: Int, score: Double)]()
        var labels = false
        for (index, row) in rows.enumerated() {
            if index.isMultiple(of: 512), Task.isCancelled { return nil }
            guard let horizontal = row.position(hasXY: hasXY, model: model) else { continue }
            let pointIndex = valid.count
            valid.append((index, horizontal))
            cells[cell(horizontal)].append(pointIndex)
            if row.label != nil { labels = true }
            if color == .semantic, let score = values[row.md5] {
                matches.append((pointIndex, score))
            }
        }

        // Rank within this dataset, using the mean rank for ties as in the web client.
        var ranks = [Double: Double]()
        if color == .semantic {
            matches.sort { $0.score > $1.score }
            var start = 0
            while start < matches.count {
                let score = matches[start].score
                var end = start + 1
                while end < matches.count, matches[end].score == score { end += 1 }
                ranks[score] = matches.count == 1 ? 1 : 1 - Double(start + end - 1) / Double(2 * (matches.count - 1))
                start = end
            }
        }
        let maxDensity = max(1e-5, log1p(Double(cells.map(\.count).max() ?? 0)))
        let thresholdZ = heightAxis == .rank || model?.available != true ? 0.0 : (model?.depth(model?.threshold) ?? 0)
        var points = [Point]()
        points.reserveCapacity(valid.count)
        for (pointIndex, (index, horizontal)) in valid.enumerated() {
            if pointIndex.isMultiple(of: 512), Task.isCancelled { return nil }
            let row = rows[index]
            let prediction = model?.prediction(for: row.md5)
            let scores = row.scores(prediction)
            let importScore = scores.importScore ?? (hasXY ? nil : row.x)
            let rank = scores.rank ?? (hasXY ? nil : horizontal.y)
            let score = values[row.md5]
            let hasHeight: Bool
            let z: Double
            if heightAxis == .rank {
                hasHeight = rank?.isFinite == true
                z = rank.map(MapImport.bounded) ?? 0
            } else {
                hasHeight = importScore?.isFinite == true
                z = hasXY ? (model?.depth(importScore) ?? 0) : horizontal.x
            }
            let heightNorm = Float(max(0.0, min(1.0, (z + 10.0) / 20.0)))
            var ink = Ink.unknown
            var opacity = 0.88
            var tint = SIMD3<Float>(0.50, 0.54, 0.62)
            var sizeScale: Float = 0.86 + 0.34 * heightNorm
            switch color {
            case .recommendation:
                if heightAxis == .rank {
                    if hasHeight {
                        ink = z >= 1.5 ? .recommended : z <= -1.5 ? .rejected : .uncertain
                    }
                } else {
                    switch prediction?.category {
                    case "recommended": ink = .recommended
                    case "uncertain": ink = .uncertain
                    case "rejected": ink = .rejected
                    default: break
                    }
                }
                tint = recommendationTint(z: z, thresholdZ: thresholdZ, hasPrediction: hasHeight)
                opacity = !hasHeight ? 0.52 : (0.78 + 0.20 * Double(heightNorm))
            case .label:
                if let label = row.label {
                    ink = label == 1 ? .recommended : .rejected
                    tint = label == 1
                        ? mix3(SIMD3(0.09, 0.58, 0.44), SIMD3(0.24, 0.94, 0.72), heightNorm)
                        : mix3(SIMD3(0.68, 0.14, 0.24), SIMD3(0.98, 0.42, 0.36), heightNorm)
                }
            case .semantic:
                if let score, let rank = ranks[score] {
                    ink = rank >= 0.97 ? .highest : rank >= 0.8 ? .high : rank >= 0.5 ? .medium : .low
                    opacity = 0.30 + 0.70 * rank
                    let r = Float(rank)
                    tint = gradientStop([
                        (0.00, SIMD3(0.26, 0.32, 0.70)),
                        (0.45, SIMD3(0.16, 0.64, 0.96)),
                        (0.78, SIMD3(0.18, 0.86, 0.58)),
                        (0.95, SIMD3(1.00, 0.74, 0.18)),
                        (1.00, SIMD3(1.00, 0.42, 0.24)),
                    ], at: r)
                    sizeScale = 0.72 + 0.72 * r * r
                } else {
                    opacity = 0.22
                    sizeScale = 0.68
                }
            case .density:
                let delta = horizontal.x - horizontal.y
                ink = delta > 0.5 ? .greater : delta < -0.5 ? .less : .equal
                let dens = Float(log1p(Double(cells[cell(horizontal)].count)) / maxDensity)
                opacity = 0.36 + 0.64 * Double(dens)
                let balance = Float(max(0.0, min(1.0, (delta + 8.0) / 16.0)))
                let base = gradientStop([
                    (0.00, SIMD3(0.64, 0.32, 0.94)), // orchid
                    (0.50, SIMD3(0.20, 0.58, 0.98)), // azure
                    (1.00, SIMD3(0.16, 0.86, 0.58)), // emerald
                ], at: balance)
                tint = mix3(base * 0.72, base * 1.15 + SIMD3(0.08, 0.08, 0.10), dens)
                sizeScale = 0.80 + 0.40 * dens
            }
            points.append(Point(
                rating: row, horizontal: horizontal, prediction: prediction, importScore: importScore, rank: rank,
                similarity: score, z: z, hasHeight: hasHeight,
                ink: ink, opacity: ink == .unknown && color != .semantic ? 0.52 : opacity,
                tint: tint, sizeScale: sizeScale
            ))
        }
        return MapPlot(
            points: points, cells: cells, hasLabels: labels, matches: matches.count,
            topMatches: matches.prefix(24).map(\.index), thresholdZ: thresholdZ, heightAxis: heightAxis,
            hasHeight: points.contains(where: \.hasHeight)
        )
    }

    func visit(around center: CGPoint, radius: CGFloat, _ action: (Int, Point) -> Void) {
        for y in Self.bin(center.y - radius)...Self.bin(center.y + radius) {
            for x in Self.bin(center.x - radius)...Self.bin(center.x + radius) {
                for index in cells[y * 40 + x] { action(index, points[index]) }
            }
        }
    }
}

private struct MapStage<Content: View, Controls: View>: View {
    @ViewBuilder let content: () -> Content
    @ViewBuilder let controls: (Bool) -> Controls

    var body: some View {
        GeometryReader { proxy in
            // Reserve a strip outside the plot, along its longer dimension.
            let vertical = proxy.size.width > proxy.size.height + 130
            let layout = vertical
                ? AnyLayout(HStackLayout(spacing: 0))
                : AnyLayout(VStackLayout(spacing: 0))
            layout {
                content()
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .clipped()
                controls(vertical)
                    .padding(8)
                    .layoutPriority(1)
            }
        }
    }
}

// MARK: - 2D ratings

private struct Viewport {
    var center = CGPoint.zero
    var zoom: CGFloat = 1

    func tickFontSize(in size: CGSize) -> CGFloat {
        min(14, max(11, min(size.width, size.height) / 22))
    }

    func frame(in size: CGSize) -> CGRect {
        let tickSize = tickFontSize(in: size)
        let left = tickSize * 4.6 + 9
        let right = tickSize * 1.6 + 3
        let top = tickSize + 3
        let bottom = tickSize * 3 + 18
        let side = max(1, min(size.width - left - right, size.height - top - bottom))
        return CGRect(x: (size.width - side + left - right) / 2,
                      y: (size.height - side + top - bottom) / 2, width: side, height: side)
    }

    func project(_ x: Double, _ y: Double, in frame: CGRect) -> CGPoint {
        let scale = frame.width * zoom / 20
        return CGPoint(x: frame.midX + (x - center.x) * scale, y: frame.midY - (y - center.y) * scale)
    }

    func unproject(_ p: CGPoint, in frame: CGRect) -> CGPoint {
        let scale = frame.width * zoom / 20
        return CGPoint(x: center.x + (p.x - frame.midX) / scale, y: center.y - (p.y - frame.midY) / scale)
    }

    func constrained(_ x: CGFloat, _ y: CGFloat, _ factor: CGFloat) -> Self {
        let limit = 10 - 10 / factor
        let point = CGPoint(x: max(-limit, min(limit, x)), y: max(-limit, min(limit, y)))
        return Self(center: point, zoom: factor)
    }

    func zoomed(by factor: CGFloat, at anchor: CGPoint) -> Self {
        let next = min(24, max(1, zoom * factor))
        return constrained(
            anchor.x + (center.x - anchor.x) * zoom / next,
            anchor.y + (center.y - anchor.y) * zoom / next, next
        )
    }

    func nearest(_ location: CGPoint, size: CGSize, plot: MapPlot) -> Int? {
        let bounds = frame(in: size)
        guard bounds.contains(location) else { return nil }
        let world = unproject(location, in: bounds)
        let radius = 22 * 20 / (bounds.width * zoom)
        var best: Int?
        var distance = radius * radius
        plot.visit(around: world, radius: radius) { index, point in
            let horizontal = point.horizontal
            let dx = world.x - horizontal.x, dy = world.y - horizontal.y
            let squared = dx * dx + dy * dy
            if squared <= distance, bounds.insetBy(dx: -1, dy: -1).contains(project(horizontal.x, horizontal.y, in: bounds)) {
                best = index
                distance = squared
            }
        }
        return best
    }
}

private struct PlotPalette: Sendable {
    let colors: [CGColor]

    init(_ environment: EnvironmentValues) {
        colors = Ink.allCases.map { $0.color(in: environment.colorScheme).resolve(in: environment).cgColor }
    }

    // The full cloud is rasterized once off the UI actor. At higher magnification
    // we draw only the visible spatial cells, keeping the dot radius in points.
    func overview(_ plot: MapPlot) async -> CGImage? {
        let side = 2048
        guard let context = CGContext(
            data: nil, width: side, height: side, bitsPerComponent: 8, bytesPerRow: 0,
            space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
        ) else { return nil }
        let scale = CGFloat(side) / 20
        let radius: CGFloat = plot.points.count < 250 ? 14 : 7
        for (index, point) in plot.points.enumerated() {
            if index.isMultiple(of: 512), Task.isCancelled { return nil }
            let x = (point.horizontal.x + 10) * scale
            let y = (point.horizontal.y + 10) * scale
            context.setFillColor(colors[point.ink.rawValue])
            context.setAlpha(point.opacity)
            context.fillEllipse(in: CGRect(x: x - radius, y: y - radius, width: radius * 2, height: radius * 2))
        }
        return context.makeImage()
    }
}

private struct RatingCanvas: View {
    @Environment(\.self) private var environment
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let plot: MapPlot
    let axes: Axes
    let selected: Int?
    let select: (Int?) -> Void

    @ViewState private var viewport = Viewport()
    @ViewState private var dragOrigin: Viewport?
    @ViewState private var pinchOrigin: Viewport?
    @ViewState private var overview: CGImage?

    var body: some View {
        let palette = PlotPalette(environment)
        MapStage {
            chart(palette)
        } controls: { vertical in
            zoomHUD(vertical: vertical)
        }
    }

    private func chart(_ palette: PlotPalette) -> some View {
        GeometryReader { proxy in
            let size = proxy.size
            let current = viewport
            Canvas { context, size in
                let frame = current.frame(in: size)
                drawGrid(&context, frame: frame, current: current, fontSize: current.tickFontSize(in: size))
                context.clip(to: Path(frame.insetBy(dx: -4, dy: -4)))
                if let overview, current.zoom <= 2.2 {
                    let origin = current.project(-10, 10, in: frame)
                    let side = frame.width * current.zoom
                    context.draw(Image(decorative: overview, scale: 1), in: CGRect(
                        origin: origin, size: CGSize(width: side, height: side)
                    ))
                } else {
                    context.withCGContext { cg in
                        plot.visit(around: current.center, radius: 10 / current.zoom) { _, point in
                            let p = current.project(point.horizontal.x, point.horizontal.y, in: frame)
                            cg.setFillColor(palette.colors[point.ink.rawValue])
                            cg.setAlpha(point.opacity)
                            cg.fillEllipse(in: CGRect(x: p.x - 3, y: p.y - 3, width: 6, height: 6))
                        }
                    }
                }
                if let selected, plot.points.indices.contains(selected) {
                    let horizontal = plot.points[selected].horizontal
                    let center = viewport.project(horizontal.x, horizontal.y, in: frame)
                    let rect = CGRect(x: center.x - 8, y: center.y - 8, width: 16, height: 16)
                    context.fill(Path(ellipseIn: rect), with: .color(.accentColor.opacity(0.18)))
                    context.stroke(Path(ellipseIn: rect), with: .color(HIGColor.controlBackground), lineWidth: 4)
                    context.stroke(Path(ellipseIn: rect), with: .color(.primary), lineWidth: 2)
                }
            }
            .contentShape(Rectangle())
            .accessibilityLabel("Карта оценок. \(axes.x), \(axes.y). Точек \(plot.points.count)")
            .onTapGesture { location in
                guard viewport.frame(in: size).contains(location) else { return }
                select(viewport.nearest(location, size: size, plot: plot))
            }
            .gesture(DragGesture(minimumDistance: 3).onChanged { event in
                let start = dragOrigin ?? viewport
                dragOrigin = start
                let scale = 20 / (start.frame(in: size).width * start.zoom)
                viewport = start.constrained(
                    start.center.x - event.translation.width * scale,
                    start.center.y + event.translation.height * scale, start.zoom
                )
            }.onEnded { _ in dragOrigin = nil })
            .simultaneousGesture(MagnifyGesture().onChanged { event in
                let start = pinchOrigin ?? viewport
                pinchOrigin = start
                let p = CGPoint(x: event.startAnchor.x * size.width, y: event.startAnchor.y * size.height)
                viewport = start.zoomed(by: event.magnification, at: start.unproject(p, in: start.frame(in: size)))
            }.onEnded { _ in pinchOrigin = nil })
        }
        .task(id: "\(plot.id)|\(environment.colorScheme)") {
            overview = nil
            let image = await palette.overview(plot)
            if !Task.isCancelled { overview = image }
        }
    }

    private func resetViewport() {
        withAnimation(reduceMotion ? nil : HIGMotion.snappy) { viewport = Viewport() }
    }

    private func zoomHUD(vertical: Bool) -> some View {
        let readout = Text(percent(viewport.zoom))
            .font(.callout.monospacedDigit())
            .lineLimit(1)
            .minimumScaleFactor(0.75)
            .contentTransition(reduceMotion ? .identity : .numericText())
        let minus = Button { zoom(1 / 1.4) } label: { Image(systemName: "minus").mapIconTarget() }
            .disabled(viewport.zoom <= 1).help("Уменьшить")
        let plus = Button { zoom(1.4) } label: { Image(systemName: "plus").mapIconTarget() }
            .disabled(viewport.zoom >= 24).help("Увеличить")
        let textReset = Button { resetViewport() } label: {
            Text("Сброс")
                .lineLimit(1)
                .padding(.horizontal, 6)
                .mapControlTarget()
        }
        let iconReset = Button { resetViewport() } label: {
            Label("Сброс", systemImage: "arrow.counterclockwise").mapIconTarget()
        }
        .accessibilityLabel("Сброс масштаба")
        .help("Сброс")

        return Group {
            if vertical {
                VStack(spacing: 2) {
                    minus
                    readout
                    plus
                    textReset
                }
            } else {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 6) {
                        minus
                        readout
                        plus
                        Divider().frame(height: 15)
                        textReset
                    }
                    .fixedSize()
                    HStack(spacing: 4) {
                        minus
                        readout
                        plus
                        Divider().frame(height: 15)
                        iconReset
                    }
                }
            }
        }
        .buttonStyle(.borderless)
        .padding(.horizontal, 8).padding(.vertical, vertical ? 8 : 4)
        .modifier(FloatingHUDChrome(vertical: vertical))
    }

    private func zoom(_ factor: CGFloat) {
        withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
            viewport = viewport.zoomed(by: factor, at: viewport.center)
        }
    }

    private func drawGrid(_ context: inout GraphicsContext, frame: CGRect, current: Viewport, fontSize: CGFloat) {
        let unit = frame.width * current.zoom / 20
        let tickFont = Font.system(size: fontSize).monospacedDigit()
        let axisFont = Font.system(size: fontSize + 2, weight: .medium)
        let step: Double = [0.25, 0.5, 1, 2, 5, 10].first { step in
            let example = step == 0.25 ? -9.75 : step == 0.5 ? -9.5 : -10
            let width = context.resolve(Text(metric(example)).font(tickFont)).measure(in: frame.size).width
            return unit * CGFloat(step) >= width + 7
        } ?? 10
        for tick in stride(from: -10.0, through: 10, by: step) {
            let p = current.project(tick, tick, in: frame)
            let label = Text(metric(tick)).font(tickFont).foregroundStyle(Color.mapCaption)
            var grid = Path()
            if p.x >= frame.minX - 0.1, p.x <= frame.maxX + 0.1 {
                grid.move(to: CGPoint(x: p.x, y: frame.minY))
                grid.addLine(to: CGPoint(x: p.x, y: frame.maxY))
                context.draw(label, at: CGPoint(x: p.x, y: frame.maxY + fontSize * 0.6 + 7))
            }
            if p.y >= frame.minY - 0.1, p.y <= frame.maxY + 0.1 {
                grid.move(to: CGPoint(x: frame.minX, y: p.y))
                grid.addLine(to: CGPoint(x: frame.maxX, y: p.y))
                context.draw(label, at: CGPoint(x: frame.minX - 8, y: p.y), anchor: .trailing)
            }
            context.stroke(grid, with: .color(.secondary.opacity(tick == 0 ? 0.65 : 0.22)), lineWidth: tick == 0 ? 1.2 : 0.6)
        }
        context.stroke(Path(frame), with: .color(.secondary.opacity(0.45)), lineWidth: 1)
        let titleOffset = fontSize * 2.1 + 10
        context.draw(Text(axes.x).font(axisFont), at: CGPoint(x: frame.midX, y: frame.maxY + titleOffset))
        var vertical = context
        vertical.translateBy(x: frame.minX - fontSize * 3.9 - 6, y: frame.midY)
        vertical.rotate(by: .degrees(-90))
        vertical.draw(Text(axes.y).font(axisFont), at: .zero)
    }
}

// MARK: - SceneKit taste space

private final class OrbitSCNView: SCNView {
    var onOrbit: ((CGFloat, CGFloat) -> Void)?
    var onPan: ((CGFloat, CGFloat) -> Void)?
    var onZoom: ((CGFloat) -> Void)?
    var onPick: ((CGPoint) -> Void)?
    var onBackingChange: (() -> Void)?
    var onViewportChange: (() -> Void)?
    private var viewportSize: CGSize = .zero

    private func updateViewport() {
        guard bounds.size != viewportSize else { return }
        viewportSize = bounds.size
        onViewportChange?()
    }

    #if os(iOS)
    override func layoutSubviews() {
        super.layoutSubviews()
        updateViewport()
    }
    #endif
    #if os(macOS)
    var reduceMotion = false

    override func layout() {
        super.layout()
        updateViewport()
    }

    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        let center = NotificationCenter.default
        let name = NSWindow.didChangeBackingPropertiesNotification
        center.removeObserver(self, name: name, object: nil)
        if let window {
            center.addObserver(self, selector: #selector(backingChanged(_:)), name: name, object: window)
            onBackingChange?()
        }
    }

    @objc private func backingChanged(_ notification: Notification) {
        onBackingChange?()
    }

    private var dragStart: CGPoint?
    private var lastDrag: CGPoint?
    private var didDrag = false

    override func scrollWheel(with event: NSEvent) {
        if reduceMotion && !event.momentumPhase.isEmpty { return }
        if event.hasPreciseScrollingDeltas {
            if event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.option) {
                onPan?(event.scrollingDeltaX, event.scrollingDeltaY)
            } else {
                // Two-finger trackpad swipe orbits smoothly with native macOS momentum.
                onOrbit?(-event.scrollingDeltaX * 0.0085, -event.scrollingDeltaY * 0.0085)
            }
        } else {
            // Classic mouse scroll wheel zooms in/out.
            onZoom?(-event.scrollingDeltaY * 0.08)
        }
    }

    override func magnify(with event: NSEvent) {
        onZoom?(event.magnification)
    }

    override func rotate(with event: NSEvent) {
        onOrbit?(CGFloat(event.rotation) * (.pi / 180.0), 0)
    }

    override func mouseDown(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        dragStart = p
        lastDrag = p
        didDrag = false
    }

    override func mouseDragged(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        guard let prev = lastDrag, let start = dragStart else { return }
        let dx = p.x - prev.x
        let dy = p.y - prev.y
        if hypot(p.x - start.x, p.y - start.y) > 3 {
            didDrag = true
        }
        guard didDrag else { return }
        lastDrag = p
        if event.modifierFlags.contains(.shift) || event.modifierFlags.contains(.option) {
            onPan?(dx, -dy)
        } else {
            onOrbit?(-dx * 0.009, -dy * 0.009)
        }
    }

    override func mouseUp(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        if !didDrag {
            onPick?(p)
        }
        dragStart = nil
        lastDrag = nil
        didDrag = false
    }

    override func rightMouseDown(with event: NSEvent) {
        lastDrag = convert(event.locationInWindow, from: nil)
    }

    override func rightMouseDragged(with event: NSEvent) {
        let p = convert(event.locationInWindow, from: nil)
        guard let prev = lastDrag else { return }
        onPan?(p.x - prev.x, -(p.y - prev.y))
        lastDrag = p
    }
    #endif
}

#if os(iOS)
extension OrbitSCNView: UIGestureRecognizerDelegate {
    func installGestures() {
        isMultipleTouchEnabled = true
        let orbit = UIPanGestureRecognizer(target: self, action: #selector(orbit(_:)))
        orbit.minimumNumberOfTouches = 1
        orbit.maximumNumberOfTouches = 1
        addGestureRecognizer(orbit)

        let pan = UIPanGestureRecognizer(target: self, action: #selector(pan(_:)))
        pan.minimumNumberOfTouches = 2
        pan.maximumNumberOfTouches = 2
        let pinch = UIPinchGestureRecognizer(target: self, action: #selector(pinch(_:)))
        let rotation = UIRotationGestureRecognizer(target: self, action: #selector(rotate(_:)))
        for gesture in [pan, pinch, rotation] {
            gesture.delegate = self
            addGestureRecognizer(gesture)
        }
        addGestureRecognizer(UITapGestureRecognizer(target: self, action: #selector(pick(_:))))
        registerForTraitChanges([UITraitDisplayScale.self]) { (view: OrbitSCNView, _: UITraitCollection) in
            view.onBackingChange?()
        }
    }

    func gestureRecognizer(_ gestureRecognizer: UIGestureRecognizer,
                           shouldRecognizeSimultaneouslyWith other: UIGestureRecognizer) -> Bool {
        // Only the two-finger camera gestures share this delegate.
        other.view === self && other.delegate === self
    }

    @objc private func orbit(_ gesture: UIPanGestureRecognizer) {
        let delta = gesture.translation(in: self)
        gesture.setTranslation(.zero, in: self)
        guard gesture.numberOfTouches == 1 else { return }
        onOrbit?(-delta.x * 0.008, delta.y * 0.008)
    }

    @objc private func pan(_ gesture: UIPanGestureRecognizer) {
        let delta = gesture.translation(in: self)
        gesture.setTranslation(.zero, in: self)
        guard gesture.numberOfTouches == 2 else { return }
        onPan?(delta.x, delta.y)
    }

    @objc private func pinch(_ gesture: UIPinchGestureRecognizer) {
        guard gesture.scale > 0 else { return }
        onZoom?(1 - 1 / gesture.scale)
        gesture.scale = 1
    }

    @objc private func rotate(_ gesture: UIRotationGestureRecognizer) {
        onOrbit?(-gesture.rotation, 0)
        gesture.rotation = 0
    }

    @objc private func pick(_ gesture: UITapGestureRecognizer) {
        onPick?(gesture.location(in: self))
    }
}
#endif

private struct TasteShaderParams {
    var fogColor: SIMD4<Float>
    var lightDir: SIMD4<Float>
    var pointStyle: SIMD4<Float>
}

@MainActor
private enum TasteMetalProgram {
    private static let source = """
    #include <metal_stdlib>
    using namespace metal;

    struct TasteNodeBuffer {
        float4x4 modelTransform;
        float4x4 modelViewTransform;
        float4x4 modelViewProjectionTransform;
        float4x4 normalTransform;
    };

    struct TasteParams {
        float4 fogColor;
        float4 lightDir;
        float4 pointStyle;
    };

    // Exact SceneKit SCNVertexSemantic indices from SceneKit/scn_metal:
    // Position = 0, Color = 3, Texcoord0 = 6.
    struct TasteVertexIn {
        float3 position [[attribute(0)]];
        float4 color    [[attribute(3)]];
        float2 meta     [[attribute(6)]];
    };

    struct TasteVertexOut {
        float4 position [[position]];
        float4 color;
        float  pointSize [[point_size]];
        float  viewDist;
        float  heightNorm;
    };

    vertex TasteVertexOut tastePointVertex(
        TasteVertexIn in [[stage_in]],
        constant TasteNodeBuffer& scn_node [[buffer(1)]],
        constant TasteParams& tasteParams [[buffer(2)]]
    ) {
        TasteVertexOut out;
        float4 pos = float4(in.position, 1.0);
        float4 mvPos = scn_node.modelViewTransform * pos;
        out.position = scn_node.modelViewProjectionTransform * pos;
        out.color = in.color;
        out.viewDist = max(0.5, -mvPos.z);
        out.heightNorm = in.meta.y;

        float scale = max(1.0, tasteParams.pointStyle.w);
        float px = (tasteParams.pointStyle.x * in.meta.x * scale * 28.0) / out.viewDist;
        out.pointSize = clamp(px, tasteParams.pointStyle.y * scale, tasteParams.pointStyle.z * scale);
        return out;
    }

    fragment float4 tastePointFragment(
        TasteVertexOut in [[stage_in]],
        float2 pc [[point_coord]],
        constant TasteParams& tasteParams [[buffer(2)]]
    ) {
        float2 uv = pc * 2.0 - 1.0;
        uv.y = -uv.y;
        float r2 = dot(uv, uv);
        float edge = clamp(fwidth(r2), 0.04, 0.42);
        if (r2 >= 1.0) { discard_fragment(); }

        float nz = sqrt(max(0.0, 1.0 - min(1.0, r2)));
        float3 n = float3(uv.x, uv.y, nz);

        float isDark = tasteParams.lightDir.w;
        float3 L = normalize(tasteParams.lightDir.xyz);
        float3 V = float3(0.0, 0.0, 1.0);
        float3 H = normalize(L + V);

        float ndl = dot(n, L);
        float wrapDiffuse = clamp((ndl + 0.44) / 1.44, 0.0, 1.0);
        float hemi = mix(0.60, 1.10, n.y * 0.5 + 0.5);
        float diffuse = mix(0.48, 1.08, wrapDiffuse) * hemi;

        float spec = pow(max(dot(n, H), 0.0), 32.0) * (isDark > 0.5 ? 0.32 : 0.14);
        float rim = pow(1.0 - nz, 2.4) * (isDark > 0.5 ? 0.30 : 0.05);
        float elevGlow = smoothstep(0.66, 1.0, in.heightNorm) * (isDark > 0.5 ? 0.18 : 0.06);

        float3 baseRGB = in.color.rgb;
        float3 shaded = baseRGB * (diffuse + elevGlow) + float3(1.0) * spec + mix(baseRGB, float3(1.0), 0.52) * rim;

        float fog = smoothstep(24.0, 86.0, in.viewDist) * tasteParams.fogColor.a;
        shaded = mix(shaded, tasteParams.fogColor.rgb, fog);

        // Keep a fine contour between adjacent points without a fixed-width blur at high zoom.
        float edgeAA = 1.0 - smoothstep(1.0 - edge, 1.0, r2);
        shaded *= 1.0 - 0.42 * smoothstep(0.52, 0.94, r2);
        float alpha = in.color.a * edgeAA * (1.0 - fog * 0.25);
        return float4(shaded, alpha);
    }
    """

    static let shared: SCNProgram? = {
        guard let device = MTLCreateSystemDefaultDevice(),
              let library = try? device.makeLibrary(source: source, options: nil) else {
            return nil
        }
        let program = SCNProgram()
        program.library = library
        program.vertexFunctionName = "tastePointVertex"
        program.fragmentFunctionName = "tastePointFragment"
        program.isOpaque = false
        return program
    }()
}

// Only immutable numeric buffers cross from the workers to SceneKit.
private enum TasteBuffers: Sendable {
    enum Layer: CaseIterable, Sendable { case cloud, terrain, shadows }

    case cloud(Mesh)
    case terrain(Mesh?)
    case shadows(Data)

    static let shadowSize = 256
    static let halfSpan: Float = 10.8

    struct Mesh: Sendable {
        let count: Int
        let vertices, colors, indices: Data
        let meta, normals: Data?
        #if os(iOS)
        var tickObstacles: [SIMD4<Float>] = []
        #endif

        init(vertices: [SIMD3<Float>], colors: [SIMD4<Float>], indices: [UInt32],
             meta: [SIMD2<Float>]? = nil, normals: [SIMD3<Float>]? = nil) {
            count = vertices.count
            self.vertices = vertices.withUnsafeBytes { Data($0) }
            self.colors = colors.withUnsafeBytes { Data($0) }
            self.indices = indices.withUnsafeBytes { Data($0) }
            self.meta = meta?.withUnsafeBytes { Data($0) }
            self.normals = normals?.withUnsafeBytes { Data($0) }
        }

        @MainActor
        func geometry() -> SCNGeometry {
            func source(_ data: Data, _ semantic: SCNGeometrySource.Semantic, _ components: Int,
                        stride: Int) -> SCNGeometrySource {
                SCNGeometrySource(
                    data: data, semantic: semantic, vectorCount: count, usesFloatComponents: true,
                    componentsPerVector: components, bytesPerComponent: MemoryLayout<Float>.size,
                    dataOffset: 0, dataStride: stride
                )
            }
            var sources = [
                source(vertices, .vertex, 3, stride: MemoryLayout<SIMD3<Float>>.stride),
                source(colors, .color, 4, stride: MemoryLayout<SIMD4<Float>>.stride)
            ]
            if let meta { sources.append(source(meta, .texcoord, 2, stride: MemoryLayout<SIMD2<Float>>.stride)) }
            if let normals { sources.append(source(normals, .normal, 3, stride: MemoryLayout<SIMD3<Float>>.stride)) }
            let points = meta != nil
            let element = SCNGeometryElement(
                data: indices, primitiveType: points ? .point : .triangles,
                primitiveCount: indices.count / MemoryLayout<UInt32>.stride / (points ? 1 : 3),
                bytesPerIndex: MemoryLayout<UInt32>.stride
            )
            if points {
                element.pointSize = 5.0
                element.minimumPointScreenSpaceRadius = 2.2
                element.maximumPointScreenSpaceRadius = 11.0
            }
            return SCNGeometry(sources: sources, elements: [element])
        }
    }

    static func prepare(_ layer: Layer, plot: MapPlot, scheme: ColorScheme) throws -> Self {
        try Task.checkCancellation()
        switch layer {
        case .cloud: return .cloud(try pointGeometry(plot, scheme: scheme))
        case .terrain: return .terrain(try terrainGeometry(plot, scheme: scheme))
        case .shadows: return .shadows(try shadowPixels(plot, scheme: scheme))
        }
    }

    static func srgbToLinear(_ c: SIMD3<Float>) -> SIMD3<Float> {
        SIMD3(pow(max(0, c.x), 2.2), pow(max(0, c.y), 2.2), pow(max(0, c.z), 2.2))
    }

    static func pointGeometry(_ plot: MapPlot, scheme: ColorScheme) throws -> Mesh {
        var vertices = [SIMD3<Float>]()
        var colors = [SIMD4<Float>]()
        var meta = [SIMD2<Float>]()
        vertices.reserveCapacity(plot.points.count)
        colors.reserveCapacity(plot.points.count)
        meta.reserveCapacity(plot.points.count)
        let isDark = scheme == .dark
        for (index, point) in plot.points.enumerated() {
            if index.isMultiple(of: 512) { try Task.checkCancellation() }
            vertices.append(SIMD3(Float(point.horizontal.x), Float(point.z), -Float(point.horizontal.y)))
            // Slightly deepen colors in light mode so spheres remain vivid against bright studio chrome.
            let adjusted = isDark ? point.tint : (point.tint * 0.80)
            let lin = Self.srgbToLinear(adjusted)
            let alpha: Float = point.ink == .unknown && point.opacity > 0.5 ? 0.9 : Float(point.opacity)
            colors.append(SIMD4(lin.x, lin.y, lin.z, isDark ? alpha : min(1, alpha * 1.14)))
            let hNorm = Float(max(0.0, min(1.0, (point.z + 10.0) / 20.0)))
            meta.append(SIMD2(point.sizeScale, hNorm))
        }
        try Task.checkCancellation()
        let mesh = Mesh(vertices: vertices, colors: colors, indices: Array(0..<UInt32(vertices.count)), meta: meta)
        #if os(iOS)
        var result = mesh
        result.tickObstacles = try tickObstacles(vertices)
        return result
        #else
        return mesh
        #endif
    }

    #if os(iOS)
    // Keep sparse points exact. For a dense cloud, bound each occupied cell
    // once on the mesh worker. Orbiting never projects more than 125 spheres.
    private static func tickObstacles(_ vertices: [SIMD3<Float>]) throws -> [SIMD4<Float>] {
        guard vertices.count > 125 else { return vertices.map { SIMD4($0, 0) } }
        var low = [SIMD3<Float>](repeating: SIMD3(repeating: .infinity), count: 125)
        var high = [SIMD3<Float>](repeating: SIMD3(repeating: -.infinity), count: 125)
        func bin(_ value: Float) -> Int { Int(min(4, max(0, (value + 10) / 4))) }
        for (index, p) in vertices.enumerated() {
            if index.isMultiple(of: 512) { try Task.checkCancellation() }
            let cell = bin(p.x) + 5 * bin(p.y) + 25 * bin(p.z)
            low[cell] = simd_min(low[cell], p)
            high[cell] = simd_max(high[cell], p)
        }
        return low.indices.compactMap { i in
            guard low[i].x.isFinite else { return nil }
            return SIMD4((low[i] + high[i]) * 0.5, simd_distance(low[i], high[i]) * 0.5)
        }
    }
    #endif

    /// Builds a smooth Gaussian-filtered translucent 3D elevation sheet over occupied (X, Y) regions.
    static func terrainGeometry(_ plot: MapPlot, scheme: ColorScheme) throws -> Mesh? {
        guard !plot.points.isEmpty else { return nil }
        let n = 36
        var sumZ = [Float](repeating: 0, count: n * n)
        var sumW = [Float](repeating: 0, count: n * n)
        var sumR = [Float](repeating: 0, count: n * n)
        var sumG = [Float](repeating: 0, count: n * n)
        var sumB = [Float](repeating: 0, count: n * n)
        let scale = Float(n - 1) / 20.0
        for (index, p) in plot.points.enumerated() {
            if index.isMultiple(of: 512) { try Task.checkCancellation() }
            guard p.hasHeight else { continue }
            let gx = max(0, min(n - 1, Int(((Float(p.horizontal.x) + 10) * scale).rounded())))
            let gy = max(0, min(n - 1, Int(((Float(p.horizontal.y) + 10) * scale).rounded())))
            let idx = gy * n + gx
            sumZ[idx] += Float(p.z)
            sumW[idx] += 1
            sumR[idx] += p.tint.x
            sumG[idx] += p.tint.y
            sumB[idx] += p.tint.z
        }

        guard sumW.contains(where: { $0 > 0 }) else { return nil }

        // Two passes of separable 5-tap Gaussian blur for silky hills and valleys
        func blur(_ src: [Float]) throws -> [Float] {
            try Task.checkCancellation()
            let k: [Float] = [0.06, 0.24, 0.40, 0.24, 0.06]
            var tmp = [Float](repeating: 0, count: n * n)
            var dst = [Float](repeating: 0, count: n * n)
            for y in 0..<n {
                for x in 0..<n {
                    var acc: Float = 0
                    for d in -2...2 {
                        let xx = max(0, min(n - 1, x + d))
                        acc += src[y * n + xx] * k[d + 2]
                    }
                    tmp[y * n + x] = acc
                }
            }
            for x in 0..<n {
                for y in 0..<n {
                    var acc: Float = 0
                    for d in -2...2 {
                        let yy = max(0, min(n - 1, y + d))
                        acc += tmp[yy * n + x] * k[d + 2]
                    }
                    dst[y * n + x] = acc
                }
            }
            return dst
        }

        let w1 = try blur(blur(sumW))
        let z1 = try blur(blur(sumZ))
        let r1 = try blur(blur(sumR))
        let g1 = try blur(blur(sumG))
        let b1 = try blur(blur(sumB))

        var heights = [Float](repeating: Float(plot.thresholdZ), count: n * n)
        var vertices = [SIMD3<Float>]()
        var colors = [SIMD4<Float>]()
        vertices.reserveCapacity(n * n)
        colors.reserveCapacity(n * n)
        let isDark = scheme == .dark
        let step: Float = 20.0 / Float(n - 1)

        for y in 0..<n {
            for x in 0..<n {
                let i = y * n + x
                let w = w1[i]
                let h = w > 1e-4 ? (z1[i] / w) : Float(plot.thresholdZ)
                heights[i] = h
                let wx = -10.0 + Float(x) * step
                let wy = -10.0 + Float(y) * step
                vertices.append(SIMD3(wx, h, -wy))
                let rawTint: SIMD3<Float> = w > 1e-4
                    ? SIMD3(r1[i] / w, g1[i] / w, b1[i] / w)
                    : SIMD3(0.45, 0.50, 0.60)
                let lin = Self.srgbToLinear(isDark ? rawTint : rawTint * 0.92)
                let alpha = min(1.0, max(0.0, (w - 0.04) * 2.2)) * (isDark ? 0.30 : 0.24)
                colors.append(SIMD4(lin.x, lin.y, lin.z, alpha))
            }
        }

        try Task.checkCancellation()
        // Analytic central-difference normals
        var normals = [SIMD3<Float>]()
        normals.reserveCapacity(n * n)
        for y in 0..<n {
            for x in 0..<n {
                let xm = max(0, x - 1), xp = min(n - 1, x + 1)
                let ym = max(0, y - 1), yp = min(n - 1, y + 1)
                let dzdx = (heights[y * n + xp] - heights[y * n + xm]) / (Float(xp - xm) * step)
                let dzdy = (heights[yp * n + x] - heights[ym * n + x]) / (Float(yp - ym) * step)
                // Surface is (wx, h(wx, wy), -wy), so tangent_x = (1, dzdx, 0), tangent_y = (0, dzdy, -1)
                let nx = -dzdx
                let ny: Float = 1.0
                let nz = dzdy
                let inv = 1.0 / max(1e-5, sqrt(nx * nx + ny * ny + nz * nz))
                normals.append(SIMD3(nx * inv, ny * inv, nz * inv))
            }
        }

        var indices = [UInt32]()
        indices.reserveCapacity((n - 1) * (n - 1) * 6)
        for y in 0..<(n - 1) {
            for x in 0..<(n - 1) {
                let i00 = y * n + x
                let i10 = y * n + (x + 1)
                let i01 = (y + 1) * n + x
                let i11 = (y + 1) * n + (x + 1)
                if max(w1[i00], w1[i10], w1[i01], w1[i11]) < 0.05 { continue }
                indices += [UInt32(i00), UInt32(i10), UInt32(i11), UInt32(i00), UInt32(i11), UInt32(i01)]
            }
        }
        guard !indices.isEmpty else { return nil }
        return Mesh(vertices: vertices, colors: colors, indices: indices, normals: normals)
    }

    /// Bakes a soft height-attenuated cast shadow + colored underglow plinth beneath the cloud at floorY.
    static func shadowPixels(_ plot: MapPlot, scheme: ColorScheme) throws -> Data {
        let size = shadowSize
        var nearOcc = [Float](repeating: 0, count: size * size)
        var farOcc = [Float](repeating: 0, count: size * size)
        var glowR = [Float](repeating: 0, count: size * size)
        var glowG = [Float](repeating: 0, count: size * size)
        var glowB = [Float](repeating: 0, count: size * size)
        var glowW = [Float](repeating: 0, count: size * size)

        // Plinth spans [-10.8, 10.8] so shadows near the edge fade gracefully without clipping
        for (index, p) in plot.points.enumerated() {
            if index.isMultiple(of: 512) { try Task.checkCancellation() }
            let fx = (Float(p.horizontal.x) + halfSpan) / (2 * halfSpan)
            let fy = (halfSpan - Float(p.horizontal.y)) / (2 * halfSpan)
            let px = Int((fx * Float(size - 1)).rounded())
            let py = Int((fy * Float(size - 1)).rounded())
            guard px >= 0, px < size, py >= 0, py < size else { continue }
            let idx = py * size + px
            let hNorm = Float(max(0.0, min(1.0, (p.z + 10.0) / 20.0)))
            // Lower points cast sharper contact shadow; higher points cast softer, broader umbra
            nearOcc[idx] += (1.0 - 0.65 * hNorm) * Float(p.opacity)
            farOcc[idx] += (0.45 + 0.55 * hNorm) * Float(p.opacity)
            let gWeight = (0.35 + 0.65 * hNorm) * Float(p.opacity)
            glowR[idx] += p.tint.x * gWeight
            glowG[idx] += p.tint.y * gWeight
            glowB[idx] += p.tint.z * gWeight
            glowW[idx] += gWeight
        }

        func boxBlur(_ src: [Float], radius: Int) throws -> [Float] {
            var tmp = [Float](repeating: 0, count: size * size)
            var dst = [Float](repeating: 0, count: size * size)
            let inv = 1.0 / Float(2 * radius + 1)
            for y in 0..<size {
                if y.isMultiple(of: 16) { try Task.checkCancellation() }
                let row = y * size
                var sum: Float = 0
                for d in -radius...radius { sum += src[row + max(0, min(size - 1, d))] }
                for x in 0..<size {
                    tmp[row + x] = sum * inv
                    sum += src[row + min(size - 1, x + radius + 1)] - src[row + max(0, x - radius)]
                }
            }
            for x in 0..<size {
                if x.isMultiple(of: 16) { try Task.checkCancellation() }
                var sum: Float = 0
                for d in -radius...radius { sum += tmp[max(0, min(size - 1, d)) * size + x] }
                for y in 0..<size {
                    dst[y * size + x] = sum * inv
                    sum += tmp[min(size - 1, y + radius + 1) * size + x] - tmp[max(0, y - radius) * size + x]
                }
            }
            return dst
        }

        let crispShadow = try boxBlur(boxBlur(nearOcc, radius: 3), radius: 3)
        let softShadow = try boxBlur(boxBlur(farOcc, radius: 9), radius: 9)
        let bR = try boxBlur(glowR, radius: 8)
        let bG = try boxBlur(glowG, radius: 8)
        let bB = try boxBlur(glowB, radius: 8)
        let bW = try boxBlur(glowW, radius: 8)

        let maxNear = max(0.001, crispShadow.max() ?? 1)
        let maxFar = max(0.001, softShadow.max() ?? 1)
        let isDark = scheme == .dark

        var pixels = [UInt8](repeating: 0, count: size * size * 4)
        func byte(_ v: Float) -> UInt8 { UInt8(clamping: Int((max(0, min(1, v)) * 255).rounded())) }

        for y in 0..<size {
            try Task.checkCancellation()
            let uy = (Float(y) / Float(size - 1)) * 2 - 1 // -1..1
            for x in 0..<size {
                let ux = (Float(x) / Float(size - 1)) * 2 - 1
                let edgeDist = max(abs(ux), abs(uy))
                // Soft rounded square studio plinth mask
                let corner = hypot(max(0, abs(ux) - 0.88), max(0, abs(uy) - 0.88))
                let plinthMask = 1.0 - Float(max(0, min(1, (corner - 0.08) / 0.04)))
                if plinthMask <= 0.001 { continue }

                let i = y * size + x
                let sNear = log1p(crispShadow[i] * 10 / maxNear) / log1p(10)
                let sFar = log1p(softShadow[i] * 6 / maxFar) / log1p(6)
                let shadow = min(1.0, sNear * 0.62 + sFar * 0.50)

                let w = bW[i]
                let cR: Float = w > 1e-4 ? bR[i] / w : 0.4
                let cG: Float = w > 1e-4 ? bG[i] / w : 0.5
                let cB: Float = w > 1e-4 ? bB[i] / w : 0.6

                var r: Float, g: Float, b: Float, a: Float
                if isDark {
                    // Obsidian studio plinth with soft colored radiosity bounce & deep occlusion core
                    let base: Float = 0.13
                    let glow = sFar * 0.34
                    let ao = 1.0 - sNear * 0.55
                    r = (base + cR * glow) * ao
                    g = (base + 0.01 + cG * glow) * ao
                    b = (base + 0.03 + cB * glow) * ao
                    a = (0.28 + shadow * 0.44) * plinthMask
                } else {
                    // A translucent white floor washes out the projections on
                    // a light background. Keep a distinct core at each XY pair.
                    let shade = 1 - shadow * 0.48 - sNear * sNear * 0.14
                    let tint = sFar * 0.09
                    r = 0.89 * shade + cR * tint
                    g = 0.91 * shade + cG * tint
                    b = 0.94 * shade + cB * tint
                    a = plinthMask
                }
                // Subtle outer border hairline on the plinth
                if edgeDist > 0.965 {
                    let rim: Float = isDark ? 0.34 : 0.68
                    r = rim; g = rim; b = rim
                    a = max(a, 0.35 * plinthMask)
                }
                let pIdx = i * 4
                pixels[pIdx] = byte(r)
                pixels[pIdx + 1] = byte(g)
                pixels[pIdx + 2] = byte(b)
                pixels[pIdx + 3] = byte(a)
            }
        }
        return Data(pixels)
    }
}

#if os(macOS)
extension TasteScene: NSViewRepresentable {
    func makeNSView(context: Context) -> OrbitSCNView {
        makeSceneView(coordinator: context.coordinator)
    }

    func updateNSView(_ view: OrbitSCNView, context: Context) {
        view.reduceMotion = context.environment.accessibilityReduceMotion
        updateScene(context: context)
    }

    static func dismantleNSView(_ view: OrbitSCNView, coordinator: Coordinator) {
        coordinator.invalidateLayers()
    }
}
#elseif os(iOS)
extension TasteScene: UIViewRepresentable {
    func makeUIView(context: Context) -> OrbitSCNView {
        let view = makeSceneView(coordinator: context.coordinator)
        view.installGestures()
        return view
    }

    func updateUIView(_ view: OrbitSCNView, context: Context) {
        updateScene(context: context)
    }

    func sizeThatFits(_ proposal: ProposedViewSize, uiView: OrbitSCNView, context: Context) -> CGSize? {
        guard let width = proposal.width, let height = proposal.height, width.isFinite, height.isFinite else { return nil }
        return CGSize(width: width, height: height)
    }

    static func dismantleUIView(_ view: OrbitSCNView, coordinator: Coordinator) {
        coordinator.invalidateLayers()
    }
}
#endif

@MainActor
private struct TasteScene {
    let plot: MapPlot
    let axes: Axes
    let hasXY: Bool
    let selected: Int?
    let reset: Int
    let showTerrain: Bool
    let showShadows: Bool
    let select: (Int?) -> Void

    func makeCoordinator() -> Coordinator { Coordinator() }

    private func makeSceneView(coordinator: Coordinator) -> OrbitSCNView {
        let view = OrbitSCNView(frame: .zero, options: nil)
        view.backgroundColor = .clear
        let scene = SCNScene()
        view.scene = scene
        view.preferredFramesPerSecond = 120
        view.antialiasingMode = .multisampling4X
        view.allowsCameraControl = false
        coordinator.view = view
        coordinator.setupLights(in: scene)
        scene.rootNode.addChildNode(coordinator.shadowPlinth)
        scene.rootNode.addChildNode(coordinator.terrain)
        scene.rootNode.addChildNode(coordinator.frame)
        scene.rootNode.addChildNode(coordinator.cloud)
        scene.rootNode.addChildNode(coordinator.marker)
        scene.rootNode.addChildNode(coordinator.dropLine)
        scene.rootNode.addChildNode(coordinator.cameraNode)
        view.pointOfView = coordinator.cameraNode
        view.onOrbit = { [weak coordinator] dYaw, dPitch in
            coordinator?.orbit(dYaw: dYaw, dPitch: dPitch)
        }
        view.onPan = { [weak coordinator] dx, dy in
            coordinator?.pan(dx: dx, dy: dy)
        }
        view.onZoom = { [weak coordinator] mag in
            coordinator?.zoom(delta: mag)
        }
        view.onPick = { [weak coordinator] point in
            coordinator?.pick(at: point)
        }
        view.onViewportChange = { [weak coordinator] in
            coordinator?.fitViewport()
        }
        view.onBackingChange = { [weak coordinator] in
            coordinator?.refreshPointStyle()
        }
        return view
    }

    private func updateScene(context: Context) {
        let coordinator = context.coordinator
        coordinator.select = select
        coordinator.reduceMotion = context.environment.accessibilityReduceMotion
        if coordinator.lastReset != reset {
            coordinator.resetCamera(animated: coordinator.lastReset != nil)
            coordinator.lastReset = reset
        }
        let scheme = context.environment.colorScheme
        let schemeChanged = coordinator.scheme != scheme
        let plotChanged = coordinator.plot?.id != plot.id
        if schemeChanged || coordinator.axes != axes || coordinator.hasXY != hasXY || plotChanged || coordinator.typeSize != context.environment.dynamicTypeSize {
            coordinator.view?.scene?.background.contents = HIGColor.controlBackground.resolve(in: context.environment).cgColor
            coordinator.drawFrame(
                axes, hasXY: hasXY, thresholdZ: plot.thresholdZ, heightAxis: plot.heightAxis,
                environment: context.environment
            )
            coordinator.axes = axes
            coordinator.hasXY = hasXY
            coordinator.typeSize = context.environment.dynamicTypeSize
        }
        if plotChanged || schemeChanged {
            coordinator.plot = plot
            coordinator.scheme = scheme
            coordinator.invalidateLayers()
            coordinator.updateLights(for: scheme)
        }
        coordinator.updateLayers(showTerrain: showTerrain, showShadows: showShadows)
        if let selected, plot.points.indices.contains(selected) {
            let pos = plot.points[selected].position
            coordinator.marker.position = pos
            coordinator.marker.isHidden = false
            coordinator.updateDropLine(to: pos, environment: context.environment)
            coordinator.dropLine.isHidden = false
            coordinator.updateAnnotationScale()
        } else {
            #if os(iOS)
            let deselected = !coordinator.marker.isHidden
            #endif
            coordinator.marker.isHidden = true
            coordinator.dropLine.isHidden = true
            #if os(iOS)
            if deselected { coordinator.updateAnnotationScale() }
            #endif
        }
    }

    @MainActor
    final class Coordinator: NSObject {
        static let floorY: CGFloat = -10.35

        weak var view: OrbitSCNView?
        let cloud = SCNNode()
        let terrain = SCNNode()
        let shadowPlinth = SCNNode()
        let frame = SCNNode()
        let marker = SCNNode()
        let dropLine = SCNNode()
        private let projectionStem = SCNNode()
        private let projectionRing = SCNNode()
        private enum CaptionAxis { case x, y, z }
        private struct Caption {
            let node: SCNNode
            let size: CGSize
            let anchor: SCNVector3
            let axis: CaptionAxis?
            let isTick: Bool
        }
        private var captions: [Caption] = []
        #if os(iOS)
        private var tickObstacles: [SIMD4<Float>] = []
        #endif
        private var axisShafts: [SCNNode] = []
        private let keyLightNode = SCNNode()
        private let fillLightNode = SCNNode()
        private let ambientLightNode = SCNNode()
        let cameraNode: SCNNode = {
            let node = SCNNode()
            let cam = SCNCamera()
            cam.fieldOfView = 42
            cam.zNear = 0.1
            cam.zFar = 500
            node.camera = cam
            return node
        }()
        var plot: MapPlot?
        var axes: Axes?
        var hasXY: Bool?
        var scheme: ColorScheme?
        var typeSize: DynamicTypeSize?
        var lastReset: Int?
        var select: ((Int?) -> Void)?
        var reduceMotion = false

        // Turntable orbit state: yaw around vertical Z-height axis, pitch clamped so horizon stays level.
        private var yaw: CGFloat = 0.62
        private var pitch: CGFloat = 0.44
        private static let homeDistance: CGFloat = 51
        private var distance: CGFloat = Coordinator.homeDistance
        private var target = SCNVector3(0, -0.4, 0)

        func setupLights(in scene: SCNScene) {
            let key = SCNLight()
            key.type = .directional
            key.intensity = 950
            keyLightNode.light = key
            keyLightNode.eulerAngles = SCNVector3(-0.82, 0.58, 0)
            scene.rootNode.addChildNode(keyLightNode)

            let fill = SCNLight()
            fill.type = .directional
            fill.intensity = 420
            fillLightNode.light = fill
            fillLightNode.eulerAngles = SCNVector3(-0.45, -2.35, 0)
            scene.rootNode.addChildNode(fillLightNode)

            let ambient = SCNLight()
            ambient.type = .ambient
            ambient.intensity = 340
            ambientLightNode.light = ambient
            scene.rootNode.addChildNode(ambientLightNode)
        }

        func updateLights(for scheme: ColorScheme) {
            let isDark = scheme == .dark
            keyLightNode.light?.color = isDark
                ? PlatformColor(red: 1.0, green: 0.97, blue: 0.94, alpha: 1)
                : PlatformColor(red: 1.0, green: 0.99, blue: 0.97, alpha: 1)
            keyLightNode.light?.intensity = isDark ? 1050 : 880
            fillLightNode.light?.color = isDark
                ? PlatformColor(red: 0.56, green: 0.74, blue: 1.0, alpha: 1)
                : PlatformColor(red: 0.78, green: 0.88, blue: 1.0, alpha: 1)
            fillLightNode.light?.intensity = isDark ? 480 : 420
            ambientLightNode.light?.intensity = isDark ? 290 : 420
        }

        func resetCamera(animated: Bool) {
            yaw = 0.62
            pitch = 0.44
            distance = Self.homeDistance
            target = SCNVector3(0, -0.4, 0)
            applyCamera(animated: animated && !reduceMotion)
        }

        func orbit(dYaw: CGFloat, dPitch: CGFloat) {
            yaw += dYaw
            pitch = max(-.pi * 0.46, min(.pi * 0.46, pitch + dPitch))
            applyCamera(animated: false)
        }

        func zoom(delta: CGFloat) {
            let factor = max(0.5, min(1.5, 1.0 - delta))
            distance = max(10.0, min(90.0, distance * factor))
            applyCamera(animated: false)
        }

        func pan(dx: CGFloat, dy: CGFloat) {
            let scale = distance * 0.0018
            let rightX = cos(yaw), rightZ = -sin(yaw)
            let fwdX = -sin(yaw), fwdZ = -cos(yaw)
            target = SCNVector3(
                max(-12, min(12, CGFloat(target.x) - dx * scale * rightX + dy * scale * fwdX)),
                max(-12, min(12, CGFloat(target.y))),
                max(-12, min(12, CGFloat(target.z) - dx * scale * rightZ + dy * scale * fwdZ))
            )
            applyCamera(animated: false)
        }

        private func applyCamera(animated: Bool) {
            let horiz = distance * cos(pitch)
            let pos = SCNVector3(
                CGFloat(target.x) + horiz * sin(yaw),
                CGFloat(target.y) + distance * sin(pitch),
                CGFloat(target.z) + horiz * cos(yaw)
            )
            SCNTransaction.begin()
            SCNTransaction.animationDuration = animated ? 0.25 : 0.0
            cameraNode.position = pos
            cameraNode.look(at: target, up: SCNVector3(0, 1, 0), localFront: SCNVector3(0, 0, -1))
            updateAnnotationScale()
            SCNTransaction.commit()
        }

        func fitViewport() {
            guard let size = view?.bounds.size, min(size.width, size.height) > 0 else { return }
            // Use the short side for the field of view, including in portrait and Split View.
            cameraNode.camera?.projectionDirection = size.width < size.height ? .horizontal : .vertical
            updateAnnotationScale()
        }

        func updateAnnotationScale() {
            guard let size = view?.bounds.size, let camera = cameraNode.camera else { return }
            let span = min(size.width, size.height)
            guard span > 0 else { return }
            let frustum = 2 * tan(camera.fieldOfView * .pi / 360) / span
            func unitsPerPoint(at position: SCNVector3) -> CGFloat {
                max(0.001, -CGFloat(cameraNode.convertPosition(position, from: nil).z) * frustum)
            }
            // SceneKit's line primitive is only one pixel wide, even at 3×.
            // Keep the three principal axes about 1.4 points wide at any zoom.
            for shaft in axisShafts {
                let radius = unitsPerPoint(at: shaft.position) * 0.7
                shaft.scale = SCNVector3(radius, 1, radius)
            }
            func project(_ position: SCNVector3) -> CGPoint {
                let local = cameraNode.convertPosition(position, from: nil)
                let unit = max(0.001, -CGFloat(local.z) * frustum)
                return CGPoint(x: CGFloat(local.x) / unit, y: CGFloat(local.y) / unit)
            }
            // Screen normals keep horizontal captions clear of the grid at
            // every pitch. A fixed world-space offset collapses near the horizon.
            let origin = project(SCNVector3(-10, Self.floorY, 10))
            let middle = project(SCNVector3(0, Self.floorY, 0))
            func outward(_ end: SCNVector3) -> CGPoint {
                let p = project(end)
                let dx = p.x - origin.x, dy = p.y - origin.y
                let sign: CGFloat = dx * (middle.y - origin.y) - dy * (middle.x - origin.x) > 0 ? 1 : -1
                let factor = sign / max(1, hypot(dx, dy))
                return CGPoint(x: dy * factor, y: -dx * factor)
            }
            let xNormal = outward(SCNVector3(10, Self.floorY, 10))
            let yNormal = outward(SCNVector3(-10, Self.floorY, -10))
            let viewport = CGRect(x: -size.width / 2, y: -size.height / 2, width: size.width, height: size.height)
            // Axis titles have priority over tick values when orbiting or zooming out.
            var occupied: [CGRect] = []
            #if os(iOS)
            var checkedCloud = false
            // A tick can clear every point and title yet still straddle the Y
            // shaft. Its screen bounds and normal suffice for a segment/box test.
            let yEnd = project(SCNVector3(-10, Self.floorY, -10))
            let yBounds = CGRect(
                x: origin.x, y: origin.y, width: yEnd.x - origin.x, height: yEnd.y - origin.y
            ).standardized.insetBy(dx: -1, dy: -1)
            #endif
            for caption in captions {
                #if os(iOS)
                if caption.isTick && !checkedCloud {
                    checkedCloud = true
                    reserveCloud(in: &occupied, frustum: frustum, viewport: viewport)
                    if !marker.isHidden {
                        let point = project(marker.position)
                        occupied.append(CGRect(x: point.x - 14, y: point.y - 14, width: 28, height: 28))
                    }
                }
                #endif
                let node = caption.node
                let local = cameraNode.convertPosition(caption.anchor, from: nil)
                let unit = max(0.001, -CGFloat(local.z) * frustum)
                node.scale = SCNVector3(unit, unit, unit)
                var center = CGPoint(x: CGFloat(local.x) / unit, y: CGFloat(local.y) / unit)
                let w = caption.size.width, h = caption.size.height
                if caption.axis == .z {
                    // The far end of Y and the bottom of Z meet. Place the Z
                    // number on the other side of the shaft when they collide.
                    let margin = w / 2 + 8
                    let left = CGRect(x: center.x - margin - w / 2, y: center.y - h / 2, width: w, height: h)
                    let blocked = !viewport.contains(left) || occupied.contains { $0.intersects(left) }
                    center.x += blocked ? margin : -margin
                } else if let axis = caption.axis {
                    let normal = axis == .x ? xNormal : yNormal
                    let margin = 4 + (abs(normal.x) * w + abs(normal.y) * h) / 2
                    #if os(iOS)
                    // On a short landscape plot slide the Y title along its
                    // shaft, leaving room above it for both corner values.
                    if axis == .y, !caption.isTick, size.width > size.height {
                        let gap = hypot(yEnd.x - center.x, yEnd.y - center.y)
                        let run = hypot(origin.x - center.x, origin.y - center.y)
                        let shift = min(0.65, max(0, w - gap) / max(1, run))
                        center.x += (origin.x - center.x) * shift
                        center.y += (origin.y - center.y) * shift
                    }
                    #endif
                    if axis == .y, caption.anchor.z < 0 {
                        // Leave a gap between the last digit of +10 and the Z shaft.
                        let offset = max(abs(normal.x * margin), w / 2 + 5)
                        center.x += normal.x < 0 ? -offset : offset
                        #if os(iOS)
                        // Keep Z −10 on the same side as the other Z values
                        // when both axes meet at the back corner of the floor.
                        center.y += normal.y * h * 0.8
                        #endif
                    } else {
                        center.x += normal.x * margin
                    }
                    center.y += normal.y * margin
                }
                #if os(iOS)
                // Y +10 and Z −10 share the back corner. If the wider labels
                // collide, try nearby slots on either side of the Z shaft.
                let atCorner = (caption.axis == .y && caption.anchor.z < 0)
                    || (caption.axis == .z && caption.anchor.y < 0)
                if atCorner && local.z < 0 {
                    let opposite = 2 * CGFloat(local.x) / unit - center.x
                    let clearance = (abs(yNormal.x) * w + abs(yNormal.y) * h) / 2 + 1
                    var placed = false
                    placement: for step in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8, -8] {
                        let y = center.y + CGFloat(step) * h / 4
                        for x in [center.x, opposite] {
                            let slot = CGRect(x: x - w / 2, y: y - h / 2, width: w, height: h)
                            if yBounds.intersects(slot) {
                                let distance = (x - origin.x) * yNormal.x + (y - origin.y) * yNormal.y
                                if abs(distance) < clearance { continue }
                            }
                            guard viewport.contains(slot), !occupied.contains(where: { $0.intersects(slot) }) else { continue }
                            center = CGPoint(x: x, y: y)
                            placed = true
                            break placement
                        }
                    }
                    if !placed { node.isHidden = true; continue }
                }
                #endif
                if caption.axis != nil {
                    let displaced = SCNVector3(center.x * unit, center.y * unit, CGFloat(local.z))
                    node.position = cameraNode.convertPosition(displaced, to: nil)
                }
                let rect = CGRect(x: center.x - w / 2, y: center.y - h / 2, width: w, height: h)
                node.isHidden = local.z >= 0 || !viewport.contains(rect) || occupied.contains { $0.intersects(rect) }
                if !node.isHidden { occupied.append(rect) }
            }
            if !marker.isHidden {
                let unit = unitsPerPoint(at: marker.position)
                marker.scale = SCNVector3(unit, unit, unit)
                let radius = unitsPerPoint(at: projectionStem.position) * 0.55
                projectionStem.scale = SCNVector3(radius, 1, radius)
                let ring = unitsPerPoint(at: projectionRing.position)
                projectionRing.scale = SCNVector3(ring, ring, ring)
            }
        }

        #if os(iOS)
        private func reserveCloud(in occupied: inout [CGRect], frustum: CGFloat, viewport: CGRect) {
            let transform = cameraNode.simdWorldTransform.inverse
            let padding = CGFloat(Self.pointStyle(scale: 1).z) * 0.5 + 1
            occupied.reserveCapacity(occupied.count + tickObstacles.count + 8)
            for sphere in tickObstacles {
                let local = transform * SIMD4(sphere.x, sphere.y, sphere.z, 1)
                let depth = -CGFloat(local.z)
                let radius = CGFloat(sphere.w)
                guard depth + radius > 0 else { continue }
                guard depth > radius else {
                    occupied.append(viewport)
                    return
                }
                let x = CGFloat(local.x) / (depth * frustum)
                let y = CGFloat(local.y) / (depth * frustum)
                // Include perspective growth at the nearer face of a cell.
                let extent = padding + radius * (1 / frustum + max(abs(x), abs(y))) / (depth - radius)
                let rect = CGRect(x: x - extent, y: y - extent, width: extent * 2, height: extent * 2)
                if viewport.intersects(rect) { occupied.append(rect) }
            }
        }
        #endif

        private var builds: [TasteBuffers.Layer: Task<Void, Never>] = [:]
        private var ready: Set<TasteBuffers.Layer> = []
        private var dropPosition: SCNVector3?

        func invalidateLayers() {
            for task in builds.values { task.cancel() }
            builds.removeAll()
            ready.removeAll()
            cloud.geometry = nil
            #if os(iOS)
            tickObstacles.removeAll()
            #endif
            terrain.geometry = nil
            shadowPlinth.geometry = nil
            dropPosition = nil
        }

        func updateLayers(showTerrain: Bool, showShadows: Bool) {
            guard let plot, let scheme else { return }
            terrain.isHidden = !showTerrain
            shadowPlinth.isHidden = !showShadows
            for layer in TasteBuffers.Layer.allCases {
                if (layer == .terrain && !showTerrain) || (layer == .shadows && !showShadows) {
                    builds.removeValue(forKey: layer)?.cancel()
                    continue
                }
                guard !ready.contains(layer), builds[layer] == nil else { continue }
                builds[layer] = Task.detached(priority: .userInitiated) { [weak self] in
                    guard let buffers = try? TasteBuffers.prepare(layer, plot: plot, scheme: scheme) else { return }
                    await self?.install(buffers, for: layer, plotID: plot.id, scheme: scheme)
                }
            }
        }

        private func install(_ buffers: TasteBuffers, for layer: TasteBuffers.Layer, plotID: UUID, scheme: ColorScheme) {
            guard !Task.isCancelled, plot?.id == plotID, self.scheme == scheme else { return }
            builds[layer] = nil
            // A completed terrain with no scored cells is also a cached result.
            ready.insert(layer)
            switch buffers {
            case .cloud(let mesh):
                let geometry = mesh.geometry()
                let material = SCNMaterial()
                material.blendMode = .alpha
                if let program = TasteMetalProgram.shared {
                    material.program = program
                    material.writesToDepthBuffer = true
                } else {
                    material.lightingModel = .constant
                }
                geometry.materials = [material]
                cloud.renderingOrder = 3
                cloud.geometry = geometry
                #if os(iOS)
                tickObstacles = mesh.tickObstacles
                updateAnnotationScale()
                #endif
                refreshPointStyle()
            case .terrain(let mesh):
                terrain.geometry = mesh.map { terrainGeometry($0, scheme: scheme) }
            case .shadows(let pixels):
                updateShadowPlinth(pixels)
            }
        }

        private static func pointStyle(scale: Float) -> SIMD4<Float> {
            SIMD4(8.1, 3.6, 13.5, scale)
        }

        func refreshPointStyle() {
            guard let material = cloud.geometry?.firstMaterial, material.program != nil, let scheme else { return }
            #if os(macOS)
            let backingScale = Float(view?.window?.backingScaleFactor ?? NSScreen.main?.backingScaleFactor ?? 2)
            #elseif os(iOS)
            let backingScale = Float(view?.traitCollection.displayScale ?? 2.0)
            #endif
            let isDark = scheme == .dark
            let fogRGB: SIMD3<Float> = isDark
                ? TasteBuffers.srgbToLinear(SIMD3(0.11, 0.12, 0.15))
                : TasteBuffers.srgbToLinear(SIMD3(0.95, 0.96, 0.98))
            var params = TasteShaderParams(
                fogColor: SIMD4(fogRGB.x, fogRGB.y, fogRGB.z, isDark ? 0.30 : 0.075),
                lightDir: SIMD4(-0.42, 0.56, 0.71, isDark ? 1.0 : 0.0),
                pointStyle: Self.pointStyle(scale: backingScale)
            )
            let data = withUnsafeBytes(of: &params) { Data($0) }
            material.setValue(data, forKey: "tasteParams")
        }

        private func terrainGeometry(_ mesh: TasteBuffers.Mesh, scheme: ColorScheme) -> SCNGeometry {
            let isDark = scheme == .dark
            let geometry = mesh.geometry()
            let material = SCNMaterial()
            material.lightingModel = .blinn
            material.specular.contents = PlatformColor(white: isDark ? 0.55 : 0.72, alpha: 1)
            material.shininess = 0.28
            material.isDoubleSided = true
            material.writesToDepthBuffer = false
            material.blendMode = .alpha
            geometry.materials = [material]
            terrain.renderingOrder = 2
            return geometry
        }

        private func updateShadowPlinth(_ pixels: Data) {
            let size = TasteBuffers.shadowSize, halfSpan = TasteBuffers.halfSpan
            guard let provider = CGDataProvider(data: pixels as CFData),
                  let space = CGColorSpace(name: CGColorSpace.sRGB),
                  let cgImage = CGImage(
                      width: size, height: size, bitsPerComponent: 8, bitsPerPixel: 32,
                      bytesPerRow: size * 4, space: space,
                      bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.last.rawValue),
                      provider: provider, decode: nil, shouldInterpolate: true, intent: .defaultIntent
                  ) else { return }

            let plane = SCNPlane(width: CGFloat(halfSpan * 2), height: CGFloat(halfSpan * 2))
            let mat = SCNMaterial()
            mat.lightingModel = .constant
            mat.diffuse.contents = cgImage
            mat.isDoubleSided = true
            mat.writesToDepthBuffer = false
            mat.blendMode = .alpha
            plane.materials = [mat]
            shadowPlinth.geometry = plane
            shadowPlinth.eulerAngles = SCNVector3(-CGFloat.pi / 2, 0, 0)
            shadowPlinth.position = SCNVector3(0, Self.floorY, 0)
            shadowPlinth.renderingOrder = 0
        }

        func drawFrame(_ axes: Axes, hasXY: Bool, thresholdZ: Double, heightAxis: MapHeightAxis, environment: EnvironmentValues) {
            frame.childNodes.forEach { $0.removeFromParentNode() }
            captions.removeAll(keepingCapacity: true)
            axisShafts.removeAll(keepingCapacity: true)
            let light = environment.colorScheme == .light
            // Thin antialiased lines on a light SceneKit surface lose contrast when
            // blended twice. Resolve the grid against the actual background first.
            func gridColor(_ strength: Double) -> Color {
                light ? HIGColor.controlBackground.mix(with: .primary, by: strength) : .primary.opacity(strength)
            }
            func lines(_ vertices: [SCNVector3], _ color: Color, order: Int = 1) {
                let element = SCNGeometryElement(indices: Array(0..<UInt16(vertices.count)), primitiveType: .line)
                let geometry = SCNGeometry(sources: [SCNGeometrySource(vertices: vertices)], elements: [element])
                let material = SCNMaterial()
                material.lightingModel = .constant
                material.diffuse.contents = color.resolve(in: environment).cgColor
                material.writesToDepthBuffer = false
                geometry.materials = [material]
                let node = SCNNode(geometry: geometry)
                node.renderingOrder = order
                frame.addChildNode(node)
            }

            let yFloor = Self.floorY
            // Keep the grid independent of the optional shadow texture.
            var minor: [SCNVector3] = []
            var major: [SCNVector3] = []
            var ticks: [SCNVector3] = []
            for step in -4...4 {
                let t = CGFloat(step) * 2.5
                let length: CGFloat = step.isMultiple(of: 2) ? 0.52 : 0.26
                ticks += [SCNVector3(-10, t, -10), SCNVector3(-10 - length, t, -10)]
                guard abs(step) < 4 else { continue }
                let stripe = [
                    SCNVector3(t, yFloor, -10), SCNVector3(t, yFloor, 10),
                    SCNVector3(-10, yFloor, t), SCNVector3(10, yFloor, t)
                ]
                if step.isMultiple(of: 2) { major += stripe } else { minor += stripe }
            }
            lines(minor, gridColor(light ? 0.23 : 0.13))
            lines(major, gridColor(light ? 0.42 : 0.26))
            lines(ticks, gridColor(0.72))

            let pillars: [SCNVector3] = [
                SCNVector3(10, yFloor, -10), SCNVector3(10, 10, -10),
                SCNVector3(-10, yFloor, 10), SCNVector3(-10, 10, 10),
                SCNVector3(-10, yFloor, -10), SCNVector3(10, yFloor, -10),
                SCNVector3(10, yFloor, -10), SCNVector3(10, yFloor, 10),
            ]
            lines(pillars, gridColor(light ? 0.25 : 0.14))

            // Subtle translucent decision-threshold (Import) or neutral-zero (Rank) horizon frame
            let tz = CGFloat(thresholdZ)
            let horizon: [SCNVector3] = [
                SCNVector3(-10, tz, -10), SCNVector3(10, tz, -10),
                SCNVector3(10, tz, -10), SCNVector3(10, tz, 10),
                SCNVector3(10, tz, 10), SCNVector3(-10, tz, 10),
                SCNVector3(-10, tz, 10), SCNVector3(-10, tz, -10),
            ]
            let tint = heightAxis == .rank ? Color.purple : Color.orange
            lines(horizon, light ? HIGColor.controlBackground.mix(with: tint, by: 0.65) : tint.opacity(0.32))

            func caption(_ title: String, at position: SCNVector3, tint: Color,
                         size: CGFloat = 13, axis: CaptionAxis? = nil) {
                let text = SCNText(string: title, extrusionDepth: 0)
                #if os(iOS)
                let fontSize = min(size * 1.65, UIFontMetrics(forTextStyle: .caption1).scaledValue(for: size))
                #else
                let fontSize = size
                #endif
                text.font = PlatformFont.systemFont(ofSize: fontSize, weight: .semibold)
                text.flatness = 0.15
                let material = SCNMaterial()
                material.lightingModel = .constant
                material.diffuse.contents = tint.resolve(in: environment).cgColor
                material.writesToDepthBuffer = false
                text.materials = [material]
                let node = SCNNode(geometry: text)
                let box = node.boundingBox
                let centerX = (CGFloat(box.min.x) + CGFloat(box.max.x)) / 2
                let centerY = (CGFloat(box.min.y) + CGFloat(box.max.y)) / 2
                node.pivot = SCNMatrix4MakeTranslation(.init(centerX), .init(centerY), 0)
                node.position = position
                node.constraints = [SCNBillboardConstraint()]
                node.renderingOrder = 6
                frame.addChildNode(node)
                let bounds = CGSize(width: CGFloat(box.max.x - box.min.x) + 6,
                                    height: CGFloat(box.max.y - box.min.y) + 4)
                // A threshold or grid line can pass directly behind a title as
                // the camera orbits. Mask just the title, leaving points in front.
                if size >= 13 {
                    let backdrop = SCNPlane(width: bounds.width, height: bounds.height)
                    backdrop.cornerRadius = 3
                    let fill = SCNMaterial()
                    fill.lightingModel = .constant
                    fill.diffuse.contents = HIGColor.controlBackground.resolve(in: environment).cgColor
                    fill.writesToDepthBuffer = false
                    backdrop.materials = [fill]
                    let plate = SCNNode(geometry: backdrop)
                    plate.position = SCNVector3(centerX, centerY, -0.01)
                    plate.renderingOrder = 5
                    node.addChildNode(plate)
                }
                captions.append(Caption(node: node, size: bounds, anchor: position, axis: axis, isTick: size < 13))
            }

            let origin = SCNVector3(-10, yFloor, 10)
            let zTint: Color = heightAxis == .rank ? .purple : .orange
            func shaft(at center: SCNVector3, length: CGFloat = 20, tint: Color, rotation: SCNVector3) {
                let tube = SCNCylinder(radius: 1, height: length)
                tube.radialSegmentCount = 8
                let material = SCNMaterial()
                let color = light ? tint.mix(with: .black, by: 0.27) : tint
                material.lightingModel = .constant
                material.diffuse.contents = color.resolve(in: environment).cgColor
                material.writesToDepthBuffer = false
                tube.materials = [material]
                let node = SCNNode(geometry: tube)
                node.position = center
                node.eulerAngles = rotation
                node.scale = SCNVector3(0.06, 1, 0.06)
                node.renderingOrder = 2
                frame.addChildNode(node)
                axisShafts.append(node)
            }
            shaft(at: SCNVector3(0, yFloor, 10), tint: .blue, rotation: SCNVector3(0, 0, CGFloat.pi / 2))
            shaft(at: SCNVector3(-10, yFloor, 0), tint: .teal, rotation: SCNVector3(CGFloat.pi / 2, 0, 0))
            shaft(at: SCNVector3(-10, (10 + yFloor) / 2, -10), length: 10 - yFloor,
                  tint: zTint, rotation: SCNVector3Zero)
            caption(axes.x, at: SCNVector3(0, yFloor, 10), tint: .primary, axis: .x)
            #if os(iOS)
            // Shift one grid step toward the near end so the title also
            // leaves room for Z −10 on the left of the shaft at the home angle.
            caption(axes.y, at: SCNVector3(-10, yFloor, 2.5), tint: .primary, axis: .y)
            #else
            caption(axes.y, at: SCNVector3(-10, yFloor, 0), tint: .primary, axis: .y)
            #endif
            caption(heightAxis.axisLabel, at: SCNVector3(-10, 12.6, -10), tint: .primary)
            let tickTint = gridColor(light ? 0.84 : 0.68)
            caption("−10", at: origin, tint: tickTint, size: 11, axis: .x)
            caption("+10", at: SCNVector3(10, yFloor, 10), tint: tickTint, size: 11, axis: .x)
            #if os(iOS)
            caption(hasXY ? "Y +10" : "\(axes.y) +10", at: SCNVector3(-10, yFloor, -10), tint: tickTint, size: 11, axis: .y)
            caption("Z −10", at: SCNVector3(-10, -10, -10), tint: tickTint, size: 11, axis: .z)
            caption("0", at: SCNVector3(-10, 0, -10), tint: tickTint, size: 11, axis: .z)
            caption("+10", at: SCNVector3(-10, 10, -10), tint: tickTint, size: 11, axis: .z)
            #else
            caption("+10", at: SCNVector3(-10, yFloor, -10), tint: tickTint, size: 11, axis: .y)
            for (tick, text) in [(-10, "−10"), (0, "0"), (10, "+10")] {
                caption(text, at: SCNVector3(-10, tick, -10), tint: tickTint, size: 11, axis: .z)
            }
            #endif

            // A contrasting keyline keeps the focus ring visible against the cloud in either theme.
            marker.childNodes.forEach { $0.removeFromParentNode() }
            marker.constraints = [SCNBillboardConstraint()]
            func focusRing(_ thickness: CGFloat, _ color: Color, order: Int) {
                let ring = SCNTorus(ringRadius: 10, pipeRadius: thickness)
                let material = SCNMaterial()
                material.lightingModel = .constant
                material.diffuse.contents = color.resolve(in: environment).cgColor
                material.readsFromDepthBuffer = false
                material.writesToDepthBuffer = false
                ring.materials = [material]
                let halo = SCNNode(geometry: ring)
                halo.eulerAngles.x = .pi / 2
                halo.renderingOrder = order
                marker.addChildNode(halo)
            }
            focusRing(2.2, HIGColor.controlBackground, order: 10)
            focusRing(1.2, .accentColor, order: 11)
            updateAnnotationScale()
        }

        func updateDropLine(to pos: SCNVector3, environment: EnvironmentValues) {
            if let dropPosition, SCNVector3EqualToVector3(dropPosition, pos) { return }
            dropPosition = pos
            if projectionStem.parent == nil {
                dropLine.addChildNode(projectionStem)
                dropLine.addChildNode(projectionRing)
            }
            let accent = Color.accentColor.resolve(in: environment).cgColor
            let floorPoint = SCNVector3(CGFloat(pos.x), Self.floorY + 0.02, CGFloat(pos.z))
            let lineGeom = SCNCylinder(radius: 1, height: CGFloat(pos.y - floorPoint.y))
            lineGeom.radialSegmentCount = 8
            let lineMat = SCNMaterial()
            lineMat.lightingModel = .constant
            lineMat.diffuse.contents = Color.accentColor.opacity(0.75).resolve(in: environment).cgColor
            lineMat.writesToDepthBuffer = false
            lineGeom.materials = [lineMat]
            projectionStem.geometry = lineGeom
            projectionStem.position = SCNVector3(pos.x, (pos.y + floorPoint.y) / 2, pos.z)
            // Draw the projection below the label masks and above the cloud.
            projectionStem.renderingOrder = 4

            let disc = SCNTorus(ringRadius: 4, pipeRadius: 0.75)
            disc.firstMaterial?.lightingModel = .constant
            disc.firstMaterial?.diffuse.contents = accent
            disc.firstMaterial?.writesToDepthBuffer = false
            projectionRing.geometry = disc
            projectionRing.position = floorPoint
            projectionRing.renderingOrder = 4
        }

        func pick(at cursor: CGPoint) {
            guard let view, let plot, cloud.geometry != nil else { return }
            let camera = cameraNode.presentation
            let origin = view.projectPoint(camera.convertPosition(SCNVector3(0, 0, -5), to: nil))
            let above = view.projectPoint(camera.convertPosition(SCNVector3(0, 1, -5), to: nil))
            let originX = CGFloat(origin.x), originY = CGFloat(origin.y)
            guard originX > 0, originY > 0 else { return }
            let scaleX = view.bounds.midX / originX, scaleY = view.bounds.midY / originY
            #if os(macOS)
            let flip = (CGFloat(above.y) < originY) != view.isFlipped
            #elseif os(iOS)
            let flip = CGFloat(above.y) > originY
            #endif
            // The shader scales pixel diameters by the backing scale. The cursor is already in points.
            let style = Self.pointStyle(scale: 1)
            let slop: CGFloat = 5
            let maxRadius = CGFloat(style.z) / 2 + slop
            var best: Int?
            var bestIsExact = false
            var bestDistance = CGFloat.infinity
            var bestDepth = CGFloat.infinity
            for (index, point) in plot.points.enumerated() {
                let projected = view.projectPoint(point.position)
                guard (0...1).contains(CGFloat(projected.z)) else { continue }
                let x = CGFloat(projected.x) * scaleX
                let projectedY = CGFloat(projected.y) * scaleY
                let y = flip ? view.bounds.height - projectedY : projectedY
                let dx = x - cursor.x, dy = y - cursor.y
                let distance = dx * dx + dy * dy
                guard distance <= maxRadius * maxRadius, view.bounds.contains(CGPoint(x: x, y: y)) else { continue }
                // Camera-space depth matches the vertex shader regardless of reverse-Z projection.
                let depth = -CGFloat(camera.convertPosition(point.position, from: nil).z)
                guard depth > 0 else { continue }
                let diameter = style.x * point.sizeScale * 28 / max(0.5, Float(depth))
                let radius = CGFloat(min(style.z, max(style.y, diameter))) / 2
                let isExact = distance <= radius * radius
                let expanded = radius + slop
                guard distance <= expanded * expanded, isExact || !bestIsExact else { continue }
                if (isExact && !bestIsExact) || depth < bestDepth || (depth == bestDepth && distance < bestDistance) {
                    best = index
                    bestIsExact = isExact
                    bestDistance = distance
                    bestDepth = depth
                }
            }
            #if os(iOS)
            if best != nil { HIGHaptics.selection() }
            #endif
            select?(best)
        }
    }
}

// MARK: - Semantic vocabulary

private struct MapAdaptiveRow<Content: View>: View {
    @ViewBuilder let content: () -> Content

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10, content: content).fixedSize(horizontal: true, vertical: false)
            VStack(alignment: .leading, spacing: 6, content: content)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct TasteVocabulary: View {
    @Environment(AppState.self) private var app
    let hasXY: Bool
    let choose: (TasteVocabularyResult.Concept) -> Void
    @ViewState private var vocabulary: TasteVocabularyResult?
    @ViewState private var errorText: String?

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            MapAdaptiveRow {
                Text("Словарь вкуса").font(.headline)
                if let vocabulary { MetricPill("Охват \(vocabulary.coverage)") }
            }
            if let errorText {
                Text(errorText).foregroundStyle(HIGColor.detailText).textSelection(.enabled)
            } else if let vocabulary {
                Text("Выберите пару, чтобы найти первое понятие и исключить второе.")
                    .foregroundStyle(HIGColor.detailText).font(.callout)
                ScrollView {
                    VStack(alignment: .leading, spacing: 8) {
                        ForEach(vocabulary.concepts, id: \.positive) { pair in
                            Button { choose(pair) } label: {
                                VStack(alignment: .leading, spacing: 4) {
                                    Text("+ \(pair.positive)").fontWeight(.medium)
                                    Text("− \(pair.negative)")
                                    MapAdaptiveRow {
                                        if hasXY, let x = pair.x_corr { Text("X \(metric(x))") }
                                        if hasXY, let y = pair.y_corr { Text("Y \(metric(y))") }
                                        Text("Import \(metric(pair.import_corr))")
                                        Text("n = \(pair.support)")
                                    }
                                    .font(.caption.monospacedDigit()).foregroundStyle(HIGColor.detailText)
                                }
                                .padding(9).higContentCard(cornerRadius: 9)
                                .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                        }
                    }
                }
            } else {
                MapProgress(title: "Загрузка словаря…").frame(maxWidth: .infinity)
            }
        }
        .padding(16)
        #if os(macOS)
        .frame(width: 380, height: 440)
        #else
        .frame(idealWidth: 390, maxWidth: .infinity, idealHeight: 460, maxHeight: .infinity, alignment: .top)
        #endif
        .task {
            do {
                let result: TasteVocabularyResult = try await app.client.get("/api/search/taste-vocabulary")
                guard !Task.isCancelled else { return }
                if result.available, !result.concepts.isEmpty { vocabulary = result }
                else { errorText = result.problem ?? "Нет данных для словаря." }
            } catch {
                if !Task.isCancelled { errorText = error.localizedDescription }
            }
        }
    }
}

// MARK: - Concept discovery

private struct ConceptReport: View {
    let result: ConceptDiscoveryResult

    var body: some View {
        ScrollView {
            LazyVStack(alignment: .leading, spacing: 14) {
                VStack(alignment: .leading, spacing: 10) {
                    MapAdaptiveRow {
                        Text("Анализ модели").font(.headline)
                        MetricPill("Изображений \(result.analyzed)")
                        MetricPill("Осей \(result.axes.count)")
                    }
                    MapAdaptiveRow {
                        Text("R² \(metric(result.global_r2))")
                        Text("Ранг \(metric(result.effective_rank))").help("Эффективный ранг")
                        Text("cos ∇ \(metric(result.mean_grad_cosine))").help("Средний косинус градиентов")
                    }
                    .monospacedDigit()
                    EncoderBar(dino: result.encoder_share.dino, siglip: result.encoder_share.siglip)
                    if let problem = result.problem { Label(problem, systemImage: "exclamationmark.triangle") }
                    if result.axes.isEmpty { Text("Устойчивых осей не найдено.").foregroundStyle(HIGColor.detailText) }
                }
                .padding(14).higContentCard()

                ForEach(result.axes, id: \.axis_id) { item in
                    AxisCard(axis: result.axis, item: item)
                }
                if !result.blind_spots.isEmpty {
                    Text("Слепые зоны модели").font(.title3.weight(.semibold))
                    ForEach(result.blind_spots, id: \.cluster_id) { cluster in
                        VStack(alignment: .leading, spacing: 9) {
                            MapAdaptiveRow {
                                Text("Кластер \(cluster.cluster_id)").font(.headline)
                                MetricPill("Изображений \(cluster.count)")
                                MetricPill(cluster.replicated ? "Подтверждён" : "Не подтверждён",
                                           tint: cluster.replicated ? .green : .secondary, monospaced: false)
                            }
                            Text("MAE \(metric(cluster.mae))  ·  Общая MAE \(metric(cluster.overall_mae))  ·  Смещение \(metric(cluster.signed_bias))")
                            if cluster.eval_mae != nil || cluster.eval_bias != nil {
                                Text("Проверка  ·  MAE \(metric(cluster.eval_mae))  ·  Смещение \(metric(cluster.eval_bias))")
                                    .foregroundStyle(HIGColor.detailText)
                            }
                            ConceptStrip(items: cluster.exemplars)
                        }
                        .font(.callout.monospacedDigit()).padding(14).higContentCard()
                    }
                }
            }
            .padding(.horizontal, 16).padding(.bottom, 16)
        }
    }
}

private struct EncoderBar: View {
    @Environment(\.colorScheme) private var scheme
    let dino, siglip: Double

    var body: some View {
        let dinoColor = Color.blue.conceptInk(in: scheme)
        let siglipColor = Color.purple.conceptInk(in: scheme)
        VStack(spacing: 5) {
            MapAdaptiveRow {
                Text("DINOv3  \(percent(dino))").foregroundStyle(dinoColor)
                Text("SigLIP 2  \(percent(siglip))").foregroundStyle(siglipColor)
            }
            .font(.caption.monospacedDigit().weight(.medium))
            GeometryReader { proxy in
                let total = max(1, dino + siglip)
                HStack(spacing: 0) {
                    dinoColor.frame(width: proxy.size.width * max(0, dino) / total)
                    siglipColor.frame(width: proxy.size.width * max(0, siglip) / total)
                }
            }
            .frame(height: 6).background(.tertiary).clipShape(Capsule())
        }
        .accessibilityElement(children: .combine)
    }
}

private struct AxisCard: View {
    let axis: DiscoveryAxis
    let item: ConceptAxis

    var body: some View {
        VStack(alignment: .leading, spacing: 11) {
            MapAdaptiveRow {
                Text("Ось \(item.index)").font(.headline)
                Text(item.label_status == "verified_tags" ? "Проверенные теги" : "Визуальная ось")
                    .font(.caption).foregroundStyle(HIGColor.detailText)
            }
            MapAdaptiveRow {
                MetricPill("Дисперсия \(percent(item.variance_ratio))")
                MetricPill("ρ \(metric(item.score_corr))").help("Корреляция Спирмена с оценкой")
            }
            EncoderBar(dino: item.dino_share, siglip: item.siglip_share)
            AxisDirection(axis: axis, item: item, direction: 1)
            Divider()
            AxisDirection(axis: axis, item: item, direction: -1)
        }
        .padding(14).higContentCard()
    }
}

private struct AxisDirection: View {
    @Environment(AppState.self) private var app
    @Environment(\.colorScheme) private var scheme
    @Environment(\.dynamicTypeSize) private var typeSize
    let axis: DiscoveryAxis
    let item: ConceptAxis
    let direction: Int
    @ViewState private var searchID: UUID?
    @ViewState private var results: [ConceptImage]?
    @ViewState private var errorText: String?
    private var sign: String { direction == 1 ? "+" : "−" }
    private var tags: [ConceptAxis.Tag] { direction == 1 ? item.positive_tags : item.negative_tags }

    var body: some View {
        let stacked = typeSize >= .xxLarge
        let layout = stacked
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 4))
            : AnyLayout(HStackLayout(spacing: 8))
        VStack(alignment: .leading, spacing: 8) {
            layout {
                HStack(spacing: 8) {
                    Text(sign).font(.title3.bold())
                        .foregroundStyle((direction == 1 ? Color.green : Color.orange).conceptInk(in: scheme))
                    if item.label_status == "verified_tags", !tags.isEmpty {
                        ScrollView(.horizontal) {
                            HStack(spacing: 5) {
                                ForEach(tags) { tag in
                                    MetricPill(tag.tag, monospaced: false)
                                        .help("\(tag.category) · log odds \(metric(tag.log_odds)) · +\(tag.top_count) / −\(tag.bottom_count) · Авторов \(tag.artists)")
                                }
                            }
                        }
                        .scrollIndicators(.hidden)
                        .fixedSize(horizontal: false, vertical: true)
                    } else {
                        Text("Без проверенных тегов").font(.caption).foregroundStyle(HIGColor.detailText)
                    }
                    if !stacked { Spacer(minLength: 0) }
                }
                HStack(spacing: 6) {
                    if searchID != nil { ProgressView().controlSize(.small) }
                    Button {
                        clearResults()
                        errorText = nil
                        searchID = UUID()
                    } label: {
                        Text("Искать \(sign)")
                            #if os(iOS)
                            .mapControlTarget()
                            #endif
                    }
                    #if os(iOS)
                    .tint(HIGColor.link(in: scheme))
                    #endif
                    .controlSize(.regular)
                    .disabled(!item.steerable || searchID != nil)
                    .help(item.steerable ? "Поиск в streaming" : "Поиск по этой оси недоступен")
                }
                .layoutPriority(1)
            }
            ConceptStrip(items: direction == 1 ? item.positive_exemplars : item.negative_exemplars)
            if let errorText { Label(errorText, systemImage: "exclamationmark.triangle").textSelection(.enabled) }
            if let results {
                MapAdaptiveRow {
                    Text("streaming · \(results.count)").font(.subheadline.weight(.medium))
                    Button { clearResults() } label: {
                        Text("Скрыть")
                            .foregroundStyle(HIGColor.link(in: scheme))
                            .mapControlTarget()
                    }
                    .buttonStyle(.borderless)
                }
                if results.isEmpty { Text("Совпадений нет.").foregroundStyle(HIGColor.detailText) }
                else { ConceptStrip(items: results) }
            }
        }
        .task(id: searchID) {
            guard let id = searchID else { return }
            let body = AxisRequest(head: axis.head, axis: axis, axis_id: item.axis_id, direction: direction)
            do {
                let response: ConceptAxisSearchResult = try await app.client.post("/api/concepts/search-axis", body: body)
                guard !Task.isCancelled, searchID == id else { return }
                if response.available, response.axis_id == item.axis_id, response.direction == direction {
                    results = response.results
                } else {
                    errorText = response.problem ?? "Поиск по оси недоступен."
                }
            } catch {
                guard !Task.isCancelled, searchID == id else { return }
                errorText = error.localizedDescription
            }
            searchID = nil
        }
    }

    private func clearResults() {
        if app.selectedSection == .map, let inspected = app.inspectedImage,
           results?.contains(where: {
               $0.md5 == inspected.md5 && ($0.gallery ?? "") == inspected.gallery &&
                   ($0.image_id ?? $0.image.title) == inspected.imageID
           }) == true {
            app.clearInspector()
        }
        results = nil
    }
}

private struct ConceptStrip: View {
    @Environment(AppState.self) private var app
    @ScaledMetric(relativeTo: .caption) private var captionHeight: CGFloat = 24
    let items: [ConceptImage]
    @ViewState private var verified = Set<MapImage>()

    var body: some View {
        let visible = app.sfw ? items.filter { $0.image.resolved(using: verified).rating == "general" } : items
        content(visible)
            .task(id: items.map(\.image)) {
                guard app.sfw else { return }
                let nonce = app.sfwNonce
                let checked = await MapImage.verifyGeneral(items.map(\.image), client: app.client)
                guard !Task.isCancelled, nonce == app.sfwNonce, !app.isTogglingSfw else { return }
                verified = checked
            }
    }

    private var thumbnailSide: CGFloat { min(190, max(78, captionHeight * 2.25)) }

    @ViewBuilder
    private func content(_ items: [ConceptImage]) -> some View {
        let side = thumbnailSide
        if items.isEmpty {
            Text("Нет примеров").font(.caption).foregroundStyle(HIGColor.detailText)
        } else {
            ScrollView(.horizontal) {
                LazyHStack(spacing: 7) {
                    ForEach(items, id: \.md5) { item in
                        let image = item.image.resolved(using: verified)
                        Button { image.inspect(in: app) } label: {
                            VStack(spacing: 4) {
                                Group {
                                    if let path = image.thumbnail {
                                        RemoteImageView(path: path, maxPixelSize: 200, contentMode: .fill)
                                    } else {
                                        Text(image.title).font(.caption.monospaced()).foregroundStyle(HIGColor.detailText)
                                    }
                                }
                                .frame(width: side, height: side)
                                .background(HIGColor.windowBackground)
                                .clipShape(RoundedRectangle(cornerRadius: 8))
                                Text(metric(item.similarity ?? item.projection))
                                    .font(.caption.monospacedDigit()).foregroundStyle(HIGColor.detailText)
                            }
                        }
                        .buttonStyle(.plain)
                        .disabled(image.thumbnail == nil)
                        .help(detail(item)).accessibilityLabel(detail(item))
                    }
                }
            }
            .frame(height: side + 4 + captionHeight)
        }
    }

    private func detail(_ item: ConceptImage) -> String {
        var summary = [item.image.title]
        if let artist = item.artist { summary.append(artist) }
        if let similarity = item.similarity { summary.append("Сходство \(metric(similarity))") }
        if let projection = item.projection { summary.append("Проекция \(metric(projection))") }
        if let score = item.score { summary.append("Оценка \(metric(score))") }
        return summary.joined(separator: " · ")
    }
}
