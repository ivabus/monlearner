import Foundation
import MonLearnerCore
import SwiftUI

// MARK: - Shared review controls and requests

private enum ReviewAxis: String, CaseIterable, Sendable {
    case both, x, y

    var title: String { self == .both ? "X и Y" : rawValue.uppercased() }
}

private enum ReviewSource: String, Sendable {
    case oof, final
}

private func reviewValue<T: Comparable>(_ key: String, in range: ClosedRange<T>, fallback: T) -> T {
    guard let value = UserDefaults.standard.object(forKey: key) as? T, range.contains(value) else {
        return fallback
    }
    return value
}

private struct SourcePicker: View {
    @Binding var source: ReviewSource
    let oofAvailable: Bool
    var finalAvailable = true

    var body: some View {
        Picker("Прогноз", selection: $source) {
            Text("Вне фолда (OOF)").tag(ReviewSource.oof).disabled(!oofAvailable)
            Text("Итоговая модель").tag(ReviewSource.final).disabled(!finalAvailable)
        }
        .fixedSize()
        .help(oofAvailable ? "Источник прогнозов" : "В отчёте нет OOF-прогнозов")
    }
}

private struct AxisPicker: View {
    @Binding var axis: ReviewAxis

    var body: some View {
        Picker("Ось", selection: $axis) {
            ForEach(ReviewAxis.allCases, id: \.self) { axis in
                Text(axis.title).tag(axis)
            }
        }
        .pickerStyle(.segmented)
        .fixedSize()
    }
}

private struct GapControl: View {
    @Binding var value: Double

    var body: some View {
        HStack(spacing: 5) {
            Text("Расхождение от")
            TextField("Минимальное расхождение", value: Binding(
                get: { value },
                set: { value = min(29, max(0, $0)) }
            ), format: .number.grouping(.never))
            .labelsHidden()
            .frame(width: 60)
            .multilineTextAlignment(.trailing)
            Stepper("Минимальное расхождение", value: $value, in: 0...29, step: 0.25)
                .labelsHidden()
        }
        .monospacedDigit().fixedSize()
        .help("Минимальная разница оценок по выбранным осям, от 0 до 29")
    }
}

private struct ReviewSearch: View {
    @Binding var text: String

    var body: some View {
        HStack(spacing: 5) {
            Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
            TextField("ID / MD5", text: $text).textFieldStyle(.plain)
            if !text.isEmpty {
                Button("Очистить поиск", systemImage: "xmark.circle.fill") { text = "" }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .help("Очистить поиск")
            }
        }
        .padding(6)
        .frame(minWidth: 130, maxWidth: 260)
        .higContentCard(cornerRadius: 7)
    }
}

private func matchesReview(_ query: String, id: String, md5: String) -> Bool {
    if query.isEmpty { return true }
    if query.hasPrefix("#") { return id.contains(query.dropFirst()) }
    return id.contains(query) || md5.localizedCaseInsensitiveContains(query)
}

private func decimal(_ value: Double, digits: Int = 2) -> String {
    value.formatted(.number.precision(.fractionLength(0...digits)))
}

private struct ReviewRequest: Equatable {
    let client: ObjectIdentifier
    let nonce: Int
    let query: [URLQueryItem]
    let revision: Int
}

private enum ReviewUpdate<Report> {
    case replace(Report)
    case reload
    case savedWithWarning(String)
}

@MainActor
@Observable
private final class ReviewStore<Report: Decodable & Sendable> {
    var report: Report? {
        didSet { reportVersion += 1 }
    }
    private(set) var reportVersion = 0
    var failure: String?
    var revision = 0
    var saving = false
    var loadedRequest: ReviewRequest?
    var appendFailure: String?
    private(set) var selection: InspectedImage?
    private var generation = 0

    func reload() { revision += 1 }

    func inspect(_ image: InspectedImage, appState: AppState) {
        appState.inspect(image)
        if appState.inspectedImage?.identity == image.identity { selection = image }
    }

    func reconcileSelection(_ current: InspectedImage?, section: AppSection, appState: AppState) {
        guard appState.selectedSection == section, let selection else { return }
        if let current {
            if appState.inspectedImage?.identity == selection.identity, appState.inspectedImage != current {
                appState.inspect(current, openPanel: false)
            }
            self.selection = current
        } else {
            if appState.inspectedImage?.identity == selection.identity { appState.clearInspector() }
            self.selection = nil
        }
    }

    private func current(_ request: ReviewRequest, token: Int, appState: AppState) -> Bool {
        !Task.isCancelled && token == generation && request.revision == revision
            && request.nonce == appState.sfwNonce && request.client == ObjectIdentifier(appState.client)
            && !appState.isTogglingSfw
    }

    func load(_ path: String, request: ReviewRequest, appState: AppState) async {
        guard !Task.isCancelled else { return }
        generation += 1
        let token = generation
        let client = appState.client
        loadedRequest = nil
        appendFailure = nil
        do {
            // Coalesce rapid stepper changes before starting a CPU-bound pair search.
            if path == "/api/similar" {
                report = nil
                try await Task.sleep(for: .milliseconds(220))
            }
            guard current(request, token: token, appState: appState) else { return }
            let value: Report = try await client.get(path, query: request.query)
            guard current(request, token: token, appState: appState) else { return }
            report = value
            failure = nil
        } catch {
            guard current(request, token: token, appState: appState) else { return }
            report = nil
            failure = error.localizedDescription
        }
        loadedRequest = request
    }

    func save(
        _ appState: AppState, message: String? = nil,
        operation: @escaping @MainActor (APIClient) async throws -> ReviewUpdate<Report>
    ) {
        guard !saving, !appState.isTogglingSfw else { return }
        let client = appState.client
        let nonce = appState.sfwNonce
        saving = true
        Task {
            defer { saving = false }
            do {
                let updated = try await operation(client)
                guard client === appState.client, nonce == appState.sfwNonce, !appState.isTogglingSfw else {
                    reload()
                    return
                }
                appState.refreshInspector()
                switch updated {
                case .replace(let value): report = value
                case .reload: reload()
                case .savedWithWarning(let warning):
                    reload()
                    appState.showToast(warning, isError: true)
                    return
                }
                if let message { appState.showToast(message) }
            } catch {
                guard client === appState.client, nonce == appState.sfwNonce else { return }
                appState.showToast(error.localizedDescription, isError: true)
            }
        }
    }
}

private struct ReviewPage<Report: Decodable & Sendable, Controls: View, Results: View>: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    let title: String
    let path: String
    var query: [URLQueryItem] = []
    let store: ReviewStore<Report>
    @ViewBuilder let controls: () -> Controls
    @ViewBuilder let results: (Report) -> Results

    var body: some View {
        let request = ReviewRequest(client: ObjectIdentifier(appState.client), nonce: appState.sfwNonce,
                                    query: query, revision: store.revision)
        let current = store.loadedRequest == request
        VStack(spacing: 0) {
            HStack(alignment: .top, spacing: 12) {
                controls()
                Spacer(minLength: 0)
                Button(action: store.reload) {
                    Image(systemName: "arrow.clockwise")
                        .symbolEffect(.bounce, value: reduceMotion ? 0 : store.revision)
                }
                .buttonStyle(.borderless)
                .help("Обновить")
                .accessibilityLabel("Обновить")
                .disabled(!current)
            }
            .padding(14)
            Divider()
            if !current || appState.isTogglingSfw {
                ProgressView("Загрузка…").frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if let failure = store.failure {
                HIGEmptyState("Не удалось загрузить данные", symbol: "exclamationmark.triangle",
                              message: failure, actionTitle: "Повторить", action: store.reload)
            } else if let report = store.report {
                results(report)
            }
        }
        .disabled(store.saving || appState.isTogglingSfw)
        .overlay(alignment: .top) {
            if store.saving { ProgressView().progressViewStyle(.linear) }
        }
        .navigationTitle(title)
        .task(id: appState.isTogglingSfw ? nil : request) {
            guard !appState.isTogglingSfw else { return }
            await store.load(path, request: request, appState: appState)
        }
    }
}

// A new report invalidates the cache even when a saved edit leaves the row count unchanged.
private struct FilteredReviews<Filters: Hashable & Sendable, Row: Sendable, Content: View>: View {
    private struct Request: Equatable {
        let version: Int
        let filters: Filters
    }

    let version: Int
    let filters: Filters
    let select: @Sendable (Filters) async -> [Row]
    @ViewBuilder let content: (Filters, [Row]) -> Content
    @ViewState private var cached: (request: Request, rows: [Row])?

    var body: some View {
        let request = Request(version: version, filters: filters)
        VStack(spacing: 0) {
            if let cached {
                content(cached.request.filters, cached.rows)
                    .id(cached.request.filters)
                    .disabled(cached.request != request)
            } else {
                ProgressView("Фильтрация…").frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .task(id: request) {
            if cached?.request == request { return }
            if cached?.request.version == version {
                do { try await Task.sleep(for: .milliseconds(200)) }
                catch { return }
            }
            let rows = await select(filters)
            guard !Task.isCancelled else { return }
            cached = (request, rows)
        }
    }
}

private struct ReviewGrid<Row: Identifiable, Card: View, Footer: View>: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let rows: [Row]
    let summary: String
    let warning: String?
    let minimum: CGFloat
    let card: (Row) -> Card
    let footer: Footer

    init(rows: [Row], summary: String, warning: String?, minimum: CGFloat = 258,
         @ViewBuilder card: @escaping (Row) -> Card, @ViewBuilder footer: () -> Footer = { EmptyView() }) {
        self.rows = rows
        self.summary = summary
        self.warning = warning
        self.minimum = minimum
        self.card = card
        self.footer = footer()
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(summary)
                .font(.subheadline.monospacedDigit())
                .foregroundStyle(.secondary)
                .contentTransition(reduceMotion ? .identity : .numericText())
                .animation(reduceMotion ? nil : HIGMotion.snappy, value: summary)
            if let warning, !warning.isEmpty {
                Label(warning, systemImage: "exclamationmark.triangle")
                    .font(.callout).foregroundStyle(.orange)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 16).padding(.top, 12)

        if rows.isEmpty {
            HIGEmptyState("Совпадений нет", symbol: "magnifyingglass",
                          message: "Попробуйте изменить фильтры или параметры поиска.")
        } else {
            GeometryReader { proxy in
                let column: GridItem.Size = proxy.size.width < minimum + 28 ? .flexible() : .adaptive(minimum: minimum)
                ScrollView {
                    LazyVGrid(columns: [GridItem(column, spacing: 14, alignment: .top)], spacing: 14) {
                        ForEach(rows) { row in card(row) }
                    }
                    .padding(14)
                    footer
                }
            }
        }
    }
}

private struct ReviewThumbnail: View {
    let path: String
    var height: CGFloat = 172

    var body: some View {
        RemoteImageView(path: path)
            .frame(maxWidth: .infinity)
            .frame(height: height)
            .background(HIGColor.windowBackground)
            .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
            .accessibilityHidden(true)
    }
}

// MARK: - X/Y ratings

private struct ReviewPoint: Codable, Sendable, Equatable {
    let x: Double
    let y: Double

    var caption: String { "X \(decimal(x))  ·  Y \(decimal(y))" }
}

private struct ReviewSize: Decodable, Sendable {
    let width: Int
    let height: Int
    let file_size: Int64?

    var caption: String {
        let dimensions = "\(width)×\(height)"
        guard let file_size else { return dimensions }
        return dimensions + " · " + file_size.formatted(.byteCount(style: .file))
    }
}

private struct ReviewRating: Decodable, Sendable, Identifiable {
    let image_id: String
    let md5: String
    let x: Double
    let y: Double
    let size: ReviewSize?
    let name: String?

    var id: String { "\(image_id)/\(md5)" }
    var point: ReviewPoint { ReviewPoint(x: x, y: y) }
    var thumbnail: String { "/api/map/thumbnail/\(id)" }
    var preview: String { "/api/map/image/\(id)" }
    func inspected(sfwVerified: Bool) -> InspectedImage {
        InspectedImage(md5: md5, imageID: image_id, gallery: "", previewURL: preview,
                       originalURL: "/api/similar/original/\(id)", sfwVerified: sfwVerified)
    }

    func matches(_ item: InspectedImage) -> Bool {
        item.imageID == image_id && item.md5 == md5
    }

    func entry(changes: ReviewPoint? = nil) -> RatingEntry {
        RatingEntry(image_id: image_id, md5: md5, x: x, y: y, changes: changes)
    }
}

private struct RatingEntry: Encodable, Sendable {
    let image_id: String
    let md5: String
    let x: Double
    let y: Double
    let changes: ReviewPoint?
}

private struct RatingEdit: Encodable, Sendable {
    let entries: [RatingEntry]
}

private struct RatingEditResult: Decodable, Sendable {
    let ratings: [ReviewRating]
}

private struct EditRatingButton: View {
    let rating: ReviewRating
    let axes: Axes
    var prediction: ReviewPoint?
    let save: (RatingEdit) -> Void
    @ViewState private var editing = false
    @ViewState private var x = ""
    @ViewState private var y = ""

    private var point: ReviewPoint? {
        guard let x = Double(x.replacingOccurrences(of: ",", with: ".")),
              let y = Double(y.replacingOccurrences(of: ",", with: ".")),
              (-10...10).contains(x), (-10...10).contains(y) else { return nil }
        return ReviewPoint(x: x, y: y)
    }

    private func fill(_ point: ReviewPoint) {
        x = String(point.x)
        y = String(point.y)
    }

    var body: some View {
        Button("Исправить оценку", systemImage: "pencil") {
            fill(rating.point)
            editing = true
        }
        .popover(isPresented: $editing) {
            VStack(alignment: .leading, spacing: 12) {
                Text("Оценка #\(rating.image_id)").font(.headline)
                Grid(alignment: .leading, horizontalSpacing: 12) {
                    GridRow {
                        Text(axes.x)
                        TextField("X", text: $x).frame(width: 94)
                    }
                    GridRow {
                        Text(axes.y)
                        TextField("Y", text: $y).frame(width: 94)
                    }
                }
                .textFieldStyle(.roundedBorder)
                .monospacedDigit()
                Text("От −10 до +10 по каждой оси")
                    .font(.caption).foregroundStyle(point == nil ? Color.red : Color.secondary)
                if let prediction {
                    Button("Взять прогноз модели") { fill(prediction) }
                }
                HStack {
                    Spacer()
                    Button("Отмена") { editing = false }.keyboardShortcut(.cancelAction)
                    Button("Сохранить") {
                        guard let point else { return }
                        editing = false
                        save(RatingEdit(entries: [rating.entry(changes: point)]))
                    }
                    .keyboardShortcut(.defaultAction)
                    .disabled(point == nil || point == rating.point)
                }
            }
            .controlSize(.regular)
            .padding(16).frame(width: 290)
        }
    }
}

// MARK: - Similar images

private struct SimilarReport: Decodable, Sendable {
    var axes: Axes
    private(set) var pairs: [SimilarPair]
    private var seenPairIDs: Set<String>
    var count: Int
    var page: Int
    var pages: Int
    var covered: Int
    var rated: Int
    var warning: String?

    private enum CodingKeys: CodingKey { case axes, pairs, count, page, pages, covered, rated, warning }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        axes = try values.decode(Axes.self, forKey: .axes)
        count = try values.decode(Int.self, forKey: .count)
        page = try values.decode(Int.self, forKey: .page)
        pages = try values.decode(Int.self, forKey: .pages)
        covered = try values.decode(Int.self, forKey: .covered)
        rated = try values.decode(Int.self, forKey: .rated)
        warning = try values.decodeIfPresent(String.self, forKey: .warning)
        var seen = Set<String>()
        pairs = try values.decode([SimilarPair].self, forKey: .pairs).filter { seen.insert($0.id).inserted }
        seenPairIDs = seen
    }

    mutating func append(_ next: SimilarReport) {
        for pair in next.pairs where seenPairIDs.insert(pair.id).inserted {
            pairs.append(pair)
        }
        axes = next.axes
        count = next.count
        page = next.page
        pages = next.pages
        covered = next.covered
        rated = next.rated
        warning = next.warning
    }
}

private struct SimilarPair: Decodable, Sendable, Identifiable {
    let left: ReviewRating
    let right: ReviewRating
    let bits: Int?
    let similarity: Double?
    let gap: Double
    let smaller: Int?
    let affected_count: Int
    let affected_revision: String?

    var id: String { left.id < right.id ? "\(left.id)-\(right.id)" : "\(right.id)-\(left.id)" }
    var metric: String {
        if let similarity { return "cos \(decimal(similarity * 100)) %" }
        if let bits { return "pHash \(bits) бит" }
        return "—"
    }
}

private extension ReviewStore where Report == SimilarReport {
    func appendPairs(_ appState: AppState) async {
        guard !Task.isCancelled, let request = loadedRequest, let page = report?.page,
              let pages = report?.pages, page < pages else { return }
        generation += 1
        let token = generation
        guard current(request, token: token, appState: appState) else { return }
        appendFailure = nil
        let next = page + 1
        let query = request.query.map { $0.name == "page" ? URLQueryItem(name: "page", value: String(next)) : $0 }
        do {
            let result: SimilarReport = try await appState.client.get("/api/similar", query: query)
            guard current(request, token: token, appState: appState), loadedRequest == request else { return }
            guard result.page == next else {
                throw APIError(status: 200, message: "Список пар изменился. Обновите результаты.")
            }
            report?.append(result)
        } catch {
            guard current(request, token: token, appState: appState), loadedRequest == request else { return }
            appendFailure = error.localizedDescription
        }
    }
}

private struct RemoveSmaller: Encodable, Sendable {
    let entries: [RatingEntry]
    let smaller: Int
    let affected_count: Int
    let affected_revision: String?
}

private struct RemovalResult: Decodable, Sendable {
    struct SavedRating: Codable, Sendable {
        let image_id: String
        let md5: String
        let x: Double
        let y: Double
        let timestamp: String
        let phash: String
        let name: String?
    }

    let removed: SavedRating
    let aliases: [SavedRating]?
    let kept: JSONValue?
    let affected_count: Int

    // The restore endpoint expects the primary rating at the top level.
    struct Restore: Encodable, Sendable {
        let operation: RemovalResult
        private enum CodingKeys: CodingKey { case aliases, kept }

        func encode(to encoder: Encoder) throws {
            try operation.removed.encode(to: encoder)
            var container = encoder.container(keyedBy: CodingKeys.self)
            try container.encode(operation.aliases ?? [], forKey: .aliases)
            try container.encodeIfPresent(operation.kept, forKey: .kept)
        }
    }
}

private struct OpenMonbooruButton: View {
    @Environment(AppState.self) private var appState
    let rating: ReviewRating
    @ViewState private var opening = false

    var body: some View {
        Button {
            opening = true
            let nonce = appState.sfwNonce
            let client = appState.client
            Task {
                defer { opening = false }
                do {
                    let (_, meta) = try await client.getData(rating.preview)
                    guard nonce == appState.sfwNonce, client === appState.client, !appState.isTogglingSfw else { return }
                    guard let page = meta.header("X-Image-Page"), let url = URL(string: page),
                          let scheme = url.scheme?.lowercased(), ["https", "http"].contains(scheme) else {
                        appState.showToast("Ссылка на Monbooru недоступна", isError: true)
                        return
                    }
                    appState.openExternalURL(page)
                } catch {
                    appState.showToast(error.localizedDescription, isError: true)
                }
            }
        } label: {
            if opening {
                ProgressView().controlSize(.mini)
            } else {
                Image(systemName: "arrow.up.right.square")
            }
        }
        .disabled(opening)
        .help("Открыть в Monbooru")
        .accessibilityLabel("Открыть в Monbooru")
    }
}

private struct PairCard: View {
    @Environment(AppState.self) private var appState
    let pair: SimilarPair
    let axes: Axes
    let store: ReviewStore<SimilarReport>
    let remove: (RemoveSmaller) -> Void
    @ViewState private var confirming = false

    var body: some View {
        VStack(spacing: 10) {
            HStack {
                MetricPill("Расхождение \(decimal(pair.gap))", tint: .orange)
                Spacer()
                MetricPill(pair.metric, tint: .accentColor)
            }
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .top, spacing: 12) { sides }
                    .frame(minWidth: 496, idealWidth: 496, maxWidth: .infinity)
                VStack(spacing: 12) { sides }
            }
            Divider()
            if let smaller = pair.smaller {
                let target = smaller == 0 ? pair.left : pair.right
                Button("Убрать оценку меньшего изображения", systemImage: "trash", role: .destructive) {
                    confirming = true
                }
                .confirmationDialog("Убрать оценку #\(target.image_id)?", isPresented: $confirming,
                                    titleVisibility: .visible) {
                    Button("Убрать из датасета", role: .destructive) {
                        let body = RemoveSmaller(entries: [pair.left.entry(), pair.right.entry()],
                                                 smaller: smaller, affected_count: pair.affected_count,
                                                 affected_revision: pair.affected_revision)
                        remove(body)
                    }
                    Button("Отмена", role: .cancel) {}
                } message: {
                    Text("Будут удалены все оценки с этим MD5 (\(pair.affected_count)). Файл останется в Monbooru.")
                }
            } else {
                Text("По доступным размерам нельзя выбрать меньшее изображение.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .higContentCard()
    }

    @ViewBuilder private var sides: some View {
        side(pair.left, smaller: pair.smaller == 0)
        side(pair.right, smaller: pair.smaller == 1)
    }

    private func side(_ rating: ReviewRating, smaller: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Button { store.inspect(rating.inspected(sfwVerified: appState.sfw), appState: appState) } label: {
                ReviewThumbnail(path: rating.thumbnail, height: 196)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Показать #\(rating.image_id) в инспекторе")
            HStack {
                Text("#\(rating.image_id)").font(.headline).lineLimit(1)
                    .help(rating.name ?? rating.md5)
                Spacer(minLength: 2)
                if smaller { MetricPill("Меньшая", tint: .orange) }
            }
            Text(rating.point.caption).monospacedDigit()
                .help("\(axes.x) / \(axes.y)")
            Text(rating.size?.caption ?? "Размер неизвестен")
                .font(.caption).foregroundStyle(.secondary)
            HStack {
                EditRatingButton(rating: rating, axes: axes) { body in
                    store.save(appState, message: "Оценка #\(rating.image_id) сохранена") { client in
                        let _: RatingEditResult = try await client.post("/api/rating-edit", body: body)
                        return .reload
                    }
                }
                .labelStyle(.iconOnly)
                .help("Исправить оценку")
                Button("Инспектор", systemImage: "sidebar.trailing") {
                    store.inspect(rating.inspected(sfwVerified: appState.sfw), appState: appState)
                }
                .labelStyle(.iconOnly).help("Показать в инспекторе")
                OpenMonbooruButton(rating: rating)
            }
            .controlSize(.small)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private enum SimilarMetric: String {
    case phash, embedding
}

public struct SimilarView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var store = ReviewStore<SimilarReport>()
    @ViewState private var removals: [RemovalResult] = []
    @ViewState private var metric = SimilarMetric(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.similar.metric") ?? ""
    ) ?? .phash
    @ViewState private var axis = ReviewAxis(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.similar.axis") ?? ""
    ) ?? .both
    @ViewState private var maxBits = reviewValue("monlearner.similar.maxBits", in: 0...64, fallback: 6)
    @ViewState private var minSimilarity = reviewValue("monlearner.similar.minSimilarity", in: -100...100, fallback: 90.0)
    @ViewState private var minGap = reviewValue("monlearner.similar.minGap", in: 0...29, fallback: 3.0)

    public init() {}

    private var filters: [URLQueryItem] {
        [
            URLQueryItem(name: "metric", value: metric.rawValue),
            URLQueryItem(name: "axis", value: axis.rawValue),
            metric == .phash ? URLQueryItem(name: "max_bits", value: String(maxBits)) :
                URLQueryItem(name: "min_similarity", value: String(minSimilarity)),
            URLQueryItem(name: "min_gap", value: String(minGap)),
        ]
    }

    public var body: some View {
        let query = filters + [URLQueryItem(name: "page", value: "1"),
                               URLQueryItem(name: "page_size", value: "20")]
        ReviewPage(title: "Похожие изображения", path: "/api/similar", query: query, store: store) {
            VStack(alignment: .leading, spacing: 10) {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 16) { methods }
                    VStack(alignment: .leading) { methods }
                }
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 16) { thresholds }
                    VStack(alignment: .leading) { thresholds }
                }
            }
        } results: { report in
            let summary = "Найдено пар — \(report.count) · Сравнено \(report.covered) из \(report.rated) изображений"
            let axes = report.axes
            let selected = store.selection.flatMap { item in
                report.pairs.lazy
                    .first { $0.left.matches(item) || $0.right.matches(item) }
                    .map { ($0.left.matches(item) ? $0.left : $0.right).inspected(sfwVerified: appState.sfw) }
            }
            ReviewGrid(rows: report.pairs, summary: summary, warning: report.warning, minimum: 520) { pair in
                PairCard(pair: pair, axes: axes, store: store, remove: remove)
            } footer: {
                InfiniteScrollFooter(count: report.pairs.count, total: report.count,
                                     hasMore: report.page < report.pages, failure: store.appendFailure) {
                    await store.appendPairs(appState)
                }
                .id(report.page)
                .padding(.bottom, 10)
            }
            .onChange(of: selected, initial: true) {
                store.reconcileSelection(selected, section: .similar, appState: appState)
            }
            .onChange(of: appState.selectedSection) {
                store.reconcileSelection(selected, section: .similar, appState: appState)
            }
        }
        .safeAreaInset(edge: .top, spacing: 0) {
            if let removal = removals.last, !appState.isTogglingSfw {
                HStack {
                    Text("Удалено оценок для #\(removal.removed.image_id) — \(removal.affected_count)")
                        .monospacedDigit()
                    Spacer()
                    Button("Отменить удаление", systemImage: "arrow.uturn.backward") { restore(removal) }
                        .disabled(store.saving)
                    Button("Скрыть", systemImage: "xmark.circle.fill") { _ = removals.popLast() }
                        .labelStyle(.iconOnly).buttonStyle(.borderless)
                        .help("Скрыть предложение отмены для этой оценки").disabled(store.saving)
                }
                .padding(12)
                Divider()
            }
        }
        .onChange(of: ObjectIdentifier(appState.client)) { removals.removeAll() }
        .onChange(of: appState.sfwNonce) { removals.removeAll() }
        .onChange(of: metric) { UserDefaults.standard.set(metric.rawValue, forKey: "monlearner.similar.metric") }
        .onChange(of: axis) { UserDefaults.standard.set(axis.rawValue, forKey: "monlearner.similar.axis") }
        .onChange(of: maxBits) { UserDefaults.standard.set(maxBits, forKey: "monlearner.similar.maxBits") }
        .onChange(of: minSimilarity) { UserDefaults.standard.set(minSimilarity, forKey: "monlearner.similar.minSimilarity") }
        .onChange(of: minGap) { UserDefaults.standard.set(minGap, forKey: "monlearner.similar.minGap") }
    }

    private func remove(_ body: RemoveSmaller) {
        let nonce = appState.sfwNonce
        store.save(appState) { client in
            let result: RemovalResult = try await client.post("/api/similar/remove-smaller", body: body)
            if client === appState.client, nonce == appState.sfwNonce {
                removals.append(result)
                if removals.count > 50 { removals.removeFirst() }
            }
            return .reload
        }
    }

    private func restore(_ removal: RemovalResult) {
        let nonce = appState.sfwNonce
        store.save(appState, message: "Удаление отменено") { client in
            let _: JSONValue = try await client.post("/api/rating-restore", body: RemovalResult.Restore(operation: removal))
            if client === appState.client, nonce == appState.sfwNonce { _ = removals.popLast() }
            return .reload
        }
    }

    @ViewBuilder private var methods: some View {
        Picker("Метрика", selection: $metric) {
            Text("pHash").tag(SimilarMetric.phash)
            Text("Эмбеддинги").tag(SimilarMetric.embedding)
        }
        .pickerStyle(.segmented).fixedSize()
        AxisPicker(axis: $axis)
    }

    @ViewBuilder private var thresholds: some View {
        if metric == .phash {
            Stepper("Не более \(maxBits) бит", value: $maxBits, in: 0...64).monospacedDigit().fixedSize()
        } else {
            Stepper("Сходство от \(decimal(minSimilarity)) %", value: $minSimilarity,
                    in: -100...100, step: 0.5).monospacedDigit().fixedSize()
        }
        GapControl(value: $minGap)
    }
}

// MARK: - Model outliers

private struct XYOutlier: Decodable, Identifiable, Sendable {
    var rating: ReviewRating
    let prediction: ReviewPoint
    var distance: Double
    var id: String { rating.id }

    private enum CodingKeys: CodingKey { case prediction, distance }

    init(from decoder: Decoder) throws {
        rating = try ReviewRating(from: decoder)
        let fields = try decoder.container(keyedBy: CodingKeys.self)
        prediction = try fields.decode(ReviewPoint.self, forKey: .prediction)
        distance = try fields.decode(Double.self, forKey: .distance)
    }

    func discrepancy(_ axis: ReviewAxis) -> Double {
        switch axis {
        case .both: distance
        case .x: abs(rating.x - prediction.x)
        case .y: abs(rating.y - prediction.y)
        }
    }
}

private struct XYFilters: Hashable, Sendable {
    let axis: ReviewAxis
    let search: String
    let minGap: Double
}

private struct XYReport: Decodable, Sendable {
    var ratings: [XYOutlier]
    let axes: Axes
    let model_axes: Axes?
    let oof_available: Bool
    let prediction_source: String
    let total: Int
    let skipped: Int
    let warning: String?
    let problem: String?

    var notices: String {
        var lines = [warning, problem].compactMap { $0 }
        if !oof_available { lines.append("OOF-прогнозов нет. Показана итоговая модель.") }
        if let model_axes, model_axes != axes {
            lines.append("Шкалы модели — \(model_axes.x) / \(model_axes.y).")
        }
        if prediction_source == "final", skipped > 0 { lines.append("Без прогноза — \(skipped).") }
        return lines.joined(separator: " ")
    }

    @concurrent func filtered(_ filters: XYFilters) async -> [XYOutlier] {
        let query = filters.search.trimmingCharacters(in: .whitespacesAndNewlines)
        let axis = filters.axis
        let rows = ratings.filter {
            $0.discrepancy(axis) >= filters.minGap && matchesReview(query, id: $0.rating.image_id, md5: $0.rating.md5)
        }
        guard !Task.isCancelled else { return [] }
        return rows.sorted {
            let a = $0.discrepancy(axis), b = $1.discrepancy(axis)
            return a == b ? $0.distance > $1.distance : a > b
        }
    }

    mutating func update(_ rating: ReviewRating) {
        guard let index = ratings.firstIndex(where: { $0.id == rating.id }) else { return }
        let prediction = ratings[index].prediction
        ratings[index].rating = rating
        ratings[index].distance = hypot(rating.x - prediction.x, rating.y - prediction.y)
    }
}

private struct XYOutlierCard: View {
    @Environment(AppState.self) private var appState
    let row: XYOutlier
    let axes: Axes
    let axis: ReviewAxis
    let store: ReviewStore<XYReport>

    var body: some View {
        let rating = row.rating
        let item = rating.inspected(sfwVerified: appState.sfw)
        VStack(spacing: 10) {
            Button { store.inspect(item, appState: appState) } label: {
                VStack(spacing: 9) {
                    ReviewThumbnail(path: rating.thumbnail)
                    HStack {
                        Text("#\(rating.image_id)").font(.headline).lineLimit(1)
                        Spacer()
                        MetricPill("Δ \(decimal(row.discrepancy(axis)))", tint: .orange)
                            .accessibilityLabel("Расхождение \(decimal(row.discrepancy(axis)))")
                    }
                    LabeledContent("Человек", value: rating.point.caption)
                    LabeledContent("Модель", value: row.prediction.caption)
                }
                .monospacedDigit()
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Открыть в инспекторе · \(rating.md5)")
            Divider()
            EditRatingButton(rating: rating, axes: axes, prediction: row.prediction) { body in
                store.save(appState, message: "Оценка #\(rating.image_id) сохранена") { client in
                    let result: RatingEditResult = try await client.post("/api/rating-edit", body: body)
                    guard var report = store.report, let updated = result.ratings.first else { return .reload }
                    report.update(updated)
                    return .replace(report)
                }
            }
        }
        .padding(12)
        .higContentCard(selected: appState.showInspector && appState.inspectedImage?.identity == item.identity)
    }
}

public struct OutliersView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var store = ReviewStore<XYReport>()
    @ViewState private var source = ReviewSource(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.outliers.source") ?? ""
    ) ?? .oof
    @ViewState private var axis = ReviewAxis(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.outliers.axis") ?? ""
    ) ?? .both
    @ViewState private var minGap = reviewValue("monlearner.outliers.minGap", in: 0...29, fallback: 0.01)
    @ViewState private var search = ""

    public init() {}

    public var body: some View {
        ReviewPage(title: "Выбросы модели X/Y", path: "/api/outliers",
                   query: [URLQueryItem(name: "prediction", value: source.rawValue)], store: store) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 16) {
                    options
                    GapControl(value: $minGap)
                    ReviewSearch(text: $search)
                }
                VStack(alignment: .leading, spacing: 10) {
                    HStack(spacing: 16) { options }
                    HStack(spacing: 16) {
                        GapControl(value: $minGap)
                        ReviewSearch(text: $search)
                    }
                }
                VStack(alignment: .leading, spacing: 10) {
                    options
                    GapControl(value: $minGap)
                    ReviewSearch(text: $search)
                }
            }
        } results: { report in
            let filters = XYFilters(axis: axis, search: search, minGap: minGap)
            FilteredReviews(version: store.reportVersion, filters: filters, select: report.filtered) { applied, rows in
                let summary = "К разбору — \(rows.count) · С прогнозом \(report.ratings.count) из \(report.total)"
                let selected = store.selection.flatMap { item in
                    rows.first { $0.rating.matches(item) }?.rating.inspected(sfwVerified: appState.sfw)
                }
                ReviewGrid(rows: rows, summary: summary, warning: report.notices) { row in
                    XYOutlierCard(row: row, axes: report.axes, axis: applied.axis, store: store)
                }
                .onChange(of: selected, initial: true) {
                    store.reconcileSelection(selected, section: .outliers, appState: appState)
                }
                .onChange(of: appState.selectedSection) {
                    store.reconcileSelection(selected, section: .outliers, appState: appState)
                }
            }
        }
        .onChange(of: store.report?.oof_available) {
            if store.report?.oof_available == false { source = .final }
        }
        .onChange(of: axis) { UserDefaults.standard.set(axis.rawValue, forKey: "monlearner.outliers.axis") }
        .onChange(of: minGap) { UserDefaults.standard.set(minGap, forKey: "monlearner.outliers.minGap") }
    }

    @ViewBuilder private var options: some View {
        // Only a picker selection should replace the preference when a report lacks OOF.
        SourcePicker(source: Binding(
            get: { source },
            set: {
                source = $0
                UserDefaults.standard.set($0.rawValue, forKey: "monlearner.outliers.source")
            }
        ), oofAvailable: store.report?.oof_available ?? true)
        AxisPicker(axis: $axis)
    }
}

// MARK: - Recommendation outliers

private struct ImportOutlier: Decodable, Sendable, Identifiable {
    let image_id: String
    let md5: String
    let gallery: String
    let label: Int
    let predicted: Int
    let score: Double
    let uncertain: Bool
    let arena_elo: Double?
    let arena_matches: Int?
    let arena_conflict: Bool?

    var key: String { "\(image_id)/\(md5)" }
    var id: String { "\(gallery)/\(key)" }
    var editable: Bool { gallery == "default" || gallery == "streaming" }
    var decisionPath: String { "/api/import-outliers/decision/\(key)" }

    private var galleryQuery: String {
        "?gallery=" + (gallery.addingPercentEncoding(withAllowedCharacters: .alphanumerics) ?? "")
    }

    var thumbnail: String { "/api/import-outliers/thumbnail/\(key)\(galleryQuery)" }
    func inspected(sfwVerified: Bool) -> InspectedImage {
        InspectedImage(md5: md5, imageID: image_id, gallery: gallery,
                       previewURL: "/api/import-outliers/image/\(key)\(galleryQuery)",
                       originalURL: "/api/similar/original/\(key)\(galleryQuery)",
                       elo: arena_elo, modelScore: score, matches: arena_matches, label: label,
                       sfwVerified: sfwVerified)
    }
}

private struct ImportBucket: Decodable, Sendable {
    let scored: Int
    let errors: [ImportOutlier]

    private enum CodingKeys: CodingKey { case scored, errors }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        scored = try values.decode(Int.self, forKey: .scored)
        var seen = Set<String>()
        errors = try values.decode([ImportOutlier].self, forKey: .errors).filter { seen.insert($0.id).inserted }
    }
}

private struct ImportReport: Decodable, Sendable {
    struct Sources: Decodable, Sendable {
        let oof: ImportBucket
        let final: ImportBucket
    }

    let sources: Sources
    let threshold: Double
    let total: Int
    let skipped: Int

    func available(_ requested: ReviewSource) -> ReviewSource {
        if requested == .oof, sources.oof.scored == 0, sources.final.scored > 0 { return .final }
        if requested == .final, sources.final.scored == 0, sources.oof.scored > 0 { return .oof }
        return requested
    }

    func bucket(for source: ReviewSource) -> ImportBucket {
        available(source) == .oof ? sources.oof : sources.final
    }

    @concurrent func filtered(_ filters: ImportFilters) async -> [ImportOutlier] {
        filters.apply(to: bucket(for: filters.source).errors)
    }
}

private struct ImportFilters: Hashable, Sendable {
    var source = ReviewSource(
        rawValue: UserDefaults.standard.string(forKey: "monlearner.importOutliers.source") ?? ""
    ) ?? .oof
    var label = reviewValue("monlearner.importOutliers.label", in: -1...1, fallback: -1)
    var onlyConflict = UserDefaults.standard.bool(forKey: "monlearner.importOutliers.onlyConflict")
    var hideUncertain = UserDefaults.standard.bool(forKey: "monlearner.importOutliers.hideUncertain")
    var search = ""

    func apply(to rows: [ImportOutlier]) -> [ImportOutlier] {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        return rows.filter {
            (label == -1 || $0.label == label)
                && (!onlyConflict || $0.arena_conflict == true)
                && (!hideUncertain || !$0.uncertain)
                && matchesReview(query, id: $0.image_id, md5: $0.md5)
        }
    }
}

private struct DecisionTags: Codable, Sendable {
    let training: Bool
    let importing: Bool
    let rejecting: Bool
    let inbox: Bool
    let default_exists: Bool
    let default_importing: Bool
    let default_rejecting: Bool

    var current: String {
        switch (importing, rejecting) {
        case (true, true): "Оба тега решения"
        case (true, false): "meta:import"
        case (false, true): "meta:no_import"
        case (false, false): "Нет метки"
        }
    }
}

private struct DecisionBody: Encodable, Sendable {
    let gallery: String
    let decision: String
    let expected: DecisionTags
}

private struct DecisionResult: Decodable, Sendable {
    let report: ImportReport?
    let warning: String?
}

private enum ImportChoice: String, Identifiable {
    case approve = "import"
    case reject

    var id: String { rawValue }
    var title: String { self == .approve ? "Импортировать" : "Отклонить" }
    var tag: String { self == .approve ? "meta:import" : "meta:no_import" }
}

private struct DecisionPopover: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let row: ImportOutlier
    let choice: ImportChoice
    let submit: (DecisionBody) -> Void
    @ViewState private var tags: DecisionTags?
    @ViewState private var failure: String?
    @ViewState private var train = false
    @ViewState private var retry = 0
    @ViewState private var confirmDeletion = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("\(choice.title) изображение #\(row.image_id) из \(row.gallery)?").font(.headline)
            if let tags {
                LabeledContent("Сейчас в Monbooru", value: tags.current)
                LabeledContent("Новая метка", value: choice.tag)
                if tags.training {
                    Text("Тег meta:train для обучения X/Y сохранится.").foregroundStyle(.secondary)
                } else {
                    Toggle("Добавить в обучение X/Y (meta:train)", isOn: $train)
                }
                if row.gallery == "streaming", choice == .reject {
                    Label(effects(tags), systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.orange).fixedSize(horizontal: false, vertical: true)
                }
                HStack {
                    Spacer()
                    Button("Отмена") { dismiss() }.keyboardShortcut(.cancelAction)
                    Button(row.gallery == "streaming" && choice == .approve ? "Импортировать…" : choice.title) {
                        if row.gallery == "streaming", choice == .approve {
                            confirmDeletion = true
                        } else {
                            commit(tags)
                        }
                    }
                    .buttonStyle(.borderedProminent)
                }
                .alert("Удалить исходник #\(row.image_id) после импорта?", isPresented: $confirmDeletion) {
                    Button("Импортировать и удалить исходник", role: .destructive) { commit(tags) }
                    Button("Отмена", role: .cancel) {}
                } message: {
                    Text(effects(tags))
                }
            } else if let failure {
                Text(failure).foregroundStyle(.red)
                Button("Повторить") { retry += 1 }
            } else {
                ProgressView("Проверка тегов Monbooru…").controlSize(.small)
            }
        }
        .padding(16).frame(idealWidth: 350, maxWidth: 350)
        .task(id: retry) {
            failure = nil
            do {
                let current: DecisionTags = try await appState.client.get(
                    row.decisionPath, query: [URLQueryItem(name: "gallery", value: row.gallery)]
                )
                guard !Task.isCancelled else { return }
                tags = current
            } catch {
                if !Task.isCancelled { failure = error.localizedDescription }
            }
        }
    }

    private func commit(_ tags: DecisionTags) {
        let decision = choice.rawValue + (train ? "_train" : "")
        dismiss()
        submit(DecisionBody(gallery: row.gallery, decision: decision, expected: tags))
    }

    private func effects(_ tags: DecisionTags) -> String {
        if choice == .approve {
            let copy = tags.default_exists
                ? "Копия в default получит тег meta:import."
                : "В default будет создана копия с тегом meta:import."
            return copy + " После проверки исходник в streaming будет удалён."
        }
        var text = "Исходник останется в streaming."
        if tags.default_exists { text += " Копия в default получит тег meta:no_import." }
        if tags.inbox { text += " Изображение будет убрано из входящих." }
        return text
    }
}

private struct ImportOutlierCard: View {
    @Environment(AppState.self) private var appState
    let row: ImportOutlier
    let threshold: Double
    let store: ReviewStore<ImportReport>
    @ViewState private var choice: ImportChoice?

    var body: some View {
        let item = row.inspected(sfwVerified: appState.sfw)
        VStack(spacing: 10) {
            Button { store.inspect(item, appState: appState) } label: {
                VStack(spacing: 9) {
                    ReviewThumbnail(path: row.thumbnail)
                    HStack {
                        Text("#\(row.image_id)").font(.headline).lineLimit(1)
                        Spacer()
                        MetricPill(row.gallery, monospaced: false)
                    }
                    LabeledContent("Метка", value: row.label == 1 ? "meta:import" : "meta:no_import")
                    LabeledContent("Модель") {
                        Text(row.predicted == 1 ? "За импорт" : "Против импорта")
                            .foregroundStyle(row.predicted == 1 ? Color.green : Color.red)
                    }
                    LabeledContent("Прогноз / порог", value: "\(decimal(row.score, digits: 4)) / \(decimal(threshold, digits: 4))")
                        .monospacedDigit()
                    if row.uncertain { MetricPill("Зона сомнения", tint: .orange) }
                    if let elo = row.arena_elo {
                        let conflict = row.arena_conflict == true
                        let caption = "Арена · \(decimal(elo, digits: 0)) Elo · \(row.arena_matches ?? 0) боёв"
                        MetricPill(caption, tint: conflict ? .red : .secondary)
                        if conflict {
                            Label("Двойной конфликт", systemImage: "exclamationmark.triangle.fill")
                                .font(.caption.weight(.medium)).foregroundStyle(.orange)
                        }
                    }
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Открыть в инспекторе · \(row.md5)")
            Divider()
            if row.editable {
                HStack {
                    Button("Отклонить") { choice = .reject }
                        .tint(.red)
                    Button("Импортировать") { choice = .approve }
                        .tint(.green)
                }
                .popover(item: $choice) { selection in
                    DecisionPopover(row: row, choice: selection) { body in
                        save(body, choice: selection)
                    }
                }
            } else {
                Text("Решения доступны для default и streaming.")
                    .font(.caption).foregroundStyle(.secondary)
            }
        }
        .padding(12)
        .higContentCard(selected: appState.showInspector && appState.inspectedImage?.identity == item.identity)
    }

    private func save(_ body: DecisionBody, choice: ImportChoice) {
        let message = "#\(row.image_id) · \(choice.tag)"
        store.save(appState, message: message) { client in
            let result: DecisionResult = try await client.post(row.decisionPath, body: body)
            if let warning = result.warning { return .savedWithWarning(warning) }
            guard let report = result.report else { return .reload }
            return .replace(report)
        }
    }
}

public struct ImportOutliersView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var store = ReviewStore<ImportReport>()
    @ViewState private var filters = ImportFilters()

    public init() {}

    public var body: some View {
        ReviewPage(title: "Выбросы рекомендаций", path: "/api/import-outliers", store: store) {
            VStack(alignment: .leading, spacing: 10) {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 16) { pickers }
                    VStack(alignment: .leading) { pickers }
                }
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 16) { toggles }
                    VStack(alignment: .leading) { toggles }
                }
            }
        } results: { report in
            FilteredReviews(version: store.reportVersion, filters: filters, select: report.filtered) { applied, rows in
                let bucket = report.bucket(for: applied.source)
                let summary = "Показано \(rows.count) из \(bucket.errors.count) ошибок · С прогнозом \(bucket.scored) из \(report.total)"
                let warning = report.skipped > 0 ? "Пропущено строк отчёта — \(report.skipped)" : nil
                let selected = store.selection.flatMap { item in
                    rows.first { $0.gallery == item.gallery && $0.image_id == item.imageID && $0.md5 == item.md5 }?
                        .inspected(sfwVerified: appState.sfw)
                }
                ReviewGrid(rows: rows, summary: summary, warning: warning) { row in
                    ImportOutlierCard(row: row, threshold: report.threshold, store: store)
                }
                .onChange(of: selected, initial: true) {
                    store.reconcileSelection(selected, section: .importOutliers, appState: appState)
                }
                .onChange(of: appState.selectedSection) {
                    store.reconcileSelection(selected, section: .importOutliers, appState: appState)
                }
            }
        }
        .onChange(of: filters.source) {
            UserDefaults.standard.set(filters.source.rawValue, forKey: "monlearner.importOutliers.source")
        }
        .onChange(of: filters.label) {
            UserDefaults.standard.set(filters.label, forKey: "monlearner.importOutliers.label")
        }
        .onChange(of: filters.onlyConflict) {
            UserDefaults.standard.set(filters.onlyConflict, forKey: "monlearner.importOutliers.onlyConflict")
        }
        .onChange(of: filters.hideUncertain) {
            UserDefaults.standard.set(filters.hideUncertain, forKey: "monlearner.importOutliers.hideUncertain")
        }
    }

    @ViewBuilder private var pickers: some View {
        let sources = store.report?.sources
        SourcePicker(source: Binding(
            get: { store.report?.available(filters.source) ?? filters.source },
            set: { filters.source = $0 }
        ), oofAvailable: sources?.oof.scored != 0, finalAvailable: sources?.final.scored != 0)
        Picker("Тип ошибки", selection: $filters.label) {
            Text("Все").tag(-1)
            Text("FP: метка 0, модель за").tag(0)
            Text("FN: метка 1, модель против").tag(1)
        }
        .fixedSize()
        ReviewSearch(text: $filters.search)
    }

    @ViewBuilder private var toggles: some View {
        Toggle("Только двойной конфликт (Арена + Модель)", isOn: $filters.onlyConflict)
        Toggle("Скрыть зону сомнения", isOn: $filters.hideUncertain)
    }
}
