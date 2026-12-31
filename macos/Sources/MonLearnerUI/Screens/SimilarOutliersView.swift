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

    var title: String { self == .oof ? "Вне фолда (OOF)" : "Итоговая модель" }
    var shortTitle: String { self == .oof ? "OOF" : "Итоговая" }
}

private func reviewValue<T: Comparable>(_ key: String, in range: ClosedRange<T>, fallback: T) -> T {
    guard let value = UserDefaults.standard.object(forKey: key) as? T, range.contains(value) else {
        return fallback
    }
    return value
}

private extension Color {
    static var reviewWarning: Color { .orange.mix(with: .primary, by: 0.26) }
}

// Fit related controls together, with an unbounded line count at larger text sizes.
private struct ReviewRow<Content: View>: View {
    var spacing: CGFloat = 12
    @ViewBuilder let content: () -> Content

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: spacing) { content() }
            VStack(alignment: .leading, spacing: 6) { content() }
        }
    }
}

private extension View {
    @ViewBuilder
    func reviewHitArea(macMinimum: CGFloat? = nil) -> some View {
        #if os(iOS)
        frame(minWidth: 44, minHeight: 44).contentShape(Rectangle())
        #else
        if let macMinimum {
            frame(minWidth: macMinimum, minHeight: macMinimum).contentShape(Rectangle())
        } else {
            self
        }
        #endif
    }

    // The system menu picker can clip a two-line selection at accessibility sizes.
    func reviewMenu(_ label: String, value: String) -> some View {
        Menu {
            self.pickerStyle(.inline)
        } label: {
            #if os(macOS)
            Text(value)
            #else
            HStack(spacing: 4) {
                Text(value)
                    .lineLimit(nil)
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.caption.weight(.medium))
                    .accessibilityHidden(true)
            }
            .reviewHitArea()
            #endif
        }
        #if os(macOS)
        .menuIndicator(.visible)
        #else
        .menuIndicator(.hidden)
        #endif
        .accessibilityLabel(label)
        .accessibilityValue(value)
    }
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
        #if os(macOS)
        .reviewMenu("Источник прогноза", value: source.title)
        #else
        .reviewMenu("Источник прогноза", value: source.shortTitle)
        #endif
        .accessibilityValue(source.title)
        .help(oofAvailable ? "Источник прогнозов" : "В отчёте нет OOF-прогнозов")
    }
}

private struct ReviewAxisControls: View {
    @Binding var axis: ReviewAxis
    @Binding var minGap: Double
    @Environment(\.dynamicTypeSize) private var typeSize

    var body: some View {
        ReviewRow(spacing: 8) {
            axisPicker
            GapControl(value: $minGap)
        }
        #if os(macOS)
        // Shrink the search field before splitting the axis and threshold controls.
        .layoutPriority(1)
        #endif
    }

    @ViewBuilder private var axisPicker: some View {
        if typeSize.isAccessibilitySize {
            picker.reviewMenu("Ось", value: axis.title)
        } else {
            picker.higSegmentedPicker()
                .labelsHidden()
                #if os(iOS)
                .frame(minWidth: 132, idealWidth: 132, maxWidth: .infinity, minHeight: 44)
                #else
                .fixedSize()
                #endif
        }
    }

    private var picker: some View {
        Picker("Ось", selection: $axis) {
            ForEach(ReviewAxis.allCases, id: \.self) { axis in
                Text(axis.title).tag(axis)
            }
        }
    }
}

private struct GapControl: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    @Binding var value: Double
    @ScaledMetric(relativeTo: .body) private var fieldWidth: CGFloat = 58

    var body: some View {
        ReviewRow(spacing: 6) {
            #if os(iOS)
            Text("Δ от").accessibilityLabel("Разница от")
            #else
            Text("Разница от")
            #endif
            let field = TextField("Минимальная разница", value: Binding(
                get: { value },
                set: { value = min(29, max(0, $0)) }
            ), format: .number.grouping(.never))
                .textFieldStyle(.roundedBorder)
                .labelsHidden()
                .accessibilityLabel("Минимальная разница")
                .frame(width: min(fieldWidth, 184))
                .multilineTextAlignment(.trailing)
            let stepper = Stepper("Минимальная разница", value: $value, in: 0...29, step: 0.25)
                .labelsHidden()
                .accessibilityValue(decimal(value))
            ViewThatFits(in: .horizontal) {
                if typeSize < .accessibility3 {
                    HStack(spacing: 6) {
                        field
                        stepper
                    }
                    .fixedSize()
                }
                VStack(alignment: .leading, spacing: 6) {
                    field
                    stepper
                }
            }
        }
        .monospacedDigit()
        #if os(iOS)
        // Let the axis segments shrink before wrapping the gap label onto its own row.
        .fixedSize(horizontal: !typeSize.isAccessibilitySize, vertical: false)
        #endif
        .help("Минимальная разница оценок по выбранным осям, от 0 до 29")
    }
}

private struct ReviewSearch: View {
    @Binding var text: String

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                #if os(iOS)
                .imageScale(.small)
                #endif
                .foregroundStyle(HIGColor.detailText)
                .accessibilityHidden(true)
            TextField("ID или MD5", text: $text, prompt: Text("ID или MD5").foregroundStyle(HIGColor.detailText))
                .textFieldStyle(.plain)
                .reviewHitArea(macMinimum: 28)
                .accessibilityLabel("Поиск по ID или MD5")
            if !text.isEmpty {
                Button { text = "" } label: {
                    Image(systemName: "xmark.circle.fill").reviewHitArea(macMinimum: 28)
                }
                .buttonStyle(.borderless)
                .accessibilityLabel("Очистить поиск")
                .help("Очистить поиск")
            }
        }
        .padding(.leading, 9)
        .padding(.trailing, text.isEmpty ? 7 : 0)
        #if os(iOS)
        .frame(minWidth: 144, idealWidth: 180, maxWidth: .infinity, minHeight: 44)
        #else
        .frame(minWidth: 128, idealWidth: 148, maxWidth: 260)
        #endif
        .higContentCard(cornerRadius: 10)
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

private struct MinHeightContainer: Layout {
    let minHeight: CGFloat

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        guard let child = subviews.first else {
            return CGSize(width: proposal.width ?? 0, height: minHeight)
        }
        let natural = child.sizeThatFits(proposal)
        return CGSize(width: proposal.width ?? natural.width, height: max(natural.height, minHeight))
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        guard let child = subviews.first else { return }
        child.place(at: bounds.origin, proposal: ProposedViewSize(width: bounds.width, height: bounds.height))
    }
}

// On a short screen a fixed filter bar can cover every card. Keep a single
// scroll view, including the filters only when there isn't space above it.
private struct ReviewScroll: ViewModifier {
    let includesFilters: Bool
    var minHeight: CGFloat = 0
    #if os(iOS)
    @Environment(\.verticalSizeClass) private var heightClass
    @Environment(\.dynamicTypeSize) private var typeSize
    #endif

    func body(content: Content) -> some View {
        #if os(iOS)
        let scrollFilters = heightClass == .compact || typeSize.isAccessibilitySize
        #else
        let scrollFilters = false
        #endif
        if includesFilters == scrollFilters {
            ScrollView {
                if minHeight > 0 {
                    MinHeightContainer(minHeight: minHeight) { content }
                } else {
                    content
                }
            }
        } else {
            content
        }
    }
}

private struct ReviewPage<Report: Decodable & Sendable, Controls: View, Results: View>: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    #if os(iOS)
    @Environment(\.colorScheme) private var colorScheme
    #endif

    let path: String
    var query: [URLQueryItem] = []
    let store: ReviewStore<Report>
    @ViewBuilder let controls: () -> Controls
    @ViewBuilder let results: (Report, CGFloat) -> Results

    var body: some View {
        let request = ReviewRequest(client: ObjectIdentifier(appState.client), nonce: appState.sfwNonce,
                                    query: query, revision: store.revision)
        let current = store.loadedRequest == request
        GeometryReader { proxy in
            VStack(spacing: 0) {
                HStack(alignment: .top, spacing: 8) {
                    controls().frame(maxWidth: .infinity, alignment: .leading)
                    Button(action: store.reload) {
                        Image(systemName: "arrow.clockwise")
                            .symbolEffect(.bounce, value: reduceMotion ? 0 : store.revision)
                            .reviewHitArea(macMinimum: 28)
                    }
                    .buttonStyle(.borderless)
                    .help("Обновить")
                    .accessibilityLabel("Обновить")
                    .disabled(!current)
                }
                .padding(.horizontal, 14).padding(.vertical, 8)
                Divider()
                if !current || appState.isTogglingSfw {
                    ProgressView("Загрузка…").frame(maxWidth: .infinity, maxHeight: .infinity)
                } else if let failure = store.failure {
                    HIGEmptyState("Не удалось загрузить данные", symbol: "exclamationmark.triangle",
                                  message: failure, actionTitle: "Повторить", action: store.reload)
                } else if let report = store.report {
                    results(report, proxy.size.width)
                }
            }
            .modifier(ReviewScroll(includesFilters: true, minHeight: proxy.size.height))
        }
        #if os(iOS)
        .tint(HIGColor.link(in: colorScheme))
        #endif
        .disabled(store.saving || appState.isTogglingSfw)
        .overlay(alignment: .top) {
            if store.saving { ProgressView().progressViewStyle(.linear) }
        }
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
    @Environment(\.dynamicTypeSize) private var typeSize
    let width: CGFloat
    let rows: [Row]
    let summary: String
    let warning: String?
    let minimum: CGFloat
    let card: (Row) -> Card
    let footer: Footer

    init(width: CGFloat, rows: [Row], summary: String, warning: String?, minimum: CGFloat = 258,
         @ViewBuilder card: @escaping (Row) -> Card, @ViewBuilder footer: () -> Footer = { EmptyView() }) {
        self.width = width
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
                .foregroundStyle(HIGColor.detailText)
                .contentTransition(reduceMotion ? .identity : .numericText())
                .animation(reduceMotion ? nil : HIGMotion.snappy, value: summary)
            if let warning, !warning.isEmpty {
                Label {
                    Text(warning).foregroundStyle(HIGColor.detailText)
                } icon: {
                    Image(systemName: "exclamationmark.triangle").foregroundStyle(Color.reviewWarning)
                }
                .font(.callout)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(.horizontal, 16).padding(.top, 12)

        if rows.isEmpty {
            HIGEmptyState("Совпадений нет", symbol: "magnifyingglass",
                          message: "Попробуйте изменить фильтры или параметры поиска.")
        } else {
            let column: GridItem.Size = typeSize.isAccessibilitySize || width < minimum + 28
                ? .flexible(minimum: 0) : .adaptive(minimum: minimum)
            VStack(spacing: 0) {
                LazyVGrid(columns: [GridItem(column, spacing: 14, alignment: .top)], spacing: 14) {
                    ForEach(rows) { row in card(row) }
                }
                .padding(14)
                footer
            }
            .modifier(ReviewScroll(includesFilters: false))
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
    var iconOnly = false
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

    private var trigger: some View {
        Button {
            fill(rating.point)
            editing = true
        } label: {
            Label("Исправить оценку", systemImage: "pencil").reviewHitArea()
        }
        .accessibilityLabel("Исправить оценку #\(rating.image_id)")
    }

    var body: some View {
        Group {
            if iconOnly {
                trigger
                    .labelStyle(.iconOnly)
                    #if os(iOS)
                    .buttonStyle(.plain)
                    .foregroundStyle(.tint)
                    #endif
            } else {
                trigger
            }
        }
        .popover(isPresented: $editing) {
            ReviewPopover {
                Text("Оценка #\(rating.image_id)").font(.headline)
                Grid(alignment: .leading, horizontalSpacing: 12, verticalSpacing: 10) {
                    GridRow {
                        Text(axes.x)
                        TextField("X", text: $x).frame(minWidth: 94)
                            .accessibilityLabel("X, \(axes.x)")
                    }
                    GridRow {
                        Text(axes.y)
                        TextField("Y", text: $y).frame(minWidth: 94)
                            .accessibilityLabel("Y, \(axes.y)")
                    }
                }
                .multilineTextAlignment(.trailing)
                .textFieldStyle(.roundedBorder)
                .monospacedDigit()
                Text("От −10 до +10 по каждой оси")
                    .font(.footnote).foregroundStyle(point == nil ? HIGColor.destructiveText : HIGColor.detailText)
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
                    .buttonStyle(.borderedProminent)
                    .tint(HIGColor.filledAction)
                    .disabled(point == nil || point == rating.point)
                }
            }
        }
    }
}

private struct ReviewPopover<Content: View>: View {
    @ViewBuilder let content: () -> Content

    var body: some View {
        #if os(iOS)
        ScrollView {
            VStack(alignment: .leading, spacing: 16) { content() }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding()
        }
        .buttonStyle(.automatic)
        .labelStyle(.automatic)
        .controlSize(.regular)
        .frame(idealWidth: 380, idealHeight: 420)
        #else
        VStack(alignment: .leading, spacing: 12) { content() }
            .buttonStyle(.automatic)
            .labelStyle(.automatic)
            .controlSize(.regular)
            .padding(16).frame(width: 350)
        #endif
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
            Group {
                if opening {
                    ProgressView().controlSize(.mini)
                } else {
                    Image(systemName: "arrow.up.right.square")
                }
            }
            .reviewHitArea()
        }
        .disabled(opening)
        .help("Открыть в Monbooru")
        .accessibilityLabel("Открыть #\(rating.image_id) в Monbooru")
    }
}

private struct PairCard: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dynamicTypeSize) private var typeSize
    let pair: SimilarPair
    let axes: Axes
    let width: CGFloat
    let store: ReviewStore<SimilarReport>
    let remove: (RemoveSmaller) -> Void
    @ViewState private var confirming = false

    var body: some View {
        VStack(spacing: 10) {
            ReviewRow {
                Text("Разница \(decimal(pair.gap))")
                    .font(.subheadline.weight(.semibold))
                Text(pair.metric)
                    .font(.subheadline)
                    .foregroundStyle(HIGColor.detailText)
                    .help(pair.similarity == nil ? "Расстояние pHash" : "Косинусное сходство эмбеддингов")
            }
            .monospacedDigit()
            .frame(maxWidth: .infinity, alignment: .leading)
            if typeSize.isAccessibilitySize || width < 352 {
                VStack(spacing: 12) { sides }
            } else {
                HStack(alignment: .top, spacing: 10) { sides }
            }
            Divider()
            if let smaller = pair.smaller {
                let target = smaller == 0 ? pair.left : pair.right
                Button(role: .destructive) {
                    confirming = true
                } label: {
                    Label("Убрать оценку #\(target.image_id)", systemImage: "trash")
                        .foregroundStyle(HIGColor.destructiveText)
                        .reviewHitArea()
                }
                .tint(HIGColor.destructiveText)
                .help("Убрать оценку меньшего изображения")
                .accessibilityHint("Потребуется подтверждение. Файл останется в Monbooru.")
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
                    .font(.caption).foregroundStyle(HIGColor.detailText)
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
        let item = rating.inspected(sfwVerified: appState.sfw)
        let selected = appState.showInspector && appState.inspectedImage?.identity == item.identity
        return VStack(alignment: .leading, spacing: 6) {
            Button { store.inspect(rating.inspected(sfwVerified: appState.sfw), appState: appState) } label: {
                ReviewThumbnail(path: rating.thumbnail,
                                height: width < 460 && !typeSize.isAccessibilitySize ? 152 : 196)
                    .overlay {
                        if selected {
                            RoundedRectangle(cornerRadius: 8, style: .continuous)
                                .strokeBorder(Color.accentColor, lineWidth: 2)
                        }
                    }
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Показать #\(rating.image_id) в инспекторе")
            .accessibilityAddTraits(selected ? .isSelected : [])
            .help("Открыть в инспекторе")
            HStack(spacing: 4) {
                Text("#\(rating.image_id)").font(.headline)
                    .layoutPriority(1)
                    .help(rating.name ?? rating.md5)
                if smaller {
                    ViewThatFits(in: .horizontal) {
                        Text("Меньше")
                        Image(systemName: "arrow.down.right.and.arrow.up.left")
                    }
                    .font(.caption)
                    .foregroundStyle(HIGColor.detailText)
                    .accessibilityLabel("Меньшее изображение")
                    .help("Меньшее изображение")
                }
            }
            ReviewRow(spacing: 10) {
                Text("X \(decimal(rating.x))")
                Text("Y \(decimal(rating.y))")
            }
            .font(.subheadline.monospacedDigit())
            .help("\(axes.x) / \(axes.y)")
            Text(rating.size?.caption ?? "Размер неизвестен")
                .font(.caption).foregroundStyle(HIGColor.detailText)
                .fixedSize(horizontal: false, vertical: true)
            HStack(spacing: 6) {
                EditRatingButton(rating: rating, axes: axes, iconOnly: true) { body in
                    store.save(appState, message: "Оценка #\(rating.image_id) сохранена") { client in
                        let _: RatingEditResult = try await client.post("/api/rating-edit", body: body)
                        return .reload
                    }
                }
                .help("Исправить оценку")
                Button {
                    store.inspect(rating.inspected(sfwVerified: appState.sfw), appState: appState)
                } label: {
                    Image(systemName: "info.circle").reviewHitArea()
                }
                #if os(iOS)
                .buttonStyle(.plain)
                .foregroundStyle(.tint)
                #endif
                .accessibilityLabel("Подробности #\(rating.image_id)")
                .help("Показать в инспекторе")
                OpenMonbooruButton(rating: rating)
                    #if os(iOS)
                    .buttonStyle(.plain)
                    .foregroundStyle(.tint)
                    #endif
            }
            #if os(iOS)
            .frame(maxWidth: .infinity)
            #endif
        }
        .frame(minWidth: 0, maxWidth: .infinity, alignment: .leading)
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
        ReviewPage(path: "/api/similar", query: query, store: store) {
            ReviewRow {
                ReviewRow(spacing: 8) {
                    method
                    threshold
                }
                ReviewAxisControls(axis: $axis, minGap: $minGap)
            }
        } results: { report, width in
            let summary = "Пар \(report.count) · Сравнено \(report.covered) из \(report.rated)"
            let axes = report.axes
            let selected = store.selection.flatMap { item in
                report.pairs.lazy
                    .first { $0.left.matches(item) || $0.right.matches(item) }
                    .map { ($0.left.matches(item) ? $0.left : $0.right).inspected(sfwVerified: appState.sfw) }
            }
            ReviewGrid(width: width, rows: report.pairs, summary: summary, warning: report.warning, minimum: 480) { pair in
                PairCard(pair: pair, axes: axes, width: width, store: store, remove: remove)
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
                VStack(spacing: 0) {
                    ReviewRow {
                        Text("#\(removal.removed.image_id) · Удалено оценок \(removal.affected_count)")
                            .font(.subheadline.monospacedDigit())
                            .frame(maxWidth: .infinity, alignment: .leading)
                        HStack {
                            Button { restore(removal) } label: {
                                Label("Отменить удаление", systemImage: "arrow.uturn.backward")
                                    #if os(iOS)
                                    .reviewHitArea()
                                    #endif
                            }
                            .disabled(store.saving)
                            Button { _ = removals.popLast() } label: {
                                Image(systemName: "xmark.circle.fill").reviewHitArea(macMinimum: 28)
                            }
                            .buttonStyle(.borderless)
                            .help("Скрыть предложение отмены для этой оценки")
                            .accessibilityLabel("Скрыть предложение отмены")
                            .disabled(store.saving)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, 12).padding(.vertical, 6)
                    Divider()
                }
                .background(HIGColor.windowBackground)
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

    private var embeddingEnabled: Bool {
        appState.config?.similarityEnabled ?? true
    }

    private var method: some View {
        Picker("Метрика", selection: $metric) {
            Text("pHash").tag(SimilarMetric.phash)
            Text("Эмбеддинги").tag(SimilarMetric.embedding).disabled(!embeddingEnabled)
        }
        #if os(macOS)
        .higSegmentedPicker().labelsHidden().fixedSize()
        .help(embeddingEnabled ? "Метрика сходства изображений" : "Поиск по эмбеддингам отключён на сервере")
        #else
        .reviewMenu("Метрика", value: metric == .phash ? "pHash" : "Эмбеддинги")
        #endif
        .onChange(of: embeddingEnabled) { _, enabled in
            if !enabled && metric == .embedding { metric = .phash }
        }
    }

    @ViewBuilder private var threshold: some View {
        if metric == .phash {
            Stepper("До \(maxBits) бит", value: $maxBits, in: 0...64)
                .monospacedDigit()
                .accessibilityLabel("Максимум отличий pHash")
                .accessibilityValue("\(maxBits) бит")
        } else {
            Stepper("От \(decimal(minSimilarity)) %", value: $minSimilarity, in: -100...100, step: 0.5)
                .monospacedDigit()
                .accessibilityLabel("Минимальное сходство эмбеддингов")
                .accessibilityValue("\(decimal(minSimilarity)) %")
        }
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

private struct ReviewHeading: View {
    @Environment(\.colorScheme) private var colorScheme
    let imageID: String
    let badge: String
    var tint: Color = HIGColor.detailText

    var body: some View {
        let identifier = HStack(spacing: 6) {
            Text("#\(imageID)").font(.headline)
            Image(systemName: "info.circle")
                .foregroundStyle(HIGColor.link(in: colorScheme))
                .accessibilityHidden(true)
        }
        let value = Text(badge)
            .font(.subheadline.monospacedDigit().weight(.medium))
            .foregroundStyle(tint)
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 6) {
                identifier
                Spacer(minLength: 0)
                value
            }
            VStack(alignment: .leading, spacing: 4) {
                identifier
                value
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }
}

private struct ReviewDetail: View {
    let title: String
    let value: String
    var warning = false

    var body: some View {
        let key = HStack(spacing: 4) {
            if warning {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundStyle(Color.reviewWarning).accessibilityHidden(true)
            }
            Text(title).foregroundStyle(warning ? Color.primary : HIGColor.detailText)
        }
        let detail = Text(value).monospacedDigit()
        ViewThatFits(in: .horizontal) {
            HStack(alignment: .firstTextBaseline, spacing: 8) {
                key
                Spacer(minLength: 0)
                detail
            }
            VStack(alignment: .leading, spacing: 2) {
                key
                detail
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }
}

private struct XYOutlierCard: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dynamicTypeSize) private var typeSize
    let row: XYOutlier
    let axes: Axes
    let axis: ReviewAxis
    let store: ReviewStore<XYReport>

    var body: some View {
        let rating = row.rating
        let item = rating.inspected(sfwVerified: appState.sfw)
        let selected = appState.showInspector && appState.inspectedImage?.identity == item.identity
        VStack(spacing: 10) {
            Button { store.inspect(item, appState: appState) } label: {
                VStack(spacing: 8) {
                    ReviewThumbnail(path: rating.thumbnail)
                    ReviewHeading(imageID: rating.image_id, badge: "Δ \(decimal(row.discrepancy(axis)))", tint: .primary)
                    comparison
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Открыть в инспекторе · \(rating.md5)")
            .accessibilityLabel(spokenComparison)
            .accessibilityAddTraits(selected ? .isSelected : [])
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
        .higContentCard(selected: selected)
    }

    // GridRow forwards accessibility modifiers to every cell, so name the whole card once.
    private var spokenComparison: String {
        let rating = row.rating
        let prediction = row.prediction
        return "Изображение #\(rating.image_id). Разница по \(axis.title) \(decimal(row.discrepancy(axis))). "
            + "Человек, X \(decimal(rating.x)), Y \(decimal(rating.y)). "
            + "Модель, X \(decimal(prediction.x)), Y \(decimal(prediction.y))."
    }

    @ViewBuilder private var comparison: some View {
        if typeSize.isAccessibilitySize {
            VStack(alignment: .leading, spacing: 8) {
                Text("Человек").font(.headline)
                Text(row.rating.point.caption)
                Text("Модель").font(.headline)
                Text(row.prediction.caption)
            }
            .monospacedDigit()
            .frame(maxWidth: .infinity, alignment: .leading)
        } else {
            Grid(alignment: .trailing, horizontalSpacing: 14, verticalSpacing: 4) {
                GridRow {
                    Text("")
                    Text("X").help(axes.x)
                    Text("Y").help(axes.y)
                }
                .font(.caption.weight(.medium)).foregroundStyle(HIGColor.detailText)
                comparisonRow("Человек", row.rating.point)
                comparisonRow("Модель", row.prediction)
            }
            .monospacedDigit()
        }
    }

    private func comparisonRow(_ title: String, _ point: ReviewPoint) -> some View {
        GridRow {
            Text(title).foregroundStyle(HIGColor.detailText).frame(maxWidth: .infinity, alignment: .leading)
            Text(decimal(point.x)).fontWeight(axis == .x ? .semibold : .regular)
            Text(decimal(point.y)).fontWeight(axis == .y ? .semibold : .regular)
        }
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
        ReviewPage(path: "/api/outliers",
                   query: [URLQueryItem(name: "prediction", value: source.rawValue)], store: store) {
            ReviewRow {
                ReviewRow {
                    sourcePicker
                    ReviewSearch(text: $search)
                }
                ReviewAxisControls(axis: $axis, minGap: $minGap)
            }
        } results: { report, width in
            let filters = XYFilters(axis: axis, search: search, minGap: minGap)
            FilteredReviews(version: store.reportVersion, filters: filters, select: report.filtered) { applied, rows in
                let summary = "К разбору \(rows.count) · С прогнозом \(report.ratings.count) из \(report.total)"
                let selected = store.selection.flatMap { item in
                    rows.first { $0.rating.matches(item) }?.rating.inspected(sfwVerified: appState.sfw)
                }
                ReviewGrid(width: width, rows: rows, summary: summary, warning: report.notices) { row in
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

    private var sourcePicker: some View {
        // Only a picker selection should replace the preference when a report lacks OOF.
        SourcePicker(source: Binding(
            get: { source },
            set: {
                source = $0
                UserDefaults.standard.set($0.rawValue, forKey: "monlearner.outliers.source")
            }
        ), oofAvailable: store.report?.oof_available ?? true)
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
        ReviewPopover {
            Text("\(choice.title) #\(row.image_id)?").font(.headline)
            ReviewDetail(title: "Галерея", value: row.gallery)
            if let tags {
                ReviewDetail(title: "Сейчас в Monbooru", value: tags.current)
                ReviewDetail(title: "Новая метка", value: choice.tag)
                if tags.training {
                    Text("Тег meta:train для обучения X/Y сохранится.").foregroundStyle(HIGColor.detailText)
                } else {
                    Toggle("Добавить в обучение X/Y (meta:train)", isOn: $train)
                }
                if row.gallery == "streaming", choice == .reject {
                    Label {
                        Text(effects(tags)).fixedSize(horizontal: false, vertical: true)
                    } icon: {
                        Image(systemName: "exclamationmark.triangle").foregroundStyle(Color.reviewWarning)
                    }
                    .font(.callout)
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
                    .tint(choice == .reject ? HIGColor.destructiveText : HIGColor.filledAction)
                }
                .alert("Удалить исходник #\(row.image_id) после импорта?", isPresented: $confirmDeletion) {
                    Button("Импортировать и удалить исходник", role: .destructive) { commit(tags) }
                    Button("Отмена", role: .cancel) {}
                } message: {
                    Text(effects(tags))
                }
            } else if let failure {
                Text(failure).foregroundStyle(HIGColor.destructiveText)
                Button("Повторить") { retry += 1 }
            } else {
                ProgressView("Проверка тегов Monbooru…").controlSize(.small)
            }
        }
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
        let selected = appState.showInspector && appState.inspectedImage?.identity == item.identity
        VStack(spacing: 10) {
            Button { store.inspect(item, appState: appState) } label: {
                VStack(spacing: 8) {
                    ReviewThumbnail(path: row.thumbnail)
                    ReviewHeading(imageID: row.image_id,
                                  badge: row.uncertain ? "\(row.gallery) · Зона сомнения" : row.gallery)
                    ReviewDetail(title: "Метка", value: row.label == 1 ? "meta:import" : "meta:no_import")
                    ReviewDetail(title: "Модель", value: row.predicted == 1 ? "За импорт" : "Против импорта")
                    ReviewDetail(title: "Прогноз / порог",
                                 value: "\(decimal(row.score, digits: 4)) / \(decimal(threshold, digits: 4))")
                    if let elo = row.arena_elo {
                        let conflict = row.arena_conflict == true
                        let caption = "\(decimal(elo, digits: 0)) Elo · боёв \(row.arena_matches ?? 0)"
                        ReviewDetail(title: conflict ? "Двойной конфликт" : "Арена",
                                     value: caption, warning: conflict)
                            .font(.subheadline)
                            .help(conflict ? "Арена и модель расходятся с меткой" : "Рейтинг и число боёв")
                    }
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .help("Открыть в инспекторе · \(row.md5)")
            .accessibilityAddTraits(selected ? .isSelected : [])
            Divider()
            if row.editable {
                Group {
                    ReviewRow(spacing: 8) {
                        Button("Отклонить", role: .destructive) { choice = .reject }
                            .tint(HIGColor.destructiveText)
                            .accessibilityLabel("Отклонить #\(row.image_id)")
                            .accessibilityHint("Показывает изменения перед подтверждением")
                        Button("Импортировать") { choice = .approve }
                            #if os(iOS)
                            .tint(Color.primary)
                            #endif
                            .accessibilityLabel("Импортировать #\(row.image_id)")
                            .accessibilityHint("Показывает изменения перед подтверждением")
                    }
                    .buttonStyle(.bordered)
                    #if os(iOS)
                    .controlSize(.large)
                    #endif
                }
                .popover(item: $choice) { selection in
                    DecisionPopover(row: row, choice: selection) { body in
                        save(body, choice: selection)
                    }
                }
            } else {
                Text("Решения доступны для default и streaming.")
                    .font(.caption).foregroundStyle(HIGColor.detailText)
            }
        }
        .padding(12)
        .higContentCard(selected: selected)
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
        ReviewPage(path: "/api/import-outliers", store: store) {
            ReviewRow(spacing: 16) {
                ReviewRow {
                    ReviewRow { pickers }
                    ReviewSearch(text: $filters.search)
                }
                ReviewRow(spacing: 8) { toggles }
                    #if os(iOS)
                    .toggleStyle(.button)
                    .buttonStyle(.plain)
                    .font(.subheadline)
                    #endif
            }
        } results: { report, width in
            FilteredReviews(version: store.reportVersion, filters: filters, select: report.filtered) { applied, rows in
                let bucket = report.bucket(for: applied.source)
                let summary = "Ошибок \(rows.count) из \(bucket.errors.count) · С прогнозом \(bucket.scored) из \(report.total)"
                let warning = report.skipped > 0 ? "Пропущено строк отчёта — \(report.skipped)" : nil
                let selected = store.selection.flatMap { item in
                    rows.first { $0.gallery == item.gallery && $0.image_id == item.imageID && $0.md5 == item.md5 }?
                        .inspected(sfwVerified: appState.sfw)
                }
                ReviewGrid(width: width, rows: rows, summary: summary, warning: warning, minimum: 276) { row in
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
        .reviewMenu("Тип ошибки", value: errorTitle(filters.label))
        .help("FP — модель за импорт при метке 0. FN — против при метке 1.")
    }

    private func errorTitle(_ label: Int) -> String {
        switch label {
        case 0: "FP · Лишний импорт"
        case 1: "FN · Пропуск импорта"
        default: "Все ошибки"
        }
    }

    @ViewBuilder private var toggles: some View {
        filterToggle("Двойной конфликт", isOn: $filters.onlyConflict)
            .help("Арена и модель расходятся с меткой")
            .accessibilityLabel("Только двойной конфликт")
            .accessibilityHint("Арена и модель расходятся с меткой")
        filterToggle("Вне зоны сомнения", isOn: $filters.hideUncertain)
            .accessibilityLabel("Скрыть зону сомнения")
    }

    private func filterToggle(_ title: String, isOn: Binding<Bool>) -> some View {
        Toggle(isOn: isOn) {
            #if os(iOS)
            HStack(spacing: 5) {
                Image(systemName: isOn.wrappedValue ? "checkmark.circle.fill" : "circle")
                    .foregroundStyle(isOn.wrappedValue ? Color.accentColor : HIGColor.detailText)
                    .accessibilityHidden(true)
                Text(title)
            }
            .reviewHitArea()
            #else
            Text(title)
            #endif
        }
    }
}
