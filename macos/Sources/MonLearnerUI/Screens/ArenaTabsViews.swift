import Foundation
import MonLearnerCore
import SwiftUI

// MARK: - Arena preferences

extension ArenaSubTab {
    private func preferenceKey(_ name: String) -> String {
        "monlearner.arena.\(rawValue).\(name)"
    }

    func savedValue<Value: Equatable>(_ name: String, default fallback: Value, allowed: [Value] = []) -> Value {
        guard let value = UserDefaults.standard.object(forKey: preferenceKey(name)) as? Value,
              allowed.isEmpty || allowed.contains(value) else { return fallback }
        return value
    }

    func save(_ value: Any, for name: String) {
        UserDefaults.standard.set(value, forKey: preferenceKey(name))
    }
}

struct ArenaFilterSelection: Equatable {
    var source = "all"
    var gallery = "all"
    var rating = "all"
    var label = "all"

    static func restored(for tab: ArenaSubTab) -> Self {
        let sources = ["all", "import_dataset", "inbox"] + (tab == .battle ? [] : ["manual"])
        return Self(
            source: tab.savedValue("source", default: "all", allowed: sources),
            gallery: tab.savedValue("gallery", default: "all", allowed: ["all", "default", "streaming"]),
            rating: tab.savedValue("rating", default: "all", allowed: [
                "all", "general", "sensitive", "questionable", "explicit", "unknown",
            ]),
            label: tab.savedValue("label", default: "all", allowed: ["all", "1", "0", "unlabelled"])
        )
    }

    func save(for tab: ArenaSubTab, sfw: Bool) {
        tab.save(source, for: "source")
        tab.save(gallery, for: "gallery")
        // The SFW lock is temporary. Keep the user's unrestricted rating preference.
        if !sfw { tab.save(rating, for: "rating") }
        tab.save(label, for: "label")
    }

    func cleared(sfw: Bool) -> Self {
        Self(rating: sfw ? rating : "all")
    }
}

// MARK: - Shared filters and paging

private struct ArenaFilters {
    let tab: ArenaSubTab
    var selection: ArenaFilterSelection
    var searchQuery = ""
    var monbooruQuery = ""

    init(_ tab: ArenaSubTab) {
        self.tab = tab
        selection = .restored(for: tab)
    }

    func query(sfw: Bool, monbooru: Bool) -> [URLQueryItem] {
        var items = [
            URLQueryItem(name: "q", value: searchQuery.trimmingCharacters(in: .whitespacesAndNewlines)),
            URLQueryItem(name: "source", value: selection.source),
            URLQueryItem(name: "gallery", value: selection.gallery),
            URLQueryItem(name: "rating", value: sfw ? "general" : selection.rating),
            URLQueryItem(name: "label", value: selection.label),
        ]
        if monbooru {
            items.append(URLQueryItem(
                name: "monbooru_query", value: monbooruQuery.trimmingCharacters(in: .whitespacesAndNewlines)
            ))
        }
        return items
    }
}

private struct ArenaFilterButton: View {
    @Environment(AppState.self) private var appState
    @Binding var filters: ArenaFilterSelection
    @ViewState private var showing = false

    var body: some View {
        let cleared = filters.cleared(sfw: appState.sfw)
        Button {
            showing.toggle()
        } label: {
            Label("Фильтры", systemImage: filters != cleared
                  ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle")
        }
        .popover(isPresented: $showing, arrowEdge: .bottom) {
            Form {
                Picker("Источник", selection: $filters.source) {
                    Text("Весь пул").tag("all")
                    Text("Датасет импортера").tag("import_dataset")
                    Text("Из ленты").tag("inbox")
                    Text("Вручную").tag("manual")
                }
                Picker("Галерея", selection: $filters.gallery) {
                    Text("Все галереи").tag("all")
                    Text("default").tag("default")
                    Text("streaming").tag("streaming")
                }
                Picker("Рейтинг", selection: appState.sfw ? .constant("general") : $filters.rating) {
                    Text("Все рейтинги").tag("all")
                    Text("General").tag("general")
                    Text("Sensitive").tag("sensitive")
                    Text("Questionable").tag("questionable")
                    Text("Explicit").tag("explicit")
                    Text("Неизвестен").tag("unknown")
                }
                .disabled(appState.sfw)
                Picker("Метка", selection: $filters.label) {
                    Text("Все метки").tag("all")
                    Text("meta:import").tag("1")
                    Text("meta:no_import").tag("0")
                    Text("Без метки").tag("unlabelled")
                }
                Button("Сбросить фильтры") {
                    filters = cleared
                }
                .disabled(filters == cleared)
            }
            .padding(16)
            .frame(width: 310)
        }
    }
}

// Let controls and metrics wrap when the inspector narrows the detail column.
private struct ArenaRow: Layout {
    var spacing: CGFloat = 8

    private func arrange(_ subviews: Subviews, width: CGFloat) -> ([CGRect], CGSize) {
        var frames: [CGRect] = []
        var x: CGFloat = 0, y: CGFloat = 0, rowHeight: CGFloat = 0, used: CGFloat = 0
        for view in subviews {
            let ideal = view.sizeThatFits(.unspecified)
            let size = ideal.width > width ? view.sizeThatFits(ProposedViewSize(width: width, height: nil)) : ideal
            if x > 0, x + size.width > width {
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            frames.append(CGRect(origin: CGPoint(x: x, y: y), size: size))
            rowHeight = max(rowHeight, size.height)
            used = max(used, x + size.width)
            x += size.width + spacing
        }
        return (frames, CGSize(width: used, height: y + rowHeight))
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(subviews, width: proposal.width ?? .infinity).1
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let frames = arrange(subviews, width: bounds.width).0
        for (view, frame) in zip(subviews, frames) {
            view.place(at: CGPoint(x: bounds.minX + frame.minX, y: bounds.minY + frame.minY),
                       proposal: ProposedViewSize(frame.size))
        }
    }
}

// Keep the sentinel in the scroll content. A new cursor gets a fresh visibility
// check even when the previous batch didn't fill the window.
struct InfiniteScrollFooter: View {
    let count: Int
    let total: Int
    let hasMore: Bool
    let failure: String?
    let loadMore: @MainActor () async -> Void
    @ViewState private var isLoadingMore = false

    var body: some View {
        HStack(spacing: 8) {
            if isLoadingMore {
                ProgressView().controlSize(.small)
            } else {
                Text("Показано \(count) из \(total)").monospacedDigit()
                if let failure {
                    Button("Загрузить ещё", systemImage: "arrow.clockwise") { isLoadingMore = true }
                        .buttonStyle(.borderless)
                        .help(failure)
                        .accessibilityHint(failure)
                }
            }
        }
        .font(.caption)
        .foregroundStyle(.secondary)
        .frame(maxWidth: .infinity, minHeight: 26)
        .onScrollVisibilityChange(threshold: 0.01) { visible in
            if visible, hasMore, failure == nil { isLoadingMore = true }
        }
        .task(id: isLoadingMore) { [isLoadingMore] in
            guard isLoadingMore, !Task.isCancelled else { return }
            await loadMore()
            self.isLoadingMore = false
        }
    }
}

private protocol ArenaPage: Decodable, Sendable {
    associatedtype Row: Identifiable & Sendable where Row.ID == String
    var rows: [Row] { get set }
    var total: Int { get set }
    var generalOnly: Bool { get }
    static var tab: ArenaSubTab { get }
    func item(matching identity: InspectedImage.Identity) -> ArenaItemDTO?
}

@MainActor
@Observable
private final class ArenaFeed<Page: ArenaPage> {
    let path: String
    let query: [URLQueryItem]
    let limit: Int
    let nonce: Int
    let client: APIClient
    var page: Page?
    var failure: String?
    var appendFailure: String?
    var refreshing = false
    private var generation = 0
    // Leaderboard IDs are MD5s. Chain and variant feeds use their own stable row IDs.
    @ObservationIgnored private var seenMD5s: Set<String> = []

    init(path: String, query: [URLQueryItem], limit: Int, appState: AppState) {
        self.path = path
        self.query = query
        self.limit = limit
        nonce = appState.sfwNonce
        client = appState.client
    }

    private func current(_ token: Int, _ appState: AppState) -> Bool {
        !Task.isCancelled && token == generation && nonce == appState.sfwNonce
            && client === appState.client && !appState.isTogglingSfw
    }

    private func fetch(_ appState: AppState, token: Int, offset: Int, limit: Int) async throws -> Page {
        guard current(token, appState) else { throw CancellationError() }
        let result: Page = try await client.get(path, query: query + [
            URLQueryItem(name: "limit", value: String(limit)),
            URLQueryItem(name: "offset", value: String(offset)),
        ])
        guard current(token, appState) else { throw CancellationError() }
        if appState.sfw && !result.generalOnly {
            throw APIError(status: 200, message: "Данные не соответствуют режиму SFW.")
        }
        return result
    }

    private func reconcileInspector(_ appState: AppState) {
        guard appState.selectedSection == .arena, appState.arenaTab == Page.tab,
              let selected = appState.inspectedImage else { return }
        guard let item = page?.item(matching: selected.identity) else {
            appState.clearInspector()
            return
        }
        let updated = InspectedImage(arena: item)
        if updated != selected { appState.inspect(updated, openPanel: false) }
    }

    func load(_ appState: AppState, debounce: Bool = false) async {
        guard !Task.isCancelled, !refreshing else { return }
        generation += 1
        let token = generation
        let offset = page?.rows.count ?? 0
        failure = nil
        appendFailure = nil
        do {
            if debounce, query.contains(where: { ($0.name == "q" || $0.name == "monbooru_query") && $0.value != "" }) {
                try await Task.sleep(for: .milliseconds(250))
            }
            var result = try await fetch(appState, token: token, offset: offset, limit: limit)
            guard current(token, appState) else { return }
            var rows = page?.rows ?? []
            rows.append(contentsOf: result.rows.filter { seenMD5s.insert($0.id).inserted })
            guard rows.count > offset || offset >= result.total else {
                throw APIError(status: 200, message: "Сервер не вернул новых результатов.")
            }
            result.rows = rows
            page = result
            if offset == 0 { reconcileInspector(appState) }
        } catch {
            guard current(token, appState) else { return }
            if page == nil {
                reconcileInspector(appState)
                failure = error.localizedDescription
            } else {
                appendFailure = error.localizedDescription
            }
        }
    }
}

private struct ArenaBrowser<Page: ArenaPage, Controls: View, Content: View>: View {
    @Environment(AppState.self) private var appState
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Binding var filters: ArenaFilters
    let path: String
    let limit: Int
    let parameters: [URLQueryItem]
    var monbooru = true
    var revision = 0
    @ViewBuilder let controls: () -> Controls
    @ViewBuilder let content: (Page, ArenaFeed<Page>) -> Content
    @ViewState private var refresh = 0

    var body: some View {
        let query = filters.query(sfw: appState.sfw, monbooru: monbooru) + parameters
        let compact = horizontalSizeClass == .compact
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: compact ? 6 : 10) {
                HStack {
                    TextField("ID или MD5", text: $filters.searchQuery)
                    if monbooru && !compact {
                        TextField("Запрос Monbooru", text: $filters.monbooruQuery)
                    }
                    ArenaFilterButton(filters: Binding(
                        get: { filters.selection },
                        set: { selection in
                            filters.selection = selection
                            selection.save(for: filters.tab, sfw: appState.sfw)
                        }
                    ))
                    Button("Обновить", systemImage: "arrow.clockwise") { refresh += 1 }
                        .labelStyle(.iconOnly)
                        .help("Обновить")
                }
                if compact {
                    if monbooru {
                        TextField("Запрос Monbooru", text: $filters.monbooruQuery)
                    }
                    ScrollView(.horizontal) {
                        HStack(spacing: 10) { controls() }
                            .labelsHidden()
                    }
                    .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
                    .fixedSize(horizontal: false, vertical: true)
                } else {
                    ArenaRow(spacing: 10) { controls() }
                        .controlSize(.small)
                        .labelsHidden()
                }
            }
            .textFieldStyle(.roundedBorder)
            .autocorrectionDisabled()
            #if os(iOS)
            .textInputAutocapitalization(.never)
            #endif
            .padding(.horizontal, compact ? 10 : 16)
            .padding(.vertical, compact ? 6 : 12)
            Divider()
            if appState.isTogglingSfw {
                ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
            } else {
                ArenaResults(
                    feed: ArenaFeed(path: path, query: query, limit: limit, appState: appState),
                    content: content
                )
                .id(query)
                .id(revision + refresh)
                .id(ObjectIdentifier(appState.client))
                .id(appState.sfwNonce)
                .transition(.identity)
            }
        }
    }
}

private struct ArenaResults<Page: ArenaPage, Content: View>: View {
    @Environment(AppState.self) private var appState
    @ViewState var feed: ArenaFeed<Page>
    @ViewBuilder let content: (Page, ArenaFeed<Page>) -> Content
    @ViewState private var retry = 0

    var body: some View {
        ZStack {
            if let error = feed.failure {
                HIGEmptyState("Не удалось загрузить данные", symbol: "exclamationmark.triangle",
                              message: error, actionTitle: "Повторить") { retry += 1 }
            } else if let page = feed.page {
                ScrollView {
                    VStack(alignment: .leading, spacing: 14) {
                        content(page, feed)
                        if feed.refreshing {
                            ProgressView().controlSize(.small).frame(maxWidth: .infinity, minHeight: 26)
                        } else if page.rows.isEmpty && feed.appendFailure == nil {
                            HIGEmptyState("Ничего не найдено", symbol: "magnifyingglass",
                                          message: "Измените запрос или фильтры.")
                                .frame(minHeight: 200)
                        } else {
                            InfiniteScrollFooter(count: page.rows.count, total: page.total,
                                                 hasMore: page.rows.count < page.total, failure: feed.appendFailure) {
                                guard !feed.refreshing else { return }
                                await feed.load(appState)
                            }
                            .id(page.rows.count)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(16)
                }
            } else {
                ProgressView("Загрузка…").frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .task(id: retry) {
            if feed.page == nil { await feed.load(appState, debounce: retry == 0) }
        }
    }
}

// MARK: - Leaderboard

private struct LeaderboardPage: ArenaPage {
    static let tab = ArenaSubTab.leaderboard
    func item(matching identity: InspectedImage.Identity) -> ArenaItemDTO? {
        rows.first { InspectedImage(arena: $0).identity == identity }
    }

    private enum CodingKeys: String, CodingKey { case total, rows = "items" }
    var total: Int
    var rows: [ArenaItemDTO]
    var generalOnly: Bool { rows.allSatisfy { $0.rating == "general" } }
}

public struct ArenaLeaderboardView: View {
    @ViewState private var filters = ArenaFilters(.leaderboard)
    @ViewState private var sort = ArenaSubTab.leaderboard.savedValue("sort", default: "score_desc", allowed: [
        "score_desc", "score_asc", "conflict_desc", "matches_desc", "elo_desc", "elo_asc",
    ])
    @ViewState private var playedOnly = ArenaSubTab.leaderboard.savedValue("playedOnly", default: false)
    @ViewState private var collapseVariants = ArenaSubTab.leaderboard.savedValue("collapseVariants", default: true)

    public init() {}

    public var body: some View {
        ArenaBrowser(filters: $filters, path: "/api/arena/leaderboard", limit: 48, parameters: [
            URLQueryItem(name: "sort", value: sort),
            URLQueryItem(name: "played_only", value: playedOnly ? "1" : "0"),
            URLQueryItem(name: "collapse_variants", value: collapseVariants ? "1" : "0"),
        ]) {
            Picker("Сортировка рейтинга", selection: $sort) {
                Text("Оценка по убыванию").tag("score_desc")
                Text("Оценка по возрастанию").tag("score_asc")
                Text("Конфликты с моделью").tag("conflict_desc")
                Text("Больше матчей").tag("matches_desc")
                Text("Elo по убыванию").tag("elo_desc")
                Text("Elo по возрастанию").tag("elo_asc")
            }
            Group {
                Toggle("Только с матчами", isOn: $playedOnly)
                Toggle("Объединять варианты", isOn: $collapseVariants)
            }
            #if os(macOS)
            .toggleStyle(.checkbox)
            #else
            .toggleStyle(.button)
            #endif
            .labelsVisibility(.visible)
        } content: { (page: LeaderboardPage, _) in
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 150, maximum: 220), spacing: 12)], spacing: 12) {
                ForEach(page.rows) { item in
                    LeaderboardCard(item: item)
                }
            }
        }
        .onChange(of: sort) { ArenaSubTab.leaderboard.save(sort, for: "sort") }
        .onChange(of: playedOnly) { ArenaSubTab.leaderboard.save(playedOnly, for: "playedOnly") }
        .onChange(of: collapseVariants) { ArenaSubTab.leaderboard.save(collapseVariants, for: "collapseVariants") }
    }
}

private struct LeaderboardCard: View {
    @Environment(AppState.self) private var appState
    let item: ArenaItemDTO

    private var label: String {
        switch item.label {
        case 1: "meta:import"
        case 0: "meta:no_import"
        default: "Без метки"
        }
    }

    var body: some View {
        Button {
            appState.inspect(InspectedImage(arena: item))
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    MetricPill("#\(item.rank ?? 0)", tint: .accentColor)
                    Text("#\(item.image_id)").font(.caption).foregroundStyle(.secondary)
                    Spacer(minLength: 0)
                }
                .padding(.trailing, (item.variant_count ?? 0) > 1 ? 40 : 0)
                RemoteImageView(path: item.preview_url, maxPixelSize: 320, contentMode: .fit)
                    .frame(maxWidth: .infinity)
                    .frame(height: 150)
                HStack(spacing: 4) {
                    MetricPill(String(format: "%+.2f", item.score), tint: HIGScoreColor.forScore(item.score))
                    MetricPill("\(Int(item.elo.rounded())) Elo")
                }
                HStack(spacing: 4) {
                    if let score = item.model_score {
                        MetricPill(String(format: "М %+.1f", score), tint: .blue)
                            .help("Прогноз модели")
                    }
                    Text("Матчей \(item.matches)").monospacedDigit().foregroundStyle(.secondary)
                }
                .frame(height: 20)
                Text("В \(item.wins) / П \(item.losses) / Н \(item.draws)")
                    .monospacedDigit()
                Text("\(item.gallery) · \(label)").foregroundStyle(.secondary)
            }
            .font(.caption)
            .lineLimit(1)
            .padding(10)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .higContentCard(selected: appState.inspectedImage?.identity == InspectedImage(arena: item).identity)
        .overlay(alignment: .topTrailing) {
            if let count = item.variant_count, count > 1 {
                Button {
                    appState.openConfirmedVariantGroup(query: item.md5)
                } label: {
                    MetricPill("×\(count)", tint: .accentColor)
                }
                .buttonStyle(.plain)
                .help("Открыть группу вариантов")
                .padding(10)
            }
        }
        .contextMenu {
            if let path = item.page, !path.isEmpty {
                Button("Открыть в Monbooru", systemImage: "safari") {
                    appState.openExternalURL(appState.client.url(path: path).absoluteString)
                }
            }
            Button("Копировать MD5", systemImage: "doc.on.doc") {
                HIGClipboard.copy(item.md5)
            }
        }
    }
}

// MARK: - Match chains

private struct ChainsPage: ArenaPage {
    static let tab = ArenaSubTab.chains
    func item(matching identity: InspectedImage.Identity) -> ArenaItemDTO? {
        rows.lazy.flatMap(\.preview_items).first { InspectedImage(arena: $0).identity == identity }
    }

    struct Summary: Decodable, Sendable {
        let total_chains, total_nodes, total_matches, largest_size, isolated_pairs: Int
    }

    private enum CodingKeys: String, CodingKey { case total, summary, rows = "chains" }
    var total: Int
    let summary: Summary
    var rows: [ChainPreview]
    var generalOnly: Bool {
        rows.allSatisfy { $0.preview_items.allSatisfy { $0.rating == "general" } }
    }
}

private struct ChainPreview: Decodable, Identifiable, Sendable {
    let id: String
    let rank, size, matches_count, cycles: Int
    let min_elo, max_elo: Double
    let preview_items: [ArenaItemDTO]
    let matched_md5s: Set<String>
}

private struct ChainDetail: Decodable, Sendable {
    struct Edge: Decodable, Sendable {
        enum Outcome: String, Decodable, Sendable { case left, right, draw }
        let left_md5, right_md5: String
        let outcome: Outcome
        let left_elo_before, right_elo_before: Double?
    }

    let nodes: [ArenaItemDTO]
    let edges: [Edge]
}

public struct ArenaChainsView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var filters = ArenaFilters(.chains)
    @ViewState private var sort = ArenaSubTab.chains.savedValue("sort", default: "size_desc", allowed: [
        "size_desc", "size_asc", "matches_desc", "top_elo_desc", "recent_desc",
    ])
    @ViewState private var minimum = ArenaSubTab.chains.savedValue("minSize", default: 2, allowed: [2, 3, 5, 10])

    public init() {}

    public var body: some View {
        ArenaBrowser(filters: $filters, path: "/api/arena/chains", limit: 20, parameters: [
            URLQueryItem(name: "sort", value: sort),
            URLQueryItem(name: "min_size", value: String(minimum)),
        ]) {
            Picker("Сортировка цепей", selection: $sort) {
                Text("Сначала большие").tag("size_desc")
                Text("Сначала маленькие").tag("size_asc")
                Text("Больше матчей").tag("matches_desc")
                Text("Максимальный Elo").tag("top_elo_desc")
                Text("Недавние матчи").tag("recent_desc")
            }
            Picker("Минимальный размер", selection: $minimum) {
                ForEach([2, 3, 5, 10], id: \.self) { size in
                    Text("Размер от \(size)").tag(size)
                }
            }
        } content: { (page: ChainsPage, _) in
            let summary = page.summary
            ArenaRow {
                MetricPill("Цепей · \(summary.total_chains)", tint: .accentColor)
                MetricPill("Узлов · \(summary.total_nodes)")
                MetricPill("Матчей · \(summary.total_matches)", tint: .blue)
                MetricPill("Макс. цепь · \(summary.largest_size)")
                MetricPill("Отдельных пар · \(summary.isolated_pairs)")
            }
            LazyVStack(spacing: 12) {
                ForEach(page.rows) { chain in
                    ChainCard(chain: chain, rating: appState.sfw ? "general" : filters.selection.rating)
                }
            }
        }
        .onChange(of: sort) { ArenaSubTab.chains.save(sort, for: "sort") }
        .onChange(of: minimum) { ArenaSubTab.chains.save(minimum, for: "minSize") }
    }
}

private struct ChainCard: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let chain: ChainPreview
    let rating: String
    @ViewState private var expanded = false
    @ViewState private var graph: ChainGraphLayout?
    @ViewState private var error: String?
    @ViewState private var retry = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            HStack(alignment: .top) {
                ArenaRow(spacing: 6) {
                    MetricPill("#\(chain.rank)", tint: .accentColor)
                    MetricPill("\(chain.size) картинок")
                    MetricPill("Матчей · \(chain.matches_count)")
                    MetricPill("Перекрёстных · \(chain.cycles)", tint: chain.cycles > 0 ? .orange : .secondary)
                    MetricPill("\(Int(chain.min_elo.rounded()))–\(Int(chain.max_elo.rounded())) Elo")
                }
                Spacer(minLength: 4)
                Button(expanded ? "Свернуть" : "Развернуть", systemImage: expanded ? "chevron.up" : "chevron.down") {
                    withAnimation(reduceMotion ? nil : HIGMotion.snappy) { expanded.toggle() }
                }
                .controlSize(.small)
            }
            ScrollView(.horizontal) {
                LazyHStack(spacing: 8) {
                    ForEach(chain.preview_items) { item in
                        Button {
                            appState.inspect(InspectedImage(arena: item))
                        } label: {
                            VStack(spacing: 4) {
                                RemoteImageView(path: item.preview_url, maxPixelSize: 240)
                                    .frame(width: 94, height: 84)
                                Text("\(Int(item.elo.rounded())) Elo")
                                Text(String(format: "%+.2f", item.score))
                                    .foregroundStyle(HIGScoreColor.forScore(item.score))
                            }
                            .font(.caption.monospacedDigit())
                            .padding(5)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .higContentCard(selected: chain.matched_md5s.contains(item.md5), cornerRadius: 8)
                        .help("#\(item.image_id)")
                    }
                    if chain.size > chain.preview_items.count {
                        MetricPill("+\(chain.size - chain.preview_items.count)")
                    }
                }
                .padding(.bottom, 4)
            }
            if expanded {
                Divider()
                VStack {
                    if let graph {
                        ChainGraph(layout: graph)
                    } else if let error {
                        HStack {
                            Text(error).foregroundStyle(.secondary)
                            Button("Повторить") { retry += 1 }
                        }
                    } else {
                        ProgressView("Загрузка графа…").frame(maxWidth: .infinity)
                    }
                }
                .task(id: retry) { await loadDetail() }
                .transition(reduceMotion ? .identity : .opacity)
            }
        }
        .padding(12)
        .higContentCard()
    }

    private func loadDetail() async {
        guard graph == nil else { return }
        let nonce = appState.sfwNonce
        error = nil
        do {
            var query = [URLQueryItem(name: "id", value: chain.id)]
            if rating != "all" { query.append(URLQueryItem(name: "rating", value: rating)) }
            let detail: ChainDetail = try await appState.client.get("/api/arena/chain", query: query)
            guard !Task.isCancelled, nonce == appState.sfwNonce else { return }
            if appState.sfw && detail.nodes.contains(where: { $0.rating != "general" }) {
                throw APIError(status: 200, message: "Цепь не соответствует режиму SFW.")
            }
            graph = ChainGraphLayout(detail)
        } catch {
            guard !Task.isCancelled, nonce == appState.sfwNonce else { return }
            self.error = error.localizedDescription
        }
    }
}

// The server ranks nodes by descending Elo. Consecutive ranks fill a column from top to bottom.
private struct ChainGraphLayout {
    static let chipWidth: CGFloat = 102
    static let chipHeight: CGFloat = 46
    static let columnGap: CGFloat = 62
    static let rowGap: CGFloat = 32
    static let margin: CGFloat = 36

    struct Link {
        let edge: ChainDetail.Edge
        let start, end, control1, control2: CGPoint
        let horizontalExtent: ClosedRange<CGFloat>
        let upset: Bool

        func incident(to md5: String) -> Bool {
            edge.left_md5 == md5 || edge.right_md5 == md5
        }
    }

    let columns: [[ArenaItemDTO]]
    let height: CGFloat
    let links: [Link]

    init(_ detail: ChainDetail) {
        let nodes = detail.nodes
        let rows = min(5, max(1, (nodes.count + 5) / 6))
        height = CGFloat(rows) * (Self.chipHeight + Self.rowGap) - Self.rowGap + Self.margin * 2
        columns = stride(from: 0, to: nodes.count, by: rows).map { start in
            Array(nodes[start..<min(nodes.count, start + rows)])
        }
        var centers: [String: CGPoint] = [:]
        var ratings: [String: Double] = [:]
        for (index, column) in columns.enumerated() {
            let x = Self.margin + Self.chipWidth / 2 + CGFloat(index) * (Self.chipWidth + Self.columnGap)
            for (row, node) in column.enumerated() {
                let delta = CGFloat(row) - CGFloat(column.count - 1) / 2
                centers[node.md5] = CGPoint(x: x, y: height / 2 + delta * (Self.chipHeight + Self.rowGap))
                ratings[node.md5] = node.elo
            }
        }
        // Spread rematches across distinct curves even when the sides swapped.
        func pair(_ edge: ChainDetail.Edge) -> [String] {
            [edge.left_md5, edge.right_md5].sorted()
        }
        var counts: [[String]: Int] = [:]
        for edge in detail.edges { counts[pair(edge), default: 0] += 1 }
        var seen: [[String]: Int] = [:]
        links = detail.edges.compactMap { edge in
            guard let left = centers[edge.left_md5], let right = centers[edge.right_md5] else { return nil }
            let key = pair(edge)
            let count = CGFloat(counts[key, default: 1])
            let index = CGFloat(seen[key, default: 0])
            seen[key, default: 0] += 1
            let spread = count > 1 ? (index / (count - 1) - 0.5) * 2 : 0
            let leftElo = edge.left_elo_before ?? ratings[edge.left_md5] ?? 0
            let rightElo = edge.right_elo_before ?? ratings[edge.right_md5] ?? 0
            let upset = edge.outcome == .left ? leftElo < rightElo : edge.outcome == .right && rightElo < leftElo
            let from = edge.outcome == .right ? right : left
            let to = edge.outcome == .right ? left : right
            let direction: CGFloat = to.x >= from.x ? 1 : -1
            let sameColumn = from.x == to.x
            let side: CGFloat = sameColumn ? 1 : -direction
            let start = CGPoint(x: from.x + direction * Self.chipWidth / 2, y: from.y)
            let end = CGPoint(x: to.x + side * Self.chipWidth / 2, y: to.y)
            let bend: CGFloat = sameColumn ? 30 + spread * 14 : min(90, abs(end.x - start.x) / 2)
            let longArc = from.y == to.y && abs(to.x - from.x) > Self.chipWidth + Self.columnGap
            let lift: CGFloat = sameColumn ? 0 : longArc ? -52 + spread * 12 : spread * 24 - 8
            let control1 = CGPoint(x: start.x + direction * bend, y: start.y + lift)
            let control2 = CGPoint(x: end.x + side * bend, y: end.y + lift)
            // Bound the entire Bézier curve, including same-column loops and the arrowhead.
            let minX = min(start.x, end.x, control1.x, control2.x) - 9
            let maxX = max(start.x, end.x, control1.x, control2.x) + 9
            return Link(edge: edge, start: start, end: end, control1: control1, control2: control2,
                        horizontalExtent: minX...maxX, upset: upset)
        }
    }
}

private struct ChainGraph: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let layout: ChainGraphLayout
    @ViewState private var selected: InspectedImage.Identity?
    @ViewState private var scrollX: CGFloat = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            ArenaRow {
                Label("Победа", systemImage: "arrow.right").foregroundStyle(Color.accentColor)
                Label("Победа аутсайдера", systemImage: "arrow.right.to.line").foregroundStyle(.orange)
                Label("Ничья", systemImage: "minus").foregroundStyle(.secondary)
                if let selected {
                    let count = layout.links.count { $0.incident(to: selected.md5) }
                    Text("Матчей · \(count)").monospacedDigit().contentTransition(.numericText())
                    Button("Снять выделение") {
                        self.selected = nil
                        if appState.inspectedImage?.identity == selected { appState.clearInspector() }
                    }.buttonStyle(.borderless)
                }
            }
            .font(.caption)
            ScrollView(.horizontal) {
                LazyHStack(spacing: ChainGraphLayout.columnGap) {
                    ForEach(layout.columns.indices, id: \.self) { index in
                        VStack(spacing: ChainGraphLayout.rowGap) {
                            ForEach(layout.columns[index]) { node in
                                chip(node)
                            }
                        }
                        .frame(height: layout.height)
                    }
                }
                .padding(.horizontal, ChainGraphLayout.margin)
            }
            .frame(height: layout.height)
            .scrollContentBackground(.hidden)
            .onScrollGeometryChange(for: CGFloat.self) { $0.contentOffset.x } action: { _, x in scrollX = x }
            // Keep the backing canvas viewport-sized even for chains with thousands of nodes.
            .background {
                Canvas { context, size in
                    let viewport = scrollX...(scrollX + size.width)
                    context.translateBy(x: -scrollX, y: 0)
                    for link in layout.links where link.horizontalExtent.overlaps(viewport) {
                        draw(link, in: &context)
                    }
                }
                .allowsHitTesting(false)
            }
        }
    }

    private func chip(_ node: ArenaItemDTO) -> some View {
        let item = InspectedImage(arena: node)
        return Button {
            withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
                selected = selected == item.identity ? nil : item.identity
            }
            if selected != nil {
                appState.inspect(item)
            } else if appState.inspectedImage?.identity == item.identity {
                appState.clearInspector()
            }
        } label: {
            VStack(spacing: 2) {
                Text("#\(node.image_id)").font(.caption.weight(.medium)).lineLimit(1)
                Text("\(Int(node.elo.rounded())) Elo").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            }
            .frame(width: ChainGraphLayout.chipWidth, height: ChainGraphLayout.chipHeight)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .higContentCard(selected: selected == item.identity, cornerRadius: 9)
        .accessibilityAddTraits(selected == item.identity ? .isSelected : [])
    }

    private func draw(_ link: ChainGraphLayout.Link, in context: inout GraphicsContext) {
        let active = selected.map { link.incident(to: $0.md5) } ?? false
        let draw = link.edge.outcome == .draw
        let color: Color = draw ? .secondary : link.upset ? .orange : .accentColor
        let opacity = active ? 1.0 : selected == nil ? 0.72 : 0.12
        var path = Path()
        path.move(to: link.start)
        path.addCurve(to: link.end, control1: link.control1, control2: link.control2)
        let stroke = GraphicsContext.Shading.color(color.opacity(opacity))
        let width: CGFloat = active ? 2.6 : 1.4
        let dash: [CGFloat] = link.upset ? [5, 3] : draw ? [1, 4] : []
        context.stroke(path, with: stroke, style: StrokeStyle(lineWidth: width, lineCap: .round, dash: dash))
        if !draw {
            var arrow = Path()
            let angle = atan2(link.control2.y - link.end.y, link.control2.x - link.end.x)
            for offset in [-0.5, 0.5] {
                arrow.move(to: link.end)
                arrow.addLine(to: CGPoint(x: link.end.x + 7 * cos(angle + offset),
                                          y: link.end.y + 7 * sin(angle + offset)))
            }
            context.stroke(arrow, with: stroke, style: StrokeStyle(lineWidth: width, lineCap: .round))
        }
    }
}

// MARK: - Variants

private enum VariantView: String, Decodable, Sendable {
    case candidates, groups
}

private struct VariantsPage: ArenaPage {
    static let tab = ArenaSubTab.variants
    func item(matching identity: InspectedImage.Identity) -> ArenaItemDTO? {
        rows.lazy.flatMap(\.members).first { InspectedImage(arena: $0).identity == identity }
    }

    struct Summary: Decodable, Sendable {
        let groups_count, grouped_items, candidate_clusters, dismissed_pairs: Int
    }

    var total: Int
    var summary: Summary
    var rows: [VariantCluster]
    var generalOnly: Bool {
        rows.allSatisfy { $0.members.allSatisfy { $0.rating == "general" } }
    }

    private enum CodingKeys: CodingKey { case view, total, summary, candidates, groups }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        total = try values.decode(Int.self, forKey: .total)
        summary = try values.decode(Summary.self, forKey: .summary)
        let view = try values.decode(VariantView.self, forKey: .view)
        rows = try values.decode([VariantCluster].self, forKey: view == .groups ? .groups : .candidates)
    }
}

private struct VariantCluster: Decodable, Identifiable, Sendable {
    enum Kind: Sendable {
        case candidate(suggested: String, min: Double, max: Double)
        case group(id: String, primary: String?)
    }

    let id: String
    let kind: Kind
    let members: [ArenaItemDTO]
    let span_elo: Double
    let total_matches: Int

    private enum CodingKeys: CodingKey {
        case id, members, span_elo, total_matches, suggested_primary_md5, primary_md5, min_sim, max_sim
    }

    init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        members = try values.decode([ArenaItemDTO].self, forKey: .members)
        span_elo = try values.decode(Double.self, forKey: .span_elo)
        total_matches = try values.decode(Int.self, forKey: .total_matches)
        if let groupID = try values.decodeIfPresent(String.self, forKey: .id) {
            id = groupID
            // A filter can hide the primary while other members remain visible.
            kind = .group(id: groupID, primary: try values.decodeIfPresent(String.self, forKey: .primary_md5))
        } else {
            // Candidates have no server ID. Preserve edits only while membership is unchanged.
            id = members.map(\.md5).sorted().joined(separator: ",")
            kind = .candidate(
                suggested: try values.decode(String.self, forKey: .suggested_primary_md5),
                min: try values.decode(Double.self, forKey: .min_sim),
                max: try values.decode(Double.self, forKey: .max_sim)
            )
        }
    }
}

private enum VariantAction: Sendable {
    case confirm(members: [String], primary: String, excluded: [String])
    case dismiss([String])
    case ungroup(group: String, member: String?)
    case primary(group: String, member: String)

    func perform(using client: APIClient) async throws {
        // Each endpoint returns different metadata. The refreshed page is authoritative.
        switch self {
        case let .confirm(members, primary, excluded):
            struct Confirm: Encodable {
                let members: [String]
                let primary_md5: String
                let excluded_md5s: [String]
            }
            let _: JSONValue = try await client.post(
                "/api/arena/variants/confirm",
                body: Confirm(members: members, primary_md5: primary, excluded_md5s: excluded)
            )
        case let .dismiss(ids):
            let _: JSONValue = try await client.post("/api/arena/variants/dismiss", body: ["md5s": ids])
        case let .ungroup(group, member):
            struct Ungroup: Encodable {
                let group_id: String
                let md5: String?
            }
            let _: JSONValue = try await client.post(
                "/api/arena/variants/ungroup", body: Ungroup(group_id: group, md5: member)
            )
        case let .primary(group, member):
            let _: JSONValue = try await client.post(
                "/api/arena/variants/primary", body: ["group_id": group, "primary_md5": member]
            )
        }
    }
}

private extension ArenaFeed where Page == VariantsPage {
    func apply(_ action: VariantAction, to id: String, appState: AppState, reduceMotion: Bool) async {
        // A pre-mutation append would have the wrong offset, even if its query is unchanged.
        generation += 1
        let token = generation
        guard current(token, appState), seenMD5s.contains(id) else { return }
        let prefixCount = max(limit, page?.rows.count ?? 0)
        refreshing = true
        defer { refreshing = false }
        do {
            try await action.perform(using: client)
            guard current(token, appState) else { return }
        } catch {
            guard current(token, appState) else { return }
            appState.showToast(error.localizedDescription, isError: true)
            return
        }

        do {
            // Even changing the primary can reorder groups by updated_at. Publish the
            // refreshed prefix atomically, respecting the server's 50-row page cap.
            var result = try await fetch(appState, token: token, offset: 0, limit: min(prefixCount, 50))
            var rows = result.rows
            while rows.count < min(prefixCount, result.total) {
                let next = try await fetch(appState, token: token, offset: rows.count,
                                           limit: min(prefixCount - rows.count, 50))
                guard !next.rows.isEmpty || rows.count >= next.total else {
                    throw APIError(status: 200, message: "Сервер не вернул новых результатов.")
                }
                rows.append(contentsOf: next.rows)
                result = next
            }
            guard current(token, appState) else { return }
            var ids: Set<String> = []
            result.rows = rows.filter { ids.insert($0.id).inserted }
            seenMD5s = ids
            appendFailure = nil
            withAnimation(reduceMotion ? nil : HIGMotion.snappy) { page = result }
            reconcileInspector(appState)
        } catch {
            guard current(token, appState) else { return }
            // The mutation succeeded. Do not offer actions on stale groups.
            seenMD5s.removeAll()
            page = nil
            reconcileInspector(appState)
            failure = "Не удалось обновить варианты. \(error.localizedDescription)"
        }
    }
}

public struct ArenaVariantsView: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(AppState.self) private var appState
    @ViewState private var filters = ArenaFilters(.variants)
    @ViewState private var view = VariantView(rawValue: ArenaSubTab.variants.savedValue("view", default: "")) ?? .candidates
    @ViewState private var minSim = ArenaSubTab.variants.savedValue("minSim", default: "0.96", allowed: [
        "0.98", "0.96", "0.95", "0.94", "0.93",
    ])
    @ViewState private var sort = ArenaSubTab.variants.savedValue("sort", default: "sim_desc", allowed: [
        "sim_desc", "drift_desc", "size_desc",
    ])
    @ViewState private var revision = 0
    @ViewState private var busy = false

    public init() {}

    public var body: some View {
        ArenaBrowser(filters: $filters, path: "/api/arena/variants", limit: 12, parameters: [
            URLQueryItem(name: "view", value: view.rawValue),
            URLQueryItem(name: "min_sim", value: minSim),
            URLQueryItem(name: "sort", value: sort),
        ], monbooru: false, revision: revision) {
            Picker("Варианты", selection: Binding(
                get: { view },
                set: { selection in
                    view = selection
                    ArenaSubTab.variants.save(selection.rawValue, for: "view")
                }
            )) {
                Text("На разбор").tag(VariantView.candidates)
                Text("Подтверждённые").tag(VariantView.groups)
            }
            .pickerStyle(.segmented)
            if view == .candidates {
                Picker("Минимальное сходство", selection: $minSim) {
                    Text("От 98%").tag("0.98")
                    Text("От 96%").tag("0.96")
                    Text("От 95%").tag("0.95")
                    Text("От 94%").tag("0.94")
                    Text("От 93%").tag("0.93")
                }
            }
            Picker("Сортировка вариантов", selection: $sort) {
                Text(view == .groups ? "Сначала новые" : "Сначала похожие").tag("sim_desc")
                Text("Больше разница Elo").tag("drift_desc")
                Text("Сначала крупные").tag("size_desc")
            }
            if busy { ProgressView().controlSize(.small) }
        } content: { (page: VariantsPage, feed) in
            let summary = page.summary
            ArenaRow {
                MetricPill("Групп · \(summary.groups_count)", tint: .accentColor)
                MetricPill("В группах · \(summary.grouped_items)")
                MetricPill("Кандидатов · \(summary.candidate_clusters)", tint: .blue)
                MetricPill("Отклонено пар · \(summary.dismissed_pairs)")
            }
            .contentTransition(.numericText())
            LazyVStack(spacing: 12) {
                ForEach(page.rows) { cluster in
                    VariantCard(cluster: cluster) { action in
                        save(action, id: cluster.id, feed: feed)
                    }
                }
            }
        }
        .disabled(busy)
        .onChange(of: minSim) { ArenaSubTab.variants.save(minSim, for: "minSim") }
        .onChange(of: sort) { ArenaSubTab.variants.save(sort, for: "sort") }
        .onAppear { consumeSearch() }
        .onChange(of: appState.pendingVariantSearchQuery) { _, _ in consumeSearch() }
    }

    private func consumeSearch() {
        guard let query = appState.pendingVariantSearchQuery else { return }
        // Jump directly to the group without overwriting the saved picker or filters.
        view = .groups
        filters.selection = ArenaFilterSelection()
        filters.searchQuery = query
        appState.pendingVariantSearchQuery = nil
        revision += 1
    }

    private func save(_ action: VariantAction, id: String, feed: ArenaFeed<VariantsPage>) {
        guard !busy, !appState.isTogglingSfw else { return }
        busy = true
        Task {
            defer { busy = false }
            await feed.apply(action, to: id, appState: appState, reduceMotion: reduceMotion)
        }
    }
}

private struct VariantSelection {
    private(set) var excluded: Set<String> = []
    private var chosen: String?

    func primary(in cluster: VariantCluster) -> String? {
        switch cluster.kind {
        case let .group(_, primary): return primary
        case let .candidate(suggested, _, _):
            return chosen ?? (excluded.contains(suggested) ? nil : suggested)
        }
    }

    mutating func setIncluded(_ include: Bool, md5: String, in cluster: VariantCluster) {
        let previous = primary(in: cluster)
        if include { excluded.remove(md5) } else { excluded.insert(md5) }
        if let previous, !excluded.contains(previous) { return }
        let remaining = cluster.members.filter { !excluded.contains($0.md5) }
        chosen = remaining.first(where: { $0.matches > 0 })?.md5 ?? remaining.first?.md5
    }

    mutating func select(_ md5: String) {
        excluded.remove(md5)
        chosen = md5
    }
}

private struct VariantCard: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    let cluster: VariantCluster
    let save: (VariantAction) -> Void
    @ViewState private var selection = VariantSelection()
    @ViewState private var removalTarget: ArenaItemDTO?
    @ViewState private var confirmingDissolution = false
    @ViewState private var confirms = 0
    @ViewState private var dismissals = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ArenaRow(spacing: 6) {
                MetricPill("\(cluster.members.count) картинок", tint: .accentColor)
                switch cluster.kind {
                case let .candidate(_, minimum, maximum):
                    MetricPill(String(format: "cos %.1f–%.1f%%", minimum * 100, maximum * 100), tint: .blue)
                case .group:
                    MetricPill("Подтверждена", tint: .green)
                }
                MetricPill("ΔElo \(Int(cluster.span_elo.rounded()))")
                MetricPill("Матчей · \(cluster.total_matches)")
            }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 132, maximum: 175), spacing: 10)], spacing: 10) {
                ForEach(cluster.members) { member in
                    tile(member)
                }
            }
            Divider()
            footer
        }
        .padding(12)
        .higContentCard()
        .confirmationDialog("Удалить изображение из группы?", isPresented: Binding(
            get: { removalTarget != nil },
            set: { if !$0 { removalTarget = nil } }
        ), titleVisibility: .visible, presenting: removalTarget) { member in
            Button("Удалить из группы", role: .destructive) {
                if case let .group(id, _) = cluster.kind {
                    save(.ungroup(group: id, member: member.md5))
                }
            }
            Button("Отмена", role: .cancel) {}
        } message: { member in
            Text("Изображение #\(member.image_id) сохранится. Если в группе останется одно изображение, группа будет распущена.")
        }
        .transition(reduceMotion ? .identity : .asymmetric(
            insertion: .opacity, removal: .opacity.combined(with: .scale(scale: 0.97))
        ))
    }

    private func tile(_ member: ArenaItemDTO) -> some View {
        let md5 = member.md5
        let isPrimary = selection.primary(in: cluster) == md5
        return VariantTile(member: member, isPrimary: isPrimary, included: !selection.excluded.contains(md5)) {
            switch cluster.kind {
            case .candidate:
                HStack {
                    Toggle("В группе", isOn: Binding(
                        get: { !selection.excluded.contains(md5) },
                        set: { include in
                            withAnimation(reduceMotion ? nil : HIGMotion.smooth) {
                                selection.setIncluded(include, md5: md5, in: cluster)
                            }
                        }
                    ))
                    #if os(macOS)
                    .toggleStyle(.checkbox)
                    #else
                    .toggleStyle(.switch)
                    .labelsHidden()
                    #endif
                    Spacer(minLength: 0)
                    star(member, selected: isPrimary, compact: true) {
                        withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
                            selection.select(md5)
                        }
                    }
                }
            case let .group(id, _):
                HStack {
                    star(member, selected: isPrimary, compact: horizontalSizeClass == .compact) {
                        save(.primary(group: id, member: md5))
                    }
                    Spacer(minLength: 0)
                    Divider().frame(height: 14)
                    Button(role: .destructive) {
                        removalTarget = member
                    } label: {
                        Label("Удалить из группы", systemImage: "minus.circle")
                            .labelStyle(.iconOnly)
                            #if os(iOS)
                            .frame(width: 44, height: 44)
                            .contentShape(Rectangle())
                            #endif
                    }
                    .help("Удалить #\(member.image_id) из группы…")
                }
            }
        }
    }

    private func star(_ member: ArenaItemDTO, selected: Bool, compact: Bool, action: @escaping () -> Void) -> some View {
        Button(action: action) {
            HStack(spacing: 3) {
                Image(systemName: selected ? "star.fill" : "star")
                    .symbolEffect(.bounce, value: !reduceMotion && selected)
                if !compact { Text("Главный") }
            }
            .foregroundStyle(selected ? Color.orange : Color.secondary)
            #if os(iOS)
            .frame(minWidth: 44, minHeight: 44)
            .contentShape(Rectangle())
            #endif
        }
        .disabled(selected)
        .accessibilityLabel(selected ? "Главный" : "Сделать #\(member.image_id) главным")
        .help(selected ? "Главный" : "Сделать главным")
    }

    @ViewBuilder private var footer: some View {
        switch cluster.kind {
        case .candidate:
            let members = cluster.members.map(\.md5).filter { !selection.excluded.contains($0) }
            let dismiss = Button {
                dismissals += 1
                save(.dismiss(cluster.members.map(\.md5)))
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "xmark").symbolEffect(.bounce, value: reduceMotion ? 0 : dismissals)
                    Text("Разные арты")
                }
            }
            .buttonStyle(.bordered)
            let confirm = Button {
                guard let primary = selection.primary(in: cluster), members.count >= 2 else { return }
                confirms += 1
                save(.confirm(members: members, primary: primary, excluded: selection.excluded.sorted()))
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "checkmark").symbolEffect(.bounce, value: reduceMotion ? 0 : confirms)
                    Text("Склеить группу (\(members.count))").contentTransition(.numericText())
                }
            }
            .buttonStyle(.bordered)
            .disabled(members.count < 2)
            ViewThatFits(in: .horizontal) {
                HStack {
                    dismiss
                    Spacer(minLength: 12)
                    confirm
                }
                VStack(alignment: .leading, spacing: 12) {
                    dismiss
                    confirm.frame(maxWidth: .infinity, alignment: .trailing)
                }
            }
        case let .group(id, _):
            Button("Распустить группу", role: .destructive) {
                confirmingDissolution = true
            }
            .buttonStyle(.bordered)
            .confirmationDialog("Распустить группу?", isPresented: $confirmingDissolution, titleVisibility: .visible) {
                Button("Распустить", role: .destructive) { save(.ungroup(group: id, member: nil)) }
                Button("Отмена", role: .cancel) {}
            } message: {
                Text("Все изображения группы снова станут отдельными. Сами изображения сохранятся.")
            }
        }
    }
}

private struct VariantTile<Controls: View>: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let member: ArenaItemDTO
    let isPrimary: Bool
    let included: Bool
    @ViewBuilder let controls: () -> Controls

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                appState.inspect(InspectedImage(arena: member))
            } label: {
                RemoteImageView(path: member.preview_url, maxPixelSize: 320)
                    .opacity(included ? 1 : 0.42)
                    .frame(maxWidth: .infinity)
                    .frame(height: 124)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Открыть #\(member.image_id) в инспекторе")
            HStack(spacing: 3) {
                Text("#\(member.image_id)").fontWeight(.medium)
                Spacer(minLength: 0)
                MetricPill(member.rating, tint: HIGScoreColor.forRating(member.rating), monospaced: false)
            }
            Text("\(Int(member.elo.rounded())) Elo · матчей \(member.matches)")
                .monospacedDigit()
                .foregroundStyle(.secondary)
            controls()
                .controlSize(.small)
                .buttonStyle(.borderless)
        }
        .font(.caption)
        .lineLimit(1)
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .higContentCard(selected: isPrimary, cornerRadius: 9)
        .animation(reduceMotion ? nil : HIGMotion.smooth, value: included)
    }
}
