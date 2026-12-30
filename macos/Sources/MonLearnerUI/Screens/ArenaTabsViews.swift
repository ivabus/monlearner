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

private extension Color {
    static var arenaHighlight: Color { .orange.mix(with: .primary, by: 0.26) }
}

private struct ArenaSearchField: View {
    let title: String
    @Binding var text: String
    @FocusState private var focused: Bool
    #if os(iOS)
    @Environment(\.dynamicTypeSize) private var textSize
    var shortPrompt: String?
    #endif

    private var prompt: Text {
        #if os(iOS)
        let label = textSize.isAccessibilitySize ? shortPrompt ?? title : title
        return Text(label).font(.body).foregroundColor(HIGColor.detailText)
        #else
        Text(title).foregroundColor(HIGColor.detailText)
        #endif
    }

    var body: some View {
        HStack(spacing: 6) {
            Image(systemName: "magnifyingglass")
                .foregroundStyle(HIGColor.detailText)
                .accessibilityHidden(true)
            TextField(title, text: $text, prompt: prompt)
                .textFieldStyle(.plain)
                .accessibilityLabel(title)
                .focused($focused)
                .autocorrectionDisabled()
                #if os(iOS)
                .frame(minHeight: 44)
                .textInputAutocapitalization(.never)
                #else
                .frame(minHeight: 28)
                #endif
            if !text.isEmpty {
                Button {
                    text = ""
                } label: {
                    Image(systemName: "xmark.circle.fill")
                        .foregroundStyle(HIGColor.detailText)
                        #if os(iOS)
                        .frame(minWidth: 44, minHeight: 44)
                        #else
                        .frame(minWidth: 20, minHeight: 28)
                        #endif
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Очистить поиск")
                .help("Очистить")
            }
        }
        #if os(iOS)
        .font(.body)
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        .padding(.leading, 12)
        .padding(.trailing, text.isEmpty ? 12 : 4)
        .frame(minHeight: 44)
        .background {
            Capsule()
                .fill(HIGColor.controlBackground)
                .accessibilityHidden(true)
        }
        #else
        .padding(.horizontal, 8)
        .background {
            RoundedRectangle(cornerRadius: 7)
                .fill(HIGColor.controlBackground)
                .accessibilityHidden(true)
        }
        .overlay {
            RoundedRectangle(cornerRadius: 7)
                .strokeBorder(focused ? Color.accentColor : HIGColor.separator, lineWidth: focused ? 2 : 0.5)
                .allowsHitTesting(false)
        }
        #endif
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
                .arenaToolbarLabel()
        }
        .help("Фильтры")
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
            #if os(macOS)
            .frame(width: 350)
            #else
            .frame(idealWidth: 350, maxWidth: .infinity)
            #endif
        }
    }
}

// Let controls and metrics wrap when the inspector narrows the detail column.
private struct ArenaRow: Layout {
    var spacing: CGFloat = 8

    private func arrange(_ subviews: Subviews, width: CGFloat) -> ([CGRect], CGSize) {
        var frames: [CGRect] = []
        var x: CGFloat = 0, y: CGFloat = 0, rowHeight: CGFloat = 0, used: CGFloat = 0
        var rowStart = 0
        func centerRow() {
            for index in rowStart..<frames.count {
                let offset = (rowHeight - frames[index].height) / 2
                frames[index].origin.y += offset
            }
            rowStart = frames.count
        }
        for view in subviews {
            let ideal = view.sizeThatFits(.unspecified)
            // SwiftUI probes the minimum size with zero width. Wrapping a checkbox
            // label one letter per line would inflate the whole window's minimum height.
            let size = width > 0 && ideal.width > width
                ? view.sizeThatFits(ProposedViewSize(width: width, height: nil)) : ideal
            if x > 0, x + size.width > width {
                centerRow()
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            frames.append(CGRect(origin: CGPoint(x: x, y: y), size: size))
            rowHeight = max(rowHeight, size.height)
            used = max(used, x + size.width)
            x += size.width + spacing
        }
        centerRow()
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

#if os(macOS)
private enum ArenaSearchLayout: Equatable, Sendable {
    case regular, compact, stacked

    init(width: CGFloat) {
        self = width < 368 ? .stacked : width < 452 ? .compact : .regular
    }
}

private struct ArenaSearchLabelStyle: LabelStyle {
    let compact: Bool

    func makeBody(configuration: Configuration) -> some View {
        if compact {
            Label(configuration).labelStyle(.iconOnly)
        } else {
            Label(configuration).labelStyle(.automatic)
        }
    }
}
#endif

private struct ArenaBrowser<Page: ArenaPage, Controls: View, Content: View>: View {
    @Environment(AppState.self) private var appState
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Binding var filters: ArenaFilters
    let path: String
    let limit: Int
    let parameters: [URLQueryItem]
    var monbooru = true
    var revision = 0
    var onViewportHeightChange: ((CGFloat) -> Void)? = nil
    @ViewBuilder let controls: () -> Controls
    @ViewBuilder let content: (Page, ArenaFeed<Page>) -> Content
    @ViewState private var refresh = 0

    #if os(macOS)
    @ViewState private var searchLayout = ArenaSearchLayout.regular
    #endif

    var body: some View {
        let query = filters.query(sfw: appState.sfw, monbooru: monbooru) + parameters
        let compact = horizontalSizeClass == .compact
        VStack(spacing: 0) {
            VStack(alignment: .leading, spacing: 8) {
                #if os(macOS)
                HStack(spacing: 8) {
                    if monbooru {
                        // Keep field identity and keyboard focus while resizing the inspector.
                        let layout = searchLayout == .stacked
                            ? AnyLayout(VStackLayout(spacing: 6))
                            : AnyLayout(HStackLayout(spacing: 8))
                        layout {
                            idField
                            ArenaSearchField(title: searchLayout == .compact ? "Monbooru" : "Запрос Monbooru",
                                             text: $filters.monbooruQuery)
                                .help("Запрос Monbooru")
                        }
                        .frame(maxWidth: .infinity)
                    } else {
                        idField
                    }
                    actions.labelStyle(ArenaSearchLabelStyle(compact: monbooru && searchLayout == .compact))
                }
                .onGeometryChange(for: ArenaSearchLayout.self) { ArenaSearchLayout(width: $0.size.width) } action: {
                    searchLayout = $0
                }
                #else
                HStack(spacing: 4) {
                    idField
                    if monbooru && !compact {
                        ArenaSearchField(title: "Запрос Monbooru", text: $filters.monbooruQuery)
                    }
                    actions
                }
                if monbooru && compact {
                    ArenaSearchField(title: "Запрос Monbooru", text: $filters.monbooruQuery, shortPrompt: "Monbooru")
                }
                #endif
                if compact {
                    ScrollView(.horizontal) {
                        HStack(spacing: 10) { controls() }
                            .labelsHidden()
                    }
                    .scrollBounceBehavior(.basedOnSize, axes: .horizontal)
                    .fixedSize(horizontal: false, vertical: true)
                } else {
                    ArenaRow(spacing: 12) { controls() }
                        .labelsHidden()
                }
            }
            .padding(.horizontal, compact ? 12 : 16)
            .padding(.vertical, compact ? 6 : 10)
            Divider()
            ZStack {
                if appState.isTogglingSfw {
                    ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
                } else {
                    ArenaResults(
                        feed: ArenaFeed(path: path, query: query, limit: limit, appState: appState),
                        content: content
                    )
                    .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
                    .id(query)
                    .id(revision + refresh)
                    .id(ObjectIdentifier(appState.client))
                    .id(appState.sfwNonce)
                    .transition(.identity)
                }
            }
            .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
            .onGeometryChange(for: CGFloat.self) { $0.size.height } action: { height in
                onViewportHeightChange?(height)
            }
        }
        .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity, alignment: .top)
    }

    private var idField: some View {
        #if os(iOS)
        ArenaSearchField(title: "ID или MD5", text: $filters.searchQuery, shortPrompt: "ID / MD5")
        #else
        ArenaSearchField(title: "ID или MD5", text: $filters.searchQuery)
            .help("Поиск по ID или фрагменту MD5")
        #endif
    }

    @ViewBuilder
    private var actions: some View {
        ArenaFilterButton(filters: Binding(
            get: { filters.selection },
            set: { selection in
                filters.selection = selection
                selection.save(for: filters.tab, sfw: appState.sfw)
            }
        ))
        Button {
            refresh += 1
        } label: {
            Label("Обновить", systemImage: "arrow.clockwise")
                .labelStyle(.iconOnly)
                .arenaToolbarLabel()
        }
        .help("Обновить")
    }
}

private struct ArenaResults<Page: ArenaPage, Content: View>: View {
    @Environment(AppState.self) private var appState
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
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
                    .padding(horizontalSizeClass == .compact ? 12 : 16)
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

private extension View {
    func arenaToolbarLabel() -> some View {
        #if os(iOS)
        // Keep toolbar symbols inside the touch target at accessibility sizes.
        labelStyle(.iconOnly)
            .dynamicTypeSize(...DynamicTypeSize.accessibility1)
            .frame(width: 44, height: 44)
            .contentShape(Rectangle())
        #else
        arenaControlLabel(bordered: true)
        #endif
    }

    func arenaControlLabel(bordered: Bool = false) -> some View {
        #if os(macOS)
        // Native bordered buttons contribute their own vertical padding.
        let size: CGFloat = bordered ? 20 : 28
        #else
        let size: CGFloat = 44
        #endif
        return frame(minWidth: size, minHeight: size).contentShape(Rectangle())
    }
}

// MARK: - Leaderboard

private func arenaScoreText(_ value: Double) -> String {
    value.formatted(.number.sign(strategy: .always(includingZero: false)).precision(.fractionLength(2)))
}

@MainActor
private func arenaScoreBadge(_ value: Double) -> some View {
    let score = arenaScoreText(value)
    return MetricPill(score, tint: HIGScoreColor.forScore(value))
        .accessibilityLabel("Оценка Арены \(score)")
        .help("Оценка Арены")
}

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
    @ScaledMetric(relativeTo: .caption) private var minimumCardWidth: CGFloat = 156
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
            .fixedSize()
            #else
            .toggleStyle(.button)
            #endif
            .labelsVisibility(.visible)
        } content: { (page: LeaderboardPage, _) in
            let width = min(320, minimumCardWidth)
            LazyVGrid(columns: [GridItem(.adaptive(minimum: width), spacing: 10, alignment: .top)], spacing: 10) {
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

    private func groupBadge(_ count: Int) -> some View {
        MetricPill("×\(count)", tint: .accentColor)
    }

    var body: some View {
        let selected = appState.inspectedImage?.identity == InspectedImage(arena: item).identity
        let variants = item.variant_count ?? 0
        Button {
            appState.inspect(InspectedImage(arena: item))
        } label: {
            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    if let rank = item.rank {
                        Text("#\(rank)")
                            .font(.subheadline.weight(.semibold))
                            .accessibilityLabel("Место \(rank)")
                    }
                    Spacer(minLength: 0)
                    Text("ID \(item.image_id)").foregroundStyle(HIGColor.detailText)
                    if variants > 1 {
                        // Reserve the actual badge width as its count or text size grows.
                        groupBadge(variants).fixedSize().frame(height: 0).hidden().accessibilityHidden(true)
                    }
                }
                RemoteImageView(path: item.preview_url, maxPixelSize: 320, contentMode: .fit)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .aspectRatio(1, contentMode: .fit)
                    .frame(maxWidth: .infinity, maxHeight: 340)
                ArenaRow(spacing: 6) {
                    arenaScoreBadge(item.score)
                    Text("\(Int(item.elo.rounded())) Elo").font(.footnote.weight(.medium))
                }
                ArenaRow(spacing: 5) {
                    if let score = item.model_score {
                        let prediction = arenaScoreText(score)
                        Text("Модель\u{00a0}\(prediction)")
                            .help("Прогноз модели")
                            .accessibilityLabel("Прогноз модели \(prediction)")
                    }
                    Text("Матчей \(item.matches)")
                }
                .foregroundStyle(HIGColor.detailText)
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) {
                        Text("Побед \(item.wins)")
                        Text("Поражений \(item.losses)")
                        Text("Ничьих \(item.draws)")
                    }
                    .fixedSize(horizontal: true, vertical: false)
                    ArenaRow(spacing: 8) {
                        Text("Поб.\u{00a0}\(item.wins)")
                        Text("Пор.\u{00a0}\(item.losses)")
                        Text("Нич.\u{00a0}\(item.draws)")
                    }
                }
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Побед \(item.wins), поражений \(item.losses), ничьих \(item.draws)")
                Text("\(item.gallery) · \(label)").foregroundStyle(HIGColor.detailText)
            }
            .font(.caption.monospacedDigit())
            .multilineTextAlignment(.leading)
            .padding(9)
            .frame(maxWidth: .infinity, alignment: .leading)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityHint("Открыть в инспекторе")
        .accessibilityAddTraits(selected ? .isSelected : [])
        .higContentCard(selected: selected)
        .overlay(alignment: .topTrailing) {
            if variants > 1 {
                Button {
                    appState.openConfirmedVariantGroup(query: item.md5)
                } label: {
                    groupBadge(variants)
                        .padding(.top, 9)
                        .padding(.trailing, 9)
                        .frame(minWidth: 44, minHeight: 44, alignment: .topTrailing)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .help("Открыть группу вариантов")
                .accessibilityLabel("Открыть группу вариантов, всего \(variants)")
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
            ArenaRow(spacing: 10) {
                Text("Цепей \(summary.total_chains)").fontWeight(.semibold)
                Text("Узлов \(summary.total_nodes)")
                Text("Матчей \(summary.total_matches)")
                Text("Макс. длина \(summary.largest_size)")
                Text("Отдельных пар \(summary.isolated_pairs)")
            }
            .font(.footnote.monospacedDigit())
            .foregroundStyle(HIGColor.detailText)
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
    @Environment(\.dynamicTypeSize) private var textSize
    @ScaledMetric(relativeTo: .caption) private var tileWidth: CGFloat = 110
    let chain: ChainPreview
    let rating: String
    @ViewState private var expanded = false
    @ViewState private var graph: ChainDetail?
    @ViewState private var error: String?
    @ViewState private var retry = 0

    #if os(macOS)
    private let contentSpacing: CGFloat = 6
    #else
    private let contentSpacing: CGFloat = 10
    #endif

    var body: some View {
        let preferredWidth = tileWidth + 10
        VStack(alignment: .leading, spacing: contentSpacing) {
            Button {
                withAnimation(reduceMotion ? nil : HIGMotion.snappy) { expanded.toggle() }
            } label: {
                HStack(spacing: 8) {
                    Text("Цепь №\(chain.rank)").font(.headline)
                    Spacer(minLength: 0)
                    if !textSize.isAccessibilitySize {
                        Text(expanded ? "Скрыть граф" : "Граф")
                            .font(.subheadline.weight(.medium))
                            .foregroundStyle(HIGColor.detailText)
                    }
                    Image(systemName: expanded ? "chevron.up" : "chevron.down")
                        .font(.footnote.weight(.semibold))
                        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
                        .foregroundStyle(Color.accentColor)
                }
                .arenaControlLabel()
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Цепь №\(chain.rank)")
            .accessibilityValue(expanded ? "Раскрыта" : "Свёрнута")
            .accessibilityHint(expanded ? "Скрыть граф" : "Показать граф")

            ArenaRow(spacing: 10) {
                Text("Узлов \(chain.size)")
                Text("Матчей \(chain.matches_count)")
                if chain.cycles > 0 {
                    HStack(spacing: 4) {
                        Image(systemName: "exclamationmark.triangle.fill")
                            .foregroundStyle(.orange)
                            .accessibilityHidden(true)
                        MetricPill("Циклов \(chain.cycles)", tint: .orange)
                    }
                    .accessibilityElement(children: .combine)
                    .help("В графе боёв обнаружены циклы")
                } else {
                    Text("Циклов 0")
                }
                Text("\(Int(chain.min_elo.rounded()))–\(Int(chain.max_elo.rounded())) Elo")
            }
            .font(.caption.monospacedDigit())
            .foregroundStyle(HIGColor.detailText)

            #if os(iOS)
            if expanded {
                graphView
                Divider()
            }
            #endif
            ScrollView(.horizontal) {
                LazyHStack(spacing: 8) {
                    ForEach(chain.preview_items) { item in
                        thumbnail(item)
                            .containerRelativeFrame(.horizontal) { width, _ in
                                let count = max(1, ((width + 8) / (preferredWidth + 8)).rounded())
                                return max(0, (width + 8) / count - 8)
                            }
                    }
                    if chain.size > chain.preview_items.count {
                        MetricPill("+\(chain.size - chain.preview_items.count)")
                    }
                }
                .padding(.bottom, 4)
            }
            #if os(macOS)
            if expanded {
                Divider()
                graphView
            }
            #endif
        }
        .padding(12)
        .higContentCard()
    }

    private func thumbnail(_ item: ArenaItemDTO) -> some View {
        let match = chain.matched_md5s.contains(item.md5)
        return Button {
            appState.inspect(InspectedImage(arena: item))
        } label: {
            VStack(spacing: 4) {
                RemoteImageView(path: item.preview_url, maxPixelSize: 240)
                    .frame(maxWidth: .infinity)
                    .frame(height: tileWidth)
                HStack(spacing: 3) {
                    if match { Image(systemName: "magnifyingglass").foregroundStyle(Color.accentColor) }
                    Text("ID \(item.image_id)").fontWeight(.medium)
                }
                Text("\(Int(item.elo.rounded())) Elo").foregroundStyle(HIGColor.detailText)
                arenaScoreBadge(item.score)
            }
            .frame(maxWidth: .infinity)
            .font(.caption.monospacedDigit())
            .padding(5)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .higContentCard(selected: match, cornerRadius: 9)
        .accessibilityHint(match ? "Найдено по запросу. Открыть в инспекторе" : "Открыть в инспекторе")
        .help("Открыть #\(item.image_id) в инспекторе")
    }

    private var graphView: some View {
        VStack {
            if let graph {
                ScaledChainGraph(detail: graph)
            } else if let error {
                Text(error).foregroundStyle(HIGColor.detailText)
                Button("Повторить") { retry += 1 }
            } else {
                ProgressView("Загрузка графа…").frame(maxWidth: .infinity)
            }
        }
        .task(id: retry) { await loadDetail() }
        .transition(reduceMotion ? .identity : .opacity)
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
            graph = detail
        } catch {
            guard !Task.isCancelled, nonce == appState.sfwNonce else { return }
            self.error = error.localizedDescription
        }
    }
}

// Keep the expensive link layout independent of scrolling and selection changes.
private struct ScaledChainGraph: View {
    @ScaledMetric(relativeTo: .caption) private var scale: CGFloat = 1
    @ViewState private var sizing = ChainGraphLayout.Sizing(width: 0, scale: 1)
    let detail: ChainDetail

    var body: some View {
        let scale = self.scale
        return ChainGraph(layout: ChainGraphLayout(detail, scale: scale, sizing: sizing))
            .frame(maxWidth: .infinity)
            .onGeometryChange(for: ChainGraphLayout.Sizing.self) { geometry in
                ChainGraphLayout.Sizing(width: geometry.size.width, scale: scale)
            } action: { sizing = $0 }
    }
}

// The server ranks nodes by descending Elo. Consecutive ranks fill a column from top to bottom.
private struct ChainGraphLayout {
    let chipWidth: CGFloat
    let chipHeight: CGFloat
    let rowGap: CGFloat
    let sizing: Sizing

    struct Sizing: Equatable, Sendable {
        let capacity: Int
        let columnGap: CGFloat
        let inset: CGFloat

        init(width: CGFloat, scale: CGFloat) {
            let width = width.isFinite ? max(0, width) : 0
            let chip = max(92, 96 * scale)
            // Widen the gutters when every column still fits.
            let gap: CGFloat = 38
            let margin: CGFloat = 21
            capacity = max(1, Int((width - 2 * margin + gap) / (chip + gap)))
            let wideGap: CGFloat = 64
            let roomy = capacity > 1 && width >= CGFloat(capacity) * (chip + wideGap)
            columnGap = roomy ? wideGap : gap
            inset = roomy ? wideGap / 2 : margin
        }
    }

    struct Link {
        let edge: ChainDetail.Edge
        let start, end, control1, control2: CGPoint
        let crossing: (entry: CGPoint, exit: CGPoint)?
        let horizontalExtent: ClosedRange<CGFloat>
        let upset: Bool

        // Every route enters the chip horizontally so the arrow stays legible.
        func trace(curve: (CGPoint, CGPoint, CGPoint) -> Void, line: (CGPoint) -> Void) {
            if start.x == end.x {
                // Round just the corners. A single tall curve would drift into
                // the neighboring vertical lanes along most of its length.
                let turn: CGFloat = end.y > start.y ? 12 : -12
                curve(CGPoint(x: control1.x, y: start.y + turn), control1, control1)
                line(CGPoint(x: control2.x, y: end.y - turn))
                curve(end, control2, control2)
                return
            }
            guard let (entry, exit) = crossing else {
                curve(end, control1, control2)
                return
            }
            let intoLane = CGPoint(x: entry.x - (control1.x - start.x), y: entry.y)
            let outOfLane = CGPoint(x: exit.x - (control2.x - end.x), y: exit.y)
            curve(entry, control1, intoLane)
            line(exit)
            curve(end, outOfLane, control2)
        }

        func incident(to md5: String) -> Bool {
            edge.left_md5 == md5 || edge.right_md5 == md5
        }
    }

    let columns: [[ArenaItemDTO]]
    let height: CGFloat
    let links: [Link]

    var width: CGFloat {
        CGFloat(columns.count) * chipWidth + CGFloat(max(0, columns.count - 1)) * sizing.columnGap
            + 2 * sizing.inset
    }

    private struct Crossing {
        let index: Int
        let first, last: Int
        let preferredY: CGFloat
    }

    // Columns are filled top-to-bottom. Only the last can have a different
    // row alignment, so every intermediate column has the same free lanes.
    private static func assignLanes(_ crossings: [Crossing], rows: Int, chipHeight: CGFloat,
                                    gap: CGFloat, margin: CGFloat) -> [Int: CGFloat] {
        guard !crossings.isEmpty else { return [:] }
        struct Lane {
            let y: CGFloat
            let offset: CGFloat
            var occupiedUntil = 0
        }
        var lanes: [Lane] = []
        for row in 0...rows {
            let outside = row == 0 || row == rows
            let halfGap = (outside ? margin : gap) / 2
            let bottom = margin + CGFloat(row) * (chipHeight + gap)
            let center = row == rows ? bottom - gap + halfGap : bottom - halfGap
            let spacing = min(7, halfGap - 5)
            for offset in [0, -spacing, spacing] {
                lanes.append(Lane(y: center + offset, offset: abs(offset)))
            }
        }

        // Sweep from left to right, reusing a lane once its previous edge ends.
        // Prefer the nearest empty gap over following another edge on top of it.
        var result: [Int: CGFloat] = [:]
        for crossing in crossings.sorted(by: {
            if $0.first != $1.first { return $0.first < $1.first }
            if $0.preferredY != $1.preferredY { return $0.preferredY < $1.preferredY }
            return $0.index < $1.index
        }) {
            var best = 0
            var cost = CGFloat.infinity
            for (index, lane) in lanes.enumerated() {
                let occupied = lane.occupiedUntil > crossing.first
                let distance = abs(lane.y - crossing.preferredY) + 1.25 * lane.offset
                let score = distance + (occupied ? chipHeight + gap : 0)
                if score < cost {
                    best = index
                    cost = score
                }
            }
            lanes[best].occupiedUntil = max(lanes[best].occupiedUntil, crossing.last)
            result[crossing.index] = lanes[best].y
        }
        return result
    }

    init(_ detail: ChainDetail, scale: CGFloat, sizing: Sizing) {
        self.sizing = sizing
        let capacity = sizing.capacity
        let nodes = detail.nodes
        // A branched chain needs an inner gutter even on a very wide display.
        let branched = nodes.count > 2 && nodes.contains { $0.matches > 2 }
        let rows = min(5, max(branched ? 2 : 1, (nodes.count + capacity - 1) / capacity))
        #if os(macOS)
        // Keep three rows visible below the thumbnails in narrow inspector layouts.
        let compact = capacity <= 3 && rows >= 3
        #else
        let compact = false
        #endif
        let chipWidth = max(92, 96 * scale)
        let chipHeight = compact ? max(36, 36 * scale) : max(44, 46 * scale)
        let rowGap: CGFloat = compact ? 20 : 32
        self.chipWidth = chipWidth
        self.chipHeight = chipHeight
        self.rowGap = rowGap
        columns = stride(from: 0, to: nodes.count, by: rows).map { start in
            Array(nodes[start..<min(nodes.count, start + rows)])
        }
        let verticalMargin: CGFloat = columns.count > 2 ? 26 : 8
        height = CGFloat(rows) * (chipHeight + rowGap) - rowGap + verticalMargin * 2
        var centers: [String: CGPoint] = [:]
        var ratings: [String: Double] = [:]
        var indexByID: [String: Int] = [:]
        for (index, column) in columns.enumerated() {
            let x = sizing.inset + chipWidth / 2 + CGFloat(index) * (chipWidth + sizing.columnGap)
            for (row, node) in column.enumerated() {
                let delta = CGFloat(row) - CGFloat(column.count - 1) / 2
                centers[node.md5] = CGPoint(x: x, y: height / 2 + delta * (chipHeight + rowGap))
                ratings[node.md5] = node.elo
                indexByID[node.md5] = index
            }
        }
        // Give every match its own contact point on the edge of a chip.
        // Match order breaks ties so repeated games stay in parallel lanes.
        struct Side: Hashable {
            let md5: String
            let right: Bool
        }
        struct Contact {
            let slot: Int
            let opponent: CGPoint
        }
        var contacts: [Side: [Contact]] = [:]
        var loops: [Int: [(index: Int, span: CGFloat)]] = [:]
        var crossings: [Crossing] = []
        for (index, edge) in detail.edges.enumerated() {
            guard let left = centers[edge.left_md5], let right = centers[edge.right_md5],
                  let first = indexByID[edge.left_md5], let last = indexByID[edge.right_md5] else { continue }
            if first == last {
                loops[first, default: []].append((index, abs(left.y - right.y).rounded()))
            } else if abs(first - last) > 1 {
                // Bias diagonals toward their far end in the left-to-right sweep.
                let farY = first < last ? right.y : left.y
                crossings.append(Crossing(index: index, first: min(first, last), last: max(first, last),
                                          preferredY: (left.y + right.y + farY) / 3))
            }
            let loopRight = first == last && first != 0
            let a = Side(md5: edge.left_md5, right: left.x < right.x || loopRight)
            let b = Side(md5: edge.right_md5, right: left.x > right.x || loopRight)
            contacts[a, default: []].append(Contact(slot: 2 * index, opponent: right))
            contacts[b, default: []].append(Contact(slot: 2 * index + 1, opponent: left))
        }

        // Nest shorter loops inside longer ones. Leave room for the 7pt
        // arrowheads on the inside and the highlighted stroke on the outside.
        var depths: [Int: CGFloat] = [:]
        let nearest: CGFloat = 9
        let farthest = sizing.inset - 2
        for group in loops.values {
            let intervals = CGFloat(group.count - 1)
            let step = min(6, (farthest - nearest) / max(1, intervals))
            let inner = (nearest + farthest - intervals * step) / 2
            for (lane, loop) in group.sorted(by: { $0.span < $1.span }).enumerated() {
                depths[loop.index] = inner + CGFloat(lane) * step
            }
        }
        let lanes = Self.assignLanes(crossings, rows: rows, chipHeight: chipHeight, gap: rowGap, margin: verticalMargin)
        var anchors = Array(repeating: CGPoint(x: 0, y: 0), count: 2 * detail.edges.count)
        for (side, group) in contacts {
            guard let center = centers[side.md5] else { continue }
            let x = center.x + (side.right ? chipWidth : -chipWidth) / 2
            let step = min(14 * max(1, scale), (chipHeight - 14) / CGFloat(max(1, group.count - 1)))
            // Order ports by the approaching lane to avoid crossing at the tip.
            func approach(_ contact: Contact) -> CGFloat {
                let index = contact.slot / 2
                if let depth = depths[index] {
                    let offset = sizing.inset - depth
                    return center.y + (contact.opponent.y < center.y ? -offset : offset)
                }
                return lanes[index] ?? contact.opponent.y
            }
            let sorted = group.sorted {
                let a = approach($0), b = approach($1)
                if a != b { return a < b }
                if $0.opponent.x != $1.opponent.x { return $0.opponent.x < $1.opponent.x }
                return $0.slot < $1.slot
            }
            for (position, contact) in sorted.enumerated() {
                let offset = CGFloat(position) - CGFloat(sorted.count - 1) / 2
                anchors[contact.slot] = CGPoint(x: x, y: center.y + step * offset)
            }
        }

        var paths: [Link] = []
        paths.reserveCapacity(detail.edges.count)
        for (index, edge) in detail.edges.enumerated() {
            let reverse = edge.outcome == .right
            let source = reverse ? edge.right_md5 : edge.left_md5
            let target = reverse ? edge.left_md5 : edge.right_md5
            guard let from = centers[source], let to = centers[target] else { continue }
            let leftElo = edge.left_elo_before ?? ratings[edge.left_md5] ?? 0
            let rightElo = edge.right_elo_before ?? ratings[edge.right_md5] ?? 0
            let upset = edge.outcome == .left ? leftElo < rightElo : edge.outcome == .right && rightElo < leftElo
            let start = anchors[2 * index + (reverse ? 1 : 0)]
            let end = anchors[2 * index + (reverse ? 0 : 1)]
            let direction: CGFloat = start.x > from.x ? 1 : -1
            let side: CGFloat = end.x > to.x ? 1 : -1
            let bend: CGFloat
            var crossing: (entry: CGPoint, exit: CGPoint)?
            if let depth = depths[index] {
                bend = depth
            } else if let y = lanes[index] {
                let turn = sizing.columnGap - 6
                bend = turn * 0.6
                crossing = (CGPoint(x: start.x + direction * turn, y: y),
                            CGPoint(x: end.x + side * turn, y: y))
            } else {
                bend = sizing.columnGap * 0.4
            }
            let control1 = CGPoint(x: start.x + direction * bend, y: start.y)
            let control2 = CGPoint(x: end.x + side * bend, y: end.y)
            let minX = min(start.x, end.x, control1.x, control2.x) - 9
            let maxX = max(start.x, end.x, control1.x, control2.x) + 9
            paths.append(Link(edge: edge, start: start, end: end,
                              control1: control1, control2: control2, crossing: crossing,
                              horizontalExtent: minX...maxX, upset: upset))
        }
        links = paths
    }
}

private struct ChainGraph: View {
    @Environment(AppState.self) private var appState
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let layout: ChainGraphLayout
    @ViewState private var selected: InspectedImage.Identity?
    @ViewState private var scrollX: CGFloat = 0

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            VStack(alignment: .leading, spacing: 4) {
                ChainStroke.win.key("От победителя к проигравшему")
                ArenaRow(spacing: 10) {
                    ChainStroke.upset.key("Победа аутсайдера")
                    ChainStroke.draw.key("Ничья")
                }
            }
            .font(.caption)
            ScrollView(.horizontal) {
                LazyHStack(spacing: layout.sizing.columnGap) {
                    ForEach(layout.columns.indices, id: \.self) { index in
                        VStack(spacing: layout.rowGap) {
                            ForEach(layout.columns[index]) { node in
                                chip(node)
                            }
                        }
                        .frame(height: layout.height)
                    }
                }
                .padding(.horizontal, layout.sizing.inset)
            }
            .frame(maxWidth: layout.width)
            .frame(height: layout.height)
            .scrollContentBackground(.hidden)
            .onScrollGeometryChange(for: CGFloat.self) { $0.contentOffset.x } action: { _, x in scrollX = x }
            // Keep the backing canvas viewport-sized even for chains with thousands of nodes.
            .background {
                let selection = selected
                Canvas { context, size in
                    let viewport = scrollX...(scrollX + size.width)
                    context.translateBy(x: -scrollX, y: 0)
                    for link in layout.links where link.horizontalExtent.overlaps(viewport) {
                        if let selection, link.incident(to: selection.md5) { continue }
                        draw(link, active: false, dimmed: selection != nil, in: &context)
                    }
                    // Draw selected matches last, keeping their arrows above crossing paths.
                    if let selection {
                        for link in layout.links where link.horizontalExtent.overlaps(viewport)
                            && link.incident(to: selection.md5) {
                            draw(link, active: true, dimmed: false, in: &context)
                        }
                    }
                }
                .allowsHitTesting(false)
                .accessibilityHidden(true)
            }
            .frame(maxWidth: .infinity)
            if let selected {
                ArenaRow(spacing: 12) {
                    let count = layout.links.count { $0.incident(to: selected.md5) }
                    Text("Матчей \(count)").monospacedDigit().contentTransition(.numericText())
                    Button("Снять выделение") {
                        self.selected = nil
                        if appState.inspectedImage?.identity == selected { appState.clearInspector() }
                    }
                    .buttonStyle(.borderless)
                    .arenaControlLabel()
                }
                .font(.subheadline)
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
                Text("ID \(node.image_id)").font(.caption.weight(.medium)).lineLimit(1)
                Text("\(Int(node.elo.rounded())) Elo").font(.caption.monospacedDigit()).foregroundStyle(HIGColor.detailText)
            }
            .frame(width: layout.chipWidth, height: layout.chipHeight)
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .higContentCard(selected: selected == item.identity, cornerRadius: 9)
        .accessibilityAddTraits(selected == item.identity ? .isSelected : [])
        .accessibilityIdentifier("arena.chain.node.\(node.image_id)")
    }

    private func draw(_ link: ChainGraphLayout.Link, active: Bool, dimmed: Bool, in context: inout GraphicsContext) {
        var path = Path()
        path.move(to: link.start)
        link.trace(curve: { path.addCurve(to: $0, control1: $1, control2: $2) }, line: { path.addLine(to: $0) })
        ChainStroke(link).render(path, tip: link.end, control: link.control2,
                                 width: active ? 2.6 : 1.4, opacity: dimmed ? 0.18 : 1,
                                 colorScheme: colorScheme, in: &context)
    }
}

// Use identical line patterns and arrowheads in the legend and the graph.
private enum ChainStroke {
    case win, upset, draw

    init(_ link: ChainGraphLayout.Link) {
        self = link.edge.outcome == .draw ? .draw : link.upset ? .upset : .win
    }

    private func color(in colorScheme: ColorScheme) -> Color {
        switch self {
        case .win: HIGColor.link(in: colorScheme)
        case .upset: .arenaHighlight
        case .draw: HIGColor.detailText
        }
    }

    private var dash: [CGFloat] {
        switch self {
        case .win: []
        case .upset: [5, 3]
        case .draw: [1, 4]
        }
    }

    func render(_ path: Path, tip: CGPoint, control: CGPoint, width: CGFloat,
                opacity: Double, colorScheme: ColorScheme, in context: inout GraphicsContext) {
        let stroke = GraphicsContext.Shading.color(color(in: colorScheme).opacity(opacity))
        context.stroke(path, with: stroke, style: StrokeStyle(lineWidth: width, lineCap: .round, dash: dash))
        guard self != .draw else { return }
        var arrow = Path()
        let angle = atan2(control.y - tip.y, control.x - tip.x)
        for offset in [-0.5, 0.5] {
            arrow.move(to: tip)
            arrow.addLine(to: CGPoint(x: tip.x + 7 * cos(angle + offset), y: tip.y + 7 * sin(angle + offset)))
        }
        context.stroke(arrow, with: stroke, style: StrokeStyle(lineWidth: width, lineCap: .round))
    }

    private struct Sample: View {
        @Environment(\.colorScheme) private var colorScheme
        let stroke: ChainStroke

        var body: some View {
            Canvas { context, size in
                let start = CGPoint(x: 1, y: size.height / 2)
                let end = CGPoint(x: size.width - 1, y: size.height / 2)
                var path = Path()
                path.move(to: start)
                path.addLine(to: end)
                stroke.render(path, tip: end, control: start, width: 1.7, opacity: 1,
                              colorScheme: colorScheme, in: &context)
            }
            .frame(width: 24, height: 12)
            .accessibilityHidden(true)
        }
    }

    @MainActor
    func key(_ title: String) -> some View {
        HStack(spacing: 4) {
            Sample(stroke: self)
            Text(title).fixedSize(horizontal: false, vertical: true)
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
    @ViewState private var previewHeight: CGFloat = 300

    public init() {}

    public var body: some View {
        ArenaBrowser(filters: $filters, path: "/api/arena/variants", limit: 12, parameters: [
            URLQueryItem(name: "view", value: view.rawValue),
            URLQueryItem(name: "min_sim", value: minSim),
            URLQueryItem(name: "sort", value: sort),
        ], monbooru: false, revision: revision, onViewportHeightChange: { height in
            #if os(macOS)
            // Leave room for the summary and actions under the first pair inside the scroll area.
            previewHeight = min(500, max(240, height - 230))
            #else
            // Measure only the scrollable viewport below the header so landscape images fit cleanly.
            previewHeight = min(300, max(120, height - 96))
            #endif
        }) {
            Picker("Варианты", selection: Binding(
                get: { view },
                set: { selection in
                    view = selection
                    ArenaSubTab.variants.save(selection.rawValue, for: "view")
                }
            )) {
                Text("На разбор").tag(VariantView.candidates)
                Text("Группы")
                    .accessibilityLabel("Подтверждённые группы")
                    .tag(VariantView.groups)
            }
            .higSegmentedPicker()
            if view == .candidates {
                Picker("Минимальное сходство", selection: $minSim) {
                    Text("Сходство от 98%").tag("0.98")
                    Text("Сходство от 96%").tag("0.96")
                    Text("Сходство от 95%").tag("0.95")
                    Text("Сходство от 94%").tag("0.94")
                    Text("Сходство от 93%").tag("0.93")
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
            ArenaRow(spacing: 10) {
                Text("Групп \(summary.groups_count)").fontWeight(view == .groups ? .semibold : .regular)
                Text("В группах \(summary.grouped_items)")
                Text("Кандидатов \(summary.candidate_clusters)").fontWeight(view == .candidates ? .semibold : .regular)
                Text("Отклонено пар \(summary.dismissed_pairs)")
            }
            .font(.footnote.monospacedDigit())
            .foregroundStyle(HIGColor.detailText)
            .contentTransition(reduceMotion ? .identity : .numericText())
            LazyVStack(spacing: 12) {
                ForEach(page.rows) { cluster in
                    VariantCard(cluster: cluster, previewHeight: previewHeight) { action in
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
    #if os(macOS)
    // The checkbox and primary action share one row on Mac.
    @ScaledMetric(relativeTo: .caption) private var minimumTileWidth: CGFloat = 176
    #else
    @ScaledMetric(relativeTo: .caption) private var minimumTileWidth: CGFloat = 146
    #endif
    @ViewState private var availableWidth: CGFloat = 328
    let cluster: VariantCluster
    let previewHeight: CGFloat
    let save: (VariantAction) -> Void
    @ViewState private var selection = VariantSelection()
    @ViewState private var removalTarget: ArenaItemDTO?
    @ViewState private var confirmingDissolution = false
    @ViewState private var confirms = 0
    @ViewState private var dismissals = 0

    // A pair should fill both halves of a wide window instead of occupying the
    // first two slots of an otherwise empty adaptive grid.
    private var columnCount: Int {
        let minimum = availableWidth < 400 ? minimumTileWidth : max(184, minimumTileWidth)
        let capacity = Int((availableWidth + 10) / (minimum + 10))
        return max(1, min(cluster.members.count, capacity))
    }

    private var columns: [GridItem] {
        Array(repeating: GridItem(.flexible(), spacing: 10, alignment: .top), count: columnCount)
    }

    private var tileWidth: CGFloat {
        (availableWidth + 10) / CGFloat(columnCount) - 10
    }

    private var narrowTile: Bool {
        tileWidth < 240
    }

    private func similarity(_ minimum: Double, _ maximum: Double) -> String {
        let low = (minimum * 100).formatted(.number.precision(.fractionLength(1)))
        let high = (maximum * 100).formatted(.number.precision(.fractionLength(1)))
        return low == high ? "Сходство \(low)%" : "Сходство \(low)–\(high)%"
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ArenaRow(spacing: 10) {
                switch cluster.kind {
                case let .candidate(_, minimum, maximum):
                    Text(similarity(minimum, maximum))
                        .font(.subheadline.weight(.semibold))
                        .help("Косинусное сходство")
                case .group:
                    Label("Подтверждена", systemImage: "checkmark.circle")
                        .font(.subheadline.weight(.semibold))
                }
                if horizontalSizeClass == .compact {
                    Label("\(cluster.members.count)", systemImage: "photo.on.rectangle")
                        .accessibilityLabel("Изображений \(cluster.members.count)")
                } else {
                    Text("Изображений \(cluster.members.count)")
                }
                Text("ΔElo \(Int(cluster.span_elo.rounded()))")
                    .accessibilityLabel("Разница Elo \(Int(cluster.span_elo.rounded()))")
                Text("Матчей \(cluster.total_matches)")
            }
            .font(.footnote.monospacedDigit())
            LazyVGrid(columns: columns, spacing: 10) {
                ForEach(cluster.members) { member in
                    tile(member)
                }
            }
            .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { availableWidth = $0 }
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
        return VariantTile(member: member, isPrimary: isPrimary, included: !selection.excluded.contains(md5),
                           previewHeight: previewHeight) {
            switch cluster.kind {
            case .candidate:
                ViewThatFits(in: .horizontal) {
                    if !narrowTile {
                        HStack(spacing: 6) {
                            includeToggle(member, stacked: false).fixedSize()
                            Spacer(minLength: 0)
                            star(member, selected: isPrimary, compact: false, stackedLabel: false, fillWidth: false) {
                                selectPrimary(md5)
                            }.fixedSize()
                        }
                    }
                    HStack(spacing: 4) {
                        includeToggle(member, stacked: false).fixedSize()
                        Spacer(minLength: 0)
                        star(member, selected: isPrimary, compact: true, stackedLabel: false, fillWidth: false) {
                            selectPrimary(md5)
                        }.fixedSize()
                    }
                    #if os(iOS)
                    HStack(spacing: 4) {
                        includeToggle(member, stacked: true).fixedSize()
                        Spacer(minLength: 0)
                        star(member, selected: isPrimary, compact: true, stackedLabel: true, fillWidth: false) {
                            selectPrimary(md5)
                        }.fixedSize()
                    }
                    #endif
                    VStack(alignment: .leading, spacing: 4) {
                        includeToggle(member, stacked: false)
                        star(member, selected: isPrimary, compact: narrowTile, stackedLabel: false, fillWidth: true) {
                            selectPrimary(md5)
                        }
                    }
                }
            case let .group(id, _):
                ViewThatFits(in: .horizontal) {
                    if !narrowTile {
                        HStack(spacing: 6) {
                            star(member, selected: isPrimary, compact: false, stackedLabel: false, fillWidth: false) {
                                save(.primary(group: id, member: md5))
                            }.fixedSize()
                            Spacer(minLength: 0)
                            Divider().frame(height: 18)
                            removeButton(member, compact: false, stackedLabel: false, fillWidth: false).fixedSize()
                        }
                    }
                    HStack(spacing: 4) {
                        star(member, selected: isPrimary, compact: true, stackedLabel: false, fillWidth: false) {
                            save(.primary(group: id, member: md5))
                        }.fixedSize()
                        Spacer(minLength: 0)
                        Divider().frame(height: 18)
                        removeButton(member, compact: true, stackedLabel: false, fillWidth: false).fixedSize()
                    }
                    #if os(iOS)
                    HStack(spacing: 4) {
                        star(member, selected: isPrimary, compact: true, stackedLabel: true, fillWidth: false) {
                            save(.primary(group: id, member: md5))
                        }.fixedSize()
                        Spacer(minLength: 0)
                        Divider().frame(height: 24)
                        removeButton(member, compact: true, stackedLabel: true, fillWidth: false).fixedSize()
                    }
                    #endif
                    VStack(alignment: .leading, spacing: 4) {
                        star(member, selected: isPrimary, compact: narrowTile, stackedLabel: false, fillWidth: true) {
                            save(.primary(group: id, member: md5))
                        }
                        removeButton(member, compact: narrowTile, stackedLabel: false, fillWidth: true)
                    }
                }
            }
        }
    }

    private func selectPrimary(_ md5: String) {
        withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
            selection.select(md5)
        }
    }

    private func includeToggle(_ member: ArenaItemDTO, stacked: Bool) -> some View {
        let md5 = member.md5
        let toggle = Toggle("Включить", isOn: Binding(
            get: { !selection.excluded.contains(md5) },
            set: { include in
                withAnimation(reduceMotion ? nil : HIGMotion.smooth) {
                    selection.setIncluded(include, md5: md5, in: cluster)
                }
            }
        ))
        #if os(macOS)
        return toggle
            .toggleStyle(.checkbox)
            .lineLimit(1)
            .arenaControlLabel()
            .accessibilityLabel("Включить изображение \(member.image_id) в группу")
            .accessibilityIdentifier("arena.variant.include.\(member.image_id)")
        #else
        let layout = stacked
            ? AnyLayout(VStackLayout(spacing: 2))
            : AnyLayout(HStackLayout(spacing: 6))
        return layout {
            toggle
                .toggleStyle(.switch)
                .labelsHidden()
                .frame(minHeight: 44)
                .accessibilityLabel("Включить изображение \(member.image_id) в группу")
                .accessibilityIdentifier("arena.variant.include.\(member.image_id)")
            Text("Включить")
                .lineLimit(1)
                .foregroundStyle(HIGColor.detailText)
                .accessibilityHidden(true)
        }
        #endif
    }

    private func removeButton(_ member: ArenaItemDTO, compact: Bool, stackedLabel: Bool,
                              fillWidth: Bool) -> some View {
        Button(role: .destructive) {
            removalTarget = member
        } label: {
            optionLabel(compact ? "Убрать" : "Убрать из группы",
                        symbol: "minus.circle", tint: HIGColor.destructiveText,
                        textStyle: HIGColor.detailText, stackedLabel: stackedLabel, fillWidth: fillWidth)
        }
        .accessibilityLabel("Убрать изображение \(member.image_id) из группы")
        .help("Убрать #\(member.image_id) из группы…")
    }

    private func optionLabel(_ title: String, symbol: String, tint: Color,
                             textStyle: Color, stackedLabel: Bool, fillWidth: Bool) -> some View {
        let layout = stackedLabel
            ? AnyLayout(VStackLayout(spacing: 3))
            : AnyLayout(HStackLayout(spacing: 4))
        return layout {
            Image(systemName: symbol)
                .font(.body)
                .dynamicTypeSize(...DynamicTypeSize.accessibility1)
                .foregroundStyle(tint)
            Text(title)
                .lineLimit(fillWidth ? 2 : 1)
                .foregroundStyle(textStyle)
                .multilineTextAlignment(stackedLabel ? .center : .leading)
        }
        #if os(iOS)
        .frame(minWidth: 44, maxWidth: fillWidth ? .infinity : nil, minHeight: 44,
               alignment: fillWidth ? .leading : .center)
        #else
        .frame(minWidth: 28, maxWidth: fillWidth ? .infinity : nil, minHeight: 28,
               alignment: fillWidth ? .leading : .center)
        #endif
        .contentShape(Rectangle())
    }

    @ViewBuilder
    private func star(_ member: ArenaItemDTO, selected: Bool, compact: Bool, stackedLabel: Bool,
                      fillWidth: Bool, action: @escaping () -> Void) -> some View {
        if selected {
            optionLabel("Главный", symbol: "star.fill", tint: .arenaHighlight,
                        textStyle: .primary, stackedLabel: stackedLabel, fillWidth: fillWidth)
                .symbolEffect(.bounce, value: !reduceMotion && selected)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel("Главный вариант \(member.image_id)")
                .accessibilityAddTraits(.isSelected)
                .accessibilityIdentifier("arena.variant.primary.\(member.image_id)")
                .help("Главный")
        } else {
            Button(action: action) {
                optionLabel(compact ? "Назначить" : "Сделать главным",
                            symbol: "star", tint: HIGColor.detailText,
                            textStyle: HIGColor.detailText, stackedLabel: stackedLabel, fillWidth: fillWidth)
            }
            .accessibilityLabel("Сделать #\(member.image_id) главным")
            .accessibilityIdentifier("arena.variant.makePrimary.\(member.image_id)")
            .help("Сделать главным")
        }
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
                    Text("Разные")
                }
                .foregroundStyle(HIGColor.detailText)
                #if os(iOS)
                .frame(minHeight: 32)
                #else
                .arenaControlLabel(bordered: true)
                #endif
            }
            .buttonStyle(.bordered)
            .accessibilityHint("Отметить все изображения как разные")
            let confirm = Button {
                guard let primary = selection.primary(in: cluster), members.count >= 2 else { return }
                confirms += 1
                save(.confirm(members: members, primary: primary, excluded: selection.excluded.sorted()))
            } label: {
                HStack(spacing: 4) {
                    Image(systemName: "checkmark").symbolEffect(.bounce, value: reduceMotion ? 0 : confirms)
                    Text("Объединить (\(members.count))").contentTransition(.numericText())
                }
                #if os(iOS)
                .frame(minHeight: 32)
                #else
                .arenaControlLabel(bordered: true)
                #endif
            }
            .buttonStyle(.borderedProminent)
            .tint(HIGColor.filledAction)
            .disabled(members.count < 2)
            ViewThatFits(in: .horizontal) {
                HStack {
                    dismiss
                    Spacer(minLength: 12)
                    confirm
                }
                VStack(spacing: 8) {
                    dismiss.frame(maxWidth: .infinity, alignment: .leading)
                    confirm.frame(maxWidth: .infinity, alignment: .trailing)
                }
            }
        case let .group(id, _):
            Button(role: .destructive) {
                confirmingDissolution = true
            } label: {
                Text("Распустить группу…")
                    .foregroundStyle(HIGColor.destructiveText)
                    #if os(macOS)
                    .arenaControlLabel(bordered: true)
                    #endif
            }
            .buttonStyle(.bordered)
            .tint(HIGColor.destructiveText)
            #if os(iOS)
            .controlSize(.large)
            #endif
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
    let previewHeight: CGFloat
    @ViewBuilder let controls: () -> Controls

    var body: some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                appState.inspect(InspectedImage(arena: member))
            } label: {
                RemoteImageView(path: member.preview_url, maxPixelSize: 320)
                    .opacity(included ? 1 : 0.42)
                    .frame(maxWidth: .infinity, maxHeight: .infinity)
                    .aspectRatio(1, contentMode: .fit)
                    .frame(maxWidth: .infinity, maxHeight: previewHeight)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.plain)
            .accessibilityLabel("Открыть #\(member.image_id) в инспекторе")
            ArenaRow(spacing: 5) {
                Text("ID \(member.image_id)").fontWeight(.medium)
                MetricPill(member.rating, tint: HIGScoreColor.forRating(member.rating), monospaced: false)
            }
            ArenaRow(spacing: 6) {
                Text("\(Int(member.elo.rounded())) Elo")
                Text("Матчей \(member.matches)")
            }
            .monospacedDigit()
            .foregroundStyle(HIGColor.detailText)
            controls()
                #if os(iOS)
                .buttonStyle(.plain)
                #else
                .buttonStyle(.borderless)
                #endif
        }
        .font(.caption)
        .padding(8)
        .frame(maxWidth: .infinity, alignment: .leading)
        .higContentCard(selected: isPrimary, cornerRadius: 9)
        .animation(reduceMotion ? nil : HIGMotion.smooth, value: included)
    }
}
