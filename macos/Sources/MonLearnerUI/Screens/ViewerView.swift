import Foundation
import MonLearnerCore
import Observation
import SwiftUI

// MARK: - Models

private enum ViewerFocus: Hashable {
    case stage, search, seed
}

private enum ViewerMode: String, CaseIterable, Sendable {
    case strip = "strip"
    case slides = "slides"

    var title: String {
        switch self {
        case .strip: "Лента"
        case .slides: "Слайды"
        }
    }

    var symbol: String {
        switch self {
        case .strip: "rectangle.split.3x1"
        case .slides: "play.rectangle"
        }
    }
}

private enum ViewerMaxRating: String, CaseIterable, Sendable {
    case general
    case sensitive
    case questionable
    case explicit

    var title: String {
        switch self {
        case .general: "general (SFW)"
        case .sensitive: "sensitive"
        case .questionable: "questionable"
        case .explicit: "explicit (все)"
        }
    }
}

private enum ViewerSort: String, CaseIterable, Sendable {
    case standard = ""
    case newest
    case filesize
    case order
    case random

    var title: String {
        switch self {
        case .standard: "По умолчанию"
        case .newest: "Новые"
        case .filesize: "Размер файла"
        case .order: "Порядок коллекции"
        case .random: "Случайно"
        }
    }
}

private enum ViewerOrder: String, CaseIterable, Sendable {
    case standard = ""
    case asc
    case desc

    var title: String {
        switch self {
        case .standard: "По умолчанию"
        case .asc: "По возрастанию"
        case .desc: "По убыванию"
        }
    }
}

private struct SearchSnapshot: Sendable {
    let query: String
    let gallery: String
    let maxRating: ViewerMaxRating
    let sort: ViewerSort
    let order: ViewerOrder
    let seed: String
    let skipVariants: Bool

    func queryItems(page: Int) -> [URLQueryItem] {
        var params = [
            URLQueryItem(name: "page", value: String(page)),
            URLQueryItem(name: "limit", value: "24"),
            URLQueryItem(name: "max_rating", value: maxRating.rawValue),
        ]
        if !query.isEmpty { params.append(URLQueryItem(name: "q", value: query)) }
        if !gallery.isEmpty { params.append(URLQueryItem(name: "gallery", value: gallery)) }
        if sort != .standard { params.append(URLQueryItem(name: "sort", value: sort.rawValue)) }
        if sort == .random {
            params.append(URLQueryItem(name: "seed", value: seed))
        } else if order != .standard {
            params.append(URLQueryItem(name: "order", value: order.rawValue))
        }
        if skipVariants { params.append(URLQueryItem(name: "skip_variants", value: "1")) }
        return params
    }
}

private struct ViewerTag: Decodable, Sendable, Equatable {
    let category: String
    let name: String
}

private struct ViewerItem: Decodable, Identifiable, Sendable, Equatable {
    let id: String
    let md5: String
    let gallery: String
    let rating: String?
    let width: Int?
    let height: Int?
    let file_type: String
    let tags: [ViewerTag]
    let preview_url: String
    let image_url: String
    let page: String

    var uniqueKey: String { "\(gallery):\(id):\(md5)" }

    var aspectRatio: CGFloat {
        if let w = width, let h = height, w > 0, h > 0 {
            return max(0.35, min(3.0, CGFloat(w) / CGFloat(h)))
        }
        return 0.78
    }

    func inspected(sfwVerified: Bool) -> InspectedImage {
        InspectedImage(
            md5: md5,
            imageID: id,
            gallery: gallery,
            previewURL: preview_url,
            originalURL: image_url,
            pageURL: page,
            rating: rating,
            sfwVerified: sfwVerified
        )
    }
}

private struct ViewerSearchResponse: Decodable, Sendable {
    let results: [ViewerItem]
    let page: Int
    let limit: Int
    let total: Int
    let has_more: Bool
    let skipped_non_photos: Int
    let skipped_variants: Int
    let variant_check_failed: Int?
    let galleries: [String]?
}

private struct ViewerTagSuggestion: Decodable, Identifiable, Sendable, Equatable {
    let name: String
    let category: String
    let color: String?

    var id: String { "\(category):\(name)" }
    var queryToken: String { category == "general" ? name : "\(category):\(name)" }
}

private struct ViewerTagResponse: Decodable, Sendable {
    let results: [ViewerTagSuggestion]
}

// MARK: - Persistence & History

private enum ViewerDefaults {
    static let mode = "monlearner.viewer.mode"
    static let query = "monlearner.viewer.query"
    static let gallery = "monlearner.viewer.gallery"
    static let maxRating = "monlearner.viewer.maxRating"
    static let sort = "monlearner.viewer.sort"
    static let order = "monlearner.viewer.order"
    static let skipVariants = "monlearner.viewer.skipVariants"
    static let interval = "monlearner.viewer.interval"
    static let autoPlay = "monlearner.viewer.autoPlay"
    static let seed = "monlearner.viewer.seed"
    static let loupeEnabled = "monlearner.viewer.loupeEnabled"
    static let history = "monlearner.viewer.history"

    static func loadHistory() -> [String] {
        Array((UserDefaults.standard.stringArray(forKey: history) ?? []).prefix(50))
    }

    static func saveQuery(_ raw: String) -> [String] {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        var list = loadHistory()
        guard !trimmed.isEmpty else { return list }
        list.removeAll { $0 == trimmed }
        list.insert(trimmed, at: 0)
        if list.count > 50 { list = Array(list.prefix(50)) }
        UserDefaults.standard.set(list, forKey: history)
        return list
    }

    static func clearHistory() {
        UserDefaults.standard.removeObject(forKey: history)
    }
}

private struct QueryTokenSplit {
    let before: String
    let token: String
    let category: String?
    let prefix: String
    let negative: Bool

    static func parse(_ query: String) -> QueryTokenSplit? {
        let trimmedEnd = query.replacingOccurrences(of: "\\s+$", with: "", options: .regularExpression)
        if query.last?.isWhitespace == true || trimmedEnd.isEmpty { return nil }
        let lastSpace = query.lastIndex(where: { $0.isWhitespace })
        let start = lastSpace.map { query.index(after: $0) } ?? query.startIndex
        let before = String(query[..<start])
        var token = String(query[start...])
        guard !token.isEmpty else { return nil }
        let negative = token.hasPrefix("-")
        if negative { token.removeFirst() }
        guard !token.isEmpty else { return nil }
        if let colon = token.firstIndex(of: ":") {
            let cat = String(token[..<colon])
            let val = String(token[token.index(after: colon)...])
            return QueryTokenSplit(before: before, token: token, category: cat.isEmpty ? nil : cat, prefix: val, negative: negative)
        }
        return QueryTokenSplit(before: before, token: token, category: nil, prefix: token, negative: negative)
    }
}

// MARK: - Root View

public struct ViewerView: View {
    @Environment(AppState.self) private var appState

    public init() {}

    public var body: some View {
        if appState.isTogglingSfw {
            ProgressView("Обновление режима SFW…")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else {
            ViewerSession(nonce: appState.sfwNonce)
                .id("\(appState.sfwNonce)|\(ObjectIdentifier(appState.client))")
        }
    }
}

@Observable @MainActor
private final class SlideSwipeState {
    var offset: CGFloat = 0
}

private struct SlideSwipeStage<Content: View>: View {
    let swipe: SlideSwipeState
    @ViewBuilder let content: () -> Content

    var body: some View {
        content()
            .offset(x: swipe.offset)
    }
}

private struct LoadedSlide {
    enum Quality { case preview, display, full }
    let key: String
    let bitmap: CGImage
    let quality: Quality
}

// MARK: - Session

private struct ViewerSession: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass

    let nonce: Int

    @ViewState private var mode: ViewerMode = ViewerMode(
        rawValue: UserDefaults.standard.string(forKey: ViewerDefaults.mode) ?? ""
    ) ?? .strip
    @ViewState private var query: String = UserDefaults.standard.string(forKey: ViewerDefaults.query) ?? ""
    @ViewState private var gallery: String = UserDefaults.standard.string(forKey: ViewerDefaults.gallery) ?? ""
    @ViewState private var maxRating: ViewerMaxRating = ViewerMaxRating(
        rawValue: UserDefaults.standard.string(forKey: ViewerDefaults.maxRating) ?? ""
    ) ?? .explicit
    @ViewState private var sort: ViewerSort = ViewerSort(
        rawValue: UserDefaults.standard.string(forKey: ViewerDefaults.sort) ?? ""
    ) ?? .standard
    @ViewState private var order: ViewerOrder = ViewerOrder(
        rawValue: UserDefaults.standard.string(forKey: ViewerDefaults.order) ?? ""
    ) ?? .standard
    @ViewState private var seed = {
        let saved = UserDefaults.standard.string(forKey: ViewerDefaults.seed) ?? ""
        return ViewerSeed.isValid(saved) ? saved : ""
    }()
    @ViewState private var skipVariants: Bool = UserDefaults.standard.bool(forKey: ViewerDefaults.skipVariants)
    @ViewState private var intervalSeconds: Double = {
        let saved = UserDefaults.standard.object(forKey: ViewerDefaults.interval) as? Double ?? 5
        return saved.isFinite ? min(30, max(1, saved)) : 5
    }()
    @ViewState private var autoPlay: Bool = UserDefaults.standard.bool(forKey: ViewerDefaults.autoPlay)
    @ViewState private var hideHUD: Bool = false
    @ViewState private var showOptions: Bool = false
    @ViewState private var confirmClearHistory = false
    @ViewState private var loupeEnabled = UserDefaults.standard.bool(forKey: ViewerDefaults.loupeEnabled)

    @ViewState private var items: [ViewerItem] = []
    @ViewState private var seenKeys: Set<String> = []
    @ViewState private var searchSnapshot: SearchSnapshot?
    @ViewState private var pausedAfterEmptyPages = false
    @ViewState private var variantCheckFailed = 0
    @ViewState private var totalMatches: Int = 0
    @ViewState private var skippedNonPhotos: Int = 0
    @ViewState private var skippedVariants: Int = 0
    @ViewState private var currentPage: Int = 0
    @ViewState private var hasMore: Bool = true
    @ViewState private var loading: Bool = false
    @ViewState private var errorText: String?
    @ViewState private var seedError: String?
    @ViewState private var galleries: [String] = []
    @ViewState private var searchGeneration: Int = 0

    @ViewState private var currentIndex: Int = 0
    @ViewState private var slideImage: LoadedSlide?
    @ViewState private var slideRetry = 0
    @ViewState private var slideFailed: Bool = false

    @ViewState private var history: [String] = ViewerDefaults.loadHistory()
    @ViewState private var tagSuggestions: [ViewerTagSuggestion] = []
    @ViewState private var showSuggestions: Bool = false
    @ViewState private var selectedSuggestion: Int?
    @ViewState private var suggestionTask: Task<Void, Never>?
    @ViewState private var pageTask: Task<Void, Never>?
    @ViewState private var slideSwipe = SlideSwipeState()

    @FocusState private var focusedField: ViewerFocus?

    private var compactWidth: Bool { horizontalSizeClass == .compact }

    private var activeItem: ViewerItem? {
        items.indices.contains(currentIndex) ? items[currentIndex] : nil
    }

    private var effectiveMaxRating: ViewerMaxRating {
        appState.sfw ? .general : maxRating
    }

    private var stageWithHUD: some View {
        ZStack {
            HIGColor.windowBackground
                .ignoresSafeArea()

            contentStage
                .frame(maxWidth: .infinity, maxHeight: .infinity)

            if !hideHUD {
                VStack(spacing: 0) {
                    HStack(alignment: .top) {
                        floatingSearchBar
                        Spacer(minLength: 0)
                    }
                    .padding(12)

                    Spacer(minLength: 0)

                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .bottom) {
                            statusPill
                            Spacer(minLength: 0)
                            if mode == .slides, !items.isEmpty { slideControlsPill }
                        }
                        VStack(alignment: compactWidth ? .center : .leading, spacing: 6) {
                            ViewThatFits(in: .horizontal) {
                                statusPill
                                ScrollView(.horizontal) { statusPill }
                                    .scrollIndicators(.hidden)
                                    .fixedSize(horizontal: false, vertical: true)
                            }
                            if mode == .slides, !items.isEmpty { slideControlsPill }
                        }
                        .frame(maxWidth: .infinity, alignment: compactWidth ? .center : .leading)
                    }
                    .padding(12)
                }
                .transition(reduceMotion ? .identity : .opacity)
            } else {
                VStack {
                    HStack {
                        Spacer()
                        Button {
                            withAnimation(reduceMotion ? nil : HIGMotion.snappy) { hideHUD = false }
                        } label: {
                            Image(systemName: "eye")
                        }
                        .higGlassButton()
                        .accessibilityLabel("Показать панель")
                        .help("Показать панель (H)")
                        .padding(12)
                    }
                    Spacer()
                }
            }
        }
        .focusable()
        .focusEffectDisabled()
        .focused($focusedField, equals: .stage)
        .onKeyPress(phases: .down, action: handleStageKey)
    }

    private func handleStageKey(_ key: KeyPress) -> KeyPress.Result {
        guard key.modifiers.isEmpty, !showOptions else { return .ignored }
        if key.key == .escape, showSuggestions {
            dismissSuggestions()
            return .handled
        }
        guard focusedField != .search, focusedField != .seed else { return .ignored }
        if key.key == .escape, hideHUD {
            hideHUD = false
            return .handled
        }
        if key.characters.lowercased() == "h" {
            withAnimation(reduceMotion ? nil : HIGMotion.snappy) { hideHUD.toggle() }
            return .handled
        }
        if key.characters.lowercased() == "i", let item = activeItem {
            inspect(item)
            return .handled
        }
        guard mode == .slides else { return .ignored }
        switch key.key {
        case .leftArrow, "a": stepSlide(-1)
        case .rightArrow, "d": stepSlide(1)
        case .space where !reduceMotion: autoPlay.toggle()
        case "l": loupeEnabled.toggle()
        default: return .ignored
        }
        return .handled
    }

    private func inspect(_ item: ViewerItem, openPanel: Bool = true) {
        guard nonce == appState.sfwNonce, !appState.isTogglingSfw else { return }
        let image = item.inspected(sfwVerified: appState.sfw)
        if openPanel || appState.inspectedImage != image {
            appState.inspect(image, openPanel: openPanel)
        }
    }

    private func syncInspector() {
        guard appState.selectedSection == .viewer, nonce == appState.sfwNonce, !appState.isTogglingSfw else { return }
        if let item = activeItem {
            inspect(item, openPanel: false)
        } else if appState.inspectedImage != nil {
            appState.clearInspector()
        }
    }

    private var stageWithPreferences: some View {
        stageWithHUD
            .onChange(of: mode) {
                UserDefaults.standard.set(mode.rawValue, forKey: ViewerDefaults.mode)
                if mode == .strip {
                    slideImage = nil
                    slideFailed = false
                    slideSwipe.offset = 0
                }
            }
            .onChange(of: activeItem, initial: true) { syncInspector() }
            .onChange(of: appState.showInspector) { syncInspector() }
            .onChange(of: appState.selectedSection) { syncInspector() }
            .onChange(of: loupeEnabled) { UserDefaults.standard.set(loupeEnabled, forKey: ViewerDefaults.loupeEnabled) }
            .onChange(of: intervalSeconds) { UserDefaults.standard.set(intervalSeconds, forKey: ViewerDefaults.interval) }
            .onChange(of: autoPlay) { UserDefaults.standard.set(autoPlay, forKey: ViewerDefaults.autoPlay) }
    }

    var body: some View {
        stageWithPreferences
            .task(id: focusedField) {
                if focusedField == .search {
                    scheduleSuggestions()
                } else {
                    // Let a suggestion button finish its click before the dropdown disappears.
                    try? await Task.sleep(for: .milliseconds(140))
                    if !Task.isCancelled { dismissSuggestions() }
                }
            }
            .onChange(of: query) {
                if focusedField == .search { scheduleSuggestions() }
            }
            .task {
                if let pending = appState.pendingViewerQuery {
                    appState.pendingViewerQuery = nil
                    query = pending
                }
                startFreshSearch()
            }
            .onChange(of: appState.pendingViewerQuery) { _, pending in
                guard let pending else { return }
                appState.pendingViewerQuery = nil
                query = pending
                startFreshSearch()
            }
            .task(id: "\(mode.rawValue)|\(autoPlay)|\(intervalSeconds)|\(scenePhase)|\(reduceMotion)|\(searchGeneration)") {
                await runAutoplay()
            }
            .onDisappear {
                pageTask?.cancel()
                suggestionTask?.cancel()
            }
    }

    private func runAutoplay() async {
        guard mode == .slides, autoPlay, !reduceMotion, scenePhase == .active else { return }
        while !Task.isCancelled {
            try? await Task.sleep(for: .milliseconds(Int(intervalSeconds * 1000)))
            guard !Task.isCancelled, mode == .slides, autoPlay, !reduceMotion, scenePhase == .active else { return }
            if !items.isEmpty, !pausedAfterEmptyPages, errorText == nil {
                stepSlide(1, wrap: true)
            }
        }
    }

    // MARK: - Content Stage

    @ViewBuilder
    private var contentStage: some View {
        if items.isEmpty && loading {
            ProgressView("Загрузка изображений…")
        } else if items.isEmpty && pausedAfterEmptyPages {
            HIGEmptyState(
                "На этих страницах нет подходящих изображений",
                symbol: "photo.on.rectangle.angled",
                message: "В результатах поиска остались непросмотренные страницы.",
                actionTitle: "Продолжить поиск",
                action: loadNextPage
            )
        } else if items.isEmpty {
            HIGEmptyState(
                errorText == nil ? "Нет изображений" : "Не удалось загрузить",
                symbol: "photo.on.rectangle.angled",
                message: errorText ?? "Попробуйте изменить запрос или параметры поиска.",
                actionTitle: errorText == nil ? "Обновить" : "Повторить",
                action: errorText == nil ? startFreshSearch : loadNextPage
            )
        } else if mode == .strip {
            stripView
        } else {
            slideView
        }
    }

    private var stripView: some View {
        GeometryReader { geo in
            let stripItems = items
            let height = max(120, geo.size.height)
            ScrollView(.horizontal) {
                LazyHStack(spacing: 4) {
                    ForEach(stripItems.indices, id: \.self) { idx in
                        let item = stripItems[idx]
                        ViewerStripTile(
                            item: item,
                            height: height,
                            selected: idx == currentIndex
                        )
                        .onTapGesture(count: 2) {
                            currentIndex = idx
                            mode = .slides
                        }
                        .onTapGesture(count: 1) {
                            currentIndex = idx
                        }
                        .contextMenu {
                            Button("Открыть в слайдах", systemImage: "play.rectangle") {
                                currentIndex = idx
                                mode = .slides
                            }
                            Button("Инспектор", systemImage: "info.circle") {
                                currentIndex = idx
                                inspect(item)
                            }
                            Button("Открыть в Monbooru", systemImage: "safari") {
                                appState.openExternalURL(item.page)
                            }
                        }
                        .onAppear {
                            prefetchAround(idx, displaySize: 1200)
                            if idx >= items.count - 5 && hasMore && !loading && !pausedAfterEmptyPages {
                                loadNextPage()
                            }
                        }
                    }
                    if loading {
                        ProgressView()
                            .frame(width: 72, height: height)
                    } else if pausedAfterEmptyPages {
                        Button("Загрузить ещё", action: loadNextPage)
                            .padding()
                    }
                }
            }
            .id(searchGeneration)
            .scrollIndicators(.visible)
        }
    }

    private var slideView: some View {
        ZStack {
            if let item = activeItem {
                if let slideImage, slideImage.key == item.uniqueKey {
                    SlideSwipeStage(swipe: slideSwipe) {
                        ZoomableImageView(
                            cgImage: slideImage.bitmap,
                            loupe100: loupeEnabled,
                            onClick: nil,
                            onSwipeChanged: { dx in
                                slideSwipe.offset = max(-180, min(180, dx * 0.65))
                            },
                            onSwipeEnded: { finalX in
                                withAnimation(reduceMotion ? nil : HIGMotion.snappy) { slideSwipe.offset = 0 }
                                if abs(finalX) >= 65 {
                                    let previousIndex = currentIndex
                                    stepSlide(finalX < 0 ? 1 : -1)
                                    if currentIndex != previousIndex { HIGHaptics.selection() }
                                }
                            }
                        )
                    }
                    .accessibilityLabel("Изображение №\(item.id)")
                } else if slideFailed {
                    HIGEmptyState(
                        "Изображение недоступно",
                        symbol: "photo.badge.exclamationmark",
                        message: "Не удалось загрузить файл №\(item.id).",
                        actionTitle: "Повторить",
                        action: { slideRetry += 1 }
                    )
                } else {
                    ProgressView()
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .task(id: "\(activeItem?.uniqueKey ?? "")|\(loupeEnabled)|\(searchGeneration)|\(slideRetry)") {
            await loadActiveSlideAsync()
        }
    }

    // MARK: - Floating Chrome

    private var floatingSearchBar: some View {
        VStack(alignment: .leading, spacing: 6) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 6) {
                    searchControls
                    Divider().frame(height: 18)
                    toolbarControls
                }
                VStack(alignment: .leading, spacing: 7) {
                    searchControls
                    toolbarControls.labelStyle(.iconOnly)
                }
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 7)
            .floatingGlassChrome(in: RoundedRectangle(cornerRadius: 12, style: .continuous))

            if showSuggestions, !tagSuggestions.isEmpty || !history.isEmpty {
                suggestionsDropdown
            }
        }
    }

    private var searchControls: some View {
        HStack(spacing: 6) {
            HStack(spacing: 5) {
                Image(systemName: "magnifyingglass")
                    .foregroundStyle(.secondary)
                    .font(.callout)
                TextField("Теги и фильтры Monbooru", text: $query)
                    .textFieldStyle(.plain)
                    .autocorrectionDisabled()
                    #if os(iOS)
                    .textInputAutocapitalization(.never)
                    .submitLabel(.search)
                    #endif
                    .focused($focusedField, equals: .search)
                    .frame(minWidth: 0, idealWidth: 260, maxWidth: 340)
                    .onKeyPress(keys: [.upArrow, .downArrow, .escape], phases: [.down, .repeat]) { key in
                        guard focusedField == .search, key.modifiers.isEmpty, !showOptions else { return .ignored }
                        if key.key == .escape {
                            guard showSuggestions else { return .ignored }
                            dismissSuggestions()
                            return .handled
                        }
                        let count = tagSuggestions.count + history.count
                        guard count > 0 else { return .ignored }
                        showSuggestions = true
                        if key.key == .downArrow {
                            selectedSuggestion = ((selectedSuggestion ?? -1) + 1) % count
                        } else {
                            selectedSuggestion = ((selectedSuggestion ?? 0) + count - 1) % count
                        }
                        return .handled
                    }
                    .onSubmit {
                        if showSuggestions, let selectedSuggestion {
                            chooseSuggestion(selectedSuggestion)
                        } else {
                            submitSearch()
                        }
                    }
                if !query.isEmpty {
                    Button {
                        query = ""
                        startFreshSearch()
                    } label: {
                        Image(systemName: "xmark.circle.fill")
                            .foregroundStyle(.secondary)
                    }
                    .buttonStyle(.plain)
                    .accessibilityLabel("Очистить запрос")
                    .help("Очистить запрос")
                }
            }
            .padding(.horizontal, 9)
            .padding(.vertical, 5)
            .background(.primary.opacity(0.06), in: RoundedRectangle(cornerRadius: 8, style: .continuous))

            Button("Найти", action: submitSearch)
                .buttonStyle(.borderedProminent)
                .controlSize(compactWidth ? .regular : .small)
        }
    }

    private var toolbarControls: some View {
        HStack(spacing: 6) {
            Picker("Режим", selection: $mode) {
                ForEach(ViewerMode.allCases, id: \.self) { m in
                    Label(m.title, systemImage: m.symbol).tag(m)
                }
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .fixedSize(horizontal: !compactWidth, vertical: true)

            Button {
                dismissSuggestions()
                showOptions.toggle()
            } label: {
                Label("Опции", systemImage: "slider.horizontal.3")
                    .frame(minWidth: compactWidth ? 44 : nil, minHeight: compactWidth ? 44 : nil)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.borderless)
            .controlSize(.small)
            .accessibilityLabel("Параметры просмотра")
            .popover(isPresented: $showOptions, arrowEdge: .bottom) {
                optionsPopover
            }

            Button {
                focusedField = .stage
                withAnimation(reduceMotion ? nil : HIGMotion.snappy) { hideHUD = true }
            } label: {
                Image(systemName: "eye.slash")
                    .frame(width: compactWidth ? 44 : nil, height: compactWidth ? 44 : nil)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.borderless)
            .controlSize(.small)
            .accessibilityLabel("Скрыть интерфейс")
            .help("Скрыть интерфейс (H)")
        }
    }

    private var suggestionsDropdown: some View {
        let tags = tagSuggestions
        let saved = history
        return ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 2) {
                    ForEach(0..<(tags.count + saved.count), id: \.self) { index in
                        if index == tags.count && !tags.isEmpty {
                            Divider().padding(.vertical, 3)
                        }
                        Button {
                            chooseSuggestion(index)
                        } label: {
                            HStack(spacing: 8) {
                                if index < tags.count {
                                    let tag = tags[index]
                                    Text(tag.category)
                                        .font(.caption2.weight(.medium))
                                        .padding(.horizontal, 6)
                                        .padding(.vertical, 2)
                                        .background(categoryColor(tag.category).opacity(0.16), in: Capsule())
                                        .foregroundStyle(.primary)
                                    Text(tag.name)
                                } else {
                                    Image(systemName: "clock")
                                        .font(.caption)
                                        .foregroundStyle(.secondary)
                                    Text(saved[index - tags.count])
                                }
                                Spacer(minLength: 0)
                            }
                            .lineLimit(1)
                            .padding(.horizontal, 8)
                            .padding(.vertical, 5)
                            .contentShape(Rectangle())
                        }
                        .buttonStyle(.plain)
                        .background(Color.accentColor.opacity(selectedSuggestion == index ? 0.18 : 0),
                                    in: RoundedRectangle(cornerRadius: 6))
                        .accessibilityAddTraits(selectedSuggestion == index ? .isSelected : [])
                        .id(index)
                    }
                }
                .padding(6)
            }
            .onChange(of: selectedSuggestion) { _, selected in
                if let selected { proxy.scrollTo(selected) }
            }
        }
        .frame(maxWidth: compactWidth ? 340 : 380, maxHeight: 280)
        .higContentCard(cornerRadius: 12)
        .shadow(color: .black.opacity(0.18), radius: 14, y: 6)
    }

    private var optionsPopover: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Параметры просмотра")
                .font(.headline)

            Grid(alignment: .leading, horizontalSpacing: 10, verticalSpacing: 8) {
                GridRow {
                    Text("Галерея").foregroundStyle(.secondary)
                    Picker("Галерея", selection: $gallery) {
                        Text("Активная").tag("")
                        ForEach(availableGalleries, id: \.self) { g in
                            Text(g).tag(g)
                        }
                    }
                    .labelsHidden()
                    .onChange(of: gallery) { startFreshSearch() }
                }
                GridRow {
                    Text("Потолок рейтинга").foregroundStyle(.secondary)
                    Picker("Потолок рейтинга", selection: appState.sfw ? .constant(.general) : $maxRating) {
                        ForEach(ViewerMaxRating.allCases, id: \.self) { r in
                            Text(r.title).tag(r)
                        }
                    }
                    .labelsHidden()
                    .disabled(appState.sfw)
                    .onChange(of: maxRating) { startFreshSearch() }
                }
                GridRow {
                    Text("Сортировка").foregroundStyle(.secondary)
                    Picker("Сортировка", selection: $sort) {
                        ForEach(ViewerSort.allCases, id: \.self) { s in
                            Text(s.title).tag(s)
                        }
                    }
                    .labelsHidden()
                    .onChange(of: sort) { startFreshSearch() }
                }
                GridRow {
                    Text("Порядок").foregroundStyle(.secondary)
                    Picker("Порядок", selection: $order) {
                        ForEach(ViewerOrder.allCases, id: \.self) { o in
                            Text(o.title).tag(o)
                        }
                    }
                    .labelsHidden()
                    .disabled(sort == .random)
                    .onChange(of: order) { startFreshSearch() }
                }
                if sort == .random {
                    GridRow {
                        Text("Seed").foregroundStyle(.secondary)
                        HStack(spacing: 4) {
                            TextField("Случайный", text: $seed)
                                .textFieldStyle(.roundedBorder)
                                .focused($focusedField, equals: .seed)
                                .onChange(of: seed) { seedError = nil }
                                .onSubmit { startFreshSearch() }
                            Button {
                                seed = ViewerSeed.generate()
                                startFreshSearch()
                            } label: {
                                Image(systemName: "dice")
                            }
                            .accessibilityLabel("Создать случайное начальное значение")
                            .help("Новый seed")
                        }
                    }
                }
                GridRow {
                    Text("Интервал, сек").foregroundStyle(.secondary)
                    HStack(spacing: 6) {
                        Slider(value: $intervalSeconds, in: 1...30, step: 0.5)
                            .frame(width: 110)
                        Text(String(format: "%.1fс", intervalSeconds))
                            .monospacedDigit()
                            .frame(width: 38, alignment: .trailing)
                    }
                }
            }
            .controlSize(.small)

            Toggle("Пропускать варианты (derivatives)", isOn: $skipVariants)
                .onChange(of: skipVariants) { startFreshSearch() }

            Divider()

            Button("Очистить историю", role: .destructive) {
                confirmClearHistory = true
            }
            .controlSize(.small)
            .disabled(history.isEmpty)
            .confirmationDialog("Очистить историю поиска?", isPresented: $confirmClearHistory, titleVisibility: .visible) {
                Button("Очистить историю", role: .destructive) {
                    ViewerDefaults.clearHistory()
                    history = []
                    selectedSuggestion = nil
                }
                Button("Отмена", role: .cancel) {}
            } message: {
                Text("Все сохранённые запросы будут удалены. Это действие нельзя отменить.")
            }

            Divider()

            Button("Применить") {
                showOptions = false
                startFreshSearch()
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.small)
            .frame(maxWidth: .infinity, alignment: .trailing)
        }
        .padding(14)
        .frame(width: 310)
    }

    private var statusPill: some View {
        HStack(spacing: 8) {
            if loading {
                ProgressView().controlSize(.mini)
            }
            if let seedError {
                Text(seedError)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            } else if let errorText {
                Text(errorText)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
                Button("Повторить") { loadNextPage() }
                    .buttonStyle(.borderless)
            } else if totalMatches > 0 {
                if mode == .slides {
                    Text("\(min(currentIndex + 1, items.count)) / \(items.count) · всего \(totalMatches)")
                        .monospacedDigit()
                } else {
                    Text("\(items.count) показано · всего \(totalMatches)")
                        .monospacedDigit()
                }
                if skippedVariants > 0 {
                    Text("−\(skippedVariants) вар.")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
                if skippedNonPhotos > 0 {
                    Text("−\(skippedNonPhotos) не фото")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                }
                if variantCheckFailed > 0 {
                    Text("−\(variantCheckFailed) без проверки")
                        .monospacedDigit()
                        .foregroundStyle(.secondary)
                        .help("Не удалось проверить связи этих изображений. Они пропущены.")
                }
            } else if !loading {
                Text("Нет совпадений").foregroundStyle(.secondary)
            }
        }
        .font(.caption)
        .padding(.horizontal, 12)
        .padding(.vertical, 6)
        .floatingGlassChrome(in: Capsule())
    }

    private var autoplayHelp: String {
        if reduceMotion { return "Автопоказ недоступен, пока включено уменьшение движения." }
        if autoPlay { return "Пауза (Пробел)" }
        return "Автопоказ каждые \(String(format: "%.1f", intervalSeconds)) с (Пробел)"
    }

    private func playbackIcon(_ symbol: String) -> some View {
        Image(systemName: symbol)
            .frame(width: compactWidth ? 44 : nil, height: compactWidth ? 44 : nil)
            .contentShape(Rectangle())
    }

    private var slideControlsPill: some View {
        GlassActionGroup(spacing: compactWidth ? 2 : 6) {
            Button { stepSlide(-1) } label: { playbackIcon("chevron.left") }
                .disabled(currentIndex <= 0)
                .accessibilityLabel("Предыдущее изображение")
                .help("Предыдущее (←)")

            Button { autoPlay.toggle() } label: {
                playbackIcon(autoPlay && !reduceMotion ? "pause.fill" : "play.fill")
            }
            .disabled(reduceMotion)
            .accessibilityLabel(autoPlay && !reduceMotion ? "Приостановить автопоказ" : "Начать автопоказ")
            .accessibilityHint(autoplayHelp)
            .help(autoplayHelp)

            Button { stepSlide(1) } label: { playbackIcon("chevron.right") }
                .disabled(currentIndex >= items.count - 1 && !hasMore)
                .accessibilityLabel("Следующее изображение")
                .help("Следующее (→)")

            Divider().frame(height: 15)

            #if os(macOS)
            Button { loupeEnabled.toggle() } label: {
                playbackIcon(loupeEnabled ? "minus.magnifyingglass" : "plus.magnifyingglass")
                    .foregroundStyle(loupeEnabled ? Color.accentColor : Color.primary)
            }
            .accessibilityLabel(loupeEnabled ? "Выключить лупу" : "Включить лупу 100%")
            .help("Лупа 100% (L)")
            #endif

            if let item = activeItem {
                Button {
                    inspect(item)
                } label: {
                    playbackIcon("info.circle")
                }
                .accessibilityLabel("Открыть инспектор")
                .help("Инспектор (I)")

                Button {
                    appState.openExternalURL(item.page)
                } label: {
                    playbackIcon("safari")
                }
                .accessibilityLabel("Открыть в Monbooru")
                .help("Открыть в Monbooru")
            }
        }
        .buttonStyle(.borderless)
        .controlSize(compactWidth ? .regular : .small)
        .padding(.horizontal, compactWidth ? 8 : 12)
        .padding(.vertical, compactWidth ? 2 : 6)
        .floatingGlassChrome(in: Capsule())
    }

    private var availableGalleries: [String] {
        var list = galleries
        if list.isEmpty { list = ["default", "streaming"] }
        if !gallery.isEmpty && !list.contains(gallery) { list.append(gallery) }
        return list
    }

    // MARK: - Search & Pagination

    private func submitSearch() {
        dismissSuggestions()
        focusedField = .stage
        history = ViewerDefaults.saveQuery(query)
        startFreshSearch()
    }

    private func startFreshSearch() {
        let explicitSeed = seed.trimmingCharacters(in: .whitespacesAndNewlines)
        if sort == .random, !explicitSeed.isEmpty, !ViewerSeed.isValid(explicitSeed) {
            seedError = "Seed должен быть целым числом от 1 до \(Int64.max)."
            return
        }
        seedError = nil
        pageTask?.cancel()
        loading = false
        searchGeneration += 1
        let snapshot = SearchSnapshot(
            query: query.trimmingCharacters(in: .whitespacesAndNewlines),
            gallery: gallery,
            maxRating: effectiveMaxRating,
            sort: sort,
            order: order,
            seed: sort == .random && explicitSeed.isEmpty ? ViewerSeed.generate() : explicitSeed,
            skipVariants: skipVariants
        )
        searchSnapshot = snapshot
        let defaults = UserDefaults.standard
        defaults.set(snapshot.query, forKey: ViewerDefaults.query)
        defaults.set(snapshot.gallery, forKey: ViewerDefaults.gallery)
        defaults.set(maxRating.rawValue, forKey: ViewerDefaults.maxRating)
        defaults.set(snapshot.sort.rawValue, forKey: ViewerDefaults.sort)
        defaults.set(snapshot.order.rawValue, forKey: ViewerDefaults.order)
        defaults.set(snapshot.skipVariants, forKey: ViewerDefaults.skipVariants)
        defaults.set(explicitSeed, forKey: ViewerDefaults.seed)
        items = []
        seenKeys = []
        currentIndex = 0
        slideImage = nil
        slideFailed = false
        totalMatches = 0
        skippedNonPhotos = 0
        skippedVariants = 0
        variantCheckFailed = 0
        currentPage = 0
        hasMore = true
        errorText = nil
        loadNextPage()
    }

    private func loadNextPage() {
        guard !loading, hasMore, let snapshot = searchSnapshot else { return }
        let generation = searchGeneration
        let client = appState.client
        loading = true
        pausedAfterEmptyPages = false
        errorText = nil
        pageTask = Task {
            defer {
                if generation == searchGeneration { loading = false }
            }
            do {
                for _ in 0..<8 {
                    guard !Task.isCancelled, generation == searchGeneration, nonce == appState.sfwNonce else { return }
                    let nextPage = currentPage + 1
                    let response: ViewerSearchResponse = try await client.get(
                        "/api/viewer/search", query: snapshot.queryItems(page: nextPage)
                    )
                    guard !Task.isCancelled, generation == searchGeneration, nonce == appState.sfwNonce else { return }
                    guard response.page == nextPage else {
                        throw APIError(status: 502, message: "Сервер вернул неверную страницу поиска.")
                    }

                    let fresh = response.results.filter { seenKeys.insert($0.uniqueKey).inserted }
                    currentPage = response.page
                    totalMatches = response.total
                    hasMore = response.has_more
                    skippedNonPhotos += response.skipped_non_photos
                    skippedVariants += response.skipped_variants
                    variantCheckFailed += response.variant_check_failed ?? 0
                    if let gs = response.galleries, !gs.isEmpty { galleries = gs }
                    if !fresh.isEmpty {
                        items.append(contentsOf: fresh)
                        if mode == .slides { prefetchAround(currentIndex, displaySize: 1600) }
                        return
                    }
                    guard hasMore else { return }
                }
                pausedAfterEmptyPages = true
            } catch {
                guard !Task.isCancelled, generation == searchGeneration, nonce == appState.sfwNonce else { return }
                errorText = error.localizedDescription
            }
        }
    }

    // MARK: - Slides Navigation & Prefetch

    private func stepSlide(_ delta: Int, wrap: Bool = false) {
        guard !items.isEmpty else { return }
        var next = currentIndex + delta
        if next < 0 {
            next = wrap ? max(0, items.count - 1) : 0
        } else if next >= items.count {
            if hasMore {
                loadNextPage()
                return
            }
            next = wrap ? 0 : items.count - 1
        }
        guard next != currentIndex else { return }
        currentIndex = next
        slideImage = nil
        slideFailed = false
        prefetchAround(currentIndex, displaySize: 1600)
        if currentIndex >= items.count - 4 && hasMore && !loading && !pausedAfterEmptyPages {
            loadNextPage()
        }
    }

    private func loadActiveSlideAsync() async {
        guard !Task.isCancelled, mode == .slides, let item = activeItem else { return }
        let cache = appState.imageCache
        let key = item.uniqueKey
        let generation = searchGeneration
        let wantFull = loupeEnabled
        func isCurrent() -> Bool {
            !Task.isCancelled && generation == searchGeneration && nonce == appState.sfwNonce
                && mode == .slides && activeItem?.uniqueKey == key && wantFull == loupeEnabled
        }

        slideFailed = false
        if slideImage?.key != key { slideImage = nil }
        // The visible original can outlive its entry in the memory cache.
        if slideImage?.quality == .full { return }
        if let full = cache.cachedImage(path: item.image_url) {
            slideImage = LoadedSlide(key: key, bitmap: full, quality: .full)
            return
        }
        if let display = cache.cachedImage(path: item.image_url, maxPixelSize: 1600) {
            slideImage = LoadedSlide(key: key, bitmap: display, quality: .display)
        } else if slideImage == nil, let preview = cache.cachedImage(path: item.preview_url, maxPixelSize: 640) {
            slideImage = LoadedSlide(key: key, bitmap: preview, quality: .preview)
        }

        if wantFull, let full = try? await cache.image(path: item.image_url) {
            guard isCurrent() else { return }
            slideImage = LoadedSlide(key: key, bitmap: full, quality: .full)
            return
        }
        guard isCurrent(), slideImage?.quality != .display else { return }

        await withTaskGroup(of: (isDisplay: Bool, bitmap: CGImage?).self) { group in
            group.addTask { (true, try? await cache.image(path: item.image_url, maxPixelSize: 1600)) }
            if slideImage == nil {
                group.addTask { (false, try? await cache.image(path: item.preview_url, maxPixelSize: 640)) }
            }
            for await result in group {
                guard isCurrent(), slideImage?.quality != .full else { break }
                guard let bitmap = result.bitmap else { continue }
                if result.isDisplay {
                    slideImage = LoadedSlide(key: key, bitmap: bitmap, quality: .display)
                    group.cancelAll()
                    break
                } else if slideImage == nil {
                    slideImage = LoadedSlide(key: key, bitmap: bitmap, quality: .preview)
                }
            }
        }
        if isCurrent() { slideFailed = slideImage == nil }
    }

    private func prefetchAround(_ center: Int, displaySize: Int) {
        guard items.indices.contains(center) else { return }
        let lo = max(0, center - 1)
        let hi = min(items.count - 1, center + 4)
        // The visible tile or slide owns the request for the center image.
        let slice = (lo...hi).compactMap { $0 == center ? nil : items[$0] }
        appState.imageCache.prefetch(paths: slice.map(\.preview_url), maxPixelSize: 640)
        appState.imageCache.prefetch(paths: slice.map(\.image_url), maxPixelSize: displaySize)
    }

    // MARK: - Tag Autocomplete

    private func dismissSuggestions() {
        suggestionTask?.cancel()
        showSuggestions = false
        selectedSuggestion = nil
    }

    private func chooseSuggestion(_ index: Int) {
        if tagSuggestions.indices.contains(index) {
            applyTagSuggestion(tagSuggestions[index])
            focusedField = .search
        } else {
            let historyIndex = index - tagSuggestions.count
            guard history.indices.contains(historyIndex) else { return }
            query = history[historyIndex]
            submitSearch()
        }
    }

    private func scheduleSuggestions() {
        suggestionTask?.cancel()
        selectedSuggestion = nil
        showSuggestions = true
        tagSuggestions = []
        guard let parsed = QueryTokenSplit.parse(query) else { return }
        let client = appState.client
        let g = gallery
        suggestionTask = Task {
            try? await Task.sleep(for: .milliseconds(180))
            guard !Task.isCancelled else { return }
            var params: [URLQueryItem] = [
                URLQueryItem(name: "q", value: "\(parsed.prefix)*"),
                URLQueryItem(name: "limit", value: "16"),
            ]
            if let cat = parsed.category {
                params.append(URLQueryItem(name: "category", value: cat))
            }
            if !g.isEmpty {
                params.append(URLQueryItem(name: "gallery", value: g))
            }
            if let response: ViewerTagResponse = try? await client.get("/api/viewer/tags", query: params),
               !Task.isCancelled {
                // Keep a selected history row selected when the tag results arrive.
                if let selectedSuggestion { self.selectedSuggestion = selectedSuggestion + response.results.count }
                tagSuggestions = response.results
            }
        }
    }

    private func applyTagSuggestion(_ tag: ViewerTagSuggestion) {
        if let parsed = QueryTokenSplit.parse(query) {
            let prefix = parsed.negative ? "-" : ""
            query = "\(parsed.before)\(prefix)\(tag.queryToken) "
        } else {
            query = "\(tag.queryToken) "
        }
        tagSuggestions = []
    }

    private func categoryColor(_ category: String) -> Color {
        switch category {
        case "artist": .blue
        case "character": .green
        case "copyright": .purple
        case "meta": .orange
        default: .secondary
        }
    }
}

// MARK: - Full-Height Strip Tile

private struct ViewerStripTile: View {
    @Environment(AppState.self) private var appState
    let item: ViewerItem
    let height: CGFloat
    let selected: Bool
    @ViewState private var bitmap: CGImage?
    @ViewState private var failed = false
    @ViewState private var retry = 0

    private var tileWidth: CGFloat {
        max(80, height * item.aspectRatio)
    }

    var body: some View {
        ZStack {
            Color.secondary.opacity(0.06)
            if let bitmap {
                Image(decorative: bitmap, scale: 1)
                    .resizable()
                    .scaledToFit()
            } else if failed {
                VStack(spacing: 6) {
                    Image(systemName: "photo.badge.exclamationmark")
                        .foregroundStyle(.secondary)
                    Button("Повторить") { retry += 1 }
                        .controlSize(.small)
                }
            } else {
                ProgressView().controlSize(.small)
            }
        }
        .frame(width: tileWidth, height: height)
        .overlay {
            if selected {
                Rectangle()
                    .strokeBorder(Color.accentColor.opacity(0.75), lineWidth: 2)
                    .allowsHitTesting(false)
            }
        }
        .contentShape(Rectangle())
        .onDisappear { bitmap = nil }
        .task(id: "\(item.uniqueKey)|\(retry)") {
            guard !Task.isCancelled else { return }
            failed = false
            let cache = appState.imageCache
            if let crisp = cache.cachedImage(path: item.image_url, maxPixelSize: 1200) {
                bitmap = crisp
                return
            }
            if let preview = cache.cachedImage(path: item.preview_url, maxPixelSize: 640) {
                bitmap = preview
            }
            await withTaskGroup(of: (isFull: Bool, img: CGImage?).self) { group in
                group.addTask { (true, try? await cache.image(path: item.image_url, maxPixelSize: 1200)) }
                if bitmap == nil {
                    group.addTask { (false, try? await cache.image(path: item.preview_url, maxPixelSize: 640)) }
                }
                for await res in group {
                    guard !Task.isCancelled else { break }
                    guard let img = res.img else { continue }
                    bitmap = img
                    if res.isFull {
                        group.cancelAll()
                        break
                    }
                }
            }
            if !Task.isCancelled && bitmap == nil { failed = true }
        }
    }
}
