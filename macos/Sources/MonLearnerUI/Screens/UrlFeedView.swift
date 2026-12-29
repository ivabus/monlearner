import Foundation
import MonLearnerCore
import Observation
import SwiftUI
#if os(macOS)
import AppKit
#endif

// MARK: - URL feed API

private struct FeedTags: Decodable, Sendable {
    let groups: [String: [String]]

    init(from decoder: Decoder) throws {
        let value = try decoder.singleValueContainer()
        if let grouped = try? value.decode([String: [String]].self) {
            groups = grouped
        } else {
            var grouped = [String: [String]]()
            for tag in try value.decode([String].self) {
                let parts = tag.split(separator: ":", maxSplits: 1)
                guard let name = parts.last else { continue }
                grouped[parts.count == 2 ? String(parts[0]) : "general", default: []].append(String(name))
            }
            groups = grouped
        }
    }
}

private struct UrlFeedItem: Decodable, Identifiable, Sendable {
    let id: String
    let source_id: String?
    let source_index: Int?
    let can_import: Bool?
    let post_url: String
    let preview_url: String
    let md5: String?
    let width: Int?
    let height: Int?
    let file_size: Int?
    let rating: String?
    let artist: String?
    let tags: FeedTags?
    let already_in_gallery: String?
    let existing_image_id: Int?
    let import_score: Double?
    let import_std: Double?
    let rank: Double?
    let rank_std: Double?
    let threshold: Double?
    let recommendation: String?
    let import_token: String
    var sourceOrder: Int?
    private(set) var confirmedImport: ImportResult?
    private(set) var importError: String?

    var confirmedGallery: String? { confirmedImport?.gallery ?? already_in_gallery }
    var localID: Int? { confirmedImport?.image_id ?? existing_image_id }
    var resolvedMD5: String? { confirmedImport?.md5 ?? md5 }
    var artistName: String? { artist ?? tags?.groups["artist"]?.first }

    func canImport(to gallery: String) -> Bool {
        (can_import ?? true) && confirmedGallery != gallery
    }

    // A failed import into another gallery must preserve the last confirmed identity.
    mutating func apply(_ result: ImportResult, target: String) {
        guard result.status != "error", let imageID = result.image_id else {
            importError = result.error ?? "Импорт не подтверждён сервером."
            return
        }
        importError = nil
        confirmedImport = ImportResult(
            token: result.token, status: result.status, image_id: imageID,
            gallery: result.gallery ?? target, md5: result.md5 ?? resolvedMD5, error: nil
        )
    }

    var inspection: InspectedImage {
        let page = URL(string: post_url).flatMap { APIClient.origin(of: $0) != nil ? post_url : nil }
        return InspectedImage(
            md5: resolvedMD5 ?? "", imageID: localID.map(String.init) ?? source_id ?? id,
            gallery: localID == nil ? "" : confirmedGallery ?? "",
            previewURL: preview_url, pageURL: page, rating: rating,
            modelScore: import_score, modelRank: rank
        )
    }

    // ExplainResultDTO has no public initializer. Supply the same metadata shape
    // locally so external posts can use the shared inspector before import.
    var details: ExplainResultDTO? {
        struct Tag: Encodable, Hashable { let category: String; let name: String }
        struct Details: Encodable {
            let md5: String
            let available = true
            let neighbors: [ExplainNeighborDTO] = []
            let tags: [Tag]
            let width, height, file_size: Int?
            let threshold, import_std, rank_std: Double?
        }
        var unique = Set<Tag>()
        var listed = [Tag]()
        if let artist, !artist.isEmpty, tags?.groups["artist"]?.isEmpty != false {
            listed.append(Tag(category: "artist", name: artist))
        }
        for (category, names) in (tags?.groups ?? [:]).sorted(by: { $0.key < $1.key }) {
            listed += names.map { Tag(category: category, name: $0) }
        }
        let details = Details(
            md5: md5 ?? "", tags: listed.filter { unique.insert($0).inserted },
            width: width, height: height, file_size: file_size,
            threshold: threshold, import_std: import_std, rank_std: rank_std
        )
        return try? JSONDecoder().decode(ExplainResultDTO.self, from: JSONEncoder().encode(details))
    }
}

private struct ImportBody: Encodable, Sendable {
    let tokens: [String]
    let gallery: String
}

private struct ImportResponse: Decodable, Sendable {
    let results: [ImportResult]
}

private struct ImportResult: Decodable, Sendable {
    let token: String
    let status: String
    let image_id: Int?
    let gallery: String?
    let md5: String?
    let error: String?
}

private struct ScanEvent: Decodable, Sendable {
    let type: String
    let item: UrlFeedItem?
    let scored, total, total_found, cached, duplicates: Int?
    let next_cursor: String?
    let has_more: Bool?
    let error: String?
}

private struct ScanBody: Encodable, Sendable {
    let url: String
    let cursor: String?
    let limit = 40
    let pages: Int
    let sfw: Bool

    // APIClient.streamLines only accepts GET. Keep POST streaming cancellable
    // even while the server is waiting for the next page from the source.
    func stream(client: APIClient, receive: @MainActor @Sendable (ScanEvent) -> Void) async throws {
        var request = URLRequest(url: client.url(path: "/api/url-feed/scan"), timeoutInterval: 120)
        request.httpMethod = "POST"
        request.httpBody = try JSONEncoder().encode(self)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/x-ndjson", forHTTPHeaderField: "Accept")
        if !client.apiToken.isEmpty {
            request.setValue("Bearer \(client.apiToken)", forHTTPHeaderField: "Authorization")
        }
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        try await withTaskCancellationHandler {
            let (bytes, response) = try await session.bytes(for: request)
            let status = (response as? HTTPURLResponse)?.statusCode ?? 0
            let decoder = JSONDecoder()
            guard (200..<300).contains(status) else {
                struct Failure: Decodable { let error: String? }
                var data = Data()
                for try await byte in bytes.prefix(8192) { data.append(byte) }
                let message = try? decoder.decode(Failure.self, from: data).error
                throw APIError(status: status, message: message ?? "Ошибка сканирования (HTTP \(status))")
            }
            for try await line in bytes.lines where !line.isEmpty {
                try Task.checkCancellation()
                let event = try decoder.decode(ScanEvent.self, from: Data(line.utf8))
                if event.type == "error" {
                    throw APIError(status: status, message: event.error ?? "Ошибка сканирования")
                }
                await receive(event)
                if event.type == "done" { return }
            }
            throw APIError(status: status, message: "Соединение прервано до завершения сканирования.")
        } onCancel: {
            session.invalidateAndCancel()
        }
    }
}

// MARK: - Session shared across sub-tab switches

@MainActor @Observable
final class UrlFeedSession {
    private static let historyKey = "monlearner.urlFeed.history"
    var address = "" {
        didSet {
            if scanning && trimmedURL != scannedURL { stop() }
        }
    }
    var history = UserDefaults.standard.stringArray(forKey: historyKey) ?? []
    var focusID: String?
    var selection = Set<String>()
    private(set) var scannedURL = ""
    private(set) var cursor: String?
    private(set) var loadMoreFailed = false
    private(set) var error: String?
    private(set) var importing = Set<String>()
    private(set) var importTotal = 0
    fileprivate private(set) var items = [UrlFeedItem]()
    fileprivate private(set) var progress: ScanEvent?
    private var scanTask: Task<Void, Never>?
    private var importTask: Task<Void, Never>?
    var scanning: Bool { scanTask != nil }
    var trimmedURL: String { address.trimmingCharacters(in: .whitespacesAndNewlines) }
    var canLoadMore: Bool { !scanning && cursor != nil && trimmedURL == scannedURL }

    func reset(keepingGeneral: Bool = false) {
        stop()
        importTask?.cancel()
        importTask = nil
        importing.removeAll()
        importTotal = 0
        if keepingGeneral {
            items.removeAll { $0.rating != "general" }
        } else {
            items.removeAll()
        }
        selection.removeAll()
        focusID = nil
        scannedURL = ""
        cursor = nil
        loadMoreFailed = false
        error = nil
    }

    func stop() {
        // Leave an interrupted page available for manual retry only.
        if scanning && cursor != nil { loadMoreFailed = true }
        scanTask?.cancel()
        scanTask = nil
        progress = nil
    }

    func clearHistory() {
        history.removeAll()
        UserDefaults.standard.removeObject(forKey: Self.historyKey)
    }

    func scan(client: APIClient, sfw: Bool, pages: Int, more: Bool = false) {
        guard !scanning, importing.isEmpty else { return }
        if more {
            guard canLoadMore else { return }
        } else {
            let input = trimmedURL
            guard let url = URL(string: input), APIClient.origin(of: url) != nil,
                  url.user == nil, url.password == nil else {
                error = "Введите URL с http:// или https:// без логина и пароля."
                return
            }
            reset()
            scannedURL = input
            history = [input] + history.filter { $0 != input }.prefix(11)
            UserDefaults.standard.set(history, forKey: Self.historyKey)
        }
        loadMoreFailed = false
        error = nil
        let request = ScanBody(url: scannedURL, cursor: cursor, pages: pages, sfw: sfw)
        let start = items.count
        scanTask = Task {
            defer { if !Task.isCancelled { scanTask = nil; progress = nil } }
            do {
                try await request.stream(client: client) { [self] event in
                    guard !Task.isCancelled else { return }
                    switch event.type {
                    case "meta", "progress":
                        progress = event
                    case "item":
                        guard var item = event.item, !sfw || item.rating == "general",
                              !items.contains(where: { $0.id == item.id }) else { return }
                        // Cached predictions may arrive ahead of earlier posts.
                        let order = item.source_index ?? (items.count - start)
                        item.sourceOrder = order
                        if let index = items[start...].firstIndex(where: { ($0.sourceOrder ?? .max) > order }) {
                            items.insert(item, at: index)
                        } else {
                            items.append(item)
                        }
                    case "done":
                        cursor = event.has_more == true ? event.next_cursor : nil
                    default: break
                    }
                }
            } catch {
                if !Task.isCancelled {
                    loadMoreFailed = more
                    self.error = error.localizedDescription
                }
            }
        }
    }

    fileprivate func submit(_ cards: [UrlFeedItem], gallery: String, client: APIClient, sfw: Bool) {
        let pending = cards.filter { $0.canImport(to: gallery) && (!sfw || $0.rating == "general") }
        guard importing.isEmpty, !pending.isEmpty else { return }
        importing = Set(pending.map(\.id))
        importTotal = pending.count
        importTask = Task {
            defer {
                if !Task.isCancelled {
                    importing.removeAll()
                    importTotal = 0
                    importTask = nil
                }
            }
            // Keep each sequential request within APIClient's timeout budget.
            let batchSize = 5
            for start in stride(from: 0, to: pending.count, by: batchSize) {
                guard !Task.isCancelled else { return }
                let batch = pending[start...].prefix(batchSize)
                let body = ImportBody(tokens: batch.map(\.import_token), gallery: gallery)
                var results = [String: ImportResult]()
                var failure = "Сервер не вернул результат импорта."
                do {
                    let response: ImportResponse = try await client.post("/api/url-feed/import", body: body)
                    for result in response.results { results[result.token] = result }
                } catch {
                    failure = error.localizedDescription
                }
                guard !Task.isCancelled else { return }
                for card in batch {
                    importing.remove(card.id)
                    guard let index = items.firstIndex(where: { $0.id == card.id }) else { continue }
                    let result = results[card.import_token] ?? ImportResult(
                        token: card.import_token, status: "error", image_id: nil, gallery: nil, md5: nil, error: failure
                    )
                    items[index].apply(result, target: gallery)
                    if items[index].importError == nil { selection.remove(card.id) }
                }
            }
        }
    }
}

// MARK: - Controls

private enum FeedSort: String, CaseIterable {
    case rank = "По Rank"
    case score = "По Import"
    case source = "Как на сайте"
}

private enum FeedFilter: String, CaseIterable {
    case all = "Все"
    case recommended = "Рекомендованные"
    case uncertain = "Реком. + сомнение"
}

private struct FeedAddressBar: View {
    @Environment(AppState.self) private var appState
    @Bindable var feed: UrlFeedSession
    @Binding var pages: Int
    var wide: Bool
    var submit: () -> Void
    @FocusState private var editing: Bool

    var body: some View {
        VStack(spacing: 6) {
            HStack(spacing: 6) {
                TextField("Вставьте URL (Danbooru, Pixiv, Gelbooru…)", text: $feed.address,
                          prompt: wide ? Text("Вставьте URL (Danbooru, Pixiv, Gelbooru…)") : Text("Вставьте URL"))
                    .textFieldStyle(.roundedBorder)
                    .frame(minWidth: 0, idealWidth: 320, maxWidth: .infinity)
                    .focused($editing)
                    .autocorrectionDisabled()
                    #if os(iOS)
                    .textInputAutocapitalization(.never)
                    .keyboardType(.URL)
                    .submitLabel(.search)
                    #endif
                    .onSubmit { if !feed.scanning { start() } }
                if wide { tools }
            }
            if !wide {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 6) { tools }
                    VStack(spacing: 4) {
                        HStack { paste; recent; Spacer(); pagePicker }
                        scanButton
                    }
                }
            }
        }
    }

    private func start() {
        editing = false
        submit()
    }

    @ViewBuilder private var tools: some View {
        paste
        recent
        if !wide { Spacer(minLength: 0) }
        pagePicker
        scanButton
    }

    @ViewBuilder private var paste: some View {
        #if os(macOS)
        Button("Вставить", systemImage: "doc.on.clipboard") {
            if let text = NSPasteboard.general.string(forType: .string) {
                feed.address = text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        .labelStyle(.iconOnly)
        .help("Вставить URL из буфера обмена")
        #else
        PasteButton(payloadType: String.self) { values in
            if let text = values.first {
                feed.address = text.trimmingCharacters(in: .whitespacesAndNewlines)
            }
        }
        .labelStyle(.iconOnly)
        #endif
    }

    private var recent: some View {
        Menu("Недавние URL", systemImage: "clock.arrow.circlepath") {
            ForEach(feed.history, id: \.self) { url in
                Button { feed.address = url } label: { Text(verbatim: url).lineLimit(1) }
            }
            Divider()
            Button("Очистить историю", role: .destructive) { feed.clearHistory() }
        }
        .labelStyle(.iconOnly)
        .menuIndicator(.hidden)
        .disabled(feed.history.isEmpty)
        .help("Недавние URL")
    }

    private var pagePicker: some View {
        Picker("Страниц", selection: $pages) {
            ForEach([1, 3, 5], id: \.self) { count in Text("\(count) стр.").tag(count) }
        }
        .labelsHidden()
        .pickerStyle(.menu)
        .fixedSize()
        .disabled(feed.scanning)
    }

    private var scanButton: some View {
        Button(feed.scanning ? "Стоп" : "Сканировать") {
            if feed.scanning { feed.stop() } else { start() }
        }
        .higGlassButton(prominent: true)
        .tint(feed.scanning ? .red : .accentColor)
        .disabled(!feed.scanning && (feed.trimmedURL.isEmpty || !feed.importing.isEmpty || appState.isTogglingSfw))
    }
}

struct UrlFeedView: View {
    @Environment(AppState.self) private var appState
    @AppStorage("monlearner.urlFeed.sort") private var sort = FeedSort.rank
    @AppStorage("monlearner.urlFeed.filter") private var filter = FeedFilter.all
    @AppStorage("monlearner.urlFeed.hideDuplicates") private var hideDuplicates = true
    @AppStorage("monlearner.urlFeed.review") private var review = false
    @AppStorage("monlearner.urlFeed.gallery") private var gallery = "default"
    @AppStorage("monlearner.urlFeed.pages") private var pages = 1
    @ViewState private var wide = false
    @ViewState private var pendingPageTrigger: String?
    @FocusState private var reviewFocused: Bool

    private var feed: UrlFeedSession { appState.urlFeed }

    private var visible: [UrlFeedItem] {
        let sfw = appState.sfw
        let filter = filter
        let hide = hideDuplicates
        let target = gallery
        var cards = feed.items.filter { item in
            // Keep newly imported cards visible for status and Inspector updates.
            guard !sfw || item.rating == "general", !hide || item.already_in_gallery != target else { return false }
            switch filter {
            case .all: return true
            case .recommended: return item.recommendation == "recommended"
            case .uncertain: return item.recommendation == "recommended" || item.recommendation == "uncertain"
            }
        }
        switch sort {
        case .rank: cards.sort { ($0.rank ?? -.infinity) > ($1.rank ?? -.infinity) }
        case .score: cards.sort { ($0.import_score ?? -.infinity) > ($1.import_score ?? -.infinity) }
        case .source: break
        }
        return cards
    }

    var body: some View {
        let cards = visible
        let current = cards.first(where: { $0.id == feed.focusID }) ?? cards.first
        VStack(spacing: 0) {
            VStack(spacing: 6) {
                FeedAddressBar(feed: feed, pages: $pages, wide: wide) { scan() }
                filters
                if feed.scanning { progress }
                if !feed.importing.isEmpty {
                    let completed = feed.importTotal - feed.importing.count
                    ProgressView("Импорт \(completed)/\(feed.importTotal)…",
                                 value: Double(completed), total: Double(feed.importTotal))
                        .font(.caption.monospacedDigit())
                }
                if let error = feed.error {
                    Label(error, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.red).font(.callout).lineLimit(3)
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 8)
            Divider()
            ScrollView {
                VStack(spacing: 12) {
                    if let current {
                        if review {
                            reviewContent(current, in: cards)
                        } else {
                            batchControls(cards)
                            LazyVGrid(columns: [GridItem(.adaptive(minimum: 224), spacing: 12)], spacing: 12) {
                                ForEach(cards) { item in
                                    card(item, focused: current.id == item.id,
                                         nearEnd: cards.suffix(4).contains { $0.id == item.id })
                                }
                            }
                        }
                    } else if !feed.scanning && feed.error == nil {
                        emptyState
                    }
                    if feed.canLoadMore {
                        Button("Загрузить ещё") { scan(more: true) }
                            .higGlassButton()
                            .disabled(!feed.importing.isEmpty || appState.isTogglingSfw)
                    }
                }
                .frame(minWidth: 0, maxWidth: .infinity)
                .padding(12)
            }
            .scrollDismissesKeyboard(.interactively)
        }
        .frame(minWidth: 0, idealWidth: 320, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .clipped()
        .onGeometryChange(for: Bool.self) { $0.size.width >= 720 } action: { wide = $0 }
        .onChange(of: current?.inspection, initial: true) { _, _ in
            feed.focusID = current?.id
            inspect(current)
        }
        // A card can appear before the stream delivers its cursor. Consume that
        // appearance once, even when the next page adds no visible cards.
        .onChange(of: feed.scanning) { _, scanning in
            guard !scanning, let id = pendingPageTrigger else { return }
            pendingPageTrigger = nil
            if cards.suffix(4).contains(where: { $0.id == id }) { loadMore() }
        }
        .onChange(of: appState.selectedSection) { _, _ in inspect(current) }
        #if os(iOS)
        .onChange(of: appState.showingMoreRoot) { _, showing in
            if !showing { inspect(current) }
        }
        #endif
        .onChange(of: appState.sfwNonce) { _, _ in inspect(current) }
        .onChange(of: appState.isTogglingSfw) { _, _ in inspect(current) }
        .onChange(of: filter) { feed.selection.removeAll() }
        .onChange(of: hideDuplicates) { feed.selection.removeAll() }
        .onChange(of: gallery) { _, target in
            feed.selection.formIntersection(feed.items.filter { $0.canImport(to: target) }.map(\.id))
        }
    }

    private func scan(more: Bool = false) {
        guard !appState.isTogglingSfw else { return }
        feed.scan(client: appState.client, sfw: appState.sfw, pages: pages, more: more)
    }

    private func loadMore() {
        guard appState.selectedSection == .urlFeed, !appState.showingMoreRoot,
              feed.canLoadMore, !feed.loadMoreFailed, feed.importing.isEmpty else { return }
        scan(more: true)
    }

    private func inspect(_ item: UrlFeedItem?, open: Bool = false) {
        guard appState.selectedSection == .urlFeed, !appState.showingMoreRoot, !appState.isTogglingSfw else { return }
        guard let item, !appState.sfw || item.rating == "general" else {
            appState.clearInspector()
            return
        }
        let image = item.inspection
        guard open || appState.inspectedImage != image else { return }
        if item.localID == nil {
            appState.inspect(image, openPanel: open, feedDetails: item.details)
        } else {
            appState.inspect(image, openPanel: open)
        }
    }

    private var emptyState: some View {
        let initial = feed.scannedURL.isEmpty && feed.items.isEmpty
        return HIGEmptyState(
            initial ? "Импорт по URL" : "Нет изображений",
            symbol: initial ? "link.badge.plus" : "photo.on.rectangle",
            message: initial
                ? "Вставьте ссылку на пост, галерею или результаты поиска."
                : "Измените фильтры или попробуйте другой URL."
        )
    }

    private var filters: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) {
                sortPicker.labelsHidden().pickerStyle(.menu).fixedSize()
                filterPicker.labelsHidden().pickerStyle(.menu).fixedSize()
                duplicateToggle
                Spacer(minLength: 0)
                galleryPicker
                viewPicker
            }
            HStack(spacing: 6) {
                options
                galleryPicker
                Spacer(minLength: 0)
                viewPicker
            }
            HStack {
                options
                Spacer(minLength: 0)
                viewPicker
            }
        }
        .controlSize(.small)
    }

    private var sortPicker: some View {
        Picker("Сортировка", selection: $sort) {
            ForEach(FeedSort.allCases, id: \.self) { value in Text(value.rawValue).tag(value) }
        }
    }

    private var filterPicker: some View {
        Picker("Показывать", selection: $filter) {
            ForEach(FeedFilter.allCases, id: \.self) { value in Text(value.rawValue).tag(value) }
        }
    }

    private var duplicateToggle: some View {
        Toggle("Скрыть уже в \(gallery)", isOn: $hideDuplicates)
    }

    private var options: some View {
        Menu("Фильтры и сортировка", systemImage: filter == .all && hideDuplicates
             ? "line.3.horizontal.decrease.circle" : "line.3.horizontal.decrease.circle.fill") {
            sortPicker
            filterPicker
            duplicateToggle
            Divider()
            galleryOptions
        }
        .labelStyle(.iconOnly)
        .menuIndicator(.hidden)
    }

    private var galleryOptions: some View {
        Picker("Галерея", selection: $gallery) {
            Text("default").tag("default")
            Text("streaming").tag("streaming")
        }
        .disabled(!feed.importing.isEmpty)
    }

    private var galleryPicker: some View {
        galleryOptions.labelsHidden().pickerStyle(.menu).fixedSize().help("Галерея для импорта")
    }

    private var viewPicker: some View {
        Picker("Вид", selection: $review) {
            Label("Сетка", systemImage: "square.grid.2x2").tag(false)
            Label("Лента", systemImage: "rectangle.stack").tag(true)
        }
        .labelsHidden()
        .labelStyle(.iconOnly)
        .pickerStyle(.segmented)
        .frame(width: 92)
    }

    private var progress: some View {
        let event = feed.progress
        let total = event?.total ?? event?.total_found ?? 0
        return VStack(alignment: .leading, spacing: 3) {
            if total > 0 {
                Text("Отскорено \(event?.scored ?? 0) / \(total) · кеш \(event?.cached ?? 0) · дублей \(event?.duplicates ?? 0)")
                    .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                ProgressView(value: Double(min(event?.scored ?? 0, total)), total: Double(total))
            } else {
                ProgressView("Получаю список изображений…").controlSize(.small)
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Selection & import

    private func submit(_ items: [UrlFeedItem], to target: String) {
        guard appState.selectedSection == .urlFeed, !appState.isTogglingSfw else { return }
        feed.submit(items, gallery: target, client: appState.client, sfw: appState.sfw)
    }

    private func batchControls(_ cards: [UrlFeedItem]) -> some View {
        let recommended = cards.filter { $0.canImport(to: gallery) && $0.recommendation == "recommended" }
        let chosen = cards.filter { feed.selection.contains($0.id) && $0.canImport(to: gallery) }
        let select = Button("Выбрать рекомендованные (\(recommended.count))") {
            feed.selection.formUnion(recommended.map(\.id))
        }
        .disabled(recommended.isEmpty)
        let clear = Button("Снять выбор") { feed.selection.removeAll() }
            .disabled(chosen.isEmpty)
        let send = Button {
            submit(chosen, to: gallery)
        } label: {
            HStack(spacing: 5) {
                if !feed.importing.isEmpty { ProgressView().controlSize(.small) }
                Text("Импортировать (\(chosen.count))")
            }
        }
        .higGlassButton(prominent: true)
        .disabled(chosen.isEmpty)

        return ViewThatFits(in: .horizontal) {
            HStack { select; clear; Spacer(minLength: 0); send }
            VStack(spacing: 6) {
                select
                ViewThatFits(in: .horizontal) {
                    HStack { clear; send }
                    VStack { clear; send }
                }
            }
        }
        .controlSize(.small)
        .disabled(!feed.importing.isEmpty || appState.isTogglingSfw)
    }

    private func reviewContent(_ item: UrlFeedItem, in cards: [UrlFeedItem]) -> some View {
        let index = cards.firstIndex { $0.id == item.id } ?? 0
        let last = index == cards.count - 1
        func move(_ step: Int) {
            guard cards.indices.contains(index + step) else { return }
            feed.focusID = cards[index + step].id
            reviewFocused = true
        }
        return VStack(spacing: 8) {
            card(item, focused: true, nearEnd: index >= cards.count - 4)
                .id(item.id)
            HStack(spacing: 8) {
                Button("Назад", systemImage: "chevron.left") { move(-1) }
                    .labelStyle(.iconOnly).disabled(index == 0)
                Text("\(index + 1) / \(cards.count)").monospacedDigit().foregroundStyle(.secondary)
                Button("Далее", systemImage: "chevron.right") { move(1) }
                    .labelStyle(.iconOnly).disabled(last)
                Spacer(minLength: 0)
                Button("Пропустить") { move(1) }.disabled(last)
            }
            .higGlassButton()
            #if os(macOS)
            Text("← →  Переход     I / Enter  Импорт в \(gallery)     S  Пропустить")
                .font(.caption).foregroundStyle(.secondary)
            #endif
        }
        .focusable()
        .focusEffectDisabled()
        .focused($reviewFocused)
        .onAppear { reviewFocused = true }
        #if os(macOS)
        .onKeyPress(keys: [.leftArrow, .rightArrow, "i", .return, "s"], phases: .down) { key in
            guard reviewFocused, appState.selectedSection == .urlFeed,
                  key.modifiers.intersection([.command, .option, .control, .shift]).isEmpty else { return .ignored }
            switch key.key {
            case .leftArrow: move(-1)
            case .rightArrow, "s": move(1)
            case "i", .return: submit([item], to: gallery)
            default: return .ignored
            }
            return .handled
        }
        #endif
    }

    // MARK: - Cards

    private func card(_ item: UrlFeedItem, focused: Bool, nearEnd: Bool) -> some View {
        let selected = feed.selection.contains(item.id)
        return VStack(alignment: .leading, spacing: 6) {
            Button {
                feed.focusID = item.id
                if review { reviewFocused = true }
                inspect(item)
            } label: {
                preview(item)
            }
            .buttonStyle(.plain)
            .accessibilityLabel(item.artistName ?? "Изображение \(item.source_id ?? item.id)")
            .contextMenu {
                Button("Инспектор", systemImage: "sidebar.trailing") {
                    feed.focusID = item.id
                    inspect(item, open: true)
                }
                if let url = item.inspection.pageURL {
                    Button("Открыть на сайте", systemImage: "arrow.up.right.square") {
                        appState.openExternalURL(url)
                    }
                }
            }
            VStack(alignment: .leading, spacing: 5) {
                HStack(spacing: 6) {
                    if let artist = item.artistName, !artist.isEmpty {
                        Text(artist).font(.subheadline.weight(.medium)).lineLimit(1)
                    }
                    Spacer(minLength: 0)
                    if let width = item.width, let height = item.height {
                        Text("\(width.formatted(.number.grouping(.never)))×\(height.formatted(.number.grouping(.never)))")
                            .font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }
                HStack(spacing: 6) {
                    let rating = item.rating ?? "без рейтинга"
                    Text(rating)
                        .font(.caption2.weight(.medium))
                        .padding(.horizontal, 6).padding(.vertical, 3)
                        .background(HIGScoreColor.forRating(rating).opacity(0.13), in: Capsule())
                    Spacer(minLength: 0)
                    Button("Инспектор", systemImage: "info.circle") {
                        feed.focusID = item.id
                        inspect(item, open: true)
                    }
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .help("Инспектор")
                    if item.canImport(to: gallery) {
                        if feed.importing.contains(item.id) {
                            ProgressView().controlSize(.small)
                        } else {
                            Button("Импорт") {
                                feed.focusID = item.id
                                submit([item], to: gallery)
                                if review { reviewFocused = true }
                            }
                            .buttonStyle(.bordered)
                            .disabled(!feed.importing.isEmpty || appState.isTogglingSfw)
                            .help("Импортировать в \(gallery)")
                        }
                        if !review {
                            Button {
                                feed.focusID = item.id
                                if selected { feed.selection.remove(item.id) } else { feed.selection.insert(item.id) }
                            } label: {
                                Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                                    .font(.title3)
                                    .foregroundStyle(selected ? Color.accentColor : .secondary)
                                    #if os(iOS)
                                    .frame(minWidth: 44, minHeight: 44)
                                    #else
                                    .frame(minWidth: 26, minHeight: 28)
                                    #endif
                                    .contentShape(Rectangle())
                            }
                            .buttonStyle(.plain)
                            .disabled(!feed.importing.isEmpty)
                            .accessibilityLabel(selected ? "Снять выбор" : "Выбрать")
                        }
                    }
                }
                .controlSize(.small)
                if item.can_import == false {
                    Label("Оригинал недоступен", systemImage: "photo.badge.exclamationmark")
                        .foregroundStyle(.secondary).font(.caption)
                        .help("Оригинал недоступен")
                }
                if let error = item.importError {
                    Label(error, systemImage: "exclamationmark.triangle")
                        .foregroundStyle(.red).font(.caption).textSelection(.enabled)
                }
            }
            .padding(.horizontal, 10)
            .padding(.bottom, 8)
        }
        .frame(minWidth: 0, maxWidth: .infinity)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .higContentCard(selected: !review && (focused || selected))
        .onAppear {
            guard nearEnd else { return }
            if feed.scanning { pendingPageTrigger = item.id } else { loadMore() }
        }
        .onDisappear {
            if pendingPageTrigger == item.id { pendingPageTrigger = nil }
        }
    }

    private func preview(_ item: UrlFeedItem) -> some View {
        Group {
            if review {
                Color.clear
                    .containerRelativeFrame(.vertical) { height, _ in max(160, height - 185) }
            } else {
                Color.clear.aspectRatio(1, contentMode: .fit)
            }
        }
        .frame(minWidth: 0, maxWidth: .infinity)
        .overlay {
            RemoteImageView(path: item.preview_url, maxPixelSize: review ? 1600 : 560,
                            contentMode: review ? .fit : .fill)
                .id(item.preview_url)
        }
        .clipped()
        .contentShape(Rectangle())
        .overlay(alignment: .top) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .top, spacing: 4) {
                    scoreBadge(item)
                    Spacer(minLength: 0)
                    statusBadge(item)
                }
                VStack(spacing: 4) {
                    scoreBadge(item).frame(maxWidth: .infinity, alignment: .leading)
                    statusBadge(item).frame(maxWidth: .infinity, alignment: .trailing)
                }
            }
            .font(.caption2.weight(.semibold).monospacedDigit())
            .padding(7)
        }
    }

    @ViewBuilder private func scoreBadge(_ item: UrlFeedItem) -> some View {
        if item.import_score != nil || item.rank != nil {
            HStack(spacing: 5) {
                Circle().fill(HIGScoreColor.forCategory(item.recommendation)).frame(width: 7, height: 7)
                if let score = item.import_score { Text(String(format: "Import %+.1f", score)) }
                if let rank = item.rank { Text(String(format: "Rank %+.1f", rank)) }
            }
            .padding(.horizontal, 7).padding(.vertical, 4)
            .background(.regularMaterial, in: Capsule())
        }
    }

    @ViewBuilder private func statusBadge(_ item: UrlFeedItem) -> some View {
        if let gallery = item.confirmedGallery {
            HStack(spacing: 4) {
                if let result = item.confirmedImport, result.status == "imported" {
                    Image(systemName: "checkmark.circle.fill").foregroundStyle(.green)
                    Text(result.image_id.map { "В \(gallery) #\($0)" } ?? "В \(gallery)")
                } else {
                    Text("В \(gallery)")
                }
            }
            .padding(.horizontal, 7).padding(.vertical, 4)
            .background(.regularMaterial, in: Capsule())
        }
    }
}
