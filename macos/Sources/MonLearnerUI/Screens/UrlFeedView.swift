import CoreGraphics
import Foundation
import MonLearnerCore
import Observation
import SwiftUI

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
    let source: String?
    let source_url: String?
    let post_url: String?
    let title: String?
    let preview_url: String
    var md5: String?
    let width: Int?
    let height: Int?
    let file_size: Int?
    let rating: String?
    let artist: String?
    let tags: FeedTags?
    var already_in_gallery: String?
    var existing_image_id: Int?
    var already_decided: String?
    let import_score: Double?
    let import_std: Double?
    let rank: Double?
    let rank_std: Double?
    var threshold: Double?
    var score_mode: String?
    let recommendation: String?
    let token: String?
    let import_token: String?

    var uploadToken: String? { token ?? import_token }
    var canImport: Bool { can_import != false && uploadToken?.isEmpty == false }
    var localID: Int? { existing_image_id }
    var label: String { source_id.map { "#" + $0 } ?? id }
    var tint: Color { HIGScoreColor.forCategory(recommendation) }
    var page: String? {
        guard let address = source_url ?? post_url, let url = URL(string: address),
              APIClient.origin(of: url) != nil else { return nil }
        return address
    }

    mutating func apply(_ result: ImportResult, decision: FeedDecision) {
        let gallery = result.gallery ?? decision.gallery
        if already_in_gallery != gallery { existing_image_id = nil }
        already_in_gallery = gallery
        existing_image_id = result.image_id ?? existing_image_id
        md5 = result.md5 ?? md5
        already_decided = decision.tag
    }

    var inspection: InspectedImage {
        InspectedImage(
            md5: md5 ?? "", imageID: localID.map(String.init) ?? source_id ?? id,
            gallery: localID == nil ? "" : already_in_gallery ?? "",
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
            let has_xy = false
            let rating, page: String?
            let threshold, import_score, import_std, rank, rank_std: Double?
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
            rating: rating, page: page, threshold: threshold, import_score: import_score,
            import_std: import_std, rank: rank, rank_std: rank_std
        )
        return try? JSONDecoder().decode(ExplainResultDTO.self, from: JSONEncoder().encode(details))
    }
}

private enum FeedDecision: String, Codable, Sendable {
    case accept, reject

    var gallery: String { self == .accept ? "default" : "streaming" }
    var tag: String { self == .accept ? "import" : "no_import" }
    var title: String { self == .accept ? "Импортировать" : "Отклонить" }
    var badge: String { "В \(gallery) · \(tag)" }
}

private struct ImportBody: Encodable, Sendable {
    let tokens: [String]
    let decision: FeedDecision

    func send(client: APIClient) async throws -> ImportResponse {
        // The server downloads the original and uploads it to Monbooru before replying.
        var request = URLRequest(url: client.url(path: "/api/url-feed/import"), timeoutInterval: 240)
        request.httpMethod = "POST"
        request.httpBody = try JSONEncoder().encode(self)
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        if !client.apiToken.isEmpty {
            request.setValue("Bearer \(client.apiToken)", forHTTPHeaderField: "Authorization")
        }
        let session = URLSession(configuration: .ephemeral)
        defer { session.invalidateAndCancel() }
        let (data, response) = try await session.data(for: request)
        guard let http = response as? HTTPURLResponse else {
            throw APIError(status: 0, message: "Некорректный HTTP-ответ.")
        }
        let decoder = JSONDecoder()
        guard (200..<300).contains(http.statusCode) else {
            struct Failure: Decodable { let error, message, code: String? }
            let failure = try? decoder.decode(Failure.self, from: data)
            throw APIError(
                status: http.statusCode,
                message: failure?.error ?? failure?.message ?? "Ошибка импорта (HTTP \(http.statusCode))",
                code: failure?.code
            )
        }
        return try decoder.decode(ImportResponse.self, from: data)
    }
}

private struct ImportResponse: Decodable, Sendable {
    let results: [ImportResult]
}

private struct ImportResult: Decodable, Sendable {
    let token: String
    let status: String
    let decision: String?
    let image_id: Int?
    let gallery: String?
    let md5: String?
    let error: String?
}

private struct ScanEvent: Decodable, Sendable {
    let type: String
    let item: ScannedPost?
    let threshold: Double?
    let score_mode, message: String?
    let scored, total, total_found, cached, duplicates: Int?
    let next_cursor: String?
    let has_more: Bool?
    let error: String?
}

// Older endpoints silently treated any request without a gallery as an accept.
// Only send decisions for posts from a scan that supports the decision contract.
private struct ScannedPost: Decodable, Sendable {
    private enum Keys: String, CodingKey { case already_decided, token }
    let card: UrlFeedItem

    init(from decoder: Decoder) throws {
        let fields = try decoder.container(keyedBy: Keys.self)
        guard fields.contains(.already_decided) || fields.contains(.token) else {
            throw APIError(status: 409, message: "Обновите сервер для разбора по URL.")
        }
        card = try UrlFeedItem(from: decoder)
    }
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
                    throw APIError(status: status, message: event.error ?? event.message ?? "Ошибка сканирования")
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

private struct FeedUpload: Identifiable {
    let id: String
    let label: String
    var token: String
    let decision: FeedDecision
    let general: Bool
    var error: String?

    func send(client: APIClient) async throws -> ImportResult {
        let response = try await ImportBody(tokens: [token], decision: decision).send(client: client)
        guard let result = response.results.first(where: { $0.token == token }) else {
            throw APIError(status: 200, message: "Сервер не вернул результат отправки.")
        }
        guard result.status == "imported" || result.status == "duplicate",
              result.gallery == nil || result.gallery == decision.gallery,
              result.decision == nil || result.decision == decision.rawValue else {
            throw APIError(status: 200, message: result.error ?? "Сервер не подтвердил решение.")
        }
        return result
    }
}

@MainActor @Observable
final class UrlFeedSession {
    private static let historyKey = "monlearner.urlFeed.history"
    var address = "" {
        didSet {
            if trimmedURL != scannedURL {
                stop()
                nextCursor = nil
                error = nil
            }
        }
    }
    private(set) var history = UserDefaults.standard.stringArray(forKey: historyKey) ?? []
    var focusID: String?
    var passed: Set<String> = []
    private(set) var scannedURL = ""
    private(set) var nextCursor: String?
    private(set) var loadMoreFailed = false
    private(set) var error: String?
    fileprivate private(set) var items = [UrlFeedItem]()
    fileprivate private(set) var progress: ScanEvent?
    fileprivate private(set) var operations = [FeedUpload]()
    private var scanTask: Task<Void, Never>?
    @ObservationIgnored private var uploads = [String: Task<Void, Never>]()
    @ObservationIgnored private var confirmed = [String: (ImportResult, FeedDecision)]()
    @ObservationIgnored private weak var owner: AppState?
    @ObservationIgnored private weak var sessionClient: APIClient?

    var scanning: Bool { scanTask != nil }
    var trimmedURL: String { address.trimmingCharacters(in: .whitespacesAndNewlines) }
    var canLoadMore: Bool { !scanning && nextCursor != nil && trimmedURL == scannedURL }

    // AppState calls this synchronously on every SFW nonce or connection change,
    // even if the URL tab isn't mounted. Never replay a token on another server.
    func reset(keepingGeneral: Bool = false) {
        stop()
        let sameClient = owner != nil && owner?.client === sessionClient
        if !sameClient {
            for task in uploads.values { task.cancel() }
            uploads.removeAll()
            operations.removeAll()
            confirmed.removeAll()
        } else if keepingGeneral {
            var interrupted = false
            for i in operations.indices where !operations[i].general && operations[i].error == nil {
                uploads.removeValue(forKey: operations[i].id)?.cancel()
                operations[i].error = "Отправка прервана режимом SFW."
                interrupted = true
            }
            if interrupted { owner?.showToast("Режим SFW прервал часть отправок. Проверьте очередь.", isError: true) }
            if let owner { pump(owner) }
        }
        if keepingGeneral && sameClient {
            items.removeAll { $0.rating != "general" }
            if !items.contains(where: { $0.id == focusID }) { focusID = nil }
        } else {
            items.removeAll()
            focusID = nil
        }
        passed.removeAll()
        scannedURL = ""
        nextCursor = nil
        error = nil
        loadMoreFailed = false
    }

    func stop() {
        if scanning && nextCursor != nil { loadMoreFailed = true }
        scanTask?.cancel()
        scanTask = nil
        progress = nil
    }

    func clearHistory() {
        history.removeAll()
        UserDefaults.standard.removeObject(forKey: Self.historyKey)
    }

    func scan(_ appState: AppState, more: Bool = false) {
        guard !appState.isTogglingSfw else { return }
        if more {
            guard canLoadMore else { return }
        } else {
            stop()
            let input = trimmedURL
            guard let url = URL(string: input), APIClient.origin(of: url) != nil,
                  url.user == nil, url.password == nil else {
                error = "Введите URL с http:// или https:// без логина и пароля."
                return
            }
            owner = appState
            sessionClient = appState.client
            items.removeAll()
            focusID = nil
            passed.removeAll()
            nextCursor = nil
            scannedURL = input
            history = [input] + history.filter { $0 != input }.prefix(11)
            UserDefaults.standard.set(history, forKey: Self.historyKey)
        }
        loadMoreFailed = false
        error = nil
        let request = ScanBody(url: scannedURL, cursor: nextCursor, pages: 1, sfw: appState.sfw)
        let start = items.count
        scanTask = Task { [client = appState.client, weak appState] in
            defer { if !Task.isCancelled { scanTask = nil; progress = nil } }
            var meta: ScanEvent?
            do {
                try await request.stream(client: client) { [self] event in
                    guard !Task.isCancelled else { return }
                    switch event.type {
                    case "meta":
                        meta = event
                        progress = event
                    case "progress":
                        progress = event
                    case "warning":
                        if let message = event.message { appState?.showToast(message, isError: true) }
                    case "item":
                        guard var item = event.item?.card, !request.sfw || item.rating == "general",
                              !items.contains(where: { $0.id == item.id }) else { return }
                        item.threshold = item.threshold ?? meta?.threshold
                        item.score_mode = item.score_mode ?? meta?.score_mode
                        if let (result, decision) = confirmed[item.id], item.already_decided == nil {
                            item.apply(result, decision: decision)
                        }
                        // Cached predictions may arrive ahead of earlier posts. Indices restart per page.
                        let order = item.source_index ?? .max
                        let index = items[start...].firstIndex { ($0.source_index ?? .max) > order }
                        items.insert(item, at: index ?? items.endIndex)
                    case "done":
                        nextCursor = event.has_more != false && event.next_cursor != request.cursor
                            ? event.next_cursor : nil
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

    fileprivate func enqueue(_ card: UrlFeedItem, decision: FeedDecision, appState: AppState) -> Bool {
        guard card.canImport, let token = card.uploadToken, !appState.isTogglingSfw,
              sessionClient === appState.client, !appState.sfw || card.rating == "general",
              !operations.contains(where: { $0.id == card.id }) else { return false }
        operations.append(FeedUpload(id: card.id, label: card.label, token: token,
                                     decision: decision, general: card.rating == "general"))
        pump(appState)
        return true
    }

    fileprivate func retry(_ upload: FeedUpload, appState: AppState) {
        guard !appState.isTogglingSfw, !appState.sfw || upload.general,
              let index = operations.firstIndex(where: { $0.id == upload.id && $0.error != nil }) else { return }
        operations[index].token = items.first(where: { $0.id == upload.id })?.uploadToken ?? upload.token
        operations[index].error = nil
        pump(appState)
    }

    fileprivate func dismiss(_ upload: FeedUpload) {
        operations.removeAll { $0.id == upload.id && $0.error != nil }
    }

    private func pump(_ appState: AppState) {
        guard sessionClient === appState.client else { return }
        while uploads.count < 2, let job = operations.first(where: {
            $0.error == nil && uploads[$0.id] == nil && (!appState.sfw || $0.general)
        }) {
            uploads[job.id] = Task { [client = appState.client, weak appState] in
                guard let appState, !Task.isCancelled else { return }
                defer {
                    if !Task.isCancelled {
                        uploads[job.id] = nil
                        pump(appState)
                    }
                }
                do {
                    let result = try await job.send(client: client)
                    guard !Task.isCancelled, client === appState.client else { return }
                    confirmed[job.id] = (result, job.decision)
                    if let index = items.firstIndex(where: { $0.id == job.id }) {
                        items[index].apply(result, decision: job.decision)
                    }
                    operations.removeAll { $0.id == job.id }
                } catch {
                    guard !Task.isCancelled, client === appState.client,
                          let index = operations.firstIndex(where: { $0.id == job.id }) else { return }
                    operations[index].error = error.localizedDescription
                    appState.showToast("\(job.label) · \(error.localizedDescription)", isError: true)
                }
            }
        }
    }
}

private enum FeedSort: String, CaseIterable {
    case score = "По Import"
    case rank = "По Rank"
    case source = "Как на сайте"
}

private enum FeedFilter: String, CaseIterable {
    case all = "Все"
    case recommended = "Рекомендуемые"
    case uncertain = "Сомнение"
    case rejected = "Не рекомендовано"

    func matches(_ item: UrlFeedItem) -> Bool {
        switch self {
        case .all: true
        case .recommended: item.recommendation == "recommended"
        case .uncertain: item.recommendation == "uncertain"
        case .rejected: item.recommendation == "rejected"
        }
    }
}

// MARK: - Adaptive review layout

private let feedIdealWidth: CGFloat = 320

// Measure each control at its natural width. Wrap whole controls before compressing text.
private struct FeedRow: Layout {
    var spacing: CGFloat = 6

    func makeCache(subviews: Subviews) -> [CGSize] {
        subviews.map { $0.sizeThatFits(.unspecified) }
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout [CGSize]) -> CGSize {
        let width = proposal.width ?? feedIdealWidth
        return arrange(width: width.isFinite ? max(0, width) : feedIdealWidth, subviews: subviews, sizes: cache)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout [CGSize]) {
        _ = arrange(width: bounds.width, subviews: subviews, sizes: cache, origin: bounds.origin)
    }

    private func arrange(width: CGFloat, subviews: Subviews, sizes: [CGSize], origin: CGPoint? = nil) -> CGSize {
        var result = CGSize(width: width, height: 0)
        var start = 0
        while start < sizes.count {
            var end = start
            var line = CGSize.zero
            while end < sizes.count {
                let gap = end == start ? 0 : spacing
                let itemWidth = min(sizes[end].width, width)
                if end > start && line.width + gap + itemWidth > width { break }
                let height = sizes[end].width > width
                    ? subviews[end].sizeThatFits(.init(width: itemWidth, height: nil)).height : sizes[end].height
                line.width += gap + itemWidth
                line.height = max(line.height, height)
                end += 1
            }
            if let origin {
                var x = origin.x
                for index in start..<end {
                    let itemWidth = min(sizes[index].width, width)
                    let proposal = ProposedViewSize(width: itemWidth, height: nil)
                    subviews[index].place(at: CGPoint(x: x, y: origin.y + result.height + line.height / 2),
                                          anchor: .leading, proposal: proposal)
                    x += itemWidth + spacing
                }
            }
            result.height += line.height + (end < sizes.count ? 4 : 0)
            start = end
        }
        return result
    }
}

private struct FeedScore: View {
    let title: String
    let value: Double?
    let tint: Color
    var percent = false
    var threshold: Double? = nil

    private func formatted(_ number: Double) -> String {
        percent ? String(format: "%.2f%%", number * 100) : String(format: "%+.2f", number)
    }

    var body: some View {
        let score = value.map { formatted($0) }
        let spoken = (score ?? "Нет оценки") + (threshold.map { ", порог \(formatted($0))" } ?? "")
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            Text(title).foregroundStyle(.secondary)
            Text(score ?? "—").fontWeight(.semibold).monospacedDigit()
        }
        .font(.caption)
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(tint.opacity(0.13), in: Capsule())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityValue(spoken)
        .help("\(title) \(spoken)")
    }
}

@Observable @MainActor
private final class FeedSwipeState {
    var offset: CGFloat = 0
    var crossedSwipeThreshold = false

    func reset() {
        offset = 0
        crossedSwipeThreshold = false
    }
}

private struct FeedSwipeStage<Content: View>: View {
    let swipe: FeedSwipeState
    let threshold: CGFloat
    let reduceMotion: Bool
    let content: Content

    init(swipe: FeedSwipeState, threshold: CGFloat, reduceMotion: Bool, @ViewBuilder content: () -> Content) {
        self.swipe = swipe
        self.threshold = threshold
        self.reduceMotion = reduceMotion
        self.content = content()
    }

    var body: some View {
        let offset = swipe.offset
        let distance = abs(offset)
        let accepting = offset >= 0
        let badgeOpacity = distance <= 16 ? 0.0 : min(1.0, Double((distance - 16) / (threshold - 16)))

        ZStack {
            content
                .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
                .rotationEffect(.degrees(reduceMotion ? 0 : Double(offset) * 0.015))
                .offset(x: offset)
        }
        .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .overlay(alignment: .top) {
            Label(accepting ? FeedDecision.accept.badge : FeedDecision.reject.badge,
                  systemImage: accepting ? "checkmark" : "xmark")
                .font(.headline)
                .foregroundStyle(accepting ? Color.green : Color.red)
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .background(HIGColor.windowBackground, in: Capsule())
                .scaleEffect(reduceMotion ? 1 : (0.94 + 0.06 * badgeOpacity))
                .opacity(badgeOpacity)
                .padding(.top, 24)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
        .clipped()
    }
}

// Pin by source ID while scores arrive out of order. Skipped posts stay reachable
// in the strip, but aren't selected again automatically at the end of a page.
private struct FeedDeck {
    let cards: [UrlFeedItem]
    let index: Int?
    let upcoming: [UrlFeedItem]
    let busy: Set<String>
    var current: UrlFeedItem? { index.map { cards[$0] } }
    var nearEnd: Bool { cards.count - (index ?? cards.count) <= 6 }

    @MainActor init(feed: UrlFeedSession, sfw: Bool, sort: FeedSort, filter: FeedFilter, hideDecided: Bool) {
        let queued = Set(feed.operations.map(\.id))
        busy = queued
        var visible = feed.items.filter {
            (!sfw || $0.rating == "general") && filter.matches($0)
                && (!hideDecided || ($0.already_decided == nil && !queued.contains($0.id)))
        }
        switch sort {
        case .score: visible.sort { ($0.import_score ?? -.infinity) > ($1.import_score ?? -.infinity) }
        case .rank: visible.sort { ($0.rank ?? -.infinity) > ($1.rank ?? -.infinity) }
        case .source: break
        }
        cards = visible
        let passed = feed.passed
        let focused = feed.focusID
        let selected = visible.firstIndex { $0.id == focused }
            ?? visible.firstIndex { !passed.contains($0.id) }
        index = selected
        var next = [UrlFeedItem]()
        if let selected {
            for card in visible[(selected + 1)...] where !passed.contains(card.id) {
                next.append(card)
                if next.count == 3 { break }
            }
            if next.count < 3 {
                for card in visible[..<selected] where !passed.contains(card.id) {
                    next.append(card)
                    if next.count == 3 { break }
                }
            }
        }
        upcoming = next
    }
}

struct UrlFeedView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @AppStorage("monlearner.urlFeed.sort") private var sort = FeedSort.score
    @AppStorage("monlearner.urlFeed.filter") private var filter = FeedFilter.all
    @AppStorage("monlearner.urlFeed.hideDecided") private var hideDecided = true
    @AppStorage("monlearner.urlFeed.filmstrip") private var filmstripVisible = true
    @AppStorage("monlearner.urlFeed.lastURL") private var lastURL = ""
    @ViewState private var wide = false
    @ViewState private var showFilters = false
    @ViewState private var showOperations = false
    @ViewState private var showDetails = false
    @ViewState private var stripNearEnd = false
    @ViewState private var pageAnchor: String?
    @ViewState private var swipe = FeedSwipeState()
    @ViewState private var preview: (path: String, image: CGImage)?
    @ViewState private var previewError: String?
    @ViewState private var retryRevision = 0
    @FocusState private var urlFocused: Bool
    @FocusState private var viewerFocused: Bool
    #if os(macOS)
    @ViewState private var loupe = false
    #else
    private var loupe: Bool { false }
    #endif

    private static let swipeThreshold: CGFloat = 96
    private var feed: UrlFeedSession { appState.urlFeed }
    private var active: Bool {
        appState.selectedSection == .urlFeed && !appState.showingMoreRoot && !appState.isTogglingSfw
    }
    private var compact: Bool { horizontalSizeClass == .compact || verticalSizeClass == .compact }
    private var presenting: Bool {
        #if os(iOS)
        if horizontalSizeClass == .compact && appState.showInspector && !appState.suppressInspector { return true }
        #endif
        return showFilters || showDetails || showOperations
    }

    var body: some View {
        let deck = FeedDeck(feed: feed, sfw: appState.sfw, sort: sort, filter: filter, hideDecided: hideDecided)
        let card = deck.current
        let paths = active ? deck.upcoming.map(\.preview_url) : []
        let nearEnd = deck.nearEnd || (filmstripVisible && stripNearEnd)
        let anchor = card?.preview_url ?? feed.scannedURL
        let needsPage = active && feed.canLoadMore && !feed.loadMoreFailed && nearEnd && pageAnchor != anchor
        VStack(spacing: 0) {
            header(deck)
            Divider()
            if appState.isTogglingSfw {
                ProgressView().frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if let card {
                viewer(card, deck: deck)
            } else {
                emptyState(deck)
            }
            if filmstripVisible && !deck.cards.isEmpty && !appState.isTogglingSfw {
                ViewThatFits(in: .vertical) {
                    VStack(spacing: 0) {
                        Divider()
                        filmstrip(deck)
                    }
                    Color.clear.frame(height: 0)
                }
            }
        }
        .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .clipped()
        .background(HIGColor.windowBackground)
        .onGeometryChange(for: Bool.self) { $0.size.width >= 680 } action: { wide = $0 }
        .sheet(isPresented: $showFilters) { compactFilters }
        .onAppear {
            if feed.address.isEmpty && feed.scannedURL.isEmpty { feed.address = lastURL }
            inspect(card)
        }
        .onChange(of: needsPage ? feed.nextCursor : nil, initial: true) { _, cursor in
            if let cursor, cursor == feed.nextCursor {
                // Higher-scoring arrivals may all land before this card. Don't
                // walk the entire source while the same card stays on screen.
                pageAnchor = anchor
                loadMore()
            }
        }
        .onChange(of: nearEnd) { _, near in if !near { pageAnchor = nil } }
        .onChange(of: paths, initial: true) { old, new in
            let added = old == new ? new : new.filter { !old.contains($0) }
            appState.imageCache.prefetch(paths: added, maxPixelSize: 1600)
        }
        .onChange(of: card?.id, initial: true) { _, id in feed.focusID = id }
        .onChange(of: card?.inspection, initial: true) { _, _ in inspect(card) }
        .onChange(of: card?.preview_url, initial: true) { _, _ in
            previewError = nil
            preview = nil
            swipe.reset()
            showDetails = false
            focusViewer()
        }
        .onChange(of: active) { _, enabled in
            if enabled { inspect(card); focusViewer() }
        }
        .onChange(of: appState.sfwNonce) { _, _ in
            // AppState has synchronously stopped the scan and purged the image cache.
            preview = nil
            swipe.reset()
            showDetails = false
            inspect(card)
        }
        .onChange(of: presenting) { _, open in
            if open { swipe.reset() } else { focusViewer() }
        }
        .onChange(of: urlFocused) { _, editing in
            if editing { swipe.reset() }
        }
        .onChange(of: sort) { resetPosition(deck) }
        .onChange(of: filter) { resetPosition(deck) }
        .onChange(of: hideDecided) { resetPosition(deck) }
    }

    private func scan() {
        guard active else { return }
        urlFocused = false
        pageAnchor = nil
        feed.scan(appState)
        if feed.scanning { lastURL = feed.scannedURL }
    }

    private func loadMore() {
        guard active, feed.canLoadMore, !feed.loadMoreFailed else { return }
        feed.scan(appState, more: true)
    }

    private func resetPosition(_ deck: FeedDeck) {
        pageAnchor = nil
        feed.passed.removeAll()
        feed.focusID = deck.cards.first?.id
    }

    private func focusViewer() {
        if active && !urlFocused && !presenting { viewerFocused = true }
    }

    private func inspect(_ card: UrlFeedItem?, open: Bool = false) {
        guard active else { return }
        guard let card, !appState.sfw || card.rating == "general" else {
            appState.clearInspector()
            return
        }
        let image = card.inspection
        guard open || appState.inspectedImage != image else { return }
        if card.localID != nil {
            appState.inspect(image, openPanel: open)
        } else {
            appState.inspect(image, openPanel: open, feedDetails: card.details)
        }
    }

    @ViewBuilder private func emptyState(_ deck: FeedDeck) -> some View {
        if feed.scanning {
            let progress = feed.progress
            let total = progress?.total ?? progress?.total_found ?? 0
            ProgressView(total > 0 ? "Оценено \(progress?.scored ?? 0) / \(total)" : "Загружаю карточки…")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if feed.canLoadMore && !feed.loadMoreFailed {
            HIGEmptyState("Нет карточек на странице", symbol: "photo.on.rectangle",
                          actionTitle: "Загрузить ещё") { loadMore() }
        } else if !deck.cards.isEmpty {
            HIGEmptyState("Карточек больше нет", symbol: "checkmark.circle",
                          message: "Можно вернуться к просмотренным карточкам.",
                          actionTitle: "С начала") { resetPosition(deck) }
        } else if feed.scannedURL.isEmpty && feed.items.isEmpty {
            HIGEmptyState("Импорт по URL", symbol: "link.badge.plus",
                          message: "Вставьте ссылку на пост, галерею или результаты поиска.")
        } else {
            HIGEmptyState("Нет карточек для разбора", symbol: "checkmark.circle",
                          message: "Измените фильтры или отсканируйте другой URL.")
        }
    }

    // MARK: - Header

    private func header(_ deck: FeedDeck) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            if wide {
                HStack(spacing: 6) {
                    urlField
                    addressTools
                }
                .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: .infinity)
            } else {
                urlField
                FeedRow(spacing: 6) { addressTools }
            }
            if let error = feed.error {
                Text(error).font(.callout).foregroundStyle(.red).lineLimit(3).textSelection(.enabled)
            }
            if feed.loadMoreFailed && feed.canLoadMore {
                Button("Повторить загрузку", systemImage: "arrow.clockwise") {
                    feed.scan(appState, more: true)
                }
                .controlSize(.small)
            }
            if let card = deck.current, let index = deck.index, !appState.isTogglingSfw {
                if verticalSizeClass == .compact {
                    FeedRow {
                        forecast(card)
                        metadata(card, position: index + 1, total: deck.cards.count)
                    }
                } else {
                    FeedRow { forecast(card) }
                    FeedRow { metadata(card, position: index + 1, total: deck.cards.count) }
                }
            }
        }
        .padding(.horizontal, compact ? 8 : 12)
        .padding(.vertical, compact ? 4 : 8)
        .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: .infinity, alignment: .leading)
    }

    private var urlField: some View {
        @Bindable var session = feed
        return HStack(spacing: 4) {
            TextField("URL Danbooru, Pixiv, Gelbooru…", text: $session.address)
                .textFieldStyle(.roundedBorder)
                .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: .infinity)
                .focused($urlFocused)
                .autocorrectionDisabled()
                #if os(iOS)
                .textInputAutocapitalization(.never)
                .keyboardType(.URL)
                .submitLabel(.search)
                #endif
                .onSubmit { scan() }
            if !feed.address.isEmpty {
                Button("Очистить URL", systemImage: "xmark.circle.fill") {
                    feed.address = ""
                    lastURL = ""
                    urlFocused = true
                }
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .foregroundStyle(.secondary)
                .help("Очистить URL")
            }
        }
        .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: .infinity)
    }

    @ViewBuilder private var addressTools: some View {
        Menu("Источники", systemImage: "globe") {
            Section("Danbooru · General") {
                preset("Популярное", tags: "order:score")
                preset("Пейзажи", tags: "landscape")
                preset("Архитектура", tags: "architecture")
                preset("Новые посты", tags: "")
            }
            if !feed.history.isEmpty {
                Menu("Недавние URL", systemImage: "clock.arrow.circlepath") {
                    ForEach(feed.history, id: \.self) { url in
                        Button { feed.address = url } label: { Text(verbatim: url).lineLimit(1) }
                    }
                    Divider()
                    Button("Очистить историю", role: .destructive) { feed.clearHistory() }
                }
            }
        }
        .labelStyle(.iconOnly)
        .menuIndicator(.hidden)
        .help("Источники и недавние URL")

        Button {
            if feed.scanning { feed.stop() } else { scan() }
        } label: {
            if feed.scanning {
                HStack(spacing: 5) {
                    ProgressView().controlSize(.small)
                    Image(systemName: "stop.fill")
                }.accessibilityLabel("Остановить сканирование")
            } else {
                Text("Сканировать").lineLimit(1)
            }
        }
        .higGlassButton(prominent: true)
        .tint(feed.scanning ? .red : .accentColor)
        .disabled(!feed.scanning && (feed.trimmedURL.isEmpty || !active))
        .help(feed.scanning ? "Остановить сканирование" : "Сканировать")

        if feed.canLoadMore {
            Button {
                feed.scan(appState, more: true)
            } label: {
                Label("Ещё", systemImage: "plus")
                    .lineLimit(1)
            }
            .higGlassButton()
            .disabled(!active)
            .help("Загрузить следующую страницу")
        }

        if compact {
            Button { showFilters = true } label: {
                Label("Фильтры", systemImage: "line.3.horizontal.decrease.circle")
                    .labelStyle(.iconOnly)
                    .frame(minWidth: 44, minHeight: 44)
            }.buttonStyle(.borderless)
        } else {
            Menu("Фильтры", systemImage: "line.3.horizontal.decrease.circle") { filterFields }
                .pickerStyle(.menu)
                .labelStyle(.iconOnly)
                .menuIndicator(.hidden)
                .help("Фильтры и сортировка")
        }
        operationsPill
    }

    private func preset(_ title: String, tags: String) -> some View {
        Button(title) {
            feed.address = "https://danbooru.donmai.us/posts?tags=rating:g" + (tags.isEmpty ? "" : "+" + tags)
            scan()
        }
    }

    @ViewBuilder private var filterFields: some View {
        Picker("Сортировка", selection: $sort) {
            ForEach(FeedSort.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        Picker("Прогноз", selection: $filter) {
            ForEach(FeedFilter.allCases, id: \.self) { Text($0.rawValue).tag($0) }
        }
        Toggle("Скрыть разобранные", isOn: $hideDecided)
        Toggle("Миниатюры", systemImage: "filmstrip", isOn: $filmstripVisible)
    }

    private var compactFilters: some View {
        NavigationStack {
            Form { filterFields }
                .pickerStyle(.menu)
                .navigationTitle("Фильтры")
                .toolbar {
                    ToolbarItem(placement: .confirmationAction) {
                        Button("Готово") { showFilters = false }
                    }
                }
        }
        .presentationDetents([.medium, .large])
    }

    @ViewBuilder private func forecast(_ card: UrlFeedItem) -> some View {
        FeedScore(title: "Import", value: card.import_score, tint: card.tint,
                  percent: card.score_mode == "classification", threshold: card.threshold)
        FeedScore(title: "Rank", value: card.rank, tint: .indigo)
        switch card.recommendation {
        case "recommended": MetricPill("Рекомендую", tint: card.tint, monospaced: false)
        case "uncertain": MetricPill("Сомнение", tint: card.tint, monospaced: false)
        case "rejected": MetricPill("Пропустить", tint: card.tint, monospaced: false)
        default: Image(systemName: "minus.circle").foregroundStyle(.secondary).accessibilityLabel("Нет прогноза")
        }
    }

    @ViewBuilder private func metadata(_ card: UrlFeedItem, position: Int, total: Int) -> some View {
        Group {
            Text(card.label).fontWeight(.medium).lineLimit(1)
            if let rating = card.rating {
                MetricPill(rating, tint: HIGScoreColor.forRating(rating), monospaced: false)
            }
            if !card.canImport {
                MetricPill("Нет оригинала", tint: .orange, monospaced: false)
            } else if let operation = feed.operations.first(where: { $0.id == card.id }) {
                MetricPill(operation.error == nil ? "В очереди" : "Ошибка", tint: operation.error == nil ? .blue : .red)
            } else if let gallery = card.already_in_gallery {
                MetricPill("В \(gallery)", tint: .blue, monospaced: false)
            } else if let decision = card.already_decided {
                MetricPill(decision == "import" ? "В default" : "В streaming", tint: .blue, monospaced: false)
            }
            Button { showDetails = true } label: {
                Label("Сведения об изображении", systemImage: "info.circle")
                    .labelStyle(.iconOnly)
                    .font(.body)
                    .frame(minWidth: compact ? 44 : 22, minHeight: compact ? 44 : 20)
            }
            .buttonStyle(.borderless)
            .help("Оценки, теги и источник")
            .popover(isPresented: $showDetails) { details(card) }
            HStack(spacing: 4) {
                Text("\(position) / \(total)").foregroundStyle(.secondary)
                if feed.scanning { ProgressView().controlSize(.small) }
            }
        }
        .font(.caption.monospacedDigit())
    }

    private func details(_ card: UrlFeedItem) -> some View {
        let groups = card.tags?.groups ?? [:]
        let percent = card.score_mode == "classification"
        return ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text([card.source, card.label].compactMap { $0 }.joined(separator: " ")).font(.headline)
                if let title = card.title { Text(title) }
                if let width = card.width, let height = card.height {
                    Text(verbatim: "\(width) × \(height)").foregroundStyle(.secondary)
                }
                if let threshold = card.threshold {
                    Text(percent ? String(format: "Порог %.2f%%", threshold * 100) : String(format: "Порог %+.2f", threshold))
                }
                if let std = card.import_std {
                    Text(percent ? String(format: "Import ±%.2f%%", std * 100) : String(format: "Import ±%.2f", std))
                }
                if let std = card.rank_std { Text(String(format: "Rank ±%.2f", std)) }
                if let page = card.page {
                    Button { appState.openExternalURL(page) } label: {
                        Text(verbatim: page).multilineTextAlignment(.leading)
                    }.buttonStyle(.borderless)
                }
                if let artist = card.artist, groups["artist"] == nil {
                    Text("Художник · \(artist)")
                }
                ForEach(groups.keys.sorted(), id: \.self) { category in
                    let names = groups[category] ?? []
                    if !names.isEmpty {
                        Text(category).font(.caption.weight(.semibold)).foregroundStyle(.secondary)
                        Text(names.joined(separator: ", "))
                    }
                }
            }
            .font(.callout.monospacedDigit())
            .textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
        }
        .frame(idealWidth: 300, maxWidth: 340, idealHeight: 260, maxHeight: 380)
        .presentationDetents([.medium, .large])
    }

    // MARK: - Background operations

    private var operationsPill: some View {
        let failed = feed.operations.filter { $0.error != nil }.count
        let pending = feed.operations.count - failed
        return Button { showOperations.toggle() } label: {
            HStack(spacing: 5) {
                Text("Очередь · \(pending)")
                if failed > 0 {
                    Text("\(failed)").foregroundStyle(.white)
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(.red, in: Capsule())
                }
            }
            .lineLimit(1)
            .font(.callout.monospacedDigit().weight(.medium))
        }
        .buttonStyle(.bordered)
        .buttonBorderShape(.capsule)
        .accessibilityLabel("В очереди \(pending), ошибок \(failed)")
        .help("Операции импорта")
        .popover(isPresented: $showOperations, arrowEdge: .bottom) {
            VStack(alignment: .leading, spacing: 10) {
                Text("Операции импорта").font(.headline)
                if feed.operations.isEmpty {
                    Label("Очередь пуста", systemImage: "checkmark.circle").foregroundStyle(.secondary)
                } else {
                    ScrollView {
                        LazyVStack(alignment: .leading, spacing: 10) {
                            ForEach(feed.operations) { operation in
                                Divider()
                                operationRow(operation)
                            }
                        }
                    }.frame(maxHeight: 340)
                }
            }
            .padding()
            .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: 350, alignment: .leading)
            .buttonStyle(.automatic)
            .presentationDetents([.medium, .large])
        }
    }

    private func operationRow(_ operation: FeedUpload) -> some View {
        let hidden = appState.sfw && !operation.general
        return VStack(alignment: .leading, spacing: 5) {
            Label(hidden ? "Скрыто режимом SFW" : "\(operation.label) · \(operation.decision.title)",
                  systemImage: operation.error == nil ? "clock" : "exclamationmark.circle")
                .font(.callout.weight(.medium))
            if let error = operation.error {
                if !hidden {
                    Text(error).font(.callout).foregroundStyle(.red)
                        .fixedSize(horizontal: false, vertical: true).textSelection(.enabled)
                }
                FeedRow {
                    Button("Повторить") { feed.retry(operation, appState: appState) }
                        .disabled(hidden || appState.isTogglingSfw)
                    Button("Скрыть") { feed.dismiss(operation) }
                }
            }
        }
    }

    // MARK: - Image and input

    private func viewer(_ card: UrlFeedItem, deck: FeedDeck) -> some View {
        let image = preview?.path == card.preview_url ? preview?.image
            : appState.imageCache.cachedImage(path: card.preview_url, maxPixelSize: 1600)
        let enabled = active && !presenting && card.canImport && image != nil && !deck.busy.contains(card.id)
        let canSwipe = enabled && !urlFocused && !loupe
        return VStack(spacing: 4) {
            FeedSwipeStage(swipe: swipe, threshold: Self.swipeThreshold, reduceMotion: reduceMotion) {
                if let image {
                    ZoomableImageView(
                        cgImage: image, loupe100: loupe,
                        onClick: { urlFocused = false; viewerFocused = true },
                        onSwipeChanged: canSwipe ? { swipeChanged($0, card: card) } : nil,
                        onSwipeEnded: canSwipe ? { swipeEnded($0, card: card, deck: deck) } : nil
                    )
                    .id(card.preview_url)
                    .accessibilityLabel("Изображение \(card.label)")
                } else if let previewError {
                    HIGEmptyState("Не удалось открыть карточку", symbol: "photo.badge.exclamationmark",
                                  message: previewError, actionTitle: "Повторить") { retryRevision += 1 }
                } else {
                    ProgressView()
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
            .higContentCard()
            .padding(.horizontal, compact ? 6 : 12)
            .padding(.top, 6)
            .task(id: "\(appState.sfwNonce)|\(retryRevision)|\(card.preview_url)") { await prepare(card) }
            .onChange(of: canSwipe) { _, enabled in if !enabled { swipe.reset() } }

            ViewThatFits(in: .horizontal) {
                if !compact { decisionBar(card, deck: deck, enabled: enabled, small: false) }
                decisionBar(card, deck: deck, enabled: enabled, small: true)
            }
            .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: .infinity)
            .fixedSize(horizontal: false, vertical: true)
            .padding(.bottom, compact ? 4 : 6)
        }
        .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .clipped()
        .focusable()
        .focusEffectDisabled()
        .focused($viewerFocused)
        .onKeyPress(keys: [.leftArrow, .rightArrow, .downArrow, "1", "2", .space, "l"], phases: .down) { key in
            guard viewerFocused, !urlFocused, !presenting, active,
                  key.modifiers.intersection([.command, .option, .control, .shift]).isEmpty else { return .ignored }
            switch key.key {
            case .leftArrow, "2":
                guard enabled else { return .ignored }
                advance(card, deck: deck, decision: .reject)
            case .rightArrow, "1":
                guard enabled else { return .ignored }
                advance(card, deck: deck, decision: .accept)
            case .downArrow, .space: advance(card, deck: deck)
            #if os(macOS)
            case "l": loupe.toggle()
            #endif
            default: return .ignored
            }
            return .handled
        }
    }

    private func prepare(_ card: UrlFeedItem) async {
        let nonce = appState.sfwNonce
        guard !appState.sfw || card.rating == "general" else { return }
        previewError = nil
        do {
            let image = try await appState.imageCache.image(path: card.preview_url, maxPixelSize: 1600)
            guard !Task.isCancelled, nonce == appState.sfwNonce else { return }
            preview = (card.preview_url, image)
        } catch {
            guard !Task.isCancelled, nonce == appState.sfwNonce else { return }
            previewError = error.localizedDescription
        }
    }

    private func swipeChanged(_ x: CGFloat, card: UrlFeedItem) {
        guard active, !urlFocused, !presenting, !loupe, card.canImport, feed.focusID == card.id else { return }
        let distance = abs(x)
        if distance >= Self.swipeThreshold && !swipe.crossedSwipeThreshold {
            swipe.crossedSwipeThreshold = true
            HIGHaptics.impact(.medium)
        }
        let overshoot = max(0, distance - Self.swipeThreshold)
        let travel = min(distance, Self.swipeThreshold) + overshoot * 0.4
        swipe.offset = (x < 0 ? -1 : 1) * min(220, travel)
    }

    private func swipeEnded(_ x: CGFloat, card: UrlFeedItem, deck: FeedDeck) {
        guard !urlFocused, !presenting, !loupe, abs(x) >= Self.swipeThreshold else {
            withAnimation(reduceMotion ? nil : HIGMotion.gentle) { swipe.reset() }
            return
        }
        swipe.reset()
        advance(card, deck: deck, decision: x > 0 ? .accept : .reject)
    }

    private func advance(_ card: UrlFeedItem, deck: FeedDeck, decision: FeedDecision? = nil) {
        guard active, !presenting, feed.focusID == card.id else { return }
        if let decision {
            guard feed.enqueue(card, decision: decision, appState: appState) else { return }
            if decision == .accept { HIGHaptics.notify(.success) } else { HIGHaptics.impact(.light) }
        } else {
            HIGHaptics.selection()
        }
        feed.passed.insert(card.id)
        feed.focusID = deck.upcoming.first?.id
        urlFocused = false
        viewerFocused = true
        swipe.reset()
    }

    // MARK: - Actions and filmstrip

    private func decisionBar(_ card: UrlFeedItem, deck: FeedDeck, enabled: Bool, small: Bool) -> some View {
        GlassActionGroup(spacing: 7) {
            Button(role: .destructive) {
                advance(card, deck: deck, decision: .reject)
            } label: {
                decisionLabel("Отклонить", symbol: "xmark", key: "←", small: small).foregroundStyle(.red)
            }
            .higGlassButton()
            .tint(.red)
            .disabled(!enabled)
            .help("В streaming с meta:no_import и meta:manual_search (2 или ←)")

            Button {
                advance(card, deck: deck)
            } label: {
                decisionLabel("Пропустить", symbol: "forward.end", key: "Space", small: small)
            }
            .higGlassButton()
            .disabled(!active || presenting)
            .help("Пропустить без решения (Пробел или ↓)")

            Button {
                advance(card, deck: deck, decision: .accept)
            } label: {
                decisionLabel("Импортировать", symbol: "checkmark", key: "→", small: small)
            }
            .higGlassButton(prominent: true)
            .tint(.green)
            .disabled(!enabled)
            .help("В default с meta:import и meta:manual_search (1 или →)")

            #if os(macOS)
            Divider().frame(height: 20)
            Button("Лупа 100%", systemImage: loupe ? "minus.magnifyingglass" : "plus.magnifyingglass") {
                loupe.toggle()
                focusViewer()
            }
            .labelStyle(.iconOnly)
            .higGlassButton()
            .tint(loupe ? Color.accentColor : nil)
            .accessibilityValue(loupe ? "Включена" : "Выключена")
            .help(loupe ? "Вписать в окно (L)" : "Лупа 100% (L)")
            #endif

            if small {
                Menu("Ещё", systemImage: "ellipsis.circle") { cardActions(card) }
                    .labelStyle(.iconOnly)
                    .menuStyle(.button)
                    .menuIndicator(.hidden)
                    .higGlassButton()
                    .frame(minHeight: compact ? 44 : 24)
            } else {
                cardActions(card).labelStyle(.iconOnly).higGlassButton()
            }
        }
        .controlSize(compact ? .large : .regular)
        .padding(4)
    }

    private func decisionLabel(_ title: String, symbol: String, key: String, small: Bool) -> some View {
        HStack(spacing: 5) {
            Image(systemName: symbol)
            if !small { Text(title).lineLimit(1) }
            #if os(macOS)
            if !small { ActionKeycap(key) }
            #endif
        }
        .frame(minHeight: compact ? 44 : nil)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
    }

    @ViewBuilder private func cardActions(_ card: UrlFeedItem) -> some View {
        Button("Инспектор", systemImage: "sidebar.trailing") {
            if feed.focusID == card.id { inspect(card, open: true) }
        }.help("Показать в инспекторе")
        Button("Открыть на сайте", systemImage: "arrow.up.right.square") {
            appState.openExternalURL(card.page)
        }
        .disabled(card.page == nil)
        .help("Открыть на сайте")
    }

    private func filmstrip(_ deck: FeedDeck) -> some View {
        ScrollViewReader { reader in
            ScrollView(.horizontal) {
                LazyHStack(spacing: 7) {
                    ForEach(deck.cards) { card in
                        let selected = card.id == deck.current?.id
                        Button {
                            urlFocused = false
                            feed.focusID = card.id
                            viewerFocused = true
                        } label: {
                            RemoteImageView(path: card.preview_url, maxPixelSize: 160, contentMode: .fill)
                                .id(card.preview_url)
                                .frame(width: 64, height: 56)
                                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                .overlay(alignment: .bottomTrailing) {
                                    Circle().fill(card.tint)
                                        .overlay(Circle().strokeBorder(.white, lineWidth: 1.5))
                                        .frame(width: 12, height: 12).padding(4)
                                }
                                .padding(2)
                                .higContentCard(selected: selected, cornerRadius: 9)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel(card.label)
                        .accessibilityAddTraits(selected ? .isSelected : [])
                        .help(card.label)
                    }
                    if feed.canLoadMore {
                        Button {
                            feed.scan(appState, more: true)
                        } label: {
                            VStack(spacing: 3) {
                                Image(systemName: "plus")
                                    .font(.callout.weight(.semibold))
                                Text("Ещё")
                                    .font(.caption2.weight(.medium))
                            }
                            .foregroundStyle(.secondary)
                            .frame(width: 64, height: 56)
                            .padding(2)
                            .higContentCard(cornerRadius: 9)
                        }
                        .buttonStyle(.plain)
                        .disabled(!active)
                        .accessibilityLabel("Загрузить ещё страницу")
                        .help("Загрузить следующую страницу")
                    }
                }
                .padding(.horizontal, 12)
            }
            .scrollIndicators(.hidden)
            .frame(minWidth: 0, idealWidth: feedIdealWidth, maxWidth: .infinity)
            .frame(height: 78)
            .onScrollGeometryChange(for: Bool.self) { geometry in
                geometry.visibleRect.maxX >= geometry.contentSize.width - 140
            } action: { _, nearEnd in
                stripNearEnd = nearEnd
            }
            .onChange(of: deck.current?.id, initial: true) { _, id in
                if let id { reader.scrollTo(id) }
            }
            .onDisappear { stripNearEnd = false }
        }
    }
}
