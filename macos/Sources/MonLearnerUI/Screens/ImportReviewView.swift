import CoreGraphics
import Foundation
import MonLearnerCore
import Observation
import SwiftUI

// An ideal-size pass must not reserve space for every thumbnail or the full toolbar.
private let reviewIdealWidth: CGFloat = 320

public struct ImportReviewView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var filters = ReviewFilters()

    public init() {}

    public var body: some View {
        // Replace the entire session, including decoded images and pending requests,
        // before displaying cards under a different SFW policy.
        Group {
            if appState.isTogglingSfw {
                ProgressView()
            } else {
                ReviewSession(filters: $filters, client: appState.client, nonce: appState.sfwNonce)
                    .id(filters)
                    .id(ObjectIdentifier(appState.client))
                    .id(appState.sfwNonce)
            }
        }
        .frame(minWidth: 0, idealWidth: reviewIdealWidth, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .clipped()
        .onChange(of: filters) { previous, current in current.saveChanges(from: previous) }
    }
}

private enum ReviewSetting: String {
    case rating, category, sort, order, trainingOnly, gallery, showFilmstrip, compactFilmstrip, loupe

    var key: String { "monlearner.importReview." + rawValue }

    func selection(default fallback: String, alternatives: [String]) -> String {
        guard let value = UserDefaults.standard.string(forKey: key), alternatives.contains(value) else {
            return fallback
        }
        return value
    }

    func flag(default fallback: Bool = false) -> Bool {
        UserDefaults.standard.object(forKey: key) as? Bool ?? fallback
    }
}

private struct ReviewFilters: Hashable {
    var rating = ReviewSetting.rating.selection(
        default: "general", alternatives: ["all", "sensitive", "questionable", "explicit", "unrated"]
    )
    var category = ReviewSetting.category.selection(default: "all", alternatives: ReviewCategory.allCases.map(\.rawValue))
    var sort = ReviewSetting.sort.selection(default: "id", alternatives: ["filesize", "recommendation", "rank", "random"])
    var order = ReviewSetting.order.selection(default: "desc", alternatives: ["asc"])
    var trainingOnly = ReviewSetting.trainingOnly.flag()
    var gallery = ReviewSetting.gallery.selection(default: "all", alternatives: ["streaming", "default"])
    var revision = 0

    func saveChanges(from previous: Self) {
        let defaults = UserDefaults.standard
        if rating != previous.rating { defaults.set(rating, forKey: ReviewSetting.rating.key) }
        if category != previous.category { defaults.set(category, forKey: ReviewSetting.category.key) }
        if sort != previous.sort { defaults.set(sort, forKey: ReviewSetting.sort.key) }
        if order != previous.order { defaults.set(order, forKey: ReviewSetting.order.key) }
        if trainingOnly != previous.trainingOnly { defaults.set(trainingOnly, forKey: ReviewSetting.trainingOnly.key) }
        if gallery != previous.gallery { defaults.set(gallery, forKey: ReviewSetting.gallery.key) }
    }

    func query(before: String?, sfw: Bool) -> [URLQueryItem] {
        // The server fixes the page size at eight and owns the multi-gallery cursor.
        var items = [
            URLQueryItem(name: "rating", value: sfw ? "general" : rating),
            URLQueryItem(name: "recommendation", value: category),
            URLQueryItem(name: "sort", value: sort)
        ]
        if sort != "random" { items.append(.init(name: "order", value: order)) }
        if trainingOnly { items.append(.init(name: "train_import_only", value: "1")) }
        if let before { items.append(.init(name: "before", value: before)) }
        return items
    }
}

enum ReviewCategory: String, Codable, CaseIterable {
    case recommended, uncertain, rejected

    var title: String {
        switch self {
        case .recommended: "Рекомендовано"
        case .uncertain: "Зона сомнения"
        case .rejected: "Отклонить"
        }
    }

    var badge: String {
        switch self {
        case .recommended: "Импорт"
        case .uncertain: "Сомнение"
        case .rejected: "Отклонить"
        }
    }

    var tint: Color { HIGScoreColor.forCategory(rawValue) }

    var direction: String {
        switch self {
        case .recommended: "arrow.up"
        case .uncertain: "minus"
        case .rejected: "arrow.down"
        }
    }
}

private struct ReviewPage: Decodable, Sendable {
    let cards: [ReviewCard]
    let before: String?
}

private struct ReviewCard: Decodable, Identifiable, Sendable {
    struct Tag: Decodable, Sendable {
        let category: String
        let name: String
    }

    struct Point: Decodable, Sendable {
        let x: Double?
        let y: Double?
    }

    let image_id: String
    let md5: String
    let gallery: String
    let sha256: String
    let phash: String?
    let training_sample: Bool
    let page: String
    let tags: [Tag]
    let point: Point?
    let recommendation: ReviewCategory?
    let import_score: Double?
    let import_score_mode: String?
    let import_std: Double?
    let std: Double?
    let rank: Double?
    let rank_std: Double?
    let threshold: Double?

    var id: String { md5 }
    var key: String { "\(image_id)/\(md5)" }
    var thumbnail: String { "/api/import-review/thumbnail/\(key)?gallery=\(gallery)" }
    var image: String { "/api/import-review/image/\(key)?gallery=\(gallery)" }
    var original: String { "/api/similar/original/\(key)?gallery=\(gallery)" }
    var rating: String? { tags.first { $0.category == "rating" }?.name }
    var generalOnly: Bool {
        let ratings = tags.filter { $0.category == "rating" }
        return !ratings.isEmpty && ratings.allSatisfy { $0.name.lowercased() == "general" }
    }

    func inspection(prediction: ReviewPrediction?) -> InspectedImage {
        InspectedImage(
            md5: md5, imageID: image_id, gallery: gallery,
            previewURL: thumbnail, originalURL: original, pageURL: page,
            rating: rating, modelScore: prediction?.value ?? import_score,
            modelRank: prediction?.rank ?? rank, sfwVerified: generalOnly
        )
    }
}

private struct ReviewPrediction: Decodable, Sendable {
    let category: ReviewCategory
    let score: Double?
    let probability: Double?
    let mode: String?
    let import_std: Double?
    let std: Double?
    let rank: Double?
    let rank_std: Double?
    let threshold: Double?
    var value: Double? { score ?? probability }
}

// Measure each control at its natural width. Wrap whole controls before compressing text.
struct FeedRow: Layout {
    var spacing: CGFloat = 6

    func makeCache(subviews: Subviews) -> [CGSize] {
        subviews.map { $0.sizeThatFits(.unspecified) }
    }

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout [CGSize]) -> CGSize {
        let width = proposal.width ?? reviewIdealWidth
        return arrange(width: width.isFinite ? max(0, width) : reviewIdealWidth, subviews: subviews, sizes: cache)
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

func feedScoreText(_ value: Double, percent: Bool = false, deviation: Bool = false) -> String {
    if percent {
        return (deviation ? "±" : "") + value.formatted(.percent.precision(.fractionLength(2)))
    }
    if deviation { return "±" + value.formatted(.number.precision(.fractionLength(2))) }
    return value.formatted(.number.sign(strategy: .always(includingZero: false)).precision(.fractionLength(2)))
}

private struct FeedScore: View {
    let title: String
    let value: Double
    let tint: Color
    var percent = false
    var threshold: Double? = nil

    var formatted: String { feedScoreText(value, percent: percent) }
    var line: String { "\(title) \(formatted)" }

    var body: some View {
        let spoken = line + (threshold.map { ", порог \(feedScoreText($0, percent: percent))" } ?? "")
        HStack(alignment: .firstTextBaseline, spacing: 4) {
            Text(title).foregroundStyle(.primary.opacity(0.84))
            Text(formatted).fontWeight(.semibold).monospacedDigit()
        }
        .font(.caption)
        // Wrap whole pills in FeedRow. A fractional digit must never move to a new line.
        .lineLimit(1)
        .fixedSize()
        .padding(.horizontal, 7)
        .padding(.vertical, 3)
        .background(tint.opacity(0.13), in: Capsule())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(spoken)
        .accessibilityAddTraits(.isStaticText)
        .help(spoken)
    }
}

// MARK: - Shared controls for the inbox and URL feed

private let feedSideWidth: CGFloat = 74
private let feedDividerThickness: CGFloat = 0.5

// Keep the native image viewer mounted when rotating; only the layout axis changes.
struct FeedStack<Content: View>: View {
    let vertical: Bool
    var spacing: CGFloat = 0
    @ViewBuilder let content: () -> Content

    var body: some View {
        let layout = vertical ? AnyLayout(VStackLayout(spacing: spacing)) : AnyLayout(HStackLayout(spacing: spacing))
        layout { content() }
    }
}

struct FeedCompactHeader<Content: View>: View {
    @Environment(\.dynamicTypeSize) private var typeSize
    let vertical: Bool
    @ViewBuilder let content: () -> Content

    var body: some View {
        let tight = vertical && typeSize.isAccessibilitySize
        FeedStack(vertical: vertical, spacing: vertical && !tight ? 8 : 4, content: content)
            // Count the divider in the leading column so the photo stays centered.
            .frame(width: vertical ? feedSideWidth - feedDividerThickness : nil)
            .padding(vertical ? .vertical : .horizontal, tight ? 4 : 8)
    }
}

struct FeedDivider: View {
    let vertical: Bool

    var body: some View {
        Rectangle()
            .fill(HIGColor.separator)
            .frame(width: vertical ? feedDividerThickness : nil, height: vertical ? nil : feedDividerThickness)
            .accessibilityHidden(true)
    }
}

struct FeedPanel: ViewModifier {
    let title: String

    func body(content: Content) -> some View {
        #if os(iOS)
        NavigationStack {
            content
                .navigationTitle(title)
                .navigationBarTitleDisplayMode(.inline)
        }
        .presentationDetents([.medium, .large])
        .presentationDragIndicator(.visible)
        #else
        content
        #endif
    }
}

struct FeedForecast: View {
    let category: ReviewCategory?
    let score: Double?
    let rank: Double?
    let percent: Bool
    let threshold: Double?
    var loading = false
    var recommendationLabel: String? = nil

    private var values: [FeedScore] {
        var result: [FeedScore] = []
        if let score {
            result.append(FeedScore(title: "Import", value: score, tint: category?.tint ?? .secondary,
                                    percent: percent, threshold: threshold))
        }
        if let rank { result.append(FeedScore(title: "Rank", value: rank, tint: .indigo)) }
        return result
    }

    @ViewBuilder private var symbol: some View {
        if let category {
            Image(systemName: "\(category.direction).circle.fill")
                .symbolRenderingMode(.palette)
                .foregroundStyle(.black, category.tint)
        } else if loading {
            ProgressView().controlSize(.small)
        } else {
            Image(systemName: "minus.circle").foregroundStyle(.secondary)
        }
    }

    private var status: String {
        recommendationLabel ?? category?.title ?? (loading ? "Загружаю прогноз" : "Нет прогноза")
    }

    var body: some View { labels(compact: false) }

    @ViewBuilder func labels(compact: Bool) -> some View {
        let scores = values
        ForEach(scores, id: \.title) { item in item }
        HStack(spacing: 4) {
            symbol
            if !compact, let category {
                Text(recommendationLabel ?? category.badge)
            } else if scores.isEmpty {
                Text(status)
            }
        }
        .font(.caption.weight(.semibold))
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(status)
        .help(status)
    }

    private func verticalSummary(_ scores: [FeedScore], pointSize: CGFloat? = nil) -> some View {
        let compactFont = pointSize.map { Font.system(size: $0) }
        return VStack(spacing: pointSize == nil ? 4 : 1) {
            symbol.font(compactFont ?? .body)
            if scores.isEmpty {
                Text(recommendationLabel ?? category?.badge ?? (loading ? "Загрузка" : "Нет\nпрогноза"))
            }
            ForEach(scores, id: \.title) { item in
                Text(item.title).foregroundStyle(.primary.opacity(0.84))
                Text(item.formatted).fontWeight(.semibold)
            }
        }
        .font((compactFont ?? .caption).monospacedDigit())
        .multilineTextAlignment(.center)
        .fixedSize()
    }

    // The full values and metadata are available in the details sheet at every type size.
    func summary(_ identity: String, vertical: Bool) -> some View {
        let scores = values
        let line = scores.isEmpty ? status : scores.map(\.line).joined(separator: "   ")
        let spoken = [identity, status] + scores.map(\.line)
        return ViewThatFits {
            if vertical {
                verticalSummary(scores)
                // Four text lines and a symbol share 119 pt on a mini with the AX toolbar.
                verticalSummary(scores, pointSize: 19)
                verticalSummary(scores, pointSize: 17)
                verticalSummary(scores).dynamicTypeSize(...DynamicTypeSize.large)
            } else {
                HStack(spacing: 7) {
                    symbol.font(.body)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(identity).foregroundStyle(.primary.opacity(0.84))
                        Text(line).fontWeight(.semibold)
                    }
                    Image(systemName: "chevron.down").foregroundStyle(.secondary)
                }
                .fixedSize()
                if scores.count > 1 {
                    HStack(spacing: 5) {
                        symbol
                        VStack(alignment: .leading, spacing: 1) {
                            ForEach(scores, id: \.title) { item in Text(item.line) }
                        }
                        .fontWeight(.semibold)
                        Image(systemName: "chevron.down").foregroundStyle(.secondary)
                    }
                    .fixedSize()
                }
                HStack(spacing: 5) {
                    symbol
                    Text(scores.first?.line ?? status).fontWeight(.semibold)
                    Image(systemName: "chevron.down").foregroundStyle(.secondary)
                }
                .fixedSize()
            }
            Image(systemName: "info.circle").font(.body)
        }
        .font(.caption.monospacedDigit())
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        .frame(minWidth: 44, maxWidth: .infinity, minHeight: 44)
        .contentShape(Rectangle())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Сведения об изображении")
        .accessibilityValue(spoken.joined(separator: ". "))
    }
}

struct FeedQueueLabel: View {
    let pending: Int
    let failed: Int
    var unavailable = false

    private var status: String {
        if unavailable { return "Очередь недоступна" }
        return "В очереди \(pending), ошибок \(failed)"
    }

    var body: some View {
        let warning = failed > 0 || unavailable
        HStack(spacing: 4) {
            if warning {
                Image(systemName: "exclamationmark.triangle.fill")
                    .symbolRenderingMode(.palette)
                    .foregroundStyle(.black, .orange)
            } else {
                Image(systemName: "tray.full").foregroundStyle(.primary)
            }
            if pending > 0 || failed > 0 {
                Text("\(failed > 0 ? failed : pending)")
                    .font(.caption.monospacedDigit().weight(.medium))
                    .foregroundStyle(.primary)
            }
        }
        .lineLimit(1)
        #if os(iOS)
        .dynamicTypeSize(...DynamicTypeSize.accessibility1)
        .frame(minWidth: 44, minHeight: 44)
        .contentShape(Rectangle())
        #endif
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Операции импорта")
        .accessibilityValue(status)
    }
}

struct FeedQueuePanel<Rows: View>: View {
    let isEmpty: Bool
    var error: String? = nil
    @ViewBuilder let rows: () -> Rows

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            #if os(macOS)
            Text("Операции импорта").font(.headline)
            #endif
            if isEmpty && error == nil {
                #if os(iOS)
                HIGEmptyState("Очередь пуста", symbol: "checkmark.circle")
                #else
                Label("Очередь пуста", systemImage: "checkmark.circle")
                    .foregroundStyle(HIGColor.detailText)
                #endif
            } else {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 10) {
                        if let error {
                            Label(error, systemImage: "exclamationmark.triangle")
                                .font(.callout)
                                .foregroundStyle(.primary)
                                .fixedSize(horizontal: false, vertical: true)
                        }
                        rows()
                    }
                }
                #if os(macOS)
                .frame(maxHeight: 340)
                #endif
            }
        }
        .padding(16)
        #if os(macOS)
        .frame(minWidth: 0, idealWidth: 350, maxWidth: 350, alignment: .leading)
        #endif
        .labelStyle(.titleAndIcon)
        .buttonStyle(.automatic)
        .modifier(FeedPanel(title: "Операции импорта"))
    }
}

struct FeedMoreMenu<Content: View>: View {
    var helpText: String = "Действия с карточкой"
    @ViewBuilder let content: () -> Content

    var body: some View {
        Menu {
            content()
        } label: {
            Label("Действия с карточкой", systemImage: "ellipsis.circle")
                .labelStyle(.iconOnly)
                #if os(iOS)
                .font(.title3.weight(.semibold))
                .foregroundStyle(.primary)
                .dynamicTypeSize(...DynamicTypeSize.accessibility1)
                .frame(minWidth: 44, minHeight: 44)
                .contentShape(Rectangle())
                #endif
        }
        .menuIndicator(.hidden)
        #if os(macOS)
        .menuStyle(.button)
        .higGlassButton()
        #else
        .buttonStyle(.borderless)
        #endif
        .fixedSize()
        .accessibilityLabel("Действия с карточкой")
        .help(helpText)
    }
}

enum FeedDecisionStyle { case shortcuts, titles, icons }

struct FeedDecisionLayout<Content: View>: View {
    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    #endif
    let vertical: Bool
    @ViewBuilder let content: (FeedDecisionStyle) -> Content

    var body: some View {
        #if os(macOS)
        ViewThatFits(in: .horizontal) {
            bar(.shortcuts)
            bar(.titles)
            bar(.icons)
        }
        .controlSize(.large)
        .padding(.horizontal, 8)
        .padding(.vertical, 7)
        #else
        let regular = horizontalSizeClass == .regular && !vertical
        ViewThatFits(in: .horizontal) {
            if regular { bar(.shortcuts) }
            if !vertical { bar(.titles) }
            // Glass button insets scale as well as the SF Symbols. Keep the
            // entire icon row within the available width at accessibility sizes.
            bar(.icons).dynamicTypeSize(...DynamicTypeSize.accessibility1)
        }
        .controlSize(.small)
        .buttonBorderShape(.roundedRectangle(radius: 17))
        .frame(maxWidth: vertical ? nil : (regular ? 720 : 510))
        .padding(vertical ? .vertical : .horizontal, 10)
        .padding(vertical ? .horizontal : .vertical, vertical ? 3 : 6)
        .frame(width: vertical ? feedSideWidth : nil)
        #endif
    }

    @ViewBuilder private func bar(_ style: FeedDecisionStyle) -> some View {
        if #available(macOS 26, iOS 26, *) {
            GlassEffectContainer(spacing: 8) { buttons(style) }
        } else {
            buttons(style)
        }
    }

    private func buttons(_ style: FeedDecisionStyle) -> some View {
        FeedStack(vertical: vertical, spacing: 8) { content(style) }
    }
}

struct FeedDecisionLabel: View {
    #if os(iOS)
    @ScaledMetric(relativeTo: .title3) var symbolHeight: CGFloat = 22
    #endif
    let title: String
    let symbol: String
    let key: String
    let style: FeedDecisionStyle
    let canDecide: Bool

    var body: some View {
        let short = symbol == "checkmark" ? "Импорт" : title
        return Group {
            #if os(macOS)
            HStack(spacing: 5) {
                if (symbol == "xmark" || symbol == "checkmark") && canDecide {
                    Image(systemName: "\(symbol).circle.fill")
                        .symbolRenderingMode(.palette)
                        .foregroundStyle(.black, symbol == "checkmark" ? Color.green : Color.red)
                } else {
                    Image(systemName: symbol)
                }
                if style != .icons {
                    Text(style == .shortcuts ? title : short)
                        .foregroundStyle(symbol == "xmark" && canDecide ? HIGColor.destructiveText : Color.primary)
                }
                if style == .shortcuts { ActionKeycap(key) }
            }
            .fixedSize()
            #else
            VStack(spacing: 2) {
                Group {
                    if symbol == "xmark" && canDecide {
                        Image(systemName: "xmark.circle.fill")
                            .symbolRenderingMode(.palette)
                            .foregroundStyle(.black, .red)
                    } else {
                        Image(systemName: symbol)
                    }
                }
                .font(.title3.weight(.semibold))
                .dynamicTypeSize(...DynamicTypeSize.accessibility1)
                // SF Symbols have different optical heights. Reserve one line above each caption.
                .frame(height: style == .icons ? nil : symbolHeight)
                if style != .icons {
                    Text(short).font(.caption.weight(.medium)).fixedSize()
                        .foregroundStyle(symbol == "checkmark" && canDecide ? Color.black : Color.primary)
                }
            }
            .foregroundStyle(symbol == "checkmark" && canDecide ? Color.black : Color.primary)
            .frame(minWidth: 44, maxWidth: .infinity, minHeight: 44)
            .contentShape(Rectangle())
            #endif
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
    }
}

struct FeedFilmstrip<Cells: View>: View {
    let vertical: Bool
    let currentID: String?
    @Binding var nearEnd: Bool
    @ViewBuilder let cells: () -> Cells

    var body: some View {
        ScrollViewReader { reader in
            ScrollView(vertical ? .vertical : .horizontal) {
                Group {
                    if vertical {
                        LazyVStack(spacing: 7) { cells() }
                    } else {
                        LazyHStack(spacing: 7) { cells() }
                    }
                }
                .padding(vertical ? .vertical : .horizontal, 10)
            }
            .scrollIndicators(.hidden)
            .frame(minWidth: 0, idealWidth: vertical ? 70 : reviewIdealWidth, maxWidth: vertical ? 70 : .infinity)
            .frame(width: vertical ? 70 : nil, height: vertical ? nil : 66)
            .onScrollGeometryChange(for: Bool.self) { [vertical] geometry in
                vertical
                    ? geometry.visibleRect.maxY >= geometry.contentSize.height - 140
                    : geometry.visibleRect.maxX >= geometry.contentSize.width - 140
            } action: { _, near in
                nearEnd = near
            }
            .onChange(of: currentID, initial: true) { _, id in
                if let id { reader.scrollTo(id) }
            }
            .onChange(of: vertical) { _, _ in
                if let currentID { reader.scrollTo(currentID, anchor: .center) }
            }
            .onDisappear { nearEnd = false }
        }
    }
}

struct FeedThumbnail: View {
    let path: String
    let selected: Bool
    let category: ReviewCategory?

    var body: some View {
        RemoteImageView(path: path, maxPixelSize: 160, contentMode: .fill)
            .id(path)
            .frame(width: 56, height: 50)
            .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
            .overlay(alignment: .bottomTrailing) {
                if let category {
                    Image(systemName: category.direction)
                        .font(.system(size: 10, weight: .bold))
                        .foregroundStyle(.white)
                        .frame(width: 14, height: 14)
                        .background(.black.opacity(0.7), in: RoundedRectangle(cornerRadius: 4))
                        .padding(3)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
            }
            .padding(2)
            .higContentCard(selected: selected, cornerRadius: 9)
            // The cropped image can extend beyond the 60 × 54 pt cell.
            // Keep both pointer and VoiceOver hit testing within its border.
            .accessibilityElement(children: .ignore)
            .contentShape([.interaction, .accessibility], Rectangle())
    }
}

private struct ReviewArenaItem: Encodable, Sendable {
    let md5: String
    let image_id: String
    let gallery: String
    let sha256: String
    let phash: String?
    let rating: String
    let source = "inbox"
}

private struct ReviewArenaResult: Decodable, Sendable {
    let added: Int
}

private struct ExpectedReview: Codable, Sendable {
    let training: Bool
    let importing: Bool
    let rejecting: Bool
    let inbox: Bool
    let default_exists: Bool
    let default_importing: Bool
    let default_rejecting: Bool

    func permits(_ card: ReviewCard) -> Bool {
        (inbox || card.training_sample) && !importing && !rejecting && !default_importing && !default_rejecting
    }
}

// A fast selection can promote the next card while its snapshot is still loading.
// Keep that request alive across the change of SwiftUI task ownership.
@MainActor
private final class ReviewSnapshots {
    private var requests: [String: Task<ExpectedReview, Error>] = [:]
    private var warmed: (id: String, flags: ExpectedReview, expires: ContinuousClock.Instant)?

    func fetch(_ card: ReviewCard, client: APIClient) async throws -> ExpectedReview {
        try Task.checkCancellation()
        if let request = requests[card.id] { return try await request.value }
        let request = Task<ExpectedReview, Error> {
            try await client.get("/api/import-outliers/decision/\(card.key)", query: [
                URLQueryItem(name: "gallery", value: card.gallery),
                URLQueryItem(name: "sha256", value: card.sha256)
            ])
        }
        requests[card.id] = request
        defer {
            if requests[card.id] == request { requests[card.id] = nil }
        }
        return try await request.value
    }

    func warm(_ card: ReviewCard, client: APIClient) async {
        guard let flags = try? await fetch(card, client: client), !Task.isCancelled else { return }
        warmed = (card.id, flags, .now + .seconds(10))
    }

    func take(for card: ReviewCard?) -> ExpectedReview? {
        defer { warmed = nil }
        guard let card, let warmed, warmed.id == card.id, warmed.expires > .now,
              warmed.flags.permits(card) else { return nil }
        return warmed.flags
    }

    func retain(current: String?, next: String?) {
        for (id, request) in requests where id != current && id != next {
            request.cancel()
            requests[id] = nil
        }
        if warmed?.id != next { warmed = nil }
    }
}

private enum ReviewDecision: String, Codable {
    case accept = "import"
    case reject
    case acceptTraining = "import_train"
    case rejectTraining = "reject_train"

    var title: String {
        switch self {
        case .accept: "Импортировать"
        case .reject: "Отклонить"
        case .acceptTraining: "Импортировать и добавить в обучение"
        case .rejectTraining: "Отклонить и добавить в обучение"
        }
    }
}

private struct QueuedDecision: Encodable, Sendable {
    let id: String
    let image_id: String
    let md5: String
    let decision: ReviewDecision
    let expected: ExpectedReview
    let training_sample: Bool
    let recommendation: ReviewCategory?
}

private struct TrainingLabel: Encodable, Sendable {
    let gallery: String
    let decision: ReviewDecision
    let expected: ExpectedReview
    let training_sample: Bool
}

private struct LabelResult: Decodable, Sendable {
    let warning: String?
}

private struct DeleteRequest: Encodable, Sendable {
    let gallery: String
    let sha256: String
}

private struct DeleteResult: Decodable, Sendable {
    let deleted: Bool
    let kept_changed_files: Bool
}

private struct OperationReceipt: Decodable, Sendable {
    let id: String
}

private struct ReviewOperation: Decodable, Identifiable, Equatable, Sendable {
    let id: String
    let image_id: String
    let md5: String
    let decision: ReviewDecision
    let status: String
    let error: String?
    let conflict: Bool
    let saved_decision: ReviewDecision?
    let retryable: Bool

    var blocksCard: Bool { !conflict || saved_decision != nil }
}

@Observable @MainActor
private final class SwipeState {
    var offset: CGFloat = 0
    var crossedSwipeThreshold = false

    func reset() {
        offset = 0
        crossedSwipeThreshold = false
    }
}

private struct SwipeCardStage<Content: View>: View {
    let swipe: SwipeState
    let threshold: CGFloat
    let reduceMotion: Bool
    let content: Content

    init(swipe: SwipeState, threshold: CGFloat, reduceMotion: Bool, @ViewBuilder content: () -> Content) {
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
            Label(accepting ? ReviewDecision.accept.title : ReviewDecision.reject.title,
                  systemImage: accepting ? "checkmark.circle.fill" : "xmark.circle.fill")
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

private struct ReviewSession: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @Binding var filters: ReviewFilters
    let client: APIClient
    let nonce: Int

    @ViewState private var cards: [ReviewCard] = []
    @ViewState private var seenCardIDs: Set<String> = []
    @ViewState private var excludedCardIDs: Set<String> = []
    @ViewState private var pendingScoreIDs: Set<String> = []
    @ViewState private var addedToArena: Set<String> = []
    @ViewState private var index = 0
    @ViewState private var before: String?
    @ViewState private var ended = false
    @ViewState private var stripNearEnd = false
    @ViewState private var pageError: String?
    @ViewState private var scores: [String: ReviewPrediction] = [:]
    @ViewState private var scoreBatches: [[ReviewCard]] = []
    @ViewState private var operations: [ReviewOperation] = []
    @ViewState private var operationsError: String?
    @ViewState private var checkedOperations = false
    @ViewState private var pollRevision = 0
    @ViewState private var showOperations = false
    @ViewState private var retrying: Set<String> = []
    @ViewState private var submitting = false
    @ViewState private var pendingDecision: QueuedDecision?
    @ViewState private var confirmingDelete = false
    #if os(macOS)
    @ViewState private var loupe = ReviewSetting.loupe.flag()
    #else
    private var loupe: Bool { false }
    #endif
    @AppStorage(ReviewSetting.showFilmstrip.key) private var regularFilmstrip = true
    @AppStorage(ReviewSetting.compactFilmstrip.key) private var compactFilmstrip = false
    @ViewState private var showFilters = false
    @ViewState private var showDetails = false
    @ViewState private var draftFilters = ReviewFilters()
    @ViewState private var swipe = SwipeState()
    @ViewState private var currentImage: CGImage?
    @ViewState private var currentImageIsOriginal = false
    @ViewState private var expected: ExpectedReview?
    @ViewState private var snapshots = ReviewSnapshots()
    @ViewState private var sendingCardID: String?
    @ViewState private var preparationError: String?
    @ViewState private var retryRevision = 0
    @FocusState private var viewerFocused: Bool

    private var compactWidth: Bool {
        #if os(iOS)
        horizontalSizeClass == .compact || verticalSizeClass == .compact
        #else
        horizontalSizeClass == .compact
        #endif
    }
    private var landscape: Bool { verticalSizeClass == .compact && current != nil }
    private var showFilmstrip: Bool { compactWidth ? compactFilmstrip : regularFilmstrip }
    private var current: ReviewCard? { cards.indices.contains(index) ? cards[index] : nil }
    private var needsPage: Bool {
        !ended && pageError == nil && ((showFilmstrip && stripNearEnd) || cards.count - index <= 5)
    }
    private var upcoming: ArraySlice<ReviewCard> { cards.dropFirst(index + 1).prefix(4) }
    private var iconButtonSize: CGFloat {
        #if os(iOS)
        44
        #else
        28
        #endif
    }
    private var active: Bool { nonce == appState.sfwNonce && !appState.isTogglingSfw && client === appState.client }
    private var visibleInApp: Bool {
        active && appState.selectedSection == .importReview && !appState.showingMoreRoot
    }
    private var readyToSubmit: Bool {
        visibleInApp && checkedOperations && currentImage != nil && expected != nil
            && !submitting && !confirmingDelete && !showOperations && !showDetails
    }
    private var canDecide: Bool { readyToSubmit && pendingDecision == nil }
    private var canSwipe: Bool { canDecide && !loupe && !showFilters }
    private static let swipeThreshold: CGFloat = 100

    var body: some View {
        FeedStack(vertical: !landscape) {
            header
            FeedDivider(vertical: landscape)
            if let card = current {
                viewer(card)
                if showFilmstrip {
                    FeedDivider(vertical: landscape)
                    filmstrip
                }
            } else if let pageError {
                HIGEmptyState("Лента недоступна", symbol: "wifi.exclamationmark",
                              message: pageError, actionTitle: "Повторить") { self.pageError = nil }
            } else if ended {
                HIGEmptyState("Карточек больше нет", symbol: "checkmark.circle",
                              message: "Обновите ленту или измените фильтры.", actionTitle: "Обновить", action: reload)
            } else {
                ProgressView("Загружаю карточки…").frame(maxWidth: .infinity, maxHeight: .infinity)
            }
        }
        .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .background(HIGColor.windowBackground)
        .sheet(isPresented: $showFilters) { compactFilters }
        .defaultFocus($viewerFocused, true)
        .task(id: pollRevision) { await pollOperations() }
        .task(id: needsPage) { await loadPages() }
        .task(id: scoreBatches.first?.first?.id) { await loadScores() }
        .onChange(of: upcoming.map(\.id), initial: true) { previous, updated in
            guard active else { return }
            snapshots.retain(current: current?.id, next: updated.first)
            let added = previous == updated ? updated : updated.filter { !previous.contains($0) }
            let paths = upcoming.filter { added.contains($0.id) }.map(\.image)
            appState.imageCache.prefetch(paths: paths, maxPixelSize: 1600)
        }
        .task(id: upcoming.first?.id) {
            guard active, let next = upcoming.first else { return }
            await snapshots.warm(next, client: client)
        }
        .onDisappear { snapshots.retain(current: nil, next: nil) }
        .onChange(of: current?.id, initial: true) { _, id in
            snapshots.retain(current: id, next: upcoming.first?.id)
            swipe.reset()
            syncInspector()
        }
        .onChange(of: canSwipe) { _, enabled in
            if !enabled { swipe.reset() }
        }
        .onChange(of: appState.selectedSection) { _, _ in syncInspector() }
        .onChange(of: appState.showingMoreRoot) { _, _ in syncInspector() }
        .onChange(of: appState.showInspector) { _, open in
            if open { syncInspector() }
        }
        #if os(macOS)
        .onChange(of: loupe) { _, enabled in
            UserDefaults.standard.set(enabled, forKey: ReviewSetting.loupe.key)
        }
        #endif
    }

    private var filterButton: some View {
        Button {
            draftFilters = filters
            showFilters = true
        } label: {
            Label("Фильтры и сортировка", systemImage: "line.3.horizontal.decrease.circle")
                .dynamicTypeSize(...DynamicTypeSize.accessibility1)
                .frame(minWidth: 44, minHeight: 44)
                .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
        .disabled(submitting || pendingDecision != nil)
    }

    private var refreshButton: some View {
        let busy = submitting || (currentImage != nil && (expected == nil || (!checkedOperations && operationsError == nil)))
        return Button(action: reload) {
            ZStack {
                Image(systemName: "arrow.clockwise").opacity(busy ? 0 : 1)
                if busy { ProgressView().controlSize(.small) }
            }
            .dynamicTypeSize(...DynamicTypeSize.accessibility1)
            .frame(minWidth: iconButtonSize, minHeight: iconButtonSize)
            .contentShape(Rectangle())
        }
        .buttonStyle(.borderless)
        .accessibilityLabel(busy ? "Обработка карточки" : "Обновить ленту")
        .help(busy ? "Обработка карточки" : "Обновить ленту")
        .disabled(busy)
    }

    private var compactFilters: some View {
        NavigationStack {
            Form {
                Section {
                    sortFields($draftFilters)
                    ratingFields($draftFilters)
                    sourceFields($draftFilters)
                }
                Toggle("Миниатюры", systemImage: "rectangle.split.3x1", isOn: $compactFilmstrip)
            }
            .pickerStyle(.menu)
            .navigationTitle("Фильтры")
            .toolbar {
                ToolbarItem(placement: .confirmationAction) {
                    Button("Готово") {
                        showFilters = false
                        filters = draftFilters
                    }
                    .disabled(submitting)
                }
            }
        }
        .presentationDetents([.medium, .large])
    }

    @ViewBuilder private var header: some View {
        if compactWidth {
            FeedCompactHeader(vertical: landscape) {
                filterButton.labelStyle(.iconOnly)
                if let card = current {
                    Button { showDetails = true } label: {
                        let identity = ["#\(card.image_id)", card.rating, card.gallery].compactMap { $0 }
                        forecast(card).summary(identity.joined(separator: " · "), vertical: landscape)
                    }
                    .buttonStyle(.plain)
                    .popover(isPresented: $showDetails) { details(card) }
                } else {
                    Spacer(minLength: 0)
                }
                operationsPill
                refreshButton
            }
        } else {
            // Keep each functional group intact. In a narrow inspector split the
            // complete image summary moves below the tools, never just the info icon.
            ViewThatFits(in: .horizontal) {
                headerLine(compact: false)
                headerLine(compact: true)
                VStack(alignment: .leading, spacing: 4) {
                    desktopTools
                    if let card = current {
                        ViewThatFits(in: .horizontal) {
                            metadata(card, compact: false)
                            metadata(card, compact: true)
                        }
                    }
                }
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .frame(minWidth: 0, idealWidth: reviewIdealWidth, maxWidth: .infinity, alignment: .leading)
        }
    }

    private func headerLine(compact: Bool) -> some View {
        HStack(spacing: 6) {
            desktopTools
            Spacer(minLength: 0)
            if let card = current { metadata(card, compact: compact) }
        }
    }

    private var desktopTools: some View {
        HStack(spacing: 6) {
            sortControls
            Menu("Фильтры", systemImage: "line.3.horizontal.decrease.circle") {
                ratingFields($filters)
                sourceFields($filters)
            }
            .pickerStyle(.menu)
            .labelStyle(.iconOnly)
            .menuIndicator(.hidden)
            .fixedSize()
            .help("Фильтры ленты")
            .disabled(submitting || pendingDecision != nil)
            Toggle(isOn: $regularFilmstrip) {
                Image(systemName: "rectangle.split.3x1")
            }
            .toggleStyle(.button)
            .accessibilityLabel("Миниатюры")
            .help(showFilmstrip ? "Скрыть миниатюры" : "Показать миниатюры")
            operationsPill
            refreshButton
        }
    }

    private func forecast(_ card: ReviewCard) -> FeedForecast {
        let prediction = scores[card.id]
        return FeedForecast(category: prediction?.category ?? card.recommendation,
                            score: prediction?.value ?? card.import_score, rank: prediction?.rank ?? card.rank,
                            percent: (prediction?.mode ?? card.import_score_mode) == "classification",
                            threshold: prediction?.threshold ?? card.threshold,
                            loading: pendingScoreIDs.contains(card.id))
    }

    @ViewBuilder private func identity(_ card: ReviewCard) -> some View {
        if let rating = card.rating {
            MetricPill(rating, tint: HIGScoreColor.forRating(rating), monospaced: false)
        }
        Text(card.gallery).font(.caption).foregroundStyle(.primary.opacity(0.78))
        if card.training_sample {
            MetricPill("Для обучения", tint: .blue, monospaced: false)
        }
    }

    private func arenaButton(_ card: ReviewCard) -> some View {
        let inArena = addedToArena.contains(card.id)
        return Button(inArena ? "В Арене" : "В Арену", systemImage: inArena ? "checkmark" : "plus") {
            ingest(card)
        }
        .disabled(!canDecide || inArena)
        .help("Добавить изображение в Арену без решения об импорте")
    }

    private func metadata(_ card: ReviewCard, compact: Bool) -> some View {
        HStack(spacing: 6) {
            HStack(spacing: 6) {
                forecast(card).labels(compact: compact)
            }
            .fixedSize(horizontal: true, vertical: false)
            Text("#\(card.image_id)").font(.caption.monospacedDigit().weight(.medium)).lineLimit(1)
            if !compact { identity(card) }
            arenaButton(card).buttonStyle(.bordered)
            Button {
                showDetails = true
            } label: {
                Label("Сведения об изображении", systemImage: "info.circle")
                    .labelStyle(.iconOnly)
                    .frame(minWidth: iconButtonSize, minHeight: iconButtonSize)
                    .contentShape(Rectangle())
            }
            .buttonStyle(.borderless)
            .help("Оценки и теги")
            .popover(isPresented: $showDetails) { details(card) }
        }
    }

    private func details(_ card: ReviewCard) -> some View {
        let prediction = scores[card.id]
        let summary = forecast(card)
        let deviation = prediction?.import_std ?? prediction?.std ?? card.import_std ?? card.std
        return ScrollView {
            VStack(alignment: .leading, spacing: 8) {
                Text("Изображение №\(card.image_id)").font(.headline)
                FeedRow { identity(card) }
                FeedRow { summary }
                if let point = card.point, point.x != nil || point.y != nil {
                    FeedRow {
                        if let x = point.x { Text("X \(feedScoreText(x))").fixedSize() }
                        if let y = point.y { Text("Y \(feedScoreText(y))").fixedSize() }
                    }
                }
                if let threshold = summary.threshold {
                    Text("Порог \(feedScoreText(threshold, percent: summary.percent))")
                }
                if let deviation, deviation > 0 {
                    Text("Import \(feedScoreText(deviation, percent: summary.percent, deviation: true))")
                }
                if let rankDev = prediction?.rank_std ?? card.rank_std, rankDev > 0 {
                    Text("Rank \(feedScoreText(rankDev, deviation: true))")
                }
                ForEach(card.tags.indices, id: \.self) { position in
                    let tag = card.tags[position]
                    if tag.category == "artist" || tag.category == "character" {
                        Text("\(tag.category):\(tag.name)").foregroundStyle(.secondary)
                    }
                }
            }
            .font(.callout.monospacedDigit())
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding()
        }
        #if os(macOS)
        .frame(idealWidth: 320, maxWidth: 360, idealHeight: 260, maxHeight: 400)
        #endif
        .modifier(FeedPanel(title: "Сведения"))
    }

    private var sortControls: some View {
        HStack(spacing: 4) { sortFields($filters).labelStyle(.iconOnly) }
            .labelsHidden()
            .disabled(submitting || pendingDecision != nil)
    }

    @ViewBuilder private func sortFields(_ selection: Binding<ReviewFilters>) -> some View {
        Picker("Сортировка", selection: selection.sort) {
            Text("По ID").tag("id")
            Text("По размеру").tag("filesize")
            Text(compactWidth ? "По Import" : "По баллу импорта").tag("recommendation")
            Text("По Rank").tag("rank")
            Text("Случайно").tag("random")
        }
        .pickerStyle(.menu)
        .help("Сортировка ленты")

        let ascending = selection.wrappedValue.order == "asc"
        Button(ascending ? "По возрастанию" : "По убыванию",
               systemImage: ascending ? "arrow.up" : "arrow.down") {
            selection.wrappedValue.order = ascending ? "desc" : "asc"
        }
        .disabled(selection.wrappedValue.sort == "random")
        .help(ascending ? "По возрастанию. Сменить на убывание" : "По убыванию. Сменить на возрастание")
    }

    @ViewBuilder private func ratingFields(_ selection: Binding<ReviewFilters>) -> some View {
        Picker("Рейтинг", selection: appState.sfw ? .constant("general") : selection.rating) {
            Text("Все рейтинги").tag("all")
            Text("General").tag("general")
            Text("Sensitive").tag("sensitive")
            Text("Questionable").tag("questionable")
            Text("Explicit").tag("explicit")
            Text("Без рейтинга").tag("unrated")
        }
        .disabled(appState.sfw)
        .help(appState.sfw ? "В режиме SFW доступен только General" : "Рейтинг")

        Picker("Прогноз", selection: selection.category) {
            Text("Все прогнозы").tag("all")
            ForEach(ReviewCategory.allCases, id: \.self) { category in
                Text(category.title).tag(category.rawValue)
            }
        }
        .help("Категория рекомендации")
    }

    @ViewBuilder private func sourceFields(_ selection: Binding<ReviewFilters>) -> some View {
        Picker("Источник", selection: selection.trainingOnly) {
            Text("Входящие").tag(false)
            Text("Для обучения").tag(true)
        }
        .help("Входящие или карточки с тегом meta:train_import")

        let trainingOnly = selection.wrappedValue.trainingOnly
        Picker("Галерея", selection: trainingOnly ? selection.gallery : .constant("streaming")) {
            Text("Все галереи").tag("all")
            Text("streaming").tag("streaming")
            Text("default").tag("default")
        }
        .disabled(!trainingOnly)
        .help(trainingOnly ? "Галерея" : "Входящие доступны только в streaming")
    }

    private func viewer(_ card: ReviewCard) -> some View {
        FeedStack(vertical: !landscape) {
            imageStage(card)
            decisionControls(card)
                .fixedSize(horizontal: landscape, vertical: !landscape)
        }
        .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .clipped()
        .focusable()
        .focusEffectDisabled()
        .focused($viewerFocused)
        .onKeyPress(keys: [.leftArrow, .rightArrow, .downArrow], phases: .down) { key in
            guard key.modifiers.intersection([.command, .control, .option, .shift]).isEmpty,
                  viewerFocused, !submitting, pendingDecision == nil, !confirmingDelete,
                  !showFilters, !showOperations, !showDetails else { return .ignored }
            switch key.key {
            case .rightArrow: submit(.accept, for: card)
            case .leftArrow: submit(.reject, for: card)
            case .downArrow: skip(card)
            default: return .ignored
            }
            return .handled
        }
        .confirmationDialog("Удалить оригинал №\(card.image_id) навсегда?",
                            isPresented: $confirmingDelete, titleVisibility: .visible, presenting: card) { target in
            Button("Удалить навсегда", role: .destructive) { delete(target) }
            Button("Отмена", role: .cancel) {}
        } message: { target in
            Text("Оригинал будет удалён из галереи \(target.gallery). Это действие нельзя отменить.")
        }
    }

    private func swipeChanged(_ deltaX: CGFloat, for card: ReviewCard) {
        guard canSwipe, current?.id == card.id else { return }
        // Keep the badge and decision threshold aligned, then resist further travel.
        let distance = abs(deltaX)
        if distance >= Self.swipeThreshold && !swipe.crossedSwipeThreshold {
            swipe.crossedSwipeThreshold = true
            HIGHaptics.impact(.medium)
        }
        let overshoot = max(0, distance - Self.swipeThreshold)
        let travel = min(distance, Self.swipeThreshold) + overshoot * 0.4
        swipe.offset = (deltaX < 0 ? -1 : 1) * min(220, travel)
    }

    private func swipeEnded(_ finalX: CGFloat, for card: ReviewCard) {
        guard current?.id == card.id else { return }
        guard canSwipe, abs(finalX) >= Self.swipeThreshold else {
            withAnimation(reduceMotion ? nil : HIGMotion.gentle) { swipe.reset() }
            return
        }
        swipe.reset()
        submit(finalX > 0 ? .accept : .reject, for: card)
    }

    private struct PreparationID: Equatable {
        let cardID: String
        let retry: Int
        let original: Bool
    }

    private func imageStage(_ card: ReviewCard) -> some View {
        SwipeCardStage(swipe: swipe, threshold: Self.swipeThreshold, reduceMotion: reduceMotion) {
            if let currentImage {
                // The native viewer fits proportionally inside its viewport and owns zoom and pan.
                ZoomableImageView(
                    cgImage: currentImage,
                    loupe100: loupe && currentImageIsOriginal,
                    onSwipeChanged: canSwipe ? { swipeChanged($0, for: card) } : nil,
                    onSwipeEnded: canSwipe ? { swipeEnded($0, for: card) } : nil
                )
                .id(card.id) // Reset native zoom and pan for a different image.
                .accessibilityLabel("Изображение №\(card.image_id)")
            } else if let preparationError {
                HIGEmptyState("Не удалось открыть карточку", symbol: "photo.badge.exclamationmark",
                              message: preparationError, actionTitle: "Повторить") {
                    retryRevision += 1
                }
            } else {
                ProgressView()
            }
        }
        .task(id: PreparationID(cardID: card.id, retry: retryRevision, original: loupe)) {
            await prepare(card)
        }
    }

    @ViewBuilder private func decisionControls(_ card: ReviewCard) -> some View {
        if let pendingDecision {
            pendingBar(pendingDecision, for: card)
        } else {
            FeedDecisionLayout(vertical: landscape) { style in
                decisionBar(card, style: style)
            }
        }
    }

    @ViewBuilder private func pendingBar(_ request: QueuedDecision, for card: ReviewCard) -> some View {
        if compactWidth {
            FeedStack(vertical: landscape, spacing: 10) {
                if submitting {
                    ProgressView().accessibilityLabel("Сохраняю решение")
                } else {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .symbolRenderingMode(.palette)
                        .foregroundStyle(.black, .orange)
                        .accessibilityLabel("Не подтверждено · \(request.decision.title)")
                    if !landscape {
                        VStack(alignment: .leading, spacing: 2) {
                            Text("Не подтверждено").font(.callout.weight(.medium))
                            Text(request.decision.title).font(.caption)
                        }
                        .accessibilityHidden(true)
                    }
                    Button { submit(request.decision, for: card) } label: {
                        Label("Повторить", systemImage: "arrow.clockwise")
                            .frame(minWidth: 44, minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .accessibilityHint(request.decision.title)
                    .disabled(!readyToSubmit)
                    Button(action: reload) {
                        Label("Обновить ленту", systemImage: "arrow.triangle.2.circlepath")
                            .frame(minWidth: 44, minHeight: 44)
                            .contentShape(Rectangle())
                    }
                    .accessibilityHint("Сверить состояние с сервером без повторной отправки")
                }
            }
            .labelStyle(.iconOnly)
            .padding(8)
        } else {
            FeedRow(spacing: 8) {
                if submitting {
                    ProgressView().controlSize(.small)
                    Text("Сохраняю решение…")
                } else {
                    Text("Не подтверждено · \(request.decision.title)")
                    Button("Повторить") { submit(request.decision, for: card) }.disabled(!readyToSubmit)
                    Button("Обновить ленту", action: reload)
                        .help("Сверить состояние с сервером без повторной отправки")
                }
            }
            .padding(10)
        }
    }

    private func trainingActions(_ card: ReviewCard) -> some View {
        Group {
            Button(compactWidth ? "С импортом" : ReviewDecision.acceptTraining.title,
                   systemImage: compactWidth ? "tray.and.arrow.down" : "checkmark") {
                submit(.acceptTraining, for: card)
            }
            .accessibilityLabel(ReviewDecision.acceptTraining.title)
            Button(compactWidth ? "С отказом" : ReviewDecision.rejectTraining.title,
                   systemImage: "xmark", role: .destructive) {
                submit(.rejectTraining, for: card)
            }
            .accessibilityLabel(ReviewDecision.rejectTraining.title)
        }
        .disabled(!canDecide)
    }

    private func decisionBar(_ card: ReviewCard, style: FeedDecisionStyle) -> some View {
        let compact = style != .shortcuts
        return Group {
            Button(role: .destructive) {
                submit(.reject, for: card)
            } label: {
                decisionLabel("Отклонить", symbol: "xmark", key: "←", style: style)
            }
            .keyboardShortcut("2", modifiers: [])
            .higGlassButton()
            .disabled(!canDecide)
            .help("Отклонить импорт (2 или ←)")

            Button {
                skip(card)
            } label: {
                decisionLabel("Пропустить", symbol: "forward.end", key: "Space", style: style)
            }
            .keyboardShortcut(.space, modifiers: [])
            .higGlassButton()
            .disabled(submitting || confirmingDelete || showOperations || showDetails || showFilters)
            .help("Пропустить без решения (Пробел или ↓)")

            Button {
                submit(.accept, for: card)
            } label: {
                decisionLabel("Импортировать", symbol: "checkmark", key: "→", style: style)
            }
            .keyboardShortcut("1", modifiers: [])
            #if os(macOS)
            .higGlassButton()
            #else
            .higGlassButton(prominent: true)
            .tint(.green)
            #endif
            .disabled(!canDecide)
            .help("Импортировать (1 или →)")

            FeedMoreMenu(helpText: compact ? "Другие действия" : "Решения с обучением") {
                if compactWidth {
                    arenaButton(card)
                    Section("Добавить в обучение") { trainingActions(card) }
                } else {
                    trainingActions(card)
                }
                if compact {
                    Divider()
                    cardActions(card)
                }
            }
            #if os(iOS)
            .menuOrder(compactWidth ? .fixed : .automatic)
            #endif
            .disabled(!compact && !canDecide)

            #if os(macOS)
            Divider().frame(height: 20)
            Button("Лупа 100%", systemImage: loupe ? "minus.magnifyingglass" : "plus.magnifyingglass") {
                loupe.toggle()
            }
            .labelStyle(.iconOnly)
            .keyboardShortcut("l", modifiers: [])
            .higGlassButton()
            .tint(loupe ? Color.accentColor : nil)
            .accessibilityValue(loupe ? "Включена" : "Выключена")
            .disabled(currentImage == nil)
            .help(loupe ? "Вписать в окно (L)" : "Лупа 100% (L)")
            #endif

            if !compact {
                #if os(iOS)
                Divider().frame(height: 20)
                #endif
                cardActions(card)
                    .labelStyle(.iconOnly)
                    .higGlassButton()
                    #if os(iOS)
                    .controlSize(.large)
                    #endif
            }
        }
    }

    @ViewBuilder private func cardActions(_ card: ReviewCard) -> some View {
        Button("Инспектор", systemImage: "sidebar.trailing") {
            guard visibleInApp, current?.id == card.id else { return }
            appState.inspect(inspection(card))
        }
        .help("Показать в инспекторе")

        Button("Открыть в Monbooru", systemImage: "arrow.up.right.square") {
            appState.openExternalURL(card.page)
        }
        .help("Открыть в Monbooru")

        Divider().frame(height: 20)
        Button("Удалить", systemImage: "trash", role: .destructive) { confirmingDelete = true }
            .tint(.red)
            .disabled(!canDecide)
            .help("Удалить оригинал…")
    }

    private func decisionLabel(
        _ title: String, symbol: String, key: String, style: FeedDecisionStyle
    ) -> some View {
        FeedDecisionLabel(title: title, symbol: symbol, key: key, style: style, canDecide: canDecide)
    }

    private var filmstrip: some View {
        FeedFilmstrip(vertical: landscape, currentID: current?.id, nearEnd: $stripNearEnd) {
            ForEach(cards) { card in
                let selected = card.id == current?.id
                let category = scores[card.id]?.category ?? card.recommendation
                Button {
                    if let position = cards.firstIndex(where: { $0.id == card.id }) {
                        select(position)
                    }
                } label: {
                    FeedThumbnail(path: card.thumbnail, selected: selected, category: category)
                }
                .buttonStyle(.plain)
                .accessibilityLabel("#\(card.image_id) · \(category?.title ?? "Нет прогноза")")
                .accessibilityAddTraits(selected ? .isSelected : [])
                .help("#\(card.image_id) · \(category?.title ?? "Нет прогноза")")
            }
            if let pageError {
                Button { self.pageError = nil } label: {
                    Label("Повторить загрузку", systemImage: "arrow.clockwise")
                        .labelStyle(.iconOnly)
                        .frame(width: 44, height: 44)
                }
                .help(pageError)
            }
        }
        .disabled(submitting || confirmingDelete || pendingDecision != nil)
        .overlay(alignment: landscape ? .bottom : .trailing) {
            if needsPage {
                ProgressView().controlSize(.small).padding(6)
                    .background(HIGColor.controlBackground, in: Circle())
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
    }

    private var operationsPill: some View {
        let pending = operations.filter { $0.status == "pending" }.count
        let failed = operations.filter { $0.status == "failed" }.count
        return Button { showOperations.toggle() } label: {
            FeedQueueLabel(pending: pending, failed: failed, unavailable: operationsError != nil)
        }
        #if os(iOS)
        .buttonStyle(.borderless)
        #else
        .buttonStyle(.bordered)
        .buttonBorderShape(.capsule)
        #endif
        .help("Операции импорта")
        .popover(isPresented: $showOperations, arrowEdge: .bottom) {
            FeedQueuePanel(isEmpty: operations.isEmpty, error: operationsError) {
                ForEach(operations) { operation in
                    Divider()
                    operationRow(operation)
                }
            }
        }
    }

    private func operationRow(_ operation: ReviewOperation) -> some View {
        let failed = operation.status == "failed"
        return VStack(alignment: .leading, spacing: 5) {
            HStack {
                Image(systemName: failed ? "exclamationmark.circle" : "clock")
                    .foregroundStyle(failed ? HIGColor.destructiveText : Color.secondary)
                Text("#\(operation.image_id) · \(operation.decision.title)")
                    .font(.callout.weight(.medium))
                Spacer()
                if retrying.contains(operation.id) { ProgressView().controlSize(.mini) }
            }
            if let error = operation.error {
                Text(error).font(.callout).foregroundStyle(HIGColor.detailText).fixedSize(horizontal: false, vertical: true)
            }
            if let saved = operation.saved_decision {
                Text("Ранее сохранено решение «\(saved.title)».").font(.caption)
            } else if failed && !operation.retryable {
                Text("Требуется ручная проверка файлов в Monbooru.").font(.caption)
            } else if failed && operation.conflict {
                Button("Обновить ленту", action: reload).disabled(submitting)
            } else if failed {
                Button("Повторить") { retry(operation) }
                    .disabled(!checkedOperations || retrying.contains(operation.id))
            }
        }
    }

    // MARK: - Feed and selection

    private func reload() {
        filters.revision += 1
    }

    private func loadPages() async {
        // A page can be empty after server-side filtering and still have a successor.
        while active && !Task.isCancelled && needsPage {
            do {
                let page: ReviewPage = try await client.get(
                    "/api/import-review", query: filters.query(before: before, sfw: appState.sfw)
                )
                guard active, !Task.isCancelled else { return }
                let batch = page.cards.filter { card in
                    if appState.sfw && !card.generalOnly { return false }
                    // The inbox is streaming-only. Training pages merge both galleries
                    // under one cursor, so filter before deduplication and prefetch.
                    if filters.trainingOnly && filters.gallery != "all" && card.gallery != filters.gallery {
                        return false
                    }
                    return !excludedCardIDs.contains(card.id) && seenCardIDs.insert(card.id).inserted
                }
                ended = page.before == nil || page.before == before
                before = page.before
                cards.append(contentsOf: batch)
                // Sorting by saved score must preserve the prediction used for ordering.
                if !batch.isEmpty && filters.sort != "recommendation" && filters.sort != "rank" {
                    pendingScoreIDs.formUnion(batch.map(\.id))
                    scoreBatches.append(batch)
                }
            } catch {
                if active && !Task.isCancelled { pageError = error.localizedDescription }
                return
            }
        }
    }

    private func loadScores() async {
        guard let batch = scoreBatches.first else { return }
        // IDs are gallery-local. The non-streaming response combines all detailed updates.
        for (gallery, group) in Dictionary(grouping: batch, by: \.gallery) {
            guard active, !Task.isCancelled else { return }
            var query = group.map { URLQueryItem(name: "id", value: $0.image_id) }
            query.append(.init(name: "gallery", value: gallery))
            query.append(.init(name: "details", value: "1"))
            let result: [String: ReviewPrediction]? = try? await client.get(
                "/api/import-review/recommendations", query: query
            )
            guard active, !Task.isCancelled else { return }
            for card in group where seenCardIDs.contains(card.id) {
                pendingScoreIDs.remove(card.id)
                scores[card.id] = result?[card.image_id]
            }
            if let card = current, group.contains(where: { $0.id == card.id }),
               let inspected = appState.inspectedImage, inspected.md5 == card.md5,
               inspected.gallery == card.gallery, inspected.imageID == card.image_id {
                syncInspector()
            }
        }
        scoreBatches.removeFirst()
    }

    private func prepare(_ card: ReviewCard) async {
        guard active, !Task.isCancelled, current?.id == card.id else { return }
        preparationError = nil
        let loadOriginal = loupe
        let needsImage = currentImage == nil || currentImageIsOriginal != loadOriginal
        guard needsImage || expected == nil else { return }
        do {
            async let state = expected == nil ? snapshots.fetch(card, client: client) : nil
            if needsImage {
                do {
                    let decoded = try await appState.imageCache.image(
                        path: loadOriginal ? card.original : card.image,
                        maxPixelSize: loadOriginal ? nil : 1600
                    )
                    guard active, !Task.isCancelled, current?.id == card.id else { return }
                    currentImageIsOriginal = loadOriginal
                    currentImage = decoded
                } catch {
                    #if os(macOS)
                    if loadOriginal {
                        guard active, !Task.isCancelled, current?.id == card.id else { return }
                        loupe = false
                        appState.showToast("Оригинал недоступен. Лупа выключена.", isError: true)
                        return
                    }
                    #endif
                    throw error
                }
            }
            guard let flags = try await state, active, !Task.isCancelled, current?.id == card.id else { return }
            guard flags.permits(card) else {
                remove([card.id])
                return
            }
            expected = flags
        } catch {
            guard active, !Task.isCancelled, current?.id == card.id else { return }
            currentImage = nil
            preparationError = error.localizedDescription
        }
    }

    private func inspection(_ card: ReviewCard) -> InspectedImage {
        card.inspection(prediction: scores[card.id])
    }

    private func syncInspector() {
        guard visibleInApp else { return }
        if let current {
            let item = inspection(current)
            if appState.inspectedImage != item { appState.inspect(item, openPanel: false) }
        } else if appState.inspectedImage != nil {
            appState.clearInspector()
        }
    }

    private func select(_ position: Int) {
        guard position != index, cards.indices.contains(position) else { return }
        index = position
        resetSelection()
    }

    private func resetSelection() {
        // Install a cache hit in the selection transaction, without a frame of progress UI.
        currentImage = current.flatMap { card in
            appState.imageCache.cachedImage(path: loupe ? card.original : card.image, maxPixelSize: loupe ? nil : 1600)
        }
        currentImageIsOriginal = loupe && currentImage != nil
        expected = snapshots.take(for: current)
        preparationError = nil
        confirmingDelete = false
        showDetails = false
        pendingDecision = nil
    }

    private func remove(_ ids: Set<String>) {
        guard !ids.isEmpty else { return }
        excludedCardIDs.formUnion(ids)
        let removed = seenCardIDs.intersection(ids)
        guard !removed.isEmpty else { return }
        seenCardIDs.subtract(removed)
        pendingScoreIDs.subtract(removed)
        let selected = current?.id
        let prior = cards.prefix(index).count { removed.contains($0.id) }
        cards.removeAll { removed.contains($0.id) }
        for id in removed { scores[id] = nil }
        index = min(index - prior, max(0, cards.count - 1))
        if current?.id != selected { resetSelection() }
    }

    private func skip(_ card: ReviewCard) {
        // There is no "skip" decision. Keep this hash out of the current session only.
        guard current?.id == card.id, !submitting, pendingDecision == nil, !confirmingDelete,
              !showOperations, !showDetails, !showFilters else { return }
        remove([card.id])
    }

    // MARK: - Mutations and operations

    private func ingest(_ card: ReviewCard) {
        guard canDecide, current?.id == card.id, !addedToArena.contains(card.id) else { return }
        let item = ReviewArenaItem(md5: card.md5, image_id: card.image_id, gallery: card.gallery,
                                   sha256: card.sha256, phash: card.phash, rating: card.rating ?? "unknown")
        submitting = true
        Task {
            defer { submitting = false }
            do {
                let result: ReviewArenaResult = try await client.post("/api/arena/ingest", body: ["items": [item]])
                guard active else { return }
                guard result.added == 0 || result.added == 1 else {
                    throw APIError(status: 200, message: "Сервер не подтвердил добавление в Арену.")
                }
                addedToArena.insert(card.id)
                appState.showToast(result.added == 1 ? "Добавлено в Арену" : "Уже в Арене")
            } catch {
                if active { appState.showToast(error.localizedDescription, isError: true) }
            }
        }
    }

    private func submit(_ decision: ReviewDecision, for card: ReviewCard) {
        guard readyToSubmit, current?.id == card.id, let expected else { return }
        if let pendingDecision {
            guard pendingDecision.md5 == card.md5, pendingDecision.decision == decision else { return }
        }
        // Reuse the full payload, even if a prediction arrived after the first attempt.
        let request = card.gallery == "default" ? nil : pendingDecision ?? QueuedDecision(
            id: UUID().uuidString.lowercased(), image_id: card.image_id, md5: card.md5,
            decision: decision, expected: expected, training_sample: card.training_sample,
            recommendation: scores[card.id]?.category ?? card.recommendation
        )
        submitting = true
        sendingCardID = card.id
        // Keep the original in the feed until the receipt arrives, so a failed POST
        // can restore the exact card and retry payload. Only one write is in flight.
        if pendingDecision == nil, index + 1 < cards.count { select(index + 1) }
        Task {
            defer {
                sendingCardID = nil
                submitting = false
            }
            do {
                if let request {
                    let receipt: OperationReceipt = try await client.post("/api/import-review/operations", body: request)
                    guard receipt.id == request.id else {
                        throw APIError(status: 200, message: "Сервер не подтвердил запись решения.")
                    }
                } else {
                    // The operations worker always reads streaming. Samples already
                    // in default are labelled in place, just as in the web client.
                    let body = TrainingLabel(gallery: card.gallery, decision: decision,
                                             expected: expected, training_sample: card.training_sample)
                    let result: LabelResult = try await client.post("/api/import-review/decision/\(card.key)", body: body)
                    if let warning = result.warning, active { appState.showToast(warning, isError: true) }
                }
                guard active else { return }
                switch decision {
                case .accept, .acceptTraining:
                    HIGHaptics.notify(.success)
                case .reject, .rejectTraining:
                    HIGHaptics.impact(.light)
                }
                remove([card.id])
                pollRevision += 1
            } catch {
                guard active else { return }
                if let original = cards.firstIndex(where: { $0.id == card.id }) {
                    select(original)
                    pendingDecision = request
                }
                checkedOperations = false
                appState.showToast(error.localizedDescription, isError: true)
                pollRevision += 1
            }
        }
    }

    private func delete(_ card: ReviewCard) {
        guard active, checkedOperations, current?.id == card.id, expected != nil,
              !submitting, pendingDecision == nil else { return }
        submitting = true
        Task {
            defer { submitting = false }
            do {
                let body = DeleteRequest(gallery: card.gallery, sha256: card.sha256)
                let result: DeleteResult = try await client.post("/api/import-review/delete/\(card.key)", body: body)
                guard active else { return }
                if result.deleted {
                    remove([card.id])
                    if result.kept_changed_files {
                        appState.showToast("Запись удалена. Изменённые файлы оставлены на диске.", isError: true)
                    }
                }
            } catch {
                if active { appState.showToast(error.localizedDescription, isError: true) }
            }
        }
    }

    private func pollOperations() async {
        while active && !Task.isCancelled {
            do {
                let rows: [ReviewOperation] = try await client.get("/api/import-review/operations")
                guard active, !Task.isCancelled else { return }
                if operationsError != nil { operationsError = nil }
                let visible = rows.filter { $0.status == "failed" || $0.status == "pending" }
                if operations != visible { operations = visible }
                var blocked = Set(rows.filter(\.blocksCard).map(\.md5))
                if submitting, let id = sendingCardID ?? current?.id { blocked.remove(id) }
                remove(blocked)
                if !checkedOperations { checkedOperations = true }
            } catch {
                guard active, !Task.isCancelled else { return }
                if checkedOperations { checkedOperations = false }
                if operationsError != error.localizedDescription { operationsError = error.localizedDescription }
            }
            try? await Task.sleep(for: .seconds(2))
        }
    }

    private func retry(_ operation: ReviewOperation) {
        guard active, checkedOperations, operation.retryable, !operation.conflict,
              retrying.insert(operation.id).inserted else { return }
        Task {
            defer { retrying.remove(operation.id) }
            do {
                let _: OperationReceipt = try await client.post("/api/import-review/operations/\(operation.id)/retry")
                if active { pollRevision += 1 }
            } catch {
                if active { operationsError = error.localizedDescription }
            }
        }
    }
}
