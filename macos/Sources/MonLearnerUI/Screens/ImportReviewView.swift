import CoreGraphics
import Foundation
import MonLearnerCore
import Observation
import SwiftUI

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

private enum ReviewCategory: String, Codable, CaseIterable {
    case recommended, uncertain, rejected

    var title: String {
        switch self {
        case .recommended: "Рекомендовано"
        case .uncertain: "Зона сомнения"
        case .rejected: "Отклонить"
        }
    }

    var tint: Color { HIGScoreColor.forCategory(rawValue) }

    var symbol: String {
        switch self {
        case .recommended: "checkmark.circle.fill"
        case .uncertain: "questionmark.circle.fill"
        case .rejected: "xmark.circle.fill"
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
        let x: Double
        let y: Double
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

    func inspection(score: Double?) -> InspectedImage {
        InspectedImage(
            md5: md5, imageID: image_id, gallery: gallery,
            previewURL: thumbnail, originalURL: original, pageURL: page,
            rating: rating, modelScore: score, sfwVerified: generalOnly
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

private struct ReviewScorePill: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let title: String
    let value: Double?
    let tint: Color
    var percent = false
    var threshold: Double? = nil

    private func position(_ number: Double) -> CGFloat {
        CGFloat(min(1, max(0, percent ? number : (number + 10) / 20)))
    }

    private func formatted(_ number: Double) -> String {
        percent ? String(format: "%.2f%%", number * 100) : String(format: "%+.2f", number)
    }

    private var spokenValue: String {
        let score = value.map { formatted($0) } ?? "Нет оценки"
        guard let threshold else { return score }
        return "\(score), порог \(formatted(threshold))"
    }

    var body: some View {
        VStack(spacing: 3) {
            HStack(alignment: .firstTextBaseline, spacing: 5) {
                Text(title).font(.caption.weight(.medium))
                ZStack(alignment: .trailing) {
                    Text(verbatim: percent ? "100.00%" : "+10.00").hidden()
                    Text(value.map { formatted($0) } ?? "—")
                        .contentTransition(reduceMotion ? .identity : .numericText())
                }
                .font(.callout.monospacedDigit().weight(.semibold))
            }
            .lineLimit(1)
            .minimumScaleFactor(0.8)
            .padding(.horizontal, 2)
            .frame(maxWidth: .infinity)
            GeometryReader { proxy in
                let zero = position(0)
                let end = position(value ?? 0)
                let width = proxy.size.width
                ZStack(alignment: .leading) {
                    Capsule().fill(tint.opacity(0.18))
                    Capsule().fill(tint)
                        .frame(width: abs(end - zero) * width)
                        .offset(x: min(zero, end) * width)
                    if !percent {
                        Rectangle().fill(.secondary)
                            .frame(width: 1, height: 5)
                            .offset(x: width / 2 - 0.5)
                    }
                    if let threshold {
                        Capsule().fill(.primary)
                            .frame(width: 2, height: 7)
                            .offset(x: position(threshold) * max(0, width - 2))
                    }
                }
                .frame(height: 3)
            }
            .frame(height: 3)
            .accessibilityHidden(true)
        }
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .background(tint.opacity(0.10), in: Capsule())
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
        .accessibilityValue(spokenValue)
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
    @ViewBuilder let content: () -> Content

    var body: some View {
        let offset = swipe.offset
        let distance = abs(offset)
        let accepting = offset >= 0
        let badgeOpacity = distance <= 16 ? 0.0 : min(1.0, Double((distance - 16) / (threshold - 16)))

        ZStack {
            content()
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .rotationEffect(.degrees(reduceMotion ? 0 : Double(offset) * 0.015))
                .offset(x: offset)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .clipped()
        .overlay(alignment: .top) {
            // Keep the glass pill pre-mounted at opacity 0 so Liquid Glass never stalls mid-swipe.
            Label(accepting ? ReviewDecision.accept.title : ReviewDecision.reject.title,
                  systemImage: accepting ? "checkmark.circle.fill" : "xmark.circle.fill")
                .font(.headline)
                .foregroundStyle(accepting ? Color.green : Color.red)
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
                .floatingGlassChrome(in: Capsule())
                .scaleEffect(reduceMotion ? 1 : (0.94 + 0.06 * badgeOpacity))
                .opacity(badgeOpacity)
                .padding(.top, 24)
                .allowsHitTesting(false)
                .accessibilityHidden(true)
        }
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
    @ViewState private var draftFilters = ReviewFilters()
    @ViewState private var swipe = SwipeState()
    @ViewState private var currentImage: CGImage?
    @ViewState private var currentImageIsOriginal = false
    @ViewState private var expected: ExpectedReview?
    @ViewState private var preparationError: String?
    @ViewState private var retryRevision = 0
    @ViewState private var imports = 0
    @ViewState private var rejections = 0
    @FocusState private var viewerFocused: Bool

    private var compactWidth: Bool {
        #if os(iOS)
        horizontalSizeClass == .compact || verticalSizeClass == .compact
        #else
        horizontalSizeClass == .compact
        #endif
    }
    private var showFilmstrip: Bool { compactWidth ? compactFilmstrip : regularFilmstrip }
    private var current: ReviewCard? { cards.indices.contains(index) ? cards[index] : nil }
    private var needsPage: Bool {
        !ended && pageError == nil && ((showFilmstrip && stripNearEnd) || cards.count - index <= 5)
    }
    private var nextImages: [String] { cards.dropFirst(index + 1).prefix(4).map(\.image) }
    private var active: Bool { nonce == appState.sfwNonce && !appState.isTogglingSfw && client === appState.client }
    private var motion: Animation? { reduceMotion ? nil : HIGMotion.snappy }
    private var readyToSubmit: Bool {
        active && checkedOperations && currentImage != nil && expected != nil
            && !submitting && !confirmingDelete && !showOperations
    }
    private var canDecide: Bool { readyToSubmit && pendingDecision == nil }
    private var canSwipe: Bool { canDecide && !loupe && !showFilters }
    private static let swipeThreshold: CGFloat = 100

    var body: some View {
        VStack(spacing: 0) {
            if compactWidth { compactHeader } else { header }
            Divider()
            if let card = current {
                viewer(card)
                if showFilmstrip {
                    Divider()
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
        .background(HIGColor.windowBackground)
        .sheet(isPresented: $showFilters) { compactFilters }
        .defaultFocus($viewerFocused, true)
        .task(id: pollRevision) { await pollOperations() }
        .task(id: needsPage) { await loadPages() }
        .task(id: scoreBatches.first?.first?.id) { await loadScores() }
        .task(id: nextImages) {
            if active && !Task.isCancelled {
                appState.imageCache.prefetch(paths: nextImages, maxPixelSize: 1600)
            }
        }
        .onChange(of: current?.inspection(score: nil).identity, initial: true) { _, _ in
            swipe.reset()
            syncInspector()
        }
        .onChange(of: appState.sfwNonce) { _, _ in swipe.reset() }
        .onChange(of: canSwipe) { _, enabled in
            if !enabled { withAnimation(motion) { swipe.reset() } }
        }
        .onChange(of: appState.showInspector) { _, _ in syncInspector() }
        .onChange(of: appState.selectedSection) { _, _ in syncInspector() }
        #if os(macOS)
        .onChange(of: loupe) { _, enabled in
            UserDefaults.standard.set(enabled, forKey: ReviewSetting.loupe.key)
        }
        #endif
        .onChange(of: showFilmstrip) { _, shown in
            if !shown { stripNearEnd = false }
        }
    }

    private var compactHeader: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                if verticalSizeClass == .compact, let card = current {
                    filterButton.labelStyle(.iconOnly)
                    forecast(card)
                } else {
                    filterButton
                    Spacer(minLength: 0)
                    if let card = current { forecastBadge(card) }
                }
                refreshButton
                operationsPill
            }
            if verticalSizeClass != .compact, let card = current {
                scorePair(card)
                    .padding(.bottom, 6)
            }
        }
        .padding(.horizontal, 12)
    }

    private var filterButton: some View {
        Button {
            draftFilters = filters
            showFilters = true
        } label: {
            Label("Фильтры", systemImage: "line.3.horizontal.decrease.circle")
                .frame(minWidth: 44, minHeight: 44)
        }
        .disabled(submitting || pendingDecision != nil)
    }

    private var refreshButton: some View {
        let busy = submitting || (currentImage != nil && (expected == nil || (!checkedOperations && operationsError == nil)))
        return Button(action: reload) {
            ZStack {
                Image(systemName: "arrow.clockwise").opacity(busy ? 0 : 1)
                if busy { ProgressView().controlSize(.small) }
            }
            .frame(width: compactWidth ? 44 : 24, height: compactWidth ? 44 : 24)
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
                Toggle("Миниатюры", systemImage: "filmstrip", isOn: $compactFilmstrip)
                if let card = current {
                    Section("Изображение") { cardDetails(card) }
                }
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

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) {
                    sortControls
                    Divider().frame(height: 18)
                    ratingAndCategory
                    sourceAndGallery
                    Spacer(minLength: 0)
                    headerActions
                }
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        sortControls
                        Spacer(minLength: 0)
                        headerActions
                    }
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 10) {
                            ratingAndCategory
                            sourceAndGallery
                        }
                        VStack(alignment: .leading, spacing: 6) {
                            ratingAndCategory
                            sourceAndGallery
                        }
                    }
                }
            }
            if let card = current {
                forecast(card)
                cardDetails(card)
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 9)
    }

    private func forecast(_ card: ReviewCard) -> some View {
        HStack(spacing: 8) {
            scorePair(card)
                .frame(maxWidth: compactWidth ? .infinity : 320)
            forecastBadge(card)
        }
    }

    private func scorePair(_ card: ReviewCard) -> some View {
        let prediction = scores[card.id]
        let category = prediction?.category ?? card.recommendation
        let percent = (prediction?.mode ?? card.import_score_mode) == "classification"
        return HStack(spacing: 6) {
            ReviewScorePill(title: "Import", value: prediction?.value ?? card.import_score,
                            tint: category?.tint ?? .secondary, percent: percent,
                            threshold: prediction?.threshold ?? card.threshold)
            ReviewScorePill(title: "Rank", value: prediction?.rank ?? card.rank, tint: .purple)
        }
    }

    @ViewBuilder private func forecastBadge(_ card: ReviewCard) -> some View {
        let category = scores[card.id]?.category ?? card.recommendation
        if let category {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 4) {
                    Image(systemName: category.symbol).foregroundStyle(category.tint)
                    Text(category.title)
                }
                Text(category == .uncertain ? "Сомнение" : category.title)
                Image(systemName: category.symbol).foregroundStyle(category.tint)
            }
            .font(.caption.weight(.semibold))
            .lineLimit(1)
            .padding(.horizontal, 7)
            .padding(.vertical, 5)
            .background(category.tint.opacity(0.12), in: Capsule())
            .accessibilityElement(children: .ignore)
            .accessibilityLabel(category.title)
            .help(category.title)
        } else if pendingScoreIDs.contains(card.id) {
            ProgressView().controlSize(.small).accessibilityLabel("Загружаю прогноз")
        } else {
            Image(systemName: "minus.circle").foregroundStyle(.secondary)
                .accessibilityLabel("Нет прогноза")
                .help("Нет прогноза")
        }
    }

    private func cardDetails(_ card: ReviewCard) -> some View {
        ScrollView(.horizontal) {
            HStack(spacing: 8) {
                Text("#\(card.image_id)").fontWeight(.medium)
                let inArena = addedToArena.contains(card.id)
                Button(inArena ? "В Арене" : "В Арену", systemImage: inArena ? "checkmark" : "plus") {
                    ingest(card)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(!canDecide || inArena)
                .help("Добавить изображение в Арену без решения об импорте")
                scoreDetails(card)
                if let point = card.point {
                    Text(String(format: "X %+.2f   Y %+.2f", point.x, point.y))
                        .foregroundStyle(.secondary)
                }
                if card.training_sample {
                    MetricPill("Для обучения", tint: .blue, monospaced: false)
                }
                tags(card)
            }
            .font(.caption.monospacedDigit())
            .fixedSize()
        }
        .scrollIndicators(.hidden)
        .fixedSize(horizontal: false, vertical: true)
        .id(card.id)
    }

    private func scoreDetails(_ card: ReviewCard) -> some View {
        let prediction = scores[card.id]
        let percent = (prediction?.mode ?? card.import_score_mode) == "classification"
        let deviation = prediction?.import_std ?? prediction?.std ?? card.import_std ?? card.std
        return HStack(spacing: 8) {
            if let threshold = prediction?.threshold ?? card.threshold {
                Text(percent ? String(format: "Порог %.2f%%", threshold * 100) : String(format: "Порог %+.2f", threshold))
            }
            if let deviation, deviation > 0 {
                Text(percent ? String(format: "Import ±%.2f%%", deviation * 100) : String(format: "Import ±%.2f", deviation))
            }
            if let rankDev = prediction?.rank_std ?? card.rank_std, rankDev > 0 {
                Text(String(format: "Rank ±%.2f", rankDev))
            }
        }
        .foregroundStyle(.secondary)
    }

    @ViewBuilder private func tags(_ card: ReviewCard) -> some View {
        Text(card.gallery).foregroundStyle(.secondary)
        if let rating = card.rating {
            MetricPill(rating, tint: HIGScoreColor.forRating(rating), monospaced: false)
        }
        ForEach(card.tags.indices, id: \.self) { position in
            let tag = card.tags[position]
            if tag.category == "artist" || tag.category == "character" {
                MetricPill(tag.name, tint: tag.category == "artist" ? .blue : .secondary, monospaced: false)
                    .help("\(tag.category):\(tag.name)")
            }
        }
    }

    private var sortControls: some View {
        HStack(spacing: 4) { sortFields($filters).labelStyle(.iconOnly) }
            .labelsHidden()
            .controlSize(.small)
            .disabled(submitting || pendingDecision != nil)
    }

    @ViewBuilder private func sortFields(_ selection: Binding<ReviewFilters>) -> some View {
        Picker("Сортировка", selection: selection.sort) {
            Text("По ID").tag("id")
            Text("По размеру").tag("filesize")
            Text("По баллу импорта").tag("recommendation")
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

    private var ratingAndCategory: some View {
        HStack(spacing: 6) { ratingFields($filters) }
            .pickerStyle(.menu)
            .labelsHidden()
            .controlSize(.small)
            .disabled(submitting || pendingDecision != nil)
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

    private var sourceAndGallery: some View {
        HStack(spacing: 6) { sourceFields($filters) }
            .pickerStyle(.menu)
            .labelsHidden()
            .controlSize(.small)
            .disabled(submitting || pendingDecision != nil)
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

    private var headerActions: some View {
        HStack(spacing: 8) {
            Toggle("Миниатюры", systemImage: "filmstrip", isOn: $regularFilmstrip)
                .toggleStyle(.button)
                .labelStyle(.iconOnly)
                .help(showFilmstrip ? "Скрыть миниатюры" : "Показать миниатюры")
            Divider().frame(height: 18)
            operationsPill
            refreshButton
        }
        .fixedSize()
    }

    private func viewer(_ card: ReviewCard) -> some View {
        VStack(spacing: 4) {
            imageStage(card)
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .higContentCard()
                .padding(.horizontal, compactWidth ? 6 : 12)
                .padding(.top, 6)
            decisionControls(card)
                .padding(.bottom, compactWidth ? 4 : 6)
        }
        .focusable()
        .focusEffectDisabled()
        .focused($viewerFocused)
        .onKeyPress(keys: [.leftArrow, .rightArrow, .downArrow], phases: .down) { key in
            guard key.modifiers.intersection([.command, .control, .option, .shift]).isEmpty,
                  viewerFocused, !submitting, pendingDecision == nil, !confirmingDelete,
                  !showFilters, !showOperations else { return .ignored }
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
        withAnimation(motion) { swipe.reset() }
        guard canSwipe, abs(finalX) >= Self.swipeThreshold else { return }
        submit(finalX > 0 ? .accept : .reject, for: card)
    }

    private func imageStage(_ card: ReviewCard) -> some View {
        SwipeCardStage(swipe: swipe, threshold: Self.swipeThreshold, reduceMotion: reduceMotion) {
            if let currentImage {
                ZoomableImageView(
                    cgImage: currentImage,
                    loupe100: loupe && currentImageIsOriginal,
                    onSwipeChanged: canSwipe ? { swipeChanged($0, for: card) } : nil,
                    onSwipeEnded: canSwipe ? { swipeEnded($0, for: card) } : nil
                )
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
        .task(id: "\(retryRevision)|\(loupe)") { await prepare(card) }
        .id(card.id)
    }

    @ViewBuilder private func decisionControls(_ card: ReviewCard) -> some View {
        if let pendingDecision {
            pendingBar(pendingDecision, for: card)
        } else if compactWidth {
            decisionBar(card, compact: true)
        } else {
            ViewThatFits(in: .horizontal) {
                decisionBar(card, compact: false)
                decisionBar(card, compact: true)
            }
        }
    }

    private func pendingBar(_ request: QueuedDecision, for card: ReviewCard) -> some View {
        let layout = compactWidth ? AnyLayout(VStackLayout(spacing: 8)) : AnyLayout(HStackLayout(spacing: 8))
        return layout {
            if submitting {
                ProgressView().controlSize(.small)
                Text("Сохраняю решение…")
            } else {
                Text("Не подтверждено · \(request.decision.title)")
                HStack {
                    Button("Повторить") { submit(request.decision, for: card) }
                        .disabled(!readyToSubmit)
                    Button("Обновить ленту", action: reload)
                        .help("Сверить состояние с сервером без повторной отправки")
                }
            }
        }
        .padding(10)
        .higContentCard(cornerRadius: 10)
    }

    private func decisionBar(_ card: ReviewCard, compact: Bool) -> some View {
        GlassActionGroup(spacing: 7) {
            Button(role: .destructive) {
                submit(.reject, for: card)
            } label: {
                decisionLabel("Отклонить", symbol: "xmark", key: "←", compact: compact, pulse: rejections)
            }
            .keyboardShortcut("2", modifiers: [])
            .higGlassButton()
            .tint(.red)
            .disabled(!canDecide)
            .help("Отклонить импорт (2 или ←)")

            Button {
                skip(card)
            } label: {
                decisionLabel("Пропустить", symbol: "forward.end", key: "Space", compact: compact)
            }
            .keyboardShortcut(.space, modifiers: [])
            .higGlassButton()
            .disabled(submitting || confirmingDelete || showOperations)
            .help("Пропустить без решения (Пробел или ↓)")

            Button {
                submit(.accept, for: card)
            } label: {
                decisionLabel("Импортировать", symbol: "checkmark", key: "→", compact: compact, pulse: imports)
            }
            .keyboardShortcut("1", modifiers: [])
            .higGlassButton(prominent: true)
            .tint(.green)
            .disabled(!canDecide)
            .help("Импортировать (1 или →)")

            Menu(compactWidth ? "Ещё" : "Решения с обучением", systemImage: "ellipsis.circle") {
                Group {
                    Button(ReviewDecision.acceptTraining.title, systemImage: "checkmark") {
                        submit(.acceptTraining, for: card)
                    }
                    Button(ReviewDecision.rejectTraining.title, systemImage: "xmark", role: .destructive) {
                        submit(.rejectTraining, for: card)
                    }
                }
                .disabled(!canDecide)
                if compactWidth {
                    Divider()
                    cardActions(card)
                }
            }
            .labelStyle(.iconOnly)
            .menuStyle(.button)
            .menuIndicator(.hidden)
            .higGlassButton()
            .disabled(!compactWidth && !canDecide)
            .help(compactWidth ? "Другие действия" : "Решения с обучением")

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

            if !compactWidth {
                cardActions(card)
                    .labelStyle(.iconOnly)
                    .higGlassButton()
            }
        }
        .controlSize(compactWidth ? .large : .regular)
        .padding(4)
    }

    @ViewBuilder private func cardActions(_ card: ReviewCard) -> some View {
        Button("Инспектор", systemImage: "sidebar.trailing") {
            guard active, appState.selectedSection == .importReview, current?.id == card.id else { return }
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
        _ title: String, symbol: String, key: String, compact: Bool, pulse: Int = 0
    ) -> some View {
        HStack(spacing: 5) {
            Image(systemName: symbol)
                .symbolEffect(.bounce, value: reduceMotion ? 0 : pulse)
            if !compact { Text(title).lineLimit(1) }
            #if os(macOS)
            ActionKeycap(key)
            #endif
        }
        .accessibilityElement(children: .ignore)
        .accessibilityLabel(title)
    }

    private var filmstrip: some View {
        ScrollViewReader { reader in
            ScrollView(.horizontal) {
                LazyHStack(spacing: 7) {
                    ForEach(cards) { card in
                        let selected = card.id == current?.id
                        let category = scores[card.id]?.category ?? card.recommendation
                        Button {
                            if let position = cards.firstIndex(where: { $0.id == card.id }) {
                                select(position)
                            }
                        } label: {
                            RemoteImageView(path: card.thumbnail, maxPixelSize: 160, contentMode: .fill)
                                .frame(width: 64, height: 56)
                                .clipShape(RoundedRectangle(cornerRadius: 7, style: .continuous))
                                .overlay(alignment: .bottomTrailing) {
                                    if let category {
                                        Image(systemName: category.symbol)
                                            .font(.system(size: 15, weight: .semibold))
                                            .symbolRenderingMode(.palette)
                                            .foregroundStyle(.white, category.tint)
                                            .background(.white, in: Circle())
                                            .padding(4)
                                    }
                                }
                                .padding(2)
                                .higContentCard(selected: selected, cornerRadius: 9)
                                .animation(motion, value: selected)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("#\(card.image_id) · \(category?.title ?? "Нет прогноза")")
                        .accessibilityAddTraits(selected ? .isSelected : [])
                        .help("#\(card.image_id) · \(category?.title ?? "Нет прогноза")")
                        .id(card.id)
                    }
                    if let pageError {
                        Button("Повторить загрузку", systemImage: "arrow.clockwise") { self.pageError = nil }
                            .help(pageError)
                    }
                }
                .padding(.horizontal, 12)
            }
            .scrollIndicators(.hidden)
            .frame(height: 78)
            .disabled(submitting || confirmingDelete || pendingDecision != nil)
            .onScrollGeometryChange(for: Bool.self) { geometry in
                geometry.visibleRect.maxX >= geometry.contentSize.width - 140
            } action: { _, nearEnd in
                stripNearEnd = nearEnd
            }
            .overlay(alignment: .trailing) {
                if needsPage {
                    ProgressView().controlSize(.small).padding(6)
                        .background(HIGColor.controlBackground, in: Circle())
                        .padding(.trailing, 6)
                        .allowsHitTesting(false)
                }
            }
            .onChange(of: current?.id, initial: true) { _, id in
                if let id { withAnimation(motion) { reader.scrollTo(id, anchor: .center) } }
            }
        }
    }

    private var operationsPill: some View {
        let pending = operations.filter { $0.status == "pending" }.count
        let failed = operations.filter { $0.status == "failed" }.count
        return Button {
            showOperations.toggle()
        } label: {
            HStack(spacing: 5) {
                Image(systemName: "tray.full")
                Text("\(pending)").contentTransition(.numericText())
                if failed > 0 || operationsError != nil {
                    Image(systemName: "exclamationmark.triangle.fill").foregroundStyle(.orange)
                    Text("\(failed)").contentTransition(.numericText()).foregroundStyle(.orange)
                }
            }
            .font(.callout.monospacedDigit().weight(.medium))
        }
        .buttonStyle(.bordered)
        .buttonBorderShape(.capsule)
        .accessibilityLabel("В очереди \(pending), ошибок \(failed)")
        .help("Операции импорта")
        .popover(isPresented: $showOperations, arrowEdge: .bottom) {
            operationsList
                .labelStyle(.titleAndIcon)
                .buttonStyle(.automatic)
        }
    }

    private var operationsList: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Операции импорта").font(.headline)
            if let operationsError {
                Text(operationsError).font(.callout).foregroundStyle(.red)
            }
            if operations.isEmpty && operationsError == nil {
                Label("Очередь пуста", systemImage: "checkmark.circle").foregroundStyle(.secondary)
            } else if !operations.isEmpty {
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 10) {
                        ForEach(operations) { operation in
                            Divider()
                            operationRow(operation)
                        }
                    }
                }
                .frame(maxHeight: 340)
            }
        }
        .padding(16)
        .frame(idealWidth: 350, maxWidth: 350, alignment: .leading)
    }

    private func operationRow(_ operation: ReviewOperation) -> some View {
        let failed = operation.status == "failed"
        return VStack(alignment: .leading, spacing: 5) {
            HStack {
                Image(systemName: failed ? "exclamationmark.circle" : "clock")
                    .foregroundStyle(failed ? Color.red : Color.secondary)
                Text("#\(operation.image_id) · \(operation.decision.title)")
                    .font(.callout.weight(.medium))
                Spacer()
                if retrying.contains(operation.id) { ProgressView().controlSize(.mini) }
            }
            if let error = operation.error {
                Text(error).font(.callout).foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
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
            withAnimation(motion) {
                for card in group where seenCardIDs.contains(card.id) {
                    pendingScoreIDs.remove(card.id)
                    scores[card.id] = result?[card.image_id]
                }
            }
            if appState.selectedSection == .importReview, let card = current {
                let item = inspection(card)
                if appState.inspectedImage?.identity == item.identity {
                    appState.inspect(item, openPanel: false)
                }
            }
        }
        scoreBatches.removeFirst()
    }

    private func decisionState(for card: ReviewCard) async throws -> ExpectedReview {
        // Loupe changes need a new bitmap but can reuse the current decision snapshot.
        if let expected { return expected }
        return try await client.get("/api/import-outliers/decision/\(card.key)", query: [
            URLQueryItem(name: "gallery", value: card.gallery),
            URLQueryItem(name: "sha256", value: card.sha256)
        ])
    }

    private func prepare(_ card: ReviewCard) async {
        preparationError = nil
        do {
            async let state = decisionState(for: card)
            let loadOriginal = loupe
            let decoded: CGImage
            do {
                decoded = try await appState.imageCache.image(
                    path: loadOriginal ? card.original : card.image,
                    maxPixelSize: loadOriginal ? nil : 1600
                )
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
            guard active, !Task.isCancelled, current?.id == card.id else { return }
            currentImageIsOriginal = loadOriginal
            currentImage = decoded
            let flags = try await state
            guard active, !Task.isCancelled, current?.id == card.id else { return }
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
        card.inspection(score: scores[card.id]?.value ?? card.import_score)
    }

    private func syncInspector() {
        guard active, appState.selectedSection == .importReview else { return }
        if let current {
            let item = inspection(current)
            if appState.inspectedImage != item { appState.inspect(item, openPanel: false) }
        } else {
            appState.clearInspector()
        }
    }

    private func select(_ position: Int) {
        guard position != index else { return }
        withAnimation(motion) {
            clearSelection()
            index = position
        }
    }

    private func clearSelection() {
        currentImage = nil
        currentImageIsOriginal = false
        expected = nil
        preparationError = nil
        confirmingDelete = false
        pendingDecision = nil
    }

    private func remove(_ ids: Set<String>) {
        guard !ids.isEmpty else { return }
        excludedCardIDs.formUnion(ids)
        guard !seenCardIDs.isDisjoint(with: ids) else { return }
        seenCardIDs.subtract(ids)
        pendingScoreIDs.subtract(ids)
        let selected = current?.id
        let prior = cards.prefix(index).filter { !ids.contains($0.id) }.count
        withAnimation(motion) {
            cards.removeAll { ids.contains($0.id) }
            for id in ids { scores[id] = nil }
            index = min(prior, max(0, cards.count - 1))
            if current?.id != selected { clearSelection() }
        }
    }

    private func skip(_ card: ReviewCard) {
        // There is no "skip" decision. Keep this hash out of the current session only.
        guard current?.id == card.id, !submitting, pendingDecision == nil, !confirmingDelete, !showOperations else { return }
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
        Task {
            defer { submitting = false }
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
                    imports += 1
                    HIGHaptics.notify(.success)
                case .reject, .rejectTraining:
                    rejections += 1
                    HIGHaptics.impact(.light)
                }
                remove([card.id])
                pollRevision += 1
            } catch {
                guard active else { return }
                pendingDecision = request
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
                operationsError = nil
                let visible = rows.filter { $0.status == "failed" || $0.status == "pending" }
                if operations != visible { withAnimation(motion) { operations = visible } }
                var blocked = Set(rows.filter(\.blocksCard).map(\.md5))
                if submitting, let current { blocked.remove(current.id) }
                remove(blocked)
                checkedOperations = true
            } catch {
                guard active, !Task.isCancelled else { return }
                checkedOperations = false
                operationsError = error.localizedDescription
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
