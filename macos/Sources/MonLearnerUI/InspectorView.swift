import MonLearnerCore
import SwiftUI

// Model metadata can contain placeholder axis names. Keep the inspector and map in sync.
extension Axes {
    var styleAxisTitle: String {
        let name = x.trimmingCharacters(in: .whitespacesAndNewlines)
        if name.lowercased() == "import" { return "Import" }
        return "X · " + (["", "x", "style", "стиль"].contains(name.lowercased()) ? "Стиль" : name)
    }

    var qualityAxisTitle: String {
        let name = y.trimmingCharacters(in: .whitespacesAndNewlines)
        if name.lowercased() == "rank" { return "Rank" }
        return "Y · " + (["", "y", "quality", "качество"].contains(name.lowercased()) ? "Качество" : name)
    }
}

// MARK: - Image Inspector

public struct ImageInspectorView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    let isSheet: Bool
    let onDismiss: (() -> Void)?

    @ViewState private var neighborFilter: NeighborFilter = .all
    @ViewState private var showAllTags: Bool = false
    @ViewState private var copied: CopyField?

    private enum CopyField { case id, md5 }

    public init(isSheet: Bool = false, onDismiss: (() -> Void)? = nil) {
        self.isSheet = isSheet
        self.onDismiss = onDismiss
    }

    private enum NeighborFilter: String, CaseIterable {
        case all = "Все"
        case accepted = "Принятые"
        case rejected = "Отклонённые"
    }

    public var body: some View {
        Group {
            if isSheet {
                NavigationStack {
                    inspectorBody
                        .navigationTitle(sheetTitle)
                        #if os(iOS)
                        .navigationBarTitleDisplayMode(.inline)
                        #endif
                        .toolbar {
                            if canGoBack {
                                ToolbarItem(placement: .cancellationAction) {
                                    Button {
                                        HIGHaptics.selection()
                                        appState.popInspector()
                                    } label: {
                                        Label("Назад", systemImage: "chevron.left")
                                    }
                                }
                            }
                            ToolbarItem(placement: .confirmationAction) {
                                Button("Готово") {
                                    onDismiss?()
                                }
                            }
                        }
                }
            } else {
                VStack(spacing: 0) {
                    panelHeader
                    Divider()
                    inspectorBody
                }
                .background(HIGColor.windowBackground)
            }
        }
        .onChange(of: appState.inspectedImage?.identity) {
            neighborFilter = .all
            showAllTags = false
            copied = nil
        }
        .task(id: copied) {
            guard copied != nil else { return }
            do { try await Task.sleep(for: .seconds(1.4)) } catch { return }
            copied = nil
        }
    }

    private var canGoBack: Bool {
        appState.inspectedImage?.hideScores != true && !appState.inspectorHistory.isEmpty
    }

    private var sheetTitle: String {
        guard let item = appState.inspectedImage else { return "Инспектор" }
        guard !item.hideScores else { return "Инспектор" }
        let id = appState.explainResult?.image_id ?? item.imageID
        return id.isEmpty ? "Инспектор" : "#\(id)"
    }

    private var panelHeader: some View {
        HStack(spacing: 8) {
            if canGoBack {
                Button {
                    appState.popInspector()
                } label: {
                    Label("Назад", systemImage: "chevron.left")
                        .labelStyle(.iconOnly)
                }
                .buttonStyle(.borderless)
                .help("Вернуться к предыдущему изображению")
            }
            Text("Инспектор")
                .font(.headline)
            Spacer(minLength: 0)
            if let item = appState.inspectedImage, !item.hideScores {
                Button {
                    appState.loadExplain(for: item)
                } label: {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .disabled(appState.isLoadingExplain)
                .accessibilityLabel("Обновить сведения")
                .help("Обновить сведения и соседей")
            }
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 10)
    }

    @ViewBuilder
    private var inspectorBody: some View {
        if appState.isTogglingSfw {
            ProgressView("Изменение режима SFW…")
        } else if let item = appState.inspectedImage {
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    VStack(alignment: .leading, spacing: 10) {
                        heroPreview(item)
                        if !item.hideScores { identityAndActions(item) }
                    }
                    if !item.hideScores {
                        scoresSection(item)
                        artistStatsSection
                        tagsSection
                        neighborsSection(item)
                    }
                }
                .padding(14)
            }
            .id(item.identity)
        } else {
            HIGEmptyState(
                "Ничего не выбрано",
                symbol: "sidebar.trailing",
                message: "Выберите изображение в любом разделе, чтобы увидеть его оценки, теги, статистику художника и похожих соседей."
            )
            .padding()
        }
    }

    // MARK: - Hero Preview

    private func heroPreview(_ item: InspectedImage) -> some View {
        let explain = appState.explainResult
        let effectiveRating = item.rating ?? explain?.rating
        let verifiedWithoutRating = appState.selectedSection != .map && effectiveRating == nil && item.sfwVerified
        let canPreview = !appState.sfw || (
            (effectiveRating == "general" || verifiedWithoutRating)
                && (explain?.rating == nil || explain?.rating == "general")
        )
        let effectiveLabel = explain?.label ?? item.label
        let previewPath = !item.previewURL.isEmpty
            ? item.previewURL
            : (item.originalURL ?? "")

        return ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(HIGColor.controlBackground)
                .frame(maxWidth: .infinity)
                .frame(height: 220)
                .overlay {
                    if !canPreview {
                        Label("Скрыто в режиме SFW", systemImage: "eye.slash")
                            .font(.callout).foregroundStyle(.secondary)
                    } else if !previewPath.isEmpty {
                        RemoteImageView(path: previewPath, maxPixelSize: 720, contentMode: .fit)
                            .id(previewPath)
                            .padding(4)
                    } else {
                        Image(systemName: "photo")
                            .font(.largeTitle)
                            .foregroundStyle(.tertiary)
                    }
                }
                .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 12, style: .continuous)
                        .strokeBorder(HIGColor.separator.opacity(0.45), lineWidth: 0.75)
                }

            HStack(spacing: 6) {
                if item.hideScores {
                    badgePill(blindTitle(item), symbol: "eye.slash", tint: .secondary)
                } else {
                    if let rating = effectiveRating, !rating.isEmpty {
                        badgePill(rating, tint: HIGScoreColor.forRating(rating))
                    }
                    Spacer(minLength: 0)
                    if let label = effectiveLabel {
                        badgePill(
                            label == 1 ? "Принято" : "Отклонено",
                            symbol: label == 1 ? "checkmark.circle.fill" : "xmark.circle.fill",
                            tint: label == 1 ? .green : .red
                        )
                    }
                }
            }
            .padding(8)
        }
    }

    private func blindTitle(_ item: InspectedImage) -> String {
        guard appState.selectedSection == .arena else { return "Слепой режим" }
        switch item.imageID {
        case "A", "B": return "Слепой режим · \(item.imageID)"
        default: return "Слепой режим · A / B"
        }
    }

    private func badgePill(_ text: String, symbol: String? = nil, tint: Color) -> some View {
        HStack(spacing: 4) {
            if let symbol {
                Image(systemName: symbol)
                    .font(.caption2)
                    .foregroundStyle(tint)
            } else {
                Circle().fill(tint).frame(width: 6, height: 6)
            }
            Text(text)
                .font(.caption2.weight(.semibold))
                .foregroundStyle(.primary)
        }
        .padding(.horizontal, 8)
        .padding(.vertical, 4)
        .background(.ultraThinMaterial, in: Capsule())
        .overlay(Capsule().strokeBorder(HIGColor.separator.opacity(0.45), lineWidth: 0.5))
    }

    // MARK: - Identity & Quick Actions

    private func copyButton(_ field: CopyField, value: String) -> some View {
        let title = field == .id ? "Скопировать ID" : "Скопировать MD5"
        return Button {
            HIGClipboard.copy(value)
            HIGHaptics.selection()
            copied = field
        } label: {
            Image(systemName: copied == field ? "checkmark" : "doc.on.doc")
                .foregroundStyle(copied == field ? Color.green : Color.secondary)
                .font(.callout)
                #if os(iOS)
                .frame(width: 44, height: 44)
                #else
                .frame(width: 22, height: 22)
                #endif
                .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .accessibilityLabel(title)
        .help(title)
    }

    private func identityAndActions(_ item: InspectedImage) -> some View {
        let explain = appState.explainResult
        let resolvedID = explain?.image_id ?? item.imageID
        let resolvedGallery = explain?.gallery ?? item.gallery
        let resolvedPage = explain?.page ?? item.pageURL

        return VStack(alignment: .leading, spacing: 8) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(resolvedID.isEmpty ? "Изображение" : "#\(resolvedID)")
                    .font(.title3.weight(.semibold).monospacedDigit())
                    .lineLimit(1)
                if !resolvedID.isEmpty {
                    copyButton(.id, value: resolvedID)
                }
                if !resolvedGallery.isEmpty {
                    Text(resolvedGallery)
                        .font(.caption.weight(.medium))
                        .foregroundStyle(.secondary)
                        .padding(.horizontal, 7)
                        .padding(.vertical, 2)
                        .background(HIGColor.controlBackground, in: Capsule())
                }
                Spacer(minLength: 0)
                if appState.isLoadingExplain {
                    ProgressView().controlSize(.small)
                }
            }

            if let meta = technicalSummary(explain) {
                Text(meta)
                    .font(.caption.monospacedDigit())
                    .foregroundStyle(.secondary)
            }

            HStack(spacing: 6) {
                Text("MD5").font(.caption2.weight(.medium))
                Text(item.md5)
                    .font(.caption2.monospaced())
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                Spacer(minLength: 0)
                copyButton(.md5, value: item.md5)
            }
            .foregroundStyle(.secondary)

            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    quickActions(item, gallery: resolvedGallery, page: resolvedPage)
                }
                VStack(spacing: 6) {
                    quickActions(item, gallery: resolvedGallery, page: resolvedPage)
                }
            }
            .higGlassButton()
            #if os(macOS)
            .controlSize(.small)
            #endif
        }
    }

    @ViewBuilder
    private func quickActions(_ item: InspectedImage, gallery: String, page: String?) -> some View {
        Button {
            HIGHaptics.selection()
            appState.openInInference(md5: item.md5, gallery: gallery)
            if isSheet { onDismiss?() }
        } label: {
            Label("Хитмап", systemImage: "scope")
                .frame(maxWidth: .infinity)
        }
        .help("Открыть в Инференсе и рассчитать 48×48 хитмап")

        if let page, !page.isEmpty {
            Button {
                appState.openExternalURL(page)
            } label: {
                Label("Monbooru", systemImage: "arrow.up.right.square")
                    .frame(maxWidth: .infinity)
            }
            .help("Открыть страницу в Monbooru")
        }
    }

    private func technicalSummary(_ explain: ExplainResultDTO?) -> String? {
        guard let explain else { return nil }
        var parts: [String] = []
        if let w = explain.width, let h = explain.height, w > 0, h > 0 {
            parts.append("\(w) × \(h)")
        }
        if let bytes = explain.file_size, bytes > 0 {
            parts.append(ByteCountFormatter.string(fromByteCount: Int64(bytes), countStyle: .file))
        }
        return parts.isEmpty ? nil : parts.joined(separator: " · ")
    }

    // MARK: - Scores & Model Gauges

    @ViewBuilder
    private func scoresSection(_ item: InspectedImage) -> some View {
        let explain = appState.explainResult
        let axes = explain?.axes ?? appState.axes
        let importScore = explain?.import_score ?? item.modelScore
        let rank = explain?.rank ?? item.modelRank
        let importScale = ScoreScale(importMode: appState.config?.active_import?.mode)
        let arena = explain?.arena
        let elo = arena?.elo ?? item.elo
        let arenaScore = arena?.score ?? item.score
        let matches = arena?.matches ?? item.matches

        if explain?.x != nil || explain?.y != nil || importScore != nil || rank != nil {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    Text("Оценки").font(.headline)
                    Spacer(minLength: 4)
                    if importScore == nil || importScale == .signed {
                        Text("−10 … +10").font(.caption.monospacedDigit()).foregroundStyle(.secondary)
                    }
                }
                if let importScore {
                    let threshold = explain?.threshold
                    let tint: Color = importScale == .probability
                        ? (importScore >= (threshold ?? 0.5) ? .green : .red)
                        : HIGScoreColor.forScore(importScore, threshold: threshold ?? 0)
                    scoreGauge(
                        "Import", value: importScore, tint: tint,
                        symbol: "tray.and.arrow.down", deviation: explain?.import_std,
                        threshold: threshold, scale: importScale
                    )
                }
                if let rank {
                    scoreGauge("Rank", value: rank, tint: .purple,
                                 symbol: "chart.bar.fill", deviation: explain?.rank_std)
                }
                if let x = explain?.x {
                    scoreGauge(axes.styleAxisTitle, value: x, tint: .blue)
                }
                if let y = explain?.y {
                    scoreGauge(axes.qualityAxisTitle, value: y, tint: .teal)
                }
            }
            .padding(12)
            .higContentCard()
        }

        if elo != nil || arenaScore != nil || matches != nil {
            VStack(alignment: .leading, spacing: 10) {
                if let arenaScore {
                    scoreGauge("Арена", value: arenaScore, tint: HIGScoreColor.forScore(arenaScore),
                                 symbol: "trophy")
                } else {
                    Text("Арена").font(.headline)
                }
                if elo != nil || matches != nil {
                    Grid(alignment: .topLeading, horizontalSpacing: 10, verticalSpacing: 8) {
                        GridRow {
                            if let elo { compactMetric("Elo", String(format: "%.0f", elo)) }
                            if let matches { compactMetric("Боёв", "\(matches)") }
                        }
                        if let arena {
                            Divider().gridCellUnsizedAxes(.horizontal)
                            GridRow {
                                compactMetric("Побед", "\(arena.wins)")
                                compactMetric("Поражений", "\(arena.losses)")
                                compactMetric("Ничьих", "\(arena.draws)")
                            }
                        }
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(12)
            .higContentCard()
        }
    }

    private enum ScoreScale {
        case signed, probability

        init(importMode: String?) {
            switch importMode?.lowercased() {
            case "classification", "classifier", "probability": self = .probability
            default: self = .signed
            }
        }

        func format(_ value: Double, deviation: Bool = false) -> String {
            switch self {
            case .signed: String(format: deviation ? "±%.2f" : "%+.2f", value)
            case .probability: (deviation ? "±" : "") + value.formatted(.percent.precision(.fractionLength(1)))
            }
        }

        // Position measured from the left edge, including the zero baseline.
        func fraction(_ value: Double) -> CGFloat {
            let position = self == .probability ? value : (value + 10) / 20
            return CGFloat(max(0, min(1, position)))
        }
    }

    private func scoreGauge(
        _ title: String, value: Double, tint: Color,
        symbol: String? = nil, deviation: Double? = nil, threshold: Double? = nil,
        scale: ScoreScale = .signed
    ) -> some View {
        let readout = scale.format(value)
        let uncertainty = deviation.map { scale.format($0, deviation: true) }
        let heading = HStack(spacing: 5) {
            if let symbol {
                Image(systemName: symbol).foregroundStyle(tint).accessibilityHidden(true)
            }
            Text(title)
        }
        .font(.subheadline.weight(.medium))
        let numbers = HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(readout)
                .font(.body.weight(.semibold))
                .contentTransition(reduceMotion ? .identity : .numericText())
            if let uncertainty {
                Text(uncertainty).font(.caption).foregroundStyle(.secondary)
            }
        }
        .monospacedDigit()

        return VStack(alignment: .leading, spacing: 4) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    heading
                    Spacer(minLength: 0)
                    numbers
                }
                VStack(alignment: .leading, spacing: 2) {
                    heading
                    numbers
                }
            }
            GeometryReader { proxy in
                let width = max(0, proxy.size.width - 2)
                let mid = 1 + width / 2
                let baseline = scale.fraction(0) * width
                let end = scale.fraction(value) * width
                ZStack {
                    Capsule()
                        .fill(.primary.opacity(0.10))
                        .frame(width: width, height: 6)
                    Capsule()
                        .fill(tint.gradient)
                        .frame(width: abs(end - baseline), height: 6)
                        .offset(x: (baseline + end - width) / 2)
                    if scale == .signed {
                        Rectangle()
                            .fill(.primary.opacity(0.72))
                            .frame(width: 1.5, height: 12)
                    }
                    if let threshold {
                        let offset = (scale.fraction(threshold) - 0.5) * width
                        if scale == .probability || abs(offset) > 2 {
                            Rectangle()
                                .fill(Color.orange)
                                .frame(width: 2, height: 10)
                                .offset(x: offset)
                        }
                    }
                }
                .position(x: mid, y: 6)
            }
            .frame(height: 12)
            .accessibilityHidden(true)
            if let threshold {
                HStack(spacing: 5) {
                    Capsule().fill(Color.orange).frame(width: 2, height: 9)
                    Text("Порог \(scale.format(threshold))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
        }
        .accessibilityElement(children: .combine)
    }

    private func compactMetric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.weight(.semibold).monospacedDigit())
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .accessibilityElement(children: .combine)
    }

    // MARK: - Artist Stats

    @ViewBuilder
    private var artistStatsSection: some View {
        if let artists = appState.explainResult?.artist_stats, !artists.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text("Статистика художника")
                    .font(.subheadline.weight(.semibold))
                ForEach(artists) { artist in
                    Button {
                        HIGHaptics.selection()
                        appState.openInViewer(query: "artist:\(artist.artist.replacingOccurrences(of: " ", with: "_"))")
                        if isSheet { onDismiss?() }
                    } label: {
                        VStack(alignment: .leading, spacing: 5) {
                            HStack(spacing: 6) {
                                Text(artist.artist)
                                    .font(.caption.weight(.semibold))
                                    .foregroundStyle(.primary)
                                    .lineLimit(1)
                                Spacer(minLength: 0)
                                Text("\(artist.imported)+ / \(artist.rejected)− · \(Int(round(artist.rate * 100)))%")
                                    .font(.caption2.monospacedDigit())
                                    .foregroundStyle(.secondary)
                            }
                            GeometryReader { geo in
                                let w = max(1, geo.size.width)
                                ZStack(alignment: .leading) {
                                    Capsule().fill(Color.red.opacity(0.28))
                                    Capsule().fill(Color.green.opacity(0.85))
                                        .frame(width: w * max(0, min(1, artist.rate)))
                                }
                            }
                            .frame(height: 5)
                        }
                        .padding(9)
                        .higContentCard(cornerRadius: 9)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help("Найти работы \(artist.artist) в Просмотре")
                }
            }
        }
    }

    // MARK: - Tags

    @ViewBuilder
    private var tagsSection: some View {
        if let tags = appState.explainResult?.tags, !tags.isEmpty {
            let visibleLimit = 14
            let shown = showAllTags ? tags : Array(tags.prefix(visibleLimit))
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Теги (\(tags.count))")
                        .font(.subheadline.weight(.semibold))
                        .monospacedDigit()
                    Spacer(minLength: 0)
                    if tags.count > visibleLimit {
                        Button(showAllTags ? "Свернуть" : "Все \(tags.count)") {
                            showAllTags.toggle()
                        }
                        .buttonStyle(.borderless)
                        .foregroundStyle(Color.accentColor)
                        .font(.caption)
                    }
                }

                InspectorTagFlow(spacing: 5) {
                    ForEach(shown) { tag in
                        let queryToken = tag.category == "general" ? tag.name : "\(tag.category):\(tag.name)"
                        Button {
                            HIGHaptics.selection()
                            appState.openInViewer(query: queryToken)
                            if isSheet { onDismiss?() }
                        } label: {
                            Text(tag.name)
                                .font(.caption2.weight(.medium))
                                .foregroundStyle(.primary)
                                .padding(.horizontal, 7)
                                .padding(.vertical, 3)
                                .background(tagColor(tag.category).opacity(0.16), in: Capsule())
                                .overlay(Capsule().strokeBorder(tagColor(tag.category).opacity(0.40), lineWidth: 0.6))
                        }
                        .buttonStyle(.plain)
                        .contextMenu {
                            Button("Искать в Просмотре", systemImage: "magnifyingglass") {
                                appState.openInViewer(query: queryToken)
                                if isSheet { onDismiss?() }
                            }
                            Button("Копировать тег", systemImage: "doc.on.doc") {
                                HIGClipboard.copy(queryToken)
                            }
                        }
                        .help("Искать \(queryToken) в Просмотре")
                    }
                }
            }
        }
    }

    private func tagColor(_ category: String) -> Color {
        switch category {
        case "artist": .blue
        case "character": .green
        case "copyright": .purple
        case "meta": .orange
        default: .secondary
        }
    }

    // MARK: - Similar Neighbors (Strict Clipped Square Grid — Zero Overlap!)

    @ViewBuilder
    private func neighborsSection(_ item: InspectedImage) -> some View {
        if item.hideScores {
            EmptyView()
        } else {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Похожие изображения")
                        .font(.subheadline.weight(.semibold))
                    Spacer(minLength: 0)
                    if let explain = appState.explainResult {
                        Text("\(visibleNeighbors(explain.neighbors).count)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.secondary)
                    }
                }

                if let err = appState.explainError {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(err)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                        Button("Повторить") {
                            appState.loadExplain(for: item)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
                    .padding(10)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .higContentCard(cornerRadius: 10)
                } else if let explain = appState.explainResult {
                    let all = visibleNeighbors(explain.neighbors)
                    let accepted = visibleNeighbors(explain.default_neighbors ?? all.filter { $0.label == 1 })
                    let rejected = visibleNeighbors(explain.rejected_neighbors ?? all.filter { $0.label == 0 })
                    let filtered: [ExplainNeighborDTO] = switch neighborFilter {
                    case .all: all
                    case .accepted: accepted
                    case .rejected: rejected
                    }

                    if !all.isEmpty && (!accepted.isEmpty || !rejected.isEmpty) {
                        Picker("Фильтр соседей", selection: $neighborFilter) {
                            Text("Все (\(all.count))").tag(NeighborFilter.all)
                            Text("+\(accepted.count)").tag(NeighborFilter.accepted)
                            Text("−\(rejected.count)").tag(NeighborFilter.rejected)
                        }
                        .pickerStyle(.segmented)
                        .labelsHidden()
                        .controlSize(.small)
                    }

                    if !filtered.isEmpty {
                        LazyVGrid(
                            columns: [
                                GridItem(.flexible(), spacing: 6),
                                GridItem(.flexible(), spacing: 6),
                                GridItem(.flexible(), spacing: 6),
                            ],
                            spacing: 6
                        ) {
                            ForEach(filtered.prefix(9)) { neighbor in
                                neighborTile(neighbor)
                            }
                        }
                    } else if let problem = explain.problem {
                        Text(problem)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    } else {
                        Text("В этой категории нет похожих изображений.")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                } else if appState.isLoadingExplain {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Поиск похожих изображений…")
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    .padding(.vertical, 6)
                }
            }
        }
    }

    private func visibleNeighbors(_ neighbors: [ExplainNeighborDTO]) -> [ExplainNeighborDTO] {
        appState.sfw ? neighbors.filter { $0.rating == "general" } : neighbors
    }

    private func neighborTile(_ neighbor: ExplainNeighborDTO) -> some View {
        let percent = Int(round(neighbor.similarity * 100))
        let decision = neighbor.label.map { $0 == 1 ? "Принято" : "Отклонено" } ?? "Без оценки"
        let inspected = InspectedImage(
            md5: neighbor.md5,
            imageID: neighbor.image_id ?? "",
            gallery: neighbor.gallery ?? "",
            previewURL: neighbor.preview_url ?? "",
            pageURL: neighbor.page,
            rating: neighbor.rating,
            modelScore: neighbor.import_score,
            modelRank: neighbor.rank,
            label: neighbor.label
        )

        return Button {
            HIGHaptics.selection()
            appState.inspectNeighbor(inspected)
        } label: {
            // Fixed square box prevents wide/tall images from ever overflowing into neighboring cells!
            Color.clear
                .aspectRatio(1, contentMode: .fit)
                .overlay {
                    if let preview = neighbor.preview_url, !preview.isEmpty {
                        RemoteImageView(path: preview, maxPixelSize: 220, contentMode: .fill)
                            .id(inspected.identity)
                    } else {
                        ZStack {
                            HIGColor.controlBackground
                            Image(systemName: "photo")
                                .foregroundStyle(.tertiary)
                        }
                    }
                }
                .clipped()
                .overlay(alignment: .bottom) {
                    HStack(spacing: 3) {
                        Text("\(percent)%")
                            .font(.caption2.weight(.semibold).monospacedDigit())
                            .foregroundStyle(.primary)
                        if let label = neighbor.label {
                            Image(systemName: label == 1 ? "checkmark.circle.fill" : "minus.circle.fill")
                                .font(.caption2)
                                .foregroundStyle(label == 1 ? Color.green : Color.red)
                        }
                    }
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 3)
                    .background(.ultraThinMaterial)
                }
                .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 8, style: .continuous)
                        .strokeBorder(HIGColor.separator.opacity(0.45), lineWidth: 0.5)
                }
        }
        .buttonStyle(.plain)
        .contextMenu {
            Button("Инспектировать", systemImage: "info.circle") {
                appState.inspectNeighbor(inspected)
            }
            if let page = neighbor.page, !page.isEmpty {
                Button("Открыть в Monbooru", systemImage: "safari") {
                    appState.openExternalURL(page)
                }
            }
            Button("Копировать MD5", systemImage: "doc.on.doc") {
                HIGClipboard.copy(neighbor.md5)
            }
        }
        .accessibilityLabel("Сосед, сходство \(percent)%, \(decision)")
        .help(neighborTooltip(neighbor, percent: percent, decision: decision))
    }

    private func neighborTooltip(_ n: ExplainNeighborDTO, percent: Int, decision: String) -> String {
        var parts = ["Сходство \(percent)%", decision]
        if let score = n.import_score {
            let scale = ScoreScale(importMode: appState.config?.active_import?.mode)
            parts.append("Import \(scale.format(score))")
        }
        if let rank = n.rank { parts.append("Rank \(ScoreScale.signed.format(rank))") }
        if let x = n.x { parts.append(String(format: "X %+.1f", x)) }
        if let y = n.y { parts.append(String(format: "Y %+.1f", y)) }
        return parts.joined(separator: " · ")
    }
}

// MARK: - Lightweight Tag Flow Layout (macOS 15+ & iOS 18+)

private struct InspectorTagFlow: Layout {
    var spacing: CGFloat = 5

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let maxWidth = proposal.width ?? 300
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(ProposedViewSize(width: maxWidth, height: nil))
            if x > 0 && x + size.width > maxWidth {
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
        return CGSize(width: maxWidth, height: y + rowHeight)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        var x = bounds.minX
        var y = bounds.minY
        var rowHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(ProposedViewSize(width: bounds.width, height: nil))
            if x > bounds.minX && x + size.width > bounds.maxX {
                x = bounds.minX
                y += rowHeight + spacing
                rowHeight = 0
            }
            subview.place(at: CGPoint(x: x, y: y), proposal: ProposedViewSize(size))
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
    }
}
