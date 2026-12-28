import MonLearnerCore
import SwiftUI

// MARK: - Unified Apple HIG Image Inspector (macOS, iPadOS & iOS 27)

public struct ImageInspectorView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    let isSheet: Bool
    let onDismiss: (() -> Void)?

    @ViewState private var neighborFilter: NeighborFilter = .all
    @ViewState private var showAllTags: Bool = false
    @ViewState private var copiedMD5: Bool = false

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
                            if !appState.inspectorHistory.isEmpty {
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
            copiedMD5 = false
        }
    }

    private var sheetTitle: String {
        guard let item = appState.inspectedImage else { return "Инспектор" }
        let id = appState.explainResult?.image_id ?? item.imageID
        return id.isEmpty ? "Инспектор" : "#\(id)"
    }

    private var panelHeader: some View {
        HStack(spacing: 8) {
            if !appState.inspectorHistory.isEmpty {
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
        if let item = appState.inspectedImage {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    heroPreview(item)
                    identityAndActions(item)
                    scoresSection(item)
                    artistStatsSection
                    tagsSection
                    neighborsSection(item)
                }
                .padding(14)
            }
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
        let effectiveLabel = item.hideScores ? nil : (explain?.label ?? item.label)
        let previewPath = !item.previewURL.isEmpty
            ? item.previewURL
            : (item.originalURL ?? "")

        return ZStack(alignment: .topLeading) {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .fill(HIGColor.controlBackground)
                .frame(maxWidth: .infinity)
                .frame(height: 220)
                .overlay {
                    if !previewPath.isEmpty {
                        RemoteImageView(path: previewPath, maxPixelSize: 720, contentMode: .fit)
                            .id(item.identity)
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
                if let rating = effectiveRating, !rating.isEmpty {
                    badgePill(rating, tint: HIGScoreColor.forRating(rating))
                }
                Spacer(minLength: 0)
                if let label = effectiveLabel {
                    badgePill(
                        label == 1 ? "import" : "no_import",
                        symbol: label == 1 ? "checkmark.circle.fill" : "xmark.circle.fill",
                        tint: label == 1 ? .green : .red
                    )
                }
            }
            .padding(8)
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
                Text(item.md5)
                    .font(.caption2.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                Spacer(minLength: 0)
                Button {
                    HIGClipboard.copy(item.md5)
                    HIGHaptics.selection()
                    copiedMD5 = true
                    Task {
                        try? await Task.sleep(for: .seconds(1.4))
                        copiedMD5 = false
                    }
                } label: {
                    Image(systemName: copiedMD5 ? "checkmark" : "doc.on.doc")
                        .foregroundStyle(copiedMD5 ? Color.green : Color.secondary)
                }
                .buttonStyle(.borderless)
                .controlSize(.small)
                .accessibilityLabel("Скопировать MD5")
                .help("Скопировать MD5")
            }

            HStack(spacing: 8) {
                Button {
                    HIGHaptics.selection()
                    appState.openInInference(md5: item.md5, gallery: resolvedGallery)
                    if isSheet { onDismiss?() }
                } label: {
                    Label("Хитмап", systemImage: "scope")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.small)
                .help("Открыть в Инференсе и рассчитать 48×48 хитмап")

                if let page = resolvedPage, !page.isEmpty {
                    Button {
                        appState.openExternalURL(page)
                    } label: {
                        Label("Monbooru", systemImage: "arrow.up.right.square")
                            .frame(maxWidth: .infinity)
                    }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
                    .help("Открыть страницу в Monbooru")
                }
            }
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
        if item.hideScores {
            HStack(spacing: 8) {
                Image(systemName: "eye.slash")
                    .foregroundStyle(.secondary)
                Text("Слепой режим: оценки и прогноз модели скрыты.")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .higContentCard(cornerRadius: 10)
        } else {
            let explain = appState.explainResult
            let axes = explain?.axes ?? appState.axes
            let threshold = explain?.threshold ?? 0.0
            let xVal = explain?.x
            let yVal = explain?.y
            let modelScore = item.modelScore ?? explain?.import_score
            let modelStd = explain?.import_std
            let rankScore = explain?.rank
            let rankStd = explain?.rank_std
            let arena = explain?.arena
            let elo = arena?.elo ?? item.elo
            let arenaScore = arena?.score ?? item.score
            let matches = arena?.matches ?? item.matches

            if xVal != nil || yVal != nil || modelScore != nil || rankScore != nil || elo != nil || arenaScore != nil {
                VStack(alignment: .leading, spacing: 10) {
                    Text("Оценки и модель")
                        .font(.subheadline.weight(.semibold))

                    VStack(spacing: 9) {
                        if let xVal {
                            bipolarGauge(title: "X · \(axes.x)", value: xVal, threshold: nil, tint: .blue)
                        }
                        if let yVal {
                            bipolarGauge(title: "Y · \(axes.y)", value: yVal, threshold: nil, tint: .teal)
                        }
                        if let modelScore {
                            let subtitle = modelStd.map { String(format: "±%.2f", $0) }
                            bipolarGauge(
                                title: "Import",
                                value: modelScore,
                                subtitle: subtitle,
                                threshold: threshold,
                                tint: HIGScoreColor.forScore(modelScore, threshold: threshold)
                            )
                        }
                        if let rankScore {
                            let subtitle = rankStd.map { String(format: "±%.2f", $0) }
                            bipolarGauge(
                                title: "Rank",
                                value: rankScore,
                                subtitle: subtitle,
                                threshold: 0,
                                tint: .purple
                            )
                        }
                        if let arenaScore {
                            let eloText = elo.map { String(format: "%.0f Elo", $0) }
                            bipolarGauge(
                                title: "Арена",
                                value: arenaScore,
                                subtitle: eloText,
                                threshold: 0,
                                tint: HIGScoreColor.forScore(arenaScore)
                            )
                        }
                    }

                    if elo != nil || matches != nil {
                        Divider()
                        HStack(spacing: 12) {
                            if let elo {
                                compactMetric("Elo", String(format: "%.0f", elo))
                            }
                            if let arena {
                                compactMetric("Боёв", "\(arena.matches) (\(arena.wins)В / \(arena.losses)П / \(arena.draws)Н)")
                            } else if let matches {
                                compactMetric("Боёв", "\(matches)")
                            }
                            Spacer(minLength: 0)
                        }
                    }
                }
                .padding(12)
                .higContentCard(cornerRadius: 12)
            }
        }
    }

    private func bipolarGauge(
        title: String,
        value: Double,
        subtitle: String? = nil,
        threshold: Double?,
        tint: Color
    ) -> some View {
        let clamped = max(-10.0, min(10.0, value))
        let frac = (clamped + 10.0) / 20.0
        let threshFrac = threshold.map { (max(-10.0, min(10.0, $0)) + 10.0) / 20.0 }

        return VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline, spacing: 6) {
                Text(title)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                Spacer(minLength: 0)
                if let subtitle {
                    Text(subtitle)
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
                Text(String(format: "%+.2f", value))
                    .font(.caption.weight(.semibold).monospacedDigit())
                    .foregroundStyle(.primary)
                    .contentTransition(reduceMotion ? .identity : .numericText())
            }
            GeometryReader { geo in
                let w = max(1, geo.size.width)
                let mid = w * 0.5
                let pos = w * frac
                let barStart = min(mid, pos)
                let barWidth = max(2, abs(pos - mid))

                ZStack(alignment: .leading) {
                    Capsule()
                        .fill(.primary.opacity(0.08))
                    Capsule()
                        .fill(tint.opacity(0.85))
                        .frame(width: barWidth)
                        .offset(x: barStart)
                    // Zero tick
                    Rectangle()
                        .fill(.secondary.opacity(0.45))
                        .frame(width: 1, height: 8)
                        .offset(x: mid - 0.5)
                    // Optional model threshold tick
                    if let threshFrac {
                        Rectangle()
                            .fill(Color.orange)
                            .frame(width: 1.5, height: 10)
                            .offset(x: w * threshFrac - 0.75)
                    }
                }
            }
            .frame(height: 6)
        }
    }

    private func compactMetric(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 1) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.caption.weight(.semibold).monospacedDigit())
        }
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
                    Text("Похожие соседи")
                        .font(.subheadline.weight(.semibold))
                    Spacer(minLength: 0)
                    if let explain = appState.explainResult, !explain.neighbors.isEmpty {
                        Text("\(explain.neighbors.count)")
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
                        Text("Нет похожих соседей в этой категории.")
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
            parts.append(String(format: "Модель %+.2f", score))
        }
        if let x = n.x, let y = n.y {
            parts.append(String(format: "X %+.1f · Y %+.1f", x, y))
        }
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
            let size = subview.sizeThatFits(.unspecified)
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
            let size = subview.sizeThatFits(.unspecified)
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
