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
    @Environment(\.colorSchemeContrast) private var contrast
    @Environment(\.dynamicTypeSize) private var dynamicTypeSize

    let isSheet: Bool
    let onDismiss: (() -> Void)?

    @ViewState private var neighborFilter: NeighborFilter = .all
    @ViewState private var showAllTags: Bool = false
    @ViewState private var copied: CopyField?

    private enum CopyField { case id, md5 }

    // macOS dims secondary labels in inactive inspector columns.
    private var detailColor: Color {
        contrast == .increased ? .primary : .primary.opacity(isSheet ? 0.86 : 0.78)
    }
    private var trackColor: Color { .primary.opacity(contrast == .increased ? 0.32 : 0.16) }

    private func indicatorColor(_ color: Color) -> Color {
        color.mix(with: .primary, by: contrast == .increased ? 0.32 : 0.16)
    }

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
        #if os(iOS)
        let headerButtonSize: CGFloat = 44
        #else
        let headerButtonSize: CGFloat = 28
        #endif
        return HStack(spacing: 8) {
            if canGoBack {
                Button {
                    appState.popInspector()
                } label: {
                    Label("Назад", systemImage: "chevron.left")
                        .labelStyle(.iconOnly)
                        .frame(minWidth: headerButtonSize, minHeight: headerButtonSize)
                        .contentShape(Rectangle())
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
                        .frame(minWidth: headerButtonSize, minHeight: headerButtonSize)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.borderless)
                #if os(macOS)
                .controlSize(.small)
                #endif
                .disabled(appState.isLoadingExplain)
                .accessibilityLabel("Обновить сведения")
                .help("Обновить сведения и соседей")
            }
        }
        .frame(minHeight: headerButtonSize)
        .padding(.horizontal, 14)
        .padding(.vertical, 5)
    }

    @ViewBuilder
    private var inspectorBody: some View {
        if appState.isTogglingSfw {
            ProgressView("Изменение режима SFW…")
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        } else if let item = appState.inspectedImage {
            GeometryReader { proxy in
                // Allow at least 300 pt per column, plus the margins and gutter.
                let wide = isSheet && proxy.size.width >= 648 && dynamicTypeSize < .xxLarge
                let layout = wide
                    ? AnyLayout(HStackLayout(alignment: .top, spacing: 16))
                    : AnyLayout(VStackLayout(alignment: .leading, spacing: 16))
                ScrollView {
                    VStack(alignment: .leading, spacing: 16) {
                        if item.hideScores {
                            Label(blindTitle(item), systemImage: "eye.slash")
                                .font(.headline)
                            heroPreview(item)
                        } else {
                            layout {
                                identityAndActions(item)
                                scoresSection(item)
                            }
                            layout {
                                arenaSection(item)
                                artistStatsSection
                            }
                            tagsSection
                            neighborsSection(item, wide: wide)
                            checksum(item)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(.horizontal, isSheet ? 16 : 14)
                    .padding(.vertical, 12)
                }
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
        let previewPath = !item.previewURL.isEmpty
            ? item.previewURL
            : (item.originalURL ?? "")
        let stacked = item.hideScores || dynamicTypeSize.isAccessibilitySize
        let thumbnailWidth: CGFloat = isSheet ? 124 : 108

        return RoundedRectangle(cornerRadius: 10, style: .continuous)
            .fill(HIGColor.controlBackground)
            .frame(width: stacked ? nil : thumbnailWidth, height: item.hideScores ? 268 : 124)
            .overlay {
                if !canPreview {
                    Label("Скрыто в режиме SFW", systemImage: "eye.slash")
                        .font(.callout)
                        .foregroundStyle(detailColor)
                        .multilineTextAlignment(.center)
                        .minimumScaleFactor(0.85)
                        .padding(8)
                } else if !previewPath.isEmpty {
                    RemoteImageView(path: previewPath, maxPixelSize: 720, contentMode: .fit)
                        .id(previewPath)
                        .padding(3)
                } else {
                    Image(systemName: "photo")
                        .font(.largeTitle)
                        .foregroundStyle(detailColor)
                }
            }
            .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
    }

    private func blindTitle(_ item: InspectedImage) -> String {
        guard appState.selectedSection == .arena else { return "Слепой режим" }
        switch item.imageID {
        case "A", "B": return "Слепой режим · \(item.imageID)"
        default: return "Слепой режим · A / B"
        }
    }

    // MARK: - Identity & Quick Actions

    private var actionHeight: CGFloat {
        #if os(iOS)
        // A floating 359 pt sheet scales its 375 pt content to 95.7%.
        isSheet ? 46 : 44
        #else
        28
        #endif
    }

    private func copyButton(_ field: CopyField, value: String) -> some View {
        let title = field == .id ? "Скопировать ID" : "Скопировать MD5"
        return Button {
            HIGClipboard.copy(value)
            HIGHaptics.selection()
            copied = field
        } label: {
            Image(systemName: copied == field ? "checkmark" : "doc.on.doc")
                .foregroundStyle(copied == field ? indicatorColor(.green) : detailColor)
                .font(.callout)
                .frame(minWidth: actionHeight, minHeight: actionHeight)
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
        let effectiveRating = item.rating ?? explain?.rating
        let effectiveLabel = explain?.label ?? item.label
        let layout = dynamicTypeSize.isAccessibilitySize
            ? AnyLayout(VStackLayout(alignment: .leading, spacing: 10))
            : AnyLayout(HStackLayout(spacing: 12))

        return VStack(alignment: .leading, spacing: 12) {
            layout {
                heroPreview(item)
                VStack(alignment: .leading, spacing: 5) {
                    HStack(spacing: 6) {
                        Text(resolvedID.isEmpty ? "Изображение" : "#\(resolvedID)")
                            .font(.title3.weight(.semibold).monospacedDigit())
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                        if !resolvedID.isEmpty {
                            copyButton(.id, value: resolvedID)
                        }
                        if appState.isLoadingExplain {
                            ProgressView().controlSize(.small)
                        }
                    }
                    InspectorTagFlow(spacing: 8) {
                        if !resolvedGallery.isEmpty {
                            Text(resolvedGallery)
                                .foregroundStyle(detailColor)
                        }
                        if let rating = effectiveRating, !rating.isEmpty {
                            HStack(spacing: 4) {
                                Circle().fill(indicatorColor(HIGScoreColor.forRating(rating)))
                                    .frame(width: 6, height: 6)
                                Text(rating)
                            }
                        }
                    }
                    .font(.subheadline)
                    if let label = effectiveLabel {
                        Label {
                            Text(label == 1 ? "Принято" : "Отклонено")
                                .fixedSize(horizontal: false, vertical: true)
                        } icon: {
                            Image(systemName: label == 1 ? "checkmark.circle.fill" : "xmark.circle.fill")
                                .foregroundStyle(indicatorColor(label == 1 ? .green : .red))
                        }
                        .font(.subheadline.weight(.medium))
                    }
                    if let meta = technicalSummary(explain) {
                        Text(meta)
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(detailColor)
                    }
                }
                .fixedSize(horizontal: false, vertical: true)
                .frame(maxWidth: .infinity, alignment: .leading)
            }

            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) {
                    quickActions(item, gallery: resolvedGallery, page: resolvedPage)
                }
                VStack(spacing: 6) {
                    quickActions(item, gallery: resolvedGallery, page: resolvedPage)
                }
            }
            .buttonStyle(.bordered)
            #if os(iOS)
            .controlSize(.large)
            #endif
        }
    }

    private func checksum(_ item: InspectedImage) -> some View {
        VStack(alignment: .leading, spacing: 0) {
            Divider()
            HStack(spacing: 8) {
                VStack(alignment: .leading, spacing: 3) {
                    Text("MD5").font(.caption.weight(.medium))
                    Text(item.md5)
                        .font(.caption.monospaced())
                        .textSelection(.enabled)
                        .fixedSize(horizontal: false, vertical: true)
                }
                Spacer(minLength: 0)
                copyButton(.md5, value: item.md5)
            }
            .foregroundStyle(detailColor)
            .padding(.top, 10)
        }
    }

    @ViewBuilder
    private func quickActions(_ item: InspectedImage, gallery: String, page: String?) -> some View {
        Button {
            HIGHaptics.selection()
            appState.openInInference(md5: item.md5, gallery: gallery)
            if isSheet { onDismiss?() }
        } label: {
            actionLabel("Хитмап", systemImage: "scope")
        }
        .help("Открыть в Инференсе и рассчитать 48×48 хитмап")

        if let page, !page.isEmpty {
            Button {
                appState.openExternalURL(page)
            } label: {
                actionLabel("Monbooru", systemImage: "arrow.up.right.square")
            }
            .help("Открыть страницу в Monbooru")
        }
    }

    private func actionLabel(_ title: LocalizedStringKey, systemImage: String) -> some View {
        Group {
            if dynamicTypeSize >= .accessibility3 {
                Text(title)
            } else {
                Label(title, systemImage: systemImage)
            }
        }
        .multilineTextAlignment(.center)
        .foregroundStyle(Color.primary)
        .frame(maxWidth: .infinity, minHeight: isSheet ? 24 : 18)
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

        if explain?.x != nil || explain?.y != nil || importScore != nil || rank != nil {
            VStack(alignment: .leading, spacing: 12) {
                let layout = dynamicTypeSize >= .xxLarge
                    ? AnyLayout(VStackLayout(alignment: .leading, spacing: 3))
                    : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: 8))
                layout {
                    Text("Оценки").font(.headline)
                    if dynamicTypeSize < .xxLarge { Spacer(minLength: 0) }
                    if importScore == nil || importScale == .signed {
                        Text("−10 … +10").font(.caption.monospacedDigit()).foregroundStyle(detailColor)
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
    }

    @ViewBuilder
    private func arenaSection(_ item: InspectedImage) -> some View {
        let arena = appState.explainResult?.arena
        let elo = arena?.elo ?? item.elo
        let arenaScore = arena?.score ?? item.score
        let matches = arena?.matches ?? item.matches
        if elo != nil || arenaScore != nil || matches != nil {
            VStack(alignment: .leading, spacing: 10) {
                if let arenaScore {
                    scoreGauge("Арена", value: arenaScore, tint: HIGScoreColor.forScore(arenaScore),
                               symbol: "trophy", titleFont: .headline)
                } else {
                    Text("Арена").font(.headline)
                }
                if elo != nil || matches != nil {
                    arenaMetrics {
                        if let elo { compactMetric("Elo", String(format: "%.0f", elo)) }
                        if let matches { compactMetric("Боёв", "\(matches)") }
                    }
                    if let arena {
                        Divider()
                        arenaMetrics {
                            compactMetric("Побед", "\(arena.wins)")
                            compactMetric("Поражений", "\(arena.losses)")
                            compactMetric("Ничьих", "\(arena.draws)")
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
        scale: ScoreScale = .signed, titleFont: Font = .subheadline.weight(.medium)
    ) -> some View {
        let readout = scale.format(value)
        let uncertainty = deviation.map { scale.format($0, deviation: true) }
        let fill = indicatorColor(tint)
        let marker = indicatorColor(.orange)
        let heading = HStack(spacing: 5) {
            if let symbol {
                Image(systemName: symbol).foregroundStyle(fill).accessibilityHidden(true)
            }
            Text(title)
        }
        .font(titleFont)
        let number = Text(readout)
            .font(.body.weight(.semibold).monospacedDigit())
            .contentTransition(reduceMotion ? .identity : .numericText())
        let error = uncertainty.map { Text($0).font(.caption.monospacedDigit()).foregroundStyle(detailColor) }

        return VStack(alignment: .leading, spacing: 4) {
            ViewThatFits(in: .horizontal) {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    heading
                    Spacer(minLength: 0)
                    number
                    error
                }
                VStack(alignment: .leading, spacing: 2) {
                    heading
                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                        number
                        error
                    }
                }
                VStack(alignment: .leading, spacing: 3) {
                    heading
                    number
                    error
                }
            }
            GeometryReader { proxy in
                let width = max(0, proxy.size.width - 2)
                let mid = 1 + width / 2
                let baseline = scale.fraction(0) * width
                let end = scale.fraction(value) * width
                ZStack {
                    Capsule()
                        .fill(trackColor)
                        .frame(width: width, height: 6)
                    Capsule()
                        .fill(fill.gradient)
                        .frame(width: abs(end - baseline), height: 6)
                        .offset(x: (baseline + end - width) / 2)
                    if scale == .signed {
                        Rectangle()
                            .fill(detailColor)
                            .frame(width: 1.5, height: 12)
                    }
                    if let threshold {
                        let offset = (scale.fraction(threshold) - 0.5) * width
                        if scale == .probability || abs(offset) > 2 {
                            Rectangle()
                                .fill(marker)
                                .frame(width: 2, height: 10)
                                .padding(.horizontal, 1)
                                .background(HIGColor.controlBackground)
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
                    Capsule().fill(marker).frame(width: 2, height: 9)
                    Text("Порог \(scale.format(threshold))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(detailColor)
                }
            }
        }
        .accessibilityElement(children: .combine)
    }

    @ViewBuilder
    private func arenaMetrics<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        if dynamicTypeSize >= .xxLarge {
            VStack(alignment: .leading, spacing: 8) { content() }
        } else {
            Grid(alignment: .topLeading, horizontalSpacing: 8) {
                GridRow { content() }
            }
        }
    }

    @ViewBuilder
    private func compactMetric(_ label: String, _ value: String) -> some View {
        if dynamicTypeSize >= .xxLarge {
            LabeledContent(label) {
                Text(value).foregroundStyle(Color.primary)
            }
            .font(.subheadline.monospacedDigit())
        } else {
            VStack(alignment: .leading, spacing: 2) {
                Text(label)
                    .font(.caption)
                    .foregroundStyle(detailColor)
                Text(value)
                    .font(.body.weight(.medium).monospacedDigit())
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityElement(children: .combine)
        }
    }

    // MARK: - Artist Stats

    @ViewBuilder
    private var artistStatsSection: some View {
        if let artists = appState.explainResult?.artist_stats, !artists.isEmpty {
            VStack(alignment: .leading, spacing: 8) {
                Text("Статистика художника")
                    .font(.headline)
                ForEach(artists) { artist in
                    Button {
                        HIGHaptics.selection()
                        appState.openInViewer(query: "artist:\(artist.artist.replacingOccurrences(of: " ", with: "_"))")
                        if isSheet { onDismiss?() }
                    } label: {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text(artist.artist)
                                    .font(.subheadline.weight(.semibold))
                                    .multilineTextAlignment(.leading)
                                    .fixedSize(horizontal: false, vertical: true)
                                Spacer(minLength: 4)
                                Image(systemName: "magnifyingglass").foregroundStyle(detailColor)
                            }
                            Text("\(artist.imported)+ / \(artist.rejected)− · \(Int(round(artist.rate * 100)))%")
                                .font(.caption.monospacedDigit())
                                .foregroundStyle(detailColor)
                            GeometryReader { proxy in
                                Capsule()
                                    .fill(trackColor)
                                    .overlay(alignment: .leading) {
                                        Capsule()
                                            .fill(indicatorColor(.accentColor))
                                            .frame(width: proxy.size.width * max(0, min(1, artist.rate)))
                                    }
                            }
                            .frame(height: 4)
                        }
                        .padding(12)
                        .higContentCard()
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
                        .font(.headline)
                        .monospacedDigit()
                    Spacer(minLength: 0)
                    if tags.count > visibleLimit {
                        Button(showAllTags ? "Свернуть" : "Все \(tags.count)") {
                            showAllTags.toggle()
                        }
                        .buttonStyle(.borderless)
                        .foregroundStyle(Color.primary)
                        .font(.subheadline.weight(.medium))
                        .frame(minHeight: actionHeight)
                    }
                }

                InspectorTagFlow(spacing: 6) {
                    ForEach(shown) { tag in
                        let queryToken = tag.category == "general" ? tag.name : "\(tag.category):\(tag.name)"
                        Button {
                            HIGHaptics.selection()
                            appState.openInViewer(query: queryToken)
                            if isSheet { onDismiss?() }
                        } label: {
                            Text(tag.name)
                                .font(.subheadline)
                                .foregroundStyle(.primary)
                                .multilineTextAlignment(.leading)
                                .fixedSize(horizontal: false, vertical: true)
                                .padding(.horizontal, 10)
                                #if os(iOS)
                                .padding(.vertical, 7)
                                .frame(minWidth: 36, minHeight: 36)
                                #else
                                .padding(.vertical, 5)
                                .frame(minWidth: 28, minHeight: 28)
                                #endif
                                .background(
                                    tagColor(tag.category).opacity(0.14),
                                    in: RoundedRectangle(cornerRadius: 9, style: .continuous)
                                )
                                .contentShape(Rectangle())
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
    private func neighborsSection(_ item: InspectedImage, wide: Bool) -> some View {
        if item.hideScores {
            EmptyView()
        } else if appState.config?.similarityEnabled == false || appState.explainResult?.similarity_disabled == true {
            EmptyView()
        } else {
            VStack(alignment: .leading, spacing: 8) {
                HStack {
                    Text("Похожие изображения")
                        .font(.headline)
                    Spacer(minLength: 0)
                    if let explain = appState.explainResult {
                        Text("\(visibleNeighbors(explain.neighbors).count)")
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(detailColor)
                    }
                }

                if let err = appState.explainError {
                    VStack(alignment: .leading, spacing: 6) {
                        Text(err)
                            .font(.callout)
                            .foregroundStyle(detailColor)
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
                        .higSegmentedPicker()
                        .labelsHidden()
                        #if os(macOS)
                        .controlSize(.small)
                        #endif
                    }

                    if !filtered.isEmpty {
                        let standardCount = wide ? 4 : 3
                        let count = dynamicTypeSize >= .accessibility4 ? 1 : (dynamicTypeSize >= .xxLarge ? 2 : standardCount)
                        let columns = Array(repeating: GridItem(.flexible(), spacing: 8), count: count)
                        LazyVGrid(columns: columns, spacing: 10) {
                            ForEach(filtered.prefix(9)) { neighbor in
                                neighborTile(neighbor)
                            }
                        }
                    } else if let problem = explain.problem {
                        Text(problem)
                            .font(.callout)
                            .foregroundStyle(detailColor)
                    } else {
                        Text("В этой категории нет похожих изображений.")
                            .font(.callout)
                            .foregroundStyle(detailColor)
                    }
                } else if appState.isLoadingExplain {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text("Поиск похожих изображений…")
                            .font(.callout)
                            .foregroundStyle(detailColor)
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
            VStack(spacing: 5) {
                RoundedRectangle(cornerRadius: 8, style: .continuous)
                    .fill(HIGColor.controlBackground)
                    .aspectRatio(1, contentMode: .fit)
                    .overlay {
                        if let preview = neighbor.preview_url, !preview.isEmpty {
                            RemoteImageView(path: preview, maxPixelSize: 220, contentMode: .fit)
                                .id(inspected.identity)
                        } else {
                            Image(systemName: "photo").foregroundStyle(detailColor)
                        }
                    }
                    .clipShape(RoundedRectangle(cornerRadius: 8, style: .continuous))
                HStack(spacing: 4) {
                    if let label = neighbor.label {
                        Image(systemName: label == 1 ? "checkmark.circle.fill" : "minus.circle.fill")
                            .foregroundStyle(indicatorColor(label == 1 ? .green : .red))
                    }
                    Text("\(percent)%")
                }
                .font(.caption.weight(.medium).monospacedDigit())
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

// MARK: - Wrapping layout for metadata and tags

private struct InspectorTagFlow: Layout {
    var spacing: CGFloat = 5

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        arrange(subviews, width: proposal.width)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        _ = arrange(subviews, width: bounds.width, origin: bounds.origin)
    }

    // Stacks can ask for an unbounded proposal while measuring. Return the natural
    // width in that case, and wrap long labels with the same proposal in both passes.
    private func arrange(_ subviews: Subviews, width: CGFloat?, origin: CGPoint? = nil) -> CGSize {
        let limit = width.flatMap { $0.isFinite ? max(0, $0) : nil }
        let proposal = ProposedViewSize(width: limit, height: nil)
        var x: CGFloat = 0
        var y: CGFloat = 0
        var rowHeight: CGFloat = 0
        for subview in subviews {
            let size = subview.sizeThatFits(proposal)
            if let limit, x > 0, x + size.width > limit {
                x = 0
                y += rowHeight + spacing
                rowHeight = 0
            }
            if let origin {
                let point = CGPoint(x: origin.x + x, y: origin.y + y)
                subview.place(at: point, anchor: .topLeading, proposal: ProposedViewSize(size))
            }
            x += size.width + spacing
            rowHeight = max(rowHeight, size.height)
        }
        return CGSize(width: limit ?? max(0, x - spacing), height: y + rowHeight)
    }
}
