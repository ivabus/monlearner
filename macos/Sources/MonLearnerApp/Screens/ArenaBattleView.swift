import AppKit
import MonLearnerCore
import SwiftUI

public struct ArenaBattleView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @FocusState private var stageFocused: Bool

    @ViewState private var mode = ArenaSubTab.battle.savedValue("mode", default: "mixed", allowed: [
        "mixed", "smart", "bridge", "top", "balanced", "random", "challenger",
    ])
    @ViewState private var preferredRatingMode = BattleRatingMode(
        rawValue: ArenaSubTab.battle.savedValue("ratingMode", default: "")
    )
    @ViewState private var filters = BattleFilters.restored()
    @ViewState private var filtersPresented = false
    @ViewState private var showScores = ArenaSubTab.battle.savedValue("showScores", default: false)
    @ViewState private var loupeEnabled = ArenaSubTab.battle.savedValue("loupeEnabled", default: false)

    @ViewState private var stats: ArenaStatsDTO?
    @ViewState private var summary: ChallengerSummaryDTO?
    @ViewState private var summaryError: String?
    @ViewState private var currentPair: ArenaPairDTO?
    @ViewState private var queue: [ArenaPairDTO] = []
    @ViewState private var failedMD5s: Set<String> = []
    @ViewState private var leftImage: CGImage?
    @ViewState private var rightImage: CGImage?
    @ViewState private var undoHistory: [PlayedPair] = []
    @ViewState private var lastResult: VoteResult?
    @ViewState private var ratings: [String: RatingChange] = [:]
    @ViewState private var pendingVote: VoteRequest?
    @ViewState private var highlight: Outcome?
    @ViewState private var hoveredSide: Outcome?
    @ViewState private var undoPulse = 0

    @ViewState private var activeNonce: Int?
    @ViewState private var pairError: String?
    @ViewState private var pairTask: Task<Void, Never>?
    @ViewState private var operation: Task<Void, Never>?
    @ViewState private var summaryTask: Task<Void, Never>?

    public init() {}

    // Follow the server default only until the user picks a rating mode.
    private var ratingMode: BattleRatingMode {
        preferredRatingMode ?? BattleRatingMode(rawValue: stats?.rating_mode ?? "") ?? .bradleyTerry
    }

    private var isCurrent: Bool { activeNonce == appState.sfwNonce }
    private var locked: Bool { operation != nil || pendingVote != nil || !isCurrent || appState.isTogglingSfw }
    private var canVote: Bool { !locked && currentPair != nil && leftImage != nil && rightImage != nil }
    private var canUndo: Bool { !locked && stats?.can_undo == true && stats?.last_match != nil }

    public var body: some View {
        GeometryReader { proxy in
            let compact = proxy.size.width < 750
            VStack(spacing: 10) {
                controls(compact: compact)
                if let stats, isCurrent {
                    statusRow(stats, width: proxy.size.width)
                }
                if mode == "challenger" { challengerBanner }
                stage
                if let pendingVote, operation == nil, isCurrent {
                    HStack {
                        Text("Голос не подтверждён · \(pendingVote.outcome.title)")
                        Button("Повторить отправку") { sendVote(pendingVote) }
                        Button("Обновить") {
                            self.pendingVote = nil
                            clearPairs()
                            reload()
                        }
                        .help("Сверить состояние с сервером без повторной отправки")
                    }
                    .font(.callout)
                }
                ViewThatFits(in: .horizontal) {
                    actionBar(compact: false)
                    actionBar(compact: true)
                }
            }
            .padding(.horizontal, compact ? 10 : 16)
            .padding(.vertical, 12)
            .frame(width: proxy.size.width, height: proxy.size.height)
        }
        .defaultFocus($stageFocused, true)
        .onChange(of: loupeEnabled) { ArenaSubTab.battle.save(loupeEnabled, for: "loupeEnabled") }
        .onChange(of: showScores) { ArenaSubTab.battle.save(showScores, for: "showScores") }
        .onChange(of: mode) { _, _ in
            ArenaSubTab.battle.save(mode, for: "mode")
            resetPairs()
            refreshSummary()
        }
        .onChange(of: appState.sfwNonce) { _, _ in synchronizeSession() }
        .task(id: appState.sfwNonce) { synchronizeSession() }
        .onDisappear { clearSession() }
    }

    // MARK: - Filters and progress

    private func controls(compact: Bool) -> some View {
        HStack(spacing: 8) {
            Picker("Подбор пары", selection: $mode) {
                Text("Смешанный").tag("mixed")
                Text("Умный").tag("smart")
                Text("Связать цепи").tag("bridge")
                Text("Топ").tag("top")
                Text("Близкий Elo").tag("balanced")
                Text("Случайный").tag("random")
                Text("Турнир моделей").tag("challenger")
            }
            .labelsHidden()
            .frame(maxWidth: 165)
            .help("Подбор пары")

            Picker("Расчёт рейтинга", selection: Binding(
                get: { ratingMode },
                set: selectRatingMode
            )) {
                Text("Bradley–Terry").tag(BattleRatingMode.bradleyTerry)
                Text("Elo").tag(BattleRatingMode.elo)
            }
            .labelsHidden()
            .frame(maxWidth: 130)
            .help("Расчёт рейтинга для голосования и отмены")

            Toggle(isOn: mode == "challenger" ? .constant(false) : $showScores) {
                Label("Показывать оценки", systemImage: showScores && mode != "challenger" ? "eye" : "eye.slash")
            }
            .toggleStyle(.button)
            .labelStyle(.iconOnly)
            .disabled(mode == "challenger")
            .help(mode == "challenger" ? "В турнире оценки скрыты" : "Показывать оценки до выбора")

            Spacer(minLength: 0)
            if !compact, !filters.query.isEmpty {
                Text(filters.query)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .help(filters.query)
            }

            Button {
                filtersPresented = true
            } label: {
                Label("Фильтры", systemImage: filters != filters.cleared(sfw: appState.sfw)
                      ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle")
                    .labelStyle(.iconOnly)
            }
            .help(filters.query.isEmpty ? "Фильтры и запрос Monbooru" : filters.query)
            .popover(isPresented: $filtersPresented) {
                BattleFilterForm(filters: filters, sfw: appState.sfw) { updated in
                    filtersPresented = false
                    guard updated != filters else { return }
                    filters = updated
                    updated.save(sfw: appState.sfw)
                    resetPairs()
                }
            }

            Divider().frame(height: 16)
            if operation != nil && currentPair != nil && pendingVote == nil {
                ProgressView().controlSize(.small)
            } else if compact {
                Menu("Действия", systemImage: "ellipsis.circle") { maintenanceButtons }
                    .labelStyle(.iconOnly)
                    .menuIndicator(.hidden)
                    .fixedSize()
            } else {
                maintenanceButtons
            }
        }
        .controlSize(.small)
        .disabled(locked || stats == nil)
    }

    @ViewBuilder private var maintenanceButtons: some View {
        Button("Из ленты", systemImage: "tray.and.arrow.down", action: ingest)
            .help("Подтянуть из ленты")
        Button("Пересчитать BT", systemImage: "arrow.triangle.2.circlepath", action: recompute)
            .disabled(stats?.items_count == 0)
            .help("Пересчитать рейтинг Bradley–Terry")
    }

    private func statusRow(_ stats: ArenaStatsDTO, width: CGFloat) -> some View {
        let reached = stats.today_matches >= stats.daily_goal
        let layout = width >= 930 ? AnyLayout(HStackLayout(spacing: 8)) : AnyLayout(VStackLayout(spacing: 6))
        return layout {
            ScrollView(.horizontal) {
                HStack(spacing: 12) {
                    MetricPill("Сегодня \(stats.today_matches) / \(stats.daily_goal)", tint: reached ? .green : .accentColor)
                        .help(reached ? "Дневная цель достигнута" : "Бои за сегодня")
                    Text("Пул \(stats.items_count)")
                    Text("Бои \(stats.active_matches)")
                    Text("Сравнено \(stats.compared_items)")
                    Text("Пружиной +\(stats.spring_linked_items ?? 0)")
                }
                .foregroundStyle(.secondary)
                .font(.caption.monospacedDigit())
                .contentTransition(.numericText())
            }
            .scrollIndicators(.hidden)
            if let lastResult { resultPill(lastResult) }
        }
        .fixedSize(horizontal: false, vertical: true)
        .animation(reduceMotion ? nil : HIGMotion.smooth, value: stats)
    }

    @ViewBuilder private var challengerBanner: some View {
        HStack(spacing: 10) {
            Label("Слепой турнир", systemImage: "trophy")
                .fontWeight(.medium)
            if let summary, summary.available {
                ScrollView(.horizontal) {
                    HStack(spacing: 12) {
                        Text("Расхождений \(summary.reversals)")
                        Text("Голосов \(summary.votes)")
                        Text("Кандидат \(summary.candidate_wins) — \(summary.active_wins) Активная")
                        Text("Ничьих \(summary.draws)")
                        if let rate = summary.candidate_win_rate {
                            Text(rate, format: .percent.precision(.fractionLength(1)))
                                .fontWeight(.semibold)
                                .help("Доля побед кандидата без ничьих")
                        }
                    }
                }
                .scrollIndicators(.hidden)
            } else {
                Text(summaryError ?? summary?.problem ?? (summary == nil ? "Загрузка итогов…" : "Нет модели для сравнения"))
                    .foregroundStyle(.secondary)
                    .lineLimit(2)
                Spacer(minLength: 0)
            }
        }
        .fixedSize(horizontal: false, vertical: true)
        .font(.caption.monospacedDigit())
        .contentTransition(.numericText())
        .animation(reduceMotion ? nil : HIGMotion.smooth, value: summary)
        .padding(.horizontal, 10)
        .padding(.vertical, 6)
        .higContentCard(cornerRadius: 8)
    }

    // MARK: - Image stage

    private var stage: some View {
        // Keep one focus target as loading, error and battle content replace each other.
        ZStack {
            if isCurrent, !appState.isTogglingSfw, let pair = currentPair, allowed(pair) {
                HStack(spacing: 10) {
                    card(pair.left, side: .left, image: $leftImage)
                    card(pair.right, side: .right, image: $rightImage)
                }
                .onDisappear { hoveredSide = nil }
            } else if !isCurrent || operation != nil || pairTask != nil || appState.isTogglingSfw {
                ProgressView("Подбираю пару…")
            } else {
                HIGEmptyState(
                    pairError == nil ? "Нет подходящих пар" : "Не удалось загрузить бой",
                    symbol: "photo.on.rectangle.angled",
                    message: pairError ?? "Измените фильтры или подтяните изображения из ленты.",
                    actionTitle: "Повторить подбор",
                    action: reload
                )
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .focusable()
        .focusEffectDisabled()
        .focused($stageFocused)
        .onKeyPress(phases: .down, action: handleKey)
    }

    private func card(_ item: ArenaItemDTO, side: Outcome, image: Binding<CGImage?>) -> some View {
        let selected = highlight == side || highlight == .draw
        let canSelect = canVote && !loupeEnabled
        let hovered = canSelect && hoveredSide == side
        let choice = side == .left ? "A" : "B"
        // A decode can finish between advancing the queue and SwiftUI removing the old card.
        let currentImage = Binding<CGImage?>(
            get: { image.wrappedValue },
            set: { bitmap in
                let visible = side == .left ? currentPair?.left : currentPair?.right
                guard isCurrent, visible?.md5 == item.md5 else { return }
                image.wrappedValue = bitmap
                if bitmap != nil { failedMD5s.remove(item.md5) }
            }
        )
        return VStack(spacing: 0) {
            BattleBitmap(
                item: item,
                image: currentImage,
                loupeEnabled: loupeEnabled,
                onFailure: { excludeFailedImage(item.md5) },
                onSelect: canSelect ? { vote(side) } : nil
            )
            .id(item.md5)
            .help(canSelect ? "Кликните, чтобы выбрать \(choice)" : "")
            .onHover { inside in
                if inside { hoveredSide = side }
                else if hoveredSide == side { hoveredSide = nil }
            }
            Divider()
            caption(item, side: side)
                .padding(.horizontal, 9)
                .padding(.vertical, 7)
        }
        .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
        .clipShape(RoundedRectangle(cornerRadius: 12, style: .continuous))
        .higContentCard(selected: selected)
        .overlay {
            RoundedRectangle(cornerRadius: 12, style: .continuous)
                .strokeBorder(Color.accentColor.opacity(hovered ? 0.5 : 0), lineWidth: 1.5)
                .allowsHitTesting(false)
                .animation(reduceMotion ? nil : HIGMotion.gentle, value: hovered)
        }
        .animation(reduceMotion ? nil : HIGMotion.snappy, value: selected)
    }

    private func caption(_ item: ArenaItemDTO, side: Outcome) -> some View {
        let source = switch item.source {
        case "import_dataset": "Датасет"
        case "inbox": "Лента"
        default: "Вручную"
        }
        let score = ratings[item.md5]?.score_after ?? item.score
        let elo = ratings[item.md5]?.elo_after ?? item.elo
        let badges = HStack(spacing: 5) {
            MetricPill(item.rating, tint: HIGScoreColor.forRating(item.rating))
            MetricPill(source)
            if showScores && mode != "challenger" {
                MetricPill(String(format: "%.0f Elo · %+.2f", elo, score), tint: HIGScoreColor.forScore(score))
            }
        }
        let identity = HStack(spacing: 7) {
            MetricPill(side == .left ? "A" : "B", tint: .accentColor)
            Button("#\(item.image_id)") {
                if let page = item.page, !page.isEmpty {
                    appState.openExternalURL(appState.client.url(path: page).absoluteString)
                }
            }
            .buttonStyle(.link)
            .disabled(item.page?.isEmpty != false)
            .help("Открыть в Monbooru")
        }
        let info = Button("Инспектор", systemImage: "info.circle") {
            inspect(item)
        }
        .buttonStyle(.borderless)
        .labelStyle(.iconOnly)
        .help("Показать сведения об изображении")

        return ViewThatFits(in: .horizontal) {
            HStack(spacing: 7) { identity; badges; Spacer(minLength: 0); info }
            VStack(alignment: .leading, spacing: 4) {
                HStack { identity; Spacer(minLength: 0); info }
                ScrollView(.horizontal) { badges }.scrollIndicators(.hidden)
            }
        }
        .lineLimit(1)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func inspect(_ item: ArenaItemDTO) {
        guard isCurrent, !appState.isTogglingSfw, !appState.sfw || item.rating == "general" else { return }
        let image = InspectedImage(arena: item, hideScores: mode == "challenger")
        if mode == "challenger" {
            // The normal inspector also fetches a model score from /api/explain.
            appState.clearInspector()
            appState.inspectedImage = image
            if !appState.suppressInspector { appState.showInspector = true }
        } else {
            appState.inspect(image)
        }
    }

    // MARK: - Floating controls

    private func actionBar(compact: Bool) -> some View {
        HStack(spacing: compact ? 6 : 12) {
            GlassActionGroup(spacing: compact ? 5 : 8) {
                voteButton(.left, symbol: "arrow.left", compact: compact)
                voteButton(.draw, symbol: "arrow.down", compact: compact)
                voteButton(.right, symbol: "arrow.right", compact: compact)
            }
            .controlSize(compact ? .regular : .large)

            Divider().frame(height: 24)

            GlassActionGroup(spacing: compact ? 5 : 8) {
                Button {
                    advance()
                } label: {
                    if compact {
                        Image(systemName: "forward.end")
                    } else {
                        Label("Пропустить", systemImage: "forward.end")
                    }
                }
                .higGlassButton()
                .accessibilityLabel("Пропустить")
                .help("Пропустить пару (Пробел или N)")
                .disabled(locked || currentPair == nil)

                Button(action: undo) {
                    HStack(spacing: 5) {
                        Image(systemName: "arrow.uturn.backward")
                            .symbolEffect(.bounce, value: reduceMotion ? 0 : undoPulse)
                        if !compact { Text("Отменить") }
                    }
                }
                .higGlassButton()
                .accessibilityLabel("Отменить последний бой")
                .help("Отменить последний бой (Z)")
                .disabled(!canUndo)
            }
            .controlSize(compact ? .regular : .large)

            Divider().frame(height: 24)

            Button {
                loupeEnabled.toggle()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: loupeEnabled ? "minus.magnifyingglass" : "plus.magnifyingglass")
                        .symbolEffect(.bounce, value: !reduceMotion && loupeEnabled)
                    if !compact { Text("Лупа 100%").monospacedDigit() }
                }
                .foregroundStyle(loupeEnabled ? Color.accentColor : Color.primary)
                .padding(.horizontal, 12)
                .frame(height: 32)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .floatingGlassChrome(in: Capsule())
            .accessibilityLabel("Лупа 100%")
            .accessibilityValue(loupeEnabled ? "Включена" : "Выключена")
            .help("Лупа 100% (L) · Масштаб можно менять жестом")
            .disabled(currentPair == nil)
        }
    }

    private func voteButton(_ outcome: Outcome, symbol: String, compact: Bool) -> some View {
        Button {
            vote(outcome)
        } label: {
            HStack(spacing: 5) {
                if outcome != .right { voteIcon(symbol, outcome: outcome) }
                if !compact || outcome != .draw {
                    Text(compact ? (outcome == .left ? "A" : "B") : outcome.title)
                }
                if outcome == .right { voteIcon(symbol, outcome: outcome) }
            }
        }
        .higGlassButton()
        .accessibilityLabel(outcome.title)
        .help(outcome.hint)
        .disabled(!canVote)
    }

    private func voteIcon(_ symbol: String, outcome: Outcome) -> some View {
        Image(systemName: symbol)
            .symbolEffect(.bounce, value: !reduceMotion && highlight == outcome)
    }

    private func resultPill(_ result: VoteResult) -> some View {
        HStack(spacing: 9) {
            if let outcome = result.match?.outcome {
                Text(outcome.title).fontWeight(.semibold)
            }
            Text(String(format: "ΔElo %+.0f / %+.0f", result.left.delta_elo, result.right.delta_elo))
            Text(String(format: "Δscore %+.2f / %+.2f", result.left.delta_score, result.right.delta_score))
                .foregroundStyle(.secondary)
            Button("Отменить", systemImage: "arrow.uturn.backward", action: undo)
                .labelStyle(.iconOnly)
                .buttonStyle(.borderless)
                .disabled(!canUndo)
                .help("Отменить последний бой (Z)")
        }
        .font(.caption.monospacedDigit())
        .lineLimit(1)
        .contentTransition(.numericText())
        .padding(.horizontal, 10)
        .padding(.vertical, 5)
        .higContentCard(cornerRadius: 8)
        .help("Изменения рейтинга и оценки · A / B")
    }

    private func handleKey(_ press: KeyPress) -> KeyPress.Result {
        guard stageFocused, !filtersPresented, press.modifiers.intersection([.command, .control, .option, .shift]).isEmpty,
              !(NSApp.keyWindow?.firstResponder is NSTextView) else { return .ignored }
        switch press.key {
        case "a", .leftArrow: vote(.left)
        case "d", .rightArrow: vote(.right)
        case "s", .downArrow: vote(.draw)
        case "n", .space: advance()
        case "z": undo()
        case "l" where currentPair != nil: loupeEnabled.toggle()
        default: return .ignored
        }
        return .handled
    }
}

// MARK: - Session and pair queue

private extension ArenaBattleView {
    func synchronizeSession() {
        guard !isCurrent else { return }
        clearSession()
        activeNonce = appState.sfwNonce
        reload()
    }

    func clearSession() {
        activeNonce = nil
        operation?.cancel()
        operation = nil
        summaryTask?.cancel()
        summaryTask = nil
        filtersPresented = false
        stats = nil
        summary = nil
        summaryError = nil
        pendingVote = nil
        highlight = nil
        failedMD5s.removeAll()
        clearPairs()
    }

    func reload() {
        pairError = nil
        perform { try await loadState() }
    }

    func loadState() async throws {
        let state: ArenaStatsDTO = try await appState.client.get("/api/arena/state")
        try checkSession()
        updateStats(state)
        resetPairs()
    }

    func updateStats(_ state: ArenaStatsDTO) {
        stats = state
        if state.sfw == true && !appState.sfw {
            appState.applySfwState(enabled: true, version: appState.sfwVersion, epoch: appState.sfwEpoch)
            return
        }
        refreshSummary()
    }

    func refreshSummary() {
        summaryTask?.cancel()
        summaryError = nil
        guard isCurrent, mode == "challenger" else {
            summary = nil
            return
        }
        summaryTask = Task {
            do {
                let data: ChallengerSummaryDTO = try await appState.client.get("/api/arena/challenger-summary")
                try checkSession()
                summary = data
            } catch {
                guard !Task.isCancelled, isCurrent else { return }
                summary = nil
                summaryError = error.localizedDescription
            }
        }
    }

    func allowed(_ pair: ArenaPairDTO) -> Bool {
        !appState.sfw || (pair.left.rating == "general" && pair.right.rating == "general")
    }

    func clearPairs() {
        resetQueue()
        undoHistory.removeAll()
        ratings.removeAll()
        display(nil)
    }

    func resetQueue() {
        pairTask?.cancel()
        pairTask = nil
        pairError = nil
        queue.removeAll()
        lastResult = nil
    }

    func resetPairs() {
        clearPairs()
        refill()
    }

    func display(_ pair: ArenaPairDTO?) {
        currentPair = pair
        leftImage = pair.flatMap { cachedBitmap($0.left) }
        rightImage = pair.flatMap { cachedBitmap($0.right) }
        guard let pair else { return }
        if mode == "challenger", let inspected = appState.inspectedImage,
           inspected.md5 == pair.left.md5 || inspected.md5 == pair.right.md5 {
            appState.clearInspector()
        }
        appState.imageCache.prefetch(
            paths: [pair.left.original_url, pair.right.original_url],
            maxPixelSize: BattleBitmap.displaySize
        )
        prefetchPreviews()
    }

    func cachedBitmap(_ item: ArenaItemDTO) -> CGImage? {
        appState.imageCache.cachedImage(path: item.original_url)
            ?? appState.imageCache.cachedImage(path: item.original_url, maxPixelSize: BattleBitmap.displaySize)
            ?? appState.imageCache.cachedImage(path: item.preview_url, maxPixelSize: BattleBitmap.previewSize)
    }

    func prefetchPreviews() {
        let upcomingOriginals = queue.prefix(2).flatMap { [$0.left.original_url, $0.right.original_url] }
        let upcomingPreviews = queue.prefix(5).flatMap { [$0.left.preview_url, $0.right.preview_url] }
        appState.imageCache.prefetch(paths: upcomingPreviews, maxPixelSize: BattleBitmap.previewSize)
        appState.imageCache.prefetch(paths: upcomingOriginals, maxPixelSize: BattleBitmap.displaySize)
    }

    func excludeFailedImage(_ md5: String) {
        guard isCurrent, let pair = currentPair, pair.left.md5 == md5 || pair.right.md5 == md5,
              failedMD5s.insert(md5).inserted else { return }
        queue.removeAll { $0.left.md5 == md5 || $0.right.md5 == md5 }
        // An in-flight refill was selected without this exclusion.
        pairTask?.cancel()
        pairTask = nil
        refill()
    }

    func advance() {
        guard !locked, currentPair != nil else { return }
        displayNext()
    }

    func displayNext() {
        display(queue.isEmpty ? nil : queue.removeFirst())
        refill()
    }

    func refill() {
        guard isCurrent, pairTask == nil, queue.count <= 4 else { return }
        let reserved = [currentPair?.id].compactMap { $0 } + queue.map(\.id)
        var query = filters.parameters(mode: mode, sfw: appState.sfw, excluding: reserved)
        if !failedMD5s.isEmpty {
            query.append(URLQueryItem(name: "exclude_md5", value: failedMD5s.sorted().joined(separator: ",")))
        }
        pairError = nil
        pairTask = Task {
            do {
                let response: ArenaPairsResponseDTO = try await appState.client.get("/api/arena/pairs", query: query)
                try checkSession()
                pairTask = nil
                var seen = Set(reserved)
                for pair in response.pairs where allowed(pair) && !failedMD5s.contains(pair.left.md5)
                    && !failedMD5s.contains(pair.right.md5) && seen.insert(pair.id).inserted {
                    queue.append(pair)
                }
                if currentPair == nil {
                    if !queue.isEmpty {
                        displayNext()
                    } else if !reserved.isEmpty {
                        // The last reserved pair was consumed while this request was in flight.
                        refill()
                    }
                } else {
                    prefetchPreviews()
                }
            } catch {
                guard !Task.isCancelled, isCurrent else { return }
                pairTask = nil
                pairError = error.localizedDescription
            }
        }
    }
}

// MARK: - Mutations

private extension ArenaBattleView {
    func checkSession() throws {
        try Task.checkCancellation()
        guard isCurrent else { throw CancellationError() }
    }

    func perform(reconcileConflict: Bool = false, _ action: @escaping @MainActor () async throws -> Void) {
        guard isCurrent, operation == nil else { return }
        operation = Task {
            defer {
                if !Task.isCancelled { operation = nil }
            }
            do {
                try checkSession()
                try await action()
            } catch {
                guard !Task.isCancelled, isCurrent else { return }
                highlight = nil
                if currentPair == nil { pairError = error.localizedDescription }
                appState.showToast(error.localizedDescription, isError: true)
                if let apiError = error as? APIError, [400, 403, 404, 409, 422].contains(apiError.status) {
                    pendingVote = nil
                    if reconcileConflict && [403, 404, 409].contains(apiError.status) {
                        clearPairs()
                        stats = nil
                        do {
                            try await loadState()
                        } catch {
                            guard !Task.isCancelled, isCurrent else { return }
                            pairError = error.localizedDescription
                        }
                    }
                }
            }
        }
    }

    func vote(_ outcome: Outcome) {
        guard canVote, let pair = currentPair else { return }
        sendVote(VoteRequest(
            match_id: UUID().uuidString,
            left_md5: pair.left.md5,
            right_md5: pair.right.md5,
            outcome: outcome,
            mode: pair.mode,
            rating_mode: ratingMode.rawValue
        ))
    }

    func sendVote(_ request: VoteRequest) {
        guard let pair = currentPair, isCurrent, allowed(pair), operation == nil else { return }
        pendingVote = request
        highlight = request.outcome
        perform(reconcileConflict: true) {
            let result: VoteResult = try await appState.client.post("/api/arena/vote", body: request)
            try checkSession()
            guard result.match?.match_id == request.match_id,
                  result.left.md5 == pair.left.md5, result.right.md5 == pair.right.md5 else {
                throw APIError(status: 200, message: "Сервер не подтвердил запись боя.")
            }
            pendingVote = nil
            highlight = nil
            updateStats(result.state)
            guard isCurrent else { return }
            if result.match?.undone == true {
                resetPairs()
                appState.showToast("Этот бой уже отменён.")
                return
            }
            undoHistory.append(PlayedPair(id: request.match_id, pair: pair))
            if undoHistory.count > 5 { undoHistory.removeFirst() }
            lastResult = result
            updateRatings(result)
            displayNext()

            var notes: [String] = []
            if let added = result.pool_added, added > 0 { notes.append("В пул Арены +\(added)") }
            if let tagged = result.train_import_tagged, !tagged.isEmpty {
                notes.append("meta:train_import · +\(tagged.count)")
            }
            if let warning = result.train_import_warning { notes.append(warning) }
            if !notes.isEmpty {
                appState.showToast(notes.joined(separator: " · "), isError: result.train_import_warning != nil)
            }
        }
    }

    func updateRatings(_ result: VoteResult) {
        // A prefetched pair can contain an image whose rating just changed.
        let queued = Set(queue.flatMap { [$0.left.md5, $0.right.md5] })
        ratings = ratings.filter { queued.contains($0.key) }
        ratings[result.left.md5] = result.left
        ratings[result.right.md5] = result.right
    }

    func undo() {
        guard canUndo, let id = stats?.last_match?.match_id else { return }
        let request = UndoRequest(expected_match_id: id, rating_mode: ratingMode.rawValue)
        perform(reconcileConflict: true) {
            let result: VoteResult = try await appState.client.post("/api/arena/undo", body: request)
            try checkSession()
            guard result.undone_match_id == id else {
                throw APIError(status: 409, message: "Сервер отменил другой бой. Обновляю данные.")
            }
            updateStats(result.state)
            guard isCurrent else { return }
            undoPulse += 1
            if let previous = undoHistory.last, previous.id == id, allowed(previous.pair),
               previous.pair.left.md5 == result.left.md5, previous.pair.right.md5 == result.right.md5 {
                undoHistory.removeLast()
                resetQueue()
                ratings.removeAll()
                updateRatings(result)
                display(previous.pair)
                refill()
            } else {
                resetPairs()
            }
            appState.showToast("Последний бой отменён.")
        }
    }

    func selectRatingMode(_ selection: BattleRatingMode) {
        preferredRatingMode = selection
        ArenaSubTab.battle.save(selection.rawValue, for: "ratingMode")
    }

    func ingest() {
        let request = IngestRequest(rating_mode: ratingMode.rawValue)
        perform {
            let result: IngestResult = try await appState.client.post("/api/arena/ingest", body: request)
            try checkSession()
            appState.showToast("Добавлено из ленты · \(result.added)")
            try await loadState()
        }
    }

    func recompute() {
        perform {
            let result: RecomputeResult = try await appState.client.post(
                "/api/arena/recompute", body: RecomputeRequest(rating_mode: BattleRatingMode.bradleyTerry.rawValue)
            )
            try checkSession()
            selectRatingMode(.bradleyTerry)
            updateStats(result.state)
            resetPairs()
            appState.showToast("Рейтинг Bradley–Terry пересчитан.")
        }
    }
}

// MARK: - Bitmap delivery

private struct BattleBitmap: View {
    static let previewSize = 640
    static let displaySize = 1600

    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    let item: ArenaItemDTO
    @Binding var image: CGImage?
    let loupeEnabled: Bool
    let onFailure: () -> Void
    let onSelect: (() -> Void)?
    @ViewState private var failed = false
    @ViewState private var retry = 0

    var body: some View {
        ZStack {
            if let image {
                ZoomableImageView(cgImage: image, loupe100: loupeEnabled, onClick: onSelect)
                    .accessibilityLabel("Изображение #\(item.image_id)")
            } else if failed {
                VStack(spacing: 8) {
                    Label("Изображение недоступно", systemImage: "photo.badge.exclamationmark")
                        .foregroundStyle(.secondary)
                    Button("Повторить", systemImage: "arrow.clockwise") { retry += 1 }
                }
            } else {
                ProgressView().controlSize(.small)
            }
        }
        .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
        .clipped()
        .task(id: "\(item.md5)|\(loupeEnabled)|\(retry)") { await load() }
    }

    private func load() async {
        failed = false
        let cache = appState.imageCache
        let nonce = appState.sfwNonce
        let original = item.original_url
        let preview = item.preview_url
        if loupeEnabled {
            if let full = cache.cachedImage(path: original) {
                image = full
                return
            }
            if !original.isEmpty, let full = try? await cache.image(path: original, maxPixelSize: nil) {
                guard !Task.isCancelled, nonce == appState.sfwNonce else { return }
                image = full
                return
            }
        }
        if let full = cache.cachedImage(path: original) {
            image = full
            return
        }
        if let crisp = cache.cachedImage(path: original, maxPixelSize: Self.displaySize) {
            image = crisp
            return
        }
        // Race fast preview against Retina-sharp 1600px display bitmap.
        await withTaskGroup(of: (isDisplay: Bool, bitmap: CGImage?).self) { group in
            if !original.isEmpty {
                let targetSize = Self.displaySize
                group.addTask { (true, try? await cache.image(path: original, maxPixelSize: targetSize)) }
            }
            if image == nil, !preview.isEmpty {
                let size = Self.previewSize
                group.addTask { (false, try? await cache.image(path: preview, maxPixelSize: size)) }
            }
            for await result in group {
                guard !Task.isCancelled, nonce == appState.sfwNonce else { break }
                guard let bitmap = result.bitmap else { continue }
                image = bitmap
                if result.isDisplay {
                    group.cancelAll()
                    break
                }
            }
        }
        if !Task.isCancelled, nonce == appState.sfwNonce, image == nil {
            failed = true
            onFailure()
        }
    }
}

// MARK: - Monbooru filters

private struct BattleFilters: Equatable {
    var selection = ArenaFilterSelection()
    var query = ""
    var ingestDefault = false
    var queryOneSide = false

    static func restored() -> Self {
        Self(
            selection: .restored(for: .battle),
            query: ArenaSubTab.battle.savedValue("query", default: ""),
            ingestDefault: ArenaSubTab.battle.savedValue("ingestDefault", default: false),
            queryOneSide: ArenaSubTab.battle.savedValue("queryOneSide", default: false)
        )
    }

    func save(sfw: Bool) {
        selection.save(for: .battle, sfw: sfw)
        ArenaSubTab.battle.save(query, for: "query")
        ArenaSubTab.battle.save(ingestDefault, for: "ingestDefault")
        ArenaSubTab.battle.save(queryOneSide, for: "queryOneSide")
    }

    func cleared(sfw: Bool) -> Self {
        Self(selection: selection.cleared(sfw: sfw))
    }

    func parameters(mode: String, sfw: Bool, excluding ids: [String]) -> [URLQueryItem] {
        [
            URLQueryItem(name: "mode", value: mode),
            URLQueryItem(name: "source", value: selection.source),
            URLQueryItem(name: "gallery", value: selection.gallery),
            URLQueryItem(name: "rating", value: sfw ? "general" : selection.rating),
            URLQueryItem(name: "label", value: selection.label),
            URLQueryItem(name: "query", value: query),
            URLQueryItem(name: "ingest_default", value: ingestDefault ? "1" : "0"),
            URLQueryItem(name: "query_one_side", value: queryOneSide ? "1" : "0"),
            URLQueryItem(name: "count", value: "8"),
            URLQueryItem(name: "exclude", value: ids.joined(separator: ","))
        ]
    }
}

private struct BattleFilterForm: View {
    @ViewState var filters: BattleFilters
    let sfw: Bool
    let apply: (BattleFilters) -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Фильтры Арены").font(.headline)
            Form {
                Picker("Источник", selection: $filters.selection.source) {
                    Text("Весь пул").tag("all")
                    Text("Датасет импортера").tag("import_dataset")
                    Text("Лента").tag("inbox")
                }
                Picker("Галерея", selection: $filters.selection.gallery) {
                    Text("Все галереи").tag("all")
                    Text("default").tag("default")
                    Text("streaming").tag("streaming")
                }
                Picker("Рейтинг", selection: sfw ? .constant("general") : $filters.selection.rating) {
                    Text("Все рейтинги").tag("all")
                    ForEach(["general", "sensitive", "questionable", "explicit", "unknown"], id: \.self) {
                        Text($0).tag($0)
                    }
                }
                .disabled(sfw)
                Picker("Метка", selection: $filters.selection.label) {
                    Text("Все метки").tag("all")
                    Text("meta:import").tag("1")
                    Text("meta:no_import").tag("0")
                    Text("Без метки").tag("unlabelled")
                }
            }
            Divider()
            TextField("Запрос Monbooru", text: $filters.query, prompt: Text("Теги, artist:…, -meta:streaming"))
                .textFieldStyle(.roundedBorder)
                .onSubmit(submit)
            Toggle("Подтягивать из default по запросу", isOn: $filters.ingestDefault)
            Toggle("Запрос только для одной картинки", isOn: $filters.queryOneSide)
            HStack {
                Button("Сбросить") { filters = filters.cleared(sfw: sfw) }
                Spacer()
                Button("Применить", action: submit)
                    .keyboardShortcut(.defaultAction)
            }
        }
        .padding(16)
        .frame(width: 335)
    }

    private func submit() {
        filters.query = filters.query.trimmingCharacters(in: .whitespacesAndNewlines)
        apply(filters)
    }
}

// MARK: - Battle wire types

private enum BattleRatingMode: String {
    case bradleyTerry = "bt-map"
    case elo = "elo-replay"
}

private enum Outcome: String, Codable, Sendable {
    case left, draw, right

    var title: String {
        switch self {
        case .left: "A лучше"
        case .draw: "Ничья"
        case .right: "B лучше"
        }
    }

    var hint: String {
        switch self {
        case .left: "A лучше (A или ←)"
        case .draw: "Ничья (S или ↓)"
        case .right: "B лучше (D или →)"
        }
    }
}

private struct PlayedPair {
    let id: String
    let pair: ArenaPairDTO
}

private struct VoteRequest: Encodable, Sendable {
    let match_id: String
    let left_md5: String
    let right_md5: String
    let outcome: Outcome
    let mode: String
    let rating_mode: String
}

private struct UndoRequest: Encodable, Sendable {
    let expected_match_id: String
    let rating_mode: String
}

private struct VoteResult: Decodable, Sendable {
    struct Match: Decodable, Sendable {
        let match_id: String
        let outcome: Outcome
        let undone: Bool
    }

    let match: Match?
    let undone_match_id: String?
    let left: RatingChange
    let right: RatingChange
    let state: ArenaStatsDTO
    let pool_added: Int?
    let train_import_tagged: [String]?
    let train_import_warning: String?
}

private struct RatingChange: Decodable, Sendable {
    let md5: String
    let elo_after: Double
    let score_after: Double
    let delta_elo: Double
    let delta_score: Double
}

private struct IngestRequest: Encodable, Sendable {
    let from = "inbox"
    let limit = 20
    let rating_mode: String
}

private struct IngestResult: Decodable, Sendable {
    let added: Int
}

private struct RecomputeRequest: Encodable, Sendable {
    let rating_mode: String
}

private struct RecomputeResult: Decodable, Sendable {
    let state: ArenaStatsDTO
}
