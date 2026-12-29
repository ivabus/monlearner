import Foundation
import MonLearnerCore
import Observation
import SwiftUI

private struct BattleMode: Identifiable {
    let id: String
    let title: String
    let shortTitle: String
    let help: String

    init(_ id: String, _ title: String, short: String? = nil, _ help: String? = nil) {
        self.id = id
        self.title = title
        self.shortTitle = short ?? title
        self.help = help ?? title
    }
}

private let knownModes: [BattleMode] = [
    .init("mixed", "Смешанный"),
    .init("balanced", "Близкий Elo"),
    .init("random", "Случайный"),
    .init("explore", "Исследование"),
    .init("inbox", "Из ленты"),
    .init("smart", "Умный"),
    .init("bridge", "Связать цепи"),
    .init("top", "Топ"),
    .init("variants", "Варианты"),
    .init("challenger", "Турнир моделей", short: "Турнир"),
    .init("placement", "Калибровка новичка", short: "Калибровка", "Калибровка новичка (4 боя по якорям)"),
    .init("gauntlet", "Прокат · Царь горы", short: "Царь горы", "Прокат · Царь горы (победитель остаётся)"),
    .init("cold_spots", "Белые пятна", "Белые пятна (редкие визуальные области)"),
    .init("disputes", "Спорные · Трибунал", short: "Спорные", "Спорные · Трибунал (апсеты, циклы, конфликт с Z)"),
    .init("redemption", "Реабилитация", "Реабилитация (низкий Z/Elo против середнячков)"),
    .init("same_artist", "Внутри художника", short: "Один автор", "Внутри художника (разные работы одного автора)"),
]

public struct ArenaBattleView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @FocusState private var stageFocused: Bool

    @ViewState private var mode = ArenaSubTab.battle.savedValue(
        "mode", default: "mixed", allowed: knownModes.map(\.id)
    )
    @ViewState private var preferredRatingMode = BattleRatingMode(
        rawValue: ArenaSubTab.battle.savedValue("ratingMode", default: "")
    )
    @ViewState private var filters = BattleFilters.restored()
    @ViewState private var filtersPresented = false
    @ViewState private var showScores = ArenaSubTab.battle.savedValue("showScores", default: false)
    #if os(macOS)
    @ViewState private var loupeEnabled = ArenaSubTab.battle.savedValue("loupeEnabled", default: false)
    #else
    private var loupeEnabled: Bool { false }
    #endif

    @ViewState private var stats: ArenaStatsDTO?
    @ViewState private var summary: ChallengerSummaryDTO?
    @ViewState private var summaryError: String?
    @ViewState private var currentPair: ArenaPairDTO?
    @ViewState private var queue: [ArenaPairDTO] = []
    @ViewState private var placement: ArenaPlacementSeries?
    @ViewState private var finishedPlacementMD5s: Set<String> = []
    @ViewState private var gauntlet = ArenaGauntletSeries()
    @ViewState private var skippedGauntletPairs: [String] = []
    @ViewState private var waitingForChallenger = false
    @ViewState private var failedMD5s: Set<String> = []
    @ViewState private var leftImage: CGImage?
    @ViewState private var rightImage: CGImage?
    @ViewState private var lastResult: VoteResult?
    @ViewState private var ratings: [String: RatingChange] = [:]
    @ViewState private var inspectedSide: Outcome = .left
    @ViewState private var votePulses: [Outcome: Int] = [:]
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

    private var blind: Bool { mode == "challenger" || currentPair?.mode == "challenger" }
    private var votes: ArenaVoteCoordinator { appState.arenaVotes }
    private var pendingVote: QueuedVote? { votes.pendingVote }
    private var isCurrent: Bool { activeNonce == appState.sfwNonce }
    private var locked: Bool { operation != nil || pendingVote != nil || !isCurrent || appState.isTogglingSfw }
    private var canVote: Bool { !locked && !waitingForChallenger && currentPair != nil && leftImage != nil && rightImage != nil }
    private var canUndo: Bool {
        guard !locked else { return false }
        if votes.worker != nil { return true }
        guard let id = votes.lastConfirmed?.request.match_id else { return false }
        return stats?.can_undo == true && stats?.last_match?.match_id == id
    }

    private var isPhoneLandscape: Bool {
        #if os(iOS)
        verticalSizeClass == .compact
        #else
        false
        #endif
    }

    private var isPhone: Bool {
        #if os(iOS)
        horizontalSizeClass == .compact || verticalSizeClass == .compact
        #else
        false
        #endif
    }

    public var body: some View {
        GeometryReader { proxy in
            let compact = proxy.size.width < 750
            if isPhone {
                phoneLayout(proxy: proxy)
            } else {
                VStack(spacing: 10) {
                    controls(compact: compact, narrow: proxy.size.width < 500)
                    if let stats, isCurrent {
                        statusRow(stats, width: proxy.size.width)
                    }
                    if mode == "challenger" { challengerBanner }
                    matchupBar
                    stage(size: proxy.size, overlayCards: false)
                    pendingVoteBar
                    ViewThatFits(in: .horizontal) {
                        actionBar(compact: false)
                        actionBar(compact: true)
                    }
                }
                .padding(.horizontal, compact ? 10 : 16)
                .padding(.vertical, 12)
                .frame(width: proxy.size.width, height: proxy.size.height)
            }
        }
        .defaultFocus($stageFocused, true)
        #if os(macOS)
        .onChange(of: loupeEnabled) { ArenaSubTab.battle.save(loupeEnabled, for: "loupeEnabled") }
        #endif
        .onChange(of: votes.reservedPairIDs) { _, _ in
            if currentPair == nil, !appState.isTogglingSfw { refill() }
        }
        .onChange(of: votes.lastResult?.match?.match_id) { _, _ in
            guard isCurrent, appState.selectedSection == .arena, appState.arenaTab == .battle,
                  let result = votes.lastResult else { return }
            updateStats(result.state)
            guard isCurrent else { return }
            if result.match?.undone == true {
                resetPairs()
            } else {
                lastResult = votes.lastConfirmed?.request.mode == "challenger" ? nil : result
                updateRatings(result)
            }
            appState.refreshInspector()
        }
        .onChange(of: showScores) { ArenaSubTab.battle.save(showScores, for: "showScores") }
        .onChange(of: mode) { _, _ in
            ArenaSubTab.battle.save(mode, for: "mode")
            resetPairs()
            refreshSummary()
        }
        .onChange(of: appState.sfwNonce) { _, _ in synchronizeSession() }
        .onChange(of: appState.showInspector) { _, shown in
            if shown { syncInspector(onlyIfEmpty: true) }
        }
        .onChange(of: appState.selectedSection) { _, _ in syncInspector() }
        .onChange(of: appState.arenaTab) { _, _ in syncInspector() }
        .onChange(of: appState.isTogglingSfw) { _, toggling in
            if !toggling { syncInspector() }
        }
        .task(id: appState.sfwNonce) { synchronizeSession() }
        .onDisappear { clearSession() }
    }

    @ViewBuilder
    private var pendingVoteBar: some View {
        if let pendingVote, operation == nil, votes.worker == nil, isCurrent {
            ViewThatFits(in: .horizontal) {
                HStack {
                    Text("Голос не подтверждён · \(pendingVote.request.outcome.title)")
                    pendingVoteActions
                }
                VStack(spacing: 4) {
                    Text("Голос не подтверждён · \(pendingVote.request.outcome.title)")
                    pendingVoteActions
                }
            }
            .font(.callout)
            .help(votes.pendingError ?? "")
        }
    }

    private var pendingVoteActions: some View {
        HStack {
            Button("Повторить") { votes.retry(appState: appState) }
            Button("Пропустить голос") {
                votes.skip(appState: appState)
                if mode == "placement" || mode == "gauntlet" { resetPairs() }
                else { refill() }
            }
        }
        .disabled(appState.isTogglingSfw)
    }

    private func phoneLayout(proxy: GeometryProxy) -> some View {
        VStack(spacing: isPhoneLandscape ? 4 : 6) {
            if !isPhoneLandscape {
                phoneCompactHeader
            }
            if mode == "challenger" { challengerBanner }
            matchupBar
            stage(size: proxy.size, overlayCards: true)
            if pendingVote == nil {
                phoneActionBar
            } else if isPhoneLandscape {
                HStack {
                    pendingVoteBar
                    phoneOverflowMenu
                }
            } else {
                pendingVoteBar
            }
        }
        .padding(.horizontal, 6)
        .padding(.top, isPhoneLandscape ? 2 : 4)
        .padding(.bottom, isPhoneLandscape ? 6 : 8)
        .frame(width: proxy.size.width, height: proxy.size.height)
    }

    private var phoneCompactHeader: some View {
        HStack(spacing: 6) {
            modeMenuButton(compact: true)
                .layoutPriority(1)

            if let stats, isCurrent {
                ViewThatFits(in: .horizontal) {
                    MetricPill("\(stats.today_matches)/\(stats.daily_goal)",
                               tint: stats.today_matches >= stats.daily_goal ? .green : .accentColor)
                        .fixedSize()
                        .accessibilityLabel("Сегодня \(stats.today_matches) боёв из \(stats.daily_goal)")
                    Color.clear.frame(width: 0, height: 0)
                }
            }

            Spacer(minLength: 0)

            Toggle(isOn: blind ? .constant(false) : $showScores) {
                Image(systemName: showScores && !blind ? "eye" : "eye.slash")
            }
            .toggleStyle(.button)
            .fixedSize()
            .disabled(blind)
            .accessibilityLabel("Показывать оценки")

            phoneFilterButton
            phoneOverflowMenu
        }
        .controlSize(.small)
        .disabled(locked || stats == nil)
    }

    private var phoneFilterButton: some View {
        Button {
            filtersPresented = true
        } label: {
            Image(systemName: filters != filters.cleared(sfw: appState.sfw)
                  ? "line.3.horizontal.decrease.circle.fill" : "line.3.horizontal.decrease.circle")
                .frame(minWidth: 36, minHeight: 36)
                .contentShape(Rectangle())
        }
        .accessibilityLabel("Фильтры Арены")
        .buttonStyle(.borderless)
        .fixedSize()
        .popover(isPresented: $filtersPresented) {
            BattleFilterForm(filters: filters, sfw: appState.sfw) { updated in
                filtersPresented = false
                guard updated != filters else { return }
                filters = updated
                updated.save(sfw: appState.sfw)
                resetPairs()
            }
        }
    }

    private var phoneOverflowMenu: some View {
        @Bindable var state = appState
        return Menu {
            if isPhoneLandscape {
                Picker("Раздел Арены", selection: $state.arenaTab) {
                    ForEach(ArenaSubTab.allCases) { tab in
                        Label(tab.title, systemImage: tab.symbol).tag(tab)
                    }
                }
                Divider()
                modePicker
                Toggle("Показывать оценки", isOn: blind ? .constant(false) : $showScores)
                    .disabled(blind)
                Divider()
            }
            ratingPicker
            Divider()
            if let stats {
                Section("Статистика") {
                    Text("Сегодня: \(stats.today_matches) / \(stats.daily_goal)")
                    Text("Пул: \(stats.items_count) · Боёв: \(stats.active_matches)")
                    Text("Сравнено: \(stats.compared_items)")
                }
                Divider()
            }
            maintenanceButtons
        } label: {
            Image(systemName: "ellipsis.circle")
                .frame(minWidth: 36, minHeight: 36)
                .contentShape(Rectangle())
        }
        .menuIndicator(.hidden)
        .accessibilityLabel("Действия Арены")
        .fixedSize()
    }

    private var phoneActionBar: some View {
        HStack(spacing: 2) {
            if isPhoneLandscape {
                phoneFilterButton.frame(width: 44, height: 44)
                Divider().frame(height: 18)
            }
            Button {
                vote(.draw)
            } label: {
                voteIcon("equal", outcome: .draw)
                    .font(.body.weight(.semibold))
                    .frame(width: 44, height: 44)
            }
            .disabled(!canVote)
            .accessibilityLabel("Ничья")

            Button {
                advance()
            } label: {
                Image(systemName: "forward.end")
                    .font(.body)
                    .frame(width: 44, height: 44)
            }
            .disabled(locked || currentPair == nil)
            .accessibilityLabel("Пропустить")

            Button(action: undo) {
                Image(systemName: "arrow.uturn.backward")
                    .font(.body)
                    .symbolEffect(.bounce, value: reduceMotion ? 0 : undoPulse)
                    .frame(width: 44, height: 44)
            }
            .disabled(!canUndo)
            .accessibilityLabel("Отменить")
            if isPhoneLandscape {
                Divider().frame(height: 18)
                phoneOverflowMenu.frame(width: 44, height: 44)
            }
        }
        .buttonStyle(.borderless)
        .padding(.horizontal, 4)
        .floatingGlassChrome(in: Capsule())
    }

    // MARK: - Filters and progress

    private func controls(compact: Bool, narrow: Bool) -> some View {
        HStack(spacing: 8) {
            #if os(iOS)
            modeMenuButton(compact: compact || narrow)
                .layoutPriority(1)
            #else
            modePicker
                .labelsHidden()
                .frame(minWidth: 160, maxWidth: 250)
            #endif

            if !narrow {
                ratingPicker
                    .labelsHidden()
                    .frame(maxWidth: 130)
                    .help("Расчёт рейтинга для голосования и отмены")
            }

            Toggle(isOn: blind ? .constant(false) : $showScores) {
                Label("Показывать оценки", systemImage: showScores && !blind ? "eye" : "eye.slash")
            }
            .toggleStyle(.button)
            .labelStyle(.iconOnly)
            .disabled(blind)
            .help(blind ? "В турнире оценки скрыты" : "Показывать оценки до выбора")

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
                Menu("Действия", systemImage: "ellipsis.circle") {
                    if narrow {
                        ratingPicker
                        Divider()
                    }
                    maintenanceButtons
                }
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

    private var activeBattleMode: BattleMode? {
        knownModes.first { $0.id == mode }
    }

    private func modeMenuButton(compact: Bool) -> some View {
        Menu {
            modePicker
        } label: {
            HStack(spacing: 4) {
                Text(compact ? (activeBattleMode?.shortTitle ?? mode) : (activeBattleMode?.title ?? mode))
                    .lineLimit(1)
                    .minimumScaleFactor(0.85)
                    .truncationMode(.tail)
                Image(systemName: "chevron.up.chevron.down")
                    .font(.caption2.weight(.semibold))
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 10)
            .padding(.vertical, 5)
            .floatingGlassChrome(in: Capsule(), interactive: true)
            .fixedSize(horizontal: false, vertical: true)
        }
        .buttonStyle(.plain)
        .menuIndicator(.hidden)
        .accessibilityLabel("Подбор пары")
        .accessibilityValue(activeBattleMode?.title ?? mode)
        .help(activeBattleMode?.help ?? "Подбор пары")
    }

    private var modePicker: some View {
        Picker("Подбор пары", selection: $mode) {
            ForEach(knownModes) { option in
                Text(option.title).lineLimit(1).tag(option.id).help(option.help)
            }
        }
        .help(activeBattleMode?.help ?? "Подбор пары")
    }

    @ViewBuilder private var matchupBar: some View {
        if isCurrent, !appState.isTogglingSfw, !blind, let pair = currentPair, allowed(pair) {
            let context = modeContext(for: pair)
            if showScores && !waitingForChallenger {
                let left = ratings[pair.left.md5]?.elo_after ?? pair.left.elo
                let right = ratings[pair.right.md5]?.elo_after ?? pair.right.elo
                // Same Elo scale as eloExpected on the server. Round once so both sides add up to 100%.
                let chance = Int((100 / (1 + pow(10.0, (right - left) / 400))).rounded())
                let title = context ?? knownModes.first(where: { $0.id == pair.mode })?.shortTitle ?? "Бой"
                ViewThatFits(in: .horizontal) {
                    matchupLine(pair, title: title, chance: chance, detailed: true)
                    matchupLine(pair, title: title, chance: chance, detailed: false)
                }
                .fixedSize(horizontal: false, vertical: true)
            } else if let context {
                MetricPill(context, tint: .accentColor)
                    .lineLimit(1)
                    .help(context)
            }
        }
    }

    private func matchupLine(_ pair: ArenaPairDTO, title: String, chance: Int, detailed: Bool) -> some View {
        HStack(spacing: 6) {
            matchupSide(pair.left, side: "A", chance: chance, detailed: detailed)
            Text(title)
                .font(.caption.weight(.medium))
                .foregroundStyle(.secondary)
                .frame(maxWidth: isPhone ? 116 : 220)
                .help(title)
            matchupSide(pair.right, side: "B", chance: 100 - chance, detailed: detailed)
        }
        .lineLimit(1)
    }

    private func matchupSide(_ item: ArenaItemDTO, side: String, chance: Int, detailed: Bool) -> some View {
        let score = ratings[item.md5]?.score_after ?? item.score
        let rating = String(format: "%.0f Elo", ratings[item.md5]?.elo_after ?? item.elo)
        let points = String(format: "%+.2f", score)
        return HStack(spacing: 5) {
            Text("\(side)  \(rating)").fontWeight(.medium)
            if detailed { Text(points).foregroundStyle(.secondary) }
            MetricPill("\(chance)%", tint: .accentColor)
        }
        .font(.caption.monospacedDigit())
        .minimumScaleFactor(0.8)
        .frame(maxWidth: .infinity)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("\(side), \(rating), оценка \(points), шанс победы \(chance)%")
        .help("Шанс победы \(side) по Elo · \(chance)%")
    }

    private func modeContext(for pair: ArenaPairDTO) -> String? {
        switch mode {
        case "placement":
            guard let placement else { return nil }
            let side = pair.left.md5 == placement.focusMD5 ? "A" : "B"
            return "Калибровка · \(placement.step)/\(ArenaPlacementSeries.steps) · \(side)"
        case "gauntlet":
            return "Царь горы · \(gauntlet.streak)/\(ArenaGauntletSeries.maxStreak)"
        case "cold_spots":
            return pair.cold_similarity.map { String(format: "Похожесть %.2f", $0) } ?? "Белые пятна"
        case "same_artist": return pair.artist ?? "Внутри художника"
        case "redemption": return "Реабилитация"
        case "disputes":
            switch pair.reason {
            case "upset": return "Апсет"
            case "cycle": return "Цикл графа"
            case "draw": return "Ничья"
            case "model_clash": return "Арена ≠ Z"
            default: return "Спорные (Трибунал)"
            }
        default: return nil
        }
    }

    private var ratingPicker: some View {
        Picker("Расчёт рейтинга", selection: Binding(get: { ratingMode }, set: { selectRatingMode($0) })) {
            Text("Bradley–Terry").tag(BattleRatingMode.bradleyTerry)
            Text("Elo").tag(BattleRatingMode.elo)
        }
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
        return HStack(spacing: 8) {
            ScrollView(.horizontal) {
                HStack(spacing: 12) {
                    MetricPill("Сегодня \(stats.today_matches) / \(stats.daily_goal)", tint: reached ? .green : .accentColor)
                        .help(reached ? "Дневная цель достигнута" : "Бои за сегодня")
                    Text("Пул \(stats.items_count)")
                    Text("Бои \(stats.active_matches)")
                    Text("Сравнено \(stats.compared_items)")
                    Text("Связано вариантов \(stats.spring_linked_items ?? 0)")
                }
                .foregroundStyle(.secondary)
                .font(.caption.monospacedDigit())
                .contentTransition(.numericText())
            }
            .scrollIndicators(.hidden)
            if !blind, let lastResult {
                resultPill(lastResult, compact: width < 750)
                    .fixedSize()
            }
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

    private func fitArea(aspect: CGFloat, in box: CGSize) -> CGFloat {
        guard box.width > 1, box.height > 1 else { return 0 }
        let boxAspect = box.width / box.height
        if aspect > boxAspect {
            return box.width * (box.width / aspect)
        } else {
            return (box.height * aspect) * box.height
        }
    }

    private func shouldStackVertically(in size: CGSize) -> Bool {
        // Landscape is always side-by-side. In portrait iPhone, pick whichever arrangement maximizes
        // total visible artwork area (portrait anime art fits 2x larger side-by-side; wide art fits better stacked).
        guard horizontalSizeClass == .compact, size.height > size.width * 1.15 else { return false }
        // A new challenger's aspect ratio must never move the reigning champion.
        if mode == "gauntlet" { return size.height > size.width * 1.5 }
        let aAspect = leftImage.map { CGFloat($0.width) / max(1, CGFloat($0.height)) } ?? 0.72
        let bAspect = rightImage.map { CGFloat($0.width) / max(1, CGFloat($0.height)) } ?? 0.72
        let hBox = CGSize(width: max(1, (size.width - 6) / 2), height: max(1, size.height))
        let vBox = CGSize(width: max(1, size.width), height: max(1, (size.height - 6) / 2))
        let areaH = fitArea(aspect: aAspect, in: hBox) + fitArea(aspect: bAspect, in: hBox)
        let areaV = fitArea(aspect: aAspect, in: vBox) + fitArea(aspect: bAspect, in: vBox)
        return areaV > areaH * 1.06
    }

    private func stage(size: CGSize, overlayCards: Bool) -> some View {
        let stacked = shouldStackVertically(in: size)
        let layout = stacked
            ? AnyLayout(VStackLayout(spacing: overlayCards ? 6 : 8))
            : AnyLayout(HStackLayout(spacing: overlayCards ? 6 : 10))
        // Keep one focus target as loading, error and battle content replace each other.
        return ZStack {
            if isCurrent, !appState.isTogglingSfw, let pair = currentPair, allowed(pair) {
                layout {
                    if waitingForChallenger && gauntlet.side == .right {
                        challengerProgress
                    } else {
                        card(pair.left, side: .left, image: $leftImage, overlayChrome: overlayCards)
                    }
                    if waitingForChallenger && gauntlet.side == .left {
                        challengerProgress
                    } else {
                        card(pair.right, side: .right, image: $rightImage, overlayChrome: overlayCards)
                    }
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

    private var challengerProgress: some View {
        ProgressView("Подбираю соперника…")
            .frame(minWidth: 0, maxWidth: .infinity, minHeight: 0, maxHeight: .infinity)
    }

    private func card(_ item: ArenaItemDTO, side: Outcome, image: Binding<CGImage?>, overlayChrome: Bool) -> some View {
        let radius: CGFloat = overlayChrome ? 10 : 12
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
                imageLabel: blind ? "Вариант \(choice)" : "Изображение #\(item.image_id)",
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
            if !overlayChrome {
                Divider()
                caption(item, side: side)
                    .padding(.horizontal, 9)
                    .padding(.vertical, 7)
            }
        }
        .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity)
        .overlay(alignment: .topLeading) {
            if overlayChrome {
                Image(systemName: side == .left ? "a.circle.fill" : "b.circle.fill")
                    .font(.title3)
                    .symbolEffect(.bounce, value: reduceMotion ? 0 : votePulses[side, default: 0])
                    .padding(4)
                    .background(.regularMaterial, in: Circle())
                    .padding(6)
                    .allowsHitTesting(false)
                    .accessibilityLabel(choice)
                    .accessibilityHidden(blind)
            }
        }
        .overlay(alignment: .topTrailing) {
            if overlayChrome {
                Button {
                    inspect(side: side)
                } label: {
                    Image(systemName: "info.circle")
                        .font(.body.weight(.medium))
                        .frame(width: 30, height: 30)
                        .floatingGlassChrome(in: Circle(), interactive: true)
                        .frame(width: 44, height: 44)
                        .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityLabel("Сведения об изображении \(choice)")
            }
        }
        .clipShape(RoundedRectangle(cornerRadius: radius, style: .continuous))
        .higContentCard(cornerRadius: radius)
        .overlay {
            RoundedRectangle(cornerRadius: radius, style: .continuous)
                .strokeBorder(Color.accentColor.opacity(hovered ? 0.5 : 0), lineWidth: 1.5)
                .allowsHitTesting(false)
                .animation(reduceMotion ? nil : HIGMotion.snappy, value: hovered)
        }
    }

    private func caption(_ item: ArenaItemDTO, side: Outcome) -> some View {
        let source = switch item.source {
        case "import_dataset": "Датасет"
        case "inbox": "Лента"
        default: "Вручную"
        }
        return HStack(spacing: 7) {
            MetricPill(side == .left ? "A" : "B", tint: .accentColor)
                .accessibilityHidden(blind)
            if !blind {
                Button("#\(item.image_id)") {
                    if let page = item.page, !page.isEmpty {
                        appState.openExternalURL(appState.client.url(path: page).absoluteString)
                    }
                }
                .buttonStyle(.borderless)
                .monospacedDigit()
                .disabled(item.page?.isEmpty != false)
                .help("Открыть в Monbooru")
                Spacer(minLength: 0)
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 7) {
                        Text(source).foregroundStyle(.secondary)
                        MetricPill(item.rating, tint: HIGScoreColor.forRating(item.rating), monospaced: false)
                    }
                    MetricPill(item.rating, tint: HIGScoreColor.forRating(item.rating), monospaced: false)
                    Color.clear.frame(width: 0, height: 0)
                }
                .help("\(source) · \(item.rating)")
            } else {
                Spacer(minLength: 0)
            }
            Button("Инспектор", systemImage: "info.circle") {
                inspect(side: side)
            }
            .buttonStyle(.borderless)
            .labelStyle(.iconOnly)
            .help("Показать сведения об изображении")
        }
        .font(.callout)
        .lineLimit(1)
        .fixedSize(horizontal: false, vertical: true)
    }

    private func inspectorImage(for item: ArenaItemDTO) -> InspectedImage {
        guard blind else { return InspectedImage(arena: item) }
        // The inspector displays identity fields independently of the score section.
        return InspectedImage(
            md5: "", imageID: "", gallery: "",
            previewURL: item.preview_url.isEmpty ? item.original_url : item.preview_url,
            sfwVerified: item.rating == "general", hideScores: true
        )
    }

    private func inspect(side: Outcome) {
        guard isCurrent, !appState.isTogglingSfw, appState.selectedSection == .arena,
              appState.arenaTab == .battle, let pair = currentPair, allowed(pair),
              !waitingForChallenger || side == inspectedSide else { return }
        inspectedSide = side
        appState.inspect(inspectorImage(for: side == .right ? pair.right : pair.left))
    }

    private func syncInspector(onlyIfEmpty: Bool = false) {
        guard isCurrent, !appState.isTogglingSfw,
              appState.selectedSection == .arena, appState.arenaTab == .battle else { return }
        guard let pair = currentPair, allowed(pair) else {
            appState.clearInspector()
            return
        }
        if onlyIfEmpty, !blind, !waitingForChallenger,
           let existing = appState.inspectedImage, !existing.hideScores,
           existing.identity == InspectedImage(arena: pair.left).identity ||
            existing.identity == InspectedImage(arena: pair.right).identity {
            return
        }
        let inspected = inspectorImage(for: inspectedSide == .right ? pair.right : pair.left)
        if appState.inspectedImage != inspected {
            appState.inspect(inspected, openPanel: false)
        }
    }

    // MARK: - Floating controls

    private func actionBar(compact: Bool) -> some View {
        HStack(spacing: compact ? 4 : 12) {
            GlassActionGroup(spacing: compact ? 4 : 8) {
                voteButton(.left, symbol: compact ? "a.circle" : "arrow.left", compact: compact)
                voteButton(.draw, symbol: "equal", compact: compact)
                voteButton(.right, symbol: compact ? "b.circle" : "arrow.right", compact: compact)
            }
            .battleButtonStyle(compact: compact)
            .controlSize(compact ? .regular : .large)

            Divider().frame(height: 24)

            GlassActionGroup(spacing: compact ? 4 : 8) {
                Button {
                    advance()
                } label: {
                    HStack(spacing: 5) {
                        Image(systemName: "forward.end")
                        if !compact { Text("Пропустить") }
                        #if os(macOS)
                        ActionKeycap("Space")
                        #endif
                    }
                }
                .accessibilityLabel("Пропустить")
                .help("Пропустить пару (Пробел или N)")
                .disabled(locked || currentPair == nil)

                Button(action: undo) {
                    HStack(spacing: 5) {
                        Image(systemName: "arrow.uturn.backward")
                            .symbolEffect(.bounce, value: reduceMotion ? 0 : undoPulse)
                        if !compact { Text("Отменить") }
                        #if os(macOS)
                        ActionKeycap("Z")
                        #endif
                    }
                }
                .accessibilityLabel("Отменить последний бой")
                .help("Отменить последний бой (Z)")
                .disabled(!canUndo)
            }
            .battleButtonStyle(compact: compact)
            .controlSize(compact ? .regular : .large)

            #if os(macOS)
            Divider().frame(height: 24)

            Button {
                loupeEnabled.toggle()
            } label: {
                HStack(spacing: 5) {
                    Image(systemName: loupeEnabled ? "minus.magnifyingglass" : "plus.magnifyingglass")
                        .symbolEffect(.bounce, value: !reduceMotion && loupeEnabled)
                    if !compact {
                        Text("Лупа 100%").monospacedDigit()
                        ActionKeycap("L")
                    }
                }
                .foregroundStyle(loupeEnabled ? Color.accentColor : Color.primary)
                .padding(.horizontal, compact ? 0 : 12)
                .frame(width: compact ? 32 : nil, height: compact ? 26 : 32)
                .contentShape(Capsule())
            }
            .buttonStyle(.plain)
            .floatingGlassChrome(in: Capsule())
            .accessibilityLabel("Лупа 100%")
            .accessibilityValue(loupeEnabled ? "Включена" : "Выключена")
            .help("Лупа 100% (L) · Масштаб можно менять жестом")
            .disabled(currentPair == nil)
            #endif
        }
    }

    private func voteButton(_ outcome: Outcome, symbol: String, compact: Bool) -> some View {
        Button {
            vote(outcome)
        } label: {
            HStack(spacing: 5) {
                #if os(macOS)
                if compact {
                    voteIcon(symbol, outcome: outcome)
                } else {
                    Text(outcome.title)
                }
                ActionKeycap(outcome == .left ? "←" : outcome == .right ? "→" : "=")
                    .phaseAnimator([false, true], trigger: reduceMotion ? 0 : votePulses[outcome, default: 0]) { key, active in
                        key.scaleEffect(active ? 1.15 : 1)
                    } animation: { _ in HIGMotion.snappy }
                #else
                if outcome != .right { voteIcon(symbol, outcome: outcome) }
                if !compact { Text(outcome.title) }
                if outcome == .right { voteIcon(symbol, outcome: outcome) }
                #endif
            }
        }
        .accessibilityLabel(outcome.title)
        .help(outcome.hint)
        .disabled(!canVote)
    }

    private func voteIcon(_ symbol: String, outcome: Outcome) -> some View {
        Image(systemName: symbol)
            .symbolEffect(.bounce, value: reduceMotion ? 0 : votePulses[outcome, default: 0])
    }

    private func resultPill(_ result: VoteResult, compact: Bool) -> some View {
        HStack(spacing: 9) {
            if let outcome = result.match?.outcome {
                Text(outcome.title).fontWeight(.semibold)
            }
            Text(String(format: "Elo %+.0f / %+.0f", result.left.delta_elo, result.right.delta_elo))
            if !compact {
                Text(String(format: "Баллы %+.2f / %+.2f", result.left.delta_score, result.right.delta_score))
                    .foregroundStyle(.secondary)
            }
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
        .help(String(format: "Изменение баллов A / B · %+.2f / %+.2f", result.left.delta_score, result.right.delta_score))
    }

    private func handleKey(_ press: KeyPress) -> KeyPress.Result {
        guard stageFocused, !filtersPresented,
              press.modifiers.intersection([.command, .control, .option, .shift]).isEmpty else { return .ignored }
        switch press.key {
        case "a", .leftArrow: vote(.left)
        case "d", .rightArrow: vote(.right)
        case "=", "s", .downArrow: vote(.draw)
        case "n", .space: advance()
        case "z": undo()
        #if os(macOS)
        case "l" where currentPair != nil: loupeEnabled.toggle()
        #endif
        default: return .ignored
        }
        return .handled
    }
}

#if os(macOS)
struct ActionKeycap: View {
    let key: String

    init(_ key: String) { self.key = key }

    var body: some View {
        Text(verbatim: key)
            .font(.caption.weight(.semibold))
            .padding(.horizontal, 4)
            .frame(minWidth: 18, minHeight: 16)
            .background(.primary.opacity(0.10), in: RoundedRectangle(cornerRadius: 4))
            .fixedSize()
            .accessibilityHidden(true)
    }
}
#elseif os(iOS)
private struct BattleIconButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.title3)
            .frame(width: 44, height: 44)
            .contentShape(Circle())
            .floatingGlassChrome(in: Circle(), interactive: true)
            .opacity(isEnabled ? (configuration.isPressed ? 0.6 : 1) : 0.4)
    }
}
#endif

private extension View {
    @ViewBuilder func battleButtonStyle(compact: Bool) -> some View {
        #if os(macOS)
        higGlassButton().controlSize(compact ? .small : .large)
        #elseif os(iOS)
        if compact {
            buttonStyle(BattleIconButtonStyle())
        } else {
            higGlassButton()
        }
        #endif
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
        ratings.removeAll()
        display(nil)
    }

    func resetQueue() {
        pairTask?.cancel()
        pairTask = nil
        pairError = nil
        queue.removeAll()
        placement = nil
        finishedPlacementMD5s.removeAll()
        gauntlet = ArenaGauntletSeries()
        skippedGauntletPairs.removeAll()
        waitingForChallenger = false
        lastResult = nil
    }

    func resetPairs() {
        clearPairs()
        refill()
    }

    func display(_ pair: ArenaPairDTO?) {
        let previous = currentPair
        currentPair = pair
        waitingForChallenger = false
        // Keep the live bitmap even if its cache entry has already been evicted.
        if pair == nil || previous?.left.md5 != pair?.left.md5 {
            leftImage = pair.flatMap { cachedBitmap($0.left) }
        }
        if pair == nil || previous?.right.md5 != pair?.right.md5 {
            rightImage = pair.flatMap { cachedBitmap($0.right) }
        }
        syncInspector()
        guard let pair else { return }
        appState.imageCache.prefetch(
            paths: [pair.left, pair.right].filter { $0.md5 != gauntlet.champion?.md5 }.map(\.original_url),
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
        // Anchor batches repeat one card. Reserve the cache budget for unseen opponents.
        var seen = Set([currentPair?.left.md5, currentPair?.right.md5].compactMap { $0 })
        let upcoming = queue.prefix(12).flatMap { [$0.left, $0.right] }.filter { seen.insert($0.md5).inserted }
        let upcomingOriginals = upcoming.prefix(6).map(\.original_url)
        let upcomingPreviews = upcoming.prefix(12).map(\.preview_url)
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
        guard !locked, let currentPair else { return }
        HIGHaptics.selection()
        if mode == "gauntlet" {
            skippedGauntletPairs.append(currentPair.id)
            if skippedGauntletPairs.count > 200 { skippedGauntletPairs.removeFirst() }
            resetGauntlet()
        }
        displayNext()
    }

    func finishPlacement() {
        guard let focus = placement?.focusMD5 else { return }
        finishedPlacementMD5s.insert(focus)
        queue.removeAll { $0.focus_md5 == focus }
        placement = nil
    }

    func nextPlacementPair() -> ArenaPairDTO? {
        if let pair = placement?.takeNext(from: &queue) { return pair }
        finishPlacement()
        guard let items = queue.first?.placementItems else { return nil }
        let initialTarget = items.focus.matches == 0 ? items.anchor.elo : items.focus.elo
        placement = ArenaPlacementSeries(focus: items.focus, initialTargetElo: initialTarget)
        return placement?.takeNext(from: &queue)
    }

    func resetGauntlet() {
        gauntlet = ArenaGauntletSeries()
        pairTask?.cancel()
        pairTask = nil
        waitingForChallenger = false
        if let pair = currentPair {
            let previous = [pair.left.md5, pair.right.md5]
            queue.removeAll { previous.contains($0.left.md5) || previous.contains($0.right.md5) }
        }
    }

    func advanceAfterVote(_ outcome: Outcome, in pair: ArenaPairDTO) {
        if mode == "placement", let series = placement {
            if series.step == ArenaPlacementSeries.steps {
                finishPlacement()
                appState.showToast("Калибровка завершена · 4/4")
            } else {
                let winner = outcome == .left ? pair.left : pair.right
                placement?.recordVote(winnerMD5: outcome == .draw ? nil : winner.md5)
            }
        } else if mode == "gauntlet", pair.mode == "gauntlet" {
            if outcome == .draw {
                resetGauntlet()
            } else {
                gauntlet.recordWin(in: pair, side: outcome == .left ? .left : .right)
                if gauntlet.streak == ArenaGauntletSeries.maxStreak {
                    appState.showToast("Царь горы · 5 побед подряд!")
                    resetGauntlet()
                }
            }
        }
        displayNext()
    }

    var gauntletCooldown: Set<String> {
        votes.cooldownPairIDs.union(skippedGauntletPairs)
    }

    func displayNext(requestedChampion: String? = nil) {
        if mode == "placement" {
            display(nextPlacementPair())
        } else if mode == "gauntlet", gauntlet.champion != nil {
            let anchored = filters.queryOneSide && !filters.query.isEmpty
            if let next = gauntlet.takeNext(from: &queue, excluding: gauntletCooldown, requireChampion: anchored),
               allowed(next) {
                display(next)
            } else if requestedChampion == gauntlet.champion?.md5 {
                resetGauntlet()
                display(nil)
            } else {
                // Leave the winner mounted until a replenished buffer supplies a challenger.
                waitingForChallenger = true
                inspectedSide = gauntlet.side == .right ? .right : .left
                syncInspector()
            }
        } else {
            if mode == "gauntlet" {
                let cooldown = gauntletCooldown
                queue.removeAll { cooldown.contains($0.id) }
            }
            display(queue.isEmpty ? nil : queue.removeFirst())
        }
        refill()
    }

    func refill(focusMD5: String? = nil) {
        guard isCurrent, pairTask == nil else { return }
        var excluded = failedMD5s
        if mode == "placement" {
            excluded.formUnion(finishedPlacementMD5s)
            // Each response is one anchor batch. Prefetch the next newcomer during this series.
            if let focus = placement?.focusMD5, focusMD5 == nil {
                guard !queue.contains(where: { $0.focus_md5 != focus }) else { return }
                excluded.insert(focus)
            }
        } else if queue.count > 5 { return }
        let requestedChampion = gauntlet.champion?.md5
        if requestedChampion != nil { excluded.formUnion(gauntlet.faced) }
        let reserved = [currentPair?.id].compactMap { $0 } + queue.map(\.id) + votes.reservedPairIDs
        var query = filters.parameters(mode: mode, sfw: appState.sfw, excluding: reserved)
        if !excluded.isEmpty {
            query.append(URLQueryItem(name: "exclude_md5", value: excluded.sorted().joined(separator: ",")))
        }
        if let focusMD5 {
            query.append(URLQueryItem(name: "focus_md5", value: focusMD5))
        }
        if let requestedChampion {
            query.append(URLQueryItem(name: "champion_md5", value: requestedChampion))
        }
        pairError = nil
        pairTask = Task {
            do {
                let response: ArenaPairsResponseDTO = try await appState.client.get("/api/arena/pairs", query: query)
                try checkSession()
                pairTask = nil
                var seen = Set(reserved + votes.reservedPairIDs + queue.map(\.id))
                if mode == "gauntlet" { seen.formUnion(gauntletCooldown) }
                if let currentPair { seen.insert(currentPair.id) }
                for pair in response.pairs where allowed(pair) && !excluded.contains(pair.left.md5)
                    && !excluded.contains(pair.right.md5) && seen.insert(pair.id).inserted {
                    if mode == "placement" {
                        guard let focus = pair.placementItems?.focus,
                              !finishedPlacementMD5s.contains(focus.md5) else { continue }
                    }
                    queue.append(pair)
                }
                if waitingForChallenger {
                    displayNext(requestedChampion: requestedChampion)
                } else if currentPair == nil {
                    if !queue.isEmpty {
                        displayNext()
                    } else if Set(reserved) != Set(votes.reservedPairIDs) {
                        refill()
                    }
                } else {
                    prefetchPreviews()
                    if focusMD5 != nil { refill() }
                }
            } catch {
                guard !Task.isCancelled, isCurrent else { return }
                pairTask = nil
                if waitingForChallenger {
                    resetGauntlet()
                    display(nil)
                }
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
                if currentPair == nil { pairError = error.localizedDescription }
                appState.showToast(error.localizedDescription, isError: true)
                if let apiError = error as? APIError, [400, 403, 404, 409, 422].contains(apiError.status) {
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
        HIGHaptics.impact(.light)
        let request = VoteRequest(
            match_id: UUID().uuidString,
            left_md5: pair.left.md5,
            right_md5: pair.right.md5,
            outcome: outcome,
            mode: pair.mode,
            rating_mode: ratingMode.rawValue
        )
        votes.enqueue(QueuedVote(request: request, pair: pair, selectedMode: mode), appState: appState)
        advanceAfterVote(outcome, in: pair)
        votePulses[outcome, default: 0] += 1
    }

    func updateRatings(_ result: VoteResult) {
        // A prefetched pair can contain an image whose rating just changed.
        let queued = Set(queue.flatMap { [$0.left.md5, $0.right.md5] }
                         + (currentPair.map { [$0.left.md5, $0.right.md5] } ?? []))
        ratings = ratings.filter { queued.contains($0.key) }
        ratings[result.left.md5] = result.left
        ratings[result.right.md5] = result.right
    }

    func undo() {
        guard canUndo, let previous = votes.undoTarget else { return }
        let id = previous.request.match_id
        HIGHaptics.notify(.warning)
        perform(reconcileConflict: true) {
            // Wait for any in-flight optimistic vote to commit so undo always targets the true latest match.
            if let activeVote = votes.worker { await activeVote.value }
            try checkSession()
            guard pendingVote == nil, votes.lastConfirmed?.request.match_id == id else { return }
            let request = UndoRequest(expected_match_id: id, rating_mode: ratingMode.rawValue)
            let result: VoteResult = try await appState.client.post("/api/arena/undo", body: request)
            try checkSession()
            guard result.undone_match_id == id else {
                throw APIError(status: 409, message: "Сервер отменил другой бой. Обновляю данные.")
            }
            votes.confirmUndo(id)
            updateStats(result.state)
            guard isCurrent else { return }
            lastResult = nil
            undoPulse += 1
            // Mixed and fallback picks can have a different server mode from the selected one.
            if previous.selectedMode == mode, (previous.pair.mode == "challenger") == (mode == "challenger"),
               allowed(previous.pair), previous.pair.left.md5 == result.left.md5,
               previous.pair.right.md5 == result.right.md5 {
                resetQueue()
                ratings.removeAll()
                updateRatings(result)
                if mode == "placement", let items = previous.pair.placementItems {
                    let initialTarget = items.focus.matches == 0 ? items.anchor.elo : items.focus.elo
                    placement = ArenaPlacementSeries(focus: items.focus, initialTargetElo: initialTarget)
                }
                display(previous.pair)
                refill(focusMD5: placement?.focusMD5)
            } else {
                resetPairs()
            }
            appState.refreshInspector()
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
            if let activeVote = votes.worker { await activeVote.value }
            try checkSession()
            guard pendingVote == nil else { return }
            let result: IngestResult = try await appState.client.post("/api/arena/ingest", body: request)
            try checkSession()
            appState.showToast("Добавлено из ленты · \(result.added)")
            try await loadState()
        }
    }

    func recompute() {
        perform {
            if let activeVote = votes.worker { await activeVote.value }
            try checkSession()
            guard pendingVote == nil else { return }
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

@Observable @MainActor
final class ArenaVoteCoordinator {
    private var queue: [QueuedVote] = []
    private var history: [QueuedVote] = []
    private var recentPairIDs: [String] = []
    fileprivate var worker: Task<Void, Never>?
    fileprivate var pendingError: String?
    fileprivate var lastResult: VoteResult?

    fileprivate var pendingVote: QueuedVote? { pendingError == nil ? nil : queue.first }
    fileprivate var lastConfirmed: QueuedVote? { history.last }
    fileprivate var undoTarget: QueuedVote? { queue.last ?? lastConfirmed }
    fileprivate var reservedPairIDs: [String] { queue.map { $0.pair.id } }
    fileprivate var cooldownPairIDs: Set<String> { Set(recentPairIDs + reservedPairIDs) }

    func reset() {
        worker?.cancel()
        worker = nil
        queue.removeAll()
        history.removeAll()
        recentPairIDs.removeAll()
        pendingError = nil
        lastResult = nil
    }

    fileprivate func enqueue(_ vote: QueuedVote, appState: AppState) {
        queue.append(vote)
        start(appState: appState)
    }

    fileprivate func retry(appState: AppState) {
        guard pendingVote != nil, worker == nil else { return }
        pendingError = nil
        start(appState: appState)
    }

    fileprivate func skip(appState: AppState) {
        guard pendingVote != nil, worker == nil else { return }
        queue.removeFirst()
        pendingError = nil
        start(appState: appState)
    }

    fileprivate func confirmUndo(_ id: String) {
        if history.last?.request.match_id == id { _ = recentPairIDs.popLast() }
        history.removeAll { $0.request.match_id == id }
        if lastResult?.match?.match_id == id { lastResult = nil }
    }

    private func start(appState: AppState) {
        guard worker == nil, !queue.isEmpty, pendingError == nil else { return }
        let nonce = appState.sfwNonce
        let client = appState.client
        worker = Task { [weak appState, weak self] in
            defer {
                if !Task.isCancelled { self?.worker = nil }
            }
            // Keep the head reserved until the server confirms the exact match ID.
            while !Task.isCancelled, let vote = self?.queue.first {
                do {
                    let result: VoteResult = try await client.post("/api/arena/vote", body: vote.request)
                    guard !Task.isCancelled, let self, let appState, nonce == appState.sfwNonce else { return }
                    guard let match = result.match, match.match_id == vote.request.match_id,
                          result.left.md5 == vote.pair.left.md5, result.right.md5 == vote.pair.right.md5 else {
                        throw APIError(status: 200, message: "Сервер не подтвердил запись боя.")
                    }
                    if result.state.sfw == true && !appState.sfw {
                        appState.applySfwState(enabled: true, version: appState.sfwVersion, epoch: appState.sfwEpoch)
                        if Task.isCancelled { return }
                    }

                    self.queue.removeFirst()
                    self.lastResult = result
                    if match.undone {
                        appState.showToast("Этот бой уже отменён.")
                        continue
                    }
                    if appState.arenaTab != .battle || appState.selectedSection != .arena,
                       let selected = appState.inspectedImage,
                       selected.md5 == result.left.md5 || selected.md5 == result.right.md5 {
                        appState.refreshInspector()
                    }
                    self.history.append(vote)
                    if self.history.count > 10 { self.history.removeFirst() }
                    // Locally composed gauntlet pairs need the same 200-match cooldown as the server.
                    self.recentPairIDs.append(vote.pair.id)
                    if self.recentPairIDs.count > 200 { self.recentPairIDs.removeFirst() }

                    var notes: [String] = []
                    if let added = result.pool_added, added > 0 { notes.append("В пул Арены +\(added)") }
                    if let tagged = result.train_import_tagged, !tagged.isEmpty {
                        notes.append("meta:train_import · +\(tagged.count)")
                    }
                    if let warning = result.train_import_warning { notes.append(warning) }
                    if !notes.isEmpty {
                        appState.showToast(notes.joined(separator: " · "), isError: result.train_import_warning != nil)
                    }
                } catch {
                    guard !Task.isCancelled, let appState, nonce == appState.sfwNonce else { return }
                    self?.pendingError = error.localizedDescription
                    appState.showToast(error.localizedDescription, isError: true)
                    return
                }
            }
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
    let imageLabel: String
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
                    .accessibilityLabel(imageLabel)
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
            URLQueryItem(name: "count", value: mode == "placement" ? "7" : "8"),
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
        case .draw: "Ничья (=, S или ↓)"
        case .right: "B лучше (D или →)"
        }
    }
}

private struct QueuedVote {
    let request: VoteRequest
    let pair: ArenaPairDTO
    let selectedMode: String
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
