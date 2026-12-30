import Charts
import Foundation
import MonLearnerCore
import SwiftUI

public struct DashboardView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .footnote) private var minimumTileWidth: CGFloat = 142
    @ScaledMetric(relativeTo: .subheadline) private var metricSymbolSize: CGFloat = 18
    @Environment(\.scenePhase) private var scenePhase

    @ViewState private var data: DashboardDTO?
    @ViewState private var health: ServerHealth?
    @ViewState private var healthError: String?
    @ViewState private var healthRevision = 0
    @ViewState private var dataScope: String?
    @ViewState private var generation = 0
    @ViewState private var loading = false
    @ViewState private var errorText: String?

    public init() {}

    private var scope: String {
        "\(appState.sfwNonce)|\(ObjectIdentifier(appState.client))"
    }

    private var healthRequest: String? {
        guard case .connected = appState.serverStatus, scenePhase == .active,
              appState.selectedSection == .dashboard, dataScope == scope,
              !appState.showingMoreRoot, !appState.isTogglingSfw else { return nil }
        return "\(scope)|\(generation)|\(healthRevision)"
    }

    public var body: some View {
        GeometryReader { proxy in
            let inset: CGFloat = proxy.size.width < 600 ? 16 : 20
            let width = min(1120, max(0, proxy.size.width - 2 * inset))
            let columns = metricColumns(for: width)
            content(inset: inset, columns: columns)
        }
    }

    private func content(inset: CGFloat, columns: Int) -> some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if !appState.isTogglingSfw, dataScope == scope {
                    if let data { header(data) }
                    if let errorText {
                        DashboardWarning(
                            message: errorText,
                            retry: { Task { await refresh() } },
                            dismiss: data == nil ? nil : { self.errorText = nil }
                        )
                    } else if data == nil {
                        progress
                    }
                    if let data {
                        kpiGrid(data, columns: columns)
                        alertsSection(data)
                    }
                    if let healthError {
                        DashboardWarning(message: healthError, retry: { healthRevision += 1 })
                    }
                    if let health, !health.alerts.isEmpty {
                        serverAlerts(health, sideBySide: columns == 4)
                    }
                    if let data {
                        cardPair(sideBySide: columns == 4) {
                            activityCard(data.activity_14d, hasXY: data.hasXY)
                        } second: {
                            arenaCard(data.arena)
                        }
                    }
                    if let health {
                        ServerHealthCard(health: health, request: healthRequest) {
                            healthRevision += 1
                        }
                        .id(scope)
                    }
                    if let data { details(data, sideBySide: columns == 4) }
                } else {
                    progress
                }
            }
            .frame(minWidth: 0, maxWidth: 1120, alignment: .leading)
            .padding(.horizontal, inset)
            #if os(macOS)
            .padding(.top, 16)
            #else
            .padding(.top, 4)
            #endif
            .padding(.bottom, inset)
            .frame(maxWidth: .infinity)
        }
        .refreshable { await refresh() }
        .background(HIGColor.windowBackground)
        .task(id: appState.isTogglingSfw ? nil : scope) {
            await refresh()
        }
        .task(id: healthRequest) { [request = healthRequest] in
            guard let request, !Task.isCancelled else { return }
            do {
                let result: ServerHealth = try await appState.client.get("/api/health/deep")
                guard !Task.isCancelled, request == healthRequest else { return }
                health = result
                healthError = nil
            } catch {
                guard !Task.isCancelled, request == healthRequest,
                      !appState.handleDashboardAuthorization(error) else { return }
                if (error as? APIError)?.status == 404 {
                    health = nil
                    healthError = nil
                    return
                }
                healthError = dashboardFailure("Не удалось обновить состояние сервера", error)
            }
            // The same revision refreshes expanded SLA details even if deep health fails.
            do { try await Task.sleep(for: .seconds(60)) } catch { return }
            guard !Task.isCancelled, request == healthRequest else { return }
            healthRevision += 1
        }
    }

    private var progress: some View {
        ProgressView("Собираю состояние системы…")
            .frame(maxWidth: .infinity)
    }

    // Measure the detail pane, which can be narrow even in a regular size class.
    private func metricColumns(for width: CGFloat) -> Int {
        if width >= max(640, 4 * minimumTileWidth + 36) { return 4 }
        if width >= 2 * minimumTileWidth + 12 { return 2 }
        return 1
    }

    @ViewBuilder
    private func cardPair<First: View, Second: View>(
        sideBySide: Bool,
        @ViewBuilder first: () -> First,
        @ViewBuilder second: () -> Second
    ) -> some View {
        if sideBySide {
            Grid(horizontalSpacing: 12) {
                GridRow {
                    first()
                    second()
                }
            }
        } else {
            first()
            second()
        }
    }

    @ViewBuilder
    private func details(_ dash: DashboardDTO, sideBySide: Bool) -> some View {
        let annotations = dash.hasXY ? dash.annotations : nil
        let axes = dash.axes ?? Axes()
        cardPair(sideBySide: sideBySide) {
            graphCard(dash.arena)
        } second: {
            breakdownCard(dash.arena)
        }
        cardPair(sideBySide: sideBySide) {
            modelsCard(dash)
        } second: {
            if let annotations {
                annotationsCard(annotations, axes: axes)
            } else {
                servicesCard(dash.services, review: dash.review)
            }
        }
        if annotations != nil {
            servicesCard(dash.services, review: dash.review)
        }
    }

    // MARK: - Header

    private func header(_ dash: DashboardDTO) -> some View {
        HStack(spacing: 8) {
            let metadata = Group {
                Text("Обновлено \(Self.formatTimestamp(dash.generated_at))")
                    .font(.subheadline.monospacedDigit())
                    .foregroundStyle(Color.dashboardDetail)
                if dash.sfw {
                    MetricPill("Только SFW", tint: .green)
                }
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) { metadata }
                VStack(alignment: .leading, spacing: 4) { metadata }
            }
            Spacer(minLength: 0)
            Button {
                Task { await refresh() }
            } label: {
                Label("Обновить", systemImage: "arrow.clockwise")
                    #if os(iOS)
                    .labelStyle(.iconOnly)
                    .frame(minWidth: 44, minHeight: 44)
                    .contentShape(Rectangle())
                    #endif
                    .opacity(loading ? 0 : 1)
                    .overlay { if loading { ProgressView().controlSize(.small) } }
            }
            #if os(iOS)
            .buttonStyle(.borderless)
            .tint(HIGColor.link(in: colorScheme))
            #else
            .buttonStyle(.bordered)
            #endif
            .accessibilityLabel(loading ? "Обновление обзора" : "Обновить обзор")
            .disabled(loading)
        }
    }

    // MARK: - Actionable Alerts

    private func alertsSection(_ dashboard: DashboardDTO) -> some View {
        let hasXY = dashboard.hasXY
        // The server can still report an old audit or a combined candidate notice.
        // Keep service warnings even when they link to a retired screen.
        let alerts = dashboard.alerts.filter { alert in
            guard !hasXY, alert.level == "info" else { return true }
            switch alert.action_section {
            case "annotation", "outliers": return false
            case "training" where dashboard.models.xy_model?.candidate_ready == true:
                return dashboard.models.import_model.candidate_ready
            default: return true
            }
        }
        return VStack(spacing: 8) {
            ForEach(alerts) { alert in
                let rankCandidate = !hasXY && alert.level == "info" && alert.action_section == "training"
                    && dashboard.models.import_model.candidate_ready
                let tint: Color = switch alert.level {
                case "warning": .red
                case "ok": .green
                default: .blue
                }
                let symbol: String = switch alert.level {
                case "warning": "exclamationmark.triangle.fill"
                case "ok": "checkmark.circle.fill"
                default: "info.circle.fill"
                }
                let content = Group {
                    HStack(alignment: .firstTextBaseline, spacing: 10) {
                        Image(systemName: symbol)
                            .foregroundStyle(tint.dashboardTint(in: colorScheme))
                            .accessibilityHidden(true)
                        VStack(alignment: .leading, spacing: 2) {
                            Text(rankCandidate ? "Готов кандидат Rank / Import" : alert.title)
                                .font(.subheadline.weight(.semibold))
                            Text(alert.detail)
                                .font(.footnote)
                                .foregroundStyle(Color.dashboardDetail)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    if let label = alert.action_label, let section = alert.action_section,
                       hasXY || (section != "annotation" && section != "outliers") {
                        Button(label) {
                            HIGHaptics.selection()
                            appState.openDashboardAction(section)
                        }
                        .buttonStyle(.bordered)
                        #if os(iOS)
                        .controlSize(.large)
                        #endif
                        .dashboardTarget()
                    }
                }
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 10) { content }
                    VStack(alignment: .leading, spacing: 8) { content }
                }
                .padding(.horizontal, 12)
                .padding(.vertical, 10)
                .background(tint.opacity(0.08), in: RoundedRectangle(cornerRadius: 11, style: .continuous))
                .overlay {
                    RoundedRectangle(cornerRadius: 11, style: .continuous)
                        .strokeBorder(tint.opacity(0.32), lineWidth: 0.75)
                }
            }
        }
    }

    private func serverAlerts(_ health: ServerHealth, sideBySide: Bool) -> some View {
        let rows = ForEach(health.alerts, id: \.key) { alert in
            if alert.key != health.alerts.first?.key { Divider() }
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .dynamicTypeSize(...DynamicTypeSize.accessibility1)
                    .foregroundStyle((alert.severity == "critical" ? Color.red : Color.orange).dashboardTint(in: colorScheme))
                    .accessibilityHidden(true)
                VStack(alignment: .leading, spacing: 2) {
                    Text(alert.title).font(.subheadline.weight(.semibold))
                    Text(alert.detail).font(.footnote).foregroundStyle(Color.dashboardDetail)
                }
                .fixedSize(horizontal: false, vertical: true)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .accessibilityElement(children: .combine)
        }
        return Group {
            if sideBySide && (2...3).contains(health.alerts.count) {
                HStack(alignment: .top, spacing: 14) { rows }
                    .fixedSize(horizontal: false, vertical: true)
            } else {
                VStack(alignment: .leading, spacing: 10) { rows }
            }
        }
        .dashboardCard()
    }

    // MARK: - Hero KPIs

    private func kpiGrid(_ dash: DashboardDTO, columns: Int) -> some View {
        let inline = columns == 1
        let arena = dash.arena
        let imp = dash.models.import_model
        let goalPct = arena.daily_goal > 0
            ? min(100, Int(round(Double(arena.today_matches) / Double(arena.daily_goal) * 100)))
            : 0

        let coverageTile = kpiTile(
            symbol: "chart.pie", inline: inline,
            title: "Покрытие Арены",
            value: String(format: "%.1f%%", arena.compared_pct),
            subtitle: "\(arena.compared.formatted()) / \(arena.pool.formatted()) · пружины \(String(format: "%.1f%%", arena.effective_pct))",
            tint: arena.compared_pct >= 50 ? .green : .accentColor
        )
        let battlesTile = kpiTile(
            symbol: "trophy", inline: inline,
            title: "Бои сегодня",
            value: "\(arena.today_matches.formatted()) / \(arena.daily_goal.formatted())",
            subtitle: "\(goalPct)% цели · всего \(arena.active_matches.formatted())",
            tint: arena.today_matches >= arena.daily_goal ? .green : .blue
        )
        let importTile = kpiTile(
            symbol: "tray.and.arrow.down", inline: inline,
            title: "Import",
            value: imp.validation_auc.map { String(format: "AUC %.3f", $0) } ?? (imp.loaded ? "Активен" : "Нет модели"),
            subtitle: imp.loaded
                ? "Auto-Precision \(Self.pct(imp.validation_auto_prec)) · P@50 \(Self.pct(imp.validation_p50))"
                : "Обучите в «Модели»",
            tint: (imp.validation_auc ?? 0) >= 0.9 ? .green : .secondary
        )

        return Grid(alignment: .topLeading, horizontalSpacing: 12, verticalSpacing: 12) {
            if inline {
                GridRow { battlesTile }
                GridRow { coverageTile }
                GridRow { importTile }
                GridRow { companionModelTile(dash, inline: inline) }
            } else if columns == 2 {
                GridRow {
                    battlesTile
                    coverageTile
                }
                GridRow {
                    importTile
                    companionModelTile(dash, inline: inline)
                }
            } else {
                GridRow {
                    battlesTile
                    coverageTile
                    importTile
                    companionModelTile(dash, inline: inline)
                }
            }
        }
    }

    @ViewBuilder
    private func companionModelTile(_ dash: DashboardDTO, inline: Bool) -> some View {
        let imp = dash.models.import_model
        if dash.hasRank || !dash.hasXY {
            kpiTile(
                symbol: "list.number", inline: inline,
                title: "Rank",
                value: dash.hasRank
                    ? imp.validation_spearman.map { String(format: "ρ %.3f", $0) } ?? "Активен"
                    : "Нет модели",
                subtitle: dash.hasRank ? "Парная точность (train) \(Self.pct(imp.train_pairwise_acc))" : "Обучите в «Модели»",
                tint: dash.hasRank ? .teal : .secondary
            )
        } else if let annotations = dash.annotations {
            kpiTile(
                symbol: "square.and.pencil", inline: inline,
                title: "Разметка X/Y",
                value: annotations.total.formatted(),
                subtitle: "pHash \(String(format: "%.0f%%", annotations.phash_pct)) · Лента за 24 ч \(dash.review.saved_24h.formatted())",
                tint: .teal
            )
        }
    }

    private func kpiTile(
        symbol: String, inline: Bool, title: String, value: String, subtitle: String, tint: Color
    ) -> some View {
        let icon = Image(systemName: symbol)
            .font(.subheadline.weight(.medium))
            .foregroundStyle(tint.dashboardTint(in: colorScheme))
            .frame(width: metricSymbolSize, height: metricSymbolSize)
            .accessibilityHidden(true)
        let label = Text(title).font(.subheadline.weight(.medium))
        let heading = HStack(spacing: 6) {
            icon
            label
        }
        let number = Text(value).font(.title2.weight(.semibold).monospacedDigit())
        return VStack(alignment: .leading, spacing: 4) {
            if inline {
                ViewThatFits(in: .horizontal) {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        heading.fixedSize()
                        Spacer(minLength: 0)
                        number.fixedSize()
                    }
                    VStack(alignment: .leading, spacing: 4) {
                        HStack(alignment: .firstTextBaseline, spacing: 6) {
                            icon
                            label.fixedSize(horizontal: false, vertical: true)
                        }
                        number
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                    }
                }
            } else {
                HStack(spacing: 6) {
                    icon
                    label
                        .lineLimit(typeSize.isAccessibilitySize ? 2 : 1)
                        .minimumScaleFactor(0.85)
                }
                number
                    .lineLimit(1)
                    .minimumScaleFactor(0.8)
            }
            Text(subtitle)
                .font(.footnote.monospacedDigit())
                .foregroundStyle(Color.dashboardDetail)
                .fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .combine)
        .dashboardCard(inset: 14)
    }

    // MARK: - Arena Coverage & Graph Card

    private func arenaCard(_ arena: DashboardDTO.ArenaOverview) -> some View {
        let pool = max(1, Double(arena.pool))
        let playedFrac = Double(arena.compared) / pool
        let springFrac = Double(arena.spring_linked) / pool

        return VStack(alignment: .leading, spacing: 12) {
            cardHeading("Покрытие Арены") {
                Button("В Арену") {
                    HIGHaptics.selection()
                    appState.openDashboardAction("arena")
                }
            }

            // Segmented Coverage Bar
            GeometryReader { geo in
                let w = max(1, geo.size.width)
                HStack(spacing: 0) {
                    Rectangle().fill(Color.green.dashboardTint(in: colorScheme))
                        .frame(width: w * playedFrac)
                    Rectangle().fill(Color.blue.dashboardTint(in: colorScheme))
                        .frame(width: w * springFrac)
                    Rectangle().fill(.primary.opacity(0.08))
                }
                .clipShape(Capsule())
            }
            .frame(height: 8)

            adaptiveLegend {
                legendDot(.green, "Сыграно \(arena.compared.formatted()) (\(String(format: "%.1f%%", arena.compared_pct)))")
                legendDot(.blue, "Пружиной +\(arena.spring_linked.formatted())")
                legendDot(.secondary, "Без боёв \(arena.unplayed.formatted())")
            }

            // Match Depth Histogram — pixel-aligned native bars (zero label overlap, zero clipping)
            Text("Глубина покрытия (боёв на картинку)")
                .font(.subheadline.weight(.semibold))
                .accessibilityAddTraits(.isHeader)

            let maxBucket = max(1, arena.match_depth.map(\.count).max() ?? 1)
            Group {
                if typeSize.isAccessibilitySize {
                    VStack(alignment: .leading, spacing: 10) {
                        ForEach(arena.match_depth) { row in
                            let share = arena.pool > 0 ? Double(row.count) / Double(arena.pool) * 100.0 : 0
                            let barFrac = Double(row.count) / Double(maxBucket)
                            VStack(alignment: .leading, spacing: 4) {
                                ViewThatFits(in: .horizontal) {
                                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                                        Text(row.bucket).fontWeight(.medium)
                                        Spacer(minLength: 0)
                                        Text("\(row.count.formatted()) · \(String(format: "%.1f%%", share))")
                                            .foregroundStyle(Color.dashboardDetail)
                                    }
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(row.bucket).fontWeight(.medium)
                                        Text("\(row.count.formatted()) · \(String(format: "%.1f%%", share))")
                                            .foregroundStyle(Color.dashboardDetail)
                                    }
                                }
                                GeometryReader { geo in
                                    let fillW = row.count > 0 ? max(4, geo.size.width * barFrac) : 0
                                    ZStack(alignment: .leading) {
                                        Capsule().fill(.primary.opacity(0.08))
                                        if fillW > 0 {
                                            Capsule()
                                                .fill((row.bucket == "0" ? Color.secondary : Color.accentColor).dashboardTint(in: colorScheme))
                                                .frame(width: fillW)
                                        }
                                    }
                                }
                                .frame(height: 8)
                                .accessibilityHidden(true)
                            }
                            .accessibilityElement(children: .combine)
                        }
                    }
                } else {
                    Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 8) {
                        ForEach(arena.match_depth) { row in
                            let share = arena.pool > 0 ? Double(row.count) / Double(arena.pool) * 100.0 : 0
                            let barFrac = Double(row.count) / Double(maxBucket)
                            GridRow {
                                Text(row.bucket)
                                    .gridCellAnchor(.leading)
                                GeometryReader { geo in
                                    let fillW = row.count > 0 ? max(4, geo.size.width * barFrac) : 0
                                    ZStack(alignment: .leading) {
                                        Capsule().fill(.primary.opacity(0.08))
                                        if fillW > 0 {
                                            Capsule()
                                                .fill((row.bucket == "0" ? Color.secondary : Color.accentColor).dashboardTint(in: colorScheme))
                                                .frame(width: fillW)
                                        }
                                    }
                                }
                                .frame(height: 8)
                                .frame(minWidth: 32, idealWidth: 64, maxWidth: .infinity)
                                .accessibilityHidden(true)
                                Text(row.count.formatted()).foregroundStyle(Color.dashboardDetail)
                                Text(String(format: "%.1f%%", share)).fontWeight(.medium)
                            }
                        }
                    }
                }
            }
            .font(.footnote.monospacedDigit())
        }
        .dashboardCard()
    }

    private func graphCard(_ arena: DashboardDTO.ArenaOverview) -> some View {
        VStack(alignment: .leading, spacing: 9) {
            cardHeading("Граф боёв")
            kvRow("Гигантская цепь", "\(arena.graph.giant_size.formatted()) (\(String(format: "%.0f%%", arena.graph.giant_pct)))")
            kvRow("Компонент / пар", "\(arena.graph.components) · пар \(arena.graph.isolated_pairs)")
            kvRow("Циклы", "\(arena.graph.cycles) (цепей \(arena.graph.chains_with_cycles))")
            kvRow("Группы вариантов", "\(arena.variants.confirmed_groups) (\(arena.variants.grouped_items))")
            kvRow("Кандидаты вар.", "\(arena.variants.pending_candidates)")
            kvRow(
                "Elo мед. / макс",
                "\(arena.elo_median.map { String(Int(round($0))) } ?? "—") / \(arena.elo_max.map { String(Int(round($0))) } ?? "—")"
            )
        }
        .dashboardCard()
    }

    // MARK: - 14-Day Activity Chart (Swift Charts)

    private func activityCard(_ days: [DashboardDTO.ActivityDay], hasXY: Bool) -> some View {
        let totalArena = days.reduce(0) { $0 + $1.arena_matches }
        let totalRatings = days.reduce(0) { $0 + ($1.ratings ?? 0) }
        let totalReviews = days.reduce(0) { $0 + $1.review_decisions }

        struct Point: Identifiable {
            let id: String
            let day: String
            let series: String
            let count: Int
        }
        let points: [Point] = days.flatMap { d in
            let label = String(d.date.suffix(2))
            var daily = [
                Point(id: "\(d.date)-a", day: label, series: "Бои", count: d.arena_matches),
            ]
            if hasXY {
                daily.append(Point(id: "\(d.date)-r", day: label, series: "X/Y", count: d.ratings ?? 0))
            }
            daily.append(Point(id: "\(d.date)-v", day: label, series: "Лента", count: d.review_decisions))
            return daily
        }

        return VStack(alignment: .leading, spacing: 10) {
            cardHeading("Активность за 14 дней")
            adaptiveLegend {
                legendDot(.green, "Бои \(totalArena.formatted())")
                if hasXY { legendDot(.blue, "X/Y \(totalRatings.formatted())") }
                legendDot(.orange, "Лента \(totalReviews.formatted())")
            }

            Chart(points) { p in
                BarMark(
                    x: .value("День", p.day),
                    y: .value("Действий", p.count)
                )
                .foregroundStyle(by: .value("Тип", p.series))
                .cornerRadius(2)
            }
            .chartForegroundStyleScale([
                "Бои": Color.green.dashboardTint(in: colorScheme),
                "X/Y": Color.blue.dashboardTint(in: colorScheme),
                "Лента": Color.orange.dashboardTint(in: colorScheme),
            ])
            .chartLegend(.hidden)
            .chartXAxis {
                AxisMarks(values: .automatic) { _ in
                    AxisValueLabel()
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(Color.dashboardDetail)
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) {
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5))
                        .foregroundStyle(.secondary.opacity(0.2))
                    AxisValueLabel()
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(Color.dashboardDetail)
                }
            }
            .frame(minHeight: 138, idealHeight: 160, maxHeight: .infinity)
        }
        .dashboardCard()
    }

    // MARK: - Coverage by Rating & Source

    private func breakdownCard(_ arena: DashboardDTO.ArenaOverview) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            cardHeading("Покрытие по рейтингам")

            Group {
                if typeSize.isAccessibilitySize {
                    VStack(alignment: .leading, spacing: 10) {
                        ForEach(arena.by_rating) { row in
                            VStack(alignment: .leading, spacing: 4) {
                                ViewThatFits(in: .horizontal) {
                                    HStack(alignment: .firstTextBaseline, spacing: 8) {
                                        Text(row.rating).fontWeight(.medium)
                                        Spacer(minLength: 0)
                                        Text("\(row.compared.formatted())/\(row.total.formatted()) · \(String(format: "%.0f%%", row.pct))")
                                            .foregroundStyle(Color.dashboardDetail)
                                    }
                                    VStack(alignment: .leading, spacing: 2) {
                                        Text(row.rating).fontWeight(.medium)
                                        Text("\(row.compared.formatted())/\(row.total.formatted()) · \(String(format: "%.0f%%", row.pct))")
                                            .foregroundStyle(Color.dashboardDetail)
                                    }
                                }
                                GeometryReader { geo in
                                    ZStack(alignment: .leading) {
                                        Capsule().fill(.primary.opacity(0.08))
                                        Capsule().fill(HIGScoreColor.forRating(row.rating).dashboardTint(in: colorScheme))
                                            .frame(width: max(row.compared > 0 ? 3 : 0, geo.size.width * min(1, row.pct / 100.0)))
                                    }
                                }
                                .frame(height: 8)
                                .accessibilityHidden(true)
                            }
                            .accessibilityElement(children: .combine)
                        }
                    }
                } else {
                    Grid(alignment: .trailing, horizontalSpacing: 8, verticalSpacing: 8) {
                        ForEach(arena.by_rating) { row in
                            GridRow {
                                Text(row.rating)
                                    .gridCellAnchor(.leading)
                                GeometryReader { geo in
                                    ZStack(alignment: .leading) {
                                        Capsule().fill(.primary.opacity(0.08))
                                        Capsule().fill(HIGScoreColor.forRating(row.rating).dashboardTint(in: colorScheme))
                                            .frame(width: max(row.compared > 0 ? 3 : 0, geo.size.width * min(1, row.pct / 100.0)))
                                    }
                                }
                                .frame(height: 8)
                                .frame(minWidth: 32, idealWidth: 64, maxWidth: .infinity)
                                .accessibilityHidden(true)
                                Text("\(row.compared.formatted())/\(row.total.formatted())")
                                    .foregroundStyle(Color.dashboardDetail)
                                Text(String(format: "%.0f%%", row.pct))
                                    .fontWeight(.medium)
                            }
                        }
                    }
                }
            }
            .font(.footnote.monospacedDigit())

            Divider()

            ScrollView(.horizontal) {
                HStack(spacing: 6) {
                    MetricPill("import \(arena.by_label.import.formatted())", tint: .green)
                    MetricPill("no_import \(arena.by_label.no_import.formatted())", tint: .red)
                    MetricPill("без метки \(arena.by_label.unlabelled.formatted())")
                }
            }
            .scrollIndicators(.hidden)
        }
        .dashboardCard()
    }

    // MARK: - Models & Quality

    private func modelsCard(_ dash: DashboardDTO) -> some View {
        let imp = dash.models.import_model

        return VStack(alignment: .leading, spacing: 10) {
            cardHeading(dash.hasRank || !dash.hasXY ? "Модель Rank / Import" : "Модели и качество") {
                Button("Модели") {
                    HIGHaptics.selection()
                    appState.openDashboardAction("training")
                }
            }

            VStack(alignment: .leading, spacing: 6) {
                modelTitle("Import", candidate: imp.candidate_ready, detail: imp.revision.map { String($0.prefix(8)) })
                if imp.loaded {
                    kvRow("Val ROC-AUC / BalAcc", "\(Self.fmt(imp.validation_auc, 3)) / \(Self.fmt(imp.validation_bal_acc, 3))")
                    kvRow("Val Auto-Prec / P@50", "\(Self.pct(imp.validation_auto_prec)) / \(Self.pct(imp.validation_p50))")
                    if dash.hasRank {
                        kvRow("Train ROC-AUC", Self.fmt(imp.train_auc, 3))
                    } else {
                        kvRow("Val Spearman / MAE", "\(Self.fmt(imp.validation_spearman, 3)) / \(Self.fmt(imp.validation_mae, 3))")
                        kvRow("Train парная / AUC", "\(Self.pct(imp.train_pairwise_acc)) / \(Self.fmt(imp.train_auc, 3))")
                    }
                    if let thr = imp.threshold {
                        let band = imp.uncertainty.flatMap { u -> String? in
                            guard u.count == 2 else { return nil }
                            return String(format: " · [%.2f, %.2f]", u[0], u[1])
                        } ?? ""
                        kvRow("Порог / зона", String(format: "%.3f%@", thr, band))
                    }
                } else {
                    Text("Модель импорта не загружена")
                        .font(.subheadline)
                        .foregroundStyle(Color.dashboardDetail)
                }
            }

            if dash.hasRank {
                Divider()
                VStack(alignment: .leading, spacing: 6) {
                    Text("Rank")
                        .font(.subheadline.weight(.semibold))
                    kvRow("Spearman (val / train)", "\(Self.fmt(imp.validation_spearman, 3)) / \(Self.fmt(imp.train_spearman, 3))")
                    kvRow("Парная точность (train)", Self.pct(imp.train_pairwise_acc))
                }
            }

            if dash.hasXY, let xy = dash.models.xy_model {
                Divider()
                xyModelSummary(xy, axes: dash.axes ?? Axes())
            }
        }
        .dashboardCard()
    }

    private func xyModelSummary(_ xy: DashboardDTO.XYModelOverview, axes: Axes) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            modelTitle("Голова X/Y", candidate: xy.candidate_ready,
                       detail: xy.encoder_name.map { "\($0) · \(xy.image_size ?? 0)px" })
            if xy.loaded {
                kvRow("OOF MAE (\(axes.x) / \(axes.y))", "\(Self.fmt(xy.oof_mae_x, 3)) / \(Self.fmt(xy.oof_mae_y, 3))")
                kvRow("Train MAE (\(axes.x) / \(axes.y))", "\(Self.fmt(xy.train_mae_x, 3)) / \(Self.fmt(xy.train_mae_y, 3))")
            } else {
                Text("Голова X/Y не загружена")
                    .font(.subheadline)
                    .foregroundStyle(Color.dashboardDetail)
            }
        }
    }

    // MARK: - Annotations & Audit

    private func annotationsCard(_ ann: DashboardDTO.AnnotationsOverview, axes: Axes) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            cardHeading("Разметка X/Y и калибровка") {
                Button("Разметка") {
                    HIGHaptics.selection()
                    appState.openDashboardAction("annotation")
                }
            }

            kvRow("Всего оценок", "\(ann.total.formatted()) (pHash \(String(format: "%.1f%%", ann.phash_pct)))")
            kvRow("Среднее (\(axes.x) / \(axes.y))", "\(Self.signed(ann.mean_x)) / \(Self.signed(ann.mean_y))")
            kvRow(
                "Квадранты (+/+ · +/− · −/+ · −/−)",
                "\(ann.quadrants.pp) · \(ann.quadrants.pn) · \(ann.quadrants.np) · \(ann.quadrants.nn)"
            )

            Divider()

            kvRow(
                "Контрольный аудит",
                ann.audit.sampled > 0 ? "\(ann.audit.reviewed) / \(ann.audit.sampled)" : "Не запускался"
            )
            if ann.audit.reviewed > 0 {
                kvRow("Аудит MAE (X / Y)", "\(Self.fmt(ann.audit.mae_x, 2)) / \(Self.fmt(ann.audit.mae_y, 2))")
                kvRow("Дрейф (X / Y)", "\(Self.signed(ann.audit.drift_x)) / \(Self.signed(ann.audit.drift_y))")
            }
        }
        .dashboardCard()
    }

    // MARK: - Services & Review Queue

    private func servicesCard(_ srv: DashboardDTO.ServicesOverview, review: DashboardDTO.ReviewOverview) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            cardHeading("Сервисы и очередь Ленты") {
                Button("Лента") {
                    HIGHaptics.selection()
                    appState.openDashboardAction("import-review")
                }
            }

            let mb = srv.monbooru
            let mbValue: String = if !mb.configured {
                "Не подключён"
            } else if mb.reachable {
                mb.galleries.map { "\($0.name): \($0.total.map { $0.formatted() } ?? "?")" }.joined(separator: " · ")
            } else {
                "Нет ответа (\(mb.url))"
            }

            kvRow("Monbooru", mbValue, tint: mb.configured ? (mb.reachable ? .green : .red) : .secondary)
            kvRow(
                "Python worker",
                "\(srv.worker.device) · очередь \(srv.worker.interactive_queued) инт. / \(srv.worker.background_queued) фон"
            )
            kvRow(
                "Rust-скорер · MonEmbedDB",
                "\(srv.scorer.configured ? "активен" : "локально") · \(srv.monembeddb.mode == "off" ? "выкл" : srv.monembeddb.mode)"
            )
            kvRow(
                "Очередь Ленты",
                "в работе \(review.pending_ops) · ошибок \(review.failed_ops) · за 24ч \(review.saved_24h)",
                tint: review.failed_ops > 0 ? .red : .primary
            )
            kvRow(
                "Всего решений Ленты",
                "\(review.saved_total.formatted()) (принято \(review.accepted_total.formatted()) / отклонено \(review.rejected_total.formatted()))"
            )
        }
        .dashboardCard()
    }

    // MARK: - Helpers

    private func cardHeading(_ title: String) -> some View {
        Text(title)
            .font(.headline)
            .accessibilityAddTraits(.isHeader)
            #if os(iOS)
            .frame(minHeight: 44, alignment: .leading)
            #endif
    }

    private func cardHeading<Action: View>(_ title: String, @ViewBuilder action: () -> Action) -> some View {
        let heading = Text(title).font(.headline).accessibilityAddTraits(.isHeader)
        let button = action()
            .buttonStyle(.borderless)
            .foregroundStyle(HIGColor.link(in: colorScheme))
            .font(.subheadline.weight(.medium))
            .dashboardTarget()
        return ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                heading.fixedSize()
                Spacer(minLength: 0)
                button.fixedSize()
            }
            #if os(iOS)
            .frame(minHeight: 44)
            #endif
            VStack(alignment: .leading, spacing: 4) {
                heading
                button
            }
        }
    }

    private func modelTitle(_ title: String, candidate: Bool, detail: String?) -> some View {
        let labels = Group {
            Text(title).font(.subheadline.weight(.semibold))
            if candidate { MetricPill("Кандидат", tint: .orange) }
        }
        let metadata = Group {
            if let detail {
                Text(detail).font(.footnote.monospaced()).foregroundStyle(Color.dashboardDetail)
            }
        }
        return ViewThatFits(in: .horizontal) {
            HStack(spacing: 8) {
                labels
                Spacer(minLength: 0)
                metadata
            }
            VStack(alignment: .leading, spacing: 4) {
                labels
                metadata
            }
        }
        .accessibilityElement(children: .combine)
    }

    private func adaptiveLegend<Content: View>(@ViewBuilder content: () -> Content) -> some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) { content() }
            VStack(alignment: .leading, spacing: 6) { content() }
        }
        .font(.footnote.monospacedDigit())
    }

    private func legendDot(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 5) {
            Circle()
                .fill(color.dashboardTint(in: colorScheme))
                .frame(width: 8, height: 8)
                .accessibilityHidden(true)
            Text(text)
        }
    }

    private func kvRow(_ key: String, _ value: String, tint: Color = .primary) -> some View {
        let name = Text(key).foregroundStyle(Color.dashboardDetail)
        let number = Text(value)
            .fontWeight(.medium).monospacedDigit()
            .foregroundStyle(tint.dashboardTint(in: colorScheme))
        return ViewThatFits(in: .horizontal) {
            HStack(alignment: .firstTextBaseline, spacing: 0) {
                name
                Spacer(minLength: 12)
                number
            }
            VStack(alignment: .leading, spacing: 3) {
                name
                number
            }
        }
        .font(.subheadline)
        .frame(maxWidth: .infinity, alignment: .leading)
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .combine)
    }

    private func refresh() async {
        guard !Task.isCancelled, !appState.isTogglingSfw else { return }
        generation += 1
        let token = generation
        let scope = self.scope
        if dataScope != scope {
            data = nil
            health = nil
            healthError = nil
            dataScope = scope
        }
        loading = true
        errorText = nil
        defer { if token == generation { loading = false } }
        do {
            let result: DashboardDTO = try await appState.client.get("/api/dashboard")
            guard !Task.isCancelled, token == generation, scope == self.scope, !appState.isTogglingSfw else { return }
            data = result
        } catch {
            guard !Task.isCancelled, token == generation, scope == self.scope, !appState.isTogglingSfw,
                  !appState.handleDashboardAuthorization(error) else { return }
            errorText = dashboardFailure(data == nil ? "Не удалось загрузить обзор" : "Не удалось обновить обзор", error)
        }
    }

    private static func fmt(_ value: Double?, _ digits: Int) -> String {
        guard let value else { return "—" }
        return String(format: "%.\(digits)f", value)
    }

    private static func pct(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%.1f%%", value * 100)
    }

    private static func signed(_ value: Double?) -> String {
        guard let value else { return "—" }
        return String(format: "%+.2f", value)
    }

    fileprivate static func formatTimestamp(_ iso: String) -> String {
        let f = ISO8601DateFormatter()
        f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        if let date = f.date(from: iso) ?? ISO8601DateFormatter().date(from: iso) {
            return date.formatted(date: .omitted, time: .shortened)
        }
        return iso
    }
}

private extension Color {
    // At small text sizes the system secondary label is too faint on a white card.
    static var dashboardDetail: Color { HIGColor.detailText }

    func dashboardTint(in scheme: ColorScheme) -> Color {
        scheme == .light ? mix(with: .primary, by: 0.35) : self
    }
}

private extension View {
    func dashboardCard(inset: CGFloat = 16) -> some View {
        self
            .frame(minWidth: 0, maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
            .padding(inset)
            .higContentCard(cornerRadius: 16)
    }

    func dashboardTarget() -> some View {
        self
            #if os(iOS)
            .frame(minWidth: 44, minHeight: 44)
            #endif
            .contentShape(Rectangle())
    }
}

private extension AppState {
    func handleDashboardAuthorization(_ error: Error) -> Bool {
        guard let status = (error as? APIError)?.status, status == 401 || status == 403 else { return false }
        if case .connected = serverStatus { serverStatus = .authorizationFailed(status) }
        return true
    }
}

private func dashboardFailure(_ message: String, _ error: Error) -> String {
    // APIError may include raw HTML or a JSON preview. Keep it out of the banner.
    guard let status = (error as? APIError)?.status, status > 0 else {
        return "\(message). Проверьте соединение."
    }
    return status == 200 ? "\(message). Некорректный ответ сервера." : "\(message) (HTTP \(status))."
}

private struct DashboardWarning: View {
    let message: String
    let retry: () -> Void
    var dismiss: (() -> Void)?

    var body: some View {
        let description = Label(message, systemImage: "exclamationmark.triangle.fill")
            .font(.callout)
            .fixedSize(horizontal: false, vertical: true)
        let actions = HStack(spacing: 8) {
            Button("Повторить", action: retry)
                .buttonStyle(.bordered)
                #if os(iOS)
                .controlSize(.large)
                #endif
            if let dismiss {
                Button("Скрыть предупреждение", systemImage: "xmark", action: dismiss)
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
                    .dashboardTarget()
            }
        }
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) {
                description
                Spacer(minLength: 0)
                actions
            }
            VStack(alignment: .leading, spacing: 10) {
                description
                actions
            }
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(12)
        .background(.orange.opacity(0.10), in: RoundedRectangle(cornerRadius: 12))
    }
}

// MARK: - Server health

private struct ServerHealth: Decodable, Sendable {
    let generated_at: String
    let status: String
    let uptime_seconds: Int
    let services: [String: Service]
    let memory: Memory
    let backup: Backup
    let sla: SLA
    let alerts: [Alert]

    struct Service: Decodable, Sendable {
        let ok: Bool
        let latency_ms: Double
        let detail: String
    }

    struct Memory: Decodable, Sendable {
        let system_free_mb: Double?
        let pressure: String
    }

    struct Backup: Decodable, Sendable {
        let ok: Bool
        let age_hours: Double?
        let stale: Bool
        let verify_ok: Bool?
    }

    struct SLA: Decodable, Sendable {
        let status: String
        let breaches: Int
        let errors_5xx: Int
        let worst_class: String?
        let worst_p95_ms: Double
    }

    struct Alert: Decodable, Sendable {
        let key: String
        let severity: String
        let title: String
        let detail: String
    }
}

private struct SLASnapshot: Decodable, Sendable {
    let classes: [String: Metrics]
    let slow_requests: [SlowRequest]

    struct Metrics: Decodable, Sendable {
        let count: Int
        let p95_ms: Double
        let target_p95_ms: Double
        let breaches: Int
        let errors_5xx: Int
        let status: String
    }

    struct SlowRequest: Decodable, Sendable, Identifiable {
        let id: String
        let timestamp: String
        let route: String
        let status: Int
        let duration_ms: Double
    }
}

private struct ServerHealthCard: View {
    @Environment(AppState.self) private var appState
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.dynamicTypeSize) private var typeSize
    @ViewState private var expanded = false
    @ViewState private var snapshot: SLASnapshot?
    @ViewState private var detailsUnavailable = false
    @ViewState private var detailsError: String?
    @ViewState private var confirmingReset = false
    @ViewState private var resetting = false

    let health: ServerHealth
    let request: String?
    let refresh: () -> Void

    private static let serviceNames = [
        ("monlearner", "MonLearner"), ("python_worker", "Python"), ("monbooru", "Monbooru"),
        ("scorer", "Scorer"), ("monembeddb", "EmbedDB"),
    ]

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 10) {
                    heading
                    Spacer(minLength: 0)
                    resources
                }
                VStack(alignment: .leading, spacing: 8) {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) { heading }
                        VStack(alignment: .leading, spacing: 6) { heading }
                    }
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) { resources }
                        VStack(alignment: .leading, spacing: 6) { resources }
                    }
                }
            }
            if typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 12) { services(inline: false) }
            } else {
                ViewThatFits(in: .horizontal) {
                    Grid(alignment: .leading, horizontalSpacing: 12) {
                        GridRow { services(inline: false) }
                    }
                    VStack(alignment: .leading, spacing: 8) { services(inline: true) }
                }
            }
            Divider()
            if detailsUnavailable {
                summaryLabel
            } else {
                DisclosureGroup(isExpanded: $expanded) {
                    if expanded { slaDetails }
                } label: {
                    summaryLabel
                }
                .disabled(resetting)
                .task(id: expanded ? request : nil) {
                    if expanded { await loadSLA() }
                }
            }
        }
        .dashboardCard()
    }

    @ViewBuilder
    private var heading: some View {
        let status = switch health.status {
        case "ok": "Норма"
        case "critical": "Критично"
        default: "Внимание"
        }
        Text("Сервер")
            .font(.headline)
            .accessibilityAddTraits(.isHeader)

        MetricPill(status, tint: tint(health.status))
        Label(uptime, systemImage: "clock")
            .font(.footnote.monospacedDigit())
            .foregroundStyle(Color.dashboardDetail)
            .accessibilityLabel("Время работы \(uptime)")
    }

    @ViewBuilder
    private var resources: some View {
        let memory = health.memory
        if memory.pressure != "unknown", let free = memory.system_free_mb {
            MetricPill("Свободно \(String(format: "%.1f", free / 1024)) ГБ", tint: tint(memory.pressure))
        } else {
            MetricPill("ОЗУ: нет доступа", tint: .secondary)
        }
        let backup = health.backup
        let age = backup.age_hours.map { $0 < 1 ? "Бэкап < 1 ч назад" : "Бэкап \($0.rounded(.down).formatted()) ч назад" }
        let backupTint: Color = if backup.verify_ok == false || (!backup.ok && backup.age_hours != nil) {
            .red
        } else if backup.stale {
            .orange
        } else {
            age == nil ? .secondary : .green
        }
        MetricPill(age ?? "Нет бэкапа", tint: backupTint)
    }

    private func services(inline: Bool) -> some View {
        ForEach(Self.serviceNames, id: \.0) { key, name in
            if let service = health.services[key] {
                serviceLabel(name, service, inline: inline)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var summaryLabel: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) { slaSummary }
            VStack(alignment: .leading, spacing: 4) { slaSummary }
        }
        .dashboardTarget()
        .accessibilityElement(children: .combine)
    }

    private func loadSLA() async {
        guard request != nil, !Task.isCancelled else { return }
        let client = appState.client
        do {
            let result: SLASnapshot = try await client.get("/api/observability/sla")
            guard !Task.isCancelled, client === appState.client else { return }
            snapshot = result
            detailsError = nil
        } catch {
            guard !Task.isCancelled, client === appState.client,
                  !appState.handleDashboardAuthorization(error) else { return }
            if (error as? APIError)?.status == 404 {
                snapshot = nil
                detailsUnavailable = true
                return
            }
            detailsError = dashboardFailure("Не удалось обновить SLA", error)
        }
    }

    private func resetSLA() async {
        guard !resetting, request != nil, case .connected = appState.serverStatus else { return }
        let client = appState.client
        resetting = true
        defer { resetting = false }
        do {
            let _: [String: String] = try await client.post("/api/observability/sla/reset")
            guard client === appState.client else { return }
            refresh()
        } catch {
            guard client === appState.client, !appState.handleDashboardAuthorization(error) else { return }
            appState.showToast(dashboardFailure("Не удалось сбросить SLA", error), isError: true)
        }
    }

    private var uptime: String {
        let minutes = health.uptime_seconds / 60
        if minutes >= 1440 { return "\(minutes / 1440) д \(minutes / 60 % 24) ч" }
        if minutes >= 60 { return "\(minutes / 60) ч \(minutes % 60) мин" }
        return minutes > 0 ? "\(minutes) мин" : "\(health.uptime_seconds) с"
    }

    private func serviceLabel(_ name: String, _ service: ServerHealth.Service, inline: Bool) -> some View {
        let skipped = service.detail == "not configured"
        let latency = milliseconds(service.latency_ms)
        let subtitle = skipped ? "Не настроен" : service.ok ? latency : "Сбой · \(latency)"
        let symbol = skipped ? "minus.circle" : service.ok ? "checkmark.circle.fill" : "exclamationmark.triangle.fill"
        let color: Color = skipped ? .secondary : service.ok ? .green : .red
        let indicator = Image(systemName: symbol)
            .font(.footnote)
            .foregroundStyle(color.dashboardTint(in: colorScheme))
            .accessibilityHidden(true)
        let label = Text(name).font(.subheadline.weight(.medium))
        let detail = Text(subtitle).font(.footnote.monospacedDigit()).foregroundStyle(Color.dashboardDetail)
        return Group {
            if typeSize >= .accessibility4 {
                // Give service names the full line, keeping the symbol next to the status.
                VStack(alignment: .leading, spacing: 3) {
                    Text(name).font(.subheadline.weight(.medium))
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        indicator
                        detail
                    }
                }
            } else {
                HStack(alignment: .firstTextBaseline, spacing: 6) {
                    indicator
                    if inline {
                        label.layoutPriority(1)
                        Spacer(minLength: 0)
                        detail.multilineTextAlignment(.trailing)
                    } else {
                        VStack(alignment: .leading, spacing: 3) {
                            label
                            detail
                        }
                    }
                }
            }
        }
        .accessibilityElement(children: .combine)
        .help(skipped ? subtitle : "\(service.detail) · \(latency)")
    }

    @ViewBuilder
    private var slaSummary: some View {
        let sla = health.sla
        let latency = sla.worst_class.map { "\($0) · p95 \(milliseconds(sla.worst_p95_ms))" }
        Text("SLA · \(latency ?? "нет запросов")")
            .font(.subheadline.weight(.semibold).monospacedDigit())
            .foregroundStyle(sla.status == "ok" ? Color.primary : tint(sla.status).dashboardTint(in: colorScheme))
        Text("Превышений \(sla.breaches) · 5xx \(sla.errors_5xx)")
            .font(.footnote.monospacedDigit())
            .foregroundStyle(Color.dashboardDetail)
    }

    @ViewBuilder
    private var slaDetails: some View {
        if let detailsError {
            DashboardWarning(message: detailsError, retry: refresh)
        }
        if let snapshot {
            VStack(alignment: .leading, spacing: 10) {
                ViewThatFits(in: .horizontal) {
                    classTable(snapshot)
                    ScrollView(.horizontal) { classTable(snapshot) }
                }
                if snapshot.slow_requests.isEmpty {
                    Text("Медленных запросов нет").foregroundStyle(Color.dashboardDetail)
                } else {
                    Text("Последние медленные запросы").fontWeight(.semibold)
                    ForEach(snapshot.slow_requests.prefix(5)) { request in
                        let statusColor: Color = request.status >= 500 ? HIGColor.destructiveText : .dashboardDetail
                        if typeSize.isAccessibilitySize {
                            VStack(alignment: .leading, spacing: 2) {
                                Text(request.route)
                                    .fixedSize(horizontal: false, vertical: true)
                                HStack(spacing: 8) {
                                    Text(DashboardView.formatTimestamp(request.timestamp))
                                        .foregroundStyle(Color.dashboardDetail)
                                    Text("\(request.status) · \(milliseconds(request.duration_ms))")
                                        .foregroundStyle(statusColor)
                                }
                            }
                            .accessibilityElement(children: .combine)
                        } else {
                            HStack(alignment: .firstTextBaseline, spacing: 8) {
                                Text(DashboardView.formatTimestamp(request.timestamp))
                                    .foregroundStyle(Color.dashboardDetail)
                                Text(request.route)
                                    .lineLimit(2)
                                    .truncationMode(.middle)
                                Spacer(minLength: 0)
                                Text("\(request.status) · \(milliseconds(request.duration_ms))")
                                    .fixedSize()
                                    .foregroundStyle(statusColor)
                            }
                            .accessibilityElement(children: .combine)
                        }
                    }
                }
            }
            .font(.footnote.monospacedDigit())
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.top, 8)
        } else if detailsError == nil {
            ProgressView().controlSize(.small)
        }
        Button("Сбросить SLA", role: .destructive) { confirmingReset = true }
            .buttonStyle(.bordered)
            #if os(iOS)
            .controlSize(.large)
            #endif
            .disabled(request == nil || resetting)
            .confirmationDialog("Сбросить статистику SLA?", isPresented: $confirmingReset, titleVisibility: .visible) {
                Button("Сбросить SLA", role: .destructive) { Task { await resetSLA() } }
                Button("Отмена", role: .cancel) {}
            } message: {
                Text("Сервер обнулит счётчики и очистит список медленных запросов для всех пользователей.")
            }
    }

    private func classTable(_ snapshot: SLASnapshot) -> some View {
        Grid(alignment: .trailing, horizontalSpacing: 10, verticalSpacing: 6) {
            GridRow {
                Text("Класс").gridColumnAlignment(.leading)
                Text("p95, мс")
                Text("Цель, мс")
                Text("Сверх SLA").accessibilityLabel("Превышения SLA")
                Text("5xx")
            }
            .foregroundStyle(Color.dashboardDetail)
            ForEach(snapshot.classes.keys.sorted(), id: \.self) { name in
                if let metrics = snapshot.classes[name] {
                    GridRow {
                        Text(name)
                        Text(metrics.count > 0 ? durationNumber(metrics.p95_ms) : "—")
                            .foregroundStyle(metrics.count > 0 ? tint(metrics.status).dashboardTint(in: colorScheme) : Color.dashboardDetail)
                        Text(durationNumber(metrics.target_p95_ms))
                        Text(metrics.breaches.formatted())
                        Text(metrics.errors_5xx.formatted())
                    }
                }
            }
        }
        .fixedSize()
    }

    private func durationNumber(_ value: Double) -> String {
        value.formatted(.number.precision(.fractionLength(0...1)))
    }

    private func milliseconds(_ value: Double) -> String {
        "\(durationNumber(value)) мс"
    }

    private func tint(_ status: String) -> Color {
        switch status {
        case "normal", "ok": .green
        case "critical": .red
        default: .orange
        }
    }
}
