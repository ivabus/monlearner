import Charts
import Foundation
import MonLearnerCore
import SwiftUI

public struct DashboardView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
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

    private var isCompact: Bool {
        #if os(iOS)
        horizontalSizeClass == .compact
        #else
        false
        #endif
    }

    public var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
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
                        alertsSection(data)
                        kpiGrid(data)
                    }
                    if let healthError {
                        DashboardWarning(message: healthError, retry: { healthRevision += 1 })
                    }
                    if let health {
                        ServerHealthCard(health: health, request: healthRequest) {
                            healthRevision += 1
                        }
                        .id(scope)
                    }
                    if let data { details(data) }
                } else {
                    progress
                }
            }
            .padding(isCompact ? 12 : 18)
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

    @ViewBuilder
    private func details(_ dash: DashboardDTO) -> some View {
        let annotations = dash.hasXY ? dash.annotations : nil
        let axes = dash.axes ?? Axes()
        if isCompact {
            VStack(spacing: 14) {
                modelsCard(dash)
                arenaCard(dash.arena)
                activityCard(dash.activity_14d, hasXY: dash.hasXY)
                breakdownCard(dash.arena)
                if let annotations { annotationsCard(annotations, axes: axes) }
                servicesCard(dash.services, review: dash.review)
            }
        } else {
            if let annotations {
                Grid(horizontalSpacing: 14) {
                    GridRow {
                        modelsCard(dash)
                        annotationsCard(annotations, axes: axes)
                    }
                }
            } else {
                modelsCard(dash)
            }
            arenaCard(dash.arena)
            Grid(horizontalSpacing: 14, verticalSpacing: 14) {
                GridRow {
                    activityCard(dash.activity_14d, hasXY: dash.hasXY)
                    breakdownCard(dash.arena)
                }
            }
            servicesCard(dash.services, review: dash.review)
        }
    }

    // MARK: - Header

    private func header(_ dash: DashboardDTO) -> some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text("Обзор системы")
                    .font(.title2.weight(.bold))
                HStack(spacing: 6) {
                    Text("Обновлено \(Self.formatTimestamp(dash.generated_at))")
                        .font(.caption.monospacedDigit())
                        .foregroundStyle(.secondary)
                    if dash.sfw {
                        MetricPill("Только SFW", tint: .green)
                    }
                }
            }
            Spacer(minLength: 0)
            Button {
                Task { await refresh() }
            } label: {
                if loading {
                    ProgressView().controlSize(.small)
                } else {
                    Label("Обновить", systemImage: "arrow.clockwise")
                }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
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
                HStack(spacing: 10) {
                    Image(systemName: symbol)
                        .foregroundStyle(tint)
                        .font(.body)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(rankCandidate ? "Готов кандидат Rank / Import" : alert.title)
                            .font(.subheadline.weight(.semibold))
                        Text(alert.detail)
                            .font(.caption)
                            .foregroundStyle(.secondary)
                    }
                    Spacer(minLength: 0)
                    if let label = alert.action_label, let section = alert.action_section,
                       hasXY || (section != "annotation" && section != "outliers") {
                        Button(label) {
                            HIGHaptics.selection()
                            appState.openDashboardAction(section)
                        }
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                    }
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

    // MARK: - Hero KPIs

    private func kpiGrid(_ dash: DashboardDTO) -> some View {
        let arena = dash.arena
        let imp = dash.models.import_model
        let goalPct = arena.daily_goal > 0
            ? min(100, Int(round(Double(arena.today_matches) / Double(arena.daily_goal) * 100)))
            : 0

        let coverageTile = kpiTile(
            title: "Покрытие Арены",
            value: String(format: "%.1f%%", arena.compared_pct),
            subtitle: "\(arena.compared.formatted()) / \(arena.pool.formatted()) · пружины \(String(format: "%.1f%%", arena.effective_pct))",
            tint: arena.compared_pct >= 50 ? .green : .accentColor
        )
        let battlesTile = kpiTile(
            title: "Бои сегодня",
            value: "\(arena.today_matches.formatted()) / \(arena.daily_goal.formatted())",
            subtitle: "\(goalPct)% цели · всего \(arena.active_matches.formatted())",
            tint: arena.today_matches >= arena.daily_goal ? .green : .blue
        )
        let importTile = kpiTile(
            title: "Import",
            value: imp.validation_auc.map { String(format: "AUC %.3f", $0) } ?? (imp.loaded ? "Активен" : "Нет модели"),
            subtitle: imp.loaded
                ? "Auto-Precision \(Self.pct(imp.validation_auto_prec)) · P@50 \(Self.pct(imp.validation_p50))"
                : "Обучите в «Модели»",
            tint: (imp.validation_auc ?? 0) >= 0.9 ? .green : .secondary
        )

        return Group {
            if isCompact {
                Grid(horizontalSpacing: 10, verticalSpacing: 10) {
                    GridRow {
                        importTile
                        companionModelTile(dash)
                    }
                    GridRow {
                        coverageTile
                        battlesTile
                    }
                }
            } else {
                Grid(horizontalSpacing: 12, verticalSpacing: 12) {
                    GridRow {
                        importTile
                        companionModelTile(dash)
                        coverageTile
                        battlesTile
                    }
                }
            }
        }
    }

    @ViewBuilder
    private func companionModelTile(_ dash: DashboardDTO) -> some View {
        let imp = dash.models.import_model
        if dash.hasRank || !dash.hasXY {
            kpiTile(
                title: "Rank",
                value: dash.hasRank
                    ? imp.validation_spearman.map { String(format: "ρ %.3f", $0) } ?? "Активен"
                    : "Нет модели",
                subtitle: dash.hasRank ? "Парная точность (train) \(Self.pct(imp.train_pairwise_acc))" : "Обучите в «Модели»",
                tint: dash.hasRank ? .teal : .secondary
            )
        } else if let annotations = dash.annotations {
            kpiTile(
                title: "Разметка X/Y",
                value: annotations.total.formatted(),
                subtitle: "pHash \(String(format: "%.0f%%", annotations.phash_pct)) · Лента за 24 ч \(dash.review.saved_24h.formatted())",
                tint: .teal
            )
        }
    }

    private func kpiTile(title: String, value: String, subtitle: String, tint: Color) -> some View {
        VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                Circle()
                    .fill(tint)
                    .frame(width: 7, height: 7)
                Text(title)
                    .font(.caption.weight(.medium))
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            Text(value)
                .font(.title2.weight(.bold).monospacedDigit())
                .foregroundStyle(.primary)
                .lineLimit(1)
                .minimumScaleFactor(0.75)
            Text(subtitle)
                .font(.caption2.monospacedDigit())
                .foregroundStyle(.secondary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(13)
        .higContentCard(cornerRadius: 12)
    }

    // MARK: - Arena Coverage & Graph Card

    private func arenaCard(_ arena: DashboardDTO.ArenaOverview) -> some View {
        let pool = max(1, Double(arena.pool))
        let playedFrac = Double(arena.compared) / pool
        let springFrac = Double(arena.spring_linked) / pool

        return VStack(alignment: .leading, spacing: 12) {
            HStack {
                Text("Покрытие Арены и граф боёв")
                    .font(.headline)
                Spacer()
                Button("В Арену") {
                    HIGHaptics.selection()
                    appState.openDashboardAction("arena")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(Color.accentColor)
                .font(.caption.weight(.semibold))
            }

            // Segmented Coverage Bar
            GeometryReader { geo in
                let w = max(1, geo.size.width)
                HStack(spacing: 0) {
                    Rectangle().fill(Color.green.opacity(0.85))
                        .frame(width: w * playedFrac)
                    Rectangle().fill(Color.blue.opacity(0.75))
                        .frame(width: w * springFrac)
                    Rectangle().fill(.primary.opacity(0.08))
                }
                .clipShape(Capsule())
            }
            .frame(height: 11)

            let legendContent = Group {
                legendDot(.green, "Сыграно \(arena.compared.formatted()) (\(String(format: "%.1f%%", arena.compared_pct)))")
                legendDot(.blue, "Пружиной +\(arena.spring_linked.formatted())")
                legendDot(.secondary.opacity(0.45), "Без боёв \(arena.unplayed.formatted())")
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 12) { legendContent }
                VStack(alignment: .leading, spacing: 4) { legendContent }
            }
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.secondary)

            // Match Depth Histogram — pixel-aligned native bars (zero label overlap, zero clipping)
            Text("Глубина покрытия (боёв на картинку)")
                .font(.caption.weight(.semibold))
                .foregroundStyle(.secondary)

            let maxBucket = max(1, arena.match_depth.map(\.count).max() ?? 1)
            VStack(spacing: 8) {
                ForEach(arena.match_depth) { row in
                    let share = arena.pool > 0 ? Double(row.count) / Double(arena.pool) * 100.0 : 0
                    let barFrac = Double(row.count) / Double(maxBucket)
                    HStack(spacing: 10) {
                        Text(row.bucket)
                            .font(.caption.weight(.medium).monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: 30, alignment: .trailing)

                        GeometryReader { geo in
                            let fillW = row.count > 0 ? max(4, geo.size.width * barFrac) : 0
                            ZStack(alignment: .leading) {
                                Capsule().fill(.primary.opacity(0.08))
                                if fillW > 0 {
                                    Capsule()
                                        .fill(row.bucket == "0" ? Color.secondary.opacity(0.45) : Color.accentColor)
                                        .frame(width: fillW)
                                }
                            }
                        }
                        .frame(height: 8)

                        Text("\(row.count.formatted()) · \(String(format: "%.1f%%", share))")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: isCompact ? 86 : 98, alignment: .trailing)
                            .lineLimit(1)
                    }
                }
            }

            Divider()

            // Graph & Variants metrics
            let statColumns = isCompact
                ? [
                    GridItem(.flexible(), spacing: 12, alignment: .leading),
                    GridItem(.flexible(), spacing: 12, alignment: .leading),
                ]
                : [
                    GridItem(.flexible(), spacing: 12, alignment: .leading),
                    GridItem(.flexible(), spacing: 12, alignment: .leading),
                    GridItem(.flexible(), spacing: 12, alignment: .leading),
                ]
            LazyVGrid(columns: statColumns, spacing: 10) {
                miniStat("Гигантская цепь", "\(arena.graph.giant_size.formatted()) (\(String(format: "%.0f%%", arena.graph.giant_pct)))")
                miniStat("Компонент / пар", "\(arena.graph.components) · пар \(arena.graph.isolated_pairs)")
                miniStat("Циклы", "\(arena.graph.cycles) (цепей \(arena.graph.chains_with_cycles))")
                miniStat("Группы вариантов", "\(arena.variants.confirmed_groups) (\(arena.variants.grouped_items))")
                miniStat("Кандидаты вар.", "\(arena.variants.pending_candidates)")
                miniStat(
                    "Elo мед. / макс",
                    "\(arena.elo_median.map { String(Int(round($0))) } ?? "—") / \(arena.elo_max.map { String(Int(round($0))) } ?? "—")"
                )
            }
        }
        .padding(14)
        .higContentCard(cornerRadius: 12)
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
            Text("Активность за 14 дней")
                .font(.headline)

            Chart(points) { p in
                BarMark(
                    x: .value("День", p.day),
                    y: .value("Действий", p.count)
                )
                .foregroundStyle(by: .value("Тип", p.series))
                .cornerRadius(2)
            }
            .chartForegroundStyleScale([
                "Бои": Color.green.opacity(0.85),
                "X/Y": Color.blue.opacity(0.85),
                "Лента": Color.orange.opacity(0.85),
            ])
            .chartLegend(.hidden)
            .chartXAxis {
                AxisMarks(values: .automatic) { _ in
                    AxisValueLabel()
                        .font(.caption2.monospacedDigit())
                }
            }
            .chartYAxis {
                AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) {
                    AxisGridLine(stroke: StrokeStyle(lineWidth: 0.5))
                        .foregroundStyle(.secondary.opacity(0.2))
                    AxisValueLabel()
                        .font(.caption2.monospacedDigit())
                }
            }
            .frame(height: 150)

            HStack(spacing: 12) {
                legendDot(.green, "Бои \(totalArena.formatted())")
                if hasXY { legendDot(.blue, "X/Y \(totalRatings.formatted())") }
                legendDot(.orange, "Лента \(totalReviews.formatted())")
            }
            .font(.caption2.monospacedDigit())
            .foregroundStyle(.secondary)
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(14)
        .higContentCard(cornerRadius: 12)
    }

    // MARK: - Coverage by Rating & Source

    private func breakdownCard(_ arena: DashboardDTO.ArenaOverview) -> some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Покрытие по рейтингам")
                .font(.headline)

            VStack(spacing: 7) {
                ForEach(arena.by_rating) { row in
                    HStack(spacing: 8) {
                        Circle()
                            .fill(HIGScoreColor.forRating(row.rating))
                            .frame(width: 7, height: 7)
                        Text(row.rating)
                            .font(.caption.weight(.medium))
                            .frame(width: isCompact ? 74 : 82, alignment: .leading)
                            .lineLimit(1)
                        GeometryReader { geo in
                            ZStack(alignment: .leading) {
                                Capsule().fill(.primary.opacity(0.08))
                                Capsule().fill(HIGScoreColor.forRating(row.rating).opacity(0.8))
                                    .frame(width: max(row.compared > 0 ? 3 : 0, geo.size.width * min(1, row.pct / 100.0)))
                            }
                        }
                        .frame(height: 6)
                        Text("\(row.compared.formatted())/\(row.total.formatted())")
                            .font(.caption2.monospacedDigit())
                            .foregroundStyle(.secondary)
                            .frame(width: isCompact ? 68 : 78, alignment: .trailing)
                            .lineLimit(1)
                        Text(String(format: "%.0f%%", row.pct))
                            .font(.caption2.weight(.semibold).monospacedDigit())
                            .frame(width: 34, alignment: .trailing)
                    }
                }
            }

            Divider()

            ScrollView(.horizontal) {
                HStack(spacing: 6) {
                    MetricPill("import \(arena.by_label.import.formatted())", tint: .green)
                    MetricPill("no_import \(arena.by_label.no_import.formatted())", tint: .red)
                    MetricPill("без метки \(arena.by_label.unlabelled.formatted())")
                }
            }
            .scrollIndicators(.hidden)
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(14)
        .higContentCard(cornerRadius: 12)
    }

    // MARK: - Models & Quality

    private func modelsCard(_ dash: DashboardDTO) -> some View {
        let imp = dash.models.import_model

        return VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text(dash.hasRank || !dash.hasXY ? "Модель Rank / Import" : "Модели и качество")
                    .font(.headline)
                Spacer()
                Button("Модели") {
                    HIGHaptics.selection()
                    appState.openDashboardAction("training")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(Color.accentColor)
                .font(.caption.weight(.semibold))
            }

            VStack(alignment: .leading, spacing: 6) {
                HStack(spacing: 6) {
                    Text("Import")
                        .font(.subheadline.weight(.semibold))
                    if imp.candidate_ready {
                        MetricPill("Кандидат", tint: .orange)
                    }
                    Spacer()
                    if let rev = imp.revision {
                        Text(String(rev.prefix(8)))
                            .font(.caption2.monospaced())
                            .foregroundStyle(.secondary)
                    }
                }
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
                        .font(.caption)
                        .foregroundStyle(.secondary)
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
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(14)
        .higContentCard(cornerRadius: 12)
    }

    private func xyModelSummary(_ xy: DashboardDTO.XYModelOverview, axes: Axes) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Text("Голова X/Y")
                    .font(.subheadline.weight(.semibold))
                if xy.candidate_ready {
                    MetricPill("Кандидат", tint: .orange)
                }
                Spacer()
                if let enc = xy.encoder_name {
                    Text("\(enc) · \(xy.image_size ?? 0)px")
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.secondary)
                }
            }
            if xy.loaded {
                kvRow("OOF MAE (\(axes.x) / \(axes.y))", "\(Self.fmt(xy.oof_mae_x, 3)) / \(Self.fmt(xy.oof_mae_y, 3))")
                kvRow("Train MAE (\(axes.x) / \(axes.y))", "\(Self.fmt(xy.train_mae_x, 3)) / \(Self.fmt(xy.train_mae_y, 3))")
            } else {
                Text("Голова X/Y не загружена")
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
        }
    }

    // MARK: - Annotations & Audit

    private func annotationsCard(_ ann: DashboardDTO.AnnotationsOverview, axes: Axes) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Разметка X/Y и калибровка")
                    .font(.headline)
                Spacer()
                Button("Разметка") {
                    HIGHaptics.selection()
                    appState.openDashboardAction("annotation")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(Color.accentColor)
                .font(.caption.weight(.semibold))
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
            Spacer(minLength: 0)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
        .padding(14)
        .higContentCard(cornerRadius: 12)
    }

    // MARK: - Services & Review Queue

    private func servicesCard(_ srv: DashboardDTO.ServicesOverview, review: DashboardDTO.ReviewOverview) -> some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Сервисы и очередь Ленты")
                    .font(.headline)
                Spacer()
                Button("Лента") {
                    HIGHaptics.selection()
                    appState.openDashboardAction("import-review")
                }
                .buttonStyle(.borderless)
                .foregroundStyle(Color.accentColor)
                .font(.caption.weight(.semibold))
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
        .padding(14)
        .higContentCard(cornerRadius: 12)
    }

    // MARK: - Helpers

    private func legendDot(_ color: Color, _ text: String) -> some View {
        HStack(spacing: 5) {
            Circle().fill(color).frame(width: 7, height: 7)
            Text(text)
        }
    }

    private func miniStat(_ label: String, _ value: String) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(label)
                .font(.caption2)
                .foregroundStyle(.secondary)
                .lineLimit(1)
            Text(value)
                .font(.caption.weight(.semibold).monospacedDigit())
                .lineLimit(1)
                .minimumScaleFactor(0.8)
        }
    }

    private func kvRow(_ key: String, _ value: String, tint: Color = .primary) -> some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(key)
                .font(.caption)
                .foregroundStyle(.secondary)
            Spacer(minLength: 8)
            Text(value)
                .font(.caption.weight(.medium).monospacedDigit())
                .foregroundStyle(tint)
                .multilineTextAlignment(.trailing)
        }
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
        HStack(spacing: 10) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
            Text(message)
                .font(.callout)
                .frame(maxWidth: .infinity, alignment: .leading)
            Button("Повторить", action: retry)
                .buttonStyle(.bordered)
            if let dismiss {
                Button("Скрыть предупреждение", systemImage: "xmark", action: dismiss)
                    .labelStyle(.iconOnly)
                    .buttonStyle(.borderless)
            }
        }
        .controlSize(.small)
        .padding(10)
        .background(.orange.opacity(0.09), in: RoundedRectangle(cornerRadius: 10))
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
        VStack(alignment: .leading, spacing: 10) {
            Text("Состояние сервера, SLA и резервные копии")
                .font(.headline)
            ForEach(health.alerts, id: \.key) { alert in
                let color = tint(alert.severity)
                HStack(alignment: .top, spacing: 8) {
                    Image(systemName: "exclamationmark.triangle.fill")
                        .foregroundStyle(color)
                    VStack(alignment: .leading, spacing: 2) {
                        Text(alert.title).font(.subheadline.weight(.semibold))
                        Text(alert.detail).font(.caption).foregroundStyle(.secondary)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(10)
                .background(color.opacity(0.09), in: RoundedRectangle(cornerRadius: 9))
            }
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 8) { statusPills }
                VStack(alignment: .leading, spacing: 6) { statusPills }
            }
            LazyVGrid(columns: [GridItem(.adaptive(minimum: 102), alignment: .leading)], spacing: 8) {
                ForEach(Self.serviceNames, id: \.0) { key, name in
                    if let service = health.services[key] {
                        serviceLabel(name, service)
                    }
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
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(14)
        .higContentCard(cornerRadius: 12)
    }

    private var summaryLabel: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 10) { slaSummary }
            VStack(alignment: .leading, spacing: 4) { slaSummary }
        }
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

    @ViewBuilder
    private var statusPills: some View {
        let status = switch health.status {
        case "ok": "Норма"
        case "critical": "Сбой"
        default: "Внимание"
        }
        HStack(spacing: 6) {
            MetricPill(status, tint: tint(health.status))
            Label(uptime, systemImage: "clock")
                .font(.caption.monospacedDigit())
                .foregroundStyle(.secondary)
                .accessibilityLabel("Время работы \(uptime)")
        }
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

    private var uptime: String {
        let minutes = health.uptime_seconds / 60
        if minutes >= 1440 { return "\(minutes / 1440) д \(minutes / 60 % 24) ч" }
        if minutes >= 60 { return "\(minutes / 60) ч \(minutes % 60) мин" }
        return minutes > 0 ? "\(minutes) мин" : "\(health.uptime_seconds) с"
    }

    private func serviceLabel(_ name: String, _ service: ServerHealth.Service) -> some View {
        let skipped = service.detail == "not configured"
        let latency = milliseconds(service.latency_ms)
        let subtitle = skipped ? "Не настроен" : service.ok ? latency : "Сбой · \(latency)"
        return HStack(alignment: .firstTextBaseline, spacing: 5) {
            Image(systemName: "circle.fill")
                .font(.system(size: 7))
                .foregroundStyle(skipped ? Color.secondary : service.ok ? .green : .red)
            VStack(alignment: .leading, spacing: 2) {
                Text(name).font(.caption.weight(.medium))
                Text(subtitle).font(.caption2.monospacedDigit()).foregroundStyle(.secondary)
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
            .font(.caption.weight(.semibold).monospacedDigit())
            .foregroundStyle(sla.status == "ok" ? Color.primary : tint(sla.status))
        Text("Превышений \(sla.breaches) · 5xx \(sla.errors_5xx)")
            .font(.caption.monospacedDigit())
            .foregroundStyle(.secondary)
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
                    Text("Медленных запросов нет").foregroundStyle(.secondary)
                } else {
                    Text("Последние медленные запросы").fontWeight(.semibold)
                    ForEach(snapshot.slow_requests.prefix(5)) { request in
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Text(DashboardView.formatTimestamp(request.timestamp))
                                .foregroundStyle(.secondary)
                            Text(request.route)
                                .lineLimit(2)
                                .truncationMode(.middle)
                            Spacer(minLength: 0)
                            Text("\(request.status) · \(milliseconds(request.duration_ms))")
                                .fixedSize()
                                .foregroundStyle(request.status >= 500 ? Color.red : .secondary)
                        }
                    }
                }
            }
            .font(.caption.monospacedDigit())
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.top, 8)
        } else if detailsError == nil {
            ProgressView().controlSize(.small)
        }
        Button("Сбросить SLA", role: .destructive) { confirmingReset = true }
            .buttonStyle(.bordered)
            .controlSize(.small)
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
            .foregroundStyle(.secondary)
            ForEach(snapshot.classes.keys.sorted(), id: \.self) { name in
                if let metrics = snapshot.classes[name] {
                    GridRow {
                        Text(name)
                        Text(metrics.count > 0 ? durationNumber(metrics.p95_ms) : "—")
                            .foregroundStyle(metrics.count > 0 ? tint(metrics.status) : Color.secondary)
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
