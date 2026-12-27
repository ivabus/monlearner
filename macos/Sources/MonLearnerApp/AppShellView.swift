import AppKit
import MonLearnerCore
import SwiftUI

public struct AppShellView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ViewState private var columnVisibility: NavigationSplitViewVisibility = .all

    public init() {}

    public var body: some View {
        @Bindable var state = appState

        NavigationSplitView(columnVisibility: $columnVisibility) {
            sidebar
        } detail: {
            detailContent
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(Color(nsColor: .windowBackgroundColor))
                .navigationTitle(appState.selectedSection.title)
                .overlay(alignment: .top) {
                    ZStack {
                        if let toast = appState.toast {
                            ToastBanner(toast: toast)
                                .id(toast.id)
                                .transition(reduceMotion ? .identity : .move(edge: .top).combined(with: .opacity))
                        }
                    }
                    .padding(.top, 12)
                    .allowsHitTesting(false)
                    .animation(reduceMotion ? nil : HIGMotion.snappy, value: appState.toast?.id)
                }
                .inspector(isPresented: inspectorPresented) {
                    ImageInspectorView()
                        .inspectorColumnWidth(min: 280, ideal: 320, max: 420)
                }
                .toolbar {
                    ToolbarItemGroup(placement: .automatic) {
                        if appState.selectedSection == .arena {
                            Picker("Раздел Арены", selection: $state.arenaTab) {
                                ForEach(ArenaSubTab.allCases) { tab in
                                    Label(tab.title, systemImage: tab.symbol).tag(tab)
                                }
                            }
                            .pickerStyle(.segmented)
                        }
                    }
                    ToolbarItemGroup(placement: .primaryAction) {
                        Button {
                            Task { await appState.toggleSfw() }
                        } label: {
                            Label(
                                appState.sfw ? "SFW вкл" : "SFW",
                                systemImage: appState.sfw ? "shield.checkered" : "shield"
                            )
                            .symbolEffect(.bounce, value: reduceMotion ? false : appState.sfw)
                        }
                        .tint(appState.sfw ? .green : nil)
                        .disabled(appState.isTogglingSfw)
                        .help("Глобальный режим SFW: только rating:general")

                        Button {
                            withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
                                appState.showInspector.toggle()
                            }
                        } label: {
                            Label("Инспектор", systemImage: "sidebar.trailing")
                        }
                        .disabled(appState.suppressInspector)
                        .help("Показать или скрыть инспектор (⌥⌘I)")
                    }
                }
        }
        .navigationSplitViewStyle(.balanced)
        .task {
            await appState.bootstrap()
        }
        .onReceive(NotificationCenter.default.publisher(for: NSApplication.didBecomeActiveNotification)) { _ in
            Task { await appState.refreshSfwIfConnected() }
        }
    }

    private var inspectorPresented: Binding<Bool> {
        Binding(
            get: { !appState.suppressInspector && appState.showInspector },
            set: { presented in
                if !appState.suppressInspector { appState.showInspector = presented }
            }
        )
    }

    private var sidebar: some View {
        @Bindable var state = appState

        return List(selection: $state.selectedSection) {
            Section("Основное") {
                ForEach(AppSection.primarySections) { section in
                    Label(section.title, systemImage: section.symbol)
                        .tag(section)
                }
            }
            Section("Анализ и модели") {
                ForEach(AppSection.analysisSections) { section in
                    Label(section.title, systemImage: section.symbol)
                        .tag(section)
                }
            }
        }
        .listStyle(.sidebar)
        .navigationSplitViewColumnWidth(min: 190, ideal: 224, max: 270)
        .safeAreaInset(edge: .bottom) {
            VStack(alignment: .leading, spacing: 8) {
                Divider()
                HStack(spacing: 8) {
                    Circle()
                        .fill(connectionColor)
                        .frame(width: 8, height: 8)
                    Text(connectionLabel)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .lineLimit(1)
                    Spacer()
                    switch appState.serverStatus {
                    case .failed, .disconnected:
                        Button {
                            Task { await appState.reconnect() }
                        } label: {
                            Image(systemName: "arrow.clockwise")
                        }
                        .buttonStyle(.borderless)
                        .controlSize(.small)
                        .accessibilityLabel("Повторить подключение")
                        .help("Повторить подключение")
                    case .starting, .connected:
                        EmptyView()
                    }
                }

                if let active = appState.config?.active_import {
                    Button {
                        appState.selectedSection = .training
                    } label: {
                        VStack(alignment: .leading, spacing: 2) {
                            HStack(spacing: 5) {
                                Image(systemName: "sparkles")
                                    .font(.caption2)
                                    .foregroundStyle(.tint)
                                Text(active.mode == "regression" ? "Регрессор [−10…+10]" : "Классификатор")
                                    .font(.caption.weight(.semibold))
                                    .lineLimit(1)
                            }
                            Text(String(active.revision.prefix(8)))
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                        }
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .padding(8)
                        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
                    }
                    .buttonStyle(.plain)
                }
            }
            .padding(.horizontal, 12)
            .padding(.bottom, 10)
        }
    }

    @ViewBuilder
    private var detailContent: some View {
        switch appState.serverStatus {
        case .starting:
            VStack(spacing: 12) {
                ProgressView()
                Text("Подключаюсь к серверу MonLearner…")
                    .foregroundStyle(.secondary)
            }
        case .failed(let message):
            HIGEmptyState(
                "Сервер недоступен",
                symbol: "bolt.slash",
                message: message,
                actionTitle: "Повторить подключение"
            ) {
                Task { await appState.reconnect() }
            }
        case .disconnected:
            ContentUnavailableView {
                Label("Нет подключения к серверу", systemImage: "network.slash")
            } description: {
                Text("Проверьте, запущен ли сервер на \(appState.serverURLString), или включите автозапуск в настройках.")
            } actions: {
                Button("Подключиться") {
                    Task { await appState.reconnect() }
                }
                .buttonStyle(.borderedProminent)
                SettingsLink { Text("Открыть настройки") }
            }
        case .connected:
            sectionView
        }
    }

    @ViewBuilder
    private var sectionView: some View {
        switch appState.selectedSection {
        case .arena:
            switch appState.arenaTab {
            case .battle:
                ArenaBattleView()
            case .leaderboard:
                ArenaLeaderboardView()
            case .chains:
                ArenaChainsView()
            case .variants:
                ArenaVariantsView()
            }
        case .importReview:
            ImportReviewView()
        case .viewer:
            ViewerView()
        case .annotation:
            AnnotationView()
        case .map:
            MapConceptsView()
        case .axisView:
            AxisView()
        case .similar:
            SimilarView()
        case .outliers:
            OutliersView()
        case .importOutliers:
            ImportOutliersView()
        case .inference:
            InferenceView()
        case .training:
            TrainingView()
        }
    }

    private var connectionColor: Color {
        switch appState.serverStatus {
        case .connected: return .green
        case .starting: return .orange
        case .disconnected, .failed: return .red
        }
    }

    private var connectionLabel: String {
        switch appState.serverStatus {
        case .connected(let managed):
            return managed ? "Локальный сервер" : "Подключено"
        case .starting:
            return "Запуск сервера…"
        case .disconnected:
            return "Отключено"
        case .failed:
            return "Ошибка подключения"
        }
    }
}

private struct ToastBanner: View {
    let toast: ToastMessage

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: toast.symbol)
                .foregroundStyle(toast.isError ? Color.red : Color.green)
            Text(toast.text)
                .font(.callout.weight(.medium))
                .lineLimit(2)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .floatingGlassChrome(in: Capsule())
    }
}

private struct ImageInspectorView: View {
    @Environment(AppState.self) private var appState

    var body: some View {
        if let item = appState.inspectedImage {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    RemoteImageView(path: item.previewURL, maxPixelSize: 512, contentMode: .fit)
                        .frame(maxWidth: .infinity)
                        .frame(height: 210)
                        .clipShape(RoundedRectangle(cornerRadius: 10, style: .continuous))
                        .background(.quaternary.opacity(0.45), in: RoundedRectangle(cornerRadius: 10))

                    HStack {
                        Text("#\(item.imageID)")
                            .font(.headline.monospacedDigit())
                        Spacer()
                        if let rating = item.rating {
                            MetricPill(rating, tint: HIGScoreColor.forRating(rating), monospaced: false)
                        }
                        if let page = item.pageURL {
                            Button {
                                appState.openExternalURL(page)
                            } label: {
                                Image(systemName: "arrow.up.right.square")
                            }
                            .buttonStyle(.borderless)
                            .help("Открыть в Monbooru")
                        }
                    }

                    Text(item.md5)
                        .font(.caption2.monospaced())
                        .foregroundStyle(.secondary)
                        .textSelection(.enabled)

                    LazyVGrid(columns: [GridItem(.flexible()), GridItem(.flexible())], spacing: 8) {
                        if let elo = item.elo {
                            statCell("Elo", String(format: "%.0f", elo))
                        }
                        if let score = item.score {
                            statCell("Арена", String(format: "%+.2f", score), tint: HIGScoreColor.forScore(score))
                        }
                        if let ms = item.modelScore ?? appState.explainResult?.import_score {
                            statCell("Модель", String(format: "%+.2f", ms), tint: HIGScoreColor.forScore(ms))
                        }
                        if let m = item.matches {
                            statCell("Боёв", "\(m)")
                        }
                    }

                    Divider()

                    VStack(alignment: .leading, spacing: 8) {
                        HStack {
                            Text("Объяснение и соседи")
                                .font(.subheadline.weight(.semibold))
                            Spacer()
                            if appState.isLoadingExplain {
                                ProgressView().controlSize(.small)
                            }
                        }

                        if let err = appState.explainError {
                            Text(err)
                                .font(.caption)
                                .foregroundStyle(.secondary)
                            Button("Повторить") {
                                appState.loadExplain(for: item.md5)
                            }
                            .controlSize(.small)
                        } else if let explain = appState.explainResult {
                            if let artists = explain.artist_stats, !artists.isEmpty {
                                ForEach(artists.prefix(4)) { artist in
                                    HStack {
                                        Text(artist.artist)
                                            .font(.caption.weight(.medium))
                                            .lineLimit(1)
                                        Spacer()
                                        Text("\(artist.imported)+ / \(artist.rejected)− (\(Int(round(artist.rate * 100)))%)")
                                            .font(.caption2.monospacedDigit())
                                            .foregroundStyle(.secondary)
                                    }
                                }
                            }
                            if !explain.neighbors.isEmpty {
                                LazyVGrid(columns: [GridItem(.adaptive(minimum: 74), spacing: 6)], spacing: 6) {
                                    ForEach(explain.neighbors.prefix(9)) { neighbor in
                                        neighborButton(neighbor)
                                    }
                                }
                            } else if let problem = explain.problem {
                                Text(problem).font(.caption).foregroundStyle(.secondary)
                            }
                        }
                    }
                }
                .padding()
            }
        } else {
            HIGEmptyState(
                "Ничего не выбрано",
                symbol: "sidebar.trailing",
                message: "Выберите изображение в любом разделе, чтобы посмотреть его метрики, соседей и статистику художника."
            )
        }
    }

    private func neighborButton(_ neighbor: ExplainNeighborDTO) -> some View {
        let percent = Int(round(neighbor.similarity * 100))
        let decision = neighbor.label.map { $0 == 1 ? "Принято" : "Отклонено" } ?? "Без оценки"
        return Button {
            appState.openExternalURL(neighbor.page)
        } label: {
            VStack(spacing: 3) {
                if let preview = neighbor.preview_url {
                    RemoteImageView(path: preview, maxPixelSize: 180, contentMode: .fill)
                        .frame(height: 64)
                        .clipShape(RoundedRectangle(cornerRadius: 6, style: .continuous))
                }
                HStack(spacing: 3) {
                    Text("\(percent)%")
                        .font(.caption2.monospacedDigit())
                    if let label = neighbor.label {
                        Image(systemName: label == 1 ? "checkmark.circle.fill" : "minus.circle.fill")
                            .font(.caption)
                            .foregroundStyle(label == 1 ? Color.green : Color.red)
                    }
                }
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .disabled(neighbor.page?.isEmpty != false)
        .accessibilityLabel("Похожее изображение, сходство \(percent) %. \(decision)")
        .help("Открыть в Monbooru")
    }

    private func statCell(_ title: String, _ value: String, tint: Color = .primary) -> some View {
        VStack(alignment: .leading, spacing: 2) {
            Text(title)
                .font(.caption2)
                .foregroundStyle(.secondary)
            Text(value)
                .font(.callout.monospacedDigit().weight(.semibold))
                .foregroundStyle(tint)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
        .padding(8)
        .background(.quaternary.opacity(0.35), in: RoundedRectangle(cornerRadius: 8, style: .continuous))
    }
}
