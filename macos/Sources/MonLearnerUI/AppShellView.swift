#if os(macOS)
import AppKit
#elseif os(iOS)
import UIKit
#endif
import MonLearnerCore
import SwiftUI

public struct AppShellView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ViewState private var columnVisibility: NavigationSplitViewVisibility = .all

    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @ViewState private var showingSettings = false
    #endif

    public init() {}

    public var body: some View {
        Group {
            #if os(macOS)
            splitView
            #elseif os(iOS)
            if horizontalSizeClass == .compact {
                compactView
            } else {
                splitView
            }
            #endif
        }
        #if os(iOS)
        .onChange(of: horizontalSizeClass) {
            if horizontalSizeClass != .compact { appState.showingMoreRoot = false }
        }
        .sheet(isPresented: $showingSettings) {
            NavigationStack {
                SettingsView()
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Закрыть") { showingSettings = false }
                        }
                    }
            }
        }
        #endif
        .task {
            await appState.bootstrap()
        }
        .task(id: scenePhase) {
            guard scenePhase == .active else { return }
            while !Task.isCancelled {
                await appState.refreshSfwIfConnected()
                do { try await Task.sleep(for: .seconds(15)) } catch { return }
            }
        }
    }

    private var splitView: some View {
        @Bindable var state = appState

        return NavigationSplitView(columnVisibility: $columnVisibility) {
            sidebar
        } detail: {
            detailContent
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(HIGColor.windowBackground)
                .navigationTitle(appState.selectedWorkspace.title)
                .overlay(alignment: .top) { toastOverlay }
                .inspector(isPresented: inspectorPresented) {
                    ImageInspectorView()
                        .inspectorColumnWidth(min: 300, ideal: 340, max: 440)
                }
                .toolbar {
                    ToolbarItemGroup(placement: .automatic) {
                        if appState.selectedWorkspace == .arena {
                            Picker("Раздел Арены", selection: $state.arenaTab) {
                                ForEach(ArenaSubTab.allCases) { tab in
                                    Label(tab.title, systemImage: tab.symbol).tag(tab)
                                }
                            }
                            .pickerStyle(.segmented)
                        } else if appState.selectedWorkspace.sections(hasXY: appState.hasXY).count > 1 {
                            sectionPicker(appState.selectedWorkspace)
                        }
                    }
                    ToolbarItemGroup(placement: .primaryAction) {
                        sfwButton

                        Button {
                            withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
                                appState.showInspector.toggle()
                            }
                        } label: {
                            Label("Инспектор", systemImage: "sidebar.trailing")
                        }
                        .disabled(appState.suppressInspector)
                        #if os(macOS)
                        .help("Показать или скрыть инспектор (⌥⌘I)")
                        #endif
                    }
                    #if os(iOS)
                    ToolbarItem(placement: .primaryAction) { settingsButton }
                    #endif
                }
        }
        .navigationSplitViewStyle(.balanced)
    }

    // A cached iOS tab must never bind its picker to a different workspace's section.
    private func section(in workspace: AppWorkspace) -> AppSection {
        appState.selectedWorkspace == workspace
            ? appState.selectedSection
            : workspace.rememberedSection(hasXY: appState.hasXY)
    }

    private func sectionPicker(_ workspace: AppWorkspace) -> some View {
        let sections = workspace.sections(hasXY: appState.hasXY)
        let selection = Binding<AppSection?>(
            get: {
                let current = section(in: workspace)
                return sections.contains(current) ? current : nil
            },
            set: { section in
                guard let section, !appState.showingMoreRoot, appState.selectedWorkspace == workspace,
                      sections.contains(section) else { return }
                appState.selectedSection = section
            }
        )
        return Picker(workspace.title, selection: selection) {
            ForEach(sections) { section in
                Text(section.subTabTitle)
                    .accessibilityLabel(section.title)
                    .help(section.title)
                    .tag(Optional(section))
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
    }

    private var toastOverlay: some View {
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

    private var sfwButton: some View {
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
    }

    #if os(iOS)
    private var settingsButton: some View {
        Button("Настройки", systemImage: "gearshape") {
            showingSettings = true
        }
    }

    private enum CompactTab: Hashable {
        case main(AppWorkspace)
        case more
    }

    private static let moreWorkspaces: [AppWorkspace] = [.audit, .models]

    // Keep the path stable while switching sub-tabs or following a section deep link.
    private var compactSelection: Binding<CompactTab> {
        Binding {
            let workspace = appState.selectedWorkspace
            if appState.showingMoreRoot || Self.moreWorkspaces.contains(workspace) { return .more }
            return .main(workspace)
        } set: { tab in
            switch tab {
            case .main(let workspace):
                appState.selectWorkspace(workspace)
            case .more:
                appState.showingMoreRoot = true
            }
        }
    }

    private var morePath: Binding<[AppWorkspace]> {
        Binding {
            let workspace = appState.selectedWorkspace
            return !appState.showingMoreRoot && Self.moreWorkspaces.contains(workspace) ? [workspace] : []
        } set: { path in
            if let workspace = path.last {
                appState.selectWorkspace(workspace)
            } else if Self.moreWorkspaces.contains(appState.selectedWorkspace) {
                appState.showingMoreRoot = true
            }
        }
    }

    @ViewBuilder
    private var compactView: some View {
        if case .connected = appState.serverStatus {
            compactTabs
                .overlay(alignment: .top) { toastOverlay }
                .sheet(isPresented: inspectorPresented) {
                    ImageInspectorView(isSheet: true) {
                        appState.showInspector = false
                    }
                    .presentationDetents([.medium, .large])
                    .presentationDragIndicator(.visible)
                }
        } else {
            detailContent
                .overlay(alignment: .top) { toastOverlay }
        }
    }

    private var compactTabs: some View {
        @Bindable var state = appState
        let hideBarInLandscape = verticalSizeClass == .compact
        return TabView(selection: compactSelection) {
            Tab("Обзор", systemImage: "chart.bar.xaxis.ascending", value: CompactTab.main(.dashboard)) {
                compactScreen(.dashboard, hideBarInLandscape: false)
            }
            Tab("Арена", systemImage: "trophy", value: CompactTab.main(.arena)) {
                NavigationStack {
                    sectionView(.arena)
                        .navigationBarTitleDisplayMode(.inline)
                        .toolbar(hideBarInLandscape ? .hidden : .visible, for: .tabBar)
                        .toolbar {
                            if hideBarInLandscape { workspaceSwitcher }
                            ToolbarItem(placement: .principal) {
                                Picker("Раздел Арены", selection: $state.arenaTab) {
                                    ForEach(ArenaSubTab.allCases) { tab in
                                        Text(tab.title).tag(tab)
                                    }
                                }
                                .pickerStyle(.segmented)
                            }
                        }
                }
            }
            Tab("Лента", systemImage: "checklist", value: CompactTab.main(.inbox)) {
                compactScreen(.inbox, hideBarInLandscape: hideBarInLandscape)
            }
            Tab("Коллекция", systemImage: "square.grid.2x2", value: CompactTab.main(.collection)) {
                compactScreen(.collection, hideBarInLandscape: hideBarInLandscape)
            }
            Tab("Ещё", systemImage: "ellipsis.circle", value: CompactTab.more) {
                moreNavigation
            }
        }
    }

    private func compactScreen(_ workspace: AppWorkspace, hideBarInLandscape: Bool) -> some View {
        NavigationStack {
            compactDetail(workspace)
                .toolbar(hideBarInLandscape ? .hidden : .visible, for: .tabBar)
                .toolbar {
                    if hideBarInLandscape { workspaceSwitcher }
                    ToolbarItem(placement: .primaryAction) { sfwButton }
                }
        }
    }

    private var workspaceSwitcher: some ToolbarContent {
        ToolbarItem(placement: .topBarLeading) {
            Menu("Перейти в раздел", systemImage: "square.grid.2x2") {
                ForEach(AppWorkspace.allCases) { workspace in
                    Button(workspace.title, systemImage: workspace.symbol) {
                        appState.selectWorkspace(workspace)
                    }
                }
                Divider()
                settingsButton
            }
        }
    }

    private func compactDetail(_ workspace: AppWorkspace) -> some View {
        VStack(spacing: 0) {
            if workspace.sections(hasXY: appState.hasXY).count > 1 {
                sectionPicker(workspace)
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
            }
            sectionView(section(in: workspace))
                .frame(maxWidth: .infinity, maxHeight: .infinity)
        }
        .navigationTitle(workspace.title)
        .navigationBarTitleDisplayMode(.inline)
    }

    private var moreNavigation: some View {
        NavigationStack(path: morePath) {
            List {
                ForEach(Self.moreWorkspaces) { workspace in
                    NavigationLink(value: workspace) {
                        Label(workspace.title, systemImage: workspace.symbol)
                    }
                }
                Section {
                    settingsButton
                }
            }
            .navigationTitle("Ещё")
            .toolbar { ToolbarItem(placement: .primaryAction) { sfwButton } }
            .navigationDestination(for: AppWorkspace.self) { workspace in
                compactDetail(workspace)
            }
        }
    }
    #endif

    private var inspectorPresented: Binding<Bool> {
        Binding(
            get: {
                #if os(iOS)
                if horizontalSizeClass == .compact && appState.inspectedImage == nil { return false }
                #endif
                return !appState.suppressInspector && appState.showInspector
            },
            set: { presented in
                if !appState.suppressInspector { appState.showInspector = presented }
            }
        )
    }

    private var sidebar: some View {
        let selection = Binding<AppWorkspace?>(
            get: { appState.selectedWorkspace },
            set: { if let workspace = $0 { appState.selectWorkspace(workspace) } }
        )

        return List(selection: selection) {
            Section("Работа") {
                ForEach(AppWorkspace.primaryWorkspaces) { workspace in
                    Label(workspace.title, systemImage: workspace.symbol).tag(workspace)
                }
            }
            Section("Исследование") {
                ForEach(AppWorkspace.exploreWorkspaces) { workspace in
                    Label(workspace.title, systemImage: workspace.symbol).tag(workspace)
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
                    case .failed, .authorizationFailed, .disconnected:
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
                                Text(appState.config?.hasRank == true ? "Rank / Import" :
                                    (active.mode == "regression" ? "Регрессор [−10…+10]" : "Классификатор"))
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
        case .authorizationFailed(let status):
            ContentUnavailableView {
                Label("Ошибка авторизации", systemImage: "lock")
            } description: {
                Text("Сервер отклонил запрос (HTTP \(status)). Проверьте API-токен в настройках.")
            } actions: {
                #if os(macOS)
                SettingsLink { Text("Открыть настройки") }
                #elseif os(iOS)
                Button("Открыть настройки") { showingSettings = true }
                #endif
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
                #if os(macOS)
                Text("Проверьте, запущен ли сервер на \(appState.serverURLString), или включите автозапуск в настройках.")
                #elseif os(iOS)
                Text("Проверьте адрес \(appState.serverURLString), API-токен и доступность Mac по сети.")
                #endif
            } actions: {
                Button("Подключиться") {
                    Task { await appState.reconnect() }
                }
                .buttonStyle(.borderedProminent)
                #if os(macOS)
                SettingsLink { Text("Открыть настройки") }
                #elseif os(iOS)
                Button("Открыть настройки") { showingSettings = true }
                #endif
            }
        case .connected:
            sectionView(appState.selectedSection)
        }
    }

    @ViewBuilder
    private func sectionView(_ section: AppSection) -> some View {
        switch section {
        case .dashboard:
            DashboardView()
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
        case .urlFeed:
            UrlFeedView()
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
        case .disconnected, .failed, .authorizationFailed: return .red
        }
    }

    private var connectionLabel: String {
        switch appState.serverStatus {
        case .connected(let managed):
            return managed ? "Локальный сервер" : "Подключено"
        case .starting:
            #if os(macOS)
            return "Запуск сервера…"
            #elseif os(iOS)
            return "Подключение…"
            #endif
        case .disconnected:
            return "Отключено"
        case .authorizationFailed:
            return "Ошибка авторизации"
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
