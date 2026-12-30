#if os(macOS)
import AppKit
#elseif os(iOS)
import UIKit
#endif
import MonLearnerCore
import SwiftUI

extension FocusedValues {
    @Entry var viewerSearchActive: Bool?
}

public struct AppShellView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.scenePhase) private var scenePhase
    @Environment(\.colorScheme) private var colorScheme
    #if os(macOS)
    @Environment(\.appearsActive) private var appearsActive
    @ViewState private var compactWindow = false
    nonisolated private static let minimumWidth: CGFloat = 672
    nonisolated private static let inspectorWidth: CGFloat = 288
    nonisolated private static let splitWidth = minimumWidth + inspectorWidth
    #endif
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ViewState private var columnVisibility: NavigationSplitViewVisibility = .all
    @ViewState private var narrowSplit = false
    @FocusState private var sidebarFocused: Bool

    #if os(iOS)
    @Environment(\.horizontalSizeClass) private var horizontalSizeClass
    @Environment(\.verticalSizeClass) private var verticalSizeClass
    @Environment(\.dynamicTypeSize) private var textSize
    @FocusedValue(\.viewerSearchActive) private var viewerSearchActive
    @ViewState private var showingSettings = false
    #endif

    public init() {}

    public var body: some View {
        Group {
            #if os(macOS)
            splitView
                // Grow a narrow window first. Expanding NSSplitView's inspector
                // during the same resize can fight the window's minimum size.
                .frame(minWidth: !appState.suppressInspector && appState.showInspector
                       ? Self.splitWidth : Self.minimumWidth)
            #elseif os(iOS)
            if horizontalSizeClass == .compact {
                compactView
                    .statusBarHidden(verticalSizeClass == .compact)
            } else {
                splitView
            }
            #endif
        }
        #if os(iOS)
        .onChange(of: horizontalSizeClass) {
            if horizontalSizeClass != .compact {
                appState.showingMoreRoot = false
            }
        }
        .sheet(isPresented: $showingSettings) {
            NavigationStack {
                SettingsView()
                    .toolbar {
                        ToolbarItem(placement: .cancellationAction) {
                            Button("Закрыть", systemImage: "xmark") { showingSettings = false }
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
        NavigationSplitView(columnVisibility: $columnVisibility) {
            sidebar
        } detail: {
            detailContent
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .background(HIGColor.windowBackground)
                .navigationTitle(appState.selectedWorkspace.title)
                #if os(macOS)
                .toolbar(removing: compactWindow && appState.selectedWorkspace != .dashboard ? .title : nil)
                #endif
                .overlay(alignment: .top) {
                    #if os(macOS)
                    if columnVisibility == .detailOnly { toastOverlay }
                    #else
                    toastOverlay
                    #endif
                }
                .inspector(isPresented: inspectorPresented) {
                    ImageInspectorView()
                        #if os(macOS)
                        .inspectorColumnWidth(min: Self.inspectorWidth, ideal: Self.inspectorWidth, max: narrowSplit ? 320 : 440)
                        #else
                        .inspectorColumnWidth(min: 288, ideal: narrowSplit ? 288 : 320, max: narrowSplit ? 320 : 440)
                        #endif
                }
                .toolbar {
                    ToolbarItem(placement: .principal) {
                        if appState.selectedWorkspace == .arena {
                            arenaPicker
                        } else if appState.selectedWorkspace.sections(hasXY: appState.hasXY).count > 1 {
                            sectionPicker(appState.selectedWorkspace)
                        }
                    }
                    ToolbarItemGroup(placement: .primaryAction) {
                        sfwButton
                        inspectorButton
                    }
                    #if os(iOS)
                    ToolbarItem(placement: .primaryAction) { settingsButton }
                    #endif
                }
        }
        .navigationSplitViewStyle(.balanced)
        #if os(macOS)
        .onGeometryChange(for: Bool.self, of: { $0.size.width < Self.splitWidth }) {
            compactWindow = $0
        }
        #endif
        .onGeometryChange(for: Bool.self, of: { $0.size.width < 1_100 }) {
            narrowSplit = $0
        }
    }

    private var inspectorButton: some View {
        let visible = inspectorPresented.wrappedValue
        return Button {
            withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
                appState.showInspector = !visible
            }
        } label: {
            Label(visible ? "Скрыть инспектор" : "Показать инспектор", systemImage: "sidebar.trailing")
        }
        .disabled(appState.suppressInspector)
        .help(visible ? "Скрыть инспектор (⌥⌘I)" : "Показать инспектор (⌥⌘I)")
    }

    private var arenaPicker: some View {
        @Bindable var state = appState
        return Picker("Раздел Арены", selection: $state.arenaTab) {
            ForEach(ArenaSubTab.allCases) { tab in
                Text(tab.title).tag(tab)
            }
        }
        .pickerStyle(.segmented)
        #if os(macOS)
        .controlSize(compactWindow ? .small : .regular)
        #endif
        .labelsHidden()
        .accessibilityIdentifier("arena.sections")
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
                Text(section == .importOutliers && appState.hasXY ? "Выбросы Z" : section.subTabTitle)
                    .accessibilityLabel(section.title)
                    .help(section.title)
                    .tag(Optional(section))
            }
        }
        .pickerStyle(.segmented)
        #if os(macOS)
        .controlSize(compactWindow ? .small : .regular)
        #endif
        .labelsHidden()
        .accessibilityIdentifier("\(workspace.rawValue).sections")
    }

    private var toastOverlay: some View {
        ZStack {
            if let toast = appState.toast {
                ToastBanner(toast: toast)
                    .id(toast.id)
                    .transition(reduceMotion ? .identity : .move(edge: .top).combined(with: .opacity))
            }
        }
        .padding(.top, 8)
        .padding(.horizontal, 12)
        .allowsHitTesting(false)
        .animation(reduceMotion ? nil : HIGMotion.snappy, value: appState.toast?.id)
    }

    private var sfwButton: some View {
        let label = appState.sfw ? "Только SFW, включено" : "Только SFW, выключено"
        let activeColor = colorScheme == .dark ? Color.green : Color.green.mix(with: .black, by: 0.30)
        return Button {
            Task { await appState.toggleSfw() }
        } label: {
            Label(
                label,
                systemImage: appState.sfw ? "checkmark.shield.fill" : "shield"
            )
            .labelStyle(.iconOnly)
            .symbolRenderingMode(.monochrome)
            .foregroundStyle(appState.sfw ? activeColor : Color.primary)
        }
        #if os(iOS)
        .tint(appState.sfw ? activeColor : Color.primary)
        #endif
        .disabled(appState.isTogglingSfw)
        .accessibilityIdentifier("sfw")
        .accessibilityLabel(label)
        .accessibilityAddTraits(appState.sfw ? .isSelected : [])
        .accessibilityHint(appState.sfw ? "Отключит фильтр для всех устройств на этом сервере" :
                              "Включит фильтр для всех устройств на этом сервере")
        .help(appState.sfw ? "Показываются только SFW. Отключить на всех устройствах" :
                  "Показывать только SFW на всех устройствах")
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
        let hideBarInLandscape = verticalSizeClass == .compact
        return TabView(selection: compactSelection) {
            Tab("Обзор", systemImage: "chart.bar.xaxis.ascending", value: CompactTab.main(.dashboard)) {
                compactScreen(.dashboard, hideBarInLandscape: false)
            }
            Tab("Арена", systemImage: "trophy", value: CompactTab.main(.arena)) {
                compactScreen(.arena, hideBarInLandscape: hideBarInLandscape)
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
        // The landscape keyboard can leave just 26 pt under the search field.
        // Keep Search and Cancel visible and make room for a full row of suggestions.
        let editingSearch = workspace == .collection && appState.selectedSection == .viewer && viewerSearchActive == true
        return NavigationStack {
            VStack(spacing: 0) {
                if hideBarInLandscape && !editingSearch {
                    landscapeNavigation(workspace)
                }
                compactDetail(workspace, showSectionPicker: !hideBarInLandscape)
            }
            .toolbar(hideBarInLandscape ? .hidden : .visible, for: .tabBar)
            .toolbar(hideBarInLandscape ? .hidden : .automatic, for: .navigationBar)
            .toolbar {
                if !hideBarInLandscape {
                    ToolbarItem(placement: .primaryAction) { sfwButton }
                }
            }
        }
    }

    // On compact-height phones the navigation bar reserves a row above the
    // picker even with the status bar hidden. Keep the same native controls
    // in the safe area and give the rest of the height to the images.
    private func landscapeNavigation(_ workspace: AppWorkspace) -> some View {
        HStack(spacing: 10) {
            Menu("Перейти в раздел", systemImage: "square.grid.2x2") {
                Picker("Раздел", selection: Binding(
                    get: { appState.selectedWorkspace },
                    set: { appState.selectWorkspace($0) }
                )) {
                    ForEach(AppWorkspace.allCases) { item in
                        Label(item.title, systemImage: item.symbol).tag(item)
                    }
                }
                .pickerStyle(.inline)
                Divider()
                settingsButton
            }
            .labelStyle(.iconOnly)
            .higGlassButton()
            .buttonBorderShape(.circle)
            compactSectionControl(workspace)
                .frame(maxWidth: .infinity, minHeight: 44)
            sfwButton
                .higGlassButton()
                .buttonBorderShape(.circle)
        }
        .controlSize(.large)
        .padding(.vertical, 3)
    }

    @ViewBuilder
    private func compactSectionControl(_ workspace: AppWorkspace) -> some View {
        let sections = workspace.sections(hasXY: appState.hasXY)
        // The back button in More and the four audit choices compete for the same space.
        if textSize.isAccessibilitySize || (workspace == .audit && sections.count > 2) {
            let current = section(in: workspace)
            Menu {
                if workspace == .arena {
                    @Bindable var state = appState
                    Picker("Раздел Арены", selection: $state.arenaTab) {
                        ForEach(ArenaSubTab.allCases) { tab in
                            Label(tab.title, systemImage: tab.symbol).tag(tab)
                        }
                    }
                } else {
                    Picker(workspace.title, selection: Binding(
                        get: { section(in: workspace) },
                        set: { appState.selectedSection = $0 }
                    )) {
                        ForEach(sections) { section in
                            Label(section.title, systemImage: section.symbol).tag(section)
                        }
                    }
                }
            } label: {
                HStack(spacing: 5) {
                    Text(workspace == .arena ? appState.arenaTab.title : current.title)
                        .font(.headline)
                        .lineLimit(1)
                    Image(systemName: "chevron.down")
                        .font(.caption.weight(.semibold))
                }
                .frame(minHeight: 44)
                .contentShape(Rectangle())
            }
            .accessibilityHint("Выбрать раздел")
        } else if workspace == .arena {
            arenaPicker
        } else {
            sectionPicker(workspace)
        }
    }

    private func compactDetail(_ workspace: AppWorkspace, showSectionPicker: Bool = true) -> some View {
        sectionView(section(in: workspace))
            .frame(maxWidth: .infinity, maxHeight: .infinity)
            .navigationTitle(workspace.title)
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                if showSectionPicker, workspace == .arena || workspace.sections(hasXY: appState.hasXY).count > 1 {
                    ToolbarItem(placement: .principal) {
                        compactSectionControl(workspace)
                    }
                }
            }
    }

    @ViewBuilder
    private func moreLabel(_ workspace: AppWorkspace) -> some View {
        // The two outlier filters share a description in the list. Their
        // full names appear in the Audit picker.
        let detail = workspace.sections(hasXY: appState.hasXY)
            .filter { $0 != .outliers }
            .map(\.subTabTitle)
            .joined(separator: " · ")
        let titles = VStack(alignment: .leading, spacing: 3) {
            Text(workspace.title)
            if textSize < .accessibility3 {
                Text(detail)
                    .font(.subheadline)
                    .foregroundStyle(HIGColor.detailText)
            }
        }
        .padding(.vertical, 3)

        if textSize.isAccessibilitySize {
            // Label flows continuation lines underneath its symbol at AX sizes.
            titles
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityHint(textSize >= .accessibility3 ? detail : "")
        } else {
            Label { titles } icon: { Image(systemName: workspace.symbol) }
        }
    }

    private var moreNavigation: some View {
        NavigationStack(path: morePath) {
            List {
                ForEach(Self.moreWorkspaces) { workspace in
                    NavigationLink(value: workspace) {
                        moreLabel(workspace)
                    }
                }
                Section {
                    Button { showingSettings = true } label: {
                        Group {
                            if textSize.isAccessibilitySize {
                                Text("Настройки")
                            } else {
                                Label("Настройки", systemImage: "gearshape")
                            }
                        }
                        .foregroundStyle(HIGColor.link(in: colorScheme))
                    }
                }
            }
            .navigationTitle("Ещё")
            .toolbar { ToolbarItem(placement: .primaryAction) { sfwButton } }
            .navigationDestination(for: AppWorkspace.self) { workspace in
                compactDetail(workspace)
                    // The landscape annotation panel needs the bottom row for
                    // undo, skip and save. Back always returns to the tab list.
                    .toolbar(verticalSizeClass == .compact ? .hidden : .visible, for: .tabBar)
            }
        }
    }
    #endif

    private var inspectorPresented: Binding<Bool> {
        Binding(
            get: {
                #if os(iOS)
                if horizontalSizeClass == .compact && appState.inspectedImage == nil { return false }
                #elseif os(macOS)
                if compactWindow { return false }
                #endif
                return !appState.suppressInspector && appState.showInspector
            },
            set: { presented in
                #if os(macOS)
                guard !compactWindow else { return }
                #endif
                if !appState.suppressInspector { appState.showInspector = presented }
            }
        )
    }

    private func sidebarLabel(_ workspace: AppWorkspace) -> some View {
        #if os(macOS)
        // The highlight becomes gray when focus leaves the list or window.
        let highlighted = appearsActive && sidebarFocused && appState.selectedWorkspace == workspace
        let ink = HIGColor.selectionInk
        return Label {
            Text(workspace.title)
                .foregroundStyle(highlighted ? ink : Color.primary)
        } icon: {
            Image(systemName: workspace.symbol)
                .foregroundStyle(highlighted ? ink : HIGColor.link(in: colorScheme))
        }
        #else
        Label(workspace.title, systemImage: workspace.symbol)
        #endif
    }

    private var sidebar: some View {
        let selection = Binding<AppWorkspace?>(
            get: { appState.selectedWorkspace },
            set: { if let workspace = $0 { appState.selectWorkspace(workspace) } }
        )

        return List(selection: selection) {
            Section {
                ForEach(AppWorkspace.primaryWorkspaces) { workspace in
                    sidebarLabel(workspace).tag(workspace)
                }
            } header: {
                Text("Работа").foregroundStyle(.primary.opacity(0.75))
            }
            Section {
                ForEach(AppWorkspace.exploreWorkspaces) { workspace in
                    sidebarLabel(workspace).tag(workspace)
                }
            } header: {
                Text("Исследование").foregroundStyle(.primary.opacity(0.75))
            }
        }
        .listStyle(.sidebar)
        #if os(macOS)
        .focused($sidebarFocused)
        #endif
        .safeAreaInset(edge: .bottom) {
            VStack(alignment: .leading, spacing: 8) {
                #if os(macOS)
                // Keep transient feedback away from the next photo and its controls.
                if let toast = appState.toast {
                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                        Image(systemName: toast.symbol)
                            .foregroundStyle(toast.isError ? Color.red : Color.green)
                            .accessibilityHidden(true)
                        Text(toast.text)
                            .font(.callout)
                            .lineLimit(5)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .help(toast.text)
                    .id(toast.id)
                    .transition(.opacity)
                }
                #endif
                Divider()
                HStack(spacing: 8) {
                    Circle()
                        .fill(connectionColor)
                        .frame(width: 8, height: 8)
                        .accessibilityHidden(true)
                    Text(connectionLabel)
                        .font(.caption)
                        .foregroundStyle(.primary.opacity(0.78))
                        .lineLimit(2)
                        .fixedSize(horizontal: false, vertical: true)
                    Spacer(minLength: 0)
                    switch appState.serverStatus {
                    case .failed, .authorizationFailed, .disconnected:
                        Button {
                            Task { await appState.reconnect() }
                        } label: {
                            Image(systemName: "arrow.clockwise")
                                .frame(minWidth: 28, minHeight: 28)
                                .contentShape(Rectangle())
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
                    let revision = active.revision
                    let modelTitle = appState.config?.hasRank == true ? "Rank / Import" :
                        (active.mode == "regression" ? "Регрессор [−10…+10]" : "Классификатор")
                    Button {
                        appState.selectedSection = .training
                    } label: {
                        HStack(spacing: 8) {
                            Image(systemName: "cpu")
                                .foregroundStyle(.secondary)
                            VStack(alignment: .leading, spacing: 2) {
                                Text(modelTitle)
                                    .font(.callout.weight(.medium))
                                Text(String(revision.prefix(8)))
                                    .font(.caption.monospaced())
                                    .foregroundStyle(.primary.opacity(0.78))
                            }
                            Spacer(minLength: 0)
                            Image(systemName: "chevron.forward")
                                .font(.caption)
                                .foregroundStyle(.secondary)
                        }
                        .padding(.vertical, 4)
                        .contentShape(Rectangle())
                    }
                    .buttonStyle(.plain)
                    .help("Открыть обучение моделей")
                    .accessibilityLabel("Обучение моделей, " + modelTitle)
                    .accessibilityValue(String(revision.prefix(8)))
                }
            }
            .padding(.horizontal, 12)
            .padding(.bottom, 10)
        }
        .navigationSplitViewColumnWidth(min: 176, ideal: narrowSplit ? 184 : 200, max: narrowSplit ? 208 : 270)
    }

    @ViewBuilder
    private var detailContent: some View {
        switch appState.serverStatus {
        case .starting:
            VStack(spacing: 12) {
                ProgressView()
                Text("Подключаюсь к серверу MonLearner…")
                    .foregroundStyle(HIGColor.detailText)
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
                .tint(HIGColor.filledAction)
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
                .fixedSize(horizontal: false, vertical: true)
        }
        .padding(.horizontal, 14)
        .padding(.vertical, 9)
        .floatingGlassChrome(in: RoundedRectangle(cornerRadius: 20, style: .continuous))
        .frame(maxWidth: 520)
    }
}
