#if os(macOS)
import AppKit
#elseif os(iOS)
import UIKit
#endif
import Foundation
import MonLearnerCore
import Observation
import SwiftUI

public enum AppSection: String, CaseIterable, Identifiable, Sendable {
    case dashboard = "dashboard"
    case arena = "arena"
    case importReview = "import-review"
    case urlFeed = "url-feed"
    case viewer = "viewer"
    case annotation = "annotation"
    case map = "map"
    case axisView = "axis-view"
    case similar = "similar"
    case outliers = "outliers"
    case importOutliers = "import-outliers"
    case inference = "inference"
    case training = "training"

    public var id: String { rawValue }

    public var workspace: AppWorkspace {
        switch self {
        case .dashboard: .dashboard
        case .arena: .arena
        case .importReview, .urlFeed: .inbox
        case .viewer, .map, .axisView: .collection
        case .similar, .importOutliers, .outliers, .annotation: .audit
        case .inference, .training: .models
        }
    }

    fileprivate func availableSection(hasXY: Bool) -> Self {
        guard !hasXY else { return self }
        switch self {
        case .axisView: return .map
        case .outliers, .annotation: return .importOutliers
        default: return self
        }
    }

    public var title: String {
        switch self {
        case .dashboard, .arena: workspace.title
        case .importReview: "Входящие"
        case .urlFeed: "По URL"
        case .viewer: "Просмотр"
        case .map: "Карта"
        case .axisView: "Оси"
        case .similar: "Похожие"
        case .importOutliers: "Выбросы"
        case .outliers: "Выбросы X/Y"
        case .annotation: "Разметка X/Y"
        case .inference: "Инференс"
        case .training: "Обучение"
        }
    }

    public var subTabTitle: String {
        switch self {
        case .outliers: "X/Y"
        case .annotation: "Разметка"
        default: title
        }
    }

    public var symbol: String {
        switch self {
        case .dashboard, .arena, .importReview: workspace.symbol
        case .urlFeed: "link.badge.plus"
        case .viewer: "photo.stack"
        case .map: "cube"
        case .axisView: "slider.horizontal.3"
        case .similar: "square.on.square"
        case .importOutliers: "exclamationmark.bubble"
        case .outliers: "exclamationmark.triangle"
        case .annotation: "photo.on.rectangle"
        case .inference: "scope"
        case .training: "slider.horizontal.2.square"
        }
    }
}

public enum AppWorkspace: String, CaseIterable, Identifiable, Sendable {
    case dashboard, arena, inbox, collection, audit, models

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .dashboard: "Обзор"
        case .arena: "Арена"
        case .inbox: "Лента"
        case .collection: "Коллекция"
        case .audit: "Аудит"
        case .models: "Модели"
        }
    }

    public var symbol: String {
        switch self {
        case .dashboard: "chart.bar.xaxis.ascending"
        case .arena: "trophy"
        case .inbox: "checklist"
        case .collection: "square.grid.2x2"
        case .audit: "checkmark.shield"
        case .models: "cpu"
        }
    }

    public var shortcutDigit: KeyEquivalent {
        switch self {
        case .dashboard: "1"
        case .arena: "2"
        case .inbox: "3"
        case .collection: "4"
        case .audit: "5"
        case .models: "6"
        }
    }

    public enum Group: Sendable { case primary, explore }

    public var group: Group {
        switch self {
        case .dashboard, .arena, .inbox: .primary
        case .collection, .audit, .models: .explore
        }
    }

    public static let primaryWorkspaces = allCases.filter { $0.group == .primary }
    public static let exploreWorkspaces = allCases.filter { $0.group == .explore }

    // The macOS command menu has no model context. Only expose universal destinations there.
    public var sections: [AppSection] { sections(hasXY: false) }

    public func sections(hasXY: Bool) -> [AppSection] {
        switch self {
        case .dashboard: [.dashboard]
        case .arena: [.arena]
        case .inbox: [.importReview, .urlFeed]
        case .collection: hasXY ? [.viewer, .map, .axisView] : [.viewer, .map]
        case .audit: hasXY ? [.similar, .importOutliers, .outliers, .annotation] : [.similar, .importOutliers]
        case .models: [.inference, .training]
        }
    }

    public var defaultSection: AppSection { sections[0] }

    private var lastSectionKey: String { "monlearner.workspace.\(rawValue).lastSection" }

    fileprivate func remember(_ section: AppSection) {
        guard sections.count > 1, section.workspace == self else { return }
        UserDefaults.standard.set(section.rawValue, forKey: lastSectionKey)
    }

    func rememberedSection(hasXY: Bool) -> AppSection {
        guard sections.count > 1,
              let raw = UserDefaults.standard.string(forKey: lastSectionKey),
              let section = AppSection(rawValue: raw), section.workspace == self else { return defaultSection }
        return section.availableSection(hasXY: hasXY)
    }
}

public enum ArenaSubTab: String, CaseIterable, Identifiable, Sendable {
    case battle = "battle"
    case leaderboard = "leaderboard"
    case chains = "chains"
    case variants = "variants"

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .battle: return "Бой"
        case .leaderboard: return "Рейтинг"
        case .chains: return "Цепи"
        case .variants: return "Варианты"
        }
    }

    public var symbol: String {
        switch self {
        case .battle: return "bolt.horizontal"
        case .leaderboard: return "list.number"
        case .chains: return "point.3.connected.trianglepath.dotted"
        case .variants: return "square.stack.3d.up"
        }
    }
}

public struct ToastMessage: Identifiable, Sendable, Equatable {
    public let id = UUID()
    public let text: String
    public let isError: Bool
    public let symbol: String

    public init(_ text: String, isError: Bool = false, symbol: String? = nil) {
        self.text = text
        self.isError = isError
        self.symbol = symbol ?? (isError ? "exclamationmark.circle.fill" : "checkmark.circle.fill")
    }
}

@MainActor
@Observable
public final class AppState {
    // The compact More list has no image-bearing section of its own.
    var showingMoreRoot = false {
        didSet { if showingMoreRoot && !oldValue { clearInspector() } }
    }

    public var selectedWorkspace: AppWorkspace {
        get { selectedSection.workspace }
        set { selectWorkspace(newValue) }
    }

    public func selectWorkspace(_ workspace: AppWorkspace) {
        selectedSection = workspace.rememberedSection(hasXY: hasXY)
    }

    private var currentSection: AppSection = .arena
    private var pendingRestoredSection: AppSection?

    public var selectedSection: AppSection {
        get { currentSection }
        set {
            pendingRestoredSection = nil
            showingMoreRoot = false
            let section = newValue.availableSection(hasXY: hasXY)
            guard section != currentSection else { return }
            currentSection = section
            clearInspector()
            section.workspace.remember(section)
            UserDefaults.standard.set(section.rawValue, forKey: "monlearner.selectedSection")
        }
    }
    public var arenaTab: ArenaSubTab = .battle {
        didSet {
            guard arenaTab != oldValue else { return }
            clearInspector()
            UserDefaults.standard.set(arenaTab.rawValue, forKey: "monlearner.arenaTab")
        }
    }
    public var pendingVariantSearchQuery: String?

    public private(set) var serverURLString: String

    public private(set) var apiToken: String

    public var autoStartServer: Bool {
        didSet { UserDefaults.standard.set(autoStartServer, forKey: "monlearner.autoStartServer") }
    }

    public var imageCacheLimitMB: Int {
        didSet {
            UserDefaults.standard.set(imageCacheLimitMB, forKey: "monlearner.imageCacheLimitMB")
            imageCache.updateMemoryLimit(mb: imageCacheLimitMB)
        }
    }

    public private(set) var client: APIClient
    public private(set) var imageCache: ImageCache
    public let serverManager = ServerManager()

    public var serverStatus: ServerStatus = .disconnected
    public var hasXY: Bool { config?.hasXY ?? false }
    public var config: ModelConfig? {
        didSet {
            if let pendingRestoredSection, config != nil {
                selectedSection = pendingRestoredSection
            } else if oldValue?.hasXY == true && !hasXY {
                let fallback = selectedSection.availableSection(hasXY: false)
                if fallback != selectedSection { selectedSection = fallback }
            }
        }
    }
    public private(set) var sfw: Bool = false
    public private(set) var sfwVersion: Int = 0
    public private(set) var sfwEpoch: String = ""
    let arenaVotes = ArenaVoteCoordinator()
    let urlFeed = UrlFeedSession()
    public private(set) var sfwNonce: Int = 0 {
        didSet {
            arenaVotes.reset()
            urlFeed.reset(keepingGeneral: sfw)
        }
    }
    public var isTogglingSfw: Bool = false

    public var showInspector: Bool = false {
        didSet {
            guard oldValue != showInspector else { return }
            UserDefaults.standard.set(showInspector, forKey: "monlearner.showInspector")
            if showInspector { refreshInspector() } else { cancelExplain() }
        }
    }
    public var suppressInspector: Bool = false
    public private(set) var inspectedImage: InspectedImage?
    private var urlFeedDetails: ExplainResultDTO?
    public var inspectorHistory: [InspectedImage] = []
    public var explainResult: ExplainResultDTO?
    public var isLoadingExplain: Bool = false
    public var explainError: String?
    public var pendingInferenceTarget: (md5: String, gallery: String)?
    public var pendingViewerQuery: String?

    public var toast: ToastMessage?
    private var toastTask: Task<Void, Never>?
    private var explainTask: Task<Void, Never>?
    private var explainRequestID = 0
    private var configRequestID: Int = 0
    private var retiredSfwEpochs: Set<String> = []

    public init() {
        let savedURL = UserDefaults.standard.string(forKey: "monlearner.serverURL") ?? ""
        let url = Self.validatedServerURL(savedURL) ?? URL(string: "http://127.0.0.1:8766")!
        let defaults = UserDefaults.standard
        let savedToken: String
        if let origin = defaults.string(forKey: "monlearner.apiTokenOrigin"),
           origin == APIClient.origin(of: url), Self.validatedServerURL(savedURL) != nil {
            savedToken = defaults.string(forKey: "monlearner.apiToken") ?? ""
        } else {
            // A legacy token with no known origin must not be sent to a guessed address.
            savedToken = ""
            defaults.removeObject(forKey: "monlearner.apiToken")
            defaults.removeObject(forKey: "monlearner.apiTokenOrigin")
        }
        #if os(macOS)
        let savedAuto = UserDefaults.standard.object(forKey: "monlearner.autoStartServer") as? Bool ?? true
        #elseif os(iOS)
        let savedAuto = false
        #endif
        let savedCache = UserDefaults.standard.object(forKey: "monlearner.imageCacheLimitMB") as? Int ?? 256
        if let rawSection = UserDefaults.standard.string(forKey: "monlearner.selectedSection"),
           let restored = AppSection(rawValue: rawSection) {
            // Wait for the first config before restoring an X/Y screen.
            let section = restored.availableSection(hasXY: false)
            self.currentSection = section
            if section != restored {
                self.pendingRestoredSection = restored
            } else {
                restored.workspace.remember(restored)
            }
        }
        if let rawTab = UserDefaults.standard.string(forKey: "monlearner.arenaTab"),
           let restoredTab = ArenaSubTab(rawValue: rawTab) {
            self.arenaTab = restoredTab
        }
        self.showInspector = UserDefaults.standard.bool(forKey: "monlearner.showInspector")
        self.serverURLString = url.absoluteString
        self.apiToken = savedToken
        self.autoStartServer = savedAuto
        let cacheLimit = max(64, min(2048, savedCache))
        self.imageCacheLimitMB = cacheLimit

        let api = APIClient(baseURL: url, apiToken: savedToken)
        self.client = api
        self.imageCache = ImageCache(client: api, memoryLimitMB: cacheLimit)
        serverManager.onUnexpectedExit = { [weak self] in
            Task { @MainActor [weak self] in
                guard let self, self.serverStatus == .connected(managed: true),
                      !self.serverManager.isManaging(self.client.baseURL) else { return }
                self.clearInspector()
                self.serverStatus = .failed("Локальный сервер неожиданно завершил работу.")
            }
        }
    }

    public var axes: Axes {
        config?.axes ?? Axes()
    }

    public static func validatedServerURL(_ rawURL: String) -> URL? {
        let trimmed = rawURL.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let url = URL(string: trimmed, encodingInvalidCharacters: false),
              let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https",
              url.user == nil, url.password == nil, let host = url.host, !host.isEmpty else { return nil }
        if let port = url.port, !(1...65535).contains(port) { return nil }
        return url
    }

    public func bootstrap() async {
        let activeClient = client
        serverStatus = .starting
        let status = await serverManager.ensureRunning(client: activeClient, autoStart: autoStartServer)
        guard activeClient === client else { return }
        // Establish the SFW scope before screens can enqueue votes or start loading images.
        if case .connected = status, sfwEpoch.isEmpty {
            await refreshSfw()
            guard activeClient === client else { return }
        }
        if status == .connected(managed: true), !serverManager.isManaging(activeClient.baseURL) {
            serverStatus = .failed("Локальный сервер неожиданно завершил работу.")
            return
        }
        serverStatus = status
        if case .connected = status { await refreshConfig() }
    }

    public func updateServerURLAndReconnect(_ rawURL: String, apiToken token: String? = nil) async {
        guard let url = Self.validatedServerURL(rawURL) else {
            showToast("Укажите полный адрес, например http://127.0.0.1:8766", isError: true)
            return
        }
        let origin = APIClient.origin(of: url)
        let changedOrigin = origin != APIClient.origin(of: client.baseURL)
        let suppliedToken = token ?? apiToken
        let nextToken = changedOrigin && suppliedToken == apiToken ? "" : suppliedToken
        let defaults = UserDefaults.standard
        serverURLString = url.absoluteString
        defaults.set(serverURLString, forKey: "monlearner.serverURL")
        if nextToken.isEmpty {
            defaults.removeObject(forKey: "monlearner.apiToken")
            defaults.removeObject(forKey: "monlearner.apiTokenOrigin")
        } else {
            defaults.set(nextToken, forKey: "monlearner.apiToken")
            defaults.set(origin, forKey: "monlearner.apiTokenOrigin")
        }
        apiToken = nextToken
        if url != client.baseURL || apiToken != client.apiToken { rebuildClient() }
        await bootstrap()
    }

    public func reconnect() async {
        await updateServerURLAndReconnect(serverURLString)
    }

    private func rebuildClient() {
        guard let url = Self.validatedServerURL(serverURLString) else { return }
        config = nil
        sfw = false
        sfwEpoch = ""
        sfwVersion = 0
        retiredSfwEpochs.removeAll()
        pendingInferenceTarget = nil
        clearInspector()
        isTogglingSfw = false
        imageCache.purgeAll()
        client = APIClient(baseURL: url, apiToken: apiToken)
        imageCache = ImageCache(client: client, memoryLimitMB: imageCacheLimitMB)
        sfwNonce += 1
    }

    public func refreshConfig(forceSfwReconcile: Bool = false) async {
        configRequestID += 1
        let reqID = configRequestID
        let activeClient = client
        do {
            let loaded: ModelConfig = try await activeClient.get("/api/config")
            guard reqID == configRequestID, activeClient === client else { return }
            config = loaded
            if !isTogglingSfw || forceSfwReconcile, let remoteSfw = loaded.sfw {
                applySfwState(
                    enabled: remoteSfw,
                    version: loaded.sfw_version ?? sfwVersion,
                    epoch: loaded.sfw_epoch ?? sfwEpoch
                )
            }
            if case .disconnected = serverStatus {
                serverStatus = .connected(managed: false)
            }
        } catch {
            guard reqID == configRequestID, activeClient === client else { return }
            showToast(error.localizedDescription, isError: true)
        }
    }

    public func refreshSfwIfConnected() async {
        guard case .connected = serverStatus, !isTogglingSfw else { return }
        await refreshSfw()
    }

    private func refreshSfw(force: Bool = false) async {
        let activeClient = client
        guard let state: SfwConfig = try? await activeClient.get("/api/sfw"),
              !Task.isCancelled, activeClient === client, force || !isTogglingSfw else { return }
        applySfwState(enabled: state.sfw, version: state.version ?? sfwVersion, epoch: state.epoch ?? sfwEpoch)
    }

    public func toggleSfw() async {
        await setSfw(!sfw)
    }

    public func setSfw(_ enabled: Bool) async {
        guard !isTogglingSfw else { return }
        isTogglingSfw = true
        let activeClient = client
        let previousSfw = sfw
        defer {
            if activeClient === client { isTogglingSfw = false }
        }
        if enabled {
            // Immediately invalidate caches, views and inspector BEFORE awaiting network.
            clearInspector()
            imageCache.purgeAll()
            sfw = true
            sfwNonce += 1
        }
        do {
            struct Body: Encodable { let sfw: Bool }
            let result: SfwConfig = try await activeClient.post("/api/sfw", body: Body(sfw: enabled))
            guard activeClient === client else { return }
            applySfwState(
                enabled: result.sfw,
                version: result.version ?? (sfwVersion + 1),
                epoch: result.epoch ?? sfwEpoch
            )
            showToast(
                result.sfw ? "Режим SFW включён" : "Режим SFW выключен",
                symbol: result.sfw ? "shield.checkered" : "shield.slash"
            )
        } catch {
            guard activeClient === client else { return }
            // Do not keep optimistic protection if both reconciliation requests fail.
            if enabled && !previousSfw {
                applySfwState(enabled: false, version: sfwVersion, epoch: sfwEpoch)
            }
            showToast("Не удалось переключить SFW: \(error.localizedDescription)", isError: true)
            await refreshConfig(forceSfwReconcile: true)
            guard activeClient === client else { return }
            await refreshSfw(force: true)
        }
    }

    public func applySfwState(enabled: Bool, version: Int, epoch: String) {
        let epochChanged = !epoch.isEmpty && epoch != sfwEpoch
        if epochChanged {
            guard !retiredSfwEpochs.contains(epoch) else { return }
            if !sfwEpoch.isEmpty { retiredSfwEpochs.insert(sfwEpoch) }
            sfwEpoch = epoch
        } else if version < sfwVersion {
            return
        }
        guard epochChanged || version != sfwVersion || enabled != sfw else { return }
        sfw = enabled
        sfwVersion = version
        imageCache.purgeAll()
        clearInspector()
        sfwNonce += 1
    }

    private func cancelExplain() {
        explainRequestID += 1
        explainTask?.cancel()
        explainTask = nil
        isLoadingExplain = false
        explainResult = nil
        explainError = nil
    }

    public func clearInspector() {
        cancelExplain()
        urlFeedDetails = nil
        inspectedImage = nil
        inspectorHistory.removeAll()
    }

    public func refreshInspector() {
        guard showInspector, let item = inspectedImage, !item.hideScores, !isTogglingSfw else { return }
        loadExplain(for: item)
    }

    public func inspect(_ image: InspectedImage, openPanel: Bool = true, feedDetails: ExplainResultDTO? = nil) {
        guard !showingMoreRoot, !isTogglingSfw else { return }
        if sfw, image.rating != "general" && !image.sfwVerified {
            return
        }
        let previous = inspectedImage
        let identityChanged = previous?.identity != image.identity
        let privacyChanged = previous?.hideScores != image.hideScores
        let arenaChanged = previous?.elo != image.elo || previous?.score != image.score || previous?.matches != image.matches
        if identityChanged {
            inspectorHistory.removeAll()
        }
        urlFeedDetails = feedDetails
        inspectedImage = image
        if openPanel && !suppressInspector && !showInspector {
            showInspector = true
        } else if !showInspector || image.hideScores {
            cancelExplain()
        } else if feedDetails != nil || identityChanged || privacyChanged || arenaChanged || (explainResult == nil && !isLoadingExplain) {
            loadExplain(for: image)
        }
    }

    public func inspectNeighbor(_ image: InspectedImage) {
        guard !showingMoreRoot, !isTogglingSfw else { return }
        if sfw, image.rating != "general" && !image.sfwVerified {
            return
        }
        if let current = inspectedImage, current.identity != image.identity {
            inspectorHistory.append(current)
            if inspectorHistory.count > 20 { inspectorHistory.removeFirst() }
        }
        inspectedImage = image
        if image.hideScores {
            cancelExplain()
        } else {
            loadExplain(for: image)
        }
    }

    public func popInspector() {
        guard let previous = inspectorHistory.popLast() else { return }
        inspectedImage = previous
        if previous.hideScores {
            cancelExplain()
        } else {
            loadExplain(for: previous)
        }
    }

    public func openConfirmedVariantGroup(query: String) {
        pendingVariantSearchQuery = query
        selectedSection = .arena
        arenaTab = .variants
    }

    public func openInInference(md5: String, gallery: String = "") {
        if selectedSection == .urlFeed && (gallery.isEmpty || md5.isEmpty) {
            showToast("Для хитмапа сначала импортируйте изображение.", isError: true)
            return
        }
        pendingInferenceTarget = (md5: md5, gallery: gallery)
        selectedSection = .inference
    }

    public func openInViewer(query: String) {
        pendingViewerQuery = query
        selectedSection = .viewer
    }

    public func openDashboardAction(_ action: String?) {
        switch action {
        case "arena":
            selectedSection = .arena
            arenaTab = .battle
        case "arena-variants":
            selectedSection = .arena
            arenaTab = .variants
        case "arena-chains":
            selectedSection = .arena
            arenaTab = .chains
        default:
            if let action, let section = AppSection(rawValue: action) {
                selectedSection = section
            } else if let action, let workspace = AppWorkspace(rawValue: action) {
                selectWorkspace(workspace)
            }
        }
    }

    public func loadExplain(for item: InspectedImage) {
        guard let selected = inspectedImage, selected.identity == item.identity, !selected.hideScores else { return }
        cancelExplain()
        // External posts have no /api/explain record before import.
        if selectedSection == .urlFeed, let urlFeedDetails {
            explainResult = urlFeedDetails
            return
        }
        let requestID = explainRequestID
        isLoadingExplain = true
        let expectedNonce = sfwNonce
        var queryItems: [URLQueryItem] = []
        if !item.gallery.isEmpty {
            queryItems.append(URLQueryItem(name: "gallery", value: item.gallery))
        }
        if !item.imageID.isEmpty, item.imageID.allSatisfy(\.isNumber) {
            queryItems.append(URLQueryItem(name: "image_id", value: item.imageID))
        }
        let md5 = item.md5
        explainTask = Task { [client, queryItems] in
            defer {
                if requestID == explainRequestID {
                    isLoadingExplain = false
                    explainTask = nil
                }
            }
            do {
                try Task.checkCancellation()
                let res: ExplainResultDTO = try await client.get("/api/explain/\(md5)", query: queryItems)
                guard !Task.isCancelled, requestID == explainRequestID, expectedNonce == sfwNonce,
                      inspectedImage?.identity == item.identity else { return }
                explainResult = res
            } catch {
                guard !Task.isCancelled, requestID == explainRequestID, expectedNonce == sfwNonce,
                      inspectedImage?.identity == item.identity else { return }
                explainError = error.localizedDescription
            }
        }
    }

    public func showToast(_ text: String, isError: Bool = false, symbol: String? = nil) {
        toastTask?.cancel()
        toast = ToastMessage(text, isError: isError, symbol: symbol)
        toastTask = Task {
            try? await Task.sleep(for: .seconds(isError ? 4.5 : 2.6))
            guard !Task.isCancelled else { return }
            toast = nil
        }
    }

    public func openExternalURL(_ string: String?) {
        guard let string, !string.isEmpty, let url = URL(string: string) else { return }
        #if os(macOS)
        NSWorkspace.shared.open(url)
        #elseif os(iOS)
        UIApplication.shared.open(url)
        #endif
    }

    public func shutdown() {
        serverManager.stop()
    }
}
