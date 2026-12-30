import Foundation
import MonLearnerCore
import SwiftUI

private enum ModelKind: String, CaseIterable, Sendable {
    case recommender = "import"
    case xy

    var title: String { self == .xy ? "Оценки X/Y" : "Rank / Import (v0.7)" }
    var symbol: String { self == .xy ? "chart.xyaxis.line" : "sparkles" }
    var path: String { self == .xy ? "/api/training" : "/api/training/import" }
}

private enum TrainingStatus: String, Decodable, Sendable {
    case idle, running, failed, succeeded, unavailable

    var title: String {
        switch self {
        case .idle: "Можно запустить обучение"
        case .running: "Идёт обучение"
        case .failed: "Ошибка обучения"
        case .succeeded: "Обучение завершено"
        case .unavailable: "Обучение недоступно на этом сервере"
        }
    }

    var tint: Color {
        switch self {
        case .idle: .secondary
        case .running: .accentColor
        case .failed: .red
        case .succeeded: .green
        case .unavailable: .orange
        }
    }

    var symbol: String {
        switch self {
        case .idle: "circle"
        case .running: "waveform.path.ecg"
        case .failed: "exclamationmark.circle.fill"
        case .succeeded: "checkmark.circle.fill"
        case .unavailable: "minus.circle"
        }
    }
}

private struct TrainingState: Decodable, Sendable {
    let status: TrainingStatus
    let message: String
    let log: [String]
    let log_path: String?
    let run_id: String?
    let loss: [TrainingLossSeries]
    let info: TrainingInfo?
}

private struct TrainingInfo: Decodable, Sendable {
    let model_type, checkpoint, revision, candidate_revision: String?
    let trained_at, activated_at, architecture, encoder, output: String?
    let trained_available, supports_epochs, supports_learning_rate: Bool?
    let supports_pairwise_weight, supports_dropout, supports_batch_size: Bool?
    let supports_no_oof, supports_external_embeddings: Bool?
    let supports_ensemble_size, supports_tune_threshold: Bool?
    let default_ensemble_size, default_batch_size: Int?
    let default_tune_threshold: Bool?
    let metrics: [String: JSONValue]?

    var defaultBatchSize: Int { default_batch_size ?? 256 }
}

private struct RuntimeResult: Decodable, Sendable {
    let ok: Bool
    let message, warning: String?
}

private extension ReloadResult {
    func failures(hasXY: Bool) -> [String] {
        ModelKind.allCases.compactMap { kind in
            guard kind != .xy || hasXY else { return nil }
            let reason: String
            switch models[kind.rawValue] {
            case "loaded", "current": return nil
            case "missing": reason = "нет чекпойнта"
            case "unavailable": reason = "модель недоступна"
            default: reason = "не удалось обновить модель"
            }
            return "\(kind.title) — \(reason)"
        }
    }
}

private enum TrainingCommand {
    case start(ModelKind, [String: JSONValue])
    case activate(ModelKind, String?)
    case deploy, restart, refresh

    var progress: String {
        switch self {
        case .start: "Запускаю обучение…"
        case .activate: "Активирую чекпойнт…"
        case .deploy: "Загружаю модели на рантайм…"
        case .restart: "Перезапускаю рантайм…"
        case .refresh: "Обновляю данные…"
        }
    }
}

public struct TrainingView: View {
    @Environment(AppState.self) private var appState

    public init() {}

    public var body: some View {
        TrainingSession(client: appState.client)
            .id(ObjectIdentifier(appState.client))
    }
}

// On iOS, tint controls directly but only style the disclosure label so that
// the expanded form keeps its system switch colors and prominent button fills.
private struct TrainingActionInk: ViewModifier {
    @Environment(\.colorScheme) private var colorScheme
    var disclosureLabel = false

    func body(content: Content) -> some View {
        #if os(iOS)
        let ink = HIGColor.link(in: colorScheme)
        if disclosureLabel {
            content.foregroundStyle(ink)
        } else {
            content.tint(ink)
        }
        #else
        content
        #endif
    }
}

private struct TrainingSession: View {
    let client: APIClient

    @Environment(AppState.self) private var appState
    @Environment(\.horizontalSizeClass) private var sizeClass
    @ViewState private var jobs: [ModelKind: TrainingState] = [:]
    @ViewState private var errors: [ModelKind: String] = [:]
    @ViewState private var showXYTraining = false
    @ViewState private var confirmRestart = false
    @ViewState private var generation = 0
    @ViewState private var commandProgress: String?
    @ViewState private var loadingStatus = true
    @ViewState private var notice: String?
    @ViewState private var noticeIsError = false

    private struct StatusRequest: Equatable {
        let generation: Int
        let hasXY: Bool
    }

    private var hasXY: Bool { appState.config?.hasXY == true }
    private var statusRequest: StatusRequest { StatusRequest(generation: generation, hasXY: hasXY) }
    private var running: Bool {
        jobs[.recommender]?.status == .running || (hasXY && jobs[.xy]?.status == .running)
    }
    private var locked: Bool { commandProgress != nil || loadingStatus || running }
    private var progress: String? {
        commandProgress ?? (loadingStatus ? "Получаю состояние моделей…" : nil)
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 14) {
                if let progress {
                    HStack(spacing: 8) {
                        ProgressView().controlSize(.small)
                        Text(progress).foregroundStyle(HIGColor.detailText).fixedSize(horizontal: false, vertical: true)
                    }
                } else if let notice {
                    Label(notice, systemImage: noticeIsError ? "exclamationmark.triangle" : "checkmark.circle")
                        .foregroundStyle(noticeIsError ? HIGColor.destructiveText : HIGColor.detailText)
                        .fixedSize(horizontal: false, vertical: true)
                        .textSelection(.enabled)
                }
                trainingCard(.recommender)
                if hasXY {
                    DisclosureGroup(isExpanded: $showXYTraining) {
                        trainingCard(.xy)
                            .padding(.top, 8)
                    } label: {
                        Label("Обучение X/Y", systemImage: ModelKind.xy.symbol)
                            .font(.headline)
                            .modifier(TrainingActionInk(disclosureLabel: true))
                            .frame(maxWidth: .infinity, alignment: .leading)
                            #if os(iOS)
                            .frame(minHeight: 44)
                            #else
                            .frame(minHeight: 24)
                            #endif
                            .contentShape(Rectangle())
                    }
                }
            }
            .padding(sizeClass == .compact ? 12 : 18)
            .frame(maxWidth: 1_040, alignment: .leading)
            .frame(maxWidth: .infinity)
        }
        .toolbar {
            ToolbarItem(placement: .automatic) {
                Button("Обновить состояние", systemImage: "arrow.clockwise") { submit(.refresh) }
                    .help("Обновить состояние моделей")
                    .disabled(locked)
            }
            ToolbarItem(placement: .secondaryAction) {
                Menu("Обслуживание", systemImage: "wrench.and.screwdriver") {
                    Button("Перезапустить рантайм…", systemImage: "restart") { confirmRestart = true }
                }
                .help("Обслуживание рантайма")
                .disabled(locked)
            }
            if #available(macOS 26.0, iOS 26.0, *) {
                ToolbarSpacer(.fixed, placement: .primaryAction)
            }
            ToolbarItem(placement: .primaryAction) {
                Button("Загрузить модели на рантайм", systemImage: "arrow.up.to.line") { submit(.deploy) }
                    .help("Активировать совместимые чекпойнты и загрузить модели на рантайм")
                    .disabled(locked)
            }
        }
        .alert("Перезапустить рантайм?", isPresented: $confirmRestart) {
            Button("Перезапустить", role: .destructive) { submit(.restart) }
            Button("Отмена", role: .cancel) {}
        } message: {
            Text("Во время перезапуска модели будут временно недоступны. Текущие запросы могут прерваться.")
        }
        .task(id: statusRequest) { [request = statusRequest] in await monitor(request) }
    }

    private func trainingCard(_ kind: ModelKind) -> some View {
        TrainingCard(kind: kind, job: jobs[kind], error: errors[kind], locked: locked, perform: submit)
    }

    private func submit(_ command: TrainingCommand) {
        guard !locked else { return }
        notice = nil
        if case .refresh = command {
            loadingStatus = true
            generation += 1
            return
        }
        commandProgress = command.progress
        // A deployment must still reload the local models if the user leaves this screen.
        // Only the status reader is tied to the view's lifetime.
        Task {
            await execute(command)
            commandProgress = nil
            loadingStatus = true
            generation += 1
        }
    }

    private func monitor(_ request: StatusRequest) async {
        while !Task.isCancelled, commandProgress == nil {
            let nextPoll = ContinuousClock.now.advanced(by: .milliseconds(1_500))
            async let importJob = fetch(.recommender)
            let xyJob = request.hasXY ? await fetch(.xy) : nil
            let results: [JobResponse?] = await [importJob, xyJob]
            guard !Task.isCancelled, request == statusRequest, commandProgress == nil else { return }
            var completed = false
            for case let result? in results {
                switch result {
                case let .loaded(kind, job):
                    errors[kind] = nil
                    let previous = jobs.updateValue(job, forKey: kind)
                    if previous?.status == .running, previous?.run_id == job.run_id,
                       job.status == .succeeded || job.status == .failed {
                        let failed = job.status == .failed
                        #if os(macOS)
                        _ = NSSound(named: failed ? "Basso" : "Glass")?.play()
                        #elseif os(iOS)
                        HIGHaptics.notify(failed ? .error : .success)
                        #endif
                        appState.showToast("\(kind.title) · \(job.status.title)", isError: failed)
                        completed = true
                    }
                case let .failure(kind, message):
                    errors[kind] = message
                }
            }
            if completed { await appState.refreshConfig() }
            guard !Task.isCancelled, request == statusRequest else { return }
            loadingStatus = false
            guard running else { return }
            do { try await Task.sleep(until: nextPoll, clock: .continuous) }
            catch { return }
        }
    }

    private enum JobResponse: Sendable {
        case loaded(ModelKind, TrainingState)
        case failure(ModelKind, String)
    }

    private func fetch(_ kind: ModelKind) async -> JobResponse {
        do {
            return .loaded(kind, try await client.get(kind.path))
        } catch {
            return .failure(kind, error.localizedDescription)
        }
    }

    private func execute(_ command: TrainingCommand) async {
        var refreshConfig = false
        var message = ""
        var failed = false
        do {
            switch command {
            case .refresh:
                return
            case let .start(kind, payload):
                let job: TrainingState = try await client.post(kind.path, body: payload)
                guard !Task.isCancelled else { return }
                jobs[kind] = job
                return
            case let .activate(kind, revision):
                refreshConfig = true
                var body = ["kind": kind.rawValue]
                body["expected_revision"] = revision
                let _: RuntimeResult = try await client.post("/api/training/activate", body: body)
                message = "\(kind.title) · чекпойнт активирован локально."
            case .deploy:
                refreshConfig = true
                let runtime = APIClient(baseURL: client.baseURL, apiToken: client.apiToken, timeout: 900)
                let deployment: RuntimeResult = try await runtime.post("/api/runtime/deploy-models")
                message = deployment.message ?? "Модели загружены на рантайм."
                if let warning = deployment.warning { message += " " + warning }
                commandProgress = "Обновляю локальные модели…"
                let reload: ReloadResult = try await client.post("/api/models/reload")
                guard !Task.isCancelled, client === appState.client else { return }
                await appState.refreshConfig()
                refreshConfig = false
                let failures = reload.failures(hasXY: hasXY)
                if !failures.isEmpty {
                    failed = true
                    message += " " + failures.joined(separator: ". ")
                }
            case .restart:
                let runtime = APIClient(baseURL: client.baseURL, apiToken: client.apiToken, timeout: 900)
                let _: RuntimeResult = try await runtime.post("/api/runtime/restart")
                message = "Рантайм перезапущен."
            }
        } catch {
            failed = true
            message += (message.isEmpty ? "" : " Не удалось обновить локальные модели. ") + error.localizedDescription
        }
        guard !Task.isCancelled, client === appState.client else { return }
        notice = message
        noticeIsError = failed
        appState.showToast(message, isError: failed)
        if refreshConfig { await appState.refreshConfig() }
    }
}

// MARK: - Model details and launch options

private struct TrainingPreferences: Codable, Equatable {
    var version: Int? = 1
    var settings = LaunchSettings()
    var showSettings = false
    var showDetails = false
    var showMetrics = false
    var showLog: Bool?
    var followLog = true

    private static func key(for kind: ModelKind) -> String { "monlearner.training.\(kind.rawValue)" }

    static func load(for kind: ModelKind) -> Self {
        guard let data = UserDefaults.standard.data(forKey: key(for: kind)),
              var saved = try? PropertyListDecoder().decode(Self.self, from: data) else { return Self() }
        if saved.version == nil {
            // Older forms persisted 512 even when the batch field was never edited.
            if kind == .recommender && saved.settings.batchSize == "512" {
                saved.settings.batchSize = ""
            }
            saved.version = 1
        }
        return saved
    }

    func save(for kind: ModelKind) {
        if let data = try? PropertyListEncoder().encode(self) {
            UserDefaults.standard.set(data, forKey: Self.key(for: kind))
        }
    }
}

private struct TrainingCard: View {
    let kind: ModelKind
    let job: TrainingState?
    let error: String?
    let locked: Bool
    let perform: (TrainingCommand) -> Void

    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var typeSize
    @ViewState private var preferences: TrainingPreferences
    @ViewState private var confirmActivation = false
    @ViewState private var pendingStart: [String: JSONValue]?
    @ViewState private var revealFailureLog = false
    @ViewState private var validationError: String?

    init(kind: ModelKind, job: TrainingState?, error: String?, locked: Bool, perform: @escaping (TrainingCommand) -> Void) {
        self.kind = kind
        self.job = job
        self.error = error
        self.locked = locked
        self.perform = perform
        _preferences = ViewState(initialValue: TrainingPreferences.load(for: kind))
    }

    private var disabled: Bool { locked || job?.status == .unavailable || error != nil }

    var body: some View {
        VStack(alignment: .leading, spacing: sizeClass == .compact ? 12 : 10) {
            Label(kind.title, systemImage: kind.symbol)
                .font(.title2.weight(.semibold))
                .fixedSize(horizontal: false, vertical: true)
                .accessibilityAddTraits(.isHeader)
            if let error {
                Label(error, systemImage: "exclamationmark.triangle")
                    .foregroundStyle(HIGColor.destructiveText)
                    .fixedSize(horizontal: false, vertical: true)
                    .textSelection(.enabled)
                Button("Повторить") { perform(.refresh) }
                    .buttonStyle(.bordered)
                    .modifier(TrainingActionInk())
                    .disabled(locked)
            }
            if let job {
                status(job)
                if let info = job.info {
                    Divider()
                    modelDetails(info)
                    if let metrics = info.metrics {
                        TrainingMetrics(metrics: metrics, architecture: info.architecture, isExpanded: $preferences.showMetrics)
                    }
                    Divider()
                    launchControls(info)
                }
                if !job.loss.isEmpty {
                    LossChart(series: job.loss)
                } else if job.status == .running {
                    Text("Ожидаю первую эпоху…").foregroundStyle(HIGColor.detailText)
                }
                if !job.log.isEmpty {
                    DisclosureGroup(isExpanded: Binding(
                        get: { revealFailureLog || (preferences.showLog ?? (job.status == .failed)) },
                        set: {
                            revealFailureLog = false
                            preferences.showLog = $0
                        }
                    )) {
                        TrainingLog(lines: job.log, follow: $preferences.followLog)
                    } label: {
                        Text("Журнал обучения · последние 40 строк")
                            .modifier(TrainingActionInk(disclosureLabel: true))
                            .fixedSize(horizontal: false, vertical: true)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            #if os(iOS)
                            .frame(minHeight: 44)
                            #else
                            .frame(minHeight: 22)
                            #endif
                            .contentShape(Rectangle())
                    }
                }
            }
        }
        .padding(sizeClass == .compact ? 14 : 18)
        .frame(maxWidth: .infinity, alignment: .leading)
        .higContentCard()
        .onChange(of: preferences) { preferences.save(for: kind) }
        .onChange(of: job?.status) { previous, status in
            // Reveal a new failure, but respect a log collapsed after a previous failure.
            revealFailureLog = previous == .running && status == .failed
        }
    }

    private func status(_ job: TrainingState) -> some View {
        let compact = sizeClass == .compact && typeSize >= .accessibility4 && job.status == .succeeded
        return VStack(alignment: .leading, spacing: 5) {
            HStack(spacing: 6) {
                if job.status == .running {
                    ProgressView().controlSize(.small)
                        .accessibilityHidden(true)
                } else {
                    Image(systemName: job.status.symbol)
                        .foregroundStyle(job.status.tint)
                        .symbolEffect(.bounce, value: reduceMotion ? nil : job.status)
                        .accessibilityHidden(true)
                }
                Text(compact ? "Готово" : job.status.title)
                    .fontWeight(.medium)
                    .fixedSize(horizontal: false, vertical: true)
                    .accessibilityLabel(job.status.title)
            }
            .foregroundStyle(job.status == .idle ? HIGColor.detailText : Color.primary)
            .accessibilityElement(children: .combine)
            if !job.message.isEmpty {
                Text(job.message)
                    .font(.callout)
                    .foregroundStyle(HIGColor.detailText)
                    .monospacedDigit()
                    .textSelection(.enabled)
                    .fixedSize(horizontal: false, vertical: true)
            }
        }
    }

    private func modelDetails(_ info: TrainingInfo) -> some View {
        DisclosureGroup(isExpanded: $preferences.showDetails) {
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: 9) {
                detail("Энкодер", info.encoder)
                detail("Архитектура", info.architecture)
                detail("Ревизия", info.revision)
                detail("Обучена", dateLabel(info.trained_at))
                detail("Активирована", dateLabel(info.activated_at))
                detail("Результат", info.output)
                detail("Полный журнал", job?.log_path)
            }
            .font(.callout)
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(.vertical, 8)
        } label: {
            VStack(alignment: .leading, spacing: 3) {
                ViewThatFits(in: .horizontal) {
                    HStack(alignment: .firstTextBaseline, spacing: 12) { checkpoint(info) }.fixedSize()
                    VStack(alignment: .leading, spacing: 3) { checkpoint(info) }
                }
                if let type = info.model_type {
                    ViewThatFits(in: .horizontal) {
                        Text(type).fixedSize()
                        // Keep both ends of a score range together at large Dynamic Type sizes.
                        Text(type.replacingOccurrences(of: " [", with: "\n["))
                            .fixedSize(horizontal: false, vertical: true)
                            .accessibilityLabel(type)
                    }
                    .font(.callout)
                    .foregroundStyle(HIGColor.detailText)
                }
            }
            .multilineTextAlignment(.leading)
            .frame(maxWidth: .infinity, alignment: .leading)
            #if os(iOS)
            .frame(minHeight: 44)
            #else
            .frame(minHeight: 24)
            #endif
            .contentShape(Rectangle())
            .accessibilityElement(children: .combine)
            #if os(macOS)
            .help("Сведения об активной модели")
            #else
            .accessibilityHint("Сведения об активной модели")
            #endif
        }
    }

    @ViewBuilder private func checkpoint(_ info: TrainingInfo) -> some View {
        Text(info.checkpoint ?? "Модель не загружена")
            .font(.headline)
            .modifier(TrainingActionInk(disclosureLabel: true))
            .fixedSize(horizontal: false, vertical: true)
        if let revision = info.revision {
            let prefix = String(revision.prefix(12))
            ViewThatFits(in: .horizontal) {
                Text(prefix).fixedSize()
                Text(String(revision.prefix(8))).accessibilityLabel(prefix)
            }
            .font(.caption.monospaced())
            .foregroundStyle(HIGColor.detailText)
            .help(revision)
        }
    }

    @ViewBuilder private func detail(_ title: String, _ value: String?) -> some View {
        if let value, !value.isEmpty {
            if sizeClass == .compact || typeSize.isAccessibilitySize {
                VStack(alignment: .leading, spacing: 3) {
                    Text(title).font(.caption).foregroundStyle(HIGColor.detailText)
                    Text(value).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
            } else {
                GridRow(alignment: .firstTextBaseline) {
                    Text(title).foregroundStyle(HIGColor.detailText).fixedSize()
                    Text(value).textSelection(.enabled).fixedSize(horizontal: false, vertical: true)
                }
                .accessibilityElement(children: .combine)
            }
        }
    }

    private func dateLabel(_ string: String?) -> String? {
        guard let string else { return nil }
        let date = try? Date(string, strategy: .iso8601.time(includingFractionalSeconds: true))
        let fallback = try? Date(string, strategy: .iso8601)
        return (date ?? fallback)?.formatted(date: .abbreviated, time: .shortened) ?? string
    }

    private func launchControls(_ info: TrainingInfo) -> some View {
        let stacked = VStackLayout(alignment: .leading, spacing: 12)
        #if os(macOS)
        let inline = !preferences.showSettings && info.trained_available != true && validationError == nil
        let layout = inline ? AnyLayout(HStackLayout(spacing: 12)) : AnyLayout(stacked)
        #else
        let layout = stacked
        #endif
        return layout {
            DisclosureGroup(isExpanded: $preferences.showSettings) {
                LaunchForm(kind: kind, info: info, settings: $preferences.settings)
                    .padding(.top, 8)
                    .disabled(disabled)
                    .onChange(of: preferences.settings) { validationError = nil }
            } label: {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Настройки запуска")
                        .modifier(TrainingActionInk(disclosureLabel: true))
                        .fixedSize(horizontal: false, vertical: true)
                    if kind == .recommender, let preset = preferences.settings.importPreset(info) {
                        Text(preset)
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(HIGColor.detailText)
                            .fixedSize(horizontal: false, vertical: true)
                    }
                }
                .multilineTextAlignment(.leading)
                .frame(maxWidth: .infinity, alignment: .leading)
                #if os(iOS)
                .frame(minHeight: 44)
                #else
                .frame(minHeight: 22)
                #endif
                .contentShape(Rectangle())
            }
            if let validationError {
                Label(validationError, systemImage: "exclamationmark.circle").foregroundStyle(HIGColor.destructiveText)
            }
            if info.trained_available == true {
                Label {
                    Text("Готов новый чекпойнт")
                        .foregroundStyle(.primary)
                } icon: {
                    Image(systemName: "checkmark.seal")
                        .foregroundStyle(.green)
                }
                .font(.callout.weight(.medium))
                .fixedSize(horizontal: false, vertical: true)
                if kind == .xy {
                    Text("После активации X/Y переобучите рекомендатель перед загрузкой моделей на рантайм.")
                        .font(.callout)
                        .foregroundStyle(HIGColor.detailText)
                }
            }
            Group {
                #if os(iOS)
                if sizeClass == .compact || typeSize.isAccessibilitySize {
                    VStack(alignment: .leading, spacing: 8) { buttons(info) }
                } else {
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 8) { buttons(info) }.fixedSize()
                        VStack(alignment: .leading, spacing: 8) { buttons(info) }
                    }
                }
                #else
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 8) { buttons(info) }.fixedSize()
                    VStack(alignment: .leading, spacing: 8) { buttons(info) }
                }
                .fixedSize(horizontal: inline, vertical: false)
                #endif
            }
            #if os(iOS)
            .controlSize(.large)
            #endif
            .disabled(disabled)
        }
        .confirmationDialog("Заменить активный чекпойнт?", isPresented: $confirmActivation, titleVisibility: .visible) {
            Button("Активировать чекпойнт") { perform(.activate(kind, info.candidate_revision)) }
            Button("Отмена", role: .cancel) {}
        } message: {
            Text(kind.title + (info.candidate_revision.map { " · " + $0.prefix(12) } ?? ""))
        }
        .alert("Заменить готовый чекпойнт?", isPresented: Binding(
            get: { pendingStart != nil },
            set: { if !$0 { pendingStart = nil } }
        ), presenting: pendingStart) { body in
            Button("Заменить и начать обучение", role: .destructive) { perform(.start(kind, body)) }
            Button("Отмена", role: .cancel) {}
        } message: { _ in
            Text("Новое обучение перезапишет готовый чекпойнт модели «\(kind.title)». Восстановить его не получится.")
        }
    }

    @ViewBuilder private func buttons(_ info: TrainingInfo) -> some View {
        Button {
            do {
                var body = try preferences.settings.payload(for: kind, info: info)
                body["expected_candidate_revision"] = JSONValue(info.candidate_revision.map { .string($0) } ?? .null)
                validationError = nil
                if info.trained_available == true {
                    pendingStart = body
                } else {
                    perform(.start(kind, body))
                }
            } catch {
                withAnimation(reduceMotion ? nil : HIGMotion.snappy) {
                    preferences.showSettings = true
                    validationError = error.localizedDescription
                }
            }
        } label: {
            actionLabel("Начать обучение", symbol: "play.fill")
        }
        .buttonStyle(.borderedProminent)
        .tint(HIGColor.filledAction)
        if info.trained_available == true {
            Button { confirmActivation = true } label: {
                actionLabel("Активировать чекпойнт", symbol: "checkmark.seal")
            }
            .buttonStyle(.bordered)
            .modifier(TrainingActionInk())
        }
    }

    private func actionLabel(_ title: String, symbol: String) -> some View {
        Label(title, systemImage: symbol)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: (sizeClass == .compact || typeSize.isAccessibilitySize) ? .infinity : nil)
    }
}

private struct LaunchSettings: Codable, Equatable {
    var learningRate = ""
    var epochs = ""
    var epochsX = ""
    var epochsY = ""
    var pairwiseWeight = "1.0"
    var dropout = "0.3"
    var batchSize = ""
    var ensembleSize: Int?
    var tuneThreshold: Bool?
    var noOOF = UserDefaults.standard.object(forKey: "monlearner.training.import.noOOF") as? Bool ?? false
    var offline = false
    var externalEmbeddings = true

    func ensembleCount(_ info: TrainingInfo) -> Int {
        ensembleSize ?? info.default_ensemble_size ?? 5
    }

    func skipsOOF(_ info: TrainingInfo) -> Bool {
        info.supports_no_oof == true && noOOF
    }

    func tunesThreshold(_ info: TrainingInfo) -> Bool {
        !skipsOOF(info) && (tuneThreshold ?? info.default_tune_threshold ?? true)
    }

    func importPreset(_ info: TrainingInfo) -> String? {
        guard let body = try? payload(for: .recommender, info: info),
              let count = body["ensemble_size"]?.intValue,
              let batch = body["batch_size"]?.intValue else { return nil }
        let mode: String
        if body["no_oof"]?.boolValue == true {
            mode = "без OOF"
        } else if let tune = body["tune_threshold"]?.boolValue {
            mode = tune ? "OOF + порог" : "только OOF"
        } else {
            return nil
        }
        return "v0.7 · \(count) MLP · 256→256 · batch \(batch) · \(mode)"
    }

    func payload(for kind: ModelKind, info: TrainingInfo) throws -> [String: JSONValue] {
        var body: [String: JSONValue] = [:]
        func integer(_ key: String, _ input: String, _ label: String) throws {
            let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { return }
            guard let value = Int(text), (1...9_007_199_254_740_991).contains(value) else {
                throw APIError(status: 400, message: "\(label) — введите положительное целое число.")
            }
            body[key] = JSONValue(.int(value))
        }
        func decimal(_ key: String, _ input: String, _ message: String, valid: (Double) -> Bool) throws {
            let text = input.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { return }
            guard let value = Double(text.replacingOccurrences(of: ",", with: ".")), value.isFinite, valid(value) else {
                throw APIError(status: 400, message: message)
            }
            body[key] = JSONValue(.double(value))
        }
        if info.supports_learning_rate == true {
            try decimal("learning_rate", learningRate, "Скорость обучения должна быть больше нуля.") { $0 > 0 }
        }
        if info.supports_epochs == true {
            if kind == .xy {
                try integer("epochs_x", epochsX, "Эпохи X")
                try integer("epochs_y", epochsY, "Эпохи Y")
            } else {
                try integer("epochs", epochs, "Эпохи")
            }
        }
        if kind == .recommender {
            if info.supports_pairwise_weight == true {
                try decimal("pairwise_weight", pairwiseWeight, "Вес парного BT не может быть отрицательным.") { $0 >= 0 }
            }
            if info.supports_dropout == true {
                try decimal("dropout", dropout, "Dropout должен быть от 0 до 1, не включая 1.") { (0..<1).contains($0) }
            }
            if info.supports_batch_size == true {
                try integer("batch_size", batchSize, "Размер батча")
                if body["batch_size"] == nil { body["batch_size"] = JSONValue(.int(info.defaultBatchSize)) }
            }
            if info.supports_ensemble_size == true {
                body["ensemble_size"] = JSONValue(.int(ensembleCount(info)))
            }
            if skipsOOF(info) {
                body["no_oof"] = JSONValue(.bool(true))
            } else if info.supports_tune_threshold == true {
                body["tune_threshold"] = JSONValue(.bool(tunesThreshold(info)))
            }
            if offline { body["offline"] = JSONValue(.bool(true)) }
        }
        if info.supports_external_embeddings == true && externalEmbeddings && !offline {
            body["external_embeddings"] = JSONValue(.bool(true))
        }
        return body
    }
}

private struct LaunchForm: View {
    let kind: ModelKind
    let info: TrainingInfo
    @Binding var settings: LaunchSettings
    @Environment(\.horizontalSizeClass) private var sizeClass
    @Environment(\.dynamicTypeSize) private var typeSize

    private var stacked: Bool { sizeClass == .compact || typeSize.isAccessibilitySize }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Grid(alignment: .leading, horizontalSpacing: 14, verticalSpacing: stacked ? 12 : 8) {
                field("Скорость обучения", $settings.learningRate, info.supports_learning_rate)
                if kind == .xy {
                    field("Эпохи X", $settings.epochsX, info.supports_epochs)
                    field("Эпохи Y", $settings.epochsY, info.supports_epochs)
                } else {
                    field("Эпохи", $settings.epochs, info.supports_epochs)
                    field("Вес парного BT", $settings.pairwiseWeight, info.supports_pairwise_weight)
                    field("Dropout", $settings.dropout, info.supports_dropout)
                    field("Размер батча", $settings.batchSize, info.supports_batch_size,
                          prompt: String(info.defaultBatchSize))
                    if info.supports_ensemble_size == true {
                        formRow("Ансамбль (MLP)") {
                            Picker("Ансамбль (MLP)", selection: Binding(
                                get: { settings.ensembleCount(info) },
                                set: { settings.ensembleSize = $0 }
                            )) {
                                ForEach([1, 3, 5, 7], id: \.self) { size in Text(String(size)).tag(size) }
                            }
                            .labelsHidden()
                            .higSegmentedPicker()
                        }
                    }
                }
            }
            Divider()
            if kind == .recommender {
                Toggle("Без OOF-фолдов (быстрое обучение)", isOn: $settings.noOOF)
                    .disabled(info.supports_no_oof != true)
                if info.supports_tune_threshold == true {
                    Toggle("Подбор порога (OOF)", isOn: Binding(
                        get: { settings.tunesThreshold(info) },
                        set: { settings.tuneThreshold = $0 }
                    ))
                    .disabled(settings.skipsOOF(info))
                }
                Toggle("Офлайн-режим", isOn: $settings.offline)
            }
            Toggle("Использовать MonEmbedDB", isOn: $settings.externalEmbeddings)
                .disabled(info.supports_external_embeddings != true || settings.offline)
            Text(settings.offline ? "В офлайн-режиме MonEmbedDB не используется."
                 : "MonEmbedDB отдаёт готовые эмбеддинги. Недостающие вычисляются локально.")
                .font(.caption)
                .foregroundStyle(HIGColor.detailText)
                .fixedSize(horizontal: false, vertical: true)
        }
        .multilineTextAlignment(.leading)
    }

    @ViewBuilder private func formRow<Control: View>(_ label: String, @ViewBuilder control: () -> Control) -> some View {
        if stacked {
            VStack(alignment: .leading, spacing: 5) {
                Text(label).font(.subheadline).fixedSize(horizontal: false, vertical: true)
                control().frame(maxWidth: .infinity)
            }
        } else {
            GridRow(alignment: .firstTextBaseline) {
                Text(label)
                control().frame(maxWidth: 180)
            }
        }
    }

    private func field(_ label: String, _ value: Binding<String>, _ supported: Bool?,
                       prompt: String = "По умолчанию") -> some View {
        formRow(label) {
            TextField(label, text: value, prompt: Text(prompt).foregroundStyle(HIGColor.detailText))
                .labelsHidden()
                .accessibilityLabel(label)
                .textFieldStyle(.roundedBorder)
                .monospacedDigit()
        }
        .disabled(supported != true)
    }
}

// MARK: - Checkpoint metrics

private typealias MetricValues = [String: JSONValue.AnySendable]

private struct MetricSplit {
    let title: String
    let values: MetricValues

    init?(_ key: String, _ title: String, metrics: [String: JSONValue]) {
        self.title = title
        if let split = metrics[key]?.objectValue, !split.isEmpty {
            values = split
        } else if let axes = metrics[key + "_mae"]?.objectValue {
            var split = MetricValues()
            split["mae_x"] = axes["x"]
            split["mae_y"] = axes["y"]
            values = split
        } else {
            return nil
        }
    }

    var slices: [(String, MetricValues)] {
        var result: [(String, MetricValues)] = []
        if case let .object(positive) = values["positive_xy"] {
            result.append(("X > 0, Y > 0", positive))
        }
        if case let .object(ratings) = values["by_rating"] {
            let order = ["general", "sensitive", "questionable", "explicit"]
            for key in order + ratings.keys.filter({ !order.contains($0) }).sorted() {
                if case let .object(slice) = ratings[key] { result.append((key, slice)) }
            }
        }
        return result
    }
}

private struct Metric {
    let title: String
    let key: String
    let percent: Bool

    init(_ title: String, _ key: String, percent: Bool = false) {
        self.title = title
        self.key = key
        self.percent = percent
    }

    func formatted(_ values: MetricValues) -> String {
        if key.hasPrefix("rank_import_") {
            let subKey = String(key.dropFirst("rank_import_".count))
            guard case let .object(corr) = values["rank_import_correlation"],
                  let raw = corr[subKey],
                  let value = JSONValue(raw).doubleValue, value.isFinite else {
                return "—"
            }
            return value.formatted(.number.precision(.fractionLength(0...3)))
        }
        if key == "severe_inversion_rate" {
            let directPairs: JSONValue.AnySendable? = {
                if case let .object(obj) = values["pairwise_accuracy"] { return obj["severe_inversion_rate"] }
                return nil
            }()
            let anchorPairs: JSONValue.AnySendable? = {
                if case let .object(obj) = values["anchor_pairwise_accuracy"] { return obj["severe_inversion_rate"] }
                return nil
            }()
            guard let raw = directPairs ?? anchorPairs, let value = JSONValue(raw).doubleValue, value.isFinite else {
                return "—"
            }
            return value.formatted(.percent.precision(.fractionLength(0...1)))
        }
        guard var raw = values[key] else { return "—" }
        if case let .object(nested) = raw {
            let nestedKey = (key == "precision_at_k" || key == "ndcg_at_k" || key == "reliable_ndcg_at_k")
                ? "50" : "accuracy"
            raw = nested[nestedKey] ?? .null
        }
        guard let value = JSONValue(raw).doubleValue, value.isFinite else { return "—" }
        if percent { return value.formatted(.percent.precision(.fractionLength(0...1))) }
        if key == "bias" {
            return value.formatted(.number.sign(strategy: .always(includingZero: false)).precision(.fractionLength(3)))
        }
        return value.formatted(.number.precision(.fractionLength(0...3)))
    }

    static let main = [
        Metric("Изображения", "images"), Metric("MAE X", "mae_x"), Metric("MAE Y", "mae_y"),
        Metric("MAE", "mae"), Metric("RMSE", "rmse"), Metric("MedAE", "median_ae"),
        Metric("P90", "p90_ae"), Metric("R²", "r2"), Metric("Bias", "bias"),
        Metric("Spearman (все)", "spearman"),
        Metric("Spearman (сыгравшие ≥1)", "compared_spearman"),
        Metric("Spearman (≥3 боёв)", "reliable_spearman"),
        Metric("Kendall (≥3 боёв)", "reliable_kendall"),
        Metric("NDCG@50 (≥3 боёв)", "reliable_ndcg_at_k"),
        Metric("Top-10% overlap", "top10_overlap", percent: true),
        Metric("Spearman внутри импорта", "pos_compared_spearman"),
        Metric("Spearman ≥3 внутри импорта", "pos_reliable_spearman"),
        Metric("Парная точность", "pairwise_accuracy", percent: true),
        Metric("Парная против якорей (Val)", "anchor_pairwise_accuracy", percent: true),
        Metric("Парная внутри фолда (OOF)", "within_fold_pairwise_accuracy", percent: true),
        Metric("Парная уверенные (|ΔElo|≥100)", "confident_pairwise_accuracy", percent: true),
        Metric("Парная внутри импорта", "pos_pairwise_accuracy", percent: true),
        Metric("Грубые инверсии (≥20% ранга)", "severe_inversion_rate", percent: true),
        Metric("Корреляция Rank ↔ Import (Spearman)", "rank_import_spearman"),
        Metric("Корреляция Rank ↔ Import (Pearson)", "rank_import_pearson"),
        Metric("Rank ↔ Import внутри импорта", "rank_import_pos_spearman"),
        Metric("Rank ↔ Import среди сыгравших", "rank_import_played_spearman"),
        Metric("ROC-AUC", "roc_auc"), Metric("AP", "average_precision"), Metric("BalAcc", "balanced_accuracy"),
        Metric("F1", "f1"), Metric("Precision", "precision"), Metric("Recall", "recall"),
        Metric("Специфичность", "specificity"),
        Metric("P@50", "precision_at_k"), Metric("NDCG@50 (импорт)", "ndcg_at_k"),
        Metric("В зоне сомнения", "uncertain_share", percent: true),
        Metric("Auto-Precision", "auto_precision"), Metric("Auto-Recall", "auto_recall"),
        Metric("Доля автоошибок", "auto_error_rate", percent: true), Metric("MAE сыгравших", "compared_mae"),
    ]

    static let slice = [
        Metric("N", "images"), Metric("MAE", "mae"), Metric("ROC-AUC", "roc_auc"),
        Metric("BalAcc", "balanced_accuracy"), Metric("Prec", "precision"), Metric("Rec", "recall"),
    ]
}

private struct TrainingMetrics: View {
    private let isExpanded: Binding<Bool>
    private let headers: [String]
    private let main: [[String]]
    private let sliceHeaders: [String]
    private let slices: [[String]]

    @Environment(\.dynamicTypeSize) private var typeSize
    @ScaledMetric(relativeTo: .caption) private var columnWidth: CGFloat = 88

    init(metrics: [String: JSONValue], architecture: String?, isExpanded: Binding<Bool>) {
        self.isExpanded = isExpanded
        let splits = [("validation", "Валидация"), ("train", "Обучение"), ("oof", "OOF")].compactMap {
            MetricSplit($0.0, $0.1, metrics: metrics)
        }
        let direct = architecture?.localizedCaseInsensitiveContains("BCE") == true
        let absoluteOnlyKeys: Set<String> = ["mae", "rmse", "median_ae", "p90_ae", "r2", "bias", "compared_mae"]
        headers = ["Метрика"] + splits.map(\.title)
        main = Metric.main.compactMap { metric in
            if direct && absoluteOnlyKeys.contains(metric.key) { return nil }
            let cells = splits.map { metric.formatted($0.values) }
            guard cells.contains(where: { $0 != "—" }) else { return nil }
            let name = !direct && metric.key == "auto_precision" ? "Auto-Precision вне зоны сомнения" : metric.title
            return [name] + cells
        }
        let columns = Metric.slice.filter { !direct || $0.key != "mae" }
        sliceHeaders = ["Срез"] + columns.map(\.title)
        slices = splits.flatMap { split in
            split.slices.compactMap { name, values -> [String]? in
                let cells = columns.map { $0.formatted(values) }
                guard cells.contains(where: { $0 != "—" }) else { return nil }
                return ["\(split.title) · \(name)"] + cells
            }
        }
    }

    var body: some View {
        if !main.isEmpty || !slices.isEmpty {
            DisclosureGroup(isExpanded: isExpanded) {
                VStack(alignment: .leading, spacing: 12) {
                    if !main.isEmpty { adaptiveTable(headers, rows: main) }
                    if !slices.isEmpty {
                        Text("Срезы по оценкам и рейтингу").font(.headline)
                        adaptiveTable(sliceHeaders, rows: slices)
                    }
                }
                .padding(.vertical, 8)
            } label: {
                Text(typeSize.isAccessibilitySize ? "Метрики модели" : "Метрики активной модели")
                    .modifier(TrainingActionInk(disclosureLabel: true))
                    .accessibilityLabel("Метрики активной модели")
                    .multilineTextAlignment(.leading)
                    .fixedSize(horizontal: false, vertical: true)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    #if os(iOS)
                    .frame(minHeight: 44)
                    #endif
                    .contentShape(Rectangle())
            }
        }
    }

    private func adaptiveTable(_ titles: [String], rows: [[String]]) -> some View {
        ViewThatFits(in: .horizontal) {
            table(titles, rows: rows).fixedSize(horizontal: true, vertical: false)
            VStack(alignment: .leading, spacing: 10) {
                ForEach(rows.indices, id: \.self) { index in
                    if index != 0 { Divider() }
                    let row = rows[index]
                    VStack(alignment: .leading, spacing: 5) {
                        Text(row[0]).font(.callout.weight(.medium))
                            .fixedSize(horizontal: false, vertical: true)
                        compactValues(row, titles: titles)
                    }
                    .accessibilityElement(children: .ignore)
                    .accessibilityAddTraits(.isStaticText)
                    .accessibilityLabel(rowLabel(row, titles: titles))
                }
            }
            .textSelection(.enabled)
        }
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    private func compactValues(_ row: [String], titles: [String]) -> some View {
        let large = typeSize.isAccessibilitySize
        let column = GridItem(large ? .flexible() : .adaptive(minimum: columnWidth), alignment: .topLeading)
        return LazyVGrid(columns: [column], alignment: .leading, spacing: large ? 4 : 6) {
            ForEach(1..<titles.count, id: \.self) { i in
                let label = Text(titles[i]).font(.caption).foregroundStyle(HIGColor.detailText)
                let value = Text(row[i]).font(.callout.monospacedDigit())
                let stacked = VStack(alignment: .leading, spacing: 2) {
                    label
                    value
                }
                .fixedSize(horizontal: false, vertical: true)
                if large {
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            label.fixedSize()
                            Spacer(minLength: 0)
                            value.fixedSize()
                        }
                        stacked
                    }
                } else {
                    stacked
                }
            }
        }
    }

    private func rowLabel(_ row: [String], titles: [String]) -> String {
        let values = titles.indices.dropFirst().map { column in
            let value = row[column] == "—" ? "нет данных" : row[column]
            return "\(titles[column]) \(value)"
        }
        return ([row[0]] + values).joined(separator: ", ")
    }

    private func table(_ titles: [String], rows: [[String]]) -> some View {
        Grid(alignment: .trailing, horizontalSpacing: 12, verticalSpacing: 6) {
            GridRow {
                ForEach(titles.indices, id: \.self) { column in
                    Text(titles[column])
                        .font(.caption.weight(.semibold))
                        .foregroundStyle(HIGColor.detailText)
                        .gridColumnAlignment(column == 0 ? .leading : .trailing)
                }
            }
            Divider().gridCellUnsizedAxes(.horizontal)
            ForEach(rows.indices, id: \.self) { index in
                GridRow(alignment: .firstTextBaseline) {
                    ForEach(titles.indices, id: \.self) { column in
                        Text(rows[index][column])
                            .frame(maxWidth: column == 0 ? .infinity : nil, alignment: .leading)
                            .fixedSize(horizontal: column != 0, vertical: true)
                    }
                }
                .accessibilityElement(children: .ignore)
                .accessibilityAddTraits(.isStaticText)
                .accessibilityLabel(rowLabel(rows[index], titles: titles))
            }
        }
        .font(.callout.monospacedDigit())
        .textSelection(.enabled)
    }
}

// MARK: - Live journal

private struct TrainingLog: View {
    let lines: [String]
    @Environment(AppState.self) private var appState
    @ScaledMetric(relativeTo: .caption) private var logHeight: CGFloat = 184
    @Binding var follow: Bool

    var body: some View {
        let text = lines.joined(separator: "\n")
        VStack(alignment: .leading, spacing: 8) {
            ViewThatFits(in: .horizontal) {
                HStack(spacing: 16) { logActions(text) }.fixedSize()
                VStack(alignment: .leading, spacing: 8) { logActions(text) }
            }
            #if os(macOS)
            .controlSize(.small)
            #endif
            ScrollViewReader { reader in
                ScrollView {
                    VStack(alignment: .leading, spacing: 0) {
                        Text(text)
                            .font(.system(.caption, design: .monospaced))
                            .textSelection(.enabled)
                            .fixedSize(horizontal: false, vertical: true)
                        Color.clear.frame(height: 1).id("end")
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(10)
                }
                .frame(height: min(logHeight, 360))
                .defaultScrollAnchor(.bottom, for: .initialOffset)
                .background(HIGColor.windowBackground, in: RoundedRectangle(cornerRadius: 8))
                .onChange(of: text, initial: true) {
                    if follow { reader.scrollTo("end", anchor: .bottom) }
                }
                .onChange(of: follow) {
                    if follow { reader.scrollTo("end", anchor: .bottom) }
                }
            }
        }
        .padding(.top, 8)
    }

    @ViewBuilder private func logActions(_ text: String) -> some View {
        Toggle("Прокручивать вниз", isOn: $follow)
        Button {
            HIGClipboard.copy(text)
            appState.showToast("Журнал скопирован", symbol: "doc.on.doc")
        } label: {
            Label("Скопировать", systemImage: "doc.on.doc")
                #if os(iOS)
                .frame(minHeight: 44)
                .contentShape(Rectangle())
                #endif
        }
        .accessibilityLabel("Скопировать журнал")
        .modifier(TrainingActionInk())
    }
}

// MARK: - Logarithmic loss chart

private struct LossPoint: Decodable, Sendable {
    let epoch: Int
    let loss: Double

    init(from decoder: Decoder) throws {
        var pair = try decoder.unkeyedContainer()
        epoch = try pair.decode(Int.self)
        loss = try pair.decode(Double.self)
    }
}

private struct TrainingLossSeries: Decodable, Sendable {
    let label, metric: String
    let planned_epochs: Int?
    let points: [LossPoint]

    var stage: LossStage {
        if label.localizedCaseInsensitiveContains("подбор эпох") { return .tuning }
        if label.hasPrefix("OOF, ") { return .fold }
        if label.hasPrefix("Итоговая модель") || label.hasPrefix("MLP ") { return .final }
        return .other
    }

    var group: String {
        label.components(separatedBy: " · ").last ?? label
    }
}

private enum LossStage: String, CaseIterable {
    case fold = "OOF"
    case tuning = "Подбор эпох"
    case other = "Другие этапы"
    case final = "Итоговая модель"

    var stroke: StrokeStyle {
        let dash: [CGFloat] = switch self {
        case .final: []
        case .fold: [2, 5]
        case .tuning: [6, 4]
        case .other: [4, 4]
        }
        return StrokeStyle(lineWidth: self == .final ? 2.4 : 1.4, lineCap: .round, lineJoin: .round, dash: dash)
    }
}

private struct LossChart: View {
    let series: [TrainingLossSeries]
    @Environment(\.colorScheme) private var colorScheme
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @ScaledMetric(relativeTo: .caption) private var plotHeight: CGFloat = 210
    @ScaledMetric(relativeTo: .caption) private var legendWidth: CGFloat = 96

    var body: some View {
        if let latest = series.last(where: { !$0.points.isEmpty }), let point = latest.points.last {
            let plan = latest.stage == .tuning ? nil : latest.planned_epochs
            let epoch = "\(point.epoch)" + (plan.map { " из\u{00A0}\($0)" } ?? "")
            let compactEpoch = "\(point.epoch)" + (plan.map { "/\($0)" } ?? "")
            VStack(alignment: .leading, spacing: 8) {
                Divider()
                chartHeader(loss: point.loss)
                chartCaption(latest, epoch: epoch, compactEpoch: compactEpoch)
                Canvas { context, size in
                    draw(in: &context, size: size, latest: latest)
                }
                .frame(height: min(plotHeight, 360))
                .accessibilityElement(children: .ignore)
                .accessibilityAddTraits(.isImage)
                .accessibilityLabel("Функция потерь по эпохам, логарифмическая шкала. \(latest.label), эпоха \(epoch), \(lossLabel(point.loss))")
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 14) { legend }.fixedSize()
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: legendWidth), alignment: .leading)],
                              alignment: .leading, spacing: 6) { legend }
                }
                .font(.caption)
                .foregroundStyle(HIGColor.detailText)
            }
        }
    }

    private func chartCaption(_ curve: TrainingLossSeries, epoch: String, compactEpoch: String) -> some View {
        let details = "\(curve.label) · \(curve.metric)"
        let stacked = details.replacingOccurrences(of: " · ", with: "\n")
        let caption = "\(details) · эпоха \(epoch)"
        return ViewThatFits(in: .horizontal) {
            Text(caption).fixedSize()
            Text("\(details)\nЭпоха \(epoch)").fixedSize()
            Text("\(stacked)\nЭпоха \(compactEpoch)").fixedSize(horizontal: false, vertical: true)
        }
        .font(.callout.monospacedDigit())
        .foregroundStyle(HIGColor.detailText)
        .accessibilityLabel(caption)
    }

    private func chartHeader(loss: Double) -> some View {
        let value = Text(lossLabel(loss))
            .font(.title3.monospacedDigit().weight(.semibold))
            .contentTransition(reduceMotion ? .identity : .numericText())
            .animation(reduceMotion ? nil : HIGMotion.snappy, value: loss)
        let title = Text("Функция потерь").font(.headline)
        let fullScale = Text("Логарифмическая шкала").font(.caption).foregroundStyle(HIGColor.detailText)
        return ViewThatFits(in: .horizontal) {
            HStack(alignment: .firstTextBaseline, spacing: 10) {
                title.fixedSize()
                fullScale.fixedSize()
                Spacer(minLength: 0)
                value.fixedSize()
            }
            VStack(alignment: .leading, spacing: 4) {
                ViewThatFits(in: .horizontal) {
                    HStack(alignment: .firstTextBaseline) {
                        title.fixedSize()
                        Spacer(minLength: 8)
                        value.fixedSize()
                    }
                    VStack(alignment: .leading) {
                        title
                        value
                    }
                }
                ViewThatFits(in: .horizontal) {
                    fullScale.fixedSize()
                    Text("Лог. шкала").font(.caption).foregroundStyle(HIGColor.detailText)
                        .accessibilityLabel("Логарифмическая шкала")
                }
            }
        }
    }

    @ViewBuilder private var legend: some View {
        ForEach(LossStage.allCases.reversed(), id: \.self) { stage in
            let curves = series.filter { $0.stage == stage }
            if let first = curves.first {
                if stage == .final && curves.count > 1 {
                    Text(stage.rawValue).fontWeight(.medium)
                    ForEach(curves, id: \.label) { curve in
                        key(curve, label: curve.group)
                    }
                } else {
                    key(first, label: stage.rawValue)
                }
            }
        }
    }

    private func finalIndex(_ curve: TrainingLossSeries) -> Int {
        series.prefix { $0.label != curve.label }.count { $0.stage == .final }
    }

    private func color(for curve: TrainingLossSeries) -> Color {
        switch curve.stage {
        case .fold: return HIGColor.detailText.opacity(0.82)
        case .tuning, .other: return HIGColor.detailText
        case .final:
            // A user accent can be identical to one of the other series.
            let colors: [Color] = [.blue, .teal, .orange, .purple, .green, .indigo, .brown]
            let color = colors[finalIndex(curve) % colors.count]
            return colorScheme == .light ? color.mix(with: .black, by: 0.24) : color
        }
    }

    private func stroke(for curve: TrainingLossSeries) -> StrokeStyle {
        var style = curve.stage.stroke
        guard curve.stage == .final else { return style }
        let index = finalIndex(curve)
        switch index {
        case 0: break
        case 1: style.dash = [9, 5]
        case 2: style.dash = [9, 4, 2, 4]
        default: style.dash = [CGFloat(index * 2), 4, 2, 4, 2, 4]
        }
        return style
    }

    private func key(_ curve: TrainingLossSeries, label: String) -> some View {
        HStack(spacing: 5) {
            Canvas { context, size in
                var path = Path()
                path.move(to: CGPoint(x: 1, y: size.height / 2))
                path.addLine(to: CGPoint(x: size.width - 1, y: size.height / 2))
                context.stroke(path, with: .color(color(for: curve)), style: stroke(for: curve))
            }
            .frame(width: 24, height: 8)
            Text(label).fixedSize(horizontal: false, vertical: true)
        }
        .accessibilityElement(children: .ignore)
        .accessibilityAddTraits(.isStaticText)
        .accessibilityLabel(legendLabel(curve, label: label))
    }

    private func legendLabel(_ curve: TrainingLossSeries, label: String) -> String {
        guard curve.stage == .final, let point = curve.points.last else { return label }
        return "\(label), эпоха \(point.epoch), значение функции потерь \(lossLabel(point.loss))"
    }

    private func lossLabel(_ value: Double) -> String {
        if value > 0 && (value < 0.0001 || value >= 10_000) {
            return value.formatted(.number.notation(.scientific).precision(.significantDigits(3)))
        }
        return value.formatted(.number.precision(.significantDigits(1...5)))
    }

    private func logTicks(low: Double, high: Double) -> [Double] {
        let span = high - low
        if span >= 2 {
            let step = ceil(span / 6)
            return Array(stride(from: ceil(low / step) * step, through: high, by: step))
        }
        let ticks = (Int(floor(low))...Int(floor(high))).flatMap { power in
            [1.0, 2.0, 5.0].map { Double(power) + log10($0) }
        }.filter { (low...high).contains($0) }
        if ticks.count >= 3 { return ticks }
        // Use round labels for a short run that stays within one decade.
        let lower = pow(10, low), upper = pow(10, high)
        let target = (upper - lower) / 5
        let unit = pow(10, floor(log10(target)))
        if unit.isFinite, unit > 0 {
            let step = ([1.0, 2, 5, 10].first { $0 * unit >= target } ?? 10) * unit
            let first = ceil(lower / step) * step
            return (0...5).map { first + Double($0) * step }
                .filter { $0 > 0 && $0 <= upper }.map { log10($0) }
        }
        return (0...4).map { low + span * Double($0) / 4 }
    }

    private func epochTicks(last: Int, intervals: Int) -> [Int] {
        guard last > 1 else { return [1] }
        guard intervals > 1 else { return [1, last] }
        if last <= intervals + 1 { return Array(1...last) }
        let target = Double(last - 1) / Double(intervals)
        let unit = pow(10, floor(log10(target)))
        let step = Int(([1.0, 2, 5, 10].first { $0 * unit >= target } ?? 10) * unit)
        let minDelta = max(1, Int(ceil(Double(step) * 0.6)))
        let interior = stride(from: step, to: last, by: step).filter { $0 - 1 >= minDelta && last - $0 >= minDelta }
        return [1] + interior + [last]
    }

    private func draw(in context: inout GraphicsContext, size: CGSize, latest: TrainingLossSeries) {
        var maxEpoch = 1
        var low = Double.infinity
        var high = -Double.infinity
        var hasZero = false
        for curve in series {
            maxEpoch = max(maxEpoch, curve.planned_epochs ?? 1, curve.points.last?.epoch ?? 1)
            for point in curve.points {
                if point.loss == 0 { hasZero = true }
                guard point.loss > 0 else { continue }
                let exponent = log10(point.loss)
                low = min(low, exponent)
                high = max(high, exponent)
            }
        }
        let hasPositive = low.isFinite
        if !hasPositive {
            low = -1
            high = 0
        }
        let padding = max(0.05, (high - low) * 0.08)
        low -= padding
        high += padding

        func tick(_ text: String) -> Text {
            Text(text).font(.caption.monospacedDigit()).foregroundStyle(HIGColor.detailText)
        }
        func measure(_ text: String) -> CGSize {
            context.resolve(tick(text)).measure(in: CGSize(width: CGFloat.greatestFiniteMagnitude,
                                                            height: CGFloat.greatestFiniteMagnitude))
        }
        let ticks = hasPositive ? logTicks(low: low, high: high) : []
        let epochSize = measure(String(maxEpoch))
        let lineHeight = epochSize.height
        let labelWidth = ticks.map { measure(lossLabel(pow(10, $0))).width }.max() ?? measure("0").width
        let left = max(labelWidth + 8, measure("1").width / 2 + 5)
        let right = size.width - max(6, epochSize.width / 2 + 2)
        let top = lineHeight / 2 + 4
        let bottom = size.height - 2 * lineHeight - 12
        // Zero cannot be mapped through log10. Reserve a separate baseline when needed.
        let logBottom = bottom - (hasZero ? lineHeight + 5 : 0)
        guard right > left, logBottom > top else { return }
        func x(_ epoch: Int) -> CGFloat {
            left + CGFloat(epoch - 1) / CGFloat(max(1, maxEpoch - 1)) * (right - left)
        }
        func position(_ point: LossPoint) -> CGPoint {
            let y = point.loss > 0
                ? logBottom - (log10(point.loss) - low) / (high - low) * (logBottom - top) : bottom
            return CGPoint(x: x(point.epoch), y: y)
        }
        var grid = Path()
        if hasPositive {
            var lastLabelY = CGFloat.infinity
            for exponent in ticks {
                let fraction = (exponent - low) / (high - low)
                let y = logBottom - fraction * (logBottom - top)
                let value = pow(10, exponent)
                guard value.isFinite && value > 0, lastLabelY - y >= lineHeight + 3 else { continue }
                lastLabelY = y
                grid.move(to: CGPoint(x: left, y: y))
                grid.addLine(to: CGPoint(x: right, y: y))
                context.draw(tick(lossLabel(value)), at: CGPoint(x: left - 8, y: y), anchor: .trailing)
            }
        }
        if hasZero {
            grid.move(to: CGPoint(x: left, y: bottom))
            grid.addLine(to: CGPoint(x: right, y: bottom))
            context.draw(tick("0"), at: CGPoint(x: left - 8, y: bottom), anchor: .trailing)
        }
        let spacing = max(50, epochSize.width + 12)
        let intervals = min(8, max(1, Int((right - left) / spacing)))
        let minEpochGap = epochSize.width + 6
        let lastX = x(maxEpoch)
        var lastDrawnX = -CGFloat.infinity
        for epoch in epochTicks(last: maxEpoch, intervals: intervals) {
            let px = x(epoch)
            let isFirst = epoch == 1
            let isLast = epoch == maxEpoch
            if !isFirst {
                guard px - lastDrawnX >= minEpochGap else { continue }
                if !isLast {
                    guard lastX - px >= minEpochGap else { continue }
                }
            }
            lastDrawnX = px
            grid.move(to: CGPoint(x: px, y: top))
            grid.addLine(to: CGPoint(x: px, y: bottom))
            context.draw(tick(String(epoch)), at: CGPoint(x: px, y: bottom + 6 + lineHeight / 2))
        }
        context.stroke(grid, with: .color(.secondary.opacity(0.24)), lineWidth: 0.6)
        context.draw(tick("Эпоха"), at: CGPoint(x: (left + right) / 2, y: size.height - lineHeight / 2 - 1))

        var latestDraw: (path: Path, end: CGPoint, curve: TrainingLossSeries)?
        for stage in LossStage.allCases {
            // Stroke the overlapping folds once to avoid an opaque band over the active curves.
            var auxiliary = Path()
            var auxiliaryDots: [(CGPoint, Color)] = []
            var foreground: [(path: Path, end: CGPoint, curve: TrainingLossSeries)] = []
            for curve in series where curve.stage == stage {
                guard let first = curve.points.first, let last = curve.points.last else { continue }
                var path = Path()
                path.move(to: position(first))
                for point in curve.points.dropFirst() { path.addLine(to: position(point)) }
                let end = position(last)
                if curve.label == latest.label {
                    latestDraw = (path, end, curve)
                } else if stage == .final {
                    foreground.append((path, end, curve))
                } else {
                    auxiliary.addPath(path)
                    if curve.points.count == 1 {
                        auxiliaryDots.append((end, color(for: curve)))
                    }
                }
            }
            if !auxiliary.isEmpty, let curve = series.first(where: { $0.stage == stage }) {
                context.stroke(auxiliary, with: .color(color(for: curve)), style: stage.stroke)
            }
            for (end, dotColor) in auxiliaryDots {
                let radius: CGFloat = 2.5
                let dot = CGRect(x: end.x - radius, y: end.y - radius, width: radius * 2, height: radius * 2)
                context.fill(Path(ellipseIn: dot), with: .color(dotColor))
            }
            for item in foreground {
                let curveColor = color(for: item.curve)
                context.stroke(item.path, with: .color(curveColor), style: stroke(for: item.curve))
                let radius: CGFloat = 2.5
                let dot = CGRect(x: item.end.x - radius, y: item.end.y - radius, width: radius * 2, height: radius * 2)
                context.fill(Path(ellipseIn: dot), with: .color(curveColor))
            }
        }
        if let active = latestDraw {
            let curveColor = color(for: active.curve)
            context.stroke(active.path, with: .color(curveColor), style: stroke(for: active.curve))
            let radius: CGFloat = 4
            let dot = CGRect(x: active.end.x - radius, y: active.end.y - radius, width: radius * 2, height: radius * 2)
            context.fill(Path(ellipseIn: dot), with: .color(curveColor))
        }
    }
}
