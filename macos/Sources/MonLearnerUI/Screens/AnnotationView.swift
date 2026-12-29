import MonLearnerCore
import SwiftUI

// MARK: - Rating API

private struct RatingPoint: Codable, Equatable, Sendable {
    let x: Double
    let y: Double

    var isValid: Bool { (-10...10).contains(x) && (-10...10).contains(y) }
}

private struct RatingPrediction: Decodable, Sendable {
    let x: Double?
    let y: Double?
}

private extension Axes {
    var manualRatingAxes: Axes {
        let xName = x.trimmingCharacters(in: .whitespacesAndNewlines)
        let yName = y.trimmingCharacters(in: .whitespacesAndNewlines)
        return Axes(
            x: ["", "x", "style", "import"].contains(xName.lowercased()) ? "Стиль" : xName,
            y: ["", "y", "quality", "rank"].contains(yName.lowercased()) ? "Качество" : yName
        )
    }
}

private struct RatedImage: Codable, Identifiable, Sendable {
    let image_id: String
    let md5: String
    let x: Double
    let y: Double
    let timestamp: String
    let phash: String?

    var id: String { "\(image_id)/\(md5)" }
    var point: RatingPoint { RatingPoint(x: x, y: y) }
    var thumbnail: String { "/api/map/thumbnail/\(id)" }
    var differenceText: String {
        // Avoid exposing binary subtraction artifacts in the badge.
        guard let a = Decimal(string: String(x)), let b = Decimal(string: String(y)) else {
            return ratingText(x - y)
        }
        return (a - b).description
    }
}

private struct RatingMap: Decodable, Sendable {
    let ratings: [RatedImage]
    let gallery_count: Int?
    let warning: String?
}

private struct RatingCount: Decodable, Sendable {
    let count: Int
}

private struct RatingEdit: Encodable, Sendable {
    let image_id: String
    let md5: String
    let x: Double
    let y: Double
    let changes: RatingPoint

    struct Reply: Decodable, Sendable {
        let count: Int
        let ratings: [RatedImage]
    }

    func save(using client: APIClient) async throws -> Reply {
        try await client.post("/api/rating-edit", body: ["entries": [self]])
    }
}

private struct AnnotationState: Decodable, Sendable {
    let url: String
    let gallery: String
    let galleries: [String]
    let query: String
    let configured: Bool
    let axes: Axes
    var count: Int
    var can_go_back: Bool
    let sfw: Bool
    let sfw_epoch: String
    let sfw_version: Int
    let annotation_prefetch: Bool
    let annotation_queue_by_image: Bool

    var parameters: [URLQueryItem] {
        [URLQueryItem(name: "query", value: query)]
    }

    var sfwParameters: [URLQueryItem] {
        [
            URLQueryItem(name: "sfw_epoch", value: sfw_epoch),
            URLQueryItem(name: "sfw_version", value: String(sfw_version)),
        ]
    }
}

private struct QueryProgress: Decodable, Sendable {
    let rated: Int
    let total: Int
}

private struct AuditMetrics: Decodable, Sendable {
    let sampled: Int
    let reviewed: Int
    let mae_x: Double?
    let mae_y: Double?
    let drift_x: Double?
    let drift_y: Double?
}

private struct AuditIdentity: Codable, Sendable {
    let source: String
    let position: Int
    let md5: String
    let original_timestamp: String
}

private struct AuditRating: Encodable, Sendable {
    let image_id: String
    let md5: String
    let x: Double
    let y: Double
    let review_timestamp: String
    let audit_identity: AuditIdentity
}

private struct NewRating: Encodable, Sendable {
    let image_id: String
    let md5: String
    let x: Double
    let y: Double
    let phash: String?
    let expected_unrated = true
}

private struct HistoryEntry: Sendable {
    let image_id: String
    let md5: String
    let gallery: String
    var cursor: String?

    var path: String { "/api/image/\(image_id)/\(md5)" }
    var query: [URLQueryItem] { [URLQueryItem(name: "gallery", value: gallery)] }
}

private struct RememberImage: Encodable, Sendable {
    struct Next: Encodable, Sendable {
        let image_id: String
        let md5: String
        let query: String
        let url: String
        let source_gallery: String
        let sfw_epoch: String
        let sfw_version: Int
    }

    let image_id: String
    let md5: String
    let gallery: String
    let point: RatingPoint?
    let sfw_epoch: String
    let sfw_version: Int
    let queued: Next?
}

// Keep only encoded bytes in the prefetch queue. Full-resolution pixels are needed for the loupe.
private struct AnnotationImage: Identifiable, Sendable {
    let id = UUID()
    let bytes: Data
    var entry: HistoryEntry
    let page: String?
    let phash: String?
    var lookup: Bool
    var saved: RatingPoint?
    let audit: AuditIdentity?
    let reviewTimestamp: String?
    let sfwVerified: Bool

    static func fetch(
        _ client: APIClient, _ path: String, query: [URLQueryItem] = [],
        scope: AnnotationState
    ) async throws -> Self {
        let (data, meta) = try await client.getData(path, query: query + scope.sfwParameters)
        try Task.checkCancellation()
        if meta.header("X-SFW-Epoch") != scope.sfw_epoch
            || meta.header("X-SFW-Version") != String(scope.sfw_version) {
            throw APIError(status: 409, message: "Режим SFW изменился.", code: "queue_scope")
        }
        guard let imageID = meta.header("X-Image-Id"), !imageID.isEmpty,
              let md5 = meta.header("X-Image-MD5"), !md5.isEmpty else {
            throw APIError(status: 200, message: "Сервер не передал ID и MD5 изображения.")
        }
        let gallery = meta.header("X-Image-Gallery") ?? ""
        let entry = HistoryEntry(
            image_id: imageID, md5: md5, gallery: gallery.removingPercentEncoding ?? gallery,
            cursor: meta.header("X-Image-Queue-Cursor")
        )
        var point: RatingPoint?
        if let x = meta.header("X-Rating-X").flatMap(Double.init),
           let y = meta.header("X-Rating-Y").flatMap(Double.init) {
            point = RatingPoint(x: x, y: y)
        }
        var audit: AuditIdentity?
        if path == "/api/blind-audit" {
            guard meta.header("X-Audit-Review") == "1", let raw = meta.header("X-Audit-Identity"),
                  let identity = try? JSONDecoder().decode(AuditIdentity.self, from: Data(raw.utf8)),
                  identity.md5 == md5, meta.header("X-Review-Timestamp") != nil else {
                throw APIError(status: 200, message: "Не удалось проверить данные контрольной выборки.")
            }
            audit = identity
        }
        return Self(
            bytes: data, entry: entry, page: meta.header("X-Image-Page"),
            phash: meta.header("X-Image-PHash"), lookup: meta.header("X-Image-MD5-Lookup") == "1",
            saved: audit == nil ? point : nil, audit: audit, reviewTimestamp: meta.header("X-Review-Timestamp"),
            sfwVerified: scope.sfw
        )
    }

    func nextParameters(_ state: AnnotationState, queue: [Self]) -> [URLQueryItem] {
        var items = state.parameters
        items.append(URLQueryItem(name: "previous", value: entry.image_id))
        items.append(URLQueryItem(name: "previous_gallery", value: entry.gallery))
        items.append(URLQueryItem(name: "exclude_previous", value: "1"))
        if let after = (queue.last ?? self).entry.cursor {
            items.append(URLQueryItem(name: "after", value: after))
        }
        for item in [self] + queue {
            let key = item.entry
            items.append(state.annotation_queue_by_image
                ? URLQueryItem(name: "exclude_image", value: "\(key.image_id):\(key.md5)")
                : URLQueryItem(name: "exclude_md5", value: key.md5))
        }
        return items
    }

    func remember(_ state: AnnotationState, next: Self?, client: APIClient) async throws {
        let queued = next.map {
            RememberImage.Next(
                image_id: $0.entry.image_id, md5: $0.entry.md5, query: state.query, url: state.url,
                source_gallery: state.gallery, sfw_epoch: state.sfw_epoch, sfw_version: state.sfw_version
            )
        }
        let body = RememberImage(
            image_id: entry.image_id, md5: entry.md5, gallery: entry.gallery, point: saved,
            sfw_epoch: state.sfw_epoch, sfw_version: state.sfw_version, queued: queued
        )
        let _: JSONValue = try await client.post("/api/previous", body: body, query: state.sfwParameters)
    }

    func decode() async throws -> CGImage {
        try Task.checkCancellation()
        guard let image = ImageCache.decode(data: bytes) else {
            throw APIError(status: 200, message: "Не удалось открыть изображение.")
        }
        return image
    }
}

// MARK: - Shared coordinate editor

private func ratingText(_ value: Double) -> String {
    if value == 0 { return "0" }
    let text = String(value)
    return text.hasSuffix(".0") ? String(text.dropLast(2)) : text
}

private func shortScore(_ value: Double?) -> String {
    value?.formatted(.number.precision(.fractionLength(0...2))) ?? "—"
}

private struct RatingDraft {
    var x: String
    var y: String

    init(_ point: RatingPoint? = nil) {
        x = point.map { ratingText($0.x) } ?? ""
        y = point.map { ratingText($0.y) } ?? ""
    }

    static func number(_ text: String) -> Double? {
        Double(text.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: ",", with: "."))
    }

    var point: RatingPoint? {
        guard let x = Self.number(x), let y = Self.number(y) else { return nil }
        let result = RatingPoint(x: x, y: y)
        return result.isValid ? result : nil
    }
}

private struct RatingFields: View {
    @Binding var draft: RatingDraft
    let focusedAxis: FocusState<String?>.Binding

    var body: some View {
        VStack(spacing: 5) {
            HStack(spacing: 14) {
                field("X", text: $draft.x, other: $draft.y)
                field("Y", text: $draft.y, other: $draft.x)
            }
            if draft.point == nil && (!draft.x.isEmpty || !draft.y.isEmpty) {
                Text("Введите обе координаты от −10 до +10.")
                    .font(.caption).foregroundStyle(.orange)
            }
        }
    }

    private func field(_ axis: String, text: Binding<String>, other: Binding<String>) -> some View {
        HStack(spacing: 5) {
            Text(axis).font(.headline)
            TextField(axis, text: Binding(
                get: { text.wrappedValue },
                set: { value in
                    text.wrappedValue = value
                    if other.wrappedValue.isEmpty && !value.isEmpty { other.wrappedValue = "0" }
                }
            ), prompt: Text("0"))
            .focused(focusedAxis, equals: axis)
            .multilineTextAlignment(.trailing)
            .monospacedDigit()
            .textFieldStyle(.roundedBorder)
            Stepper(axis, onIncrement: { step(0.5, text: text, other: other) },
                    onDecrement: { step(-0.5, text: text, other: other) })
                .labelsHidden()
        }
    }

    private func step(_ delta: Double, text: Binding<String>, other: Binding<String>) {
        let value = RatingDraft.number(text.wrappedValue) ?? 0
        text.wrappedValue = ratingText(min(10, max(-10, value + delta)))
        if other.wrappedValue.isEmpty { other.wrappedValue = "0" }
    }
}

private struct RatingRay: Shape {
    var x: Double
    var y: Double

    var animatableData: AnimatablePair<Double, Double> {
        get { AnimatablePair(x, y) }
        set { x = newValue.first; y = newValue.second }
    }

    func path(in rect: CGRect) -> Path {
        var path = Path()
        path.move(to: CGPoint(x: rect.midX, y: rect.midY))
        path.addLine(to: CGPoint(x: rect.width * (x + 10) / 20, y: rect.height * (10 - y) / 20))
        return path
    }
}

private struct RatingPlane: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Environment(\.displayScale) private var scale
    @Binding var draft: RatingDraft
    let axes: Axes
    let modelPoint: RatingPoint?

    var body: some View {
        GeometryReader { proxy in
            let size = proxy.size
            ZStack {
                Canvas { context, bounds in
                    for index in 0...20 {
                        let x = (bounds.width * CGFloat(index) / 20 * scale).rounded() / scale
                        let y = (bounds.height * CGFloat(index) / 20 * scale).rounded() / scale
                        var lines = Path()
                        lines.move(to: CGPoint(x: x, y: 0))
                        lines.addLine(to: CGPoint(x: x, y: bounds.height))
                        lines.move(to: CGPoint(x: 0, y: y))
                        lines.addLine(to: CGPoint(x: bounds.width, y: y))
                        let alpha = index == 10 ? 0.6 : (index % 5 == 0 ? 0.3 : 0.14)
                        context.stroke(lines, with: .color(.secondary.opacity(alpha)),
                                       lineWidth: index == 10 ? 1 : 1 / scale)
                    }
                }
                .background(HIGColor.controlBackground)
                .clipShape(RoundedRectangle(cornerRadius: 8))
                .overlay { RoundedRectangle(cornerRadius: 8).strokeBorder(.secondary.opacity(0.25)) }
                axisLabels(size)
                if let modelPoint {
                    Rectangle().fill(.blue)
                        .overlay { Rectangle().strokeBorder(HIGColor.controlBackground, lineWidth: 1.5) }
                        .frame(width: 12, height: 12)
                        .rotationEffect(.degrees(45))
                        .position(location(modelPoint, size))
                }
                if let point = draft.point {
                    RatingRay(x: point.x, y: point.y)
                        .stroke(Color.accentColor.opacity(0.65), lineWidth: 1.5)
                    Circle().fill(Color.accentColor)
                        .overlay { Circle().strokeBorder(HIGColor.controlBackground, lineWidth: 2) }
                        .frame(width: 15, height: 15)
                        .position(location(point, size))
                }
            }
            .animation(reduceMotion ? nil : HIGMotion.snappy, value: draft.point)
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0).onChanged { event in
                guard size.width > 0, size.height > 0 else { return }
                func coordinate(_ raw: Double) -> Double {
                    (min(10, max(-10, raw)) * 100).rounded() / 100
                }
                withTransaction(\.disablesAnimations, true) {
                    draft = RatingDraft(RatingPoint(
                        x: coordinate(event.location.x / size.width * 20 - 10),
                        y: coordinate(10 - event.location.y / size.height * 20)
                    ))
                }
            }.onEnded { _ in
                HIGHaptics.selection()
            })
        }
        .aspectRatio(1, contentMode: .fit)
        .accessibilityElement(children: .ignore)
        .accessibilityLabel("Плоскость оценок. X — \(axes.x), Y — \(axes.y)")
        .accessibilityValue("X \(shortScore(draft.point?.x)), Y \(shortScore(draft.point?.y))")
    }

    private func location(_ point: RatingPoint, _ size: CGSize) -> CGPoint {
        CGPoint(x: size.width * (10 + min(10, max(-10, point.x))) / 20,
                y: size.height * (10 - min(10, max(-10, point.y))) / 20)
    }

    private func axisLabels(_ size: CGSize) -> some View {
        Group {
            Text(axes.y).frame(width: size.width * 0.41, alignment: .leading)
                .position(x: size.width * 0.73, y: 13)
            Text(axes.x).frame(width: size.width * 0.41, alignment: .trailing)
                .position(x: size.width * 0.77, y: size.height / 2 - 13)
            Text("+10").position(x: size.width / 2 - 19, y: 13)
            Text("−10").position(x: size.width / 2 - 19, y: size.height - 13)
            Text("−10").position(x: 20, y: size.height / 2 + 13)
            Text("+10").position(x: size.width - 20, y: size.height / 2 + 13)
        }
        .font(.caption.weight(.medium)).lineLimit(1).foregroundStyle(.secondary)
    }
}

// MARK: - Annotation workspace

public struct AnnotationView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var audit = UserDefaults.standard.bool(forKey: "monlearner.annotation.audit")

    public init() {}

    public var body: some View {
        ZStack {
            if !appState.hasXY {
                ContentUnavailableView("Разметка X/Y недоступна", systemImage: "photo.on.rectangle")
            } else if appState.isTogglingSfw {
                ProgressView()
            } else {
                AnnotationWorkspace(audit: $audit)
                    .id("\(appState.sfwNonce)|\(audit)|\(appState.serverURLString)")
                    .transition(.identity)
            }
        }
        .onAppear { appState.suppressInspector = appState.hasXY && audit }
        .onChange(of: audit) {
            appState.suppressInspector = audit
            UserDefaults.standard.set(audit, forKey: "monlearner.annotation.audit")
        }
        .onDisappear { appState.suppressInspector = false }
    }
}

private struct AnnotationWorkspace: View {
    private enum Operation { case load, back, save, skip, refreshImage }

    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Binding var audit: Bool
    @FocusState private var focusedAxis: String?
    @ViewState private var state: AnnotationState?
    @ViewState private var image: AnnotationImage?
    @ViewState private var pixels: CGImage?
    @ViewState private var draft = RatingDraft()
    @ViewState private var modelPoint: RatingPoint?
    @ViewState private var predictionError: String?
    @ViewState private var queue: [AnnotationImage] = []
    @ViewState private var queueEnded = false
    @ViewState private var queueError: String?
    @ViewState private var history: [HistoryEntry] = []
    @ViewState private var progress: QueryProgress?
    @ViewState private var progressError: String?
    @ViewState private var progressRevision = 0
    @ViewState private var metrics: AuditMetrics?
    @ViewState private var operation: Operation? = .load
    @ViewState private var message: String?
    @ViewState private var exhausted = false
    @ViewState private var loupe = UserDefaults.standard.bool(forKey: "monlearner.annotation.loupe")
    @ViewState private var settings = false
    @ViewState private var restoring = false
    @ViewState private var saves = 0

    private var busy: Bool { operation != nil }
    private var canSave: Bool {
        guard !busy, let image, let point = draft.point else { return false }
        return point != image.saved && (!audit || image.saved == nil)
    }

    private var canPrefetch: Bool {
        !audit && !busy && image?.lookup == false && state?.annotation_prefetch == true
    }

    var body: some View {
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 0) {
                imageArea.frame(minWidth: 220, idealWidth: 250, maxWidth: .infinity)
                Divider()
                panel.frame(minWidth: 250, idealWidth: 290, maxWidth: 336)
            }
            VStack(spacing: 0) {
                imageArea
                Divider()
                panel.frame(minHeight: 230, maxHeight: 360)
            }
        }
        .onChange(of: loupe) { UserDefaults.standard.set(loupe, forKey: "monlearner.annotation.loupe") }
        .onChange(of: image?.id, initial: true) { _, _ in syncInspector() }
        .onChange(of: audit) { _, _ in syncInspector() }
        .onChange(of: appState.showInspector) { _, _ in syncInspector() }
        .onChange(of: appState.selectedSection) { _, _ in syncInspector() }
        .task(id: operation) {
            if let operation { await perform(operation) }
        }
        .task(id: canPrefetch ? image?.id : nil) {
            if canPrefetch { await prefetch() }
        }
        .task(id: image?.id) {
            if !audit, let image { await predict(image) }
        }
        .task(id: progressRevision) {
            if let state, state.configured { await refreshProgress(state) }
        }
        .sheet(isPresented: $settings) {
            if let state {
                AnnotationSettings(state: state) { operation = .load }
            }
        }
        .sheet(isPresented: $restoring) {
            RestoreRatingView { operation = .load }
        }
    }

    private var imageArea: some View {
        VStack(spacing: 0) {
            canvas.frame(maxWidth: .infinity, maxHeight: .infinity).clipped()
            if let image {
                Divider()
                metadata(image)
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder private var canvas: some View {
        if let pixels, let image {
            ZoomableImageView(cgImage: pixels, loupe100: loupe)
                .id(reduceMotion && loupe)
                .overlay(alignment: .topTrailing) {
                    ViewThatFits(in: .horizontal) {
                        HStack(alignment: .top, spacing: 0) {
                            if !image.lookup {
                                queueStatus
                                Spacer(minLength: 12)
                            }
                            loupeButton
                        }
                        VStack(alignment: .trailing, spacing: 10) {
                            if !image.lookup { queueStatus.frame(maxWidth: .infinity, alignment: .leading) }
                            loupeButton
                        }
                    }
                    .padding(12)
                }
        } else if busy {
            ProgressView("Загрузка изображения…")
        } else if state?.configured == false {
            HIGEmptyState("Подключите Monbooru", symbol: "network", message: "Укажите адрес сервера и токен для чтения.",
                          actionTitle: "Настроить источник") { settings = true }
        } else {
            HIGEmptyState(exhausted ? "Очередь закончилась" : "Не удалось загрузить изображение",
                          symbol: exhausted ? "checkmark.circle" : "photo.badge.exclamationmark",
                          message: message, actionTitle: exhausted ? "Начать заново" : "Повторить") {
                operation = .load
            }
        }
    }

    private var queueStatus: some View {
        HStack(spacing: 7) {
            if busy {
                ProgressView().controlSize(.small)
            } else {
                Image(systemName: audit ? "eye.slash" : "photo.stack")
            }
            if audit {
                if let metrics {
                    Text("Аудит · \(metrics.reviewed) из \(metrics.sampled)")
                } else {
                    Text("Аудит")
                }
            } else {
                Text("В очереди \(queue.count)")
                if queueError != nil { Image(systemName: "exclamationmark.triangle").foregroundStyle(.orange) }
                if let progress { Text("· \(progress.rated) из \(progress.total)") }
            }
        }
        .font(.caption.weight(.medium)).monospacedDigit()
        .contentTransition(reduceMotion ? .identity : .numericText())
        .padding(.horizontal, 12).padding(.vertical, 7)
        .floatingGlassChrome(in: Capsule())
        .help(queueError ?? (queueEnded ? "Конец очереди" : "Загруженные изображения"))
    }

    @ViewBuilder
    private var loupeButton: some View {
        #if os(macOS)
        Button {
            loupe.toggle()
        } label: {
            Label("100%", systemImage: loupe ? "arrow.down.right.and.arrow.up.left" : "plus.magnifyingglass")
        }
        .keyboardShortcut(focusedAxis == nil ? KeyboardShortcut("l", modifiers: []) : nil)
        .higGlassButton(prominent: loupe)
        .help("Масштаб 100% (L)")
        #endif
    }

    private func metadata(_ image: AnnotationImage) -> some View {
        let entry = image.entry
        return HStack(spacing: 10) {
            Text("#\(entry.image_id)").font(.headline).lineLimit(1)
            Text(entry.md5).font(.caption.monospaced()).foregroundStyle(.secondary)
                .textSelection(.enabled).lineLimit(1).truncationMode(.middle).help(entry.md5)
            Spacer(minLength: 0)
            if !audit {
                if let page = image.page, let url = URL(string: page) {
                    Link(destination: url) { Label("Monbooru", systemImage: "arrow.up.right.square") }
                        .help("Открыть в Monbooru")
                }
                Button {
                    operation = .refreshImage
                } label: {
                    Label("Обновить изображение", systemImage: "arrow.clockwise")
                }
                .help("Загрузить изображение и оценку заново")
                .disabled(busy)
                Button {
                    appState.inspect(inspectedImage(for: image))
                } label: {
                    Label("Инспектор", systemImage: "sidebar.trailing")
                }
                .help("Показать в инспекторе")
            }
        }
        .buttonStyle(.borderless).labelStyle(.iconOnly)
        .padding(.horizontal, 14).padding(.vertical, 10)
    }

    private func inspectedImage(for image: AnnotationImage) -> InspectedImage {
        let entry = image.entry
        return InspectedImage(
            md5: entry.md5,
            imageID: entry.image_id,
            gallery: entry.gallery,
            previewURL: "/api/map/thumbnail/\(entry.image_id)/\(entry.md5)",
            originalURL: appState.client.url(
                path: entry.path, query: entry.query + (state?.sfwParameters ?? [])
            ).absoluteString,
            pageURL: image.page,
            sfwVerified: image.sfwVerified,
            hideScores: audit
        )
    }

    private func syncInspector() {
        guard appState.selectedSection == .annotation, !appState.isTogglingSfw else { return }
        if let image {
            let item = inspectedImage(for: image)
            if appState.inspectedImage != item {
                appState.inspect(item, openPanel: false)
            }
        } else {
            appState.clearInspector()
        }
    }

    private var panel: some View {
        VStack(spacing: 0) {
            ScrollView {
                VStack(spacing: 14) {
                    Picker("Режим", selection: $audit) {
                        Text("Разметка").tag(false)
                        Text("Слепой аудит").tag(true)
                    }
                    .pickerStyle(.segmented).labelsHidden().disabled(busy)
                    ratingProgress
                    Divider()
                    HStack {
                        Text(image?.saved == nil ? "Ваша оценка" : "Изменить оценку").font(.headline)
                        Spacer()
                        Text("X \(shortScore(draft.point?.x))  Y \(shortScore(draft.point?.y))")
                            .monospacedDigit().foregroundStyle(Color.accentColor)
                            .contentTransition(reduceMotion ? .identity : .numericText())
                            .animation(reduceMotion ? nil : HIGMotion.snappy, value: draft.point)
                    }
                    RatingPlane(draft: $draft, axes: (state?.axes ?? appState.axes).manualRatingAxes,
                                modelPoint: audit ? nil : modelPoint)
                        .disabled(image == nil || busy)
                    RatingFields(draft: $draft, focusedAxis: $focusedAxis)
                        .disabled(image == nil || busy)
                        .onSubmit { if canSave { operation = .save } }
                    if !audit, image != nil {
                        HStack {
                            Image(systemName: "diamond.fill").foregroundStyle(.blue)
                            if let modelPoint {
                                Text("Модель   X \(shortScore(modelPoint.x))   Y \(shortScore(modelPoint.y))")
                                    .monospacedDigit().contentTransition(reduceMotion ? .identity : .numericText())
                            } else {
                                Text(predictionError == nil ? "Расчёт прогноза…" : "Прогноз недоступен")
                                    .help(predictionError ?? "")
                            }
                            Spacer()
                        }
                        .font(.callout).foregroundStyle(.secondary)
                    }
                    if image != nil, let message {
                        Text(message).font(.callout).foregroundStyle(.red).textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                .padding(16)
            }
            Divider()
            actions.padding(14)
        }
    }

    private var ratingProgress: some View {
        let done = audit ? metrics?.reviewed : progress?.rated
        let total = audit ? metrics?.sampled : progress?.total
        return VStack(alignment: .leading, spacing: 6) {
            HStack {
                Text(audit ? "Проверено" : "По запросу").foregroundStyle(.secondary)
                Spacer()
                if let done, let total {
                    Text("\(done) из \(total)").monospacedDigit()
                } else if let progressError {
                    Button("Повторить") { progressRevision += 1 }
                        .buttonStyle(.borderless).help(progressError)
                } else {
                    Text("—")
                }
            }
            .font(.callout)
            if let done, let total, total > 0 {
                ProgressView(value: Double(done), total: Double(total)).progressViewStyle(.linear)
            }
            if audit {
                Text("Сдвиг   X \(shortScore(metrics?.drift_x))   Y \(shortScore(metrics?.drift_y))")
                Text("MAE      X \(shortScore(metrics?.mae_x))   Y \(shortScore(metrics?.mae_y))")
            } else {
                HStack {
                    Text(state?.query.isEmpty == false ? state?.query ?? "" : "Все изображения")
                        .lineLimit(1).truncationMode(.middle).help(state?.query ?? "")
                    Spacer()
                    if let state { Text("Всего оценок \(state.count)").fixedSize() }
                }
                .foregroundStyle(.secondary)
            }
        }
        .font(.caption).monospacedDigit().contentTransition(reduceMotion ? .identity : .numericText())
        .animation(reduceMotion ? nil : HIGMotion.snappy, value: done)
        .animation(reduceMotion ? nil : HIGMotion.snappy, value: state?.count)
    }

    private var actions: some View {
        VStack(spacing: 10) {
            Button {
                operation = .save
            } label: {
                HStack {
                    Image(systemName: "checkmark.circle.fill")
                        .symbolEffect(.bounce, value: reduceMotion ? 0 : saves)
                    Text("Сохранить")
                }
                .frame(maxWidth: .infinity)
            }
            .keyboardShortcut(focusedAxis == nil ? KeyboardShortcut(.return, modifiers: []) : nil)
            .controlSize(.large).buttonStyle(.borderedProminent)
            .disabled(!canSave)
            HStack {
                Button {
                    operation = .back
                } label: {
                    Label("Назад", systemImage: "arrow.uturn.backward").frame(maxWidth: .infinity)
                }
                .keyboardShortcut("[", modifiers: .command)
                .disabled(busy || settings || audit || (history.isEmpty && state?.can_go_back != true))
                Button {
                    operation = .skip
                } label: {
                    Label("Пропустить", systemImage: "forward.end").frame(maxWidth: .infinity)
                }
                .keyboardShortcut(focusedAxis == nil ? KeyboardShortcut(.space, modifiers: []) : nil)
                .disabled(busy || settings || image == nil || image?.lookup == true)
            }
            Divider()
            VStack(alignment: .leading, spacing: 8) {
                Button {
                    settings = true
                } label: {
                    Label("Источник и запрос", systemImage: "slider.horizontal.3")
                }
                .help("Настройки источника, запроса и осей")
                .disabled(state == nil)
                if !audit {
                    Button("Восстановить оценку…", systemImage: "arrow.uturn.backward.circle") { restoring = true }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .buttonStyle(.borderless).disabled(busy)
        }
    }
}

private extension AnnotationWorkspace {
    private func perform(_ action: Operation) async {
        defer { if !Task.isCancelled { operation = nil } }
        message = nil
        var saved = false
        do {
            do {
                switch action {
                case .load:
                    try await load()
                case .back:
                    try await goBack()
                case .refreshImage:
                    if let image { try await reopen(image.entry, lookup: image.lookup) }
                case .skip, .save:
                    guard var current = image, let state else { return }
                    if action == .save {
                        guard let point = draft.point else { return }
                        try await save(current, point: point, scope: state)
                        try Task.checkCancellation()
                        saved = true
                        current.saved = point
                        image = current
                        HIGHaptics.notify(.success)
                        saves += 1
                        if !audit {
                            progressRevision += 1
                            if appState.inspectedImage?.identity == inspectedImage(for: current).identity {
                                appState.refreshInspector()
                            }
                        }
                        if current.lookup {
                            appState.showToast("Оценка сохранена")
                            return
                        }
                    }
                    try await advance(current, state: state)
                }
            } catch let error as APIError where error.code == "queue_scope"
                || (error.status == 403 && error.message.hasPrefix("Режим SFW изменился")) {
                try Task.checkCancellation()
                try await load()
            }
        } catch {
            guard !Task.isCancelled else { return }
            if let api = error as? APIError, api.code == "empty_query" || api.code == "exhausted" {
                if !audit, let image {
                    // The last step was already recorded by POST /previous.
                    rememberLocally(image.entry)
                }
                exhausted = true
                clearImage()
            }
            message = saved ? "Оценка сохранена. \(error.localizedDescription)" : error.localizedDescription
        }
    }

    func clearImage() {
        image = nil
        pixels = nil
        draft = RatingDraft()
        modelPoint = nil
        predictionError = nil
        queue.removeAll()
        queueError = nil
        queueEnded = false
    }

    func load() async throws {
        clearImage()
        exhausted = false
        history.removeAll()
        metrics = nil
        progress = nil
        progressError = nil
        state = nil
        let client = appState.client
        let nonce = appState.sfwNonce
        let config: AnnotationState = try await client.get("/api/state")
        try Task.checkCancellation()
        guard client === appState.client, nonce == appState.sfwNonce, !appState.isTogglingSfw else { return }
        if config.sfw != appState.sfw || config.sfw_epoch != appState.sfwEpoch
            || config.sfw_version != appState.sfwVersion {
            let policyChanged = config.sfw != appState.sfw
            appState.applySfwState(enabled: config.sfw, version: config.sfw_version, epoch: config.sfw_epoch)
            if policyChanged { return }
            guard config.sfw_epoch == appState.sfwEpoch, config.sfw_version == appState.sfwVersion else { return }
        }
        state = config
        guard config.configured else { return }
        if audit {
            // The first audit request creates the sample, even if no images can be served.
            defer { progressRevision += 1 }
            try await display(AnnotationImage.fetch(client, "/api/blind-audit", scope: config))
        } else {
            progressRevision += 1
            try await display(AnnotationImage.fetch(client, "/api/random", query: config.parameters, scope: config))
        }
    }

    func display(_ next: AnnotationImage) async throws {
        let decoded = try await next.decode()
        try Task.checkCancellation()
        pixels = decoded
        image = next
        draft = RatingDraft(next.saved)
        modelPoint = nil
        predictionError = nil
        exhausted = false
    }

    func reopen(_ entry: HistoryEntry, lookup: Bool = false) async throws {
        guard let state else { return }
        var next = try await AnnotationImage.fetch(appState.client, entry.path, query: entry.query, scope: state)
        next.entry.cursor = entry.cursor
        next.lookup = lookup
        try await display(next)
        queue.removeAll()
        queueEnded = false
        queueError = nil
    }

    func goBack() async throws {
        guard let state else { return }
        if let entry = history.last {
            do {
                try await reopen(entry)
            } catch let error as APIError where error.status == 404 {
                history.removeLast()
                throw error
            }
            history.removeLast()
        } else {
            try await display(AnnotationImage.fetch(appState.client, "/api/previous", scope: state))
            queue.removeAll()
            queueEnded = false
            queueError = nil
        }
        self.state?.can_go_back = false
    }

    func save(_ current: AnnotationImage, point: RatingPoint, scope: AnnotationState) async throws {
        let key = current.entry
        let client = appState.client
        if audit {
            guard let identity = current.audit, let timestamp = current.reviewTimestamp else {
                throw APIError(status: 200, message: "Нет данных контрольной выборки.")
            }
            let body = AuditRating(image_id: key.image_id, md5: key.md5, x: point.x, y: point.y,
                                   review_timestamp: timestamp, audit_identity: identity)
            let summary: AuditMetrics = try await client.post("/api/blind-audit", body: body, query: scope.sfwParameters)
            try Task.checkCancellation()
            metrics = summary
            return
        }
        let count: Int
        if let previous = current.saved {
            let edit = RatingEdit(image_id: key.image_id, md5: key.md5, x: previous.x, y: previous.y, changes: point)
            count = try await edit.save(using: client).count
        } else {
            let body = NewRating(image_id: key.image_id, md5: key.md5, x: point.x, y: point.y, phash: current.phash)
            let result: RatingCount = try await client.post("/api/rating", body: body)
            count = result.count
        }
        try Task.checkCancellation()
        state?.count = count
        state?.can_go_back = true
    }

    func advance(_ current: AnnotationImage, state config: AnnotationState) async throws {
        let client = appState.client
        if audit {
            let query = [URLQueryItem(name: "after", value: current.entry.cursor ?? "0")]
            try await display(AnnotationImage.fetch(client, "/api/blind-audit", query: query, scope: config))
            return
        }

        // The server checks scope and rejects queued items rated by another client.
        while true {
            try Task.checkCancellation()
            let next = queue.first
            do {
                try await current.remember(config, next: next, client: client)
            } catch let error as APIError where error.code == "queue_stale" && next != nil {
                queue.removeFirst()
                continue
            }
            try Task.checkCancellation()
            if let next {
                queue.removeFirst()
                try await display(next)
            } else {
                let query = current.nextParameters(config, queue: [])
                try await display(AnnotationImage.fetch(client, "/api/random", query: query, scope: config))
            }
            rememberLocally(current.entry)
            return
        }
    }

    func rememberLocally(_ entry: HistoryEntry) {
        history.append(entry)
        if history.count > 30 { history.removeFirst() }
        state?.can_go_back = true
    }

    func prefetch() async {
        guard let image, let state, !queueEnded else { return }
        queueError = nil
        do {
            // Each cursor depends on the preceding response, and exclusions are limited to eight.
            while queue.count < 3 && !busy {
                let query = image.nextParameters(state, queue: queue)
                let next = try await AnnotationImage.fetch(appState.client, "/api/queue", query: query, scope: state)
                guard !Task.isCancelled, self.image?.id == image.id, !busy else { return }
                queue.append(next)
            }
        } catch {
            guard !Task.isCancelled, self.image?.id == image.id, !busy else { return }
            switch (error as? APIError)?.code {
            case "queue_scope": operation = .load
            case "exhausted", "empty_query": queueEnded = true
            default: queueError = error.localizedDescription
            }
        }
    }

    func predict(_ current: AnnotationImage) async {
        guard appState.hasXY else { return }
        let key = current.entry
        var body = ["image_id": key.image_id, "md5": key.md5]
        if !key.gallery.isEmpty { body["gallery"] = key.gallery }
        do {
            let prediction: RatingPrediction = try await appState.client.post("/api/predict/gallery", body: body)
            guard !Task.isCancelled, image?.id == current.id, !audit, appState.hasXY else { return }
            guard let x = prediction.x, let y = prediction.y else {
                modelPoint = nil
                predictionError = "Модель не вернула прогноз X/Y."
                return
            }
            modelPoint = RatingPoint(x: x, y: y)
        } catch {
            guard !Task.isCancelled, image?.id == current.id else { return }
            predictionError = error.localizedDescription
        }
    }

    func refreshProgress(_ config: AnnotationState) async {
        progressError = nil
        do {
            if audit {
                let result: AuditMetrics = try await appState.client.get("/api/blind-audit/metrics")
                try Task.checkCancellation()
                if result.reviewed >= (metrics?.reviewed ?? 0) { metrics = result }
            } else {
                let result: QueryProgress = try await appState.client.get(
                    "/api/query-progress", query: [URLQueryItem(name: "query", value: config.query)]
                )
                try Task.checkCancellation()
                progress = result
            }
        } catch {
            if !Task.isCancelled { progressError = error.localizedDescription }
        }
    }
}

// MARK: - Source and recovery

private struct AnnotationSettings: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let state: AnnotationState
    let onChange: () -> Void
    @ViewState private var url: String
    @ViewState private var gallery: String
    @ViewState private var token = ""
    @ViewState private var query: String
    @ViewState private var x: String
    @ViewState private var y: String
    @ViewState private var saving = false
    @ViewState private var changed = false
    @ViewState private var errorText: String?

    init(state: AnnotationState, onChange: @escaping () -> Void) {
        self.state = state
        self.onChange = onChange
        _url = ViewState(initialValue: state.url)
        _gallery = ViewState(initialValue: state.gallery)
        _query = ViewState(initialValue: state.query)
        _x = ViewState(initialValue: state.axes.x)
        _y = ViewState(initialValue: state.axes.y)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Настройки разметки").font(.title2.bold())
            Form {
                Section("Источник Monbooru") {
                    TextField("Адрес", text: $url)
                    SecureField("API-токен", text: $token,
                                prompt: Text(state.configured ? "Оставьте пустым, чтобы сохранить" : "Токен с правом read"))
                    if state.galleries.isEmpty {
                        TextField("Галерея", text: $gallery, prompt: Text("По умолчанию"))
                    } else {
                        Picker("Галерея", selection: $gallery) {
                            if !state.galleries.contains(state.gallery) {
                                Text(state.gallery.isEmpty ? "По умолчанию" : state.gallery).tag(state.gallery)
                            }
                            ForEach(state.galleries, id: \.self) { name in Text(name).tag(name) }
                        }
                        if state.galleries.count > 1 {
                            Text("Сервер ищет во всех подключённых галереях.").font(.caption).foregroundStyle(.secondary)
                        }
                    }
                    TextField("Запрос", text: $query, prompt: Text("Все изображения"), axis: .vertical)
                        .lineLimit(1...4)
                }
                Section("Названия осей") {
                    TextField("X", text: $x)
                    TextField("Y", text: $y)
                }
            }
            .formStyle(.grouped).disabled(saving)
            if let errorText {
                if changed {
                    Text("Часть изменений уже применена. При закрытии они сохранятся.")
                        .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
                }
                Text(errorText).foregroundStyle(.red).textSelection(.enabled)
            }
            HStack {
                if saving { ProgressView().controlSize(.small) }
                Spacer()
                Button(changed ? "Закрыть" : "Отмена") { close() }.keyboardShortcut(.cancelAction)
                Button("Применить") { saving = true }.keyboardShortcut(.defaultAction)
            }
            .disabled(saving)
        }
        .padding(20)
        #if os(macOS)
        .frame(width: 490, height: 480)
        #endif
        .interactiveDismissDisabled(saving || changed)
        .task(id: saving) {
            if saving { await apply() }
        }
    }

    private func close() {
        if changed { onChange() }
        dismiss()
    }

    private func apply() async {
        errorText = nil
        let client = appState.client
        do {
            let connect = !state.configured || url != state.url || gallery != state.gallery || !token.isEmpty
            if connect {
                let body = ["url": url, "gallery": gallery, "token": token]
                let _: JSONValue = try await client.post("/api/source", body: body)
                changed = true
            }
            // Connecting resets the server's query, even when the edited query is unchanged.
            if query != state.query || connect {
                try Task.checkCancellation()
                let _: JSONValue = try await client.post("/api/query", body: ["query": query])
                changed = true
            }
            if x != state.axes.x || y != state.axes.y {
                try Task.checkCancellation()
                let _: Axes = try await client.post("/api/axes", body: Axes(x: x, y: y))
                changed = true
            }
            try Task.checkCancellation()
            if changed { await appState.refreshConfig() }
            if !Task.isCancelled { close() }
        } catch {
            if !Task.isCancelled {
                errorText = error.localizedDescription
                if changed { await appState.refreshConfig() }
            }
        }
        saving = false
    }
}

private struct RestoreRatingView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let onRestore: () -> Void
    @ViewState private var source = ""
    @ViewState private var saving = false
    @ViewState private var errorText: String?

    // Accept either a single saved row or the complete remove-smaller operation.
    private var payload: [String: JSONValue]? {
        let decoder = JSONDecoder()
        guard let input = try? decoder.decode([String: JSONValue].self, from: Data(source.utf8)) else { return nil }
        var body = input["removed"]?.objectValue?.mapValues(JSONValue.init) ?? input
        guard body["image_id"]?.stringValue != nil, body["md5"]?.stringValue != nil,
              body["timestamp"]?.stringValue != nil, body["phash"]?.stringValue != nil,
              body["x"]?.doubleValue != nil, body["y"]?.doubleValue != nil else { return nil }
        body["aliases"] = input["aliases"]
        body["kept"] = input["kept"]
        return body
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Text("Восстановить оценку").font(.title2.bold())
            Text("Вставьте JSON удалённой оценки с исходными timestamp и phash или полный ответ об удалении пары.")
                .foregroundStyle(.secondary).fixedSize(horizontal: false, vertical: true)
            TextEditor(text: $source).font(.body.monospaced()).frame(height: 154)
                .overlay { RoundedRectangle(cornerRadius: 5).strokeBorder(.secondary.opacity(0.35)) }
                .disabled(saving)
            if let errorText { Text(errorText).foregroundStyle(.red) }
            HStack {
                if let payload, let id = payload["image_id"]?.stringValue {
                    Text("#\(id)   X \(shortScore(payload["x"]?.doubleValue))   Y \(shortScore(payload["y"]?.doubleValue))")
                }
                Spacer()
                Button("Отмена") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Восстановить") { saving = true }.disabled(payload == nil).keyboardShortcut(.defaultAction)
            }
            .disabled(saving)
        }
        .padding(20).frame(idealWidth: 460, maxWidth: 460)
        .interactiveDismissDisabled(saving)
        .task(id: saving) {
            guard saving, let payload else { return }
            let client = appState.client
            let nonce = appState.sfwNonce
            do {
                let _: RatingCount = try await client.post("/api/rating-restore", body: payload)
                try Task.checkCancellation()
                guard client === appState.client, nonce == appState.sfwNonce else { return }
                appState.refreshInspector()
                onRestore()
                dismiss()
            } catch {
                errorText = error.localizedDescription
                saving = false
            }
        }
    }
}

// MARK: - Axis browser

private enum RatingAxis: String, CaseIterable {
    case x, y, difference = "x-y"

    var title: String { self == .difference ? "X − Y" : rawValue.uppercased() }
    var domain: ClosedRange<Double> { self == .difference ? -20...20 : -10...10 }

    func score(_ row: RatedImage) -> Double {
        switch self {
        case .x: row.x
        case .y: row.y
        case .difference: row.x - row.y
        }
    }
}

private struct AxisFilters {
    var axis = RatingAxis(rawValue: UserDefaults.standard.string(forKey: "monlearner.axis.axis") ?? "") ?? .x {
        didSet {
            let fullRange = lower == oldValue.domain.lowerBound && upper == oldValue.domain.upperBound
            setBounds(lower: fullRange ? axis.domain.lowerBound : lower, upper: fullRange ? axis.domain.upperBound : upper)
        }
    }
    var descending = UserDefaults.standard.object(forKey: "monlearner.axis.descending") as? Bool ?? true
    var search = ""
    var lower = -10.0
    var upper = 10.0
    var limited = UserDefaults.standard.bool(forKey: "monlearner.axis.limited")

    init() {
        let defaults = UserDefaults.standard
        let minimum = defaults.object(forKey: "monlearner.axis.lower") as? Double ?? axis.domain.lowerBound
        let maximum = defaults.object(forKey: "monlearner.axis.upper") as? Double ?? axis.domain.upperBound
        setBounds(lower: minimum, upper: maximum)
    }

    private mutating func setBounds(lower: Double, upper: Double) {
        let range = axis.domain
        guard lower.isFinite, upper.isFinite, lower <= upper else {
            self.lower = range.lowerBound
            self.upper = range.upperBound
            return
        }
        self.lower = min(range.upperBound, max(range.lowerBound, lower))
        self.upper = min(range.upperBound, max(range.lowerBound, upper))
    }

    func ordered(_ rows: [RatedImage]) -> [RatedImage] {
        rows.sorted { lhs, rhs in
            let a = axis.score(lhs), b = axis.score(rhs)
            return descending ? a > b : a < b
        }
    }

    func select(_ rows: [RatedImage]) -> [RatedImage] {
        let term = search.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if !limited && term.isEmpty { return rows }
        let id = term.hasPrefix("#") ? String(term.dropFirst()) : term
        return rows.filter { row in
            if limited && !(lower...upper).contains(axis.score(row)) { return false }
            return term.isEmpty || row.image_id.contains(id) || row.md5.contains(term)
        }
    }
}

public struct AxisView: View {
    @Environment(AppState.self) private var appState
    @ViewState private var filters = AxisFilters()

    public init() {}

    public var body: some View {
        if !appState.hasXY {
            ContentUnavailableView("Оси X/Y недоступны", systemImage: "slider.horizontal.3")
        } else if appState.isTogglingSfw {
            ProgressView()
        } else {
            AxisGallery(filters: $filters)
                .id("\(appState.sfwNonce)|\(appState.serverURLString)")
                .transition(.identity)
        }
    }
}

private struct AxisGallery: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    @Binding var filters: AxisFilters
    @ViewState private var rows: [RatedImage] = []
    @ViewState private var refresh = 0
    @ViewState private var loading = true
    @ViewState private var verifiedSfw = false
    @ViewState private var issue: String?
    @ViewState private var selection: InspectedImage?

    var body: some View {
        let matches = filters.select(rows)
        let selectionVisible = selection.map { selected in
            matches.contains { $0.image_id == selected.imageID && $0.md5 == selected.md5 }
        }
        VStack(spacing: 0) {
            VStack(spacing: 12) {
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 16) {
                        ordering
                        Spacer(minLength: 8)
                        search
                    }
                    VStack(spacing: 10) {
                        ViewThatFits(in: .horizontal) {
                            HStack { ordering; Spacer() }
                            VStack(spacing: 6) { ordering }
                        }
                        search
                    }
                }
                ViewThatFits(in: .horizontal) {
                    HStack(spacing: 12) {
                        Toggle("Диапазон", isOn: $filters.limited)
                        bounds
                        countLabel(matches.count)
                    }
                    VStack(spacing: 6) {
                        HStack {
                            Toggle("Диапазон", isOn: $filters.limited)
                            Spacer()
                            countLabel(matches.count)
                        }
                        bounds
                    }
                }
            }
            .padding(16)
            Divider()
            if loading {
                ProgressView("Загрузка оценок…").frame(maxWidth: .infinity, maxHeight: .infinity)
            } else if let issue {
                HIGEmptyState("Не удалось загрузить оценки", symbol: "exclamationmark.triangle",
                              message: issue, actionTitle: "Повторить") { refresh += 1 }
            } else if rows.isEmpty {
                HIGEmptyState("Пока нет оценок", symbol: "slider.horizontal.3",
                              actionTitle: "Перейти к разметке") { appState.selectedSection = .annotation }
            } else if matches.isEmpty {
                HIGEmptyState("Ничего не найдено", symbol: "magnifyingglass", actionTitle: "Сбросить фильтры") {
                    filters.search = ""
                    filters.limited = false
                }
            } else {
                ScrollView {
                    LazyVGrid(columns: [GridItem(.adaptive(minimum: 180, maximum: 260), spacing: 12)], spacing: 12) {
                        ForEach(matches) { row in
                            AxisTile(row: row, axis: filters.axis, sfwVerified: verifiedSfw) { item in
                                selection = item
                                appState.inspect(item)
                            } onSave: { updated in
                                guard let index = rows.firstIndex(where: { $0.id == updated.id }) else { return }
                                rows[index] = updated
                                rows = filters.ordered(rows)
                                if let selected = appState.inspectedImage,
                                   selected.imageID == updated.image_id, selected.md5 == updated.md5 {
                                    appState.refreshInspector()
                                }
                                appState.showToast("Оценка #\(updated.image_id) изменена")
                            }
                        }
                    }
                    .padding(16)
                }
                .id("\(filters.axis.rawValue)|\(filters.descending)|\(filters.search)")
            }
        }
        .task(id: refresh) { await reload() }
        .onChange(of: selectionVisible) {
            guard selectionVisible == false, let selection, appState.selectedSection == .axisView else { return }
            if appState.inspectedImage?.identity == selection.identity { appState.clearInspector() }
            self.selection = nil
        }
        .onChange(of: filters.axis) {
            UserDefaults.standard.set(filters.axis.rawValue, forKey: "monlearner.axis.axis")
            rows = filters.ordered(rows)
        }
        .onChange(of: filters.descending) {
            UserDefaults.standard.set(filters.descending, forKey: "monlearner.axis.descending")
            rows = filters.ordered(rows)
        }
        .onChange(of: filters.limited) { UserDefaults.standard.set(filters.limited, forKey: "monlearner.axis.limited") }
        .onChange(of: filters.lower) { UserDefaults.standard.set(filters.lower, forKey: "monlearner.axis.lower") }
        .onChange(of: filters.upper) { UserDefaults.standard.set(filters.upper, forKey: "monlearner.axis.upper") }
    }

    private func countLabel(_ count: Int) -> some View {
        Text("\(count) из \(rows.count)")
            .font(.callout).monospacedDigit().foregroundStyle(.secondary)
            .contentTransition(reduceMotion ? .identity : .numericText())
            .animation(reduceMotion ? nil : HIGMotion.snappy, value: count)
            .fixedSize()
    }

    @ViewBuilder private var ordering: some View {
        Picker("Ось", selection: $filters.axis) {
            ForEach(RatingAxis.allCases, id: \.self) { axis in Text(axis.title).tag(axis) }
        }
        .pickerStyle(.segmented).labelsHidden().frame(width: 158)
        Picker("Порядок", selection: $filters.descending) {
            Text("От высоких к низким").tag(true)
            Text("От низких к высоким").tag(false)
        }
        .labelsHidden().fixedSize()
    }

    private var search: some View {
        HStack(spacing: 8) {
            HStack(spacing: 5) {
                Image(systemName: "magnifyingglass").foregroundStyle(.secondary)
                TextField("ID / MD5", text: $filters.search).textFieldStyle(.plain)
                if !filters.search.isEmpty {
                    Button { filters.search = "" } label: { Label("Очистить", systemImage: "xmark.circle.fill") }
                        .buttonStyle(.plain).foregroundStyle(.secondary).labelStyle(.iconOnly)
                        .help("Очистить поиск")
                }
            }
            .padding(.horizontal, 8).padding(.vertical, 5)
            .higContentCard(cornerRadius: 7).frame(minWidth: 140, maxWidth: 270)
            Button {
                refresh += 1
            } label: {
                Label("Обновить оценки", systemImage: "arrow.clockwise")
                    .symbolEffect(.bounce, value: reduceMotion ? 0 : refresh)
            }
            .labelStyle(.iconOnly).buttonStyle(.borderless)
            .disabled(loading).help("Обновить оценки")
        }
    }

    private var bounds: some View {
        HStack(spacing: 8) {
            Text("От \(shortScore(filters.lower))").frame(minWidth: 52, alignment: .trailing)
            Slider(value: Binding(get: { filters.lower }, set: {
                filters.lower = min($0, filters.upper)
                filters.limited = true
            }), in: filters.axis.domain, step: 0.5) { Text("Минимум") }
            Text("до \(shortScore(filters.upper))").frame(minWidth: 52, alignment: .trailing)
            Slider(value: Binding(get: { filters.upper }, set: {
                filters.upper = max($0, filters.lower)
                filters.limited = true
            }), in: filters.axis.domain, step: 0.5) { Text("Максимум") }
        }
        .labelsHidden().monospacedDigit().font(.callout)
        .foregroundStyle(filters.limited ? Color.primary : Color.secondary)
    }

    private func reload() async {
        let sfw = appState.sfw
        let nonce = appState.sfwNonce
        let client = appState.client
        loading = true
        issue = nil
        do {
            let query = sfw ? [URLQueryItem(name: "sfw", value: "1")] : []
            let map: RatingMap = try await client.get("/api/map", query: query)
            try Task.checkCancellation()
            guard client === appState.client, nonce == appState.sfwNonce, !appState.isTogglingSfw else { return }
            verifiedSfw = sfw
            rows = filters.ordered(map.ratings)
            issue = map.warning
        } catch {
            if !Task.isCancelled { issue = error.localizedDescription }
        }
        if !Task.isCancelled { loading = false }
    }
}

private struct AxisTile: View {
    @Environment(AppState.self) private var appState
    let row: RatedImage
    let axis: RatingAxis
    let sfwVerified: Bool
    let onSelect: (InspectedImage) -> Void
    let onSave: (RatedImage) -> Void
    @ViewState private var editing = false

    var body: some View {
        let scope = [
            URLQueryItem(name: "sfw_epoch", value: appState.sfwEpoch),
            URLQueryItem(name: "sfw_version", value: String(appState.sfwVersion)),
        ]
        let item = InspectedImage(
            md5: row.md5, imageID: row.image_id, gallery: "",
            previewURL: "/api/map/image/\(row.id)",
            originalURL: appState.client.url(path: "/api/image/\(row.id)", query: scope).absoluteString,
            sfwVerified: sfwVerified
        )
        let selected = appState.showInspector && appState.inspectedImage?.identity == item.identity
        VStack(alignment: .leading, spacing: 8) {
            Button {
                onSelect(item)
            } label: {
                VStack(alignment: .leading, spacing: 8) {
                    Rectangle().fill(HIGColor.windowBackground)
                        .aspectRatio(4 / 3, contentMode: .fit)
                        .overlay {
                            RemoteImageView(path: row.thumbnail, maxPixelSize: 480, contentMode: .fit)
                        }
                        .clipShape(RoundedRectangle(cornerRadius: 7))
                    ViewThatFits(in: .horizontal) {
                        HStack(spacing: 4) { badges }
                        VStack(alignment: .leading, spacing: 4) { badges }
                    }
                }
                .contentShape(Rectangle())
            }
            .buttonStyle(.plain).help("#\(row.image_id) · \(row.md5)")
            .accessibilityLabel("Показать #\(row.image_id) в инспекторе. X \(ratingText(row.x)), Y \(ratingText(row.y))")
            HStack {
                Text("#\(row.image_id)").font(.caption.monospacedDigit()).foregroundStyle(.secondary).lineLimit(1)
                Spacer()
                Button { editing = true } label: {
                    Label("Изменить оценку", systemImage: "pencil")
                }
                .labelStyle(.iconOnly).buttonStyle(.borderless).help("Изменить оценку")
                .popover(isPresented: $editing) {
                    AxisRatingEditor(row: row) { updated in
                        editing = false
                        onSave(updated)
                    }
                }
            }
            .padding(.horizontal, 3)
        }
        .padding(9)
        .higContentCard(selected: selected)
    }

    @ViewBuilder private var badges: some View {
        badge("X \(ratingText(row.x))", active: axis == .x)
        badge("Y \(ratingText(row.y))", active: axis == .y)
        if axis == .difference { badge("Δ \(row.differenceText)", active: true) }
    }

    private func badge(_ label: String, active: Bool) -> some View {
        MetricPill(label, tint: active ? .accentColor : .secondary)
            .lineLimit(1).help(label)
    }
}

private struct AxisRatingEditor: View {
    @Environment(AppState.self) private var appState
    @Environment(\.dismiss) private var dismiss
    let row: RatedImage
    let onSave: (RatedImage) -> Void
    @ViewState private var draft: RatingDraft
    @FocusState private var focusedAxis: String?
    @ViewState private var saving = false
    @ViewState private var issue: String?

    init(row: RatedImage, onSave: @escaping (RatedImage) -> Void) {
        self.row = row
        self.onSave = onSave
        _draft = ViewState(initialValue: RatingDraft(row.point))
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            Text("Оценка #\(row.image_id)").font(.headline)
            RatingPlane(draft: $draft, axes: appState.axes.manualRatingAxes, modelPoint: nil)
            RatingFields(draft: $draft, focusedAxis: $focusedAxis)
                .onSubmit {
                    if draft.point != nil, draft.point != row.point { saving = true }
                }
            if let issue { Text(issue).font(.callout).foregroundStyle(.red).fixedSize(horizontal: false, vertical: true) }
            HStack {
                if saving { ProgressView().controlSize(.small) }
                Spacer()
                Button("Отмена") { dismiss() }.keyboardShortcut(.cancelAction)
                Button("Сохранить") { saving = true }
                    .disabled(draft.point == nil || draft.point == row.point)
                    .keyboardShortcut(focusedAxis == nil ? .defaultAction : nil)
            }
        }
        .padding(16).frame(width: 314).disabled(saving).interactiveDismissDisabled(saving)
        .task(id: saving) {
            guard saving, let point = draft.point else { return }
            let client = appState.client
            let nonce = appState.sfwNonce
            do {
                let edit = RatingEdit(image_id: row.image_id, md5: row.md5, x: row.x, y: row.y, changes: point)
                let reply = try await edit.save(using: client)
                try Task.checkCancellation()
                guard client === appState.client, nonce == appState.sfwNonce else { return }
                guard let updated = reply.ratings.first, updated.id == row.id else {
                    throw APIError(status: 200, message: "Обновите список оценок.")
                }
                HIGHaptics.notify(.success)
                onSave(updated)
            } catch {
                if !Task.isCancelled {
                    issue = error.localizedDescription
                    saving = false
                }
            }
        }
    }
}
