#if os(macOS)
import AppKit
import UniformTypeIdentifiers
#elseif os(iOS)
import UIKit
#endif
import CoreGraphics
import MonLearnerCore
import SwiftUI

// MARK: - macOS 27.0 CommandLineTools SwiftUI Property Wrapper Alias
// In MacOSX27.0.sdk, the State attribute resolves to `SwiftUIMacros.StateMacro` (Xcode-only plugin),
// while the underlying `@frozen @propertyWrapper struct State<Value>` is directly usable via typealias.
public typealias ViewState<Value> = SwiftUI.State<Value>

// MARK: - Apple HIG Motion & Semantic Tokens

public enum HIGColor {
    /// Also used inside system containers whose default secondary label can
    /// fall below 4.5:1 on a white sheet or grouped background.
    static var detailText: Color { Color.primary.opacity(0.74) }

    /// Small labels need more contrast than the default red in Light Mode,
    /// while keeping system red in Dark Mode instead of washing it into pink.
    static var destructiveText: Color {
        #if os(macOS)
        Color(nsColor: NSColor(name: nil) { appearance in
            let dark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            return dark ? NSColor.systemRed : NSColor(Color.red.mix(with: .black, by: 0.28))
        })
        #else
        Color(uiColor: UIColor { traits in
            traits.userInterfaceStyle == .dark ? .systemRed : UIColor(Color.red.mix(with: .black, by: 0.28))
        })
        #endif
    }

    // Inside a tint modifier Color.accentColor can resolve to the tint we are
    // defining. Use the system source directly so the mix survives in Forms.
    private static var actionColor: Color {
        #if os(macOS)
        Color(nsColor: .controlAccentColor)
        #else
        Color(uiColor: .systemBlue)
        #endif
    }

    static var filledAction: Color {
        #if os(macOS)
        return adaptiveAccent(actionColor) { resolved, dark in
            let mixed = Color(resolved).mix(with: .black, by: dark ? 0.14 : 0.26)
            var env = EnvironmentValues()
            env.colorScheme = dark ? .dark : .light
            return Color(adjustedAccent(mixed.resolve(in: env), onDark: false))
        }
        #else
        return Color(uiColor: UIColor { traits in
            let dark = traits.userInterfaceStyle == .dark
            return UIColor(actionColor.mix(with: .black, by: dark ? 0.16 : 0.26))
        })
        #endif
    }

    static func link(in scheme: ColorScheme) -> Color {
        let ink = scheme == .light ? actionColor.mix(with: .black, by: 0.20) : actionColor
        #if os(macOS)
        return adaptiveAccent(ink) { resolved, _ in
            Color(adjustedAccent(resolved, onDark: scheme == .dark))
        }
        #else
        return ink
        #endif
    }

    #if os(macOS)
    // macOS lets the user choose a very bright accent, including yellow.
    // Keep dynamic colors and account for the sidebar's gray background.
    private static func adaptiveAccent(
        _ color: Color, transform: @escaping @Sendable (Color.Resolved, Bool) -> Color
    ) -> Color {
        Color(nsColor: NSColor(name: nil) { appearance in
            let dark = appearance.bestMatch(from: [.aqua, .darkAqua]) == .darkAqua
            var environment = EnvironmentValues()
            environment.colorScheme = dark ? .dark : .light
            return NSColor(transform(color.resolve(in: environment), dark))
        })
    }

    // The active sidebar row uses the unmodified system accent as its fill.
    static var selectionInk: Color {
        adaptiveAccent(actionColor) { resolved, _ in selectionInk(on: resolved) }
    }

    static func selectionInk(on background: Color.Resolved) -> Color {
        let luma = relativeLuminance(background)
        let contrastOnBlack = (luma + 0.05) / 0.05
        let contrastOnWhite = 1.05 / (luma + 0.05)
        return contrastOnBlack >= contrastOnWhite ? .black : .white
    }

    private static func relativeLuminance(_ color: Color.Resolved) -> Float {
        0.2126 * color.linearRed + 0.7152 * color.linearGreen + 0.0722 * color.linearBlue
    }

    static func adjustedAccent(_ color: Color.Resolved, onDark: Bool) -> Color.Resolved {
        let luma = relativeLuminance(color)
        let target: Float = onDark ? 0.42 : 0.14
        guard onDark ? luma < target : luma > target else { return color }
        let end: Float = onDark ? 1 : 0
        let scale = (target - end) / (luma - end)
        var ink = color
        ink.linearRed = end + (color.linearRed - end) * scale
        ink.linearGreen = end + (color.linearGreen - end) * scale
        ink.linearBlue = end + (color.linearBlue - end) * scale
        return ink
    }
    #endif

    public static var windowBackground: Color {
        #if os(macOS)
        Color(nsColor: .windowBackgroundColor)
        #elseif os(iOS)
        Color(uiColor: .systemBackground)
        #endif
    }

    public static var controlBackground: Color {
        #if os(macOS)
        Color(nsColor: .controlBackgroundColor)
        #elseif os(iOS)
        Color(uiColor: .secondarySystemBackground)
        #endif
    }

    public static var separator: Color {
        #if os(macOS)
        Color(nsColor: .separatorColor)
        #elseif os(iOS)
        Color(uiColor: .separator)
        #endif
    }
}

@MainActor
public enum HIGHaptics {
    public enum ImpactStyle: Sendable { case light, medium, soft }
    public enum NoticeKind: Sendable { case success, warning, error }

    public static func impact(_ style: ImpactStyle = .light) {
        #if os(iOS)
        let feedback: UIImpactFeedbackGenerator.FeedbackStyle = switch style {
        case .light: .light
        case .medium: .medium
        case .soft: .soft
        }
        UIImpactFeedbackGenerator(style: feedback).impactOccurred()
        #endif
    }

    public static func selection() {
        #if os(iOS)
        UISelectionFeedbackGenerator().selectionChanged()
        #endif
    }

    public static func notify(_ kind: NoticeKind) {
        #if os(iOS)
        let feedback: UINotificationFeedbackGenerator.FeedbackType = switch kind {
        case .success: .success
        case .warning: .warning
        case .error: .error
        }
        UINotificationFeedbackGenerator().notificationOccurred(feedback)
        #endif
    }
}

@MainActor
public enum HIGClipboard {
    public static func copy(_ string: String) {
        #if os(macOS)
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(string, forType: .string)
        #elseif os(iOS)
        UIPasteboard.general.string = string
        #endif
    }

    public static func readImageData() -> (name: String, data: Data)? {
        #if os(macOS)
        let board = NSPasteboard.general
        // Preserve compressed image bytes when the pasteboard also offers a synthesized TIFF.
        let types = board.types?.filter { UTType($0.rawValue)?.conforms(to: .image) == true } ?? []
        if let type = types.first(where: { $0 != .tiff }) ?? types.first,
           let data = board.data(forType: type) {
            let ext = UTType(type.rawValue)?.preferredFilenameExtension ?? "image"
            return ("clipboard.\(ext)", data)
        }
        guard let data = NSImage(pasteboard: board)?.tiffRepresentation else { return nil }
        return ("clipboard.tiff", data)
        #elseif os(iOS)
        guard let data = UIPasteboard.general.image?.pngData() else { return nil }
        return ("clipboard.png", data)
        #endif
    }
}

public enum HIGMotion {
    public static let snappy = Animation.snappy(duration: 0.22, extraBounce: 0.05)
    public static let smooth = Animation.smooth(duration: 0.24)
    public static let gentle = Animation.easeInOut(duration: 0.16)
}

public enum HIGScoreColor {
    public static func forScore(_ score: Double, threshold: Double = 0.0) -> Color {
        if score >= threshold + 1.5 { return .green }
        if score >= threshold - 0.5 { return .orange }
        return .red
    }

    public static func forCategory(_ category: String?) -> Color {
        switch category {
        case "recommended": return .green
        case "uncertain": return .orange
        case "rejected": return .red
        default: return .secondary
        }
    }

    public static func forRating(_ rating: String) -> Color {
        switch rating.lowercased() {
        case "general": return .green
        case "sensitive": return .blue
        case "questionable": return .orange
        case "explicit": return .red
        default: return .secondary
        }
    }
}

// MARK: - Native Liquid Glass Helpers (macOS and iOS 26+: floating chrome & controls ONLY)

public struct GlassActionGroup<Content: View>: View {
    private let spacing: CGFloat
    @ViewBuilder private let content: () -> Content

    public init(spacing: CGFloat = 8, @ViewBuilder content: @escaping () -> Content) {
        self.spacing = spacing
        self.content = content
    }

    public var body: some View {
        if #available(macOS 26.0, iOS 26.0, *) {
            GlassEffectContainer(spacing: spacing) {
                HStack(spacing: spacing) {
                    content()
                }
            }
        } else {
            HStack(spacing: spacing) {
                content()
            }
        }
    }
}

public extension View {
    /// AppKit draws white labels on the selected segment in content pickers.
    /// Toolbar segments use their own system selection material.
    internal func higSegmentedPicker() -> some View {
        self.pickerStyle(.segmented)
            #if os(macOS)
            .tint(HIGColor.filledAction)
            #endif
    }

    /// Applies native Liquid Glass to floating control chrome on macOS and iOS 26+ with a material fallback.
    /// Per Apple HIG, use ONLY on floating bars/HUDs/toasts — never on content cards or images.
    @ViewBuilder
    func floatingGlassChrome<S: InsettableShape>(in shape: S = Capsule(), interactive: Bool = false) -> some View {
        if #available(macOS 26.0, iOS 26.0, *) {
            if interactive {
                self.glassEffect(.regular.interactive(), in: shape)
            } else {
                self.glassEffect(.regular, in: shape)
            }
        } else {
            self
                .background(.regularMaterial, in: shape)
                .overlay(shape.strokeBorder(HIGColor.separator.opacity(0.6), lineWidth: 0.5))
                .shadow(color: .black.opacity(0.14), radius: 10, y: 4)
        }
    }

    @ViewBuilder
    func higGlassButton(prominent: Bool = false) -> some View {
        if #available(macOS 26.0, iOS 26.0, *) {
            if prominent {
                self.buttonStyle(.glassProminent)
            } else {
                self.buttonStyle(.glass)
            }
        } else {
            if prominent {
                self.buttonStyle(.borderedProminent)
            } else {
                self.buttonStyle(.bordered)
            }
        }
    }

    func higContentCard(selected: Bool = false, cornerRadius: CGFloat = 12) -> some View {
        self
            .background(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .fill(HIGColor.controlBackground)
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(
                        selected ? Color.accentColor : HIGColor.separator.opacity(0.55),
                        lineWidth: selected ? 2 : 0.75
                    )
            )
    }
}

// MARK: - Compact Semantic Badges & Empty States

public struct MetricPill: View {
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    public let text: String
    public var tint: Color = .secondary
    public var monospaced: Bool = true

    public init(_ text: String, tint: Color = .secondary, monospaced: Bool = true) {
        self.text = text
        self.tint = tint
        self.monospaced = monospaced
    }

    public var body: some View {
        Text(text)
            .font(monospaced ? .caption.monospacedDigit().weight(.medium) : .caption.weight(.medium))
            .foregroundStyle(.primary)
            .padding(.horizontal, 7)
            .padding(.vertical, 3)
            .background(
                // A capsule cuts into the first and last lines at large text sizes.
                RoundedRectangle(cornerRadius: 10, style: .continuous)
                    .fill(tint.opacity(tint == .secondary ? 0.12 : 0.16))
            )
            .contentTransition(reduceMotion ? .identity : .numericText())
    }
}

public struct HIGEmptyState: View {
    public let title: String
    public let symbol: String
    public var message: String?
    public var actionTitle: String?
    public var action: (() -> Void)?

    public init(
        _ title: String,
        symbol: String,
        message: String? = nil,
        actionTitle: String? = nil,
        action: (() -> Void)? = nil
    ) {
        self.title = title
        self.symbol = symbol
        self.message = message
        self.actionTitle = actionTitle
        self.action = action
    }

    public var body: some View {
        ContentUnavailableView {
            Label {
                Text(title).foregroundStyle(Color.primary)
            } icon: {
                Image(systemName: symbol).foregroundStyle(HIGColor.detailText)
            }
        } description: {
            if let message, !message.isEmpty {
                Text(message)
                    .foregroundStyle(HIGColor.detailText)
            }
        } actions: {
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(.borderedProminent)
                    .tint(HIGColor.filledAction)
                    #if os(iOS)
                    .controlSize(.large)
                    #endif
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }
}

// MARK: - High-Performance Hardware-Decoded Remote Image View

public struct RemoteImageView: View {
    @Environment(AppState.self) private var appState
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    public let path: String
    public var maxPixelSize: Int? = 512
    public var contentMode: ContentMode = .fit

    @ViewState private var cgImage: CGImage?
    @ViewState private var failed = false

    public init(path: String, maxPixelSize: Int? = 512, contentMode: ContentMode = .fit) {
        self.path = path
        self.maxPixelSize = maxPixelSize
        self.contentMode = contentMode
    }

    public var body: some View {
        ZStack {
            if let cgImage {
                Image(decorative: cgImage, scale: 1.0)
                    .resizable()
                    .aspectRatio(contentMode: contentMode)
                    .transition(reduceMotion ? .identity : .opacity.animation(.easeOut(duration: 0.14)))
            } else if failed {
                Image(systemName: "photo.badge.exclamationmark")
                    .font(.title3)
                    .foregroundStyle(.secondary)
            } else {
                ProgressView()
                    .controlSize(.small)
            }
        }
        .task(id: "\(path)|\(maxPixelSize ?? 0)|\(appState.sfwNonce)") {
            failed = false
            guard !path.isEmpty else {
                cgImage = nil
                failed = true
                return
            }
            let key = maxPixelSize.map { "\(path)#\($0)" } ?? path
            if let cached = appState.imageCache.cachedImage(forKey: key) {
                cgImage = cached
                return
            }
            cgImage = nil
            do {
                let loaded = try await appState.imageCache.image(path: path, maxPixelSize: maxPixelSize)
                if !Task.isCancelled {
                    cgImage = loaded
                }
            } catch is CancellationError {
                // Keep placeholder quietly when cancelled by navigation or cache purge.
            } catch {
                if !Task.isCancelled {
                    failed = true
                }
            }
        }
    }
}

#if os(macOS)
// MARK: - Native AppKit Pinch-to-Zoom & 100% Loupe Image Viewer

public struct ZoomableImageView: NSViewRepresentable {
    public let cgImage: CGImage?
    public var loupe100: Bool = false
    public var onClick: (() -> Void)? = nil
    public var onSwipeChanged: ((CGFloat) -> Void)? = nil
    public var onSwipeEnded: ((CGFloat) -> Void)? = nil

    public init(
        cgImage: CGImage?,
        loupe100: Bool = false,
        onClick: (() -> Void)? = nil,
        onSwipeChanged: ((CGFloat) -> Void)? = nil,
        onSwipeEnded: ((CGFloat) -> Void)? = nil
    ) {
        self.cgImage = cgImage
        self.loupe100 = loupe100
        self.onClick = onClick
        self.onSwipeChanged = onSwipeChanged
        self.onSwipeEnded = onSwipeEnded
    }

    public func makeNSView(context: Context) -> NSScrollView {
        let scroll = ZoomScrollView()
        scroll.wantsLayer = true
        scroll.contentView.wantsLayer = true
        scroll.drawsBackground = false
        scroll.hasVerticalScroller = false
        scroll.hasHorizontalScroller = false
        scroll.allowsMagnification = true
        scroll.minMagnification = 1.0
        scroll.maxMagnification = 8.0
        scroll.autohidesScrollers = true
        scroll.borderType = .noBorder

        let imageView = NSImageView()
        imageView.imageScaling = .scaleProportionallyUpOrDown
        imageView.imageAlignment = .alignCenter
        imageView.animates = false
        scroll.documentView = imageView
        return scroll
    }

    public func updateNSView(_ scroll: NSScrollView, context: Context) {
        guard let zoomScroll = scroll as? ZoomScrollView,
              let imageView = scroll.documentView as? NSImageView else { return }

        zoomScroll.onClick = onClick
        zoomScroll.onSwipeChanged = onSwipeChanged
        zoomScroll.onSwipeEnded = onSwipeEnded

        let imageChanged = zoomScroll.lastImage !== cgImage
        if imageChanged {
            zoomScroll.lastImage = cgImage
            if let cgImage {
                let nsImage = NSImage(cgImage: cgImage, size: NSSize(width: cgImage.width, height: cgImage.height))
                imageView.image = nsImage
            } else {
                imageView.image = nil
            }
        }
        let loupeChanged = zoomScroll.loupeEnabled != loupe100
        zoomScroll.loupeEnabled = loupe100
        if imageChanged || loupeChanged {
            zoomScroll.applyLayout(reset: loupeChanged)
        }
    }

    final class ZoomScrollView: NSScrollView {
        var lastImage: CGImage?
        var loupeEnabled: Bool = false
        var onClick: (() -> Void)?
        var onSwipeChanged: ((CGFloat) -> Void)?
        var onSwipeEnded: ((CGFloat) -> Void)?
        private var displayScale: CGFloat = 0
        private var mouseDownPoint: NSPoint?
        private var swipeActive = false
        private var swipeAxisLocked: Bool? = nil // true = horizontal swipe, false = vertical ignore
        private var swipeTotalX: CGFloat = 0
        private var swipeTotalY: CGFloat = 0

        private var isZoomedIn: Bool {
            loupeEnabled || magnification > 1.01
        }

        override func mouseDown(with event: NSEvent) {
            mouseDownPoint = convert(event.locationInWindow, from: nil)
            super.mouseDown(with: event)
        }

        override func mouseUp(with event: NSEvent) {
            if let start = mouseDownPoint, onClick != nil, !isZoomedIn {
                let end = convert(event.locationInWindow, from: nil)
                if hypot(end.x - start.x, end.y - start.y) <= 5 {
                    mouseDownPoint = nil
                    onClick?()
                    return
                }
            }
            mouseDownPoint = nil
            super.mouseUp(with: event)
        }

        override func scrollWheel(with event: NSEvent) {
            if event.phase.contains(.cancelled), swipeActive || (!isZoomedIn && onSwipeEnded != nil) {
                finishSwipe(0)
                return
            }
            guard onSwipeChanged != nil || onSwipeEnded != nil,
                  !isZoomedIn,
                  event.hasPreciseScrollingDeltas else {
                super.scrollWheel(with: event)
                return
            }
            // Ignore macOS momentum tail so a single flick never double-triggers the next card.
            guard event.momentumPhase.isEmpty else { return }

            switch event.phase {
            case .began:
                swipeActive = true
                swipeAxisLocked = nil
                swipeTotalX = event.scrollingDeltaX
                swipeTotalY = event.scrollingDeltaY
            case .changed:
                if !swipeActive {
                    swipeActive = true
                    swipeAxisLocked = nil
                    swipeTotalX = 0
                    swipeTotalY = 0
                }
                swipeTotalX += event.scrollingDeltaX
                swipeTotalY += event.scrollingDeltaY
                if swipeAxisLocked == nil, hypot(swipeTotalX, swipeTotalY) >= 4 {
                    swipeAxisLocked = abs(swipeTotalX) >= abs(swipeTotalY) * 1.1
                }
                if swipeAxisLocked == true {
                    onSwipeChanged?(swipeTotalX)
                }
            case .ended:
                finishSwipe(swipeActive && swipeAxisLocked == true ? swipeTotalX : 0)
            default:
                break
            }
        }

        private func finishSwipe(_ distance: CGFloat) {
            swipeActive = false
            swipeAxisLocked = nil
            swipeTotalX = 0
            swipeTotalY = 0
            onSwipeEnded?(distance)
        }

        override func layout() {
            super.layout()
            applyLayout()
        }

        override func viewDidChangeBackingProperties() {
            super.viewDidChangeBackingProperties()
            needsLayout = true
        }

        func applyLayout(reset: Bool = false) {
            guard let imageView = documentView as? NSImageView else { return }
            if reset && magnification != 1 { magnification = 1 }
            // The clip view's bounds shrink during a pinch. Using its unscaled
            // frame keeps the document stable as NSScrollView magnifies it.
            let viewport = contentView.frame.size
            guard viewport.width > 1, viewport.height > 1 else { return }
            let scale = window?.backingScaleFactor ?? 2
            var size = viewport
            if loupeEnabled, let image = lastImage {
                let native = NSSize(width: CGFloat(image.width) / scale, height: CGFloat(image.height) / scale)
                if imageView.imageScaling != .scaleNone { imageView.imageScaling = .scaleNone }
                if imageView.image?.size != native { imageView.image?.size = native }
                size = NSSize(width: max(viewport.width, native.width), height: max(viewport.height, native.height))
            } else {
                if imageView.imageScaling != .scaleProportionallyUpOrDown {
                    imageView.imageScaling = .scaleProportionallyUpOrDown
                }
            }
            if imageView.frame.size != size { imageView.frame = NSRect(origin: .zero, size: size) }
            if reset || displayScale != scale {
                displayScale = scale
                contentView.scroll(to: NSPoint(
                    x: max(0, (size.width - viewport.width) / 2),
                    y: max(0, (size.height - viewport.height) / 2)
                ))
                reflectScrolledClipView(contentView)
            }
            let scrollX = size.width * magnification > viewport.width + 0.5
            let scrollY = size.height * magnification > viewport.height + 0.5
            if hasHorizontalScroller != scrollX { hasHorizontalScroller = scrollX }
            if hasVerticalScroller != scrollY { hasVerticalScroller = scrollY }
        }
    }
}
#elseif os(iOS)
// MARK: - Native UIKit Pinch-to-Zoom & 100% Loupe Image Viewer

public struct ZoomableImageView: UIViewRepresentable {
    public let cgImage: CGImage?
    public var loupe100: Bool
    public var onClick: (() -> Void)?
    public var onSwipeChanged: ((CGFloat) -> Void)?
    public var onSwipeEnded: ((CGFloat) -> Void)?

    public init(
        cgImage: CGImage?,
        loupe100: Bool = false,
        onClick: (() -> Void)? = nil,
        onSwipeChanged: ((CGFloat) -> Void)? = nil,
        onSwipeEnded: ((CGFloat) -> Void)? = nil
    ) {
        self.cgImage = cgImage
        self.loupe100 = loupe100
        self.onClick = onClick
        self.onSwipeChanged = onSwipeChanged
        self.onSwipeEnded = onSwipeEnded
    }

    public func makeCoordinator() -> Coordinator { Coordinator() }

    public func makeUIView(context: Context) -> UIScrollView {
        let scroll = ZoomScrollView()
        scroll.delegate = context.coordinator
        scroll.minimumZoomScale = 1.0
        scroll.maximumZoomScale = 8.0
        scroll.contentInsetAdjustmentBehavior = .never
        scroll.showsHorizontalScrollIndicator = false
        scroll.showsVerticalScrollIndicator = false
        scroll.imageView.contentMode = .scaleAspectFit
        scroll.addSubview(scroll.imageView)

        scroll.singleTapGesture.addTarget(scroll, action: #selector(ZoomScrollView.singleTap))
        scroll.doubleTapGesture.addTarget(scroll, action: #selector(ZoomScrollView.doubleTap(_:)))
        scroll.doubleTapGesture.numberOfTapsRequired = 2
        scroll.singleTapGesture.require(toFail: scroll.doubleTapGesture)
        scroll.addGestureRecognizer(scroll.singleTapGesture)
        scroll.addGestureRecognizer(scroll.doubleTapGesture)

        scroll.swipe.delegate = context.coordinator
        scroll.swipe.maximumNumberOfTouches = 1
        scroll.addGestureRecognizer(scroll.swipe)
        scroll.panGestureRecognizer.require(toFail: scroll.swipe)
        return scroll
    }

    public func updateUIView(_ uiView: UIScrollView, context: Context) {
        guard let scroll = uiView as? ZoomScrollView else { return }
        scroll.onClick = onClick
        scroll.onSwipeChanged = onSwipeChanged
        scroll.onSwipeEnded = onSwipeEnded
        scroll.reduceMotion = context.environment.accessibilityReduceMotion
        scroll.syncTapGestures()
        if scroll.imageView.image?.cgImage !== cgImage || scroll.loupeEnabled != loupe100 {
            scroll.imageView.image = cgImage.map { UIImage(cgImage: $0) }
            scroll.loupeEnabled = loupe100
            scroll.resetLayout()
        }
    }

    @MainActor
    public final class Coordinator: NSObject, UIScrollViewDelegate, UIGestureRecognizerDelegate {
        public func viewForZooming(in scrollView: UIScrollView) -> UIView? {
            (scrollView as? ZoomScrollView)?.imageView
        }

        public func scrollViewDidZoom(_ scrollView: UIScrollView) {
            guard let scroll = scrollView as? ZoomScrollView else { return }
            scroll.centerImage()
            scroll.syncTapGestures()
        }

        public func scrollViewWillBeginZooming(_ scrollView: UIScrollView, with view: UIView?) {
            // A second finger can turn a horizontal drag into a pinch.
            guard let scroll = scrollView as? ZoomScrollView else { return }
            scroll.swipe.isEnabled = false
            scroll.swipe.isEnabled = true
        }

        public func gestureRecognizerShouldBegin(_ gestureRecognizer: UIGestureRecognizer) -> Bool {
            guard let scroll = gestureRecognizer.view as? ZoomScrollView, scroll.canSwipe else { return false }
            let velocity = scroll.swipe.velocity(in: scroll)
            return abs(velocity.x) > abs(velocity.y) * 1.1
        }

        public func gestureRecognizer(
            _ gestureRecognizer: UIGestureRecognizer,
            shouldRecognizeSimultaneouslyWith otherGestureRecognizer: UIGestureRecognizer
        ) -> Bool {
            otherGestureRecognizer === (gestureRecognizer.view as? UIScrollView)?.pinchGestureRecognizer
        }
    }

    private final class ZoomScrollView: UIScrollView {
        let imageView = UIImageView()
        let singleTapGesture = UITapGestureRecognizer()
        let doubleTapGesture = UITapGestureRecognizer()
        lazy var swipe = UIPanGestureRecognizer(target: self, action: #selector(handleSwipe(_:)))
        var loupeEnabled = false
        var reduceMotion = false
        var onClick: (() -> Void)?
        var onSwipeChanged: ((CGFloat) -> Void)?
        var onSwipeEnded: ((CGFloat) -> Void)?
        private var viewport: CGSize = .zero
        private var displayScale: CGFloat = 0

        func syncTapGestures() {
            singleTapGesture.isEnabled = (onClick != nil)
            // When single-tap is an active action (e.g. Arena voting), disable double-tap at rest
            // so UIKit fires singleTap in 0 ms instead of waiting ~350 ms for double-tap failure.
            // Pinch-to-zoom remains active; once zoomed in, double-tap re-enables to reset zoom.
            doubleTapGesture.isEnabled = (onClick == nil) || zoomScale > 1.01
        }

        private var atRest: Bool {
            !loupeEnabled && zoomScale <= 1.01 && !isZooming && !isZoomBouncing
        }

        var canSwipe: Bool {
            atRest && (onSwipeChanged != nil || onSwipeEnded != nil)
        }

        @objc func singleTap() {
            if atRest { onClick?() }
        }

        @objc func doubleTap(_ tap: UITapGestureRecognizer) {
            if zoomScale > 1.01 {
                setZoomScale(minimumZoomScale, animated: !reduceMotion)
            } else {
                let point = tap.location(in: imageView)
                let size = CGSize(width: bounds.width / 2.5, height: bounds.height / 2.5)
                zoom(to: CGRect(x: point.x - size.width / 2, y: point.y - size.height / 2,
                                width: size.width, height: size.height), animated: !reduceMotion)
            }
        }

        @objc private func handleSwipe(_ pan: UIPanGestureRecognizer) {
            switch pan.state {
            case .cancelled:
                onSwipeEnded?(0)
            case .began, .changed:
                if canSwipe { onSwipeChanged?(pan.translation(in: self).x) }
            case .ended:
                if canSwipe { onSwipeEnded?(pan.translation(in: self).x) }
            default:
                break
            }
        }

        func resetLayout() {
            viewport = .zero
            setNeedsLayout()
            syncTapGestures()
        }

        override func layoutSubviews() {
            super.layoutSubviews()
            let scale = max(1, traitCollection.displayScale)
            guard bounds.width > 0, bounds.height > 0,
                  viewport != bounds.size || displayScale != scale else { return }
            viewport = bounds.size
            displayScale = scale
            setZoomScale(minimumZoomScale, animated: false)
            let pixels = imageView.image?.size ?? .zero
            let factor = loupeEnabled ? 1 / scale : min(viewport.width / max(1, pixels.width),
                                                        viewport.height / max(1, pixels.height))
            let size = CGSize(width: pixels.width * factor, height: pixels.height * factor)
            imageView.frame = CGRect(origin: .zero, size: size)
            contentSize = size
            centerImage()
            contentOffset = CGPoint(x: (size.width - viewport.width) / 2, y: (size.height - viewport.height) / 2)
        }

        func centerImage() {
            let x = max(0, (bounds.width - imageView.frame.width) / 2)
            let y = max(0, (bounds.height - imageView.frame.height) / 2)
            contentInset = UIEdgeInsets(top: y, left: x, bottom: y, right: x)
        }
    }
}
#endif
