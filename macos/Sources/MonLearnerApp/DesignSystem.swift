import AppKit
import CoreGraphics
import MonLearnerCore
import SwiftUI

// MARK: - macOS 27.0 CommandLineTools SwiftUI Property Wrapper Alias
// In MacOSX27.0.sdk, bare `@State` resolves to `SwiftUIMacros.StateMacro` (Xcode-only plugin),
// while the underlying `@frozen @propertyWrapper struct State<Value>` is directly usable via typealias.
public typealias ViewState<Value> = SwiftUI.State<Value>

// MARK: - Apple macOS HIG Motion & Semantic Tokens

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

// MARK: - Native Liquid Glass Helpers (macOS 26+ HIG: floating chrome & controls ONLY)

public struct GlassActionGroup<Content: View>: View {
    private let spacing: CGFloat
    @ViewBuilder private let content: () -> Content

    public init(spacing: CGFloat = 8, @ViewBuilder content: @escaping () -> Content) {
        self.spacing = spacing
        self.content = content
    }

    public var body: some View {
        if #available(macOS 26.0, *) {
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
    /// Applies native Liquid Glass to floating control chrome on macOS 26+ (and regularMaterial on macOS 15).
    /// Per Apple HIG, use ONLY on floating bars/HUDs/toasts — never on content cards or images.
    @ViewBuilder
    func floatingGlassChrome<S: InsettableShape>(in shape: S = Capsule(), interactive: Bool = false) -> some View {
        if #available(macOS 26.0, *) {
            if interactive {
                self.glassEffect(.regular.interactive(), in: shape)
            } else {
                self.glassEffect(.regular, in: shape)
            }
        } else {
            self
                .background(.regularMaterial, in: shape)
                .overlay(shape.strokeBorder(Color(nsColor: .separatorColor).opacity(0.6), lineWidth: 0.5))
                .shadow(color: .black.opacity(0.14), radius: 10, y: 4)
        }
    }

    @ViewBuilder
    func higGlassButton(prominent: Bool = false) -> some View {
        if #available(macOS 26.0, *) {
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
                    .fill(Color(nsColor: .controlBackgroundColor))
            )
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .strokeBorder(
                        selected ? Color.accentColor : Color(nsColor: .separatorColor).opacity(0.55),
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
                Capsule(style: .continuous)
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
            Label(title, systemImage: symbol)
        } description: {
            if let message, !message.isEmpty {
                Text(message)
            }
        } actions: {
            if let actionTitle, let action {
                Button(actionTitle, action: action)
                    .buttonStyle(.borderedProminent)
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

        let sizeChanged = zoomScroll.lastImage !== cgImage
        if sizeChanged {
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
        if sizeChanged || loupeChanged {
            zoomScroll.applyLayout(animated: !sizeChanged && !context.environment.accessibilityReduceMotion)
        }
    }

    final class ZoomScrollView: NSScrollView {
        var lastImage: CGImage?
        var loupeEnabled: Bool = false
        var onClick: (() -> Void)?
        var onSwipeChanged: ((CGFloat) -> Void)?
        var onSwipeEnded: ((CGFloat) -> Void)?
        private var lastLoupe: Bool = false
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
            applyLayout(animated: false)
        }

        func applyLayout(animated: Bool) {
            guard let imageView = documentView as? NSImageView else { return }
            if loupeEnabled && !lastLoupe {
                magnification = 1.0
            }
            let boundsSize = contentView.bounds.size
            guard boundsSize.width > 1, boundsSize.height > 1 else { return }

            if loupeEnabled, let cg = lastImage {
                let scale = window?.backingScaleFactor ?? 2.0
                let nativeW = max(boundsSize.width, CGFloat(cg.width) / scale)
                let nativeH = max(boundsSize.height, CGFloat(cg.height) / scale)
                if imageView.frame.size != NSSize(width: nativeW, height: nativeH) {
                    imageView.frame = NSRect(origin: .zero, size: NSSize(width: nativeW, height: nativeH))
                    let origin = NSPoint(
                        x: max(0, (nativeW - boundsSize.width) / 2),
                        y: max(0, (nativeH - boundsSize.height) / 2)
                    )
                    contentView.scroll(to: origin)
                    reflectScrolledClipView(contentView)
                }
                hasVerticalScroller = true
                hasHorizontalScroller = true
            } else {
                if imageView.frame.size != boundsSize {
                    imageView.frame = NSRect(origin: .zero, size: boundsSize)
                }
                if lastLoupe != loupeEnabled {
                    if animated {
                        animator().magnification = 1.0
                    } else {
                        magnification = 1.0
                    }
                }
                hasVerticalScroller = magnification > 1.01
                hasHorizontalScroller = magnification > 1.01
            }
            lastLoupe = loupeEnabled
        }
    }
}
