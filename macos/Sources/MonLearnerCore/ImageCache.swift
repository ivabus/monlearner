import CoreGraphics
import CryptoKit
import Foundation
import ImageIO
import Synchronization

private actor DecodeLimiter {
    private var available: Int
    private var waiters: [(id: UUID, continuation: CheckedContinuation<Void, Error>)] = []

    init(limit: Int = 2) {
        self.available = max(1, limit)
    }

    func acquire() async throws {
        try Task.checkCancellation()
        if available > 0 {
            available -= 1
            return
        }
        let id = UUID()
        try await withTaskCancellationHandler {
            try await self.waitForSlot(id: id)
        } onCancel: {
            Task { await self.cancelWaiter(id: id) }
        }
    }

    private func waitForSlot(id: UUID) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            if Task.isCancelled {
                continuation.resume(throwing: CancellationError())
            } else {
                waiters.append((id, continuation))
            }
        }
    }

    func release() {
        if let next = waiters.first {
            waiters.removeFirst()
            next.continuation.resume()
        } else {
            available += 1
        }
    }

    private func cancelWaiter(id: UUID) {
        guard let idx = waiters.firstIndex(where: { $0.id == id }) else { return }
        let entry = waiters.remove(at: idx)
        entry.continuation.resume(throwing: CancellationError())
    }
}

public final class ImageCache: @unchecked Sendable {
    private final class Box: NSObject {
        let image: CGImage
        init(_ image: CGImage) { self.image = image }
    }

    private let cache = NSCache<NSString, Box>()
    private let client: APIClient
    private let lock = NSLock()
    private var generation: UInt64 = 0
    private var inFlight: [String: (gen: UInt64, task: Task<CGImage, Error>)] = [:]
    private let fullDecodeLimiter = DecodeLimiter(limit: 2)
    private let thumbnailDecodeLimiter = DecodeLimiter(limit: 6)
    private static let liveDirectories = Mutex<Set<String>>([])
    private let baseDiskDirectory: URL?
    private var diskDirectory: URL?
    private var isPruning = false
    private let diskLimitBytes: Int
    private var writesSincePrune = 0
    private var bytesSincePrune = 0
    private var pruneDue: Bool {
        writesSincePrune >= 40 || bytesSincePrune >= min(16 * 1024 * 1024, diskLimitBytes / 8)
    }

    public init(
        client: APIClient,
        memoryLimitMB: Int = 256,
        diskLimitMB: Int = 512,
        diskDirectory: URL? = nil
    ) {
        self.client = client
        self.diskLimitBytes = max(0, diskLimitMB) * 1024 * 1024
        cache.countLimit = 800
        cache.totalCostLimit = max(32, memoryLimitMB) * 1024 * 1024

        let base = diskDirectory ?? FileManager.default
            .urls(for: .cachesDirectory, in: .userDomainMask).first?
            .appendingPathComponent("dev.ivabus.monlearner/images", isDirectory: true)
        self.baseDiskDirectory = diskLimitMB > 0 ? base : nil
        self.diskDirectory = baseDiskDirectory.map(Self.freshDirectory)
        if let baseDiskDirectory {
            Task.detached(priority: .background) {
                Self.cleanOldDirectories(in: baseDiskDirectory)
            }
        }
    }

    deinit {
        if let diskDirectory {
            _ = Self.liveDirectories.withLock { $0.remove(diskDirectory.lastPathComponent) }
        }
    }

    // Register before the first write so cleanup from another client cannot retire a live cache.
    private static func freshDirectory(in base: URL) -> URL {
        let name = UUID().uuidString
        _ = liveDirectories.withLock { $0.insert(name) }
        return base.appendingPathComponent(name, isDirectory: true)
    }

    private static func cleanOldDirectories(in base: URL) {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(at: base, includingPropertiesForKeys: nil) else { return }
        for entry in entries {
            let name = entry.lastPathComponent
            if entry.hasDirectoryPath, UUID(uuidString: name) != nil {
                guard !liveDirectories.withLock({ $0.contains(name) }) else { continue }
            } else {
                // Older releases stored SHA-256 files directly in the cache root.
                guard name.count == 64, name.allSatisfy(\.isHexDigit), !entry.hasDirectoryPath else { continue }
            }
            try? fm.removeItem(at: entry)
        }
    }

    public static func cacheKey(path: String, maxPixelSize: Int? = nil) -> String {
        maxPixelSize.map { "\(path)#\($0)" } ?? path
    }

    public func updateMemoryLimit(mb: Int) {
        cache.totalCostLimit = max(32, mb) * 1024 * 1024
    }

    public func purgeAll() {
        let (tasks, retired) = lock.withLock {
            generation &+= 1
            let active = inFlight.values.map(\.task)
            inFlight.removeAll()
            cache.removeAllObjects()
            let retired = diskDirectory
            diskDirectory = baseDiskDirectory.map(Self.freshDirectory)
            writesSincePrune = 0
            bytesSincePrune = 0
            return (active, retired)
        }
        for task in tasks { task.cancel() }
        if let retired {
            Task.detached(priority: .background) {
                try? FileManager.default.removeItem(at: retired)
                _ = Self.liveDirectories.withLock { $0.remove(retired.lastPathComponent) }
            }
        }
    }

    public func cachedImage(forKey key: String) -> CGImage? {
        cache.object(forKey: key as NSString)?.image
    }

    public func cachedImage(path: String, maxPixelSize: Int? = nil) -> CGImage? {
        cachedImage(forKey: Self.cacheKey(path: path, maxPixelSize: maxPixelSize))
    }

    public func image(path: String, maxPixelSize: Int? = nil) async throws -> CGImage {
        let key = Self.cacheKey(path: path, maxPixelSize: maxPixelSize)
        if let hit = cachedImage(forKey: key) {
            return hit
        }
        let (expectedGen, task): (UInt64, Task<CGImage, Error>) = lock.withLock {
            let currentGen = generation
            if let existing = inFlight[key], existing.gen == currentGen {
                return (currentGen, existing.task)
            }
            let directory = diskDirectory
            let created = Task.detached(priority: .userInitiated) { [weak self, client] () throws -> CGImage in
                try Task.checkCancellation()
                guard let self else { throw CancellationError() }
                let file = directory.map { self.diskFileURL(forPath: path, in: $0) }
                if let file, let data = try? Data(contentsOf: file) {
                    if let image = try await self.decodeLimited(data, maxPixelSize: maxPixelSize) {
                        try? FileManager.default.setAttributes([.modificationDate: Date()], ofItemAtPath: file.path)
                        guard self.storeIfCurrent(image, forKey: key, expectedGen: currentGen) else {
                            throw CancellationError()
                        }
                        return image
                    }
                    try? FileManager.default.removeItem(at: file)
                }

                try Task.checkCancellation()
                let (data, meta) = try await client.getData(path)
                guard let image = try await self.decodeLimited(data, maxPixelSize: maxPixelSize) else {
                    throw APIError(status: 200, message: "Не удалось декодировать изображение.")
                }
                if let file, Self.allowsDiskStorage(meta) {
                    self.writeDiskCache(data, to: file, expectedGen: currentGen)
                }
                guard self.storeIfCurrent(image, forKey: key, expectedGen: currentGen) else {
                    throw CancellationError()
                }
                return image
            }
            inFlight[key] = (currentGen, created)
            return (currentGen, created)
        }
        defer {
            lock.withLock {
                if let entry = inFlight[key], entry.gen == expectedGen, entry.task == task {
                    inFlight.removeValue(forKey: key)
                }
            }
        }
        return try await task.value
    }

    public func prefetch(paths: [String], maxPixelSize: Int? = 1600) {
        let gen = currentGeneration()
        for path in paths.prefix(12) where !path.isEmpty {
            let key = Self.cacheKey(path: path, maxPixelSize: maxPixelSize)
            if cachedImage(forKey: key) != nil { continue }
            Task.detached(priority: .utility) { [weak self] in
                guard let self, self.currentGeneration() == gen else { return }
                _ = try? await self.image(path: path, maxPixelSize: maxPixelSize)
            }
        }
    }

    private func currentGeneration() -> UInt64 {
        lock.withLock { generation }
    }

    private func storeIfCurrent(_ image: CGImage, forKey key: String, expectedGen: UInt64) -> Bool {
        lock.withLock {
            guard generation == expectedGen else { return false }
            let cost = max(1, image.bytesPerRow * image.height)
            cache.setObject(Box(image), forKey: key as NSString, cost: cost)
            return true
        }
    }

    // MARK: - L2 Bounded Disk Cache (purged atomically on SFW toggle)

    private func diskFileURL(forPath path: String, in directory: URL) -> URL {
        let full = client.url(path: path).absoluteString
        let digest = SHA256.hash(data: Data(full.utf8))
        let hex = digest.map { String(format: "%02x", $0) }.joined()
        return directory.appendingPathComponent(hex)
    }

    static func allowsDiskStorage(_ meta: HTTPResponseMeta) -> Bool {
        let directives = meta.header("Cache-Control")?.split(separator: ",") ?? []
        return !directives.contains { $0.trimmingCharacters(in: .whitespaces).lowercased() == "no-store" }
    }

    private func writeDiskCache(_ data: Data, to file: URL, expectedGen: UInt64) {
        guard !data.isEmpty, data.count <= min(diskLimitBytes, 24 * 1024 * 1024),
              currentGeneration() == expectedGen else { return }
        let directory = file.deletingLastPathComponent()
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try data.write(to: file, options: .atomic)
        } catch {
            return
        }
        // A purge may have retired this generation before the directory was created.
        guard currentGeneration() == expectedGen else {
            try? FileManager.default.removeItem(at: file)
            return
        }
        let shouldPrune = lock.withLock {
            guard generation == expectedGen else { return false }
            writesSincePrune += 1
            bytesSincePrune += data.count
            guard pruneDue, !isPruning else { return false }
            isPruning = true
            writesSincePrune = 0
            bytesSincePrune = 0
            return true
        }
        if shouldPrune {
            Task.detached(priority: .background) { [weak self] in
                self?.pruneDiskCache(startingWith: directory)
            }
        }
    }

    private func pruneDiskCache(startingWith directory: URL) {
        var pending: URL? = directory
        while let current = pending {
            pruneDiskCacheIfNeeded(in: current)
            pending = lock.withLock {
                if pruneDue {
                    writesSincePrune = 0
                    bytesSincePrune = 0
                    return diskDirectory
                }
                isPruning = false
                return nil
            }
        }
    }

    private func pruneDiskCacheIfNeeded(in diskDirectory: URL) {
        let fm = FileManager.default
        let keys: [URLResourceKey] = [.fileSizeKey, .contentModificationDateKey]
        guard let urls = try? fm.contentsOfDirectory(at: diskDirectory, includingPropertiesForKeys: keys) else {
            return
        }
        var entries: [(url: URL, size: Int, date: Date)] = []
        var total = 0
        for url in urls {
            guard let values = try? url.resourceValues(forKeys: Set(keys)),
                  let size = values.fileSize else { continue }
            total += size
            entries.append((url, size, values.contentModificationDate ?? .distantPast))
        }
        guard total > diskLimitBytes else { return }
        let target = Int(Double(diskLimitBytes) * 0.75)
        entries.sort { $0.date < $1.date }
        for entry in entries where total > target {
            try? fm.removeItem(at: entry.url)
            total -= entry.size
        }
    }

    private func decodeLimited(_ data: Data, maxPixelSize: Int?) async throws -> CGImage? {
        let limiter = maxPixelSize == nil ? fullDecodeLimiter : thumbnailDecodeLimiter
        try await limiter.acquire()
        let image = Task.isCancelled ? nil : Self.decode(data: data, maxPixelSize: maxPixelSize)
        await limiter.release()
        try Task.checkCancellation()
        return image
    }

    public static func decode(data: Data, maxPixelSize: Int? = nil) -> CGImage? {
        guard let source = CGImageSourceCreateWithData(data as CFData, nil) else { return nil }
        var pixelLimit = maxPixelSize
        if pixelLimit == nil,
           let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
           let orientation = properties[kCGImagePropertyOrientation] as? Int, orientation != 1 {
            guard let width = properties[kCGImagePropertyPixelWidth] as? Int,
                  let height = properties[kCGImagePropertyPixelHeight] as? Int else { return nil }
            pixelLimit = max(width, height)
        }
        if let pixelLimit {
            guard pixelLimit > 0 else { return nil }
            let opts: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceShouldCacheImmediately: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceThumbnailMaxPixelSize: pixelLimit,
            ]
            return CGImageSourceCreateThumbnailAtIndex(source, 0, opts as CFDictionary)
        }
        let opts: [CFString: Any] = [kCGImageSourceShouldCacheImmediately: true]
        return CGImageSourceCreateImageAtIndex(source, 0, opts as CFDictionary)
    }
}
