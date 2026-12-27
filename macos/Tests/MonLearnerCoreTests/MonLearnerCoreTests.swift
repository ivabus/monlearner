import CoreGraphics
import Foundation
import ImageIO
import Testing
@testable import MonLearnerCore

@Test func apiClientURLBuilderMergesQueryItems() {
    let client = APIClient(baseURL: URL(string: "http://127.0.0.1:8766")!)
    let url1 = client.url(path: "/api/arena/pairs", query: [
        URLQueryItem(name: "mode", value: "mixed"),
        URLQueryItem(name: "count", value: "6"),
    ])
    #expect(url1.absoluteString == "http://127.0.0.1:8766/api/arena/pairs?mode=mixed&count=6")

    let url2 = client.url(path: "/api/arena/image?md5=abc&thumb=1", query: [
        URLQueryItem(name: "gallery", value: "default"),
    ])
    #expect(url2.absoluteString == "http://127.0.0.1:8766/api/arena/image?md5=abc&thumb=1&gallery=default")
}

@Test func decodeArenaItemHandlesStringAndIntImageID() throws {
    let jsonStringID = """
    {
      "image_id": "12003",
      "md5": "00000000000000000000000000000001",
      "gallery": "default",
      "rating": "general",
      "source": "import_dataset",
      "label": 1,
      "preview_url": "/api/arena/image?md5=00000000000000000000000000000001&thumb=1",
      "original_url": "/api/arena/image?md5=00000000000000000000000000000001",
      "init_elo": 1500,
      "elo": 1620.5,
      "score": 2.45,
      "model_score": 3.1,
      "matches": 4,
      "wins": 3,
      "losses": 1,
      "draws": 0,
      "variant_count": 3,
      "variant_group_id": "vg_abc123"
    }
    """
    let item = try JSONDecoder().decode(ArenaItemDTO.self, from: Data(jsonStringID.utf8))
    #expect(item.image_id == "12003")
    #expect(item.variant_count == 3)
    #expect(item.variant_group_id == "vg_abc123")

    let jsonIntID = jsonStringID.replacingOccurrences(of: "\"12003\"", with: "12003")
    let item2 = try JSONDecoder().decode(ArenaItemDTO.self, from: Data(jsonIntID.utf8))
    #expect(item2.image_id == "12003")
}

@Test func imageCacheDecodesPNGAndPurgesCleanly() {
    let colorSpace = CGColorSpace(name: CGColorSpace.displayP3)!
    let ctx = CGContext(
        data: nil,
        width: 8,
        height: 8,
        bitsPerComponent: 8,
        bytesPerRow: 0,
        space: colorSpace,
        bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue
    )!
    ctx.setFillColor(CGColor(red: 0.2, green: 0.5, blue: 0.8, alpha: 1.0))
    ctx.fill(CGRect(x: 0, y: 0, width: 8, height: 8))
    let cg = ctx.makeImage()!
    let mutable = NSMutableData()
    let dest = CGImageDestinationCreateWithData(mutable, "public.png" as CFString, 1, nil)!
    CGImageDestinationAddImage(dest, cg, nil)
    #expect(CGImageDestinationFinalize(dest))

    let decoded = ImageCache.decode(data: mutable as Data, maxPixelSize: 4)
    #expect(decoded != nil)
    #expect((decoded?.width ?? 99) <= 4)

    let tmpDir = FileManager.default.temporaryDirectory.appendingPathComponent("monlearner-cache-test-\(UUID().uuidString)")
    defer { try? FileManager.default.removeItem(at: tmpDir) }
    let cache = ImageCache(client: APIClient(), diskLimitMB: 16, diskDirectory: tmpDir)
    #expect(ImageCache.cacheKey(path: "/api/arena/image?md5=abc", maxPixelSize: 1600) == "/api/arena/image?md5=abc#1600")
    #expect(ImageCache.cacheKey(path: "/api/arena/image?md5=abc", maxPixelSize: nil) == "/api/arena/image?md5=abc")
    cache.purgeAll()
    #expect(cache.cachedImage(path: "anything", maxPixelSize: 1600) == nil)
}
