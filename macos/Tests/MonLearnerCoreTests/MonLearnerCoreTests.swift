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

@Test func authorizationIsScopedToServerOrigin() {
    let value = UUID().uuidString
    let client = APIClient(baseURL: URL(string: "https://Example.org/base")!, apiToken: value)
    for path in ["/api/config", "https://example.org:443/image", "https://EXAMPLE.org/preview"] {
        #expect(client.request(path: path).value(forHTTPHeaderField: "Authorization") == "Bearer \(value)")
    }
    for path in ["http://example.org/image", "https://example.org:8443/image", "HTTPS://elsewhere.invalid/",
                 "https://example.org.invalid/image", "https://example.org@elsewhere.invalid/"] {
        let request = client.request(path: path, extraHeaders: ["authorization": value])
        #expect(request.value(forHTTPHeaderField: "Authorization") == nil)
    }
    #expect(APIClient().request(path: "/api/sfw").value(forHTTPHeaderField: "Authorization") == nil)
}

private final class AuthProbeProtocol: URLProtocol, @unchecked Sendable {
    override class func canInit(with request: URLRequest) -> Bool { true }
    override class func canonicalRequest(for request: URLRequest) -> URLRequest { request }

    override func startLoading() {
        let url = request.url!
        let response = HTTPURLResponse(url: url, statusCode: url.port!, httpVersion: nil, headerFields: nil)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}
}

@Test func serverManagerStopsBeforeAutostartOnAuthFailure() async {
    let configuration = URLSessionConfiguration.ephemeral
    configuration.protocolClasses = [AuthProbeProtocol.self]
    let manager = ServerManager(probeConfiguration: configuration)
    for status in [401, 403] {
        let client = APIClient(baseURL: URL(string: "http://127.0.0.1:\(status)")!)
        let result = await manager.ensureRunning(client: client, autoStart: true, workspace: URL(fileURLWithPath: "/dev/null"))
        #expect(result == .authorizationFailed(status))
        #expect(!manager.isManaging(client.baseURL))
    }
}

@Test func viewerSeedIsPositiveDecimalInt64() {
    for _ in 0..<100 {
        let seed = ViewerSeed.generate()
        #expect(ViewerSeed.isValid(seed))
        #expect(Int64(seed).map { String($0) } == seed)
    }
    #expect(ViewerSeed.isValid("1"))
    #expect(ViewerSeed.isValid(String(Int64.max)))
    for invalid in ["", "0", "000", "-5", "+42", " 15", "123a", "0x12", "9223372036854775808"] {
        #expect(!ViewerSeed.isValid(invalid))
    }
}

@Test func inspectedImageUsesCompositeIdentity() {
    let image = InspectedImage(md5: "abc", imageID: "17", gallery: "default", previewURL: "/preview")
    let same = InspectedImage(md5: "abc", imageID: "17", gallery: "default", previewURL: "/other", score: 3)
    let gallery = InspectedImage(md5: "abc", imageID: "17", gallery: "streaming", previewURL: "")
    let number = InspectedImage(md5: "abc", imageID: "18", gallery: "default", previewURL: "")
    let content = InspectedImage(md5: "def", imageID: "17", gallery: "default", previewURL: "")
    #expect(image.identity == same.identity)
    #expect(Set([image.id, same.id, gallery.id, number.id, content.id]).count == 4)
}

@Test func imageCacheHonorsNoStoreAmongOtherDirectives() {
    let privateImage = HTTPResponseMeta(status: 200, headers: ["cache-control": "private, No-Store, max-age=0"])
    #expect(!ImageCache.allowsDiskStorage(privateImage))
    #expect(ImageCache.allowsDiskStorage(HTTPResponseMeta(status: 200, headers: ["Cache-Control": "private, max-age=300"])))
}

@Test func deploymentRequestHonorsLongTimeout() {
    let client = APIClient(timeout: 900)
    #expect(client.request(path: "/api/runtime/deploy-models").timeoutInterval == 900)
}
