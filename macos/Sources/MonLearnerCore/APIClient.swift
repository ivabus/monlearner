import Foundation

public struct APIError: LocalizedError, Sendable, Equatable {
    public let status: Int
    public let message: String
    public let code: String?

    public init(status: Int, message: String, code: String? = nil) {
        self.status = status
        self.message = message
        self.code = code
    }

    public var errorDescription: String? {
        message.isEmpty ? "Ошибка сервера (HTTP \(status))" : message
    }
}

private struct ErrorBody: Decodable {
    let error: String?
    let message: String?
    let code: String?
}

public struct JSONValue: Codable, Sendable, Equatable {
    public let raw: AnySendable

    public enum AnySendable: Sendable, Equatable {
        case null
        case bool(Bool)
        case int(Int)
        case double(Double)
        case string(String)
        case array([AnySendable])
        case object([String: AnySendable])
    }

    public init(_ raw: AnySendable) {
        self.raw = raw
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if container.decodeNil() {
            raw = .null
        } else if let b = try? container.decode(Bool.self) {
            raw = .bool(b)
        } else if let i = try? container.decode(Int.self) {
            raw = .int(i)
        } else if let d = try? container.decode(Double.self) {
            raw = .double(d)
        } else if let s = try? container.decode(String.self) {
            raw = .string(s)
        } else if let arr = try? container.decode([JSONValue].self) {
            raw = .array(arr.map(\.raw))
        } else if let obj = try? container.decode([String: JSONValue].self) {
            raw = .object(obj.mapValues(\.raw))
        } else {
            throw DecodingError.dataCorruptedError(in: container, debugDescription: "Unsupported JSON value")
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch raw {
        case .null: try container.encodeNil()
        case .bool(let b): try container.encode(b)
        case .int(let i): try container.encode(i)
        case .double(let d): try container.encode(d)
        case .string(let s): try container.encode(s)
        case .array(let arr): try container.encode(arr.map(JSONValue.init))
        case .object(let obj): try container.encode(obj.mapValues(JSONValue.init))
        }
    }

    public var doubleValue: Double? {
        switch raw {
        case .double(let d): return d
        case .int(let i): return Double(i)
        default: return nil
        }
    }

    public var intValue: Int? {
        switch raw {
        case .int(let i): return i
        case .double(let d): return Int(d)
        default: return nil
        }
    }

    public var stringValue: String? {
        if case .string(let s) = raw { return s }
        return nil
    }

    public var boolValue: Bool? {
        if case .bool(let b) = raw { return b }
        return nil
    }

    public var objectValue: [String: AnySendable]? {
        if case .object(let o) = raw { return o }
        return nil
    }
}

public struct EmptyBody: Encodable, Sendable {
    public init() {}
}

public struct HTTPResponseMeta: Sendable {
    public let status: Int
    public let headers: [String: String]

    public func header(_ name: String) -> String? {
        let lower = name.lowercased()
        return headers.first(where: { $0.key.lowercased() == lower })?.value
    }
}

// URLSession can follow redirects for both API calls and image downloads.
final class OriginRedirectDelegate: NSObject, URLSessionTaskDelegate {
    func urlSession(
        _ session: URLSession, task: URLSessionTask,
        willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest,
        completionHandler: @escaping @Sendable (URLRequest?) -> Void
    ) {
        var redirected = request
        if let source = task.originalRequest?.url, let origin = APIClient.origin(of: source),
           let target = request.url, APIClient.origin(of: target) == origin {
            completionHandler(redirected)
            return
        }
        redirected.setValue(nil, forHTTPHeaderField: "Authorization")
        completionHandler(redirected)
    }
}

public final class APIClient: Sendable {
    public static func origin(of url: URL) -> String? {
        guard let scheme = url.scheme?.lowercased(), scheme == "http" || scheme == "https",
              let host = url.host?.lowercased(), !host.isEmpty else { return nil }
        return "\(scheme)://\(host):\(url.port ?? (scheme == "https" ? 443 : 80))"
    }

    public let baseURL: URL
    public let apiToken: String
    private let session: URLSession
    private let timeout: TimeInterval

    public convenience init(baseURL: URL = URL(string: "http://127.0.0.1:8766")!, apiToken: String = "") {
        self.init(baseURL: baseURL, apiToken: apiToken, timeout: 60)
    }

    public init(baseURL: URL = URL(string: "http://127.0.0.1:8766")!, apiToken: String = "", timeout: TimeInterval) {
        self.baseURL = baseURL
        self.apiToken = apiToken
        self.timeout = timeout
        let config = URLSessionConfiguration.default
        config.httpMaximumConnectionsPerHost = 12
        config.timeoutIntervalForRequest = timeout
        config.timeoutIntervalForResource = max(600, timeout + 60)
        config.requestCachePolicy = .reloadIgnoringLocalCacheData
        config.urlCache = nil
        self.session = URLSession(configuration: config, delegate: OriginRedirectDelegate(), delegateQueue: nil)
    }

    deinit { session.finishTasksAndInvalidate() }

    public func url(path: String, query: [URLQueryItem] = []) -> URL {
        if !path.hasPrefix("/"), var absolute = URLComponents(string: path),
           let scheme = absolute.scheme?.lowercased(), scheme == "http" || scheme == "https", absolute.host != nil {
            if !query.isEmpty {
                absolute.queryItems = (absolute.queryItems ?? []) + query
            }
            if let url = encodedURL(absolute) { return url }
        }
        let cleanPath = path.hasPrefix("/") ? path : "/\(path)"
        var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: false)!
        if let qIdx = cleanPath.firstIndex(of: "?") {
            components.path = String(cleanPath[..<qIdx])
            let existing = String(cleanPath[cleanPath.index(after: qIdx)...])
            var existingComp = URLComponents()
            existingComp.percentEncodedQuery = existing
            var merged = existingComp.queryItems ?? []
            merged.append(contentsOf: query)
            components.queryItems = merged.isEmpty ? nil : merged
        } else {
            components.path = cleanPath
            components.queryItems = query.isEmpty ? nil : query
        }
        return encodedURL(components) ?? baseURL.appendingPathComponent(cleanPath)
    }

    private func encodedURL(_ components: URLComponents) -> URL? {
        // URLSearchParams treats a literal plus as a space.
        var components = components
        if let query = components.percentEncodedQuery, query.contains("+") {
            components.percentEncodedQuery = query.replacingOccurrences(of: "+", with: "%2B")
        }
        return components.url
    }

    public func get<T: Decodable>(_ path: String, query: [URLQueryItem] = []) async throws -> T {
        let (data, _) = try await requestData(method: "GET", path: path, query: query, body: nil, contentType: nil)
        return try decode(T.self, from: data)
    }

    public func getWithMeta<T: Decodable>(
        _ path: String,
        query: [URLQueryItem] = []
    ) async throws -> (T, HTTPResponseMeta) {
        let (data, meta) = try await requestData(method: "GET", path: path, query: query, body: nil, contentType: nil)
        return (try decode(T.self, from: data), meta)
    }

    public func post<T: Decodable, Body: Encodable>(
        _ path: String,
        body: Body,
        query: [URLQueryItem] = []
    ) async throws -> T {
        let encoded = try JSONEncoder().encode(body)
        let (data, _) = try await requestData(
            method: "POST",
            path: path,
            query: query,
            body: encoded,
            contentType: "application/json"
        )
        return try decode(T.self, from: data)
    }

    public func post<T: Decodable>(_ path: String, query: [URLQueryItem] = []) async throws -> T {
        try await post(path, body: EmptyBody(), query: query)
    }

    public func postRawData<T: Decodable>(
        _ path: String,
        data rawBody: Data,
        contentType: String,
        query: [URLQueryItem] = [],
        extraHeaders: [String: String] = [:]
    ) async throws -> T {
        let (data, _) = try await requestData(
            method: "POST",
            path: path,
            query: query,
            body: rawBody,
            contentType: contentType,
            extraHeaders: extraHeaders
        )
        return try decode(T.self, from: data)
    }

    public func getData(_ path: String, query: [URLQueryItem] = []) async throws -> (Data, HTTPResponseMeta) {
        try await requestData(method: "GET", path: path, query: query, body: nil, contentType: nil)
    }

    func request(path: String, query: [URLQueryItem] = [], extraHeaders: [String: String] = [:]) -> URLRequest {
        var request = URLRequest(url: url(path: path, query: query), timeoutInterval: timeout)
        for (name, value) in extraHeaders where name.lowercased() != "authorization" {
            request.setValue(value, forHTTPHeaderField: name)
        }
        if !apiToken.isEmpty, let origin = Self.origin(of: baseURL),
           let target = request.url, Self.origin(of: target) == origin {
            request.setValue("Bearer \(apiToken)", forHTTPHeaderField: "Authorization")
        }
        return request
    }

    public func streamLines(_ path: String, query: [URLQueryItem] = []) -> AsyncThrowingStream<String, Error> {
        let req = request(path: path, query: query, extraHeaders: ["Accept": "text/event-stream"])
        return AsyncThrowingStream { continuation in
            let task = Task {
                do {
                    let (bytes, response) = try await self.session.bytes(for: req)
                    guard let http = response as? HTTPURLResponse else {
                        throw APIError(status: 0, message: "Некорректный ответ сервера.")
                    }
                    guard (200..<300).contains(http.statusCode) else {
                        throw APIError(status: http.statusCode, message: "HTTP \(http.statusCode)")
                    }
                    for try await line in bytes.lines {
                        if Task.isCancelled { break }
                        continuation.yield(line)
                    }
                    continuation.finish()
                } catch {
                    continuation.finish(throwing: error)
                }
            }
            continuation.onTermination = { _ in task.cancel() }
        }
    }

    private func requestData(
        method: String,
        path: String,
        query: [URLQueryItem],
        body: Data?,
        contentType: String?,
        extraHeaders: [String: String] = [:]
    ) async throws -> (Data, HTTPResponseMeta) {
        var req = request(path: path, query: query, extraHeaders: extraHeaders)
        req.httpMethod = method
        req.httpBody = body
        if let contentType {
            req.setValue(contentType, forHTTPHeaderField: "Content-Type")
        }
        let (data, response) = try await session.data(for: req)
        guard let http = response as? HTTPURLResponse else {
            throw APIError(status: 0, message: "Некорректный HTTP-ответ.")
        }
        var headers: [String: String] = [:]
        for (k, v) in http.allHeaderFields {
            if let ks = k as? String, let vs = v as? String {
                headers[ks] = vs
            }
        }
        let meta = HTTPResponseMeta(status: http.statusCode, headers: headers)
        guard (200..<300).contains(http.statusCode) else {
            if let parsed = try? JSONDecoder().decode(ErrorBody.self, from: data) {
                throw APIError(
                    status: http.statusCode,
                    message: parsed.error ?? parsed.message ?? "HTTP \(http.statusCode)",
                    code: parsed.code
                )
            }
            let text = String(data: data, encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
            throw APIError(status: http.statusCode, message: text.isEmpty ? "HTTP \(http.statusCode)" : text)
        }
        return (data, meta)
    }

    private func decode<T: Decodable>(_ type: T.Type, from data: Data) throws -> T {
        do {
            return try JSONDecoder().decode(type, from: data)
        } catch {
            let preview = String(data: data.prefix(240), encoding: .utf8) ?? ""
            throw APIError(status: 200, message: "Ошибка разбора JSON (\(T.self)): \(error.localizedDescription) · \(preview)")
        }
    }
}
