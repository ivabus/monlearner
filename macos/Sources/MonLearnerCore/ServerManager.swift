import Foundation

public enum ServerStatus: Sendable, Equatable {
    case disconnected
    case starting
    case connected(managed: Bool)
    case authorizationFailed(Int)
    case failed(String)
}

public final class ServerManager: @unchecked Sendable {
    private let lock = NSLock()
    #if os(macOS)
    // Serialize retirement without holding the state lock while waiting for Deno.
    private let shutdownLock = NSLock()
    private var generation: UInt64 = 0
    private var startupClient: APIClient?
    private var managedURL: URL?
    private var process: Process?
    private var logPipe: Pipe?
    private var logTail: [String] = []
    private var startupTask: Task<ServerStatus, Never>?
    #endif

    private var exitCallback: (@Sendable () -> Void)?
    public var onUnexpectedExit: (@Sendable () -> Void)? {
        get { lock.withLock { exitCallback } }
        set { lock.withLock { exitCallback = newValue } }
    }

    private let probeSession: URLSession

    public convenience init() {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForRequest = 2
        config.timeoutIntervalForResource = 2
        config.urlCache = nil
        self.init(probeConfiguration: config)
    }

    init(probeConfiguration: URLSessionConfiguration) {
        probeSession = URLSession(configuration: probeConfiguration, delegate: OriginRedirectDelegate(), delegateQueue: nil)
    }

    #if os(macOS)
    public func isManaging(_ url: URL) -> Bool {
        lock.withLock { managedURL == url && process?.isRunning == true }
    }

    public static func resolveDefaultWorkspace() -> URL? {
        let fm = FileManager.default
        let candidates: [URL] = [
            URL(fileURLWithPath: fm.currentDirectoryPath),
            URL(fileURLWithPath: NSHomeDirectory()).appendingPathComponent("monlearner"),
            Bundle.main.bundleURL.deletingLastPathComponent().deletingLastPathComponent(),
        ]
        for candidate in candidates {
            let denoConfig = candidate.appendingPathComponent("web/deno.json")
            if fm.fileExists(atPath: denoConfig.path) {
                return candidate
            }
        }
        return nil
    }

    public static func resolveDenoBinary() -> String? {
        let fm = FileManager.default
        let paths = [
            "/opt/homebrew/bin/deno",
            "/usr/local/bin/deno",
            "\(NSHomeDirectory())/.deno/bin/deno",
            "/run/current-system/sw/bin/deno",
        ]
        for path in paths where fm.isExecutableFile(atPath: path) {
            return path
        }
        return nil
    }

    #elseif os(iOS)
    public func isManaging(_ url: URL) -> Bool { false }
    public static func resolveDefaultWorkspace() -> URL? { nil }
    public static func resolveDenoBinary() -> String? { nil }
    #endif

    public func isReachable(client: APIClient) async -> Bool {
        if case .connected = await probe(client: client) { return true }
        return false
    }

    private func probe(client: APIClient) async -> ServerStatus {
        if Task.isCancelled { return .disconnected }
        do {
            let (data, response) = try await probeSession.data(for: client.request(path: "/api/sfw"))
            guard let http = response as? HTTPURLResponse else { return .disconnected }
            if http.statusCode == 401 || http.statusCode == 403 {
                return .authorizationFailed(http.statusCode)
            }
            guard (200..<300).contains(http.statusCode) else { return .disconnected }
            _ = try JSONDecoder().decode(SfwConfig.self, from: data)
            return .connected(managed: isManaging(client.baseURL))
        } catch {
            return .disconnected
        }
    }

    public func ensureRunning(
        client: APIClient,
        autoStart: Bool,
        workspaceRoot: URL? = nil
    ) async -> ServerStatus {
        await ensureRunning(client: client, autoStart: autoStart, workspace: workspaceRoot)
    }

    public func ensureRunning(
        client: APIClient,
        autoStart: Bool,
        workspace: URL?
    ) async -> ServerStatus {
        #if os(macOS)
        let sharedTask: Task<ServerStatus, Never> = lock.withLock {
            if let existing = startupTask, startupClient?.baseURL == client.baseURL,
               startupClient?.apiToken == client.apiToken {
                return existing
            }
            startupTask?.cancel()
            generation &+= 1
            let expected = generation
            let created = Task { [weak self] () -> ServerStatus in
                guard let self else { return .disconnected }
                let deadline = ContinuousClock.now.advanced(by: .seconds(15))
                return await withTaskGroup(of: ServerStatus.self) { group in
                    group.addTask {
                        await self.performEnsureRunning(
                            client: client, autoStart: autoStart, workspace: workspace,
                            generation: expected, deadline: deadline
                        )
                    }
                    group.addTask {
                        do {
                            try await Task.sleep(until: deadline, clock: .continuous)
                        } catch {
                            return .disconnected
                        }
                        return .failed("Таймаут ожидания запуска сервера на \(client.baseURL.absoluteString).")
                    }
                    let result = await group.next() ?? .disconnected
                    group.cancelAll()
                    return result
                }
            }
            startupClient = client
            startupTask = created
            return created
        }
        let status = await sharedTask.value
        lock.withLock {
            if startupTask == sharedTask {
                startupTask = nil
                startupClient = nil
            }
        }
        return sharedTask.isCancelled ? .disconnected : status
        #elseif os(iOS)
        return await probe(client: client)
        #endif
    }

    #if os(macOS)
    private func performEnsureRunning(
        client: APIClient,
        autoStart: Bool,
        workspace: URL?,
        generation expected: UInt64,
        deadline: ContinuousClock.Instant
    ) async -> ServerStatus {
        guard !Task.isCancelled else { return .disconnected }
        retirePreviousServer(for: client.baseURL, generation: expected)
        guard !Task.isCancelled else { return .disconnected }
        let status = await probe(client: client)
        guard status == .disconnected else { return status }
        guard autoStart else {
            return .disconnected
        }
        guard client.baseURL.host == "127.0.0.1" || client.baseURL.host == "localhost" else {
            return .disconnected
        }
        guard let root = workspace ?? Self.resolveDefaultWorkspace() else {
            return .failed("Не найден каталог проекта monlearner (web/deno.json).")
        }
        guard let deno = Self.resolveDenoBinary() else {
            return .failed("Не найден исполняемый файл deno (/opt/homebrew/bin/deno).")
        }
        if Task.isCancelled { return .disconnected }
        do {
            guard ContinuousClock.now < deadline else {
                return .failed("Таймаут ожидания запуска сервера на \(client.baseURL.absoluteString).")
            }
            try startProcess(deno: deno, workspace: root, url: client.baseURL, generation: expected)
        } catch is CancellationError {
            return .disconnected
        } catch {
            return .failed("Не удалось запустить сервер: \(error.localizedDescription)")
        }
        while ContinuousClock.now < deadline {
            if Task.isCancelled { return .disconnected }
            let status = await probe(client: client)
            if Task.isCancelled { return .disconnected }
            if !isManaging(client.baseURL) {
                let tail = recentLogs().suffix(4).joined(separator: "\n")
                return .failed(tail.isEmpty ? "Сервер завершился при запуске." : tail)
            }
            if status != .disconnected { return status }
            do {
                try await Task.sleep(for: .milliseconds(200))
            } catch {
                return .disconnected
            }
        }
        return .failed("Таймаут ожидания запуска сервера на \(client.baseURL.absoluteString).")
    }

    public func recentLogs() -> [String] {
        lock.withLock { logTail }
    }

    public func stop() {
        shutdownLock.withLock {
            let proc = lock.withLock {
                generation &+= 1
                startupTask?.cancel()
                startupTask = nil
                startupClient = nil
                return detachProcess()
            }
            terminate(proc)
        }
    }

    private func retirePreviousServer(for url: URL, generation expected: UInt64) {
        shutdownLock.withLock {
            let proc = lock.withLock { () -> Process? in
                guard generation == expected, managedURL != url else { return nil }
                return detachProcess()
            }
            terminate(proc)
        }
    }

    // Called with lock held. Detach first so an intentional exit cannot fire the callback.
    private func detachProcess() -> Process? {
        let current = process
        process = nil
        managedURL = nil
        logPipe = nil
        return current
    }

    private func terminate(_ proc: Process?) {
        guard let proc, proc.isRunning else { return }
        proc.terminate()
        let deadline = ContinuousClock.now.advanced(by: .milliseconds(3200))
        while proc.isRunning && ContinuousClock.now < deadline {
            Thread.sleep(forTimeInterval: 0.05)
        }
        if proc.isRunning {
            kill(proc.processIdentifier, SIGKILL)
            proc.waitUntilExit()
        }
    }

    private func startProcess(deno: String, workspace: URL, url: URL, generation expected: UInt64) throws {
        try lock.withLock {
            guard generation == expected, !Task.isCancelled else { throw CancellationError() }
            if process?.isRunning == true { return }
            logTail.removeAll()
            let port = url.port ?? 8766
            let proc = Process()
            proc.executableURL = URL(fileURLWithPath: deno)
            proc.currentDirectoryURL = workspace.appendingPathComponent("web")
            // Launch Deno server directly so stop() terminates the actual serving process cleanly.
            proc.arguments = [
                "run", "--no-prompt",
                "--allow-env=MONBOORU_TOKEN,INIT_CWD,MONEMBEDDB_URL,MONLEARNER_SCORER_URL,MONLEARNER_SCORER_TOKEN_FILE",
                "--allow-read", "--allow-write", "--allow-net", "--allow-run",
                "--allow-sys=systemMemoryInfo",
                "server/main.ts", "--port", String(port),
            ]
            var env = ProcessInfo.processInfo.environment
            let extraPath = "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"
            env["PATH"] = env["PATH"].map { "\(extraPath):\($0)" } ?? extraPath
            proc.environment = env

            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            pipe.fileHandleForReading.readabilityHandler = { [weak self] handle in
                let data = handle.availableData
                if data.isEmpty {
                    handle.readabilityHandler = nil
                    return
                }
                guard let text = String(data: data, encoding: .utf8) else { return }
                let lines = text.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
                self?.lock.withLock {
                    self?.logTail.append(contentsOf: lines)
                    if let count = self?.logTail.count, count > 80 {
                        self?.logTail.removeFirst(count - 80)
                    }
                }
            }
            proc.terminationHandler = { [weak self] terminated in
                pipe.fileHandleForReading.readabilityHandler = nil
                guard let self else { return }
                let callback = self.lock.withLock { () -> (@Sendable () -> Void)? in
                    guard self.process === terminated else { return nil }
                    _ = self.detachProcess()
                    return self.exitCallback
                }
                callback?()
            }
            do {
                try proc.run()
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                throw error
            }
            process = proc
            managedURL = url
            logPipe = pipe
        }
    }

    #elseif os(iOS)
    public func recentLogs() -> [String] { [] }
    public func stop() {}
    #endif

    deinit {
        stop()
        probeSession.invalidateAndCancel()
    }
}
