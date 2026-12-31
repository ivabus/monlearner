package dev.ivabus.monlearner

import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.AppWorkspace
import dev.ivabus.monlearner.core.model.ArenaItemDTO
import dev.ivabus.monlearner.core.model.ArenaSubTab
import dev.ivabus.monlearner.core.model.DashboardDTO
import dev.ivabus.monlearner.core.model.ExplainResultDTO
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.ModelConfig
import dev.ivabus.monlearner.core.model.ServerStatus
import dev.ivabus.monlearner.core.model.SfwConfig
import dev.ivabus.monlearner.core.model.ThemeMode
import dev.ivabus.monlearner.core.model.ViewerSeed
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.core.storage.InMemoryAppPreferences
import dev.ivabus.monlearner.core.storage.StoredPreferencesSnapshot
import dev.ivabus.monlearner.core.storage.TokenCrypto
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.job
import kotlinx.coroutines.launch
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.test.TestScope
import kotlinx.coroutines.test.UnconfinedTestDispatcher
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withTimeout
import kotlinx.serialization.SerializationException
import kotlinx.serialization.decodeFromString
import okhttp3.HttpUrl.Companion.toHttpUrl
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import okhttp3.mockwebserver.QueueDispatcher
import okhttp3.mockwebserver.RecordedRequest
import okhttp3.mockwebserver.SocketPolicy
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertThrows
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.UUID
import java.util.concurrent.TimeUnit

@OptIn(ExperimentalCoroutinesApi::class)
class CoreApiAndStateTest {
    private val token = UUID.randomUUID().toString()

    private fun server() = MockWebServer().apply {
        // Unexpected requests should fail immediately instead of waiting for another response.
        dispatcher = QueueDispatcher().apply { setFailFast(true) }
        start()
    }

    private fun MockWebServer.requestAt(path: String): RecordedRequest {
        val request = checkNotNull(takeRequest(2, TimeUnit.SECONDS)) { "Нет запроса к $path" }
        assertEquals(path, request.path)
        return request
    }

    private fun TestScope.appState(preferences: InMemoryAppPreferences = InMemoryAppPreferences()) =
        AppState(
            preferences = preferences,
            scope = CoroutineScope(testScheduler + UnconfinedTestDispatcher(testScheduler) + coroutineContext.job),
        )

    private fun image(id: String, rating: String? = "general") = InspectedImage(
        md5 = id.padStart(32, '0'),
        imageId = id,
        previewUrl = "/preview/$id",
        rating = rating,
        // Keep history navigation independent of asynchronous explain requests.
        hideScores = true,
    )

    @Test
    fun serverUrlAcceptsHttpAndHttpsWithValidPorts() {
        for (url in listOf("http://localhost", "https://EXAMPLE.test/api", "http://127.0.0.1:1", "https://[::1]:65535")) {
            assertEquals(url.toHttpUrl(), MonLearnerApiClient.validatedServerUrl("  $url  "))
        }
    }

    @Test
    fun serverUrlRejectsMissingHostsUnsupportedSchemesCredentialsAndInvalidPorts() {
        for (url in listOf(
            "", "  ", "example.test", "/api/config", "https://", "http://:8766",
            "ftp://example.test", "file:///tmp", "ws://example.test",
            "http://user:pass@host", "https://user@host", "https://:pass@host",
            "https://host:0", "http://host:-1", "https://host:65536", "http://host:abc",
        )) {
            assertNull(url, MonLearnerApiClient.validatedServerUrl(url))
        }
    }

    @Test
    fun originNormalizesCaseAndDefaultPortsButKeepsNonDefaultPorts() {
        fun origin(raw: String) = MonLearnerApiClient.origin(raw.toHttpUrl())
        assertEquals("http://example.test:80", origin("HTTP://Example.TEST/api?q=1#fragment"))
        assertEquals("http://example.test:80", origin("http://example.test:80/"))
        assertEquals("https://example.test:443", origin("hTtPs://EXAMPLE.test"))
        assertEquals("https://example.test:443", origin("https://example.test:443/api"))
        assertEquals("https://example.test:8443", origin("https://example.test:8443/"))
    }

    @Test
    fun queryKeepsLiteralPlusesDistinctFromSpacesAndEscapedText() {
        val client = MonLearnerApiClient("https://example.test/".toHttpUrl())
        val url = client.resolveUrl(
            "api/search?tag=a+b",
            listOf("tag" to "c++ foo", "x+y" to "a&b=%2B", "tag" to "тест+1"),
        )
        val encoded = requireNotNull(url.encodedQuery)
        assertFalse(encoded.contains('+'))
        assertTrue(encoded.startsWith("tag=a%2Bb&tag=c%2B%2B%20foo&x%2By=a%26b%3D%252B&tag="))
        assertEquals(listOf("a+b", "c++ foo", "тест+1"), url.queryParameterValues("tag"))
        assertEquals("a&b=%2B", url.queryParameter("x+y"))
    }

    @Test
    fun sameOriginRequestsUseBearerAndExposeResponseMetadata() = runTest {
        server().use { local ->
            val client = MonLearnerApiClient(local.url("/"), token)
            local.enqueue(MockResponse().setHeader("X-SFW-Version", "7").setBody("""{"sfw":true,"version":7}"""))
            val (config, meta) = client.getWithMeta<SfwConfig>("/api/sfw")
            assertEquals(SfwConfig(sfw = true, version = 7), config)
            assertEquals(200, meta.status)
            assertEquals("7", meta.header("x-sfw-version"))
            assertEquals(listOf("Bearer $token"), local.requestAt("/api/sfw").headers.values("Authorization"))
        }
    }

    @Test
    fun missingOrNullSfwFailsDecodingAndDisconnectsProbe() = runTest {
        server().use { local ->
            val client = MonLearnerApiClient(local.url("/"))
            for (body in listOf("{}", """{"sfw":null}""")) {
                assertThrows(SerializationException::class.java) {
                    MonLearnerJson.decodeFromString<SfwConfig>(body)
                }
                local.enqueue(MockResponse().setBody(body))
                val (status, config) = client.probeServerWithSfw()
                assertEquals("GET", local.requestAt("/api/sfw").method)
                assertEquals(ServerStatus.Disconnected, status)
                assertNull(config)
            }
        }
    }

    @Test
    fun cancellingStalledGetCancelsOkHttpCallWithinOneSecond() = runBlocking {
        server().use { local ->
            local.enqueue(MockResponse().setSocketPolicy(SocketPolicy.NO_RESPONSE))
            val client = MonLearnerApiClient(local.url("/"))
            val job = launch(Dispatchers.IO) { client.get<ModelConfig>("/api/config") }
            try {
                assertEquals("GET", local.requestAt("/api/config").method)
                val call = client.httpClient.dispatcher.runningCalls().single()
                assertFalse(call.isCanceled())
                // Use a real deadline, independent of the virtual clock used by runTest.
                withTimeout(1_000L) { job.cancelAndJoin() }
                assertTrue(job.isCancelled)
                assertTrue(call.isCanceled())
            } finally {
                client.shutdown()
            }
        }
    }

    @Test
    fun absoluteUrlOnAnotherPortNeverReceivesBearerEvenWithExtraHeaders() = runTest {
        server().use { local ->
            server().use { other ->
                val client = MonLearnerApiClient(local.url("/"), token)
                other.enqueue(MockResponse().setBody("{}"))
                client.get<ModelConfig>(other.url("/api/config").toString())
                assertNull(other.requestAt("/api/config").getHeader("Authorization"))

                other.enqueue(MockResponse().setBody("{}"))
                client.postRawData<ModelConfig>(
                    other.url("/upload").toString(),
                    byteArrayOf(1, 2),
                    "application/octet-stream",
                    extraHeaders = mapOf("aUtHoRiZaTiOn" to "Bearer $token", "X-Test" to "upload"),
                )
                val upload = other.requestAt("/upload")
                assertNull(upload.getHeader("Authorization"))
                assertEquals("upload", upload.getHeader("X-Test"))
                assertEquals(0, local.requestCount)
            }
        }
    }

    @Test
    fun redirectSendsBearerOnlyToTheOriginalServer() = runTest {
        server().use { local ->
            server().use { other ->
                val client = MonLearnerApiClient(local.url("/"), token)
                local.enqueue(MockResponse().setResponseCode(302).setHeader("Location", other.url("/result")))
                other.enqueue(MockResponse().setBody("""{"sfw":true}"""))
                assertTrue(client.get<SfwConfig>("/redirect").sfw)
                assertEquals("Bearer $token", local.requestAt("/redirect").getHeader("Authorization"))
                assertNull(other.requestAt("/result").getHeader("Authorization"))
            }
        }
    }

    @Test
    fun apiErrorsPreserveStatusMessageAndOptionalCode() = runTest {
        server().use { local ->
            val client = MonLearnerApiClient(local.url("/"))
            suspend fun checkError(status: Int, body: String, message: String, code: String? = null) {
                local.enqueue(MockResponse().setResponseCode(status).setBody(body))
                val failure = try {
                    client.get<ModelConfig>("/api/config")
                    throw AssertionError("Ожидалась ошибка HTTP $status")
                } catch (e: ApiException) {
                    e
                }
                assertEquals(status, failure.status)
                assertEquals(message, failure.message)
                assertEquals(code, failure.code)
            }
            for (status in listOf(401, 403, 500)) {
                checkError(status, """{"error":"Ошибка $status"}""", "Ошибка $status")
                checkError(status, "  Сбой $status\n", "Сбой $status")
            }
            checkError(403, """{"error":"Отказ","message":"Другое","code":"denied"}""", "Отказ", "denied")
            checkError(401, """{"message":"Нужна авторизация"}""", "Нужна авторизация")
            checkError(500, "", "HTTP 500")
        }
    }

    @Test
    fun arenaImageIdsDecodeFromBothNumbersAndStringsWithoutLosingLeadingZeros() {
        fun decode(raw: String) = MonLearnerJson.decodeFromString<ArenaItemDTO>(
            """{"md5":"abc","image_id":$raw,"preview_url":"/preview/42"}""",
        )
        assertEquals("42", decode("42").imageId)
        assertEquals(decode("42"), decode("\"42\""))
        assertEquals("0042", decode("\"0042\"").imageId)
    }

    @Test
    fun modelConfigPrefersExplicitFlagsOverAxesAndImportArchitecture() {
        val inferred = MonLearnerJson.decodeFromString<ModelConfig>(
            """{"axes":{"x":"style","y":"quality"},"active_import":{"architecture":"two-head-import-regressor-v1"}}""",
        )
        assertTrue(inferred.hasXY)
        assertTrue(inferred.hasRank)
        val disabled = MonLearnerJson.decodeFromString<ModelConfig>(
            """{
                "axes":{"x":"style","y":"quality"},"has_xy":false,"has_rank":false,
                "active_import":{"architecture":"two-head-import-regressor-v1"}
            }""",
        )
        assertEquals(inferred.axes, disabled.axes)
        assertFalse(disabled.hasXY)
        assertFalse(disabled.hasRank)
        val legacy = MonLearnerJson.decodeFromString<ModelConfig>("""{"active_import":{"architecture":"v1"}}""")
        assertFalse(legacy.hasXY)
        assertFalse(legacy.hasRank)
    }

    @Test
    fun modelConfigRespectsDisabledSearchAndSimilarity() {
        val config = MonLearnerJson.decodeFromString<ModelConfig>(
            """{"text_search_enabled":false,"similarity_enabled":false}""",
        )
        assertFalse(config.textSearchEnabled)
        assertFalse(config.similarityEnabled)
    }

    @Test
    fun explainPreservesRecommendationAndUncertaintyBandWhenSimilarityIsDisabled() {
        val result = MonLearnerJson.decodeFromString<ExplainResultDTO>(
            """{
                "md5":"abc","available":true,"similarity_disabled":true,
                "recommendation":"uncertain","uncertainty_band":[-0.5,1.25]
            }""",
        )
        assertEquals(true, result.similarityDisabled)
        assertEquals("uncertain", result.recommendation)
        assertEquals(listOf(-0.5, 1.25), result.uncertaintyBand)
    }

    @Test
    fun viewerSeedsArePositiveDecimalLongs() {
        for (seed in listOf("1", "0042", Long.MAX_VALUE.toString())) {
            assertTrue(seed, ViewerSeed.isValid(seed))
        }
        for (seed in listOf("", "0", "00", "-1", "+1", " 1", "1 ", "1.5", "1a", "１２", "9223372036854775808")) {
            assertFalse(seed, ViewerSeed.isValid(seed))
        }
        assertTrue(ViewerSeed.isValid(ViewerSeed.generate()))
    }

    @Test
    fun dashboardDecodesNestedMetricsAndDefaultsForMissingSections() {
        val dashboard = MonLearnerJson.decodeFromString<DashboardDTO>(
            """{
                "generated_at":"2026-01-02T03:04:05Z","sfw":true,"has_xy":false,
                "alerts":[{"level":"warning","title":"Есть кандидаты","action_section":"arena-variants"}],
                "arena":{"pool":120,"active_matches":214,"graph":{"giant_size":87},
                         "by_label":{"import":74,"no_import":12},"variants":{"pending_candidates":3}},
                "models":{"import_model":{"loaded":true,"architecture":"two-head-import-regressor-v1"}},
                "activity_14d":[{"date":"2026-01-02","arena_matches":18,"ratings":null}],
                "services":{"monbooru":{"reachable":true,"galleries":[{"name":"default","total":120}]}},
                "future_field":{"extra":true}
            }""",
        )
        assertTrue(dashboard.sfw)
        assertFalse(dashboard.hasXY)
        assertTrue(dashboard.hasRank)
        assertEquals("arena-variants", dashboard.alerts.single().actionSection)
        assertNull(dashboard.alerts.single().actionHref)
        assertEquals(214, dashboard.arena.activeMatches)
        assertEquals(87, dashboard.arena.graph.giantSize)
        assertEquals(74, dashboard.arena.byLabel.imported)
        assertEquals(3, dashboard.arena.variants.pendingCandidates)
        assertEquals(18, dashboard.activity14d.single().arenaMatches)
        assertNull(dashboard.activity14d.single().ratings)
        assertEquals("default", dashboard.services.monbooru.galleries.single().name)
        assertNull(dashboard.annotations)
        assertEquals(DashboardDTO.ReviewOverview(), dashboard.review)
    }

    @Test
    fun explainDecodesMixedNeighborIdsAndUnavailableResults() {
        val result = MonLearnerJson.decodeFromString<ExplainResultDTO>(
            """{
                "md5":"abc","available":true,"image_id":42,"gallery":"default","rating":"general",
                "axes":{"x":"style","y":"quality"},"import_score":2.5,"rank_std":null,
                "tags":[{"name":"landscape"}],"arena":{"matches":12,"wins":7},
                "neighbors":[{"md5":"def","image_id":"007","similarity":0.95,"preview_url":"/p/7"}],
                "default_neighbors":[{"md5":"ghi","image_id":8}],
                "artist_stats":[{"artist":"sample","imported":3,"rejected":1,"rate":0.75}],
                "extra":true
            }""",
        )
        assertTrue(result.available)
        assertTrue(result.hasXY)
        assertEquals("42", result.imageId)
        assertEquals(2.5, requireNotNull(result.importScore), 0.0)
        assertNull(result.rankStd)
        assertEquals("general:landscape", result.tags?.single()?.id)
        assertEquals(7, requireNotNull(result.arena).wins)
        assertEquals("007", result.neighbors.single().imageId)
        assertEquals("/p/7", result.neighbors.single().previewUrl)
        assertEquals("8", result.defaultNeighbors?.single()?.imageId)
        assertNull(result.rejectedNeighbors)
        assertEquals("sample", result.artistStats?.single()?.artist)

        val missing = MonLearnerJson.decodeFromString<ExplainResultDTO>(
            """{"md5":"abc","available":false,"problem":"Нет эмбеддинга"}""",
        )
        assertFalse(missing.available)
        assertEquals("Нет эмбеддинга", missing.problem)
        assertTrue(missing.neighbors.isEmpty())
        assertNull(missing.arena)
    }

    private fun MockWebServer.enqueueBootstrap(config: String = "{}") {
        enqueue(MockResponse().setBody("""{"sfw":false,"epoch":"first","version":8}"""))
        enqueue(MockResponse().setBody(config))
    }

    private suspend fun TestScope.connectedState(local: MockWebServer): AppState {
        local.enqueueBootstrap()
        val prefs = InMemoryAppPreferences(StoredPreferencesSnapshot(serverUrl = local.url("/").toString()))
        val state = appState(prefs)
        state.initializeAndBootstrap()
        assertEquals(ServerStatus.Connected, state.serverStatus)
        assertFalse(state.sfw)
        assertEquals("GET", local.requestAt("/api/sfw").method)
        assertEquals("GET", local.requestAt("/api/config").method)
        assertEquals(2, local.requestCount)
        return state
    }

    @Test
    fun resumeReconcilesSfwAndOnlyUnfilteredContentNeedsPrivacyCurtain() = runTest {
        server().use { local ->
            val state = connectedState(local)
            assertFalse(state.sfwReconcilePending)
            state.onAppBackgrounded()
            assertTrue(state.sfwReconcilePending)
            assertNull(state.sfwReconcileError)

            local.enqueue(MockResponse().setBody("""{"sfw":true,"epoch":"first","version":9}"""))
            state.reconcileSfwOnResume()
            assertEquals("GET", local.requestAt("/api/sfw").method)
            assertTrue(state.sfw)
            assertFalse(state.sfwReconcilePending)
            assertNull(state.sfwReconcileError)

            state.onAppBackgrounded()
            assertFalse(state.sfwReconcilePending)
        }
    }

    @Test
    fun resumeKeepsPrivacyCurtainOnNetworkFailureUntilSuccessfulRetry() = runTest {
        server().use { local ->
            val state = connectedState(local)
            state.onAppBackgrounded()
            local.enqueue(
                MockResponse().setBody("""{"sfw":false}""")
                    .setSocketPolicy(SocketPolicy.DISCONNECT_DURING_RESPONSE_BODY),
            )
            state.reconcileSfwOnResume()
            assertTrue(state.sfwReconcilePending)
            assertFalse(state.sfwReconcileError.isNullOrBlank())

            local.enqueue(MockResponse().setBody("""{"sfw":false,"epoch":"first","version":8}"""))
            state.reconcileSfwOnResume()
            assertFalse(state.sfw)
            assertFalse(state.sfwReconcilePending)
            assertNull(state.sfwReconcileError)
        }
    }

    @Test
    fun unauthorizedOnlyChangesStatusForCurrentClient() = runTest {
        server().use { local ->
            val state = connectedState(local)
            val previous = state.client
            local.enqueueBootstrap()
            state.updateServerUrlAndReconnect(local.url("/").toString(), newApiToken = token)
            assertEquals(ServerStatus.Connected, state.serverStatus)

            val sfwForbidden = ApiException(403, "SFW blocked")
            assertFalse(state.handleUnauthorizedIfCurrent(state.client, sfwForbidden))
            assertEquals(ServerStatus.Connected, state.serverStatus)

            val unauthorized = ApiException(401, "Unauthorized")
            assertFalse(state.handleUnauthorizedIfCurrent(previous, unauthorized))
            assertEquals(ServerStatus.Connected, state.serverStatus)
            assertTrue(state.handleUnauthorizedIfCurrent(state.client, unauthorized))
            assertEquals(ServerStatus.AuthorizationFailed(401), state.serverStatus)
        }
    }

    @Test
    fun invalidUnicodeTokenIsRejectedWithoutCrashingOkHttp() = runTest {
        assertFalse(MonLearnerApiClient.isValidHeaderToken("токен-юникод"))
        assertFalse(MonLearnerApiClient.isValidHeaderToken("bad token"))
        assertFalse(MonLearnerApiClient.isValidHeaderToken("line\nbreak"))
        assertTrue(MonLearnerApiClient.isValidHeaderToken(token))
        server().use { local ->
            val client = MonLearnerApiClient(local.url("/"), "токен-юникод")
            local.enqueue(MockResponse().setBody("""{"sfw":true,"version":1}"""))
            val res = client.get<SfwConfig>("/api/sfw")
            assertTrue(res.sfw)
            assertNull(local.requestAt("/api/sfw").getHeader("Authorization"))
        }
    }

    @Test
    fun sfwRejectsStaleVersionsDuplicatesAndRetiredEpochsWithoutInvalidatingInspector() = runTest {
        server().use { local ->
            local.enqueueBootstrap("""{"sfw":true,"sfw_epoch":"first","sfw_version":7}""")
            val prefs = InMemoryAppPreferences(StoredPreferencesSnapshot(serverUrl = local.url("/").toString()))
            val state = appState(prefs)
            state.initializeAndBootstrap()
            assertEquals(ServerStatus.Connected, state.serverStatus)
            assertFalse(state.sfw)
            assertEquals(8, state.sfwVersion)
            assertEquals("first", state.sfwEpoch)

            val first = image("1", "sensitive")
            val next = image("2")
            state.inspect(first)
            state.inspectNeighbor(next)
            val initialNonce = state.sfwNonce
            state.applySfwState(enabled = true, version = 7, epoch = "first")
            state.applySfwState(enabled = false, version = 8, epoch = "first")
            assertFalse(state.sfw)
            assertEquals(8, state.sfwVersion)
            assertEquals(initialNonce, state.sfwNonce)
            assertEquals(next, state.inspectedImage)
            assertEquals(listOf(first), state.inspectorHistory.toList())

            state.applySfwState(enabled = true, version = 9, epoch = "first")
            assertTrue(state.sfw)
            assertEquals(9, state.sfwVersion)
            assertEquals(initialNonce + 1, state.sfwNonce)
            assertNull(state.inspectedImage)
            assertTrue(state.inspectorHistory.isEmpty())

            state.inspect(next)
            state.applySfwState(enabled = false, version = 1, epoch = "second")
            assertFalse(state.sfw)
            assertEquals("second", state.sfwEpoch)
            assertEquals(1, state.sfwVersion)
            assertEquals(initialNonce + 2, state.sfwNonce)
            assertNull(state.inspectedImage)

            state.inspect(first)
            state.applySfwState(enabled = true, version = 99, epoch = "first")
            assertFalse(state.sfw)
            assertEquals("second", state.sfwEpoch)
            assertEquals(1, state.sfwVersion)
            assertEquals(initialNonce + 2, state.sfwNonce)
            assertEquals(first, state.inspectedImage)
        }
    }

    @Test
    fun sfwFiltersBothEntryPointsAndPreservesNeighborHistoryInReverseOrder() = runTest {
        val state = appState()
        state.applySfwState(enabled = true, version = 1, epoch = "current")
        for (rating in listOf(null, "unknown", "sensitive", "questionable", "explicit")) {
            state.inspect(image("9", rating))
            assertNull(state.inspectedImage)
            assertFalse(state.showInspector)
        }
        val first = image("1")
        val second = image("2")
        val third = image("3")
        state.inspect(first)
        assertTrue(state.showInspector)
        assertEquals(first, state.inspectedImage)
        state.inspectNeighbor(second)
        state.inspectNeighbor(second)
        state.inspectNeighbor(image("4", "explicit"))
        state.inspect(image("5", null))
        assertEquals(second, state.inspectedImage)
        assertEquals(listOf(first), state.inspectorHistory.toList())
        state.inspectNeighbor(third)
        assertEquals(third, state.inspectedImage)
        assertEquals(listOf(first, second), state.inspectorHistory.toList())
        state.popInspector()
        assertEquals(second, state.inspectedImage)
        state.popInspector()
        assertEquals(first, state.inspectedImage)
        assertTrue(state.inspectorHistory.isEmpty())
        state.popInspector()
        assertEquals(first, state.inspectedImage)

        state.inspectNeighbor(second)
        state.inspect(third)
        assertTrue(state.inspectorHistory.isEmpty())
        assertEquals(third, state.inspectedImage)
    }

    @Test
    fun failedSfwToggleReconcilesWithServerAndKeepsOldSelectionCleared() = runTest {
        server().use { local ->
            val state = connectedState(local)
            state.inspect(image("1", "sensitive"))
            val nonce = state.sfwNonce
            local.enqueue(MockResponse().setResponseCode(500).setBody("""{"error":"Сбой"}"""))
            local.enqueue(MockResponse().setBody("""{"sfw":false,"sfw_epoch":"first","sfw_version":8}"""))
            local.enqueue(MockResponse().setBody("""{"sfw":true,"epoch":"first","version":9}"""))
            state.setSfw(true)
            assertFalse(state.isTogglingSfw)
            assertTrue(state.sfw)
            assertEquals(9, state.sfwVersion)
            assertTrue(state.sfwNonce > nonce)
            assertNull(state.inspectedImage)

            val post = local.requestAt("/api/sfw")
            assertEquals("POST", post.method)
            assertEquals(SfwConfig(sfw = true), MonLearnerJson.decodeFromString<SfwConfig>(post.body.readUtf8()))
            assertEquals("GET", local.requestAt("/api/config").method)
            assertEquals("GET", local.requestAt("/api/sfw").method)
        }
    }

    @Test
    fun tokenCryptoRejectsPlaintext() {
        assertNull(TokenCrypto.decrypt("plain-unencrypted-token"))
    }

    @Test
    fun bootstrapNeverUsesSavedTokenWithMissingOrMismatchedOrigin() = runTest {
        server().use { local ->
            for (origin in listOf(null, "https://example.test:443")) {
                val saved = StoredPreferencesSnapshot(
                    serverUrl = local.url("/").toString(),
                    apiToken = token,
                    apiTokenOrigin = origin,
                )
                val state = appState(InMemoryAppPreferences(saved))
                local.enqueue(MockResponse().setResponseCode(401))
                state.initializeAndBootstrap()
                assertEquals(ServerStatus.AuthorizationFailed(401), state.serverStatus)
                assertEquals("", state.apiToken)
                assertEquals("", state.client.apiToken)
                assertNull(local.requestAt("/api/sfw").getHeader("Authorization"))
            }
        }
    }

    @Test
    fun changingPathWithinOriginKeepsSavedCredentials() = runTest {
        server().use { local ->
            val url = local.url("/")
            val origin = MonLearnerApiClient.origin(url)
            val prefs = InMemoryAppPreferences(
                StoredPreferencesSnapshot(serverUrl = url.toString(), apiToken = token, apiTokenOrigin = origin),
            )
            val state = appState(prefs)
            local.enqueue(MockResponse().setResponseCode(401))
            state.initializeAndBootstrap()
            local.requestAt("/api/sfw")
            local.enqueue(MockResponse().setResponseCode(401))
            state.updateServerUrlAndReconnect(local.url("/new-path/").toString())
            val saved = prefs.load()
            assertEquals(local.url("/new-path").toString(), saved.serverUrl)
            assertEquals(origin, saved.apiTokenOrigin)
            assertEquals(token, saved.apiToken)
            assertEquals("Bearer $token", local.requestAt("/api/sfw").getHeader("Authorization"))
        }
    }

    @Test
    fun changingOriginClearsSavedTokenUnlessADifferentTokenIsProvided() = runTest {
        server().use { source ->
            server().use { target ->
                val sourceUrl = source.url("/")
                val targetUrl = target.url("/")
                val snapshot = StoredPreferencesSnapshot(
                    serverUrl = sourceUrl.toString(),
                    apiToken = token,
                    apiTokenOrigin = MonLearnerApiClient.origin(sourceUrl),
                )
                val replacement = UUID.randomUUID().toString()
                for (supplied in listOf(null, token, replacement)) {
                    val prefs = InMemoryAppPreferences(snapshot)
                    val state = appState(prefs)
                    // Stop after the probe to check the first request with each set of credentials.
                    source.enqueue(MockResponse().setResponseCode(403))
                    state.initializeAndBootstrap()
                    assertEquals("Bearer $token", source.requestAt("/api/sfw").getHeader("Authorization"))
                    assertEquals(ServerStatus.AuthorizationFailed(403), state.serverStatus)
                    target.enqueue(MockResponse().setResponseCode(401))
                    state.updateServerUrlAndReconnect(targetUrl.toString(), newApiToken = supplied)

                    val expected = replacement.takeIf { supplied == replacement }
                    val saved = prefs.load()
                    assertEquals(targetUrl.toString().trimEnd('/'), saved.serverUrl)
                    assertEquals(expected.orEmpty(), saved.apiToken)
                    assertEquals(expected?.let { MonLearnerApiClient.origin(targetUrl) }, saved.apiTokenOrigin)
                    assertEquals(expected.orEmpty(), state.apiToken)
                    assertEquals(expected.orEmpty(), state.client.apiToken)
                    assertEquals(expected?.let { "Bearer $it" }, target.requestAt("/api/sfw").getHeader("Authorization"))
                }
            }
        }
    }

    @Test
    fun sectionFallbacksStayWithinWorkspaceAndOnlyAffectXYSections() {
        val fallback = mapOf(
            AppSection.AXIS_VIEW to AppSection.MAP,
            AppSection.OUTLIERS to AppSection.IMPORT_OUTLIERS,
            AppSection.ANNOTATION to AppSection.IMPORT_OUTLIERS,
        )
        for (section in AppSection.entries) {
            val resolved = section.availableSection(hasXY = false)
            assertEquals(fallback[section] ?: section, resolved)
            assertTrue(resolved in section.workspace.sections(hasXY = false))
            assertEquals(section, section.availableSection(hasXY = true))
        }
    }

    @Test
    fun restoredSectionFollowsModelCapabilitiesAndPersistsFallback() = runTest {
        server().use { local ->
            val snapshot = StoredPreferencesSnapshot(
                serverUrl = local.url("/").toString(),
                selectedSection = AppSection.AXIS_VIEW.rawValue,
                arenaTab = ArenaSubTab.CHAINS.rawValue,
                rememberedSections = mapOf(AppWorkspace.AUDIT.rawValue to AppSection.ANNOTATION.rawValue),
            )
            val prefs = InMemoryAppPreferences(snapshot)
            val state = appState(prefs)
            local.enqueueBootstrap("""{"has_xy":true}""")
            state.initializeAndBootstrap()
            assertTrue(state.hasXY)
            assertEquals(AppSection.AXIS_VIEW, state.selectedSection)
            assertEquals(ArenaSubTab.CHAINS, state.arenaTab)
            state.inspect(image("1"))
            local.enqueue(MockResponse().setBody("""{"has_xy":false}"""))
            state.refreshConfig()
            assertFalse(state.hasXY)
            assertNull(state.inspectedImage)
            assertEquals(AppSection.MAP, state.selectedSection)
            assertEquals(AppSection.MAP.rawValue, prefs.load().selectedSection)
            assertEquals(AppSection.MAP.rawValue, prefs.load().rememberedSections[AppWorkspace.COLLECTION.rawValue])
            state.selectWorkspace(AppWorkspace.AUDIT)
            assertEquals(AppSection.IMPORT_OUTLIERS, state.selectedSection)
            state.selectWorkspace(AppWorkspace.COLLECTION)
            assertEquals(AppSection.MAP, state.selectedSection)
        }
    }

    @Test
    fun preferencesPersistAppearanceCacheBoundsAndNullableStrings() = runTest {
        val prefs = InMemoryAppPreferences()
        val state = appState(prefs)
        state.updateThemeMode(ThemeMode.DARK)
        state.updateDynamicColor(false)
        state.updateImageCacheLimit(1)
        assertEquals(64, state.imageCacheLimitMb)
        assertEquals(64, prefs.load().imageCacheLimitMb)
        state.updateImageCacheLimit(2048)
        val saved = prefs.load()
        assertEquals(1024, saved.imageCacheLimitMb)
        assertEquals(ThemeMode.DARK, saved.themeMode)
        assertFalse(saved.dynamicColor)
        assertNull(state.getPreferenceString("query"))
        state.putPreferenceString("query", "tag+1")
        assertEquals("tag+1", prefs.getString("query"))
        state.putPreferenceString("query", "")
        assertEquals("", state.getPreferenceString("query"))
        state.putPreferenceString("query", null)
        assertNull(prefs.getString("query"))
    }
}
