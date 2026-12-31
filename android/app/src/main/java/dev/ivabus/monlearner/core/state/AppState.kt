package dev.ivabus.monlearner.core.state

import android.content.Context
import android.net.Uri
import androidx.compose.runtime.Stable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import coil3.ImageLoader
import coil3.disk.DiskCache
import coil3.memory.MemoryCache
import coil3.network.okhttp.OkHttpNetworkFetcherFactory
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.AppWorkspace
import dev.ivabus.monlearner.core.model.ArenaSubTab
import dev.ivabus.monlearner.core.model.Axes
import dev.ivabus.monlearner.core.model.ExplainResultDTO
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.ModelConfig
import dev.ivabus.monlearner.core.model.ServerStatus
import dev.ivabus.monlearner.core.model.SfwConfig
import dev.ivabus.monlearner.core.model.ThemeMode
import dev.ivabus.monlearner.core.model.ToastMessage
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.storage.AppPreferencesStore
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineExceptionHandler
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import kotlinx.serialization.Serializable
import okio.Path.Companion.toOkioPath
import java.io.File

data class PendingInferenceTarget(
    val md5: String,
    val gallery: String = "",
)

@Stable
class AppState(
    private val preferences: AppPreferencesStore,
    private val appContext: Context? = null,
    private val scope: CoroutineScope = CoroutineScope(
        SupervisorJob() + Dispatchers.Main.immediate + CoroutineExceptionHandler { _, _ -> },
    ),
) {
    /** App-lifetime scope for background operations that must survive screen switches (deploy, batch import). */
    val backgroundScope: CoroutineScope get() = scope
    var isInitialized by mutableStateOf(false)
        private set

    var showingMoreRoot by mutableStateOf(false)
        private set

    var selectedSection by mutableStateOf(AppSection.ARENA)
        private set

    val selectedWorkspace: AppWorkspace get() = selectedSection.workspace

    var arenaTab by mutableStateOf(ArenaSubTab.BATTLE)
        private set

    var serverUrlString by mutableStateOf("http://127.0.0.1:8766")
        private set

    var apiToken by mutableStateOf("")
        private set

    var imageCacheLimitMb by mutableIntStateOf(256)
        private set

    var themeMode by mutableStateOf(ThemeMode.SYSTEM)
        private set

    var dynamicColor by mutableStateOf(true)
        private set

    var client by mutableStateOf(
        MonLearnerApiClient(MonLearnerApiClient.validatedServerUrl("http://127.0.0.1:8766")!!),
    )
        private set

    var imageLoader: ImageLoader? by mutableStateOf(null)
        private set

    var serverStatus by mutableStateOf<ServerStatus>(ServerStatus.Disconnected)
        private set

    var config by mutableStateOf<ModelConfig?>(null)
        private set

    val hasXY: Boolean get() = config?.hasXY ?: false
    val axes: Axes get() = config?.axes ?: Axes()

    var sfw by mutableStateOf(false)
        private set
    var sfwVersion by mutableIntStateOf(0)
        private set
    var sfwEpoch by mutableStateOf("")
        private set
    var sfwNonce by mutableIntStateOf(0)
        private set
    var isTogglingSfw by mutableStateOf(false)
        private set
    var sfwReconcilePending by mutableStateOf(false)
        private set
    var sfwReconcileError by mutableStateOf<String?>(null)
        private set
    var arenaDataRevision by mutableIntStateOf(0)
        private set

    var showInspector by mutableStateOf(false)
        private set
    var suppressInspector by mutableStateOf(false)
    var inspectedImage by mutableStateOf<InspectedImage?>(null)
        private set
    val inspectorHistory = mutableStateListOf<InspectedImage>()
    var explainResult by mutableStateOf<ExplainResultDTO?>(null)
        private set
    var isLoadingExplain by mutableStateOf(false)
        private set
    var explainError by mutableStateOf<String?>(null)
        private set

    // Cross-screen deep-link / handoff state
    var pendingInferenceTarget by mutableStateOf<PendingInferenceTarget?>(null)
    var pendingInferenceUri by mutableStateOf<Uri?>(null)
    var pendingViewerQuery by mutableStateOf<String?>(null)
    var pendingVariantSearchQuery by mutableStateOf<String?>(null)
    var pendingUrlFeedInput by mutableStateOf<String?>(null)

    var toast by mutableStateOf<ToastMessage?>(null)
        private set

    private var urlFeedDetails: ExplainResultDTO? = null
    private var pendingRestoredSection: AppSection? = null
    private val rememberedSections = mutableMapOf<AppWorkspace, AppSection>()
    private val retiredSfwEpochs = mutableSetOf<String>()
    private var toastJob: Job? = null
    private var explainJob: Job? = null
    private var explainRequestId = 0
    private var configRequestId = 0
    private val connectMutex = Mutex()
    private val sfwBoundSessions = mutableMapOf<String, Any>()
    private val clientBoundSessions = mutableMapOf<String, Any>()

    @Suppress("UNCHECKED_CAST")
    fun <T : Any> getOrPutSfwSession(key: String, factory: () -> T): T =
        sfwBoundSessions.getOrPut(key) { factory() } as T

    @Suppress("UNCHECKED_CAST")
    fun <T : Any> getOrPutClientSession(key: String, factory: () -> T): T =
        clientBoundSessions.getOrPut(key) { factory() } as T

    fun clearSfwSession(key: String) {
        sfwBoundSessions.remove(key)
    }

    fun notifyArenaDataChanged() {
        arenaDataRevision += 1
    }

    fun handleUnauthorizedIfCurrent(activeClient: MonLearnerApiClient, err: Throwable): Boolean {
        if (activeClient !== client) return false
        val apiErr = err as? ApiException ?: return false
        // Only HTTP 401 indicates invalid/expired credentials; HTTP 403 is also used by SFW guards.
        if (apiErr.status != 401) return false
        serverStatus = ServerStatus.AuthorizationFailed(apiErr.status)
        return true
    }

    fun onAppBackgrounded() {
        if (serverStatus == ServerStatus.Connected && !sfw) {
            sfwReconcilePending = true
            sfwReconcileError = null
        }
    }

    suspend fun reconcileSfwOnResume() {
        if (serverStatus != ServerStatus.Connected || isTogglingSfw) return
        val activeClient = client
        try {
            val state = activeClient.get<SfwConfig>("/api/sfw")
            if (activeClient !== client || isTogglingSfw) return
            applySfwState(
                enabled = state.sfw,
                version = state.version ?: sfwVersion,
                epoch = state.epoch ?: sfwEpoch,
            )
            sfwReconcilePending = false
            sfwReconcileError = null
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            if (activeClient !== client) return
            if (handleUnauthorizedIfCurrent(activeClient, e)) {
                sfwReconcilePending = false
                sfwReconcileError = null
                return
            }
            if (sfwReconcilePending) {
                sfwReconcileError = e.message ?: "Не удалось проверить режим SFW"
            }
        }
    }

    init {
        rebuildImageLoader(client, imageCacheLimitMb)
    }

    suspend fun initializeAndBootstrap() {
        if (!isInitialized) {
            val snap = preferences.load()
            val validUrl = MonLearnerApiClient.validatedServerUrl(snap.serverUrl)
                ?: MonLearnerApiClient.validatedServerUrl("http://127.0.0.1:8766")!!
            val validOrigin = MonLearnerApiClient.origin(validUrl)
            val effectiveToken = if (
                snap.apiTokenOrigin != null &&
                snap.apiTokenOrigin == validOrigin &&
                MonLearnerApiClient.validatedServerUrl(snap.serverUrl) != null
            ) {
                snap.apiToken
            } else {
                ""
            }
            serverUrlString = validUrl.toString().trimEnd('/')
            apiToken = effectiveToken
            imageCacheLimitMb = snap.imageCacheLimitMb.coerceIn(64, 1024)
            themeMode = snap.themeMode
            dynamicColor = snap.dynamicColor
            showInspector = snap.showInspector

            snap.rememberedSections.forEach { (wsRaw, secRaw) ->
                val ws = AppWorkspace.fromRaw(wsRaw)
                val sec = AppSection.fromRaw(secRaw)
                if (ws != null && sec != null && sec.workspace == ws) {
                    rememberedSections[ws] = sec
                }
            }

            AppSection.fromRaw(snap.selectedSection)?.let { restored ->
                val initial = restored.availableSection(hasXY = false)
                selectedSection = initial
                if (initial != restored) {
                    pendingRestoredSection = restored
                } else {
                    rememberedSections[restored.workspace] = restored
                }
            }
            AppSection.fromRaw(snap.selectedSection)
            ArenaSubTab.fromRaw(snap.arenaTab)?.let { arenaTab = it }

            client = MonLearnerApiClient(validUrl, effectiveToken)
            rebuildImageLoader(client, imageCacheLimitMb)
            isInitialized = true
        }
        bootstrap()
    }

    suspend fun bootstrap() {
        val activeClient = client
        serverStatus = ServerStatus.Starting
        val (status, probedSfw) = activeClient.probeServerWithSfw()
        if (activeClient !== client) return
        if (status == ServerStatus.Connected) {
            if (probedSfw != null) {
                applySfwState(
                    enabled = probedSfw.sfw,
                    version = probedSfw.version ?: sfwVersion,
                    epoch = probedSfw.epoch ?: sfwEpoch,
                )
            } else {
                val synced = refreshSfw()
                if (activeClient !== client) return
                if (!synced) {
                    serverStatus = ServerStatus.Disconnected
                    return
                }
            }
            sfwReconcilePending = false
            sfwReconcileError = null
        }
        serverStatus = status
        if (status == ServerStatus.Connected) {
            refreshConfig()
        }
    }

    suspend fun updateServerUrlAndReconnect(
        rawUrl: String,
        newApiToken: String? = null,
        allowSameTokenOnOriginChange: Boolean = false,
    ) = connectMutex.withLock {
        val url = MonLearnerApiClient.validatedServerUrl(rawUrl)
        if (url == null) {
            showToast("Укажите полный адрес, например http://192.168.1.10:8766", isError = true)
            return@withLock
        }
        val normalizedUrl = url.toString().trimEnd('/')
        val newOrigin = MonLearnerApiClient.origin(url)
        val oldOrigin = MonLearnerApiClient.origin(client.baseUrl)
        val changedOrigin = newOrigin != oldOrigin
        val suppliedToken = newApiToken ?: apiToken
        val nextToken = if (changedOrigin && !allowSameTokenOnOriginChange && suppliedToken == apiToken) {
            ""
        } else {
            suppliedToken.trim()
        }
        if (nextToken.isNotEmpty() && !MonLearnerApiClient.isValidHeaderToken(nextToken)) {
            showToast("Токен содержит недопустимые символы. Используйте ASCII без пробелов и переносов.", isError = true)
            return@withLock
        }

        val savedOk = preferences.saveServerConfig(
            normalizedUrl,
            nextToken,
            if (nextToken.isEmpty()) null else newOrigin,
        )
        serverUrlString = normalizedUrl
        apiToken = nextToken
        if (!savedOk && nextToken.isNotEmpty()) {
            showToast("Keystore недоступен: токен используется только в памяти и не сохранён на диск.", isError = true)
        }
        if (url != client.baseUrl || nextToken != client.apiToken) {
            rebuildClient(url, nextToken)
        }
        bootstrap()
    }

    suspend fun reconnect() = connectMutex.withLock {
        // Re-bootstrap without rewriting stored preferences so transient Keystore issues don't wipe ciphertext.
        bootstrap()
    }

    private fun rebuildClient(url: okhttp3.HttpUrl, token: String) {
        client.shutdown()
        config = null
        sfw = false
        sfwEpoch = ""
        sfwVersion = 0
        sfwReconcilePending = false
        sfwReconcileError = null
        retiredSfwEpochs.clear()
        sfwBoundSessions.clear()
        clientBoundSessions.clear()
        pendingInferenceTarget = null
        clearInspector()
        isTogglingSfw = false
        purgeImageCache()
        val next = MonLearnerApiClient(url, token)
        client = next
        rebuildImageLoader(next, imageCacheLimitMb)
        sfwNonce += 1
    }

    private fun rebuildImageLoader(apiClient: MonLearnerApiClient, limitMb: Int) {
        val ctx = appContext ?: return
        val maxMemBytes = limitMb.toLong() * 1024L * 1024L
        val cacheDir = File(ctx.cacheDir, "monlearner_coil_cache")
        val loader = ImageLoader.Builder(ctx)
            .components {
                add(OkHttpNetworkFetcherFactory(callFactory = { apiClient.httpClient }))
            }
            .memoryCache {
                MemoryCache.Builder()
                    .maxSizeBytes(maxMemBytes)
                    .build()
            }
            .diskCache {
                DiskCache.Builder()
                    .directory(cacheDir.toOkioPath())
                    .maxSizeBytes(maxMemBytes.coerceAtMost(512L * 1024L * 1024L))
                    .build()
            }
            .build()
        imageLoader?.shutdown()
        imageLoader = loader
    }

    fun purgeImageCache() {
        val target = imageLoader ?: return
        target.memoryCache?.clear()
        scope.launch(Dispatchers.IO) {
            runCatching { target.diskCache?.clear() }
        }
    }

    suspend fun purgeImageCacheAndAwait() {
        val target = imageLoader ?: return
        target.memoryCache?.clear()
        withContext(Dispatchers.IO) {
            runCatching { target.diskCache?.clear() }
        }
    }

    fun updateImageCacheLimit(mb: Int) {
        val clamped = mb.coerceIn(64, 1024)
        imageCacheLimitMb = clamped
        rebuildImageLoader(client, clamped)
        scope.launch { preferences.saveImageCacheLimitMb(clamped) }
    }

    fun updateThemeMode(mode: ThemeMode) {
        themeMode = mode
        scope.launch { preferences.saveThemeMode(mode) }
    }

    fun updateDynamicColor(enabled: Boolean) {
        dynamicColor = enabled
        scope.launch { preferences.saveDynamicColor(enabled) }
    }

    fun setMoreRootVisible(visible: Boolean) {
        if (visible && !showingMoreRoot) {
            clearInspector()
        }
        showingMoreRoot = visible
    }

    fun rememberedSection(workspace: AppWorkspace): AppSection {
        val candidate = rememberedSections[workspace] ?: workspace.defaultSection
        return candidate.availableSection(hasXY)
    }

    fun selectWorkspace(workspace: AppWorkspace) {
        selectSection(rememberedSection(workspace))
    }

    fun selectSection(section: AppSection) {
        pendingRestoredSection = null
        showingMoreRoot = false
        val effective = section.availableSection(hasXY)
        if (effective == selectedSection) return
        selectedSection = effective
        clearInspector()
        if (effective.workspace.sections(hasXY).size > 1) {
            rememberedSections[effective.workspace] = effective
            scope.launch { preferences.saveRememberedSection(effective.workspace, effective) }
        }
        scope.launch { preferences.saveSelectedSection(effective) }
    }

    fun selectArenaTab(tab: ArenaSubTab) {
        if (tab == arenaTab) return
        arenaTab = tab
        clearInspector()
        scope.launch { preferences.saveArenaTab(tab) }
    }

    fun setInspectorVisible(visible: Boolean) {
        if (suppressInspector && visible) return
        if (showInspector == visible) return
        showInspector = visible
        scope.launch { preferences.saveShowInspector(visible) }
        if (visible) refreshInspector() else cancelExplain()
    }

    suspend fun refreshConfig(forceSfwReconcile: Boolean = false) {
        configRequestId += 1
        val reqId = configRequestId
        val activeClient = client
        try {
            val loaded: ModelConfig = activeClient.get("/api/config")
            if (reqId != configRequestId || activeClient !== client) return
            config = loaded
            pendingRestoredSection?.let { pending ->
                pendingRestoredSection = null
                selectSection(pending)
            } ?: run {
                val fallback = selectedSection.availableSection(hasXY = loaded.hasXY)
                if (fallback != selectedSection) selectSection(fallback)
            }
            if ((!isTogglingSfw || forceSfwReconcile) && loaded.sfw != null) {
                applySfwState(
                    enabled = loaded.sfw,
                    version = loaded.sfwVersion ?: sfwVersion,
                    epoch = loaded.sfwEpoch ?: sfwEpoch,
                )
            }
            if (serverStatus == ServerStatus.Disconnected) {
                serverStatus = ServerStatus.Connected
            }
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            if (reqId != configRequestId || activeClient !== client) return
            if (handleUnauthorizedIfCurrent(activeClient, e)) return
            showToast(e.message ?: "Не удалось загрузить конфигурацию", isError = true)
        }
    }

    suspend fun refreshSfwIfConnected() {
        if (serverStatus != ServerStatus.Connected || isTogglingSfw) return
        refreshSfw()
    }

    private suspend fun refreshSfw(force: Boolean = false): Boolean {
        val activeClient = client
        val state = try {
            activeClient.get<SfwConfig>("/api/sfw")
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            handleUnauthorizedIfCurrent(activeClient, e)
            return false
        }
        if (activeClient !== client || (!force && isTogglingSfw)) return false
        applySfwState(
            enabled = state.sfw,
            version = state.version ?: sfwVersion,
            epoch = state.epoch ?: sfwEpoch,
        )
        sfwReconcilePending = false
        sfwReconcileError = null
        return true
    }

    suspend fun toggleSfw() {
        setSfw(!sfw)
    }

    @Serializable
    private data class SfwToggleBody(val sfw: Boolean)

    suspend fun setSfw(enabled: Boolean) {
        if (isTogglingSfw) return
        isTogglingSfw = true
        val activeClient = client
        val previousSfw = sfw
        try {
            if (enabled) {
                // Immediately invalidate caches, views and inspector BEFORE awaiting network.
                clearInspector()
                sfwBoundSessions.clear()
                purgeImageCache()
                sfw = true
                sfwReconcilePending = false
                sfwReconcileError = null
                sfwNonce += 1
            }
            val result: SfwConfig = activeClient.post("/api/sfw", SfwToggleBody(enabled))
            if (activeClient !== client) return
            applySfwState(
                enabled = result.sfw,
                version = result.version ?: (sfwVersion + 1),
                epoch = result.epoch ?: sfwEpoch,
            )
            showToast(if (result.sfw) "Режим SFW включён" else "Режим SFW выключен")
        } catch (e: CancellationException) {
            throw e
        } catch (e: Throwable) {
            if (activeClient !== client) return
            if (enabled && !previousSfw) {
                applySfwState(enabled = false, version = sfwVersion, epoch = sfwEpoch)
            }
            showToast("Не удалось переключить SFW: ${e.message}", isError = true)
            refreshConfig(forceSfwReconcile = true)
            if (activeClient !== client) return
            refreshSfw(force = true)
        } finally {
            if (activeClient === client) {
                isTogglingSfw = false
                if (sfwReconcilePending && serverStatus == ServerStatus.Connected) {
                    scope.launch { reconcileSfwOnResume() }
                }
            }
        }
    }

    fun applySfwState(enabled: Boolean, version: Int, epoch: String) {
        val epochChanged = epoch.isNotEmpty() && epoch != sfwEpoch
        if (epochChanged) {
            if (epoch in retiredSfwEpochs) return
            if (sfwEpoch.isNotEmpty()) retiredSfwEpochs.add(sfwEpoch)
            sfwEpoch = epoch
        } else if (version < sfwVersion) {
            return
        }
        if (!epochChanged && version == sfwVersion && enabled == sfw) return
        sfw = enabled
        sfwVersion = version
        sfwBoundSessions.clear()
        purgeImageCache()
        clearInspector()
        sfwNonce += 1
    }

    private fun cancelExplain() {
        explainRequestId += 1
        explainJob?.cancel()
        explainJob = null
        isLoadingExplain = false
        explainResult = null
        explainError = null
    }

    fun clearInspector() {
        cancelExplain()
        urlFeedDetails = null
        inspectedImage = null
        inspectorHistory.clear()
    }

    fun refreshInspector() {
        val item = inspectedImage ?: return
        if (!showInspector || item.hideScores || isTogglingSfw) return
        loadExplain(item)
    }

    fun inspect(
        image: InspectedImage,
        openPanel: Boolean = true,
        feedDetails: ExplainResultDTO? = null,
    ) {
        if (showingMoreRoot || isTogglingSfw) return
        if (sfw && image.rating != "general" && !image.sfwVerified) return

        val previous = inspectedImage
        val identityChanged = previous?.identity != image.identity
        val privacyChanged = previous?.hideScores != image.hideScores
        val arenaChanged = previous?.elo != image.elo ||
            previous?.score != image.score ||
            previous?.matches != image.matches
        if (identityChanged) {
            inspectorHistory.clear()
        }
        urlFeedDetails = feedDetails
        inspectedImage = image
        if (openPanel && !suppressInspector && !showInspector) {
            setInspectorVisible(true)
        } else if (!showInspector || image.hideScores) {
            cancelExplain()
        } else if (
            feedDetails != null ||
            identityChanged ||
            privacyChanged ||
            arenaChanged ||
            (explainResult == null && !isLoadingExplain)
        ) {
            loadExplain(image)
        }
    }

    fun inspectNeighbor(image: InspectedImage) {
        if (showingMoreRoot || isTogglingSfw) return
        if (sfw && image.rating != "general" && !image.sfwVerified) return
        val current = inspectedImage
        if (current != null && current.identity != image.identity) {
            inspectorHistory.add(current)
            if (inspectorHistory.size > 20) inspectorHistory.removeAt(0)
        }
        urlFeedDetails = null
        inspectedImage = image
        if (image.hideScores) {
            cancelExplain()
        } else {
            loadExplain(image)
        }
    }

    fun popInspector() {
        if (inspectorHistory.isEmpty()) return
        val previous = inspectorHistory.removeAt(inspectorHistory.lastIndex)
        urlFeedDetails = null
        inspectedImage = previous
        if (previous.hideScores) {
            cancelExplain()
        } else {
            loadExplain(previous)
        }
    }

    fun loadExplain(item: InspectedImage) {
        val selected = inspectedImage ?: return
        if (selected.identity != item.identity || selected.hideScores) return
        cancelExplain()
        if (selectedSection == AppSection.URL_FEED && urlFeedDetails != null) {
            explainResult = urlFeedDetails
            return
        }
        val reqId = explainRequestId
        val expectedNonce = sfwNonce
        val activeClient = client
        isLoadingExplain = true
        val query = buildList {
            if (item.gallery.isNotEmpty()) add("gallery" to item.gallery)
            if (item.imageId.isNotEmpty() && item.imageId.all { it.isDigit() }) {
                add("image_id" to item.imageId)
            }
        }
        explainJob = scope.launch {
            try {
                val res: ExplainResultDTO = try {
                    activeClient.get("/api/explain/${item.md5}", query)
                } catch (e: ApiException) {
                    // Fallback without gallery/image_id when image moved galleries or lives in an extra gallery.
                    if (query.isNotEmpty() && (e.status == 400 || e.status == 404)) {
                        activeClient.get("/api/explain/${item.md5}")
                    } else {
                        throw e
                    }
                }
                if (reqId != explainRequestId || expectedNonce != sfwNonce ||
                    inspectedImage?.identity != item.identity
                ) return@launch
                explainResult = res
            } catch (e: CancellationException) {
                throw e
            } catch (e: Throwable) {
                if (reqId != explainRequestId || expectedNonce != sfwNonce ||
                    inspectedImage?.identity != item.identity
                ) return@launch
                explainError = e.message ?: "Ошибка загрузки данных"
            } finally {
                if (reqId == explainRequestId) {
                    isLoadingExplain = false
                    explainJob = null
                }
            }
        }
    }

    fun openConfirmedVariantGroup(query: String) {
        pendingVariantSearchQuery = query
        selectSection(AppSection.ARENA)
        selectArenaTab(ArenaSubTab.VARIANTS)
    }

    fun openInInference(md5: String, gallery: String = "") {
        if (selectedSection == AppSection.URL_FEED && (gallery.isEmpty() || md5.isEmpty())) {
            showToast("Для хитмапа сначала импортируйте изображение.", isError = true)
            return
        }
        pendingInferenceTarget = PendingInferenceTarget(md5 = md5, gallery = gallery)
        selectSection(AppSection.INFERENCE)
    }

    fun openSharedImageInInference(uri: Uri) {
        pendingUrlFeedInput = null
        pendingInferenceUri = uri
        selectSection(AppSection.INFERENCE)
    }

    fun openSharedUrlInFeed(url: String) {
        pendingInferenceUri = null
        pendingUrlFeedInput = url
        selectSection(AppSection.URL_FEED)
    }

    fun openInViewer(query: String) {
        pendingViewerQuery = query
        selectSection(AppSection.VIEWER)
    }

    fun openDashboardAction(action: String?) {
        when (action) {
            "arena" -> {
                selectSection(AppSection.ARENA)
                selectArenaTab(ArenaSubTab.BATTLE)
            }
            "arena-variants" -> {
                selectSection(AppSection.ARENA)
                selectArenaTab(ArenaSubTab.VARIANTS)
            }
            "arena-chains" -> {
                selectSection(AppSection.ARENA)
                selectArenaTab(ArenaSubTab.CHAINS)
            }
            else -> {
                AppSection.fromRaw(action)?.let { selectSection(it); return }
                AppWorkspace.fromRaw(action)?.let { selectWorkspace(it) }
            }
        }
    }

    fun showToast(text: String, isError: Boolean = false) {
        toastJob?.cancel()
        toast = ToastMessage(text = text, isError = isError)
        toastJob = scope.launch {
            delay(if (isError) 4500L else 2600L)
            toast = null
        }
    }

    suspend fun getPreferenceString(key: String): String? = preferences.getString(key)
    suspend fun putPreferenceString(key: String, value: String?) = preferences.putString(key, value)
}
