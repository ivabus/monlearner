package dev.ivabus.monlearner.ui.screens.audit

import android.net.Uri
import androidx.activity.compose.BackHandler
import androidx.activity.compose.LocalOnBackPressedDispatcherOwner
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ArrowDropDown
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.input.PasswordVisualTransformation
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.Axes
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.SfwConfig
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.EmptyStateView
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.serializer
import kotlinx.serialization.json.*
import kotlin.math.round

@Serializable
private data class Point(val x: Double, val y: Double) {
    val caption get() = "X ${x.auditNumber()}   Y ${y.auditNumber()}"
}

@Serializable
private enum class AnnotationMode(val title: String, val path: String) {
    NORMAL("Разметка", "/api/random"),
    AUDIT("Слепой аудит", "/api/blind-audit"),
    REVIEW("Слепая переоценка", "/api/blind-review"),
}

@Serializable
private data class AnnotationPrediction(
    val x: Double, val y: Double, @SerialName("model_axes") val modelAxes: Axes? = null,
)

@Serializable
private data class AnnotationState(
    val url: String, val gallery: String, val query: String, val configured: Boolean,
    val axes: Axes, val count: Int,
    @SerialName("can_go_back") val canGoBack: Boolean,
    val sfw: Boolean,
    @SerialName("sfw_epoch") val epoch: String,
    @SerialName("sfw_version") val version: Int,
    @SerialName("annotation_prefetch") val prefetch: Boolean = false,
    @SerialName("annotation_queue_by_image") val byImage: Boolean = false,
) {
    val scope get() = buildList {
        add("sfw_epoch" to epoch)
        add("sfw_version" to version.toString())
        if (sfw) add("sfw" to "1")
    }
}

@Serializable
private data class AuditIdentity(
    val source: String, val position: Int, val md5: String,
    @SerialName("original_timestamp") val timestamp: String,
)

@Serializable
private data class AuditMetrics(
    val sampled: Int, val reviewed: Int,
    @SerialName("mae_x") val maeX: Double? = null,
    @SerialName("mae_y") val maeY: Double? = null,
    @SerialName("drift_x") val driftX: Double? = null,
    @SerialName("drift_y") val driftY: Double? = null,
)

@Serializable
private data class QueryProgress(val rated: Int, val total: Int)

private data class HistoryItem(val id: String, val md5: String, val gallery: String, val cursor: String?) {
    val path get() = "/api/image/$id/$md5"
    val parameters get() = listOf("gallery" to gallery)

    fun next(state: AnnotationState) = buildList {
        add("query" to state.query)
        add("previous" to id)
        add("previous_gallery" to gallery)
        add("exclude_previous" to "1")
        cursor?.let { add("after" to it) }
        if (state.byImage) add("exclude_image" to "$id:$md5") else add("exclude_md5" to md5)
    }
}

private class AnnotationImage(
    val bytes: ByteArray, val item: HistoryItem, val page: String?, val phash: String?,
    val lookup: Boolean, val audit: AuditIdentity?, val reviewTimestamp: String?, savedPoint: Point?,
) {
    var saved by mutableStateOf(savedPoint)

    fun inspection(client: MonLearnerApiClient, state: AnnotationState) = InspectedImage(
        item.md5, item.id, item.gallery, "/api/map/thumbnail/${item.id}/${item.md5}",
        client.resolveUrlString(item.path, item.parameters + state.scope), pageUrl = page,
        sfwVerified = state.sfw, hideScores = audit != null || reviewTimestamp != null,
    )

    fun previous(state: AnnotationState, next: HistoryItem?) = buildJsonObject {
        put("image_id", item.id)
        put("md5", item.md5)
        put("gallery", item.gallery)
        put("sfw_epoch", state.epoch)
        put("sfw_version", state.version)
        saved?.let { put("point", MonLearnerJson.encodeToJsonElement(Point.serializer(), it)) }
        if (next != null) putJsonObject("queued") {
            put("image_id", next.id)
            put("md5", next.md5)
            put("query", state.query)
            put("url", state.url)
            put("source_gallery", state.gallery)
            put("sfw_epoch", state.epoch)
            put("sfw_version", state.version)
        }
    }
}

private suspend fun MonLearnerApiClient.fetchAnnotation(
    state: AnnotationState, path: String, params: List<Pair<String, String>> = emptyList(),
    previous: HistoryItem? = null,
): AnnotationImage {
    // All queue and history endpoints return binary image data. Never re-request a random URL for display.
    val (bytes, meta) = getData(path, params + state.scope)
    val review = path == AnnotationMode.REVIEW.path
    // Unlike the other image routes, blind-review does not attach queue scope headers.
    val validScope = if (review) {
        val policy = get<SfwConfig>("/api/sfw")
        policy.sfw == state.sfw && policy.epoch == state.epoch && policy.version == state.version
    } else meta.header("X-SFW-Epoch") == state.epoch && meta.header("X-SFW-Version") == state.version.toString()
    if (!validScope) {
        throw ApiException(409, "Режим SFW изменился.", "queue_scope")
    }
    val id = meta.header("X-Image-Id")
    val md5 = meta.header("X-Image-MD5")
    check(!id.isNullOrBlank() && !md5.isNullOrBlank() && bytes.isNotEmpty()) { "Нет данных изображения." }
    check(previous == null || md5 == previous.md5) { "Изображение в истории изменилось." }
    val item = HistoryItem(id, md5, Uri.decode(meta.header("X-Image-Gallery").orEmpty()).orEmpty(),
        previous?.cursor ?: meta.header("X-Image-Queue-Cursor"))
    val timestamp = if (review) {
        check(!item.cursor.isNullOrBlank()) { "Нет позиции в очереди переоценки." }
        meta.header("X-Review-Timestamp") ?: error("Нет исходной ревизии оценки.")
    } else null
    val audit = if (path == AnnotationMode.AUDIT.path) {
        val raw = meta.header("X-Audit-Identity") ?: error("Нет идентификатора контрольной выборки.")
        val identity = MonLearnerJson.decodeFromString(AuditIdentity.serializer(), raw)
        check(meta.header("X-Audit-Review") == "1" && identity.md5 == md5 &&
            identity.timestamp.trim() == meta.header("X-Review-Timestamp") && identity.position > 0) {
            "Не удалось проверить данные контрольной выборки."
        }
        identity
    } else null
    val x = meta.header("X-Rating-X")?.toDoubleOrNull()
    val y = meta.header("X-Rating-Y")?.toDoubleOrNull()
    return AnnotationImage(bytes, item, meta.header("X-Image-Page"), meta.header("X-Image-PHash"),
        meta.header("X-Image-MD5-Lookup") == "1", audit, timestamp,
        if (!review && audit == null && x != null && y != null) Point(x, y) else null)
}

private enum class Action { LOAD, SAVE, SKIP, BACK }

private class AnnotationSession(val app: AppState, val mode: AnnotationMode) {
    val blind get() = mode != AnnotationMode.NORMAL
    val client = app.client
    private val nonce = app.sfwNonce
    private val history = mutableStateListOf<HistoryItem>()
    private var queued: AnnotationImage? = null

    var state by mutableStateOf<AnnotationState?>(null)
        private set
    var image by mutableStateOf<AnnotationImage?>(null)
        private set
    var draft by mutableStateOf<Point?>(null)
    var prediction by mutableStateOf<Point?>(null)
        private set
    var modelAxes by mutableStateOf<Axes?>(null)
        private set
    var predictionFailed by mutableStateOf(false)
        private set
    var metrics by mutableStateOf<AuditMetrics?>(null)
        private set
    var progress by mutableStateOf<QueryProgress?>(null)
        private set
    var progressRevision by mutableIntStateOf(0)
    var progressFailed by mutableStateOf(false)
        private set
    var busy by mutableStateOf(false)
        private set
    var message by mutableStateOf<String?>(null)
        private set
    var exhausted by mutableStateOf(false)
        private set
    var decoded by mutableStateOf(false)

    val canBack get() = !blind && (history.isNotEmpty() || state?.canGoBack == true)
    val modified get() = draft != image?.saved
    val canSave get() = !busy && decoded && draft != null && draft != image?.saved && (!blind || image?.saved == null)

    private fun checkScope() {
        if (app.client !== client || app.isTogglingSfw || app.sfwNonce != nonce) throw CancellationException()
    }

    private fun display(next: AnnotationImage?) {
        checkScope()
        queued = null
        image = next
        draft = next?.saved
        prediction = null
        modelAxes = null
        predictionFailed = false
        decoded = false
        exhausted = false
    }

    private suspend fun load() {
        display(null)
        state = null
        progress = null
        metrics = null
        history.clear()
        val config = client.get<AnnotationState>("/api/state", app.auditQuery())
        checkScope()
        if (config.sfw != app.sfw || config.epoch != app.sfwEpoch || config.version != app.sfwVersion) {
            app.applySfwState(config.sfw, config.version, config.epoch)
            checkScope()
            error("Режим SFW изменился. Обновите разметку.")
        }
        state = config
        if (!config.configured) return
        try {
            display(client.fetchAnnotation(config, mode.path,
                if (mode == AnnotationMode.AUDIT) emptyList() else listOf("query" to config.query)))
        } finally {
            // The first GET creates the audit sample, including when it is already exhausted.
            progressRevision++
        }
    }

    suspend fun configure(
        config: AnnotationState, url: String, gallery: String, token: String, query: String, axes: Axes,
    ) {
        checkScope()
        val sourceChanged = !config.configured || url != config.url || gallery != config.gallery || token.isNotEmpty()
        var applied = false
        try {
            if (sourceChanged) {
                client.postUnit("/api/source", buildJsonObject {
                    put("url", url)
                    put("gallery", gallery)
                    if (token.isNotEmpty()) put("token", token)
                }, config.scope)
                applied = true
                checkScope()
            }
            // Changing the connection clears the server query, even if the form kept it unchanged.
            if (sourceChanged || query != config.query) {
                client.postUnit("/api/query", buildJsonObject { put("query", query) }, config.scope)
                applied = true
                checkScope()
            }
            if (axes != config.axes) {
                client.postUnit("/api/axes", buildJsonObject {
                    put("x", axes.x)
                    put("y", axes.y)
                }, config.scope)
            }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (app.handleUnauthorizedIfCurrent(client, e) || !applied) throw e
            app.showToast("Настройки сохранены частично. ${e.message.orEmpty()}", isError = true)
        }
        checkScope()
    }

    private suspend fun back(config: AnnotationState) {
        val last = history.lastOrNull()
        val next = if (last == null) client.fetchAnnotation(config, "/api/previous")
        else try {
            client.fetchAnnotation(config, last.path, last.parameters, last)
        } catch (e: ApiException) {
            if (e.status == 404) history.removeAt(history.lastIndex)
            throw e
        }
        display(next)
        if (last != null) history.removeAt(history.lastIndex)
        state = config.copy(canGoBack = false)
    }

    private suspend fun save(config: AnnotationState, current: AnnotationImage, point: Point) {
        val item = current.item
        val old = current.saved
        if (mode == AnnotationMode.AUDIT) {
            val identity = requireNotNull(current.audit)
            val body = buildJsonObject {
                put("image_id", item.id)
                put("md5", item.md5)
                put("x", point.x)
                put("y", point.y)
                put("review_timestamp", identity.timestamp)
                put("audit_identity", MonLearnerJson.encodeToJsonElement(AuditIdentity.serializer(), identity))
            }
            metrics = client.post<AuditMetrics, JsonObject>("/api/blind-audit", body, config.scope)
        } else {
            val count = if (old != null) {
                // Gallery moves can change the ID. Map edits match by MD5 and check the previous point.
                val body = buildJsonObject {
                    putJsonArray("entries") {
                        add(buildJsonObject {
                            put("image_id", item.id)
                            put("md5", item.md5)
                            put("previous", MonLearnerJson.encodeToJsonElement(Point.serializer(), old))
                            put("x", point.x)
                            put("y", point.y)
                        })
                    }
                }
                client.post<JsonObject, JsonObject>("/api/map/ratings", body, config.scope)
                config.count
            } else {
                val body = buildJsonObject {
                    put("image_id", item.id)
                    put("md5", item.md5)
                    put("x", point.x)
                    put("y", point.y)
                    if (mode == AnnotationMode.REVIEW) put("review_timestamp", requireNotNull(current.reviewTimestamp))
                    else put("expected_unrated", true)
                    current.phash?.let { put("phash", it) }
                }
                client.post<JsonObject, JsonObject>("/api/rating", body, config.scope).getValue("count").jsonPrimitive.int
            }
            checkScope()
            state = config.copy(count = count, canGoBack = true)
            progressRevision++
            app.refreshInspector()
        }
        checkScope()
        current.saved = point
    }

    private suspend fun advance(config: AnnotationState, current: AnnotationImage) {
        if (blind) {
            val after = current.item.cursor ?: requireNotNull(current.audit).position.toString()
            display(client.fetchAnnotation(config, mode.path, buildList {
                add("after" to after)
                if (mode == AnnotationMode.REVIEW) add("query" to config.query)
            }))
            return
        }
        // Validate the prefetched image against concurrent ratings and source changes.
        try {
            client.post<JsonObject, JsonObject>("/api/previous", current.previous(config, queued?.item), config.scope)
        } catch (e: ApiException) {
            if (e.code != "queue_stale" || queued == null) throw e
            queued = null
            client.post<JsonObject, JsonObject>("/api/previous", current.previous(config, null), config.scope)
        }
        checkScope()
        val next = queued ?: client.fetchAnnotation(config, "/api/random", current.item.next(config))
        rememberStep(current.item)
        display(next)
    }

    private fun rememberStep(item: HistoryItem) {
        history.add(item)
        if (history.size > 30) history.removeAt(0)
    }

    suspend fun perform(action: Action, feedback: () -> Unit = {}) {
        if (busy || action == Action.SAVE && !canSave || action == Action.BACK && !canBack) return
        checkScope()
        busy = true
        message = null
        var saved = false
        try {
            when (action) {
                Action.LOAD -> load()
                Action.BACK -> back(state ?: return)
                Action.SAVE, Action.SKIP -> {
                    val current = image ?: return
                    val config = state ?: return
                    if (action == Action.SAVE) {
                        save(config, current, draft ?: return)
                        saved = true
                        feedback()
                        if (current.lookup) {
                            app.showToast("Оценка сохранена")
                            return
                        }
                    }
                    advance(config, current)
                }
            }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            checkScope()
            app.handleUnauthorizedIfCurrent(client, e)
            val api = e as? ApiException
            if (api?.code == "queue_scope" || (api?.status == 403 && api.message.startsWith("Режим SFW изменился"))) {
                display(null)
                history.clear()
                state = null
                app.refreshSfwIfConnected()
            } else if (api?.code == "exhausted" || api?.code == "empty_query") {
                if (!blind) image?.let { rememberStep(it.item) }
                display(null)
                exhausted = true
            }
            message = (if (saved) "Оценка сохранена. " else "") + (e.message ?: "Не удалось загрузить изображение")
        } finally {
            busy = false
        }
    }

    suspend fun prefetch(current: AnnotationImage, config: AnnotationState) {
        if (busy || blind || current.lookup || !config.prefetch || queued != null) return
        try {
            val next = client.fetchAnnotation(config, "/api/queue", current.item.next(config))
            checkScope()
            if (image === current && !busy) queued = next
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (app.handleUnauthorizedIfCurrent(client, e)) return
            // On-demand loading handles exhaustion and retry if prefetch fails.
            if (e is ApiException && e.code == "queue_scope") app.refreshSfwIfConnected()
        }
    }

    suspend fun predict(current: AnnotationImage, config: AnnotationState) {
        if (blind) return
        val item = current.item
        val body = buildJsonObject {
            put("image_id", item.id)
            put("md5", item.md5)
            if (item.gallery.isNotBlank()) put("gallery", item.gallery)
        }
        try {
            val result = client.post<AnnotationPrediction, JsonObject>("/api/predict/gallery", body, config.scope)
            if (image === current) {
                prediction = Point(result.x, result.y)
                modelAxes = result.modelAxes
            }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (app.handleUnauthorizedIfCurrent(client, e)) return
            if (image === current) predictionFailed = true
        }
    }

    suspend fun refreshProgress() {
        val config = state ?: return
        if (!config.configured || mode == AnnotationMode.REVIEW) return
        progressFailed = false
        try {
            if (mode == AnnotationMode.AUDIT) {
                val result = client.get<AuditMetrics>("/api/blind-audit/metrics", config.scope)
                if (result.reviewed >= (metrics?.reviewed ?: 0)) metrics = result
            } else {
                progress = client.get<QueryProgress>("/api/query-progress", config.scope + ("query" to config.query))
            }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (app.handleUnauthorizedIfCurrent(client, e)) return
            progressFailed = true
        }
    }
}

@Composable
fun AnnotationScreen(appState: AppState) {
    AuditPreferences(appState, "audit.annotation.blind", Boolean.serializer(), false) { legacyBlind, _ ->
        val fallback = if (legacyBlind) AnnotationMode.AUDIT else AnnotationMode.NORMAL
        AuditPreferences(appState, "audit.annotation.mode", AnnotationMode.serializer(), fallback) { mode, change ->
            AuditScope(appState, needsXY = true) {
                key(mode) {
                    val session = remember { AnnotationSession(appState, mode) }
                    DisposableEffect(session) {
                        appState.suppressInspector = session.blind
                        if (session.blind) appState.clearInspector()
                        onDispose { appState.suppressInspector = false }
                    }
                    AnnotationWorkspace(session, change)
                }
            }
        }
    }
}

@Composable
private fun AnnotationWorkspace(session: AnnotationSession, changeMode: (AnnotationMode) -> Unit) {
    val app = session.app
    val current = session.image
    val config = session.state
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    var menu by remember { mutableStateOf(false) }
    var settings by remember { mutableStateOf(false) }
    var pending by remember { mutableStateOf<(() -> Unit)?>(null) }
    fun guard(action: () -> Unit) {
        if (session.modified) pending = action else action()
    }
    fun perform(action: Action) {
        val run: () -> Unit = {
            scope.launch { session.perform(action) { haptic.performHapticFeedback(HapticFeedbackType.LongPress) } }
        }
        if (action == Action.SAVE) run() else guard(run)
    }
    val dispatcher = LocalOnBackPressedDispatcherOwner.current?.onBackPressedDispatcher
    var leave by remember { mutableStateOf(false) }
    BackHandler(enabled = session.modified && !leave) {
        if (!session.busy) guard { leave = true }
    }
    LaunchedEffect(leave) {
        if (leave) {
            session.draft = session.image?.saved
            dispatcher?.onBackPressed()
            leave = false
        }
    }
    LaunchedEffect(session) { session.perform(Action.LOAD) }
    LaunchedEffect(session.progressRevision) {
        if (session.progressRevision > 0) session.refreshProgress()
    }
    LaunchedEffect(current, session.busy) {
        if (current != null && config != null) session.prefetch(current, config)
    }
    LaunchedEffect(current) {
        if (current != null && config != null && !session.blind) session.predict(current, config)
    }
    LaunchedEffect(current, app.selectedSection) {
        if (app.selectedSection == AppSection.ANNOTATION && !app.isTogglingSfw) {
            if (current == null || config == null || session.blind) app.clearInspector()
            else app.inspect(current.inspection(session.client, config), openPanel = false)
        }
    }

    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            Box(Modifier.weight(1f)) {
                TextButton({ menu = true }, enabled = !session.busy) {
                    Text(session.mode.title)
                    Icon(Icons.Rounded.ArrowDropDown, "Выбрать режим")
                }
                DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                    AnnotationMode.entries.forEach { option ->
                        DropdownMenuItem(text = { Text(option.title) }, onClick = {
                            menu = false
                            if (option != session.mode) guard { changeMode(option) }
                        })
                    }
                }
            }
            IconButton({ settings = true }, enabled = config != null && !session.busy) {
                Icon(Icons.Rounded.Tune, "Источник, запрос и оси")
            }
            IconButton({ perform(Action.LOAD) }, enabled = !session.busy) {
                Icon(Icons.Rounded.Refresh, "Обновить очередь")
            }
        }
        AnnotationProgress(session)
        if (session.busy && current != null) LinearProgressIndicator(Modifier.fillMaxWidth())
        if (current == null || config == null) {
            if (session.canBack && !session.busy) {
                TextButton({ perform(Action.BACK) }, Modifier.padding(horizontal = 12.dp)) { Text("Назад") }
            }
            when {
                config?.configured == false -> EmptyStateView("Monbooru не подключён", Icons.Rounded.Tune,
                    actionLabel = "Настроить источник", onAction = { settings = true })
                session.busy || session.message == null -> LoadingStateView("Загрузка изображения…")
                session.exhausted -> EmptyStateView("Очередь закончилась", Icons.Rounded.CheckCircle,
                    message = session.message, actionLabel = "Начать заново", onAction = { perform(Action.LOAD) })
                else -> ErrorStateView(session.message.orEmpty(), { perform(Action.LOAD) })
            }
        } else {
            BoxWithConstraints(Modifier.fillMaxWidth().weight(1f)) {
                val wide = maxWidth >= 600.dp && maxWidth > maxHeight
                val height = maxHeight
                val panelWidth = (maxWidth * 0.44f).coerceIn(288.dp, 384.dp)
                if (wide) {
                    Row(Modifier.fillMaxSize()) {
                        AnnotationPreview(session, current, config, Modifier.weight(1f).fillMaxHeight())
                        AnnotationPanel(session, config.axes, (height - 150.dp).coerceIn(144.dp, 300.dp),
                            Modifier.width(panelWidth).fillMaxHeight()) { perform(it) }
                    }
                } else {
                    val panelHeight = (height * 0.54f).coerceIn(minOf(height * 0.62f, 290.dp), 420.dp)
                    Column(Modifier.fillMaxSize()) {
                        AnnotationPreview(session, current, config, Modifier.fillMaxWidth().weight(1f))
                        AnnotationPanel(session, config.axes, (panelHeight - 152.dp).coerceIn(136.dp, 288.dp),
                            Modifier.fillMaxWidth().height(panelHeight)) { perform(it) }
                    }
                }
            }
        }
    }
    if (settings && config != null) {
        AnnotationSettings(session, config, { settings = false }) { action ->
            guard {
                scope.launch {
                    if (action()) {
                        settings = false
                        session.perform(Action.LOAD)
                        app.refreshConfig()
                    }
                }
            }
        }
    }
    pending?.let { action ->
        AlertDialog(
            onDismissRequest = { pending = null },
            title = { Text("Сбросить несохранённую оценку?") },
            text = { Text("Изменения X и Y будут потеряны.") },
            confirmButton = {
                TextButton({
                    pending = null
                    action()
                }) { Text("Сбросить", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = { TextButton({ pending = null }) { Text("Отмена") } },
        )
    }
}

@Composable
private fun AnnotationSettings(
    session: AnnotationSession, config: AnnotationState, dismiss: () -> Unit,
    submit: (suspend () -> Boolean) -> Unit,
) {
    var url by remember { mutableStateOf(config.url) }
    var gallery by remember { mutableStateOf(config.gallery) }
    var token by remember { mutableStateOf("") }
    var query by remember { mutableStateOf(config.query) }
    var x by remember { mutableStateOf(config.axes.x) }
    var y by remember { mutableStateOf(config.axes.y) }
    var saving by remember { mutableStateOf(false) }
    var failure by remember { mutableStateOf<String?>(null) }
    val endpoint = url.trim().trimEnd('/')
    val needsToken = !config.configured || endpoint != config.url
    val valid = endpoint.isNotEmpty() && (!needsToken || token.isNotBlank()) &&
        query.length <= 1024 && x.length <= 48 && y.length <= 48
    AlertDialog(
        onDismissRequest = { if (!saving) dismiss() },
        title = { Text("Источник, запрос и оси") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Настройки изменятся на сервере для всех клиентов.", style = MaterialTheme.typography.bodySmall)
                OutlinedTextField(url, { url = it }, label = { Text("URL Monbooru") },
                    singleLine = true, enabled = !saving, keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri))
                OutlinedTextField(gallery, { gallery = it }, label = { Text("Галерея") },
                    singleLine = true, enabled = !saving)
                OutlinedTextField(token, { token = it }, label = { Text("Токен Monbooru") },
                    singleLine = true, enabled = !saving, visualTransformation = PasswordVisualTransformation(),
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Password),
                    supportingText = { Text(if (needsToken) "Требуется доступ read" else "Пусто — сохранить токен") })
                OutlinedTextField(query, { query = it }, label = { Text("Запрос Monbooru") },
                    singleLine = true, enabled = !saving, isError = query.length > 1024)
                OutlinedTextField(x, { x = it }, label = { Text("Название оси X") },
                    singleLine = true, enabled = !saving, isError = x.length > 48)
                OutlinedTextField(y, { y = it }, label = { Text("Название оси Y") },
                    singleLine = true, enabled = !saving, isError = y.length > 48)
                failure?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                if (saving) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        confirmButton = {
            TextButton(enabled = valid && !saving, onClick = {
                failure = null
                submit {
                    saving = true
                    try {
                        session.configure(config, endpoint, gallery.trim(), token.trim(), query.trim(), Axes(x.trim(), y.trim()))
                        true
                    } catch (e: Exception) {
                        if (e is CancellationException) throw e
                        failure = e.message ?: "Не удалось изменить настройки"
                        saving = false
                        false
                    }
                }
            }) { Text("Применить") }
        },
        dismissButton = { TextButton(dismiss, enabled = !saving) { Text("Отмена") } },
    )
}

@Composable
private fun AnnotationProgress(session: AnnotationSession) {
    val metrics = session.metrics
    val progress = session.progress
    val summary = when {
        session.mode == AnnotationMode.REVIEW -> "Переоценка заменяет исходную оценку"
        metrics != null -> "Проверено ${metrics.reviewed} из ${metrics.sampled}"
        session.mode == AnnotationMode.AUDIT -> "Контрольная выборка"
        progress != null -> "Оценено ${progress.rated} из ${progress.total}"
        else -> session.state?.let { "Всего оценок ${it.count}" }.orEmpty()
    }
    Row(Modifier.fillMaxWidth().padding(horizontal = 16.dp, vertical = 2.dp),
        verticalAlignment = Alignment.CenterVertically) {
        Text(summary, style = MaterialTheme.typography.bodySmall)
        Spacer(Modifier.width(10.dp))
        if (session.progressFailed) {
            Text("Повторить запрос", Modifier.clickable { session.progressRevision++ },
                style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.primary)
        } else if (session.blind && metrics != null && metrics.reviewed > 0) {
            Column {
                Text("MAE  X ${metrics.maeX?.auditNumber()} · Y ${metrics.maeY?.auditNumber()}",
                    style = MaterialTheme.typography.labelSmall)
                Text("Сдвиг  X ${metrics.driftX?.auditNumber()} · Y ${metrics.driftY?.auditNumber()}",
                    style = MaterialTheme.typography.labelSmall)
            }
        } else if (!session.blind) {
            Text(session.state?.query.orEmpty(), maxLines = 1, overflow = TextOverflow.Ellipsis,
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        }
    }
}

@Composable
private fun AnnotationPreview(
    session: AnnotationSession, current: AnnotationImage, config: AnnotationState, modifier: Modifier,
) {
    val loader = session.app.imageLoader
    val context = LocalContext.current
    var scale by remember(current) { mutableFloatStateOf(1f) }
    var pan by remember(current) { mutableStateOf(Offset.Zero) }
    var failed by remember(current) { mutableStateOf(false) }
    var retry by remember(current) { mutableIntStateOf(0) }
    val request = remember(context, current, retry) {
        ImageRequest.Builder(context).data(current.bytes).size(1920, 1920).build()
    }
    Box(modifier.padding(8.dp).clip(MaterialTheme.shapes.medium), contentAlignment = Alignment.Center) {
        if (loader == null || failed) {
            TextButton({
                retry++
                failed = false
            }) { Text("Не удалось открыть. Повторить") }
        } else {
            key(current, retry) {
                AsyncImage(
                    model = request, imageLoader = loader, contentScale = ContentScale.Fit,
                    contentDescription = if (session.blind) "Контрольное изображение" else "Изображение #${current.item.id}",
                    onSuccess = { if (session.image === current) session.decoded = true },
                    onError = { failed = true },
                    modifier = Modifier.fillMaxSize()
                        .clickable(enabled = !session.blind || scale > 1f) {
                            if (scale > 1f) {
                                scale = 1f
                                pan = Offset.Zero
                            } else if (!session.blind) {
                                session.app.inspect(current.inspection(session.client, config))
                            }
                        }
                        .pointerInput(current) {
                            detectTransformGestures { _, delta, zoom, _ ->
                                scale = (scale * zoom).coerceIn(1f, 6f)
                                val dx = size.width * (scale - 1f) / 2
                                val dy = size.height * (scale - 1f) / 2
                                pan = Offset((pan.x + delta.x).coerceIn(-dx, dx), (pan.y + delta.y).coerceIn(-dy, dy))
                            }
                        }
                        .graphicsLayer {
                            scaleX = scale
                            scaleY = scale
                            translationX = pan.x
                            translationY = pan.y
                        },
                )
            }
            if (!session.decoded) CircularProgressIndicator()
        }
    }
}

@Composable
private fun AnnotationPanel(
    session: AnnotationSession, axes: Axes, padSize: Dp, modifier: Modifier, perform: (Action) -> Unit,
) {
    var editing by remember(session.image) { mutableStateOf(false) }
    val enabled = !session.busy && session.decoded && (!session.blind || session.image?.saved == null)
    val point = session.draft
    val prediction = if (session.blind) null else session.prediction
    Column(modifier.padding(horizontal = 10.dp), horizontalAlignment = Alignment.CenterHorizontally) {
        Column(Modifier.fillMaxWidth().weight(1f).verticalScroll(rememberScrollState()),
            horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.Center) {
            session.message?.let { Text(it, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodySmall) }
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.Center) {
                TextButton({ editing = true }, enabled = enabled) {
                    Icon(Icons.Rounded.Edit, null, Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(point?.caption ?: "Укажите X и Y")
                }
                if (point != session.image?.saved) {
                    TextButton({ session.draft = session.image?.saved }, enabled = enabled) { Text("Отменить") }
                }
            }
            Text("↑ ${axes.qualityAxisTitle}", style = MaterialTheme.typography.labelSmall,
                maxLines = 1, overflow = TextOverflow.Ellipsis)
            RatingPad(point, prediction, enabled, padSize) { session.draft = it }
            Text("${axes.styleAxisTitle} →", style = MaterialTheme.typography.labelSmall,
                maxLines = 1, overflow = TextOverflow.Ellipsis)
            if (!session.blind) {
                session.modelAxes?.takeIf { it != axes }?.let {
                    MetricPill("Оси модели отличаются · X: ${it.x}, Y: ${it.y}",
                        tint = LocalSemanticColors.current.warning, monospaced = false)
                }
                Text(when {
                    prediction != null -> "◇ Прогноз   ${prediction.caption}"
                    session.predictionFailed -> "Прогноз недоступен"
                    else -> "Расчёт прогноза…"
                }, style = MaterialTheme.typography.bodySmall, color = LocalSemanticColors.current.info)
            }
        }
        FlowRow(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.Center) {
            if (!session.blind) TextButton({ perform(Action.BACK) }, enabled = !session.busy && session.canBack) {
                Text("Назад")
            }
            if (session.image?.lookup != true) TextButton({ perform(Action.SKIP) }, enabled = !session.busy) {
                Text("Пропустить")
            }
            Button({ perform(Action.SAVE) }, enabled = session.canSave) { Text("Сохранить") }
        }
    }
    if (editing) {
        var x by remember { mutableStateOf(point?.x?.toString().orEmpty()) }
        var y by remember { mutableStateOf(point?.y?.toString().orEmpty()) }
        val a = x.auditCoordinate()
        val b = y.auditCoordinate()
        AlertDialog(
            onDismissRequest = { editing = false },
            title = { Text("Оценка от −10 до +10") },
            text = {
                Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    OutlinedTextField(x, { x = it }, singleLine = true, label = { Text(axes.styleAxisTitle) },
                        isError = x.isNotEmpty() && a == null)
                    OutlinedTextField(y, { y = it }, singleLine = true, label = { Text(axes.qualityAxisTitle) },
                        isError = y.isNotEmpty() && b == null)
                }
            },
            confirmButton = {
                TextButton({
                    if (a != null && b != null) session.draft = Point(a, b)
                    editing = false
                }, enabled = a != null && b != null) { Text("Применить") }
            },
            dismissButton = { TextButton({ editing = false }) { Text("Отмена") } },
        )
    }
}

@Composable
private fun RatingPad(point: Point?, prediction: Point?, enabled: Boolean, side: Dp, change: (Point) -> Unit) {
    val haptic = LocalHapticFeedback.current
    val colors = MaterialTheme.colorScheme
    val ghost = LocalSemanticColors.current.info
    val update by rememberUpdatedState(change)
    Canvas(
        Modifier.size(side).clip(MaterialTheme.shapes.small).background(colors.surfaceContainerHigh)
            .semantics { contentDescription = "Плоскость оценок от −10 до +10. ${point?.caption.orEmpty()}" }
            .pointerInput(enabled) {
                if (!enabled) return@pointerInput
                awaitEachGesture {
                    val down = awaitFirstDown()
                    val inset = 9.dp.toPx()
                    fun select(position: Offset) {
                        fun coordinate(fraction: Float) = round((fraction.coerceIn(0f, 1f) * 20.0 - 10.0) * 100) / 100
                        val x = (position.x - inset) / (size.width - 2 * inset).coerceAtLeast(1f)
                        val y = (position.y - inset) / (size.height - 2 * inset).coerceAtLeast(1f)
                        update(Point(coordinate(x), coordinate(1f - y)))
                    }
                    down.consume()
                    select(down.position)
                    while (true) {
                        val drag = awaitPointerEvent().changes.firstOrNull { it.id == down.id } ?: break
                        if (drag.isConsumed) break
                        select(drag.position)
                        drag.consume()
                        if (!drag.pressed) {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            break
                        }
                    }
                }
            },
    ) {
        val margin = 9.dp.toPx()
        val w = size.width - 2 * margin
        val h = size.height - 2 * margin
        fun position(value: Point) = Offset(
            margin + (value.x.coerceIn(-10.0, 10.0).toFloat() + 10) * w / 20,
            margin + (10 - value.y.coerceIn(-10.0, 10.0).toFloat()) * h / 20,
        )
        for (i in 0..20) {
            val x = margin + w * i / 20
            val y = margin + h * i / 20
            val color = colors.onSurface.copy(alpha = when {
                i == 10 -> 0.62f
                i % 5 == 0 -> 0.32f
                else -> 0.12f
            })
            val width = if (i == 10) 1.2.dp.toPx() else 1f
            drawLine(color, Offset(x, margin), Offset(x, margin + h), width)
            drawLine(color, Offset(margin, y), Offset(margin + w, y), width)
        }
        prediction?.let {
            val at = position(it)
            drawCircle(ghost.copy(alpha = 0.22f), 7.dp.toPx(), at)
            drawCircle(ghost, 6.dp.toPx(), at, style = Stroke(2.dp.toPx()))
        }
        point?.let {
            val at = position(it)
            val color = colors.primary
            drawLine(color.copy(alpha = 0.6f), Offset(at.x, margin), Offset(at.x, margin + h), 1.5.dp.toPx())
            drawLine(color.copy(alpha = 0.6f), Offset(margin, at.y), Offset(margin + w, at.y), 1.5.dp.toPx())
            drawCircle(colors.surface, 7.dp.toPx(), at)
            drawCircle(color, 5.dp.toPx(), at)
        }
    }
}
