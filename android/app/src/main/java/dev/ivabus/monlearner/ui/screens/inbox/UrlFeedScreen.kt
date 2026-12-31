package dev.ivabus.monlearner.ui.screens.inbox

import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.ContentPaste
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalClipboardManager
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.ExplainResultDTO
import dev.ivabus.monlearner.core.model.ExplainTagDTO
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.StringOrNumberSerializer
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.RemoteImage
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.awaitClose
import kotlinx.coroutines.channels.trySendBlocking
import kotlinx.coroutines.flow.Flow
import kotlinx.coroutines.flow.callbackFlow
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.*
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.util.concurrent.TimeUnit

private enum class FeedDecision(val wire: String, val gallery: String, val tag: String) {
    ACCEPT("accept", "default", "import"),
    REJECT("reject", "streaming", "no_import"),
}

private val feedSorts = mapOf("source" to "Как на сайте", "import" to "По Import", "rank" to "По Rank")
private val feedFilters = mapOf(
    "all" to "Все прогнозы", "import" to "Рекомендовано", "uncertain" to "Сомнение",
    "no_import" to "Не рекомендовано",
)

@Serializable
private data class FeedPost(
    val id: String,
    @SerialName("source_id") val sourceId: String? = null,
    @SerialName("source_index") val sourceIndex: Int = Int.MAX_VALUE,
    @SerialName("can_import") val canImport: Boolean = true,
    val source: String? = null,
    @SerialName("source_url") val sourceUrl: String? = null,
    @SerialName("post_url") val postUrl: String? = null,
    @SerialName("preview_url") val previewUrl: String = "",
    val md5: String? = null,
    val width: Int? = null,
    val height: Int? = null,
    @SerialName("file_size") val fileSize: Int? = null,
    val rating: String? = null,
    val artist: String? = null,
    val tags: JsonElement? = null,
    @SerialName("already_in_gallery") val gallery: String? = null,
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("existing_image_id") val localId: String? = null,
    @SerialName("already_decided") val decision: String? = null,
    @SerialName("import_score") val score: Double? = null,
    @SerialName("import_std") val scoreStd: Double? = null,
    val rank: Double? = null,
    @SerialName("rank_std") val rankStd: Double? = null,
    val x: Double? = null,
    val y: Double? = null,
    val threshold: Double? = null,
    val band: List<Double>? = null,
    @SerialName("score_mode") val mode: String? = null,
    val recommendation: String? = null,
    val token: String? = null,
    @SerialName("import_token") val importToken: String? = null,
) {
    val uploadToken get() = token ?: importToken
    val canDecide get() = canImport && !uploadToken.isNullOrBlank()
    val eligible get() = canDecide && decision == null
    val category get() = when (recommendation) {
        "import" -> "recommended"
        "no_import" -> "rejected"
        else -> recommendation
    }
    val label get() = sourceId?.takeIf { it.isNotBlank() }?.let { "#$it" } ?: id
    val preview get() = previewUrl.ifBlank {
        uploadToken?.let { "/api/url-feed/preview?token=" + MonLearnerApiClient.encodeQueryComponent(it) }.orEmpty()
    }

    private fun explainTags(): List<ExplainTagDTO> {
        val listed = mutableListOf<ExplainTagDTO>()
        when (val input = tags) {
            is JsonArray -> for (tag in input) {
                val value = (tag as? JsonPrimitive)?.contentOrNull ?: continue
                listed.add(ExplainTagDTO(value.substringBefore(':', "general"), value.substringAfter(':')))
            }
            is JsonObject -> for ((category, group) in input) {
                val names = group as? JsonArray ?: continue
                for (entry in names) {
                    val name = (entry as? JsonPrimitive)?.contentOrNull ?: continue
                    listed.add(ExplainTagDTO(category, name))
                }
            }
            else -> Unit
        }
        if (!artist.isNullOrBlank() && listed.none { it.category == "artist" }) {
            listed.add(0, ExplainTagDTO("artist", artist))
        }
        return listed.distinct()
    }

    fun inspect(app: AppState, open: Boolean) {
        if (app.selectedSection != AppSection.URL_FEED || (app.sfw && rating != "general")) return
        val page = (sourceUrl ?: postUrl)?.let { MonLearnerApiClient.validatedServerUrl(it)?.toString() }
        val image = InspectedImage(
            md5 = md5.orEmpty(), imageId = localId ?: sourceId ?: id,
            gallery = if (localId != null) gallery.orEmpty() else "",
            previewUrl = preview, pageUrl = page, rating = rating,
            modelScore = score, modelRank = rank, sfwVerified = rating == "general",
        )
        val details = if (localId != null && !md5.isNullOrEmpty()) null else ExplainResultDTO(
            available = true, md5 = md5.orEmpty(), imageId = image.imageId, rating = rating,
            tags = explainTags(), width = width, height = height, fileSize = fileSize,
            page = page, threshold = threshold, importScore = score, importStd = scoreStd,
            recommendation = category, uncertaintyBand = band,
            rank = rank, rankStd = rankStd, x = x, y = y, hasXyRaw = x != null || y != null,
        )
        app.inspect(image, openPanel = open, feedDetails = details)
    }
}

@Serializable
private data class ScanRequest(
    val url: String,
    val cursor: String?,
    val limit: Int?,
    val pages: Int,
    val sfw: Boolean,
)

@Serializable
private data class ScanFrame(
    val type: String = "",
    val item: JsonObject? = null,
    val threshold: Double? = null,
    @SerialName("score_mode") val mode: String? = null,
    val message: String? = null,
    val scored: Int? = null,
    val total: Int? = null,
    @SerialName("total_found") val found: Int? = null,
    @SerialName("next_cursor") val nextCursor: String? = null,
    @SerialName("has_more") val hasMore: Boolean? = null,
    val error: String? = null,
)

@Serializable
private data class ImportRequest(val tokens: List<String>, val decision: String)

@Serializable
private data class ImportResponse(val results: List<ImportResult>)

@Serializable
private data class ImportResult(
    val token: String,
    val status: String,
    val decision: String? = null,
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val imageId: String? = null,
    val gallery: String? = null,
    val md5: String? = null,
    val error: String? = null,
) {
    fun confirmed(expected: FeedDecision) = (status == "imported" || status == "duplicate") &&
        (gallery == null || gallery == expected.gallery) && (decision == null || decision == expected.wire)
}

// The shared streamLines is GET-only. Use the same authenticated client for cancellable POST NDJSON.
private fun MonLearnerApiClient.scanFrames(body: ScanRequest): Flow<ScanFrame> = callbackFlow {
    val encoded = json.encodeToString(ScanRequest.serializer(), body)
    val request = Request.Builder().url(resolveUrl("/api/url-feed/scan"))
        .header("Accept", "application/x-ndjson")
        .post(encoded.toRequestBody("application/json; charset=utf-8".toMediaType()))
        .build()
    val call = httpClient.newBuilder().readTimeout(120, TimeUnit.SECONDS).callTimeout(0, TimeUnit.SECONDS)
        .build().newCall(request)
    call.enqueue(object : Callback {
        override fun onFailure(call: Call, e: IOException) {
            close(e)
        }

        override fun onResponse(call: Call, response: Response) {
            try {
                response.use {
                    val source = it.body?.source() ?: throw IOException("Сервер вернул пустой ответ")
                    if (!it.isSuccessful) {
                        val failure = try {
                            json.decodeFromString(ScanFrame.serializer(), source.readUtf8Line().orEmpty())
                        } catch (_: IllegalArgumentException) {
                            null
                        }
                        throw ApiException(it.code, failure?.error ?: failure?.message ?: "Ошибка сканирования (HTTP ${it.code})")
                    }
                    while (true) {
                        val line = source.readUtf8Line() ?: throw IOException("Сканирование прервано до завершения")
                        if (line.isBlank()) continue
                        val frame = json.decodeFromString(ScanFrame.serializer(), line)
                        if (frame.type == "error") throw IOException(frame.error ?: frame.message ?: "Ошибка сканирования")
                        if (trySendBlocking(frame).isFailure) return
                        if (frame.type == "done") {
                            close()
                            return
                        }
                    }
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                close(e)
            }
        }
    })
    awaitClose { call.cancel() }
}

private val sharedLinks = Regex("""https?://[^\s<>"«»]+""", RegexOption.IGNORE_CASE)

private fun inputUrls(text: String): List<String> = sharedLinks.findAll(text)
    .map { it.value.trimEnd('.', ',', ';') }
    .filter { MonLearnerApiClient.validatedServerUrl(it) != null }
    .distinct().toList()

private class FeedSession(private val app: AppState) {
    private val client = app.client
    private val nonce = app.sfwNonce
    private val sfw = app.sfw
    private val sessionValid get() = client === app.client && app.sfwNonce == nonce && app.sfw == sfw &&
        !app.isTogglingSfw
    val active get() = sessionValid && !app.sfwReconcilePending &&
        app.selectedSection == AppSection.URL_FEED && !app.showingMoreRoot
    var input by mutableStateOf("")
    var editing by mutableStateOf(true)
    var review by mutableStateOf(true)
    var sort by mutableStateOf("import")
    var filter by mutableStateOf("all")
    var hideDecided by mutableStateOf(true)
    var focusId by mutableStateOf<String?>(null)
    private var passed by mutableStateOf<Set<String>>(emptySet())
    private var autoAnchor: String? = null
    private var stopped by mutableStateOf(false)
    val posts = mutableStateListOf<FeedPost>()
    val failures = mutableStateMapOf<String, String>()
    var selected by mutableStateOf<Set<String>>(emptySet())
    var uploading by mutableStateOf<Set<String>>(emptySet())
    var scanning by mutableStateOf(false)
    var progress by mutableStateOf("")
    var error by mutableStateOf<String?>(null)
    var scanned by mutableStateOf("")
    var next by mutableStateOf<List<ScanRequest>>(emptyList())
    var generation by mutableIntStateOf(0)
    private var scanJob: Job? = null
    private val seen = mutableSetOf<String>()

    val visible by derivedStateOf {
        val matching = posts.filter {
            (!hideDecided || it.decision == null) && when (filter) {
                "import" -> it.category == "recommended"
                "no_import" -> it.category == "rejected"
                "uncertain" -> it.category == "uncertain"
                else -> true
            }
        }
        when (sort) {
            "import" -> matching.sortedByDescending { it.score }
            "rank" -> matching.sortedByDescending { it.rank }
            else -> matching
        }
    }
    val remaining by derivedStateOf { visible.filterNot { it.id in passed } }
    val current get() = remaining.firstOrNull { it.id == focusId } ?: remaining.firstOrNull()
    val busy get() = uploading.isNotEmpty()
    val canContinue get() = active && next.isNotEmpty() && input == scanned && !scanning && !busy
    val canAutoLoad get() = canContinue && error == null && !stopped

    fun resetPosition() {
        focusId = null
        passed = emptySet()
        autoAnchor = null
        generation++
    }

    private fun advance(post: FeedPost) {
        // A newly scored post can sort ahead of the focused card while scanning.
        val index = remaining.indexOfFirst { it.id == post.id }
        focusId = remaining.getOrNull(index + 1)?.id
        passed += post.id
    }

    fun autoLoad() {
        if (!canAutoLoad) return
        if (review) {
            // A filtered or re-sorted page may leave the same post on screen.
            val anchor = current?.id ?: scanned
            if (anchor == autoAnchor) return
            autoAnchor = anchor
        }
        scan(more = true)
    }

    fun stop() {
        stopped = true
        scanJob?.cancel()
        scanJob = null
        scanning = false
        progress = ""
    }

    fun scan(more: Boolean = false) {
        if (!active || busy || (more && !canContinue)) return
        val text = input
        val requests = if (more) next else inputUrls(text).map { url ->
            val hasLimit = MonLearnerApiClient.validatedServerUrl(url)?.queryParameter("limit") != null
            ScanRequest(url, null, if (hasLimit) null else 40, 1, sfw)
        }
        stop()
        if (requests.isEmpty()) {
            editing = true
            error = "Введите ссылку HTTP или HTTPS без логина и пароля."
            return
        }
        if (!more) {
            editing = false
            posts.clear()
            seen.clear()
            selected = emptySet()
            failures.clear()
            app.clearInspector()
            scanned = text
            resetPosition()
        }
        stopped = false
        next = requests
        error = null
        scanning = true
        progress = "Сканирование…"
        scanJob = app.backgroundScope.launch {
            val successors = mutableListOf<ScanRequest>()
            val errors = mutableListOf<String>()
            try {
                for ((index, request) in requests.withIndex()) {
                    if (!sessionValid) return@launch
                    val prefix = if (requests.size > 1) "${index + 1} из ${requests.size} · " else ""
                    progress = prefix + "Сканирование…"
                    val start = posts.size
                    var meta: ScanFrame? = null
                    try {
                        client.scanFrames(request).collect { frame ->
                            if (!isActive || !sessionValid) throw CancellationException("Сеанс сканирования завершён")
                            when (frame.type) {
                                "meta", "progress" -> {
                                    if (frame.type == "meta") meta = frame
                                    val total = frame.total ?: frame.found ?: meta?.found ?: 0
                                    progress = prefix + "Оценено ${frame.scored ?: 0} из $total"
                                }
                                "warning" -> if (active) frame.message?.let { app.showToast(it, isError = true) }
                                "item" -> {
                                    val raw = frame.item ?: return@collect
                                    check("already_decided" in raw || "token" in raw) {
                                        "Обновите сервер для разбора по URL"
                                    }
                                    val post = client.json.decodeFromJsonElement(FeedPost.serializer(), raw)
                                    if ((sfw && post.rating != "general") || !seen.add(post.id)) return@collect
                                    // Cache hits arrive first. Each page restarts its own source indices.
                                    val position = (start until posts.size).firstOrNull {
                                        posts[it].sourceIndex > post.sourceIndex
                                    } ?: posts.size
                                    posts.add(position, post.copy(
                                        threshold = post.threshold ?: meta?.threshold,
                                        mode = post.mode ?: meta?.mode,
                                    ))
                                }
                                "done" -> {
                                    frame.nextCursor?.takeIf {
                                        frame.hasMore != false && it.isNotEmpty() && it != request.cursor
                                    }?.let { successors.add(request.copy(cursor = it)) }
                                    // A manual stop must retain completed cursors and unfinished sources.
                                    next = successors + requests.drop(index + 1)
                                }
                            }
                        }
                    } catch (e: Exception) {
                        if (e is CancellationException) throw e
                        if (app.handleUnauthorizedIfCurrent(client, e)) return@launch
                        errors.add(prefix + (e.message ?: "Не удалось получить публикации"))
                        successors.add(request)
                        next = successors + requests.drop(index + 1)
                    }
                }
                error = errors.firstOrNull()
            } finally {
                if (isActive) {
                    scanning = false
                    progress = ""
                }
            }
        }
    }

    fun importSelected() {
        upload(visible.filter { it.eligible && it.id in selected }, FeedDecision.ACCEPT)
    }

    fun decide(post: FeedPost, decision: FeedDecision?) {
        if (!active || busy || (review && current != post) || post !in visible) return
        if (decision == null) {
            advance(post)
        } else if (post.canDecide) {
            // Only a deliberate single-card action may revise an earlier decision.
            upload(listOf(post), decision)
        }
    }

    private fun upload(targets: List<FeedPost>, decision: FeedDecision) {
        if (!active || busy || targets.isEmpty() || (sfw && targets.any { it.rating != "general" })) return
        val reviewing = review
        uploading = targets.mapTo(mutableSetOf()) { it.id }
        targets.forEach { failures.remove(it.id) }
        app.backgroundScope.launch {
            var confirmed = 0
            try {
                // A batch can succeed partially. Match each result by token, never by position.
                for (batch in targets.chunked(50)) {
                    if (!sessionValid) break
                    val response = try {
                        client.post<ImportResponse, ImportRequest>(
                            "/api/url-feed/import",
                            ImportRequest(batch.mapNotNull { it.uploadToken }, decision.wire), timeoutSeconds = 240L,
                        )
                    } catch (e: Exception) {
                        if (e is CancellationException) throw e
                        if (app.handleUnauthorizedIfCurrent(client, e)) return@launch
                        batch.forEach { failures[it.id] = e.message ?: "Не удалось сохранить решение" }
                        break
                    }
                    if (!sessionValid) return@launch
                    val results = response.results.associateBy { it.token }
                    for (post in batch) {
                        val result = post.uploadToken?.let { results[it] }
                        if (result == null || !result.confirmed(decision)) {
                            failures[post.id] = result?.error ?: "Сервер не подтвердил решение"
                            continue
                        }
                        val resolvedMd5 = result.md5 ?: post.md5
                        val updated = post.copy(
                            gallery = decision.gallery, md5 = resolvedMd5, decision = decision.tag,
                            localId = result.imageId ?: post.localId?.takeIf { post.gallery == decision.gallery },
                        )
                        val index = posts.indexOfFirst { it.id == post.id }
                        if (reviewing) advance(post)
                        if (index >= 0) posts[index] = updated
                        // Propagate decision to any duplicate posts sharing the same MD5 so bulk select never overrides it.
                        if (!resolvedMd5.isNullOrBlank()) {
                            for (i in posts.indices) {
                                val sibling = posts[i]
                                if (sibling.id != post.id && sibling.md5 == resolvedMd5) {
                                    posts[i] = sibling.copy(
                                        gallery = decision.gallery,
                                        decision = decision.tag,
                                        localId = result.imageId ?: sibling.localId,
                                    )
                                    selected -= sibling.id
                                }
                            }
                        }
                        if (!reviewing && active && app.inspectedImage?.previewUrl == post.preview) {
                            updated.inspect(app, open = false)
                        }
                        selected -= post.id
                        confirmed++
                    }
                    uploading -= batch.map { it.id }.toSet()
                }
                val failed = targets.size - confirmed
                if (active && (!reviewing || failed > 0)) {
                    app.showToast(
                        if (failed == 0) "Импортировано · $confirmed" else "Сохранено · $confirmed, осталось · $failed",
                        isError = failed > 0,
                    )
                }
            } finally {
                uploading = emptySet()
            }
        }
    }
}

@Composable
fun UrlFeedScreen(appState: AppState) {
    if (appState.isTogglingSfw || appState.sfwReconcilePending) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) { CircularProgressIndicator() }
        return
    }
    key(appState.client, appState.sfwNonce, appState.sfw) {
        val feed = remember { appState.getOrPutSfwSession("url_feed.session") { FeedSession(appState) } }
        val shared = appState.pendingUrlFeedInput
        val busy = feed.busy
        val focus = LocalFocusManager.current
        LaunchedEffect(shared, feed.active, busy) {
            if (shared != null && feed.active && !busy) {
                val urls = inputUrls(shared)
                feed.input = if (urls.isEmpty()) shared else urls.joinToString("\n")
                appState.pendingUrlFeedInput = null
                focus.clearFocus()
                feed.scan()
            }
        }
        FeedResults(appState, feed)
    }
}

@Composable
private fun FeedResults(app: AppState, feed: FeedSession) {
    val haptic = LocalHapticFeedback.current
    val grid = rememberLazyGridState()
    val busy = feed.busy
    val visible = feed.visible
    val eligible = visible.filter { it.eligible }
    val selected = eligible.filter { it.id in feed.selected }
    val current = if (feed.review) feed.current else null
    LaunchedEffect(feed.active, feed.review, current) {
        if (feed.active && feed.review && current == feed.current) {
            feed.focusId = current?.id
            if (current == null) app.clearInspector() else current.inspect(app, open = false)
        }
    }
    LaunchedEffect(feed.generation, feed.review) { grid.scrollToItem(0) }
    LaunchedEffect(feed, grid) {
        snapshotFlow {
            feed.canAutoLoad && if (feed.review) {
                feed.remaining.size <= 6
            } else {
                val info = grid.layoutInfo
                grid.isScrollInProgress && feed.visible.isNotEmpty() &&
                    (info.visibleItemsInfo.lastOrNull()?.index ?: -1) >= info.totalItemsCount - 3
            }
        }.collect { nearEnd -> if (nearEnd) feed.autoLoad() }
    }
    Column(Modifier.fillMaxSize().imePadding()) {
        BoxWithConstraints(Modifier.weight(1f).fillMaxWidth()) {
            val stageHeight = (maxHeight - 260.dp).coerceAtLeast(220.dp)
            LazyVerticalGrid(
                columns = GridCells.Adaptive(310.dp),
                state = grid,
                modifier = Modifier.fillMaxSize(),
                horizontalArrangement = Arrangement.spacedBy(12.dp),
                verticalArrangement = Arrangement.spacedBy(12.dp),
                contentPadding = PaddingValues(12.dp),
            ) {
                item(span = { GridItemSpan(maxLineSpan) }) {
                    FeedHeader(app, feed)
                }
                if (feed.review) {
                    if (current != null) item(span = { GridItemSpan(maxLineSpan) }) {
                        key(current.preview, current.id) {
                            FeedReview(app, feed, current, stageHeight)
                        }
                    }
                } else items(visible, key = { it.id }) { post ->
                    FeedCard(
                        app = app, post = post, selected = post.id in feed.selected, busy = busy,
                        uploading = post.id in feed.uploading, error = feed.failures[post.id],
                        onSelect = { checked ->
                            feed.selected = if (checked) feed.selected + post.id else feed.selected - post.id
                        },
                        onUpload = { feed.decide(post, FeedDecision.ACCEPT) },
                    )
                }
                if (feed.canContinue) {
                    item(span = { GridItemSpan(maxLineSpan) }) {
                        LoadMoreButton(feed)
                    }
                }
            }
        }
        if (feed.scanning) {
            LinearProgressIndicator(Modifier.fillMaxWidth())
            Row(Modifier.padding(start = 16.dp, end = 6.dp), verticalAlignment = Alignment.CenterVertically) {
                Text(feed.progress, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
                IconButton(onClick = feed::stop) { Icon(Icons.Rounded.Close, "Остановить сканирование") }
            }
        }
        if (!feed.review && (eligible.isNotEmpty() || busy)) {
            Surface(tonalElevation = 3.dp) {
                Row(
                    Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Checkbox(
                        checked = eligible.isNotEmpty() && selected.size == eligible.size,
                        onCheckedChange = { all ->
                            val ids = eligible.mapTo(mutableSetOf()) { it.id }
                            feed.selected = if (all) feed.selected + ids else feed.selected - ids
                        },
                        enabled = !busy,
                        modifier = Modifier.semantics { contentDescription = "Выбрать все доступные публикации" },
                    )
                    Text("Все", style = MaterialTheme.typography.labelLarge)
                    Spacer(Modifier.weight(1f))
                    Button(
                        onClick = {
                            haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                            feed.importSelected()
                        },
                        enabled = !busy && selected.isNotEmpty(),
                    ) {
                        if (busy) {
                            CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
                            Spacer(Modifier.width(6.dp))
                            Text("Импорт · ${feed.uploading.size}")
                        } else {
                            Text(if (selected.isEmpty()) "Импортировать" else "Импортировать · ${selected.size}")
                        }
                    }
                }
            }
        }
    }
}

@Suppress("DEPRECATION")
@Composable
private fun FeedHeader(app: AppState, feed: FeedSession) {
    val clipboard = LocalClipboardManager.current
    val focus = LocalFocusManager.current
    val busy = feed.busy
    val visible = feed.visible
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        if (feed.editing) OutlinedTextField(
            value = feed.input,
            onValueChange = { feed.input = it },
            modifier = Modifier.fillMaxWidth(),
            minLines = 2, maxLines = 5, readOnly = feed.scanning || busy,
            label = { Text("Ссылки на публикации или галереи") },
            placeholder = { Text("По одной ссылке в строке") },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Uri),
            trailingIcon = {
                IconButton(enabled = !feed.scanning && !busy, onClick = {
                    val pasted = clipboard.getText()?.text?.trim().orEmpty()
                    if (pasted.isNotEmpty()) feed.input = pasted
                    else app.showToast("В буфере обмена нет текста", isError = true)
                }) { Icon(Icons.Rounded.ContentPaste, "Вставить из буфера обмена") }
            },
        )
        Row(
            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            if (feed.editing) {
                Button(
                    enabled = feed.input.isNotBlank() && !busy && !feed.scanning,
                    onClick = {
                        focus.clearFocus()
                        feed.scan()
                    },
                ) {
                    Icon(Icons.Rounded.Link, null, Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Сканировать")
                }
                if (feed.scanned.isNotBlank()) {
                    IconButton(onClick = {
                        focus.clearFocus()
                        feed.input = feed.scanned
                        feed.editing = false
                    }) { Icon(Icons.Rounded.Close, "Вернуться к текущей ленте") }
                }
            } else {
                IconButton(onClick = { feed.editing = true }) {
                    Icon(Icons.Rounded.Link, "Изменить ссылки")
                }
            }
            FilterChip(selected = feed.review, enabled = !busy, onClick = { feed.review = true },
                label = { Text("Разбор") })
            FilterChip(selected = !feed.review, enabled = !busy, onClick = { feed.review = false },
                label = { Text("Сетка") })
            if (feed.canContinue) LoadMoreButton(feed)
            if (feed.posts.isNotEmpty()) {
                val count = if (feed.review) feed.remaining.size else visible.size
                Text("$count из ${feed.posts.size}", style = MaterialTheme.typography.labelLarge)
            }
        }
        Row(
            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            FeedSelector(feedSorts, feed.sort, !busy) { feed.sort = it; feed.resetPosition() }
            FeedSelector(feedFilters, feed.filter, !busy) { feed.filter = it; feed.resetPosition() }
            FilterChip(
                selected = feed.hideDecided, enabled = !busy,
                onClick = { feed.hideDecided = !feed.hideDecided; feed.resetPosition() },
                label = { Text("Скрыть разобранные") },
            )
        }
        feed.error?.let { message ->
            Text(message, color = MaterialTheme.colorScheme.error, style = MaterialTheme.typography.bodyMedium)
        }
        if (feed.scanned.isNotBlank() && !feed.scanning && feed.posts.isEmpty() && feed.error == null) {
            Text(if (app.sfw) "Нет публикаций с рейтингом general" else "Публикаций не найдено")
        } else if (feed.posts.isNotEmpty() && visible.isEmpty()) {
            Text("Нет публикаций с такими фильтрами")
        } else if (feed.review && feed.current == null && visible.isNotEmpty()) {
            TextButton(onClick = feed::resetPosition) { Text("Просмотреть пропущенные") }
        }
    }
}

@Composable
private fun LoadMoreButton(feed: FeedSession) {
    TextButton(onClick = { feed.scan(more = true) }) {
        Text(if (feed.error == null) "Загрузить ещё" else "Повторить загрузку")
    }
}

@Composable
private fun FeedSelector(options: Map<String, String>, value: String, enabled: Boolean, change: (String) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        AssistChip(onClick = { expanded = true }, enabled = enabled, label = { Text(options.getValue(value)) })
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            options.forEach { (id, label) ->
                DropdownMenuItem(
                    text = { Text(label) },
                    leadingIcon = { RadioButton(selected = value == id, onClick = null) },
                    onClick = { expanded = false; change(id) },
                )
            }
        }
    }
}

@Composable
private fun FeedReview(app: AppState, feed: FeedSession, post: FeedPost, stageHeight: Dp) {
    val context = LocalContext.current
    val loader = app.imageLoader
    var ready by remember(loader) { mutableStateOf(false) }
    var failed by remember(loader) { mutableStateOf(false) }
    val enabled = feed.active && !feed.busy && ready && post.canDecide
    val haptic = LocalHapticFeedback.current
    fun decide(action: FeedDecision?) {
        if (action != null && !enabled) return
        haptic.performHapticFeedback(if (action == null) HapticFeedbackType.TextHandleMove else HapticFeedbackType.LongPress)
        feed.decide(post, action)
    }
    Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
        Box(Modifier.fillMaxWidth().height(stageHeight), contentAlignment = Alignment.Center) {
            if (loader == null || post.preview.isBlank() || failed) {
                TextButton(onClick = { failed = false }, enabled = failed) { Text("Не удалось открыть превью · Повторить") }
            } else {
                InboxSwipeStage(
                    enabled = enabled,
                    onInspect = { post.inspect(app, open = true) },
                    onDecision = { decide(if (it == "import") FeedDecision.ACCEPT else FeedDecision.REJECT) },
                ) {
                    val model = remember {
                        val url = app.client.resolveUrlString(post.preview)
                        ImageRequest.Builder(context).data(url).size(1600, 1600)
                            .memoryCacheKey("$url#1600#${app.sfwNonce}").diskCacheKey("$url#${app.sfwNonce}").build()
                    }
                    AsyncImage(
                        model = model, imageLoader = loader, contentDescription = "Публикация ${post.label}",
                        modifier = Modifier.fillMaxSize(), onSuccess = { ready = true },
                        onError = { ready = false; failed = true },
                    )
                    if (!ready || feed.busy) CircularProgressIndicator()
                }
            }
        }
        Row(
            Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
            horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically,
        ) {
            Text(listOfNotNull(post.artist, post.label).joinToString(" · "), style = MaterialTheme.typography.labelMedium)
            FeedMetrics(post)
        }
        feed.failures[post.id]?.let { Text(it, color = MaterialTheme.colorScheme.error) }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            val padding = PaddingValues(horizontal = 2.dp, vertical = 10.dp)
            Button(
                enabled = enabled, onClick = { decide(FeedDecision.REJECT) },
                modifier = Modifier.weight(1f), contentPadding = padding,
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.error, contentColor = MaterialTheme.colorScheme.onError,
                ),
            ) { Text("Отклонить", style = MaterialTheme.typography.labelMedium) }
            OutlinedButton(
                enabled = !feed.busy, onClick = { decide(null) },
                modifier = Modifier.weight(1.1f), contentPadding = padding,
            ) { Text("Пропустить", style = MaterialTheme.typography.labelMedium) }
            Button(
                enabled = enabled, onClick = { decide(FeedDecision.ACCEPT) },
                modifier = Modifier.weight(1f), contentPadding = padding,
            ) { Text("Принять", style = MaterialTheme.typography.labelMedium) }
        }
    }
}

@Composable
private fun FeedMetrics(post: FeedPost) {
    post.gallery?.let { gallery ->
        val label = post.localId?.let { "В $gallery #$it" } ?: "В $gallery"
        MetricPill(label, tint = LocalSemanticColors.current.info, monospaced = false)
    }
    when (post.decision) {
        "import" -> MetricPill("Импортировано", tint = LocalSemanticColors.current.positive, monospaced = false)
        "no_import" -> MetricPill("Ранее отклонено", tint = LocalSemanticColors.current.negative, monospaced = false)
    }
    if (!post.canImport) MetricPill("Нет оригинала", tint = LocalSemanticColors.current.warning, monospaced = false)
    InboxMetrics(
        post.rating ?: "Без рейтинга", post.category, post.score, post.rank,
        post.x, post.y, post.mode, post.threshold,
    )
}

@Composable
private fun FeedCard(
    app: AppState,
    post: FeedPost,
    selected: Boolean,
    busy: Boolean,
    uploading: Boolean,
    error: String?,
    onSelect: (Boolean) -> Unit,
    onUpload: () -> Unit,
) {
    Card(
        onClick = { post.inspect(app, open = true) },
        modifier = Modifier.fillMaxWidth(),
        colors = CardDefaults.cardColors(
            containerColor = if (selected) MaterialTheme.colorScheme.secondaryContainer
            else MaterialTheme.colorScheme.surfaceContainer,
        ),
    ) {
        RemoteImage(
            appState = app, path = post.preview, contentDescription = "Публикация ${post.label}",
            modifier = Modifier.fillMaxWidth().height(220.dp), maxPixelSize = 960,
        )
        Column(
            modifier = Modifier.padding(horizontal = 12.dp).padding(bottom = 10.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text(
                        post.artist?.takeIf { it.isNotBlank() } ?: post.label,
                        style = MaterialTheme.typography.titleSmall, maxLines = 1, overflow = TextOverflow.Ellipsis,
                    )
                    val source = listOfNotNull(post.source, post.label.takeIf { !post.artist.isNullOrBlank() })
                    if (source.isNotEmpty()) Text(
                        source.joinToString(" · "),
                        style = MaterialTheme.typography.bodySmall, maxLines = 1, overflow = TextOverflow.Ellipsis,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
                Checkbox(
                    checked = selected, onCheckedChange = onSelect, enabled = !busy && post.eligible,
                    modifier = Modifier.semantics { contentDescription = "Выбрать ${post.label}" },
                )
            }
            FlowRow(
                horizontalArrangement = Arrangement.spacedBy(5.dp),
                verticalArrangement = Arrangement.spacedBy(5.dp),
            ) {
                FeedMetrics(post)
            }
            if (error != null) {
                Text(error, style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.error)
            }
            if (post.canDecide && post.decision != "import") {
                OutlinedButton(onClick = onUpload, enabled = !busy, modifier = Modifier.fillMaxWidth()) {
                    if (uploading) {
                        CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
                        Spacer(Modifier.width(8.dp))
                    }
                    Text(when {
                        uploading -> "Импортирую…"
                        error != null -> "Повторить импорт"
                        post.decision == "no_import" -> "Импортировать ранее отклонённое"
                        else -> "Импортировать"
                    })
                }
            }
        }
    }
}
