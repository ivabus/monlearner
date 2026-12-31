package dev.ivabus.monlearner.ui.screens.inbox

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.ScrollState
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ArrowDownward
import androidx.compose.material.icons.rounded.ArrowUpward
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.MoreVert
import androidx.compose.material.icons.rounded.PendingActions
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.SportsEsports
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.input.pointer.util.VelocityTracker
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import coil3.compose.AsyncImage
import coil3.request.ImageRequest
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.ExplainTagDTO
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.StringOrNumberSerializer
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.EmptyStateView
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.ScoreScaleMode
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import dev.ivabus.monlearner.ui.theme.ScoreColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import java.time.Instant
import java.time.format.DateTimeFormatterBuilder
import java.util.UUID
import kotlin.math.abs

private const val REVIEW = "/api/import-review"
private const val FILTER_KEY = "monlearner.importReview.filters"
private val categories = mapOf(
    "all" to "Все", "recommended" to "Рекомендовано", "uncertain" to "Сомнение", "rejected" to "Отклонено",
)
private val sortOptions = listOf(
    "recommendation" to "По Import",
    "rank" to "По Rank",
    "id" to "Новые",
    "filesize" to "По размеру файла",
    "random" to "Случайно",
)
private val ratingOptions = mapOf(
    "all" to "Все рейтинги", "general" to "General", "sensitive" to "Sensitive",
    "questionable" to "Questionable", "explicit" to "Explicit", "unrated" to "Без рейтинга",
)
private val activityTime = DateTimeFormatterBuilder().appendInstant(3).toFormatter()

@Serializable
private data class ReviewFilters(
    val sort: String = "recommendation",
    val order: String = "desc",
    val category: String = "all",
    // Older preferences only stored a generalOnly switch.
    val generalOnly: Boolean = true,
    val rating: String = if (generalOnly) "general" else "all",
    val training: Boolean = false,
)

@Serializable
private data class ReviewPage(val cards: List<ReviewCard>, val before: String? = null)

@Serializable
private data class Point(val x: Double? = null, val y: Double? = null)

@Serializable
private data class ReviewCard(
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val imageId: String,
    val md5: String,
    val gallery: String,
    val sha256: String,
    val phash: String? = null,
    @SerialName("training_sample") val training: Boolean = false,
    val page: String? = null,
    val tags: List<ExplainTagDTO> = emptyList(),
    val point: Point? = null,
    val recommendation: String? = null,
    @SerialName("import_score") val score: Double? = null,
    @SerialName("import_score_mode") val mode: String? = null,
    val rank: Double? = null,
    val threshold: Double? = null,
) {
    val key get() = "$imageId/$md5"
    val image get() = "$REVIEW/image/$key?gallery=$gallery"
    val rating get() = tags.firstOrNull { it.category == "rating" }?.name
    val general get() = rating == "general" && tags.none { it.category == "rating" && it.name != "general" }

    fun inspection(prediction: Prediction?) = InspectedImage(
        md5 = md5, imageId = imageId, gallery = gallery, pageUrl = page,
        previewUrl = "$REVIEW/thumbnail/$key?gallery=$gallery",
        originalUrl = "/api/similar/original/$key?gallery=$gallery",
        rating = rating, sfwVerified = general,
        modelScore = prediction?.value ?: score, modelRank = prediction?.rank ?: rank,
    )
}

@Serializable
private data class Prediction(
    val category: String,
    val score: Double? = null,
    val probability: Double? = null,
    val mode: String? = null,
    val rank: Double? = null,
    val threshold: Double? = null,
) {
    val value get() = score ?: probability
}

// The server compares all seven flags, including false values, before writing.
@Serializable
private data class ExpectedReview(
    val training: Boolean,
    val importing: Boolean,
    val rejecting: Boolean,
    val inbox: Boolean,
    @SerialName("default_exists") val defaultExists: Boolean,
    @SerialName("default_importing") val defaultImporting: Boolean,
    @SerialName("default_rejecting") val defaultRejecting: Boolean,
) {
    fun permits(card: ReviewCard) = (inbox || card.training) &&
        !importing && !rejecting && !defaultImporting && !defaultRejecting
}

@Serializable
private data class QueuedDecision(
    val id: String,
    @SerialName("image_id") val imageId: String,
    val md5: String,
    val decision: String,
    val expected: ExpectedReview,
    @SerialName("training_sample") val training: Boolean,
    val recommendation: String?,
    @SerialName("visit_id") val visitId: String,
)

@Serializable
private data class LabelDecision(
    val gallery: String,
    val decision: String,
    val expected: ExpectedReview,
    @SerialName("training_sample") val training: Boolean,
)

@Serializable
private data class LabelResult(val decision: String, val warning: String? = null)

@Serializable
private data class DeleteBody(val gallery: String, val sha256: String)

@Serializable
private data class DeleteResult(
    val deleted: Boolean,
    @SerialName("kept_changed_files") val keptChangedFiles: Boolean = false,
)

@Serializable
private data class ArenaEntry(
    val md5: String,
    @SerialName("image_id") val imageId: String,
    val gallery: String,
    val sha256: String,
    val phash: String?,
    val rating: String,
    val source: String,
)

@Serializable
private data class IngestResult(val added: Int)

@Serializable
private data class Receipt(val id: String)

@Serializable
private data class ReviewOperation(
    val id: String,
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val imageId: String,
    val md5: String,
    val decision: String,
    val status: String,
    val error: String? = null,
    val conflict: Boolean = false,
    @SerialName("saved_decision") val savedDecision: String? = null,
    val retryable: Boolean = false,
)

private fun decisionTitle(value: String) = when (value) {
    "import" -> "Принять"
    "reject" -> "Отклонить"
    "import_train" -> "Импорт + обучение"
    "reject_train" -> "Отклонить + обучение"
    else -> value
}

private data class PendingReview(
    val card: ReviewCard,
    val nonce: Int?,
    val filters: ReviewFilters,
    val prediction: Prediction?,
    val decision: String,
    val queued: QueuedDecision?,
)

// Keep writes and unacknowledged UUIDs alive independently of a tab's page loader.
private class ReviewOperations {
    var rows by mutableStateOf<List<ReviewOperation>>(emptyList())
    var pollVersion by mutableIntStateOf(0)
    var retrying by mutableStateOf<String?>(null)
    var saving by mutableStateOf(false)
    val failed = mutableStateMapOf<String, PendingReview>()
}

private class ReviewSession(
    val app: AppState,
    val filters: ReviewFilters,
    private val scope: CoroutineScope,
) {
    val client = app.client
    val nonce = app.sfwNonce
    private val sfw = app.sfw
    private val rating = if (sfw || filters.rating !in ratingOptions) "general" else filters.rating
    private val ops = app.getOrPutClientSession("import_review.ops") { ReviewOperations() }
    private val visitId = UUID.randomUUID().toString()
    private var sequence = 0
    val active get() = app.selectedSection == AppSection.IMPORT_REVIEW && !app.showingMoreRoot && !app.sfwReconcilePending &&
        !app.isTogglingSfw && client === app.client && app.sfwNonce == nonce && app.sfw == sfw

    val cards = mutableStateListOf<ReviewCard>()
    private val seen = mutableSetOf<String>()
    private val predictions = mutableStateMapOf<String, Prediction>()
    private val restored get() = ops.failed.values.firstOrNull {
        it.nonce == nonce && it.filters == filters && (!sfw || it.card.general)
    }
    val current get() = restored?.card ?: cards.firstOrNull()
    val pending get() = current?.let { card ->
        ops.failed[card.md5]?.takeIf { it.card.key == card.key && it.card.gallery == card.gallery }
    }
    val prediction get() = restored?.prediction ?: current?.let { predictions[it.md5] }
    var cursor by mutableStateOf<String?>(null)
    var ended by mutableStateOf(false)
    var pageError by mutableStateOf<String?>(null)
    val operations get() = ops.rows
    val pollVersion get() = ops.pollVersion
    fun refreshOperations() { ops.pollVersion++ }
    var operationsError by mutableStateOf<String?>(null)
    var checked by mutableStateOf(false)
    val retrying get() = ops.retrying
    val saving get() = ops.saving
    var inArena by mutableStateOf<Set<String>>(emptySet())

    fun refreshPage() {
        // Re-fetch a failed card on explicit refresh, retaining its UUID if it appears again.
        restored?.let { ops.failed[it.card.md5] = it.copy(nonce = null) }
    }

    fun remove(card: ReviewCard) {
        cards.removeAll { it.md5 == card.md5 }
        predictions.remove(card.md5)
        ops.failed.remove(card.md5)
    }

    fun activity(
        event: String, card: ReviewCard? = null, action: String? = null, reason: String? = null,
        operationId: String? = null, recommendation: String? = prediction?.category ?: card?.recommendation,
    ) {
        if (client !== app.client) return
        val body = buildJsonObject {
            put("visit_id", visitId)
            put("sequence", ++sequence)
            put("client_at", activityTime.format(Instant.now()))
            put("event", event)
            put("details", buildJsonObject {
                if (card != null) {
                    put("image_id", card.imageId)
                    put("md5", card.md5)
                    put("gallery", card.gallery)
                    recommendation?.let { put("recommendation", it) }
                } else {
                    put("rating", rating)
                    put("recommendation_filter", filters.category)
                }
                action?.let { put("action", it) }
                reason?.let { put("reason", it) }
                operationId?.let { put("operation_id", it) }
            })
        }
        app.backgroundScope.launch {
            runCatching { client.postUnit("$REVIEW/activity", body, timeoutSeconds = 10L) }
                .onFailure {
                    if (it is CancellationException) throw it
                    app.handleUnauthorizedIfCurrent(client, it)
                }
        }
    }

    suspend fun loadPage() {
        // The server fixes the limit at eight. Empty filtered pages can still have a successor.
        val requestedSort = if (filters.sort == "rank" && app.config?.hasRank == false) {
            "recommendation"
        } else {
            filters.sort
        }
        val effectiveSort = if (requestedSort in setOf("id", "filesize", "recommendation", "rank", "random")) {
            requestedSort
        } else {
            "recommendation"
        }
        val query = buildList {
            add("rating" to rating)
            add("recommendation" to filters.category)
            add("sort" to effectiveSort)
            if (effectiveSort != "random") {
                add("order" to if (filters.order == "asc") "asc" else "desc")
            }
            if (filters.training) add("train_import_only" to "1")
            cursor?.let { add("before" to it) }
        }
        try {
            val result = client.get<ReviewPage>(REVIEW, query)
            val batch = result.cards.filter {
                (!sfw || it.general) && seen.add(it.md5)
            }
            ended = result.before == null || result.before == cursor
            cursor = result.before
            cards.addAll(batch)
            if (batch.isNotEmpty() && effectiveSort != "recommendation" && effectiveSort != "rank") {
                scope.launch { loadPredictions(batch) }
            }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            app.handleUnauthorizedIfCurrent(client, e)
            pageError = e.message ?: "Не удалось загрузить ленту"
        }
    }

    private suspend fun loadPredictions(batch: List<ReviewCard>) {
        for ((gallery, group) in batch.groupBy { it.gallery }) {
            val query = group.map { "id" to it.imageId } + listOf("gallery" to gallery, "details" to "1")
            try {
                val result = client.get<Map<String, Prediction>>("$REVIEW/recommendations", query)
                for (card in group) {
                    if (card in cards) result[card.imageId]?.let { predictions[card.md5] = it }
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                if (app.handleUnauthorizedIfCurrent(client, e)) return
                // Missing predictions must not prevent manual review.
                if (active && group.any { it == current }) {
                    app.showToast("Оценки недоступны", isError = true)
                }
            }
        }
    }

    suspend fun poll() {
        while (true) {
            try {
                val rows = client.get<List<ReviewOperation>>("$REVIEW/operations")
                if (saving || client !== app.client) return
                ops.rows = rows.filter { it.status == "failed" || it.status == "pending" }
                val blocked = rows.filter { !it.conflict || it.savedDecision != null }.mapTo(mutableSetOf()) { it.md5 }
                seen.addAll(blocked)
                blocked.forEach { ops.failed.remove(it) }
                cards.filter { it.md5 in blocked }.forEach(::remove)
                checked = true
                operationsError = null
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                checked = false
                if (app.handleUnauthorizedIfCurrent(client, e)) return
                operationsError = e.message ?: "Не удалось проверить очередь"
            }
            delay(2_000)
        }
    }

    fun retry(op: ReviewOperation) {
        if (!active || !checked || retrying != null || op.conflict || !op.retryable || op.status != "failed") return
        ops.retrying = op.id
        app.backgroundScope.launch {
            try {
                val receipt = client.postEmpty<Receipt>("$REVIEW/operations/${op.id}/retry")
                check(receipt.id == op.id) { "Сервер не подтвердил повтор операции" }
                refreshOperations()
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                if (!app.handleUnauthorizedIfCurrent(client, e) && active) {
                    app.showToast(e.message ?: "Не удалось повторить", isError = true)
                }
            } finally {
                ops.retrying = null
            }
        }
    }

    fun submit(card: ReviewCard, expected: ExpectedReview, decision: String) {
        if (!active || !checked || saving || current != card || !expected.permits(card)) return
        val prior = pending
        if (prior != null && prior.decision != decision) return
        // The queue worker only operates on streaming. Label default samples in place.
        val queued = if (card.gallery == "default") null else prior?.queued ?: QueuedDecision(
            UUID.randomUUID().toString(), card.imageId, card.md5, decision, expected, card.training,
            prediction?.category ?: card.recommendation, visitId,
        )
        val oldScore = prediction
        activity(if (prior == null) "decision_selected" else "decision_retry_requested", card, decision,
            operationId = queued?.id)
        activity("decision_confirmed", card, decision, operationId = queued?.id)
        ops.saving = true
        seen.add(card.md5)
        remove(card)
        app.backgroundScope.launch {
            try {
                if (queued != null) {
                    val receipt: Receipt = client.post("$REVIEW/operations", queued)
                    check(receipt.id == queued.id) { "Сервер не подтвердил решение" }
                } else {
                    val result: LabelResult = client.post(
                        "$REVIEW/decision/${card.key}",
                        LabelDecision(card.gallery, decision, expected, card.training),
                    )
                    check(result.decision == decision) { "Сервер не подтвердил решение" }
                    if (active) result.warning?.let { app.showToast(it, isError = true) }
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                // A lost receipt may mean the server already accepted this exact UUID.
                checked = false
                ops.failed[card.md5] = PendingReview(card, nonce, filters, oldScore, decision, queued)
                activity("decision_submission_failed", card, decision, operationId = queued?.id,
                    recommendation = oldScore?.category ?: card.recommendation)
                if (!app.handleUnauthorizedIfCurrent(client, e) && active) {
                    app.showToast(e.message ?: "Не удалось сохранить решение", isError = true)
                }
            } finally {
                ops.saving = false
                refreshOperations()
            }
        }
    }

    fun secondaryAction(card: ReviewCard, delete: Boolean) {
        if (!active || !checked || saving || current != card || pending != null) return
        ops.saving = true
        app.backgroundScope.launch {
            try {
                if (delete) {
                    check(card.gallery == "streaming")
                    val result: DeleteResult = client.post(
                        "$REVIEW/delete/${card.key}", DeleteBody(card.gallery, card.sha256),
                    )
                    check(result.deleted) { "Сервер не подтвердил удаление" }
                    remove(card)
                    if (active && result.keptChangedFiles) {
                        app.showToast("Запись удалена. Изменённые файлы оставлены на диске.", isError = true)
                    }
                } else {
                    val entry = ArenaEntry(
                        card.md5, card.imageId, card.gallery, card.sha256, card.phash, card.rating ?: "unknown", "inbox",
                    )
                    val result: IngestResult = client.post("/api/arena/ingest", mapOf("items" to listOf(entry)))
                    check(result.added in 0..1) { "Сервер не подтвердил добавление в Арену" }
                    inArena += card.md5
                    if (result.added == 1 && app.client === client) app.notifyArenaDataChanged()
                    if (active) app.showToast(if (result.added == 1) "Добавлено в Арену" else "Уже в Арене")
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                if (!app.handleUnauthorizedIfCurrent(client, e) && active) {
                    app.showToast(e.message ?: "Не удалось выполнить действие", isError = true)
                }
            } finally {
                ops.saving = false
            }
        }
    }
}

@Composable
fun ImportReviewScreen(appState: AppState) {
    var filters by remember(appState) { mutableStateOf<ReviewFilters?>(null) }
    var reload by remember { mutableIntStateOf(0) }
    val filterScroll = rememberScrollState()
    LaunchedEffect(appState) {
        filters = try {
            appState.getPreferenceString(FILTER_KEY)?.let {
                MonLearnerJson.decodeFromString(ReviewFilters.serializer(), it)
            } ?: ReviewFilters()
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            ReviewFilters()
        }
    }
    val selected = filters
    if (selected == null || appState.isTogglingSfw) {
        LoadingStateView()
        return
    }
    key(appState.client, appState.sfwNonce, appState.sfw, selected, reload) {
        val sessionScope = rememberCoroutineScope()
        val session = remember { ReviewSession(appState, selected, sessionScope) }
        ReviewContent(session, filterScroll, reload = { session.refreshPage(); reload++ }) { updated ->
            filters = updated
            appState.backgroundScope.launch {
                try {
                    appState.putPreferenceString(FILTER_KEY, MonLearnerJson.encodeToString(ReviewFilters.serializer(), updated))
                } catch (e: Exception) {
                    if (e is CancellationException) throw e
                    appState.showToast("Не удалось сохранить фильтры", isError = true)
                }
            }
        }
    }
}

@Composable
private fun ReviewContent(
    session: ReviewSession,
    filterScroll: ScrollState,
    reload: () -> Unit,
    onFilters: (ReviewFilters) -> Unit,
) {
    val app = session.app
    val current = session.current
    val prediction = session.prediction
    val owner = LocalLifecycleOwner.current
    val active = session.active
    DisposableEffect(session) {
        session.activity("visit_started", reason = "open")
        onDispose { session.activity("visit_finished", reason = "leave") }
    }
    val needPage = active && !session.ended && session.pageError == null && session.cards.size <= 4 &&
        (!session.saving || session.cards.isNotEmpty())
    LaunchedEffect(needPage, session.cursor) {
        if (needPage) session.loadPage()
    }
    LaunchedEffect(owner, active, session.pollVersion, session.saving) {
        if (active && !session.saving) owner.lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            session.poll()
        }
    }
    LaunchedEffect(current, active) {
        if (session.active) {
            if (current == null) app.clearInspector()
            else app.inspect(current.inspection(prediction), openPanel = false)
        }
    }
    LaunchedEffect(app.showInspector) {
        if (app.showInspector && session.active && current != null) {
            val image = current.inspection(prediction)
            if (app.inspectedImage?.identity != image.identity) app.inspect(image, openPanel = false)
        }
    }
    LaunchedEffect(prediction) {
        if (session.active && current != null && app.inspectedImage?.md5 == current.md5) {
            val item = current.inspection(prediction)
            if (app.inspectedImage != item) app.inspect(item, openPanel = false)
        }
    }

    val loader = app.imageLoader
    val context = LocalContext.current
    fun request(card: ReviewCard): ImageRequest {
        val url = session.client.resolveUrlString(card.image)
        return ImageRequest.Builder(context).data(url).size(1600, 1600)
            .memoryCacheKey("$url#1600#${session.nonce}").diskCacheKey("$url#${session.nonce}").build()
    }
    if (active && loader != null) {
        session.cards.drop(1).take(4).forEach { next ->
            key(next.md5) { LaunchedEffect(loader) { loader.execute(request(next)) } }
        }
    }

    var sheet by remember { mutableStateOf(false) }
    var menu by remember(current) { mutableStateOf(false) }
    var confirm by remember(current) { mutableStateOf(false) }
    var attempt by remember(current) { mutableIntStateOf(0) }
    var expected by remember(current, attempt) { mutableStateOf<ExpectedReview?>(null) }
    var imageReady by remember(current, attempt, loader) { mutableStateOf(false) }
    var problem by remember(current, attempt) { mutableStateOf<String?>(null) }
    val haptic = LocalHapticFeedback.current
    LaunchedEffect(current, imageReady, active) {
        if (active && current != null && imageReady) session.activity("card_shown", current)
    }
    LaunchedEffect(current, attempt, active) {
        if (current == null || !active) return@LaunchedEffect
        try {
            val flags = session.client.get<ExpectedReview>(
                "/api/import-outliers/decision/${current.key}",
                listOf("gallery" to current.gallery, "sha256" to current.sha256),
            )
            if (flags.permits(current)) expected = flags else session.remove(current)
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            app.handleUnauthorizedIfCurrent(session.client, e)
            problem = e.message ?: "Не удалось проверить карточку"
        }
    }
    val ready = active && imageReady && expected != null && session.checked && !session.saving && problem == null
    val canDecide = ready && session.pending == null
    val canFilter = !session.saving && session.pending == null && session.retrying == null
    fun decide(value: String) {
        if (!ready || current == null) return
        val flags = expected ?: return
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        session.submit(current, flags, value)
    }
    val filters = session.filters
    Column(
        Modifier.fillMaxSize().padding(horizontal = 12.dp).padding(bottom = 8.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Row(
                Modifier.weight(1f).horizontalScroll(filterScroll),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                val visibleSorts = if (app.config?.hasRank == false) {
                    sortOptions.filterNot { it.first == "rank" }
                } else {
                    sortOptions
                }
                visibleSorts.forEach { (value, label) ->
                    FilterChip(
                        selected = filters.sort == value,
                        enabled = canFilter,
                        onClick = { onFilters(filters.copy(sort = value)) },
                        label = { Text(label) },
                    )
                }
            }
            if (filters.sort != "random") {
                val ascending = filters.order == "asc"
                IconButton(
                    onClick = { onFilters(filters.copy(order = if (ascending) "desc" else "asc")) },
                    enabled = canFilter,
                ) {
                    Icon(
                        imageVector = if (ascending) Icons.Rounded.ArrowUpward else Icons.Rounded.ArrowDownward,
                        contentDescription = if (ascending) "По возрастанию" else "По убыванию",
                    )
                }
            }
            Box {
                IconButton(onClick = { menu = true }) {
                    Icon(Icons.Rounded.MoreVert, "Другие действия")
                }
                if (session.operations.isNotEmpty() || session.operationsError != null) {
                    Badge(Modifier.align(Alignment.TopEnd).padding(5.dp)) {
                        Text(if (session.operationsError != null) "!" else session.operations.size.toString())
                    }
                }
                DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                    if (current != null) {
                        for (action in listOf("import_train", "reject_train")) {
                            DropdownMenuItem(
                                text = {
                                    Text(decisionTitle(action), color = if (action == "reject_train") {
                                        MaterialTheme.colorScheme.error
                                    } else LocalContentColor.current)
                                },
                                enabled = canDecide,
                                onClick = { menu = false; decide(action) },
                            )
                        }
                        HorizontalDivider()
                        val added = current.md5 in session.inArena
                        DropdownMenuItem(
                            text = { Text(if (added) "В Арене" else "В Арену") },
                            leadingIcon = { Icon(Icons.Rounded.SportsEsports, null) },
                            enabled = canDecide && !added,
                            onClick = { menu = false; session.secondaryAction(current, delete = false) },
                        )
                        DropdownMenuItem(
                            text = { Text("Инспектор") },
                            leadingIcon = { Icon(Icons.Rounded.Info, null) },
                            onClick = { menu = false; app.inspect(current.inspection(prediction)) },
                        )
                        if (current.gallery == "streaming") {
                            DropdownMenuItem(
                                text = { Text("Удалить", color = MaterialTheme.colorScheme.error) },
                                leadingIcon = { Icon(Icons.Rounded.Delete, null, tint = MaterialTheme.colorScheme.error) },
                                enabled = canDecide, onClick = { menu = false; confirm = true },
                            )
                        }
                        HorizontalDivider()
                    }
                    DropdownMenuItem(
                        text = { Text("Операции") },
                        leadingIcon = { Icon(Icons.Rounded.PendingActions, null) },
                        onClick = { menu = false; sheet = true },
                    )
                    DropdownMenuItem(
                        text = { Text("Обновить ленту") },
                        leadingIcon = { Icon(Icons.Rounded.Refresh, null) },
                        enabled = !session.saving && session.retrying == null,
                        onClick = { menu = false; reload() },
                    )
                    HorizontalDivider()
                    categories.forEach { (value, label) ->
                        DropdownMenuItem(
                            text = { Text("Прогноз: $label") },
                            leadingIcon = { RadioButton(selected = filters.category == value, onClick = null) },
                            enabled = canFilter,
                            onClick = { menu = false; onFilters(filters.copy(category = value)) },
                        )
                    }
                    HorizontalDivider()
                    ratingOptions.forEach { (value, label) ->
                        DropdownMenuItem(
                            text = { Text(label) },
                            leadingIcon = {
                                RadioButton(selected = value == (if (app.sfw) "general" else filters.rating), onClick = null)
                            },
                            enabled = canFilter && !app.sfw,
                            onClick = { menu = false; onFilters(filters.copy(rating = value)) },
                        )
                    }
                    HorizontalDivider()
                    DropdownMenuItem(
                        text = { Text("Для обучения") },
                        leadingIcon = { Checkbox(filters.training, onCheckedChange = null) },
                        enabled = canFilter,
                        onClick = { menu = false; onFilters(filters.copy(training = !filters.training)) },
                    )
                }
            }
        }
        if (session.operationsError != null) {
            TextButton(onClick = { sheet = true }) { Text("Не удалось проверить очередь · Операции") }
        }
        if (current == null) {
            when {
                session.saving -> LoadingStateView("Сохраняю решение…")
                session.pageError != null -> ErrorStateView(session.pageError.orEmpty(), { session.pageError = null })
                session.ended -> EmptyStateView(
                    "Карточек больше нет", Icons.Rounded.CheckCircle,
                    message = "Обновите ленту или измените фильтры.", actionLabel = "Обновить", onAction = reload,
                )
                else -> LoadingStateView("Загружаю карточки…")
            }
        } else {
            Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
                if (problem != null || loader == null) {
                    ErrorStateView(problem ?: "Загрузчик изображений недоступен", { attempt++ })
                } else {
                    key(current.md5, attempt) {
                        InboxSwipeStage(
                            enabled = canDecide && !sheet && !menu && !confirm,
                            onInspect = { app.inspect(current.inspection(prediction)) },
                            onDecision = { decide(it) },
                        ) {
                            val model = remember { request(current) }
                            AsyncImage(
                                model = model, imageLoader = loader,
                                contentDescription = "Изображение №${current.imageId}",
                                contentScale = ContentScale.Fit, modifier = Modifier.fillMaxSize(),
                                onSuccess = { imageReady = true },
                                onError = { problem = "Не удалось открыть изображение" },
                            )
                            if (!imageReady) CircularProgressIndicator()
                        }
                    }
                }
            }
            Row(
                Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                if (session.saving || (expected == null && problem == null)) {
                    CircularProgressIndicator(Modifier.size(16.dp), strokeWidth = 2.dp)
                }
                Text("#${current.imageId}", style = MaterialTheme.typography.labelMedium)
                if (filters.training) MetricPill("Обучение · ${current.gallery}", monospaced = false)
                InboxMetrics(
                    current.rating, prediction?.category ?: current.recommendation, prediction?.value ?: current.score,
                    prediction?.rank ?: current.rank, current.point?.x, current.point?.y,
                    prediction?.mode ?: current.mode, prediction?.threshold ?: current.threshold,
                )
                current.tags.firstOrNull { it.category == "artist" }?.let {
                    Text(it.name, style = MaterialTheme.typography.labelMedium)
                }
            }
            val pending = session.pending
            if (pending == null) {
                Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    val padding = PaddingValues(horizontal = 2.dp, vertical = 10.dp)
                    Button(
                        onClick = { decide("reject") }, enabled = canDecide,
                        modifier = Modifier.weight(1f), contentPadding = padding,
                        colors = ButtonDefaults.buttonColors(containerColor = MaterialTheme.colorScheme.error),
                    ) { Text("Отклонить", style = MaterialTheme.typography.labelMedium) }
                    OutlinedButton(
                        onClick = {
                            if (!session.saving && session.current == current) {
                                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                session.activity("card_skipped", current)
                                session.remove(current)
                            }
                        },
                        enabled = !session.saving, modifier = Modifier.weight(1.1f), contentPadding = padding,
                    ) { Text("Пропустить", style = MaterialTheme.typography.labelMedium) }
                    Button(
                        onClick = { decide("import") }, enabled = canDecide,
                        modifier = Modifier.weight(1f), contentPadding = padding,
                    ) { Text("Принять", style = MaterialTheme.typography.labelMedium) }
                }
            } else {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        "Не подтверждено · ${decisionTitle(pending.decision)}",
                        Modifier.weight(1f), style = MaterialTheme.typography.labelMedium,
                    )
                    TextButton(onClick = reload) { Text("Обновить") }
                    Button(onClick = { decide(pending.decision) }, enabled = ready) { Text("Повторить") }
                }
            }
        }
    }
    if (confirm && current != null) {
        AlertDialog(
            onDismissRequest = { confirm = false },
            title = { Text("Удалить оригинал?") },
            text = { Text("Изображение №${current.imageId} будет удалено из streaming. Это действие нельзя отменить.") },
            confirmButton = {
                TextButton(enabled = canDecide, onClick = {
                    confirm = false
                    haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                    session.secondaryAction(current, delete = true)
                }) { Text("Удалить", color = MaterialTheme.colorScheme.error) }
            },
            dismissButton = { TextButton(onClick = { confirm = false }) { Text("Отмена") } },
        )
    }
    if (sheet) OperationsSheet(session, onDismiss = { sheet = false }, reload = reload)
}

@Composable
internal fun InboxSwipeStage(
    enabled: Boolean,
    onInspect: () -> Unit,
    onDecision: (String) -> Unit,
    content: @Composable () -> Unit,
) {
    var drag by remember { mutableFloatStateOf(0f) }
    var rawDragPx by remember { mutableFloatStateOf(0f) }
    var crossed by remember { mutableStateOf(false) }
    // Use plain ref holders so Compose never skips updating callbacks due to KFunction.equals().
    val callbacks = remember {
        object {
            var enabled = false
            var onDecision: (String) -> Unit = {}
            var onInspect: () -> Unit = {}
        }
    }
    callbacks.enabled = enabled
    callbacks.onDecision = onDecision
    callbacks.onInspect = onInspect
    val haptic = LocalHapticFeedback.current
    val color = if (drag >= 0f) LocalSemanticColors.current.positive else MaterialTheme.colorScheme.error

    LaunchedEffect(enabled) {
        if (!enabled) {
            drag = 0f
            rawDragPx = 0f
            crossed = false
        }
    }

    Box(
        Modifier.fillMaxSize().clip(MaterialTheme.shapes.large)
            .background(MaterialTheme.colorScheme.surfaceContainer)
            .pointerInput(Unit) {
                val touchSlop = viewConfiguration.touchSlop
                awaitEachGesture {
                    val down = awaitFirstDown(requireUnconsumed = false)
                    if (currentEvent.changes.count { it.pressed } > 1) return@awaitEachGesture
                    val pointerId = down.id
                    val velocityTracker = VelocityTracker()
                    velocityTracker.addPosition(down.uptimeMillis, down.position)
                    var totalDx = 0f
                    var totalDy = 0f
                    var dragging = false
                    var cancelled = false

                    while (true) {
                        val event = awaitPointerEvent()
                        if (event.changes.count { it.pressed } > 1) {
                            cancelled = true
                            break
                        }
                        val change = event.changes.firstOrNull { it.id == pointerId }
                        if (change == null || change.isConsumed) {
                            cancelled = true
                            break
                        }
                        if (!change.pressed) {
                            if (dragging) {
                                velocityTracker.addPosition(change.uptimeMillis, change.position)
                                change.consume()
                            }
                            break
                        }
                        val delta = change.position - change.previousPosition
                        totalDx += delta.x
                        totalDy += delta.y

                        if (!dragging) {
                            if (callbacks.enabled && abs(totalDx) > touchSlop && abs(totalDx) > abs(totalDy)) {
                                dragging = true
                            } else if (abs(totalDy) > touchSlop * 1.5f && abs(totalDy) > abs(totalDx) * 1.5f) {
                                // Clearly vertical gesture; ignore as horizontal swipe.
                                cancelled = true
                                break
                            }
                        }

                        if (dragging) {
                            change.consume()
                            velocityTracker.addPosition(change.uptimeMillis, change.position)
                            val threshold = minOf(68.dp.toPx(), size.width * 0.20f).coerceAtLeast(1f)
                            rawDragPx = totalDx
                            drag = (rawDragPx / threshold).coerceIn(-1.6f, 1.6f)
                            val nowCrossed = abs(rawDragPx) >= threshold
                            if (nowCrossed != crossed) {
                                crossed = nowCrossed
                                if (nowCrossed) {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                }
                            }
                        }
                    }

                    if (dragging && !cancelled) {
                        val threshold = minOf(68.dp.toPx(), size.width * 0.20f).coerceAtLeast(1f)
                        val minFlickDistance = 24.dp.toPx()
                        val minFlickVelocity = 450.dp.toPx()
                        val vx = runCatching { velocityTracker.calculateVelocity().x }.getOrDefault(0f)
                        val triggered = callbacks.enabled && (
                            abs(rawDragPx) >= threshold ||
                                (abs(vx) >= minFlickVelocity && abs(rawDragPx) >= minFlickDistance &&
                                    ((vx > 0f && rawDragPx > 0f) || (vx < 0f && rawDragPx < 0f)))
                            )
                        val decision = if (rawDragPx > 0f) "import" else "reject"
                        drag = 0f
                        rawDragPx = 0f
                        crossed = false
                        if (triggered) callbacks.onDecision(decision)
                    } else {
                        val isTap = !dragging && !cancelled && abs(totalDx) < touchSlop && abs(totalDy) < touchSlop
                        drag = 0f
                        rawDragPx = 0f
                        crossed = false
                        if (isTap) callbacks.onInspect()
                    }
                }
            },
        contentAlignment = Alignment.Center,
    ) {
        Box(
            Modifier.fillMaxSize().graphicsLayer {
                translationX = rawDragPx.coerceIn(-size.width * 0.45f, size.width * 0.45f)
                rotationZ = drag * 6f
            }, contentAlignment = Alignment.Center,
        ) { content() }
        if (drag != 0f) {
            Box(Modifier.matchParentSize().background(color.copy(alpha = abs(drag).coerceAtMost(1f) * 0.30f)))
            if (abs(drag) > 0.22f) {
                Surface(
                    shape = MaterialTheme.shapes.large,
                    color = if (crossed) color else MaterialTheme.colorScheme.surface.copy(alpha = 0.92f),
                    border = if (crossed) null else BorderStroke(1.5.dp, color),
                ) {
                    Text(
                        if (drag > 0f) "Принять" else "Отклонить",
                        Modifier.padding(horizontal = 20.dp, vertical = 10.dp),
                        color = if (crossed) Color.White else color,
                        style = MaterialTheme.typography.titleMedium,
                    )
                }
            }
        }
    }
}

@Composable
internal fun InboxMetrics(
    rating: String?,
    category: String?,
    score: Double?,
    rank: Double?,
    x: Double?,
    y: Double?,
    mode: String?,
    threshold: Double?,
) {
    val scale = ScoreScaleMode.fromImportMode(mode)
    if (category != null && category != "all") {
        categories[category]?.let { MetricPill(it, tint = ScoreColors.forCategory(category), monospaced = false) }
    }
    rating?.let { MetricPill(it, tint = ScoreColors.forRating(it), monospaced = false) }
    score?.let {
        MetricPill("Import ${scale.format(it)}", tint = ScoreColors.forScore(it, threshold ?: 0.0))
    }
    rank?.let { MetricPill("Rank ${ScoreScaleMode.SIGNED.format(it)}", tint = ScoreColors.forScore(it)) }
    x?.let { MetricPill("X ${ScoreScaleMode.SIGNED.format(it)}", tint = LocalSemanticColors.current.info) }
    y?.let { MetricPill("Y ${ScoreScaleMode.SIGNED.format(it)}", tint = LocalSemanticColors.current.purple) }
}

@Composable
private fun OperationsSheet(session: ReviewSession, onDismiss: () -> Unit, reload: () -> Unit) {
    ModalBottomSheet(onDismissRequest = onDismiss) {
        LazyColumn(
            Modifier.fillMaxWidth(),
            contentPadding = PaddingValues(start = 20.dp, end = 20.dp, bottom = 32.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            item {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Операции", Modifier.weight(1f), style = MaterialTheme.typography.titleLarge)
                    IconButton(onClick = session::refreshOperations) { Icon(Icons.Rounded.Refresh, "Обновить очередь") }
                }
            }
            session.operationsError?.let { error ->
                item { Text(error, color = MaterialTheme.colorScheme.error) }
            }
            if (session.operations.isEmpty() && session.operationsError == null) {
                item {
                    if (session.checked) Text("Нет ожидающих и неудачных операций")
                    else CircularProgressIndicator()
                }
            }
            items(session.operations, key = { it.id }) { op ->
                val failed = op.status == "failed"
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text(
                            "#${op.imageId} · ${decisionTitle(op.decision)}", Modifier.weight(1f),
                            maxLines = 2, overflow = TextOverflow.Ellipsis,
                        )
                        MetricPill(
                            if (failed) "Ошибка" else "В очереди", monospaced = false,
                            tint = if (failed) MaterialTheme.colorScheme.error else LocalSemanticColors.current.info,
                        )
                    }
                    op.error?.let { Text(it, style = MaterialTheme.typography.bodySmall) }
                    when {
                        op.savedDecision != null -> Text("Сохранено решение «${decisionTitle(op.savedDecision)}»")
                        failed && !op.retryable -> Text("Проверьте файлы в Monbooru")
                        failed && op.conflict -> TextButton(onClick = reload, enabled = !session.saving) { Text("Обновить ленту") }
                        failed -> OutlinedButton(
                            onClick = { session.retry(op) },
                            enabled = session.checked && session.retrying == null && !session.saving,
                        ) { Text(if (session.retrying == op.id) "Повторяю…" else "Повторить") }
                    }
                    HorizontalDivider()
                }
            }
        }
    }
}
