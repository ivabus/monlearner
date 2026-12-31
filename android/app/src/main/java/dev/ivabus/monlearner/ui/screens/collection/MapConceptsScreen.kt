package dev.ivabus.monlearner.ui.screens.collection

import android.graphics.Paint
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.awaitEachGesture
import androidx.compose.foundation.gestures.awaitFirstDown
import androidx.compose.foundation.gestures.calculateCentroid
import androidx.compose.foundation.gestures.calculatePan
import androidx.compose.foundation.gestures.calculateZoom
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ArrowDropDown
import androidx.compose.material.icons.rounded.CenterFocusStrong
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.isSpecified
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.lerp
import androidx.compose.ui.graphics.nativeCanvas
import androidx.compose.ui.graphics.toArgb
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.hapticfeedback.HapticFeedback
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.Axes
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.StringOrNumberSerializer
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.RemoteImage
import dev.ivabus.monlearner.ui.components.SegmentedOptionBar
import dev.ivabus.monlearner.ui.components.ZoomableRemoteImage
import dev.ivabus.monlearner.ui.screens.audit.auditCoordinate
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import java.util.Arrays
import java.util.Locale
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.sqrt

@Serializable
private enum class Dataset(val title: String, val path: String) {
    MANUAL("Ручные оценки", "/api/map"),
    TRAINING("Рекомендатель", "/api/map/recommender"),
    GALLERY("Галерея default", "/api/map/default"),
}

@Serializable
private enum class MapColor(val title: String) {
    IMPORT("Импорт"), RANK("Ранг"), RATING("Рейтинг"), LABEL("Метка"),
    CLUSTER("Кластер"), SEMANTIC("Сходство"),
}

private enum class MapPanel(val title: String) {
    DETAILS("Карта"), SEARCH("Поиск"), CONCEPTS("Концепты"),
}

private val conceptCounts = listOf(4, 8, 12, 16, 20)

@Serializable
private data class MapSettings(
    val dataset: Dataset = Dataset.MANUAL,
    val space: Boolean = true,
    val rankHeight: Boolean = false,
    val color: MapColor = MapColor.IMPORT,
    val axis: String = "import",
    val count: Int = 12,
)

@Serializable
private data class Prediction(val score: Double, val rank: Double? = null, val category: String? = null)

private val recommendationTitles = mapOf(
    "" to "Все рекомендации", "recommended" to "Рекомендовано", "uncertain" to "Зона сомнения",
    "rejected" to "Отклонено", "unknown" to "Без прогноза",
)

@Serializable
private data class ImportFrame(
    val available: Boolean,
    val problem: String? = null,
    val mode: String? = null,
    val threshold: Double? = null,
    val uncertainty: List<Double>? = null,
    @SerialName("has_rank") val hasRank: Boolean = false,
    @SerialName("score_range") val range: List<Double>? = null,
    val predictions: Map<String, Prediction> = emptyMap(),
) {
    fun height(score: Double): Float {
        val low = range?.getOrNull(0) ?: if (mode == "classification") 0.0 else -10.0
        val high = range?.getOrNull(1) ?: if (mode == "classification") 1.0 else 10.0
        return if (high > low) ((score - low) / (high - low) * 20 - 10).bounded() else 0f
    }
}

private fun Double.bounded() = coerceIn(-10.0, 10.0).toFloat()
private fun metric(value: Double?) = value?.let { String.format(Locale.US, "%.2f", it) } ?: "—"

@Serializable
private data class ManualRating(val x: Double, val y: Double)

@Serializable
private data class MapRow(
    val md5: String,
    @SerialName("image_id") @Serializable(with = StringOrNumberSerializer::class)
    val imageId: String? = null,
    val gallery: String? = null,
    val rating: String? = null,
    val x: Double? = null,
    val y: Double? = null,
    @SerialName("import_score") val importScore: Double? = null,
    val rank: Double? = null,
    val label: Int? = null,
    val category: String? = null,
    @SerialName("manual_rating") val manualRating: ManualRating? = null,
    @SerialName("preview_url") val preview: String? = null,
    val page: String? = null,
    val similarity: Double? = null,
    val projection: Double? = null,
) {
    fun image(): InspectedImage? {
        val id = imageId ?: return null
        fun path(kind: String) = if (gallery == "default" || gallery == "streaming") {
            "/api/import-outliers/$kind/$id/$md5?gallery=$gallery"
        } else "/api/map/$kind/$id/$md5"
        return InspectedImage(
            md5 = md5, imageId = id, gallery = gallery.orEmpty(), rating = rating,
            previewUrl = preview ?: path("thumbnail"), originalUrl = path("image"), pageUrl = page,
            modelScore = importScore, modelRank = rank, label = label, sfwVerified = rating == "general",
        )
    }
}

@Serializable
private data class MapReply(
    val ratings: List<MapRow>,
    val axes: Axes? = null,
    @SerialName("has_xy") val hasXY: Boolean? = null,
    val total: Int? = null,
    @SerialName("gallery_count") val galleryCount: Int? = null,
    val warning: String? = null,
    val recommendations: ImportFrame? = null,
)

@Serializable
private data class RatingLookup(val results: List<RatingEntry>)

@Serializable
private data class RatingEntry(
    @Serializable(with = StringOrNumberSerializer::class) val id: String,
    val gallery: String,
    val md5: String,
    val rating: String? = null,
)

// Manual ratings omit the gallery. Never accept a digest alone as proof that
// the specific image about to be displayed has a general rating.
internal suspend fun lookupCollectionRatings(
    client: MonLearnerApiClient,
    images: List<InspectedImage>,
    generalOnly: Boolean,
): Map<InspectedImage.Identity, String> {
    val found = mutableMapOf<InspectedImage.Identity, String>()
    for ((gallery, group) in images.groupBy { it.gallery }) {
        val galleries = if (gallery.isEmpty()) listOf("default", "streaming") else listOf(gallery)
        for (name in galleries) {
            for (batch in group.filterNot { it.identity in found }.chunked(40)) {
                currentCoroutineContext().ensureActive()
                val response = client.get<RatingLookup>(
                    "/api/viewer/search",
                    listOf(
                        "gallery" to name, "q" to batch.joinToString(" OR ") { "md5:${it.md5}" },
                        "max_rating" to if (generalOnly) "general" else "explicit",
                        "limit" to batch.size.toString(),
                    ),
                )
                for (entry in response.results) {
                    val rating = entry.rating ?: continue
                    if (entry.gallery != name || (generalOnly && rating != "general")) continue
                    val image = batch.find { it.md5 == entry.md5 && it.imageId == entry.id } ?: continue
                    found[image.identity] = rating
                }
            }
        }
    }
    return found
}

@Serializable
private data class SemanticRequest(
    val query: String,
    @SerialName("negative_query") val negative: String?,
    @SerialName("negative_weight") val weight: Double,
    @SerialName("candidate_md5s") val candidates: List<String>?,
    @SerialName("top_k") val limit: Int,
)

@Serializable
private data class SemanticHit(val md5: String, val score: Double)

@Serializable
private data class SemanticReply(
    val available: Boolean,
    val problem: String? = null,
    val scores: Map<String, Double> = emptyMap(),
    val ranked: List<SemanticHit> = emptyList(),
)

@Serializable
private data class TastePair(val positive: String, val negative: String)

@Serializable
private data class Vocabulary(
    val available: Boolean,
    val problem: String? = null,
    val concepts: List<TastePair> = emptyList(),
)

@Serializable
private data class DiscoveryRequest(val head: String, val axis: String, @SerialName("n_axes") val count: Int)

@Serializable
private data class ConceptTag(val tag: String)

@Serializable
private data class Concept(
    @SerialName("axis_id") val id: String,
    val index: Int,
    @SerialName("variance_ratio") val variance: Double,
    @SerialName("score_corr") val correlation: Double? = null,
    val steerable: Boolean = false,
    @SerialName("label_status") val status: String = "",
    @SerialName("positive_tags") val positiveTags: List<ConceptTag> = emptyList(),
    @SerialName("negative_tags") val negativeTags: List<ConceptTag> = emptyList(),
    @SerialName("positive_exemplars") val positive: List<MapRow> = emptyList(),
    @SerialName("negative_exemplars") val negative: List<MapRow> = emptyList(),
)

@Serializable
private data class BlindSpot(
    @SerialName("cluster_id") val id: Int,
    val count: Int,
    val mae: Double,
    val replicated: Boolean = false,
    @SerialName("overall_mae") val overallMae: Double? = null,
    @SerialName("eval_mae") val evalMae: Double? = null,
    val exemplars: List<MapRow>,
)

@Serializable
private data class Discovery(
    val available: Boolean,
    val problem: String? = null,
    val axis: String,
    val analyzed: Int = 0,
    @SerialName("global_r2") val r2: Double? = null,
    val axes: List<Concept> = emptyList(),
    @SerialName("blind_spots") val blindSpots: List<BlindSpot> = emptyList(),
)

@Serializable
private data class AxisRequest(
    @SerialName("axis_id") val id: String, val direction: Int,
    val gallery: String, @SerialName("top_k") val limit: Int,
)

@Serializable
private data class AxisMatches(
    val available: Boolean,
    val problem: String? = null,
    @SerialName("axis_id") val id: String,
    val direction: Int,
    val results: List<MapRow> = emptyList(),
)

private class PointCloud(reply: MapReply, model: ImportFrame?, hasXY: Boolean, axes: Axes, sfw: Boolean) {
    val threshold = model?.threshold
    val uncertainty = model?.uncertainty
    val thresholdHeight = model?.threshold?.let { model.height(it) } ?: 0f
    val xy = reply.hasXY ?: hasXY
    val titles = reply.axes ?: if (xy) axes else Axes("Import", "Rank")
    val total = reply.total ?: reply.galleryCount ?: reply.ratings.size
    val warning = reply.warning ?: model?.problem
    val rows = reply.ratings.mapNotNull { row ->
        if (sfw && row.rating != null && row.rating != "general") return@mapNotNull null
        val prediction = if (model?.available == true) model.predictions[row.md5] else null
        val score = prediction?.score ?: row.importScore ?: row.x?.takeUnless { xy }
        val rank = prediction?.rank ?: row.rank ?: row.y?.takeUnless { xy }
        val x = row.x ?: score?.takeUnless { xy } ?: return@mapNotNull null
        val y = row.y ?: rank?.takeUnless { xy } ?: return@mapNotNull null
        if (!x.isFinite() || !y.isFinite()) return@mapNotNull null
        row.copy(x = x, y = y, importScore = score, rank = rank, category = prediction?.category ?: row.category)
    }
    val byHash = rows.associateBy { it.md5 }
    val hasManualRatings = rows.any { it.manualRating != null }
    val hasRank = model?.hasRank == true || rows.any { it.rank != null }
    val hasImport = rows.any { it.importScore != null }
    val labels = rows.any { it.label != null }
    val x = FloatArray(rows.size) { rows[it].x!!.bounded() }
    val y = FloatArray(rows.size) { rows[it].y!!.bounded() }
    val height = FloatArray(rows.size) { i ->
        rows[i].importScore?.let { if (xy && model != null) model.height(it) else it.bounded() } ?: 0f
    }
    val rank = FloatArray(rows.size) { rows[it].rank?.bounded() ?: 0f }
}

private class Matches(val scores: Map<String, Float>, val top: List<MapRow>, val global: Boolean)

// Semantic results only contain hashes. Without map coordinates, resolve the
// best hits to actual gallery assets, preserving rank and the SFW restriction.
private suspend fun resolveSemanticHits(
    client: MonLearnerApiClient, hashes: List<String>, sfw: Boolean,
): Map<String, MapRow> {
    val rows = mutableMapOf<String, MapRow>()
    for (gallery in listOf("default", "streaming")) {
        val missing = hashes.filterNot { it in rows }
        if (missing.isEmpty()) break
        val response = client.get<RatingLookup>("/api/viewer/search", listOf(
            "gallery" to gallery, "q" to missing.joinToString(" OR ") { "md5:$it" },
            "limit" to "100", "max_rating" to if (sfw) "general" else "explicit",
        ))
        for (entry in response.results) {
            if (entry.gallery != gallery || entry.md5 !in missing || sfw && entry.rating != "general") continue
            rows[entry.md5] = MapRow(entry.md5, entry.id, gallery, entry.rating)
        }
    }
    return rows
}

private suspend fun semanticSearch(
    client: MonLearnerApiClient, cloud: PointCloud?, sfw: Boolean, query: String, negative: String, weight: Double,
): Matches = withContext(Dispatchers.Default) {
    val scores = mutableMapOf<String, Double>()
    // Omit candidate_md5s only while the map is unavailable. An empty map
    // remains an empty allowlist, including when a filter matched nothing.
    val batches: List<List<String>?> = cloud?.byHash?.keys?.sorted()?.chunked(25_000) ?: listOf(null)
    for (batch in batches) {
        ensureActive()
        val reply = client.post<SemanticReply, SemanticRequest>(
            "/api/search/semantic", SemanticRequest(query, negative.ifBlank { null }, weight, batch, 100),
            timeoutSeconds = 180L,
        )
        check(reply.available) { reply.problem ?: "Семантический поиск недоступен." }
        scores.putAll(reply.scores)
        reply.ranked.forEach { scores[it.md5] = it.score }
    }
    val sorted = scores.entries.filter { (cloud == null || it.key in cloud.byHash) && it.value.isFinite() }
        .sortedByDescending { it.value }
    check(sorted.isNotEmpty()) { "Для этой выборки нет эмбеддингов." }
    // Compute percentiles across all batches, giving tied scores their mean rank.
    val ranks = mutableMapOf<String, Float>()
    var start = 0
    while (start < sorted.size) {
        var end = start + 1
        while (end < sorted.size && sorted[end].value == sorted[start].value) end++
        val rank = 1f - (start + end - 1) / (2f * maxOf(1, sorted.size - 1))
        for (index in start until end) ranks[sorted[index].key] = rank
        start = end
    }
    val top = sorted.take(24)
    val rows = cloud?.byHash ?: resolveSemanticHits(client, top.map { it.key }, sfw)
    Matches(ranks, top.mapNotNull { rows[it.key]?.copy(similarity = it.value) }, global = cloud == null)
}

private class MapSession(
    val app: AppState,
    val scope: CoroutineScope,
    val haptic: HapticFeedback,
) {
    val client = app.client
    val nonce = app.sfwNonce
    val sfw = app.sfw
    val xy = app.hasXY
    val axes = app.axes
    // The manual endpoint only applies its sfw parameter when query is absent.
    private fun scopedQuery(text: String) = if (sfw) "( $text ) AND rating:general" else text
    val queryLimit = 1024 - scopedQuery("").length
    var cloud by mutableStateOf<PointCloud?>(null)
    var queryDraft by mutableStateOf("")
    var query by mutableStateOf("")
    var searchText by mutableStateOf("")
    var category by mutableStateOf("")
    var loading by mutableStateOf(true)
    var error by mutableStateOf<String?>(null)
    var panel by mutableStateOf(MapPanel.DETAILS)
    var overlay by mutableStateOf<MapColor?>(null)
        private set
    private var overlaySelectionRevision = 0L

    fun chooseOverlay(color: MapColor?) {
        overlaySelectionRevision++
        overlay = color
    }

    var selected by mutableStateOf<InspectedImage?>(null)
    private var selectionJob: Job? = null

    suspend fun load(dataset: Dataset, fallback: () -> Unit) {
        loading = true
        error = null
        cloud = null
        invalidateSearch()
        val parameters = buildList {
            if (sfw) add("sfw" to "1")
            if (query.isNotBlank()) add("query" to scopedQuery(query))
        }
        try {
            val reply = withContext(Dispatchers.Default) {
                if (dataset == Dataset.MANUAL) client.get<MapReply>(dataset.path, parameters)
                else {
                    // Computing all coordinates on a cold model can take several minutes.
                    val bytes = client.getData(dataset.path, parameters, timeoutSeconds = 300L).first
                    client.json.decodeFromString(MapReply.serializer(), bytes.decodeToString())
                }
            }
            if (dataset == Dataset.MANUAL && reply.hasXY == false) {
                fallback()
                return
            }
            cloud = withContext(Dispatchers.Default) { PointCloud(reply, reply.recommendations, xy, axes, sfw) }
            if (dataset == Dataset.MANUAL && reply.ratings.isNotEmpty()) {
                cloud = withContext(Dispatchers.Default) {
                    PointCloud(reply, client.get<ImportFrame>("/api/map/import", parameters), xy, axes, sfw)
                }
                val previous = selected
                if (previous != null && isActive() && app.inspectedImage?.identity == previous.identity) {
                    val row = cloud?.byHash?.get(previous.md5)
                    if (row != null) {
                        val updated = previous.copy(modelScore = row.importScore, modelRank = row.rank)
                        selected = updated
                        app.inspect(updated, openPanel = false)
                    }
                }
            }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            app.handleUnauthorizedIfCurrent(client, e)
            error = e.message ?: "Не удалось загрузить карту."
        } finally {
            loading = false
        }
    }

    private fun isActive() = app.selectedSection == AppSection.MAP && app.sfwNonce == nonce &&
        app.client === client && !app.isTogglingSfw && app.sfw == sfw

    fun clearSelection() {
        selectionJob?.cancel()
        selected = null
        if (isActive()) app.clearInspector()
    }

    fun select(image: InspectedImage) {
        if (!isActive()) return
        selectionJob?.cancel()
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        if (!sfw || image.rating == "general") {
            selected = image
            app.inspect(image)
            return
        }
        clearSelection()
        if (image.rating != null) return
        selectionJob = scope.launch {
            try {
                val verified = lookupCollectionRatings(client, listOf(image), generalOnly = true)
                if (!isActive()) return@launch
                check(verified[image.identity] == "general") { "Рейтинг general не подтверждён." }
                val row = cloud?.byHash?.get(image.md5)
                val safe = image.copy(
                    rating = "general", sfwVerified = true,
                    modelScore = row?.importScore ?: image.modelScore, modelRank = row?.rank ?: image.modelRank,
                )
                selected = safe
                app.inspect(safe)
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                if (!app.handleUnauthorizedIfCurrent(client, e) && isActive()) {
                    app.showToast(e.message ?: "Не удалось проверить рейтинг.", isError = true)
                }
            }
        }
    }

    var positive by mutableStateOf("")
    var negative by mutableStateOf("")
    var weight by mutableFloatStateOf(0.5f)
    var showVocabulary by mutableStateOf(false)
    var vocabulary by mutableStateOf<Vocabulary?>(null)
    var matches by mutableStateOf<Matches?>(null)
    var searching by mutableStateOf(false)
    var searchError by mutableStateOf<String?>(null)
    private var searchJob: Job? = null

    fun invalidateSearch() {
        searchJob?.cancel()
        matches = null
        searching = false
        searchError = null
        if (overlay == MapColor.SEMANTIC) overlay = null
    }

    fun search() {
        val points = cloud
        val revision = ++overlaySelectionRevision
        invalidateSearch()
        searching = true
        searchJob = scope.launch {
            try {
                matches = semanticSearch(client, points, sfw, positive.trim(), negative.trim(), weight.toDouble())
                if (revision == overlaySelectionRevision) overlay = MapColor.SEMANTIC
                showVocabulary = false
                searching = false
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                app.handleUnauthorizedIfCurrent(client, e)
                searchError = e.message ?: "Ошибка поиска."
                searching = false
            }
        }
    }

    var discovery by mutableStateOf<Discovery?>(null)
    var discovering by mutableStateOf(false)
    var discoveryError by mutableStateOf<String?>(null)
    var cluster by mutableStateOf<Set<String>?>(null)
    var direction by mutableStateOf<AxisRequest?>(null)
    var directionRows by mutableStateOf<List<MapRow>?>(null)
    var directionError by mutableStateOf<String?>(null)
    var gallery by mutableStateOf("streaming")
    private var axisJob: Job? = null

    fun resetDirection() {
        axisJob?.cancel()
        direction = null
        directionRows = null
        directionError = null
    }

    fun resetConcepts() {
        resetDirection()
        discovery = null
        discoveryError = null
        cluster = null
        if (overlay == MapColor.CLUSTER) overlay = null
    }

    fun discover(axis: String, count: Int) {
        resetConcepts()
        val revision = ++overlaySelectionRevision
        discovering = true
        scope.launch {
            try {
                val head = if (axis == "import" || axis == "rank") "import" else "xy"
                val result = client.post<Discovery, DiscoveryRequest>(
                    "/api/concepts/discover", DiscoveryRequest(head, axis, count), timeoutSeconds = 300L,
                )
                check(result.available && result.axis == axis) { result.problem ?: "Анализ модели недоступен." }
                discovery = result
                if (revision == overlaySelectionRevision) overlay = MapColor.CLUSTER
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                app.handleUnauthorizedIfCurrent(client, e)
                discoveryError = e.message ?: "Не удалось найти концепты."
            } finally {
                discovering = false
            }
        }
    }

    fun highlightHashes(rows: List<MapRow>) =
        rows.filter { !sfw || it.rating == null || it.rating == "general" }.mapTo(mutableSetOf()) { it.md5 }

    fun highlight(rows: List<MapRow>) {
        val hashes = highlightHashes(rows)
        cluster = if (overlay == MapColor.CLUSTER && cluster == hashes) null else hashes
        chooseOverlay(MapColor.CLUSTER)
        if (cluster != null && cloud != null && hashes.none { cloud?.byHash?.containsKey(it) == true }) {
            app.showToast("Этих примеров нет в текущей выборке.")
        }
    }

    fun searchAxis(id: String, sign: Int) {
        axisJob?.cancel()
        val revision = ++overlaySelectionRevision
        val request = AxisRequest(id, sign, gallery, 24)
        direction = request
        directionRows = null
        directionError = null
        axisJob = scope.launch {
            try {
                val response = client.post<AxisMatches, AxisRequest>(
                    "/api/concepts/search-axis", request, timeoutSeconds = 180L,
                )
                check(response.available && response.id == id && response.direction == sign) {
                    response.problem ?: "Поиск по оси недоступен."
                }
                directionRows = response.results
                if (response.results.isNotEmpty() && revision == overlaySelectionRevision) highlight(response.results)
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                app.handleUnauthorizedIfCurrent(client, e)
                directionError = e.message ?: "Ошибка поиска по оси."
            }
        }
    }
}

private const val MAP_SETTINGS = "collection.map.settings"

@Composable
fun MapConceptsScreen(appState: AppState) {
    var settings by remember(appState) { mutableStateOf<MapSettings?>(null) }
    var revision by remember { mutableIntStateOf(0) }
    LaunchedEffect(appState) {
        settings = try {
            appState.getPreferenceString(MAP_SETTINGS)?.let {
                val saved = MonLearnerJson.decodeFromString(MapSettings.serializer(), it)
                saved.copy(count = saved.count.coerceAtMost(conceptCounts.last()))
            } ?: MapSettings()
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            MapSettings()
        }
    }
    val current = settings
    if (current == null || appState.isTogglingSfw) {
        LoadingStateView(if (appState.isTogglingSfw) "Изменение режима SFW…" else "Загрузка…")
        return
    }
    LaunchedEffect(current) {
        try {
            appState.putPreferenceString(MAP_SETTINGS, MonLearnerJson.encodeToString(MapSettings.serializer(), current))
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            appState.showToast("Не удалось сохранить настройки карты.", isError = true)
        }
    }
    val xy = appState.hasXY
    val dataset = if (!xy && current.dataset == Dataset.MANUAL) Dataset.TRAINING else current.dataset
    val searchEnabled = appState.config?.textSearchEnabled != false
    key(appState.client, appState.sfwNonce, appState.sfw, xy, searchEnabled) {
        val scope = rememberCoroutineScope()
        val haptic = LocalHapticFeedback.current
        val session = remember { MapSession(appState, scope, haptic) }
        LaunchedEffect(session, dataset, session.query, revision) {
            session.load(dataset) { settings = settings?.copy(dataset = Dataset.TRAINING) }
        }
        Column(Modifier.fillMaxSize()) {
            Row(
                Modifier.fillMaxWidth().padding(horizontal = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
            ) {
                Box(Modifier.weight(1f)) {
                    MapMenu(dataset.title, Dataset.entries.filter { xy || it != Dataset.MANUAL }, { it.title }) {
                        if (it != dataset) {
                            session.clearSelection()
                            settings = current.copy(dataset = it)
                        }
                    }
                }
                SegmentedOptionBar(listOf(true, false), current.space, { if (it) "3D" else "2D" }, {
                    settings = current.copy(space = it)
                })
                IconButton(onClick = { session.clearSelection(); revision++ }) {
                    Icon(Icons.Rounded.Refresh, "Обновить карту")
                }
            }
            val refresh = { session.clearSelection(); revision += 1 }
            MapWorkspace(session, session.cloud, current, searchEnabled, refresh) { settings = it }
        }
    }
}

@Composable
private fun <T> MapMenu(
    title: String, options: List<T>, label: (T) -> String, enabled: Boolean = true, select: (T) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        TextButton(onClick = { expanded = true }, enabled = enabled, modifier = Modifier.widthIn(max = 280.dp)) {
            Text(title, Modifier.weight(1f, fill = false), maxLines = 1, overflow = TextOverflow.Ellipsis)
            Icon(Icons.Rounded.ArrowDropDown, null)
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            options.forEach { option ->
                DropdownMenuItem(text = { Text(label(option)) }, onClick = { expanded = false; select(option) })
            }
        }
    }
}

@Composable
private fun MapWorkspace(
    state: MapSession, cloud: PointCloud?, settings: MapSettings, searchEnabled: Boolean,
    refresh: () -> Unit, update: (MapSettings) -> Unit,
) {
    val colors = MapColor.entries.filter {
        when (it) {
            MapColor.RANK -> cloud?.hasRank == true
            MapColor.LABEL -> cloud?.labels == true
            MapColor.CLUSTER -> state.discovery != null
            MapColor.SEMANTIC -> state.matches != null
            else -> true
        }
    }
    val mode = state.overlay ?: settings.color.takeIf { it in colors } ?: MapColor.IMPORT
    val rankHeight = settings.rankHeight && cloud?.hasRank == true
    val camera = remember(settings.space) { MapCamera() }
    val map: @Composable (Modifier) -> Unit = map@{ modifier ->
        if (cloud == null) {
            Box(modifier) {
                val issue = state.error
                if (issue != null) ErrorStateView(issue, refresh) else LoadingStateView("Загрузка карты…")
            }
            return@map
        }
        val palette = pointColors(state, cloud, mode)
        val search = state.searchText.trim().lowercase().removePrefix("#").removePrefix("md5:").trim()
        val category = state.category
        val visible = remember(cloud, search, category) {
            BooleanArray(cloud.rows.size) { i ->
                val row = cloud.rows[i]
                (search.isEmpty() || row.imageId?.contains(search) == true || row.md5.contains(search, true)) &&
                    (category.isEmpty() || (row.category ?: "unknown") == category)
            }
        }
        val count = remember(visible) { visible.count { it } }
        Column(modifier.padding(horizontal = 10.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Row(Modifier.weight(1f).horizontalScroll(rememberScrollState()), verticalAlignment = Alignment.CenterVertically) {
                    MapMenu("Цвет · ${mode.title}", colors, { it.title }) {
                        when (it) {
                            MapColor.CLUSTER, MapColor.SEMANTIC -> state.chooseOverlay(it)
                            else -> { state.chooseOverlay(null); update(settings.copy(color = it)) }
                        }
                    }
                    if (settings.space && cloud.hasRank) {
                        MapMenu(if (rankHeight) "Z · Ранг" else "Z · Импорт", listOf(false, true),
                            { if (it) "Ранг" else "Импорт" }) { update(settings.copy(rankHeight = it)) }
                    }
                    MetricPill("$count из ${cloud.total}")
                }
                IconButton(onClick = { camera.reset() }) {
                    Icon(Icons.Rounded.CenterFocusStrong, "Сброс камеры")
                }
            }
            Box(Modifier.fillMaxWidth().weight(1f).clip(MaterialTheme.shapes.large)
                .background(MaterialTheme.colorScheme.surfaceContainerLow)) {
                if (count == 0) {
                    Text("Нет точек для этой выборки", Modifier.align(Alignment.Center))
                } else {
                    MapCanvas(state, cloud, settings.space, rankHeight, camera, palette, visible)
                }
                if (state.loading) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        }
    }
    val panel: @Composable (Modifier) -> Unit = { modifier ->
        Column(modifier.padding(horizontal = 12.dp)) {
            Row(
                Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(vertical = 8.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp), verticalAlignment = Alignment.CenterVertically,
            ) {
                SegmentedOptionBar(
                    MapPanel.entries.filter { searchEnabled || it != MapPanel.SEARCH }, state.panel, { it.title },
                    { state.panel = it },
                )
                if (state.discovering || state.searching) CircularProgressIndicator(Modifier.size(18.dp), strokeWidth = 2.dp)
            }
            key(state.panel) {
                when (state.panel) {
                    MapPanel.DETAILS -> MapDetails(state, cloud, mode, settings, refresh)
                    MapPanel.SEARCH -> SearchPanel(state, cloud)
                    MapPanel.CONCEPTS -> ConceptsPanel(state, cloud, settings, update)
                }
            }
        }
    }
    BoxWithConstraints(Modifier.fillMaxSize()) {
        if (maxWidth >= 740.dp || (maxWidth > maxHeight && maxWidth >= 560.dp)) {
            Row(Modifier.fillMaxSize()) {
                map(Modifier.weight(1.2f).fillMaxHeight())
                panel(Modifier.weight(1f).fillMaxHeight())
            }
        } else {
            val mapHeight = maxHeight * when {
                state.panel == MapPanel.DETAILS -> 0.54f
                cloud == null -> 0.22f
                else -> 0.42f
            }
            Column(Modifier.fillMaxSize()) {
                map(Modifier.fillMaxWidth().height(mapHeight))
                panel(Modifier.fillMaxWidth().weight(1f))
            }
        }
    }
}

private class PointPalette(val colors: IntArray, val highlights: IntArray)

@Composable
private fun pointColors(state: MapSession, cloud: PointCloud, mode: MapColor): PointPalette {
    val sem = LocalSemanticColors.current
    val fallback = MaterialTheme.colorScheme.onSurfaceVariant.copy(alpha = 0.26f)
    val ratings = remember(cloud) { mutableStateMapOf<InspectedImage.Identity, String>() }
    val fetchRatings = mode == MapColor.RATING && !state.sfw
    LaunchedEffect(cloud, fetchRatings) {
        if (!fetchRatings) return@LaunchedEffect
        try {
            val missing = cloud.rows.asSequence().filter { it.rating == null }
                .mapNotNull { it.image() }.filterNot { ratings.containsKey(it.identity) }
            for (chunk in missing.chunked(400)) {
                ratings.putAll(lookupCollectionRatings(state.client, chunk, generalOnly = false))
            }
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (!state.app.handleUnauthorizedIfCurrent(state.client, e)) {
                state.app.showToast("Не удалось загрузить все рейтинги.", isError = true)
            }
        }
    }
    val discovery = state.discovery
    val cluster = state.cluster
    val matches = state.matches
    val groups = remember(discovery) {
        buildMap<String, Int> {
            if (discovery == null) return@buildMap
            discovery.axes.forEachIndexed { index, axis ->
                (axis.positive + axis.negative).forEach { putIfAbsent(it.md5, index) }
            }
            discovery.blindSpots.forEachIndexed { index, spot ->
                spot.exemplars.forEach { put(it.md5, discovery.axes.size + index) }
            }
        }
    }
    val ratingSnapshot = if (fetchRatings) ratings.toMap() else emptyMap()
    return remember(cloud, mode, sem, fallback, matches, groups, cluster, ratingSnapshot) {
        val scale = IntArray(201) {
            val color = if (it < 100) lerp(sem.negative, sem.warning, it / 100f)
                else lerp(sem.warning, sem.positive, (it - 100) / 100f)
            color.copy(alpha = 0.88f).toArgb()
        }
        val similarity = IntArray(101) {
            val color = if (it < 80) lerp(sem.purple, sem.info, it / 80f)
                else lerp(sem.info, sem.warning, (it - 80) / 20f)
            color.copy(alpha = 0.16f + 0.0084f * it).toArgb()
        }
        val top = when (mode) {
            MapColor.SEMANTIC -> matches?.top?.map { it.md5 }?.toSet().orEmpty()
            MapColor.CLUSTER -> cluster ?: groups.keys
            else -> emptySet()
        }
        val highlights = mutableListOf<Int>()
        val muted = fallback.toArgb()
        val colors = IntArray(cloud.rows.size) { i ->
            val row = cloud.rows[i]
            if (row.md5 in top) highlights.add(i)
            when (mode) {
                MapColor.IMPORT -> if (row.importScore == null) muted else {
                    val delta = cloud.height[i] - cloud.thresholdHeight
                    val span = if (delta >= 0f) 10f - cloud.thresholdHeight else 10f + cloud.thresholdHeight
                    scale[(100 + 100 * delta / span.coerceAtLeast(0.5f)).toInt().coerceIn(scale.indices)]
                }
                MapColor.RANK -> if (row.rank == null) muted else scale[((cloud.rank[i] + 10) * 10).toInt()]
                MapColor.RATING -> {
                    val rating = row.rating ?: if (state.sfw) "general" else row.image()?.let { ratingSnapshot[it.identity] }
                    when (rating) {
                        "general" -> sem.positive
                        "sensitive" -> sem.info
                        "questionable" -> sem.warning
                        "explicit" -> sem.negative
                        else -> fallback
                    }.toArgb()
                }
                MapColor.LABEL -> when (row.label) {
                    1 -> sem.positive.toArgb()
                    0 -> sem.negative.toArgb()
                    else -> muted
                }
                MapColor.CLUSTER -> when {
                    cluster != null -> if (row.md5 in cluster) sem.purple.toArgb() else muted
                    else -> groups[row.md5]?.let { Color.hsv((it * 137.5f) % 360f, 0.74f, 0.83f).toArgb() } ?: muted
                }
                MapColor.SEMANTIC -> matches?.scores?.get(row.md5)?.let { similarity[(it * 100).toInt()] } ?: muted
            }
        }
        PointPalette(colors, highlights.toIntArray())
    }
}

private fun Offset.clampMapPan(side: Float, zoom: Float): Offset {
    val limit = side * 10f / 24f * (zoom - 1f).coerceAtLeast(0f)
    return Offset(x.coerceIn(-limit, limit), y.coerceIn(-limit, limit))
}

private class MapCamera {
    var yaw by mutableFloatStateOf(-0.58f)
    var pitch by mutableFloatStateOf(0.55f)
    var zoom by mutableFloatStateOf(1f)
    var pan by mutableStateOf(Offset.Zero)

    fun reset() {
        yaw = -0.58f
        pitch = 0.55f
        zoom = 1f
        pan = Offset.Zero
    }
}

// X and Y span the floor. Rotate that plane about Z before pitching the
// camera. Cache perspective coordinates and the far-to-near order across pans.
private class Projection(val cloud: PointCloud, val space: Boolean, rankHeight: Boolean) {
    val z = if (rankHeight) cloud.rank else cloud.height
    val px = FloatArray(z.size)
    val py = FloatArray(z.size)
    val perspective = FloatArray(z.size)
    val dotRadii = FloatArray(z.size)
    val order = LongArray(z.size)
    var center = Offset.Zero
    var scale = 1f
    private var yaw = Float.NaN
    private var pitch = Float.NaN
    private var cy = 1f
    private var sy = 0f
    private var cp = 1f
    private var sp = 0f

    fun update(camera: MapCamera, origin: Offset, side: Float) {
        center = origin + if (space) camera.pan else camera.pan.clampMapPan(side, camera.zoom)
        scale = side * camera.zoom / (if (space) 37f else 24f)
        if (yaw == camera.yaw && pitch == camera.pitch) return
        yaw = camera.yaw
        pitch = camera.pitch
        cy = cos(yaw)
        sy = sin(yaw)
        cp = cos(pitch)
        sp = sin(pitch)
        for (i in z.indices) {
            val x = cloud.x[i]
            val y = cloud.y[i]
            if (!space) {
                px[i] = x
                py[i] = -y
                perspective[i] = 1f
                order[i] = i.toLong()
                continue
            }
            val forward = sy * x + cy * y
            val distance = 52f + forward * cp - z[i] * sp
            val factor = 52f / distance
            px[i] = (cy * x - sy * y) * factor
            py[i] = -(forward * sp + z[i] * cp) * factor
            perspective[i] = factor
            // Positive perspective factors have the same ordering as their bit patterns.
            order[i] = (factor.toRawBits().toLong() shl 32) or i.toLong()
        }
        if (space) Arrays.sort(order)
    }

    fun project(x: Float, y: Float, z: Float): Offset {
        if (!space) return center + Offset(x, -y) * scale
        val forward = sy * x + cy * y
        val factor = scale * 52f / (52f + forward * cp - z * sp)
        return center + Offset(cy * x - sy * y, -(forward * sp + z * cp)) * factor
    }

    fun point(i: Int) = center + Offset(px[i], py[i]) * scale

    fun hitTest(tap: Offset, radius: Float, size: IntSize): MapRow? {
        var nearest = -1
        var distance = radius * radius
        var front = -1
        var frontDistance = Float.POSITIVE_INFINITY
        for (i in dotRadii.indices) {
            val dot = dotRadii[i]
            if (dot <= 0f) continue
            val point = point(i)
            if (point.x !in 0f..size.width.toFloat() || point.y !in 0f..size.height.toFloat()) continue
            val squared = (point - tap).getDistanceSquared()
            if (squared <= distance) {
                nearest = i
                distance = squared
            }
            // Larger perspective factors are closer to the camera. Only an
            // actual intersection with the dot takes priority over proximity.
            if (space && squared <= dot * dot && (front < 0 || perspective[i] > perspective[front] ||
                    (perspective[i] == perspective[front] && squared < frontDistance))) {
                front = i
                frontDistance = squared
            }
        }
        return cloud.rows.getOrNull(if (front >= 0) front else nearest)
    }
}

@Composable
private fun MapCanvas(
    state: MapSession, cloud: PointCloud, space: Boolean, rankHeight: Boolean,
    camera: MapCamera, palette: PointPalette, visible: BooleanArray,
) {
    val projection = remember(cloud, space, rankHeight) { Projection(cloud, space, rankHeight) }
    val ink = MaterialTheme.colorScheme.onSurface
    val paper = MaterialTheme.colorScheme.surface
    val grid = MaterialTheme.colorScheme.outline
    val pointPaint = remember { Paint(Paint.ANTI_ALIAS_FLAG) }
    val outline = remember { Paint(Paint.ANTI_ALIAS_FLAG).apply { style = Paint.Style.STROKE } }
    val textPaint = remember { Paint(Paint.ANTI_ALIAS_FLAG).apply { textAlign = Paint.Align.CENTER } }
    val selected = state.selected
    val index = remember(cloud, selected) {
        if (selected == null) -1 else {
            val exact = cloud.rows.indexOfFirst {
                it.md5 == selected.md5 && it.imageId == selected.imageId && it.gallery.orEmpty() == selected.gallery
            }
            if (exact >= 0) exact else cloud.rows.indexOfFirst { it.md5 == selected.md5 }
        }
    }
    val label = selected?.let { "#${it.imageId}" }.orEmpty()
    val gestures = Modifier.pointerInput(projection) {
        awaitEachGesture {
            val down = awaitFirstDown(requireUnconsumed = false)
            var moving = false
            var multiple = false
            do {
                val event = awaitPointerEvent()
                val fingers = event.changes.count { it.pressed }
                if (fingers > 1) multiple = true
                val position = event.changes.first().position
                if (fingers == 0) {
                    if (!moving && !multiple) {
                        val row = projection.hitTest(position, 18.dp.toPx(), size)
                        val image = row?.image()
                        if (image != null) state.select(image) else state.clearSelection()
                    }
                    break
                }
                if (!moving && !multiple && (position - down.position).getDistance() <= viewConfiguration.touchSlop) continue
                moving = true
                val delta = event.calculatePan()
                if (fingers >= 2 || (!space && !multiple)) {
                    val anchor = event.calculateCentroid(useCurrent = false)
                    if (anchor.isSpecified) {
                        val next = (camera.zoom * event.calculateZoom()).coerceIn(0.5f, 25f)
                        val focus = anchor - Offset(size.width / 2f, size.height / 2f)
                        val side = minOf(size.width, size.height).toFloat()
                        val pan = if (space) camera.pan else camera.pan.clampMapPan(side, camera.zoom)
                        val moved = focus + delta + (pan - focus) * (next / camera.zoom)
                        camera.pan = if (space) moved else moved.clampMapPan(side, next)
                        camera.zoom = next
                    }
                } else if (!multiple) {
                    camera.yaw += delta.x / size.width * 4f
                    camera.pitch = (camera.pitch + delta.y / size.height * 3f).coerceIn(0.06f, 1.53f)
                }
                event.changes.forEach { it.consume() }
            } while (true)
        }
    }
    Canvas(
        Modifier.fillMaxSize().then(gestures).semantics {
            contentDescription = "Карта, точек ${visible.count { it }}. ${if (space) "Вращение одним пальцем." else ""} Масштаб двумя пальцами."
        },
    ) {
        projection.update(camera, center, size.minDimension)
        textPaint.textSize = 12.sp.toPx()
        textPaint.color = ink.toArgb()
        drawMapGrid(projection, grid, textPaint, rankHeight)
        val native = drawContext.canvas.nativeCanvas
        val radius = (when {
            cloud.rows.size > 12000 -> 1.5.dp
            cloud.rows.size > 2000 -> 2.dp
            else -> 2.8.dp
        }).toPx() * sqrt(camera.zoom).coerceIn(0.8f, 2f)
        outline.color = ink.toArgb()
        outline.strokeWidth = 1.dp.toPx()
        projection.dotRadii.fill(0f)
        for (key in projection.order) {
            val i = key.toInt()
            if (!visible[i]) continue
            val point = projection.point(i)
            if (point.x < -10 || point.y < -10 || point.x > size.width + 10 || point.y > size.height + 10) continue
            pointPaint.color = palette.colors[i]
            val dot = radius * projection.perspective[i]
            projection.dotRadii[i] = dot
            native.drawCircle(point.x, point.y, dot, pointPaint)
            if (cloud.rows[i].manualRating != null) native.drawCircle(point.x, point.y, dot, outline)
        }
        for (i in palette.highlights) {
            if (!visible[i]) continue
            val point = projection.point(i)
            val dot = radius + 1.dp.toPx()
            projection.dotRadii[i] = dot
            drawCircle(paper, radius + 2.dp.toPx(), point)
            drawCircle(Color(palette.colors[i]), dot, point)
            if (cloud.rows[i].manualRating != null) native.drawCircle(point.x, point.y, dot, outline)
        }
        if (index >= 0 && visible[index]) {
            val point = projection.point(index)
            if (space) {
                val base = projection.project(cloud.x[index], cloud.y[index], -10f)
                drawLine(ink.copy(alpha = 0.55f), base, point, 1.dp.toPx())
            }
            drawCircle(paper, radius + 6.dp.toPx(), point, style = Stroke(4.dp.toPx()))
            drawCircle(ink, radius + 6.dp.toPx(), point, style = Stroke(2.dp.toPx()))
            val half = textPaint.measureText(label) / 2 + 6.dp.toPx()
            val x = point.x.coerceIn(half, maxOf(half, size.width - half))
            val y = if (point.y < 42.dp.toPx()) point.y + 26.dp.toPx() else point.y - 26.dp.toPx()
            val height = textPaint.textSize * 0.85f
            pointPaint.color = ink.toArgb()
            native.drawRoundRect(x - half, y - height, x + half, y + height, height, height, pointPaint)
            textPaint.color = paper.toArgb()
            native.drawText(label, x, y + textPaint.textSize * 0.34f, textPaint)
        }
    }
}

private fun DrawScope.drawMapGrid(projection: Projection, grid: Color, paint: Paint, rankHeight: Boolean) {
    val space = projection.space
    val floor = if (space) -10f else 0f
    fun base(x: Float, y: Float) = projection.project(x, y, floor)
    fun caption(label: String, point: Offset) {
        val padding = paint.measureText(label) * 0.5f + 2.dp.toPx()
        val x = if (!space || point.x in 0f..size.width) {
            point.x.coerceIn(padding, maxOf(padding, size.width - padding))
        } else point.x
        val baseline = point.y + paint.textSize * 0.32f
        val top = 2.dp.toPx() - paint.ascent()
        val y = if (space) baseline else baseline.coerceIn(top, maxOf(top, size.height - paint.descent() - 2.dp.toPx()))
        drawContext.canvas.nativeCanvas.drawText(label, x, y, paint)
    }
    for (tick in -10..10 step 2) {
        val t = tick.toFloat()
        val color = grid.copy(alpha = if (tick == 0) 0.52f else 0.2f)
        drawLine(color, base(t, -10f), base(t, 10f), 0.8.dp.toPx())
        drawLine(color, base(-10f, t), base(10f, t), 0.8.dp.toPx())
    }
    caption(if (projection.cloud.xy) "X" else "Импорт", base(11f, 0f))
    caption(if (projection.cloud.xy) "Y" else "Ранг", base(0f, 11f))
    if (space) {
        drawLine(grid.copy(alpha = 0.65f), base(0f, 0f), projection.project(0f, 0f, 10f), 1.dp.toPx())
        caption(if (rankHeight) "Z · Ранг" else "Z · Импорт", projection.project(0f, 0f, 11.5f))
    } else {
        for (tick in -10..10 step 5) {
            val horizontal = base(tick.toFloat(), -11f)
            val vertical = base(-11f, tick.toFloat())
            if (horizontal.x in 0f..size.width) caption(tick.toString(), horizontal)
            if (vertical.y in 0f..size.height) caption(tick.toString(), vertical)
        }
    }
}

@Composable
private fun MapDetails(
    state: MapSession, cloud: PointCloud?, mode: MapColor, settings: MapSettings, refresh: () -> Unit,
) {
    val sem = LocalSemanticColors.current
    val focus = LocalFocusManager.current
    val selected = state.selected
    val row = selected?.let { cloud?.byHash?.get(it.md5) }
    var annotating by remember(selected?.identity) { mutableStateOf(false) }
    if (annotating && selected != null && !state.app.sfwReconcilePending) {
        val previous = row?.manualRating ?: if (settings.dataset == Dataset.MANUAL && row?.x != null && row.y != null) {
            ManualRating(row.x, row.y)
        } else null
        MapAnnotation(state, selected, previous, onDismiss = { annotating = false }) {
            annotating = false
            refresh()
        }
    }
    LazyColumn(
        verticalArrangement = Arrangement.spacedBy(10.dp),
        contentPadding = PaddingValues(bottom = 16.dp),
    ) {
        if (selected != null) {
            item {
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    RemoteImage(
                        state.app, selected.previewUrl, "Показать в инспекторе",
                        Modifier.size(72.dp).clip(MaterialTheme.shapes.medium).clickable { state.select(selected) },
                        200, ContentScale.Crop,
                    )
                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                        Text("#${selected.imageId}", style = MaterialTheme.typography.titleSmall)
                        if (row != null && cloud?.xy == true) Text("X ${metric(row.x)}   Y ${metric(row.y)}")
                        Text("Импорт ${metric(selected.modelScore)}   Ранг ${metric(selected.modelRank)}",
                            style = MaterialTheme.typography.bodySmall)
                        row?.category?.let { Text(recommendationTitles[it] ?: it, style = MaterialTheme.typography.labelMedium) }
                        row?.manualRating?.let {
                            Text("Вручную · X ${metric(it.x)}   Y ${metric(it.y)}", style = MaterialTheme.typography.bodySmall)
                        }
                    }
                    IconButton(onClick = { state.clearSelection() }) { Icon(Icons.Rounded.Close, "Снять выделение") }
                }
                if (state.app.hasXY) {
                    TextButton(onClick = { annotating = true }) { Text("Открыть в разметке") }
                }
            }
        }
        item {
            Row(verticalAlignment = Alignment.CenterVertically) {
                OutlinedTextField(
                    state.queryDraft, { state.queryDraft = it.take(state.queryLimit) },
                    label = { Text("Запрос Monbooru") },
                    singleLine = true, modifier = Modifier.weight(1f),
                )
                IconButton(onClick = {
                    focus.clearFocus()
                    state.query = state.queryDraft.trim()
                    refresh()
                }) { Icon(Icons.Rounded.Search, "Применить запрос Monbooru") }
            }
        }
        if (cloud == null) return@LazyColumn
        item {
            OutlinedTextField(
                state.searchText, { state.searchText = it }, label = { Text("ID или MD5 на карте") },
                singleLine = true, modifier = Modifier.fillMaxWidth(),
            )
            MapMenu(recommendationTitles.getValue(state.category), recommendationTitles.keys.toList(),
                { recommendationTitles.getValue(it) }) { state.category = it }
        }
        item {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                state.error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                cloud.warning?.let { Text(it, color = sem.warning) }
                cloud.threshold?.let {
                    Text("Порог импорта ${metric(it)}", style = MaterialTheme.typography.bodySmall)
                }
                cloud.uncertainty?.takeIf { it.size == 2 }?.let {
                    Text("Зона сомнения ${metric(it[0])} … ${metric(it[1])}", style = MaterialTheme.typography.bodySmall)
                }
                if (cloud.hasManualRatings) Text("Обводка · есть ручная оценка", style = MaterialTheme.typography.bodySmall)
                if (!state.loading && !cloud.hasImport && mode == MapColor.IMPORT) {
                    Text("Для этих точек нет оценок импорта.", color = sem.warning)
                }
                Text("${cloud.titles.styleAxisTitle}    ${cloud.titles.qualityAxisTitle}",
                    style = MaterialTheme.typography.titleSmall)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    val keys = when (mode) {
                        MapColor.RATING -> listOf(
                            "Общий" to sem.positive, "Чувствительный" to sem.info,
                            "Сомнительный" to sem.warning, "Откровенный" to sem.negative,
                        )
                        MapColor.LABEL -> listOf("Импорт" to sem.positive, "Отклонено" to sem.negative)
                        MapColor.SEMANTIC -> listOf("Низкое" to sem.purple, "Среднее" to sem.info, "Высокое" to sem.warning)
                        MapColor.CLUSTER -> listOf("Примеры концептов" to sem.purple)
                        MapColor.IMPORT -> listOf("Ниже порога" to sem.negative, "Порог" to sem.warning, "Выше порога" to sem.positive)
                        MapColor.RANK -> listOf("−10" to sem.negative, "0" to sem.warning, "+10" to sem.positive)
                    }
                    keys.forEach { (text, color) ->
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Canvas(Modifier.size(12.dp)) { drawCircle(color) }
                            Text(text, Modifier.padding(start = 4.dp), style = MaterialTheme.typography.labelSmall)
                        }
                    }
                    MetricPill("Нет данных", monospaced = false)
                }
                if (selected == null) {
                    Text(
                        if (settings.space) "Вращайте карту одним пальцем, сдвигайте и масштабируйте двумя. Коснитесь точки для просмотра."
                        else "Сдвигайте карту одним пальцем, масштабируйте двумя. Коснитесь точки для просмотра.",
                        color = MaterialTheme.colorScheme.onSurfaceVariant, style = MaterialTheme.typography.bodySmall,
                    )
                }
            }
        }
    }
}

@Composable
private fun MapAnnotation(
    state: MapSession, image: InspectedImage, previous: ManualRating?, onDismiss: () -> Unit, onSaved: () -> Unit,
) {
    // The queue screen starts with /api/random. Keep a single-image annotation
    // attached to the selected identity without changing the server's queue.
    val scope = rememberCoroutineScope()
    var xText by remember { mutableStateOf(previous?.x?.toString().orEmpty()) }
    var yText by remember { mutableStateOf(previous?.y?.toString().orEmpty()) }
    val x = xText.auditCoordinate()
    val y = yText.auditCoordinate()
    var saving by remember { mutableStateOf(false) }
    var error by remember { mutableStateOf<String?>(null) }
    fun save(point: ManualRating, continueQueue: Boolean) {
        if (saving || state.app.client !== state.client || state.nonce != state.app.sfwNonce) return
        saving = true
        error = null
        scope.launch {
            try {
                val entry = buildJsonObject {
                    put("image_id", image.imageId)
                    put("md5", image.md5)
                    put("x", point.x)
                    put("y", point.y)
                    if (previous == null) put("expected_unrated", true)
                    else putJsonObject("previous") {
                        put("x", previous.x)
                        put("y", previous.y)
                    }
                }
                val path = if (previous == null) "/api/rating" else "/api/map/ratings"
                val body = if (previous == null) entry else buildJsonObject { putJsonArray("entries") { add(entry) } }
                val query = if (state.sfw) listOf("sfw" to "1") else emptyList()
                state.client.post<JsonObject, JsonObject>(path, body, query)
                if (state.app.client !== state.client || state.nonce != state.app.sfwNonce) return@launch
                onSaved()
                if (continueQueue) state.app.selectSection(AppSection.ANNOTATION)
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                state.app.handleUnauthorizedIfCurrent(state.client, e)
                error = e.message ?: "Не удалось сохранить оценку."
            } finally {
                saving = false
            }
        }
    }
    val point = if (x != null && y != null) ManualRating(x, y) else null
    val enabled = !saving && point != null && point != previous
    AlertDialog(
        onDismissRequest = { if (!saving) onDismiss() },
        title = { Text("Разметка #${image.imageId}") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                ZoomableRemoteImage(
                    state.app, image.originalUrl ?: image.previewUrl, "Изображение #${image.imageId}",
                    Modifier.fillMaxWidth().height(220.dp),
                )
                Text("Значения от −10 до +10")
                OutlinedTextField(xText, { xText = it }, label = { Text(state.axes.styleAxisTitle) },
                    singleLine = true, enabled = !saving, isError = xText.isNotEmpty() && x == null)
                OutlinedTextField(yText, { yText = it }, label = { Text(state.axes.qualityAxisTitle) },
                    singleLine = true, enabled = !saving, isError = yText.isNotEmpty() && y == null)
                error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                TextButton(onClick = { if (point != null) save(point, true) }, enabled = enabled) {
                    Text("Сохранить и перейти к очереди")
                }
            }
        },
        confirmButton = {
            TextButton(onClick = { if (point != null) save(point, false) }, enabled = enabled) { Text("Сохранить") }
        },
        dismissButton = { TextButton(onClick = onDismiss, enabled = !saving) { Text("Отмена") } },
    )
}

@Composable
private fun SearchPanel(state: MapSession, cloud: PointCloud?) {
    val focus = LocalFocusManager.current
    val results = state.matches
    var vocabularyError by remember { mutableStateOf<String?>(null) }
    if (state.showVocabulary && state.vocabulary == null) {
        LaunchedEffect(state) {
            vocabularyError = null
            try {
                val response = state.client.get<Vocabulary>("/api/search/taste-vocabulary")
                check(response.available && response.concepts.isNotEmpty()) { response.problem ?: "Словарь пуст." }
                state.vocabulary = response
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                state.app.handleUnauthorizedIfCurrent(state.client, e)
                vocabularyError = e.message ?: "Не удалось загрузить словарь."
            }
        }
    }
    LazyColumn(
        Modifier.fillMaxSize().imePadding(), verticalArrangement = Arrangement.spacedBy(8.dp),
        contentPadding = PaddingValues(bottom = 16.dp),
    ) {
        item {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                OutlinedTextField(
                    value = state.positive,
                    onValueChange = { state.invalidateSearch(); state.positive = it.take(1024) },
                    label = { Text("Найти · SigLIP 2") },
                    singleLine = true, modifier = Modifier.weight(1f),
                )
                FilledIconButton(
                    enabled = state.positive.isNotBlank() && !state.searching && cloud?.rows?.isEmpty() != true,
                    onClick = { focus.clearFocus(); state.search() },
                ) { Icon(Icons.Rounded.Search, "Найти") }
            }
        }
        if (cloud == null || results?.global == true) item {
            Text(if (results?.global == true) "Результаты по всем доступным изображениям"
                else "Карта недоступна. Поиск по всем доступным изображениям.", style = MaterialTheme.typography.bodySmall)
        }
        if (state.searching) item { LinearProgressIndicator(Modifier.fillMaxWidth()) }
        state.searchError?.let { issue -> item { Text(issue, color = MaterialTheme.colorScheme.error) } }
        if (results != null) {
            item {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    MetricPill("Оценено ${results.scores.size}")
                    Spacer(Modifier.weight(1f))
                    TextButton(onClick = { state.invalidateSearch() }) { Text("Сбросить") }
                }
                ImageStrip(state, cloud, results.top, ranked = true)
            }
        }
        item {
            OutlinedTextField(
                value = state.negative, onValueChange = { state.invalidateSearch(); state.negative = it.take(1024) },
                label = { Text("Исключить") }, modifier = Modifier.fillMaxWidth(), singleLine = true,
            )
            if (state.negative.isNotBlank()) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Вес ${metric(state.weight.toDouble())}", style = MaterialTheme.typography.labelMedium)
                    Slider(
                        value = state.weight, onValueChange = { state.invalidateSearch(); state.weight = it },
                        valueRange = 0f..2f, steps = 19, modifier = Modifier.weight(1f).padding(start = 10.dp),
                    )
                }
            }
        }
        item {
            FilterChip(
                selected = state.showVocabulary, onClick = { state.showVocabulary = !state.showVocabulary },
                label = { Text("Словарь вкуса") },
            )
            if (state.showVocabulary) {
                val vocabulary = state.vocabulary
                when {
                    vocabularyError != null -> Text(vocabularyError.orEmpty(), color = MaterialTheme.colorScheme.error)
                    vocabulary == null -> LinearProgressIndicator(Modifier.fillMaxWidth())
                    else -> LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        items(vocabulary.concepts) { pair ->
                            SuggestionChip(
                                onClick = {
                                    state.invalidateSearch()
                                    state.positive = pair.positive
                                    state.negative = pair.negative
                                    focus.clearFocus()
                                },
                                label = {
                                    Column(Modifier.padding(vertical = 6.dp)) {
                                        Text("+ ${pair.positive}")
                                        Text("− ${pair.negative}")
                                    }
                                },
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ConceptsPanel(
    state: MapSession, cloud: PointCloud?, settings: MapSettings, update: (MapSettings) -> Unit,
) {
    val axes = buildMap {
        put("import", "Импорт")
        if (cloud?.hasRank == true || state.app.config?.hasRank == true) put("rank", "Ранг")
        if (state.xy) {
            put("x", state.axes.styleAxisTitle)
            put("y", state.axes.qualityAxisTitle)
            put("x-y", "X − Y")
        }
    }
    val axis = settings.axis.takeIf { it in axes } ?: "import"
    val result = state.discovery
    LazyColumn(
        Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(10.dp),
        contentPadding = PaddingValues(bottom = 16.dp),
    ) {
        item {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                MapMenu(axes.getValue(axis), axes.keys.toList(), { axes.getValue(it) }, !state.discovering) {
                    state.resetConcepts()
                    update(settings.copy(axis = it))
                }
                MapMenu("Осей · ${settings.count}", conceptCounts, { it.toString() }, !state.discovering) {
                    state.resetConcepts()
                    update(settings.copy(count = it))
                }
                Button(onClick = { state.discover(axis, settings.count) }, enabled = !state.discovering) {
                    Text("Найти концепты")
                }
            }
            if (state.discovering) LinearProgressIndicator(Modifier.fillMaxWidth())
            state.discoveryError?.let { Text(it, color = MaterialTheme.colorScheme.error) }
            if (result != null) {
                Text("Изображений ${result.analyzed} · Осей ${result.axes.size} · Слепых зон ${result.blindSpots.size}",
                    style = MaterialTheme.typography.bodySmall)
                Text("R² ${metric(result.r2)}", style = MaterialTheme.typography.bodySmall)
                result.problem?.let { Text(it, color = LocalSemanticColors.current.warning) }
                if (result.axes.isEmpty()) Text("Устойчивых осей не найдено.")
                if (state.app.config?.similarityEnabled != false && result.axes.any { it.steerable }) {
                    MapMenu("Поиск по оси · ${state.gallery}", listOf("streaming", "default"), { it }) {
                        if (state.gallery != it) state.resetDirection()
                        state.gallery = it
                    }
                }
            }
        }
        if (result != null) {
            items(result.axes, key = { it.id }) { concept ->
                Surface(shape = MaterialTheme.shapes.large, color = MaterialTheme.colorScheme.surfaceContainerLow) {
                    Column(Modifier.fillMaxWidth().padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            Text("Ось ${concept.index}", style = MaterialTheme.typography.titleSmall)
                            MetricPill("${metric(concept.variance * 100)} %")
                            MetricPill("ρ ${metric(concept.correlation)}")
                        }
                        ConceptDirection(state, cloud, concept, 1)
                        HorizontalDivider()
                        ConceptDirection(state, cloud, concept, -1)
                    }
                }
            }
            if (result.blindSpots.isNotEmpty()) {
                item { Text("Слепые зоны модели", style = MaterialTheme.typography.titleMedium) }
                items(result.blindSpots) { spot ->
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        TextButton(onClick = { state.highlight(spot.exemplars) }) {
                            Text("Кластер ${spot.id} · ${spot.count} изображений · MAE ${metric(spot.mae)}")
                        }
                        Text(
                            (if (spot.replicated) "Подтверждён" else "Не подтверждён") +
                                " · Общая MAE ${metric(spot.overallMae)} · Проверочная MAE ${metric(spot.evalMae)}",
                            style = MaterialTheme.typography.bodySmall,
                        )
                        ImageStrip(state, cloud, spot.exemplars)
                    }
                }
            }
        }
    }
}

@Composable
private fun ConceptDirection(state: MapSession, cloud: PointCloud?, concept: Concept, sign: Int) {
    val positive = sign == 1
    val tags = if (positive) concept.positiveTags else concept.negativeTags
    val items = if (positive) concept.positive else concept.negative
    val symbol = if (positive) "+" else "−"
    val direction = state.direction?.takeIf { it.id == concept.id && it.direction == sign }
    val results = state.directionRows
    if (concept.status == "verified_tags" && tags.isNotEmpty()) {
        Text(tags.joinToString(" · ") { it.tag }, style = MaterialTheme.typography.labelMedium)
    }
    Row(verticalAlignment = Alignment.CenterVertically) {
        TextButton(onClick = { state.highlight(items) }, enabled = items.isNotEmpty()) { Text("На карте $symbol") }
        if (concept.steerable && state.app.config?.similarityEnabled != false) {
            TextButton(
                onClick = { state.searchAxis(concept.id, sign) },
                enabled = direction == null || results != null || state.directionError != null,
            ) { Text("Искать $symbol") }
        }
    }
    ImageStrip(state, cloud, items)
    if (direction != null) {
        when {
            state.directionError != null -> Text(state.directionError.orEmpty(), color = MaterialTheme.colorScheme.error)
            results == null -> LinearProgressIndicator(Modifier.fillMaxWidth())
            results.isEmpty() -> Text("Совпадений нет.")
            else -> {
                val matched = remember(cloud, results) {
                    val hashes = state.highlightHashes(results)
                    cloud?.rows?.count { it.md5 in hashes } ?: 0
                }
                TextButton(onClick = { state.highlight(results) }) { Text("${direction.gallery} · $matched на карте") }
                ImageStrip(state, cloud, results, ranked = true)
            }
        }
    }
}

@Composable
private fun ImageStrip(state: MapSession, cloud: PointCloud?, rows: List<MapRow>, ranked: Boolean = false) {
    val candidates = remember(rows, cloud) {
        rows.mapNotNull { item ->
            val point = cloud?.byHash?.get(item.md5)
            val row = if (item.imageId == null) point ?: item else item
            if (state.sfw && row.rating != null && row.rating != "general") return@mapNotNull null
            val image = row.image()?.copy(
                modelScore = point?.importScore ?: row.importScore,
                modelRank = point?.rank ?: row.rank, label = point?.label ?: row.label,
            ) ?: return@mapNotNull null
            image to (item.similarity ?: item.projection)
        }
    }
    var ratings by remember(candidates) { mutableStateOf<Map<InspectedImage.Identity, String>?>(null) }
    var failed by remember(candidates) { mutableStateOf(false) }
    var retry by remember(candidates) { mutableIntStateOf(0) }
    if (state.sfw) {
        LaunchedEffect(candidates, retry) {
            failed = false
            try {
                ratings = lookupCollectionRatings(state.client, candidates.map { it.first }.filter { it.rating == null }, true)
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                state.app.handleUnauthorizedIfCurrent(state.client, e)
                failed = true
            }
        }
    }
    val visible = remember(candidates, ratings) {
        if (!state.sfw) candidates else candidates.mapNotNull { (image, value) ->
            if (image.rating == "general" || ratings?.get(image.identity) == "general") {
                image.copy(rating = "general", sfwVerified = true) to value
            } else null
        }
    }
    when {
        failed -> TextButton(onClick = { retry++ }) { Text("Повторить проверку SFW") }
        state.sfw && ratings == null -> LinearProgressIndicator(Modifier.fillMaxWidth())
        visible.isEmpty() -> Text("Нет доступных примеров", style = MaterialTheme.typography.bodySmall)
        else -> LazyRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            items(visible.size) { i ->
                val (image, value) = visible[i]
                val shape = MaterialTheme.shapes.medium
                val selected = state.selected?.identity == image.identity
                Column(
                    Modifier.clip(shape)
                        .then(if (selected) Modifier.border(2.dp, MaterialTheme.colorScheme.primary, shape) else Modifier)
                        .clickable { state.select(image) }.padding(4.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                ) {
                    RemoteImage(
                        state.app, image.previewUrl, "Изображение #${image.imageId}",
                        Modifier.size(78.dp).clip(MaterialTheme.shapes.small), 200, ContentScale.Crop,
                    )
                    val prefix = if (ranked) "${i + 1} · " else ""
                    Text(prefix + metric(value), style = MaterialTheme.typography.labelSmall)
                }
            }
        }
    }
}
