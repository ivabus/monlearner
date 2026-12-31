package dev.ivabus.monlearner.ui.screens.collection

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.BarChart
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.SwapVert
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.StringOrNumberSerializer
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.EmptyStateView
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.RemoteImage
import dev.ivabus.monlearner.ui.components.SegmentedOptionBar
import dev.ivabus.monlearner.ui.screens.audit.AuditRatingDialog
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.putJsonArray
import kotlinx.serialization.json.putJsonObject
import java.util.Locale
import kotlin.math.roundToInt

@Serializable
private data class AxisRating(
    @SerialName("image_id") @Serializable(with = StringOrNumberSerializer::class)
    val imageId: String,
    val md5: String,
    val x: Double,
    val y: Double,
    val rating: String? = null,
    val gallery: String? = null,
) {
    fun image() = InspectedImage(
        md5 = md5, imageId = imageId, gallery = gallery.orEmpty(), rating = rating,
        previewUrl = "/api/map/thumbnail/$imageId/$md5",
        originalUrl = "/api/map/image/$imageId/$md5",
        sfwVerified = rating == "general",
    )
}

@Serializable
private data class AxisResponse(val ratings: List<AxisRating>, val warning: String? = null)

@Composable
fun AxisScreen(appState: AppState) {
    if (!appState.hasXY) {
        EmptyStateView("Для просмотра осей нужна модель X/Y", Icons.Rounded.BarChart)
        return
    }
    if (appState.isTogglingSfw) {
        LoadingStateView("Изменение режима SFW…")
        return
    }
    var revision by remember { mutableIntStateOf(0) }
    val client = appState.client
    val sfw = appState.sfw
    val nonce = appState.sfwNonce
    val filters = remember(client, nonce, sfw) { AxisFilters() }
    key(client, nonce, sfw, revision) {
        var response by remember { mutableStateOf<AxisResponse?>(null) }
        var error by remember { mutableStateOf<String?>(null) }
        val refresh = { revision += 1 }
        val query = if (sfw) listOf("sfw" to "1") else emptyList()
        val scope = rememberCoroutineScope()
        var editing by remember { mutableStateOf<AxisRating?>(null) }
        LaunchedEffect(Unit) {
            try {
                response = withContext(Dispatchers.Default) {
                    val data = client.get<AxisResponse>("/api/map", query)
                    data.copy(ratings = data.ratings.filter {
                        it.x.isFinite() && it.y.isFinite() && (!sfw || it.rating == null || it.rating == "general")
                    })
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                appState.handleUnauthorizedIfCurrent(client, e)
                error = e.message ?: "Не удалось загрузить оценки."
            }
        }
        val data = response
        when {
            error != null -> ErrorStateView(error.orEmpty(), refresh)
            data == null -> LoadingStateView("Загрузка оценок…")
            data.ratings.isEmpty() -> EmptyStateView(
                "Нет ручных оценок", Icons.Rounded.BarChart, message = data.warning,
                actionLabel = "Обновить", onAction = refresh,
            )
            else -> AxisExplorer(appState, data, filters, refresh) { editing = it }
        }
        editing?.let { row ->
            var saving by remember(row) { mutableStateOf(false) }
            var failure by remember(row) { mutableStateOf<String?>(null) }
            AuditRatingDialog(
                row.imageId, appState.axes, row.x, row.y, saving,
                onDismiss = { editing = null }, failure = failure,
                onSave = { x, y ->
                    if (!saving) {
                        saving = true
                        failure = null
                        scope.launch {
                            try {
                                client.post<JsonObject, JsonObject>("/api/rating-edit", row.editRequest(x, y), query)
                                if (appState.client !== client || appState.sfwNonce != nonce) return@launch
                                response = response?.let { old ->
                                    old.copy(ratings = old.ratings.map { if (it == row) it.copy(x = x, y = y) else it })
                                }
                                if (appState.inspectedImage?.identity == row.image().identity) appState.refreshInspector()
                                editing = null
                            } catch (e: Exception) {
                                if (e is CancellationException) throw e
                                appState.handleUnauthorizedIfCurrent(client, e)
                                failure = e.message ?: "Не удалось сохранить оценку."
                            } finally {
                                saving = false
                            }
                        }
                    }
                },
            )
        }
    }
}

private fun AxisRating.editRequest(newX: Double, newY: Double) = buildJsonObject {
    putJsonArray("entries") {
        add(buildJsonObject {
            put("image_id", imageId)
            put("md5", md5)
            put("gallery", gallery.orEmpty())
            // rating-edit compares the entry coordinates before applying changes.
            put("x", x)
            put("y", y)
            put("expected_x", x)
            put("expected_y", y)
            putJsonObject("changes") {
                put("x", newX)
                put("y", newY)
            }
        })
    }
}

private enum class AxisMode(val title: String, val limit: Int = 10) {
    X("X"), Y("Y"), DIFFERENCE("X − Y", 20);

    fun value(row: AxisRating) = when (this) {
        X -> row.x
        Y -> row.y
        DIFFERENCE -> row.x - row.y
    }

    val fullRange get() = -limit.toFloat()..limit.toFloat()
}

private class AxisFilters {
    var mode by mutableStateOf(AxisMode.X)
    var descending by mutableStateOf(true)
    var search by mutableStateOf("")
    val ranges = mutableStateMapOf<AxisMode, AxisSelection>()
}

private fun axisNumber(value: Number) = String.format(Locale.US, "%+.2f", value.toDouble())

// Use signed half-unit bins so X − Y can span the full interval [-20, 20].
private fun axisBin(value: Double) = (value * 2).roundToInt()

private data class AxisSelection(val range: ClosedFloatingPointRange<Float>, val bin: Int? = null) {
    operator fun contains(value: Double) = if (bin != null) axisBin(value) == bin else value.toFloat() in range
}

@Composable
private fun AxisExplorer(
    appState: AppState, data: AxisResponse, filters: AxisFilters, refresh: () -> Unit, edit: (AxisRating) -> Unit,
) {
    val axes = appState.axes
    val haptic = LocalHapticFeedback.current
    val colors = LocalSemanticColors.current
    val mode = filters.mode
    val descending = filters.descending
    val ranges = filters.ranges.toMap()
    val search = filters.search.trim().lowercase().removePrefix("#").removePrefix("md5:").trim()
    val sorted = remember(data, mode, descending) {
        val ascending = data.ratings.sortedBy { mode.value(it) }
        if (descending) ascending.asReversed() else ascending
    }
    val matching = remember(sorted, search) {
        if (search.isEmpty()) sorted else sorted.filter { it.imageId.contains(search) || it.md5.contains(search, true) }
    }
    val filtered = remember(matching, ranges) {
        matching.filter { row -> ranges.all { (axis, selection) -> axis.value(row) in selection } }
    }
    val checked = remember { mutableStateMapOf<InspectedImage.Identity, String>() }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.fillMaxWidth()) {
            MetricPill("${filtered.size} из ${data.ratings.size}")
            Spacer(Modifier.weight(1f))
            TextButton(
                enabled = ranges.isNotEmpty() || filters.search.isNotEmpty(),
                onClick = { filters.ranges.clear(); filters.search = "" },
            ) { Text("Сбросить") }
            IconButton(onClick = refresh) { Icon(Icons.Rounded.Refresh, "Обновить") }
        }
        data.warning?.let { Text(it, color = colors.warning) }
        OutlinedTextField(
            filters.search, { filters.search = it }, label = { Text("ID или MD5") },
            singleLine = true, modifier = Modifier.fillMaxWidth(),
        )
        Row(
            Modifier.horizontalScroll(rememberScrollState()),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
            SegmentedOptionBar(AxisMode.entries, mode, { it.title }, { filters.mode = it })
            TextButton(onClick = {
                filters.descending = !descending
                haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            }) {
                Icon(Icons.Rounded.SwapVert, null)
                Text(if (descending) "По убыванию" else "По возрастанию")
            }
        }
        for (axis in AxisMode.entries) {
            if (axis == AxisMode.DIFFERENCE && mode != axis && axis !in ranges) continue
            val (title, tint) = when (axis) {
                AxisMode.X -> axes.styleAxisTitle to colors.info
                AxisMode.Y -> axes.qualityAxisTitle to colors.purple
                AxisMode.DIFFERENCE -> axis.title to MaterialTheme.colorScheme.primary
            }
            // Keep each histogram independent of its own selection.
            val other = ranges - axis
            val bins = remember(matching, axis, other) {
                val counts = IntArray(axis.limit * 4 + 1)
                for (row in matching) {
                    if (other.all { (key, selection) -> key.value(row) in selection }) {
                        val index = axisBin(axis.value(row)) + counts.size / 2
                        counts[index.coerceIn(counts.indices)]++
                    }
                }
                counts
            }
            AxisChart(title, axis, bins, ranges[axis] ?: AxisSelection(axis.fullRange), tint) {
                if (it.range == axis.fullRange) filters.ranges.remove(axis) else filters.ranges[axis] = it
            }
        }
        if (filtered.isEmpty()) {
            Text("По этим фильтрам нет изображений.", color = MaterialTheme.colorScheme.onSurfaceVariant)
        } else {
            key(mode, descending, ranges, search) { AxisStrip(appState, filtered, checked, edit) }
        }
    }
}

@Composable
private fun AxisChart(
    title: String,
    axis: AxisMode,
    bins: IntArray,
    selection: AxisSelection,
    tint: Color,
    setRange: (AxisSelection) -> Unit,
) {
    val range = selection.range
    val peak = bins.maxOrNull()?.coerceAtLeast(1) ?: 1
    val muted = MaterialTheme.colorScheme.outlineVariant
    val haptic = LocalHapticFeedback.current
    Surface(shape = MaterialTheme.shapes.large, color = MaterialTheme.colorScheme.surfaceContainerLow) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 14.dp, vertical = 10.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(title, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
                MetricPill("${axisNumber(range.start)} … ${axisNumber(range.endInclusive)}", tint = tint)
            }
            Canvas(
                Modifier.fillMaxWidth().padding(top = 12.dp).height(78.dp)
                    .semantics { contentDescription = "Распределение $title, максимум в столбце $peak" }
                    .pointerInput(axis) {
                        detectTapGestures { tap ->
                            val bin = (tap.x * bins.size / size.width).toInt().coerceIn(0, bins.lastIndex)
                            val signed = bin - bins.size / 2
                            val center = signed / 2f
                            val bounds = maxOf(axis.fullRange.start, center - 0.25f)..
                                minOf(axis.fullRange.endInclusive, center + 0.25f)
                            setRange(AxisSelection(bounds, signed))
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                        }
                    },
            ) {
                val slot = size.width / bins.size
                bins.forEachIndexed { index, count ->
                    if (count == 0) return@forEachIndexed
                    val height = maxOf(2.dp.toPx(), size.height * count / peak)
                    drawRoundRect(
                        if ((index / 2f - axis.limit) in range) tint else muted,
                        Offset(slot * (index + 0.1f), size.height - height),
                        Size(slot * 0.8f, height), cornerRadius = CornerRadius(2.dp.toPx()),
                    )
                }
            }
            RangeSlider(
                value = range, onValueChange = { setRange(AxisSelection(it)) }, valueRange = axis.fullRange,
                modifier = Modifier.fillMaxWidth().semantics { contentDescription = "Диапазон $title" },
            )
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                for (tick in -axis.limit..axis.limit step axis.limit / 2) {
                    Text(if (tick > 0) "+$tick" else tick.toString(), style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant)
                }
            }
        }
    }
}

@Composable
private fun AxisStrip(
    appState: AppState,
    rows: List<AxisRating>,
    checked: MutableMap<InspectedImage.Identity, String>,
    edit: (AxisRating) -> Unit,
) {
    val list = rememberLazyListState()
    val haptic = LocalHapticFeedback.current
    val client = appState.client
    val sfw = appState.sfw
    val nonce = appState.sfwNonce
    var failed by remember { mutableStateOf(false) }
    var retry by remember { mutableIntStateOf(0) }
    if (sfw) {
        LaunchedEffect(list, retry, rows) {
            snapshotFlow { list.firstVisibleItemIndex / 16 }.collectLatest { block ->
                val from = (block * 16 - 4).coerceIn(0, rows.size)
                val to = minOf(rows.size, block * 16 + 36)
                val pending = rows.subList(from, to).map { it.image() }
                    .filter { it.rating == null && !checked.containsKey(it.identity) }
                if (pending.isNotEmpty()) {
                    // Coalesce slider and fling updates before querying the gallery.
                    delay(120)
                    try {
                        val verified = lookupCollectionRatings(client, pending, generalOnly = true)
                        checked.putAll(verified)
                        failed = pending.any { !checked.containsKey(it.identity) }
                    } catch (e: Exception) {
                        if (e is CancellationException) throw e
                        appState.handleUnauthorizedIfCurrent(client, e)
                        failed = true
                    }
                }
            }
        }
    }
    if (failed) {
        TextButton(onClick = { retry++ }) { Text("Повторить проверку SFW") }
    }
    LazyRow(state = list, horizontalArrangement = Arrangement.spacedBy(10.dp)) {
        items(rows.size) { index ->
            val row = rows[index]
            val image = remember(row) { row.image() }
            val safe = image.sfwVerified || checked[image.identity] == "general"
            val allowed = !sfw || safe
            val selected = appState.inspectedImage?.identity == image.identity
            val shape = MaterialTheme.shapes.medium
            Column(
                Modifier.width(128.dp).clip(shape)
                    .then(if (selected) Modifier.border(2.dp, MaterialTheme.colorScheme.primary, shape) else Modifier)
                    .clickable(enabled = allowed) {
                        if (appState.sfwNonce == nonce && appState.selectedSection == AppSection.AXIS_VIEW) {
                            haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                            appState.inspect(if (sfw) image.copy(rating = "general", sfwVerified = true) else image)
                        }
                    }.padding(4.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                val thumb = Modifier.size(120.dp).clip(MaterialTheme.shapes.small)
                if (allowed) {
                    RemoteImage(appState, image.previewUrl, "Изображение #${row.imageId}", thumb, 240, ContentScale.Crop)
                } else {
                    Box(thumb.background(MaterialTheme.colorScheme.surfaceContainer), contentAlignment = Alignment.Center) {
                        Text("SFW", style = MaterialTheme.typography.labelSmall)
                    }
                }
                Text("X ${axisNumber(row.x)}  Y ${axisNumber(row.y)}", style = MaterialTheme.typography.labelMedium)
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("Δ ${axisNumber(row.x - row.y)}", style = MaterialTheme.typography.labelMedium)
                    IconButton(onClick = { edit(row) }, enabled = allowed) {
                        Icon(Icons.Rounded.Edit, "Изменить оценку #${row.imageId}")
                    }
                }
            }
        }
    }
}
