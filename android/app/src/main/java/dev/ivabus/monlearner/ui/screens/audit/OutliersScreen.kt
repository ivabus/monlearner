package dev.ivabus.monlearner.ui.screens.audit

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Edit
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.Axes
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.SfwConfig
import dev.ivabus.monlearner.core.model.StringOrNumberSerializer
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.*
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import dev.ivabus.monlearner.ui.theme.ScoreColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.*
import java.util.Locale
import kotlin.math.abs
import kotlin.math.hypot

// Shared by the four audit screens. Dispose pending requests and dialogs before a policy change.
@Composable
internal fun AuditScope(appState: AppState, needsXY: Boolean = false, content: @Composable () -> Unit) {
    when {
        appState.isTogglingSfw -> LoadingStateView()
        needsXY && !appState.hasXY -> EmptyStateView("Модель X/Y недоступна", Icons.Rounded.Info)
        else -> key(appState.client, appState.sfwNonce, appState.sfw) { content() }
    }
}

@Composable
internal fun <T : Any> AuditPreferences(
    appState: AppState,
    name: String,
    serializer: KSerializer<T>,
    fallback: T,
    content: @Composable (T, (T) -> Unit) -> Unit,
) {
    var value by remember(name) { mutableStateOf<T?>(null) }
    val scope = rememberCoroutineScope()
    LaunchedEffect(name) {
        value = try {
            appState.getPreferenceString(name)?.let { MonLearnerJson.decodeFromString(serializer, it) } ?: fallback
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            fallback
        }
    }
    val current = value
    if (current == null) LoadingStateView() else content(current) { updated ->
        value = updated
        scope.launch {
            try {
                appState.putPreferenceString(name, MonLearnerJson.encodeToString(serializer, updated))
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                appState.showToast("Не удалось сохранить настройки", isError = true)
            }
        }
    }
}

internal fun AppState.auditQuery() = if (sfw) listOf("sfw" to "1") else emptyList()

// Reports are filtered server-side and carry no individual rating:general flags.
internal suspend fun AppState.verifyAuditReport(nonce: Int) {
    if (sfw && nonce == sfwNonce && !isTogglingSfw) {
        val policy = client.get<SfwConfig>("/api/sfw")
        if (nonce == sfwNonce && !isTogglingSfw) {
            applySfwState(policy.sfw, policy.version ?: sfwVersion, policy.epoch ?: sfwEpoch)
            check(policy.sfw) { "Режим SFW изменился. Обновите результаты." }
        }
    }
    if (nonce != sfwNonce || isTogglingSfw) throw CancellationException()
}

internal fun Double.auditNumber() = String.format(Locale.US, "%.2f", this)

internal fun String.auditCoordinate() = trim().replace(',', '.').toDoubleOrNull()?.takeIf { it in -10.0..10.0 }

internal fun ratingEntry(id: String, md5: String, x: Double, y: Double) = buildJsonObject {
    put("image_id", id)
    put("md5", md5)
    put("x", x)
    put("y", y)
}

internal suspend fun AppState.editAuditRating(
    id: String, md5: String, x: Double, y: Double, newX: Double, newY: Double,
): Int {
    val body = buildJsonObject {
        putJsonArray("entries") {
            add(buildJsonObject {
                ratingEntry(id, md5, x, y).forEach { (k, v) -> put(k, v) }
                putJsonObject("changes") {
                    put("x", newX)
                    put("y", newY)
                }
            })
        }
    }
    val result = client.post<JsonObject, JsonObject>("/api/rating-edit", body, auditQuery())
    return result.getValue("count").jsonPrimitive.int
}

@Composable
internal fun AuditRatingDialog(
    id: String, axes: Axes, x: Double, y: Double, saving: Boolean,
    onDismiss: () -> Unit, onSave: (Double, Double) -> Unit,
    predictedX: Double? = null, predictedY: Double? = null,
    failure: String? = null,
) {
    var xText by remember { mutableStateOf(x.toString()) }
    var yText by remember { mutableStateOf(y.toString()) }
    val a = xText.auditCoordinate()
    val b = yText.auditCoordinate()
    AlertDialog(
        onDismissRequest = { if (!saving) onDismiss() },
        title = { Text("Оценка #$id") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Значения от −10 до +10")
                OutlinedTextField(xText, { xText = it }, label = { Text(axes.styleAxisTitle) },
                    singleLine = true, isError = a == null, enabled = !saving)
                OutlinedTextField(yText, { yText = it }, label = { Text(axes.qualityAxisTitle) },
                    singleLine = true, isError = b == null, enabled = !saving)
                if (predictedX != null && predictedY != null) {
                    TextButton(onClick = {
                        xText = predictedX.coerceIn(-10.0, 10.0).auditNumber()
                        yText = predictedY.coerceIn(-10.0, 10.0).auditNumber()
                    }, enabled = !saving) { Text("Подставить прогноз") }
                }
                if (failure != null) Text(failure, color = MaterialTheme.colorScheme.error)
            }
        },
        confirmButton = {
            TextButton(
                enabled = !saving && a != null && b != null && (a != x || b != y),
                onClick = { if (a != null && b != null) onSave(a, b) },
            ) { Text("Сохранить") }
        },
        dismissButton = { TextButton(onDismiss, enabled = !saving) { Text("Отмена") } },
    )
}

@Composable
internal fun AuditAxisPicker(axis: String, select: (String) -> Unit) {
    SegmentedOptionBar(listOf("both", "x", "y"), axis, { if (it == "both") "X и Y" else it.uppercase() }, select)
}

@Serializable
private data class OutlierFilters(
    val source: String = "oof",
    val label: Int = -1,
    val conflict: Boolean = false,
    val certain: Boolean = false,
    val axis: String = "both",
    val gap: Double = 0.0,
    val hideReviewed: Boolean = true,
)

@Serializable
private data class ImportRow(
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val id: String,
    val md5: String,
    val gallery: String,
    val label: Int,
    val predicted: Int,
    val score: Double,
    val distance: Double? = null,
    val uncertain: Boolean = false,
    @SerialName("arena_conflict") val conflict: Boolean = false,
    @SerialName("arena_elo") val elo: Double? = null,
    @SerialName("arena_matches") val matches: Int? = null,
) {
    val path get() = "$id/$md5"
    val key get() = "$gallery/$path"
    val decisionPath get() = "/api/import-outliers/decision/$path"
    val suffix get() = "$path?gallery=${MonLearnerApiClient.encodeQueryComponent(gallery)}"
    fun inspection(sfw: Boolean) = InspectedImage(
        md5, id, gallery, "/api/import-outliers/image/$suffix", "/api/similar/original/$suffix",
        elo = elo, matches = matches, modelScore = score, label = label, sfwVerified = sfw,
    )
}

private data class ImportDecision(val row: ImportRow, val approve: Boolean)

@Serializable
private data class ImportBucket(val scored: Int, val errors: List<ImportRow>)

@Serializable
private data class ImportSources(val oof: ImportBucket, @SerialName("final") val finalModel: ImportBucket)

@Serializable
private data class ImportReport(
    val sources: ImportSources, val threshold: Double, val total: Int, val skipped: Int = 0, val mode: String? = null,
    val modified: String? = null, val filename: String? = null,
)

@Serializable
private data class DecisionReply(val report: ImportReport? = null, val warning: String? = null)

@Serializable
private data class Prediction(val x: Double, val y: Double)

@Serializable
private data class XYRow(
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val id: String,
    val md5: String,
    val x: Double, val y: Double,
    val prediction: Prediction,
    val distance: Double,
) {
    val path get() = "$id/$md5"
    fun gap(axis: String) = when (axis) {
        "x" -> abs(x - prediction.x)
        "y" -> abs(y - prediction.y)
        else -> distance
    }
    fun inspection(sfw: Boolean) = InspectedImage(
        md5, id, "", "/api/map/image/$path", "/api/similar/original/$path", sfwVerified = sfw,
    )
}

@Serializable
private data class XYReport(
    val ratings: List<XYRow>,
    val axes: Axes,
    val total: Int,
    val skipped: Int = 0,
    @SerialName("oof_available") val hasOof: Boolean = false,
    @SerialName("prediction_source") val source: String,
    @SerialName("model_revision") val revision: String? = null,
    val problem: String? = null, val warning: String? = null,
)

@Composable
fun ImportOutliersScreen(appState: AppState) {
    AuditPreferences(appState, "audit.import.filters", OutlierFilters.serializer(), OutlierFilters()) { filters, change ->
        AuditScope(appState) {
            OutlierReport<ImportReport>(appState, load = { client, query ->
                client.get<ImportReport>("/api/import-outliers", query)
            }) { report, update, reload ->
                ImportResults(appState, report, filters, change, update, reload)
            }
        }
    }
}

@Composable
fun OutliersScreen(appState: AppState) {
    AuditPreferences(appState, "audit.xy.filters", OutlierFilters.serializer(), OutlierFilters()) { filters, change ->
        AuditScope(appState, needsXY = true) {
            OutlierReport<XYReport>(appState, filters.source, load = { client, query ->
                val first = client.get<XYReport>("/api/outliers", query + ("prediction" to filters.source))
                if (filters.source == "oof" && !first.hasOof) {
                    client.get<XYReport>("/api/outliers", query + ("prediction" to "final"))
                } else first
            }) { report, update, reload ->
                XYResults(appState, report, filters, change, update, reload)
            }
        }
    }
}

@Composable
private fun <T : Any> OutlierReport(
    appState: AppState, source: String? = null,
    load: suspend (MonLearnerApiClient, List<Pair<String, String>>) -> T,
    content: @Composable (T, (T) -> Unit, () -> Unit) -> Unit,
) {
    var revision by remember { mutableIntStateOf(0) }
    var report by remember(source, revision) { mutableStateOf<T?>(null) }
    var error by remember(source, revision) { mutableStateOf<String?>(null) }
    val nonce = appState.sfwNonce
    val client = appState.client
    LaunchedEffect(source, revision) {
        try {
            val query = appState.auditQuery()
            val result = withContext(Dispatchers.Default) { load(client, query) }
            appState.verifyAuditReport(nonce)
            report = result
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (appState.handleUnauthorizedIfCurrent(client, e)) return@LaunchedEffect
            error = e.message ?: "Не удалось получить отчёт"
        }
    }
    val loaded = report
    val failure = error
    when {
        failure != null -> ErrorStateView(failure, { revision++ })
        loaded == null -> LoadingStateView("Загрузка отчёта…")
        else -> content(loaded, { report = it }, { revision++ })
    }
}

private fun matches(query: String, id: String, md5: String) =
    query.isBlank() || id.contains(query) || md5.contains(query, ignoreCase = true)

@Composable
private fun reviewedRows(appState: AppState, scope: String) = remember(scope) {
    appState.getOrPutSfwSession("outliers.reviewed.$scope") { mutableStateMapOf<String, Boolean>() }
}

@Composable
private fun <T> filteredRows(
    source: List<T>, filters: OutlierFilters, search: String, reviewed: Map<String, Boolean>,
    filter: (String) -> List<T>,
): List<T>? {
    var rows by remember(source) { mutableStateOf<List<T>?>(null, referentialEqualityPolicy()) }
    LaunchedEffect(source, filters, search, reviewed) {
        rows = withContext(Dispatchers.Default) { filter(search.trim().removePrefix("#")) }
    }
    return rows
}

@Composable
private fun <T> OutlierGrid(
    appState: AppState, section: AppSection, rows: List<T>?, rowKey: (T) -> String, inspection: (T) -> InspectedImage,
    summary: String, notice: String, filters: OutlierFilters, change: (OutlierFilters) -> Unit,
    source: String, bothAvailable: Boolean, search: String, onSearch: (String) -> Unit,
    reload: () -> Unit, extraFilters: @Composable () -> Unit, card: @Composable (T) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    LaunchedEffect(rows, appState.selectedSection) {
        if (rows == null) return@LaunchedEffect
        val current = appState.inspectedImage ?: return@LaunchedEffect
        if (appState.selectedSection != section || appState.inspectorHistory.isNotEmpty()) return@LaunchedEffect
        val key = if (section == AppSection.IMPORT_OUTLIERS) "${current.gallery}/${current.imageId}/${current.md5}"
            else "${current.imageId}/${current.md5}"
        val selected = withContext(Dispatchers.Default) { rows.firstOrNull { rowKey(it) == key } }
        if (appState.inspectedImage?.identity != current.identity || appState.selectedSection != section ||
            appState.inspectorHistory.isNotEmpty()) return@LaunchedEffect
        if (selected == null) appState.clearInspector()
        else appState.inspect(inspection(selected), openPanel = false)
    }
    LazyVerticalGrid(
        columns = GridCells.Adaptive(340.dp), contentPadding = PaddingValues(12.dp),
        horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(10.dp),
    ) {
        item(span = { GridItemSpan(maxLineSpan) }) {
            Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    if (bothAvailable) {
                        SegmentedOptionBar(listOf("oof", "final"), source,
                            { if (it == "oof") "OOF" else "Итоговая" }, { change(filters.copy(source = it)) })
                    } else Text(if (source == "oof") "OOF" else "Итоговая модель")
                    Spacer(Modifier.weight(1f))
                    IconButton({
                        if (expanded) onSearch("")
                        expanded = !expanded
                    }) { Icon(Icons.Rounded.Tune, "Поиск по ID или MD5") }
                    IconButton(reload) { Icon(Icons.Rounded.Refresh, "Обновить") }
                }
                if (expanded) {
                    OutlinedTextField(search, onSearch, Modifier.fillMaxWidth(), singleLine = true,
                        label = { Text("ID или MD5") })
                }
                extraFilters()
                FilterChip(filters.hideReviewed, { change(filters.copy(hideReviewed = !filters.hideReviewed)) },
                    { Text("Скрыть проверенные") })
                Text(summary, style = MaterialTheme.typography.bodySmall)
                if (notice.isNotBlank()) Text(notice, style = MaterialTheme.typography.bodySmall,
                    color = LocalSemanticColors.current.warning)
            }
        }
        if (rows == null) item(span = { GridItemSpan(maxLineSpan) }) {
            LinearProgressIndicator(Modifier.fillMaxWidth())
        } else if (rows.isEmpty()) item(span = { GridItemSpan(maxLineSpan) }) {
            EmptyStateView("Нет выбросов по этим условиям", Icons.Rounded.CheckCircle)
        }
        items(rows.orEmpty(), key = rowKey) { card(it) }
    }
}

@Composable
private fun OutlierCard(
    appState: AppState, image: InspectedImage, thumbnail: String, reviewed: Boolean, toggleReview: () -> Unit,
    details: @Composable ColumnScope.() -> Unit,
    action: @Composable () -> Unit,
) {
    val inspect = { appState.inspect(image) }
    Card {
        Row(Modifier.padding(12.dp), horizontalArrangement = Arrangement.spacedBy(12.dp)) {
            RemoteImage(appState, thumbnail, "Открыть #${image.imageId} в инспекторе",
                Modifier.size(100.dp).clip(MaterialTheme.shapes.medium).clickable(onClick = inspect), maxPixelSize = 320)
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                Text("#${image.imageId} ${image.gallery}", style = MaterialTheme.typography.titleSmall)
                details()
            }
        }
        FlowRow(Modifier.fillMaxWidth().padding(horizontal = 8.dp), horizontalArrangement = Arrangement.SpaceBetween) {
            IconButton(inspect) { Icon(Icons.Rounded.Info, "Подробности #${image.imageId}") }
            TextButton(toggleReview) { Text(if (reviewed) "Вернуть в разбор" else "Оставить и дальше") }
            action()
        }
    }
}

@Composable
private fun ImportResults(
    appState: AppState, report: ImportReport, filters: OutlierFilters, change: (OutlierFilters) -> Unit,
    update: (ImportReport) -> Unit, reload: () -> Unit,
) {
    var search by remember { mutableStateOf("") }
    var editing by remember { mutableStateOf<ImportDecision?>(null) }
    val sources = report.sources
    val source = when {
        sources.oof.scored == 0 -> "final"
        sources.finalModel.scored == 0 -> "oof"
        else -> filters.source
    }
    val bucket = if (source == "oof") sources.oof else sources.finalModel
    val scale = ScoreScaleMode.fromImportMode(report.mode)
    val reviews = reviewedRows(appState,
        "import.$source.${appState.config?.activeImport?.revision}.${report.filename}.${report.modified}")
    val reviewed = reviews.toMap()
    val rows = filteredRows(bucket.errors, filters, search, reviewed) { query ->
        bucket.errors.filter {
            (!filters.hideReviewed || it.key !in reviewed) &&
                (filters.label < 0 || it.label == filters.label) && (!filters.conflict || it.conflict) &&
                (!filters.certain || !it.uncertain) && matches(query, it.id, it.md5)
        }.distinctBy { it.key }
    }
    OutlierGrid(
        appState, AppSection.IMPORT_OUTLIERS, rows, { it.key }, { it.inspection(appState.sfw) },
        "Ошибок ${rows?.size ?: "…"} из ${bucket.errors.size} · Порог ${scale.format(report.threshold)}",
        if (report.skipped > 0) "Пропущено строк — ${report.skipped}" else "",
        filters, change, source, sources.oof.scored > 0 && sources.finalModel.scored > 0, search, { search = it }, reload,
        extraFilters = {
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("Все", "Ложно принятые", "Ложно отклонённые").forEachIndexed { index, title ->
                    FilterChip(filters.label == index - 1, { change(filters.copy(label = index - 1)) }, { Text(title) })
                }
                FilterChip(filters.conflict, { change(filters.copy(conflict = !filters.conflict)) },
                    { Text("Двойной конфликт") })
                FilterChip(filters.certain, { change(filters.copy(certain = !filters.certain)) },
                    { Text("Вне зоны сомнения") })
            }
        },
    ) { row ->
        val predictedImport = row.predicted == 1
        val colors = LocalSemanticColors.current
        OutlierCard(appState, row.inspection(appState.sfw), "/api/import-outliers/thumbnail/${row.suffix}",
            row.key in reviewed, {
                if (row.key in reviewed) reviews.remove(row.key) else reviews[row.key] = true
            }, {
            Text(if (row.label == 1) "Метка · Импорт" else "Метка · Отклонено",
                style = MaterialTheme.typography.bodyMedium)
            val tint = when {
                scale != ScoreScaleMode.PROBABILITY -> ScoreColors.forScore(row.score, report.threshold)
                row.uncertain -> colors.warning
                row.score >= report.threshold -> colors.positive
                else -> colors.negative
            }
            Text("Прогноз Z  ${scale.format(row.score)}", color = tint)
            FlowRow(horizontalArrangement = Arrangement.spacedBy(4.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                val gap = row.distance ?: abs(row.score - report.threshold)
                val delta = if (scale == ScoreScaleMode.PROBABILITY) String.format(Locale.US, "%.1f п. п.", 100 * gap)
                    else gap.auditNumber()
                MetricPill("${if (predictedImport) "FP" else "FN"} · Δ $delta", tint = colors.negative)
                if (row.uncertain) MetricPill("Зона сомнения", tint = colors.warning, monospaced = false)
                if (row.conflict) MetricPill("Двойной конфликт", tint = colors.purple, monospaced = false)
            }
        }) {
            if (row.gallery == "default" || row.gallery == "streaming") {
                TextButton({ editing = ImportDecision(row, approve = false) }) {
                    Text("Отклонить", color = MaterialTheme.colorScheme.error)
                }
                TextButton({ editing = ImportDecision(row, approve = true) }) {
                    Text("Принять")
                }
            }
        }
    }
    editing?.let { decision ->
        DecisionDialog(appState, decision, { editing = null }) { reply ->
            editing = null
            if (reply.report != null && reply.warning == null) update(reply.report) else reload()
            appState.showToast(reply.warning ?: "Решение сохранено", isError = reply.warning != null)
            appState.refreshInspector()
        }
    }
}

@Composable
private fun DecisionDialog(appState: AppState, decision: ImportDecision, dismiss: () -> Unit, saved: (DecisionReply) -> Unit) {
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    val nonce = appState.sfwNonce
    val client = appState.client
    val (row, approve) = decision
    val streaming = row.gallery == "streaming"
    val title = if (approve) "Импортировать" else "Отклонить"
    var expected by remember { mutableStateOf<JsonObject?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var train by remember { mutableStateOf(false) }
    var saving by remember { mutableStateOf(false) }
    var retry by remember { mutableIntStateOf(0) }
    LaunchedEffect(retry) {
        error = null
        train = false
        try {
            // Preserve all fields, including false flags, for the server's exact state comparison.
            expected = client.get<JsonObject>(row.decisionPath, appState.auditQuery() + ("gallery" to row.gallery))
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (appState.handleUnauthorizedIfCurrent(client, e)) return@LaunchedEffect
            error = e.message ?: "Не удалось проверить теги"
        }
    }
    val tags = expected
    fun flag(name: String) = tags?.get(name)?.jsonPrimitive?.booleanOrNull == true
    val destructive = !approve || streaming
    AlertDialog(
        onDismissRequest = { if (!saving) dismiss() },
        title = { Text("$title #${row.id}?") },
        text = {
            Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                when {
                    error != null -> Text(error.orEmpty(), color = MaterialTheme.colorScheme.error)
                    tags == null -> Text("Проверка тегов Monbooru…")
                    else -> {
                        val current = listOfNotNull(
                            "meta:import".takeIf { flag("importing") },
                            "meta:no_import".takeIf { flag("rejecting") },
                        ).joinToString().ifEmpty { "нет метки" }
                        Text("${row.gallery} · $current → ${if (approve) "meta:import" else "meta:no_import"}")
                        if (flag("training")) Text("Тег meta:train сохранится.")
                        else Row(verticalAlignment = Alignment.CenterVertically) {
                            Checkbox(train, { train = it }, enabled = !saving)
                            Text("Добавить в обучение X/Y")
                        }
                        if (streaming && approve) {
                            Text("После проверки копии в default исходник в streaming будет удалён.",
                                color = MaterialTheme.colorScheme.error)
                        } else if (streaming) {
                            Text(buildString {
                                append("Исходник останется в streaming.")
                                if (flag("default_exists")) append(" Копия в default получит тег meta:no_import.")
                                if (flag("inbox")) append(" Изображение исчезнет из входящих.")
                            })
                        }
                    }
                }
                if (saving) LinearProgressIndicator(Modifier.fillMaxWidth())
            }
        },
        confirmButton = {
            if (error != null) TextButton({ retry++ }) { Text("Проверить заново") }
            else TextButton(enabled = tags != null && !saving, onClick = {
                if (tags == null || saving || nonce != appState.sfwNonce || appState.isTogglingSfw) return@TextButton
                val body = buildJsonObject {
                    put("gallery", row.gallery)
                    put("decision", (if (approve) "import" else "reject") + if (train) "_train" else "")
                    put("expected", tags)
                }
                saving = true
                scope.launch {
                    try {
                        val query = appState.auditQuery()
                        val reply = withContext(Dispatchers.Default) {
                            client.post<DecisionReply, JsonObject>(row.decisionPath, body, query)
                        }
                        // The decision has already been committed. A failed policy check must
                        // trigger a report reload, never a second submission of the decision.
                        val checked = try {
                            appState.verifyAuditReport(nonce)
                            reply
                        } catch (e: Exception) {
                            if (e is CancellationException) throw e
                            if (appState.handleUnauthorizedIfCurrent(client, e)) return@launch
                            DecisionReply(warning = reply.warning ?: "Решение сохранено. Обновляем отчёт.")
                        }
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        saved(checked)
                    } catch (e: Exception) {
                        if (e is CancellationException) throw e
                        if (appState.handleUnauthorizedIfCurrent(client, e)) return@launch
                        expected = null
                        error = e.message ?: "Не удалось изменить решение"
                    } finally {
                        saving = false
                    }
                }
            }) {
                Text(if (streaming && approve) "Импортировать и удалить исходник" else title,
                    color = if (destructive) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary)
            }
        },
        dismissButton = { TextButton(dismiss, enabled = !saving) { Text("Отмена") } },
    )
}

@Composable
private fun XYResults(
    appState: AppState, report: XYReport, filters: OutlierFilters, change: (OutlierFilters) -> Unit,
    update: (XYReport) -> Unit, reload: () -> Unit,
) {
    var search by remember { mutableStateOf("") }
    var editing by remember { mutableStateOf<XYRow?>(null) }
    var editFailure by remember(editing) { mutableStateOf<String?>(null) }
    var saving by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    val nonce = appState.sfwNonce
    val client = appState.client
    val reviews = reviewedRows(appState, "xy.${report.source}.${report.revision ?: appState.config?.modelRevision}")
    val reviewed = reviews.toMap()
    val minGap = filters.gap
    var gapText by remember(minGap) { mutableStateOf(minGap.toString()) }
    val gapValue = gapText.trim().replace(',', '.').toDoubleOrNull()?.takeIf { it in 0.0..29.0 }
    val rows = filteredRows(report.ratings, filters, search, reviewed) { query ->
        report.ratings.filter {
            val delta = it.gap(filters.axis)
            (!filters.hideReviewed || it.path !in reviewed) &&
                (if (minGap == 0.0) delta > 1e-6 else delta >= minGap) && matches(query, it.id, it.md5)
        }.sortedWith(compareByDescending<XYRow> { it.gap(filters.axis) }.thenByDescending { it.distance })
    }
    val notice = listOfNotNull(report.warning, report.problem,
        if (!report.hasOof) "OOF-прогнозов нет." else null,
        if (report.skipped > 0) "Без прогноза — ${report.skipped}" else null).joinToString(" ")
    OutlierGrid(
        appState, AppSection.OUTLIERS, rows, { it.path }, { it.inspection(appState.sfw) },
        "К разбору ${rows?.size ?: "…"} · С прогнозом ${report.ratings.size} из ${report.total}", notice,
        filters, change, report.source, report.hasOof, search, { search = it }, reload,
        extraFilters = {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedTextField(gapText, { gapText = it }, Modifier.weight(1f), singleLine = true,
                    keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Decimal),
                    isError = gapValue == null, label = { Text("Порог Δ (0–29)") })
                TextButton(enabled = gapValue != null && gapValue != minGap, onClick = {
                    if (gapValue != null) change(filters.copy(gap = gapValue))
                }) { Text("Применить") }
            }
            Row(Modifier.horizontalScroll(rememberScrollState()), verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                AuditAxisPicker(filters.axis) { change(filters.copy(axis = it)) }
                listOf(0.0, 1.0, 3.0, 5.0, 10.0).forEach { gap ->
                    FilterChip(minGap == gap, {
                        gapText = gap.toString()
                        change(filters.copy(gap = gap))
                    },
                        { Text(if (gap < 1) "Δ > 0" else "Δ ≥ ${gap.toInt()}") })
                }
            }
        },
    ) { row ->
        OutlierCard(appState, row.inspection(appState.sfw), "/api/map/thumbnail/${row.path}",
            row.path in reviewed, {
                if (row.path in reviewed) reviews.remove(row.path) else reviews[row.path] = true
            }, {
            Text("Оценка   X ${row.x.auditNumber()} · Y ${row.y.auditNumber()}", style = MaterialTheme.typography.bodySmall)
            Text("Прогноз X ${row.prediction.x.auditNumber()} · Y ${row.prediction.y.auditNumber()}",
                style = MaterialTheme.typography.bodySmall)
            MetricPill("Δ${if (filters.axis == "both") "XY" else filters.axis.uppercase()} ${row.gap(filters.axis).auditNumber()}",
                tint = LocalSemanticColors.current.warning)
        }) {
            TextButton({ editing = row }) {
                Icon(Icons.Rounded.Edit, null, Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Исправить оценку")
            }
        }
    }
    editing?.let { row ->
        AuditRatingDialog(row.id, report.axes, row.x, row.y, saving, { editing = null }, { x, y ->
            if (!saving && nonce == appState.sfwNonce && !appState.isTogglingSfw) {
                editFailure = null
                saving = true
                scope.launch {
                    try {
                        appState.editAuditRating(row.id, row.md5, row.x, row.y, x, y)
                        val edited = row.copy(x = x, y = y, distance = hypot(x - row.prediction.x, y - row.prediction.y))
                        val ratings = withContext(Dispatchers.Default) {
                            report.ratings.map { if (it.path == row.path) edited else it }
                        }
                        if (nonce != appState.sfwNonce || appState.isTogglingSfw || client !== appState.client) return@launch
                        reviews[row.path] = true
                        update(report.copy(ratings = ratings))
                        editing = null
                        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
                        appState.refreshInspector()
                        appState.showToast("Оценка сохранена")
                    } catch (e: Exception) {
                        if (e is CancellationException) throw e
                        if (appState.handleUnauthorizedIfCurrent(client, e)) return@launch
                        editFailure = e.message ?: "Не удалось сохранить оценку"
                    } finally {
                        saving = false
                    }
                }
            }
        }, row.prediction.x, row.prediction.y, editFailure)
    }
}
