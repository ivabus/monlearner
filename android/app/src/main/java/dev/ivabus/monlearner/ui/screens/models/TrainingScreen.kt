package dev.ivabus.monlearner.ui.screens.models

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ExpandLess
import androidx.compose.material.icons.rounded.ExpandMore
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.luminance
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import dev.ivabus.monlearner.core.model.DeployModelsResult
import dev.ivabus.monlearner.core.model.ReloadResult
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.*
import java.util.Locale
import kotlin.math.log10

// The short routes are POST-only. Every POST starts training, including one with an empty body.
private enum class ModelKind(val id: String, val title: String, val statusPath: String, val startPath: String) {
    IMPORT("import", "Импорт и Rank", "/api/training/import", "/api/train-import"),
    XY("xy", "Оценки X/Y", "/api/training", "/api/train"),
}

@Serializable
private data class TrainingJob(
    val status: String,
    val message: String = "",
    @SerialName("run_id") val runId: String? = null,
    val info: TrainingInfo? = null,
    val log: List<String> = emptyList(),
    val loss: List<LossSeries> = emptyList(),
) {
    val running get() = status == "running"
    val title get() = when (status) {
        "running" -> "Идёт обучение"
        "succeeded" -> "Обучение завершено"
        "failed" -> "Ошибка обучения"
        "idle" -> "Готово к запуску"
        else -> "Обучение недоступно"
    }
}

@Serializable
private data class LossSeries(
    val label: String,
    val metric: String,
    @SerialName("planned_epochs") val planned: Long? = null,
    val points: List<List<Double>>,
)

@Serializable
private data class TrainingInfo(
    @SerialName("model_type") val type: String? = null,
    @SerialName("has_xy") val hasXY: Boolean = false,
    val architecture: String? = null,
    val encoder: String? = null,
    val revision: String? = null,
    @SerialName("trained_available") val trainedAvailable: Boolean = false,
    @SerialName("candidate_revision") val candidate: String? = null,
    @SerialName("supports_epochs") val epochs: Boolean = false,
    @SerialName("supports_learning_rate") val learningRate: Boolean = false,
    @SerialName("supports_pairwise_weight") val pairwiseWeight: Boolean = false,
    @SerialName("supports_played_weight") val playedWeight: Boolean = false,
    @SerialName("supports_unplayed_weight") val unplayedWeight: Boolean = false,
    @SerialName("supports_dropout") val dropout: Boolean = false,
    @SerialName("supports_batch_size") val batchSize: Boolean = false,
    @SerialName("supports_ensemble_size") val ensembleSize: Boolean = false,
    @SerialName("supports_external_embeddings") val external: Boolean = false,
    @SerialName("supports_tune_threshold") val tuneThreshold: Boolean = false,
    @SerialName("supports_no_oof") val noOof: Boolean = false,
    @SerialName("default_batch_size") val defaultBatch: Int? = null,
    @SerialName("default_ensemble_size") val defaultEnsemble: Int? = null,
    @SerialName("default_tune_threshold") val defaultTune: Boolean? = null,
    val metrics: JsonObject? = null,
)

private sealed class TrainingAction(val title: String, val description: String, val progress: String) {
    class Start(val kind: ModelKind, val body: JsonObject) : TrainingAction(
        "Заменить готовый чекпойнт?",
        "Новое обучение перезапишет кандидата «${kind.title}». Восстановить его не получится.",
        "Запуск обучения…",
    )
    class Activate(val kind: ModelKind, val revision: String) : TrainingAction(
        "Активировать чекпойнт?",
        "Кандидат «${kind.title}» (${revision.take(12)}) заменит активную модель." +
            if (kind == ModelKind.XY) " Перед выкладкой переобучите рекомендатель." else "",
        "Активация чекпойнта…",
    )
    data object Reload : TrainingAction("", "", "Обновление моделей…")
    data object Deploy : TrainingAction(
        "Загрузить модели на рантайм?",
        "Сервер проверит совместимость, активирует подходящие чекпойнты и обновит модели на рантайме.",
        "Загрузка моделей на рантайм…",
    )
    data object Restart : TrainingAction(
        "Перезапустить рантайм?",
        "Во время перезапуска прогнозы будут временно недоступны.",
        "Перезапуск рантайма…",
    )
}

private data class Notice(val text: String, val error: Boolean = false)

// A reopened screen must still block conflicting commands until the background action finishes.
private val runtimeActions = mutableStateMapOf<MonLearnerApiClient, TrainingAction>()

private suspend fun reloadModels(client: MonLearnerApiClient, appState: AppState): Notice {
    val result = client.postEmpty<ReloadResult>("/api/models/reload", timeoutSeconds = 180L)
    currentCoroutineContext().ensureActive()
    if (client === appState.client) appState.refreshConfig()
    val failures = ModelKind.entries.mapNotNull { kind ->
        if (kind == ModelKind.XY && !appState.hasXY) return@mapNotNull null
        val reason = when (result.models[kind.id]) {
            "loaded", "current" -> return@mapNotNull null
            "missing" -> "нет чекпойнта"
            "unavailable" -> "модель недоступна"
            else -> "не удалось обновить модель"
        }
        "${kind.title} — $reason"
    }
    return if (failures.isEmpty()) Notice("Модели обновлены.")
    else Notice(failures.joinToString("\n"), error = true)
}

private suspend fun executeAction(
    action: TrainingAction,
    client: MonLearnerApiClient,
    appState: AppState,
    onStart: (ModelKind, TrainingJob) -> Unit,
): Notice = when (action) {
    is TrainingAction.Start -> {
        val job = client.post<TrainingJob, JsonObject>(action.kind.startPath, action.body)
        onStart(action.kind, job)
        Notice("${action.kind.title} · ${job.title}", job.status == "failed")
    }
    is TrainingAction.Activate -> {
        val body = mapOf("kind" to action.kind.id, "expected_revision" to action.revision)
        val result = client.post<DeployModelsResult, Map<String, String>>(
            "/api/training/activate", body, timeoutSeconds = 180L,
        )
        check(result.ok) { result.message ?: "Не удалось активировать чекпойнт." }
        if (client === appState.client) appState.refreshConfig()
        Notice(listOfNotNull("${action.kind.title} · чекпойнт активирован.", result.warning).joinToString("\n"))
    }
    TrainingAction.Reload -> reloadModels(client, appState)
    TrainingAction.Deploy -> {
        val result = client.postEmpty<DeployModelsResult>("/api/runtime/deploy-models", timeoutSeconds = 900L)
        check(result.ok) { result.message ?: "Не удалось загрузить модели на рантайм." }
        val text = listOfNotNull(result.message ?: "Модели загружены на рантайм.", result.warning).joinToString("\n")
        try {
            val reload = reloadModels(client, appState)
            if (reload.error) Notice("$text\n${reload.text}", true) else Notice(text)
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (!appState.handleUnauthorizedIfCurrent(client, e) && client === appState.client) appState.refreshConfig()
            Notice("$text\nНе удалось обновить локальные модели. ${e.message.orEmpty()}", true)
        }
    }
    TrainingAction.Restart -> {
        val result = client.postEmpty<DeployModelsResult>("/api/runtime/restart", timeoutSeconds = 900L)
        check(result.ok) { result.message ?: "Не удалось перезапустить рантайм." }
        Notice("Рантайм перезапущен.")
    }
}

@Composable
fun TrainingScreen(appState: AppState) {
    key(appState.client) { TrainingSession(appState, appState.client) }
}

@Composable
private fun TrainingSession(appState: AppState, client: MonLearnerApiClient) {
    val lifecycle = LocalLifecycleOwner.current.lifecycle
    val haptic = LocalHapticFeedback.current
    val scope = rememberCoroutineScope()
    val jobs = remember { mutableStateMapOf<ModelKind, TrainingJob>() }
    val errors = remember { mutableStateMapOf<ModelKind, String>() }
    var refresh by remember { mutableIntStateOf(0) }
    var pending by remember { mutableStateOf<TrainingAction?>(null) }
    var starting by remember { mutableStateOf<TrainingAction.Start?>(null) }
    val command by remember(client) { derivedStateOf { starting ?: runtimeActions[client] } }
    var notice by remember { mutableStateOf<Notice?>(null) }

    LaunchedEffect(lifecycle, refresh, command) {
        if (command != null) return@LaunchedEffect
        lifecycle.repeatOnLifecycle(Lifecycle.State.STARTED) {
            ModelKind.entries.forEach { kind ->
                launch {
                    while (isActive) {
                        try {
                            val job = withContext(Dispatchers.Default) { client.get<TrainingJob>(kind.statusPath) }
                            if (command != null || client !== appState.client) return@launch
                            val old = jobs.put(kind, job)
                            errors.remove(kind)
                            if (old?.running == true && old.runId == job.runId &&
                                (job.status == "succeeded" || job.status == "failed")
                            ) {
                                appState.showToast("${kind.title} · ${job.title}", job.status == "failed")
                                appState.refreshConfig()
                            }
                        } catch (e: Exception) {
                            if (e is CancellationException) throw e
                            currentCoroutineContext().ensureActive()
                            if (client !== appState.client || command != null) return@launch
                            appState.handleUnauthorizedIfCurrent(client, e)
                            errors[kind] = e.message ?: "Не удалось получить статус."
                        }
                        delay(if (jobs[kind]?.running == true) 2_000L else 15_000L)
                    }
                }
            }
        }
    }

    val running = jobs.values.any { it.running }
    val loading = ModelKind.entries.any { it !in jobs && it !in errors }
    val locked = running || loading || errors.isNotEmpty() || command != null

    fun submit(action: TrainingAction) {
        if (locked || command != null || client !== appState.client) return
        val actionScope = if (action is TrainingAction.Start) {
            starting = action
            scope
        } else {
            runtimeActions[client] = action
            appState.backgroundScope
        }
        notice = null
        haptic.performHapticFeedback(HapticFeedbackType.LongPress)
        actionScope.launch {
            try {
                val result = executeAction(action, client, appState) { kind, job ->
                    jobs[kind] = job
                    errors.remove(kind)
                }
                if (client !== appState.client) return@launch
                notice = if (action is TrainingAction.Start) null else result
                appState.showToast(result.text, result.error)
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                currentCoroutineContext().ensureActive()
                if (client !== appState.client) return@launch
                appState.handleUnauthorizedIfCurrent(client, e)
                val message = e.message ?: "Не удалось выполнить операцию."
                notice = Notice(message, true)
                appState.showToast(message, isError = true)
            } finally {
                if (action is TrainingAction.Start) starting = null else runtimeActions.remove(client)
                refresh++
            }
        }
    }

    pending?.let { action ->
        AlertDialog(
            onDismissRequest = { pending = null },
            title = { Text(action.title) },
            text = { Text(action.description) },
            confirmButton = {
                TextButton(
                    enabled = !locked,
                    onClick = { pending = null; submit(action) },
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
                ) {
                    Text(when (action) {
                        is TrainingAction.Start -> "Заменить и начать"
                        is TrainingAction.Activate -> "Активировать"
                        TrainingAction.Deploy -> "Загрузить"
                        TrainingAction.Restart -> "Перезапустить"
                        TrainingAction.Reload -> "Обновить"
                    })
                }
            },
            dismissButton = { TextButton(onClick = { pending = null }) { Text("Отмена") } },
        )
    }

    Column(
        Modifier.fillMaxSize().verticalScroll(rememberScrollState()).imePadding().padding(16.dp),
        verticalArrangement = Arrangement.spacedBy(12.dp),
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Модели", Modifier.weight(1f), style = MaterialTheme.typography.titleLarge)
            IconButton(onClick = { refresh++ }, enabled = command == null) {
                Icon(Icons.Rounded.Refresh, "Обновить статус")
            }
        }
        command?.let { Text(it.progress) }
        if (loading || command != null) LinearProgressIndicator(Modifier.fillMaxWidth())
        notice?.let {
            Text(it.text, color = if (it.error) MaterialTheme.colorScheme.error else MaterialTheme.colorScheme.primary)
        }
        ModelKind.entries.forEach { kind ->
            val job = jobs[kind]
            if (kind == ModelKind.IMPORT || kind in errors || appState.hasXY || job?.info?.hasXY == true ||
                job?.info?.trainedAvailable == true || job?.running == true || job?.status == "failed"
            ) {
                key(kind) {
                    TrainingCard(kind, job, errors[kind], locked, onRetry = { refresh++ }) { action ->
                        if (action is TrainingAction.Start && job?.info?.trainedAvailable != true) submit(action)
                        else pending = action
                    }
                }
            }
        }
        OutlinedCard(Modifier.fillMaxWidth()) {
            Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Text("Рантайм", style = MaterialTheme.typography.titleMedium)
                OutlinedButton(
                    onClick = { submit(TrainingAction.Reload) }, enabled = !locked, modifier = Modifier.fillMaxWidth(),
                ) { Text("Перечитать модели") }
                FilledTonalButton(
                    onClick = { pending = TrainingAction.Deploy }, enabled = !locked, modifier = Modifier.fillMaxWidth(),
                ) { Text("Загрузить модели на рантайм") }
                TextButton(
                    onClick = { pending = TrainingAction.Restart }, enabled = !locked, modifier = Modifier.fillMaxWidth(),
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
                ) { Text("Перезапустить рантайм") }
            }
        }
    }
}

@Composable
private fun TrainingCard(
    kind: ModelKind,
    job: TrainingJob?,
    error: String?,
    locked: Boolean,
    onRetry: () -> Unit,
    onAction: (TrainingAction) -> Unit,
) {
    val colors = LocalSemanticColors.current
    OutlinedCard(Modifier.fillMaxWidth()) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Text(kind.title, style = MaterialTheme.typography.titleLarge)
            if (error != null) {
                Text("Не удалось обновить статус. $error", color = MaterialTheme.colorScheme.error)
                TextButton(onClick = onRetry) { Text("Повторить") }
            }
            if (job != null) {
                val tint = when (job.status) {
                    "succeeded" -> colors.positive
                    "failed" -> colors.negative
                    "running" -> colors.info
                    else -> MaterialTheme.colorScheme.onSurfaceVariant
                }
                MetricPill(job.title, tint = tint, monospaced = false)
                TrainingProgress(kind, job)
                if (job.running) {
                    Text("Сервер не поддерживает остановку обучения.", style = MaterialTheme.typography.bodySmall)
                }
                if (job.log.isNotEmpty()) {
                    key(job.runId) { LiveLog(job) }
                }
                job.info?.let { info ->
                    HorizontalDivider()
                    val label = listOfNotNull(info.architecture ?: info.type, info.encoder).joinToString(" · ")
                    if (label.isNotBlank()) Text(label, style = MaterialTheme.typography.bodyMedium)
                    info.revision?.let { Text("Активная · $it", style = MaterialTheme.typography.labelMedium) }
                    info.metrics?.let { ActiveMetrics(it) }
                    if (info.trainedAvailable) {
                        Text(
                            "Готов кандидат · ${info.candidate.orEmpty().take(12)}",
                            color = colors.positive, style = MaterialTheme.typography.titleSmall,
                        )
                    }
                    val enabled = !locked && error == null && job.status in setOf("idle", "succeeded", "failed")
                    TrainingControls(kind, info, enabled, onAction)
                }
            }
        }
    }
}

@Composable
private fun TrainingProgress(kind: ModelKind, job: TrainingJob) {
    // X and Y advance together, but one axis may reach its planned epoch count first.
    val active = if (kind == ModelKind.XY && job.running) {
        job.loss.lastOrNull {
            val epoch = it.points.lastOrNull()?.firstOrNull()
            epoch != null && it.planned != null && epoch < it.planned
        }
    } else null
    val series = active ?: job.loss.lastOrNull { it.points.isNotEmpty() }
    val point = series?.points?.lastOrNull()
    val epoch = point?.getOrNull(0)?.toLong()
    val planned = series?.planned?.takeIf { it > 0 }
    val loss = point?.getOrNull(1)
    val epochMessage = job.loss.any { job.message.startsWith("${it.label} · эпоха ") }
    if (job.message.isNotBlank() && !epochMessage) {
        Text(job.message, style = MaterialTheme.typography.bodyMedium)
    }
    if (job.running) {
        if (epoch != null && planned != null) {
            LinearProgressIndicator(
                progress = { (epoch.toFloat() / planned).coerceIn(0f, 1f) },
                modifier = Modifier.fillMaxWidth(),
            )
        } else LinearProgressIndicator(Modifier.fillMaxWidth())
    }
    if (series != null && epoch != null && loss != null) {
        val total = if (planned == null) "" else " / $planned"
        Text(series.label, style = MaterialTheme.typography.titleSmall)
        Text(
            "Эпоха $epoch$total · ${series.metric} ${String.format(Locale.US, "%.5f", loss)}",
            style = MaterialTheme.typography.bodySmall, fontFamily = FontFamily.Monospace,
        )
    }
    if (job.loss.isNotEmpty()) key(job.runId) { LossChart(job.loss) }
}

private val LossSeries.stage: String
    get() = when {
        label.contains("подбор эпох", ignoreCase = true) -> "Подбор эпох"
        label.startsWith("OOF") -> "OOF"
        label.startsWith("Итоговая модель") || label.startsWith("MLP ") -> "Итоговая модель"
        else -> "Другие этапы"
    }

@Composable
private fun LossChart(series: List<LossSeries>) {
    var selected by rememberSaveable { mutableStateOf<String?>(null) }
    var logarithmic by rememberSaveable { mutableStateOf(false) }
    val stages = remember(series) { series.map { it.stage }.distinct() }
    val filter = selected?.takeIf { it in stages }
    val curves = remember(series, filter) {
        series.withIndex().filter { (_, line) ->
            line.points.isNotEmpty() && (filter == null || line.stage == filter)
        }
    }
    val lightness = if (MaterialTheme.colorScheme.surface.luminance() > 0.5f) 0.38f else 0.68f
    fun tint(index: Int) = Color.hsl((215f + index * 137.508f) % 360f, 0.76f, lightness)
    FlowRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
        if (stages.size > 1) {
            FilterChip(selected = filter == null, onClick = { selected = null }, label = { Text("Все") })
            stages.forEach { stage ->
                FilterChip(selected = filter == stage, onClick = { selected = stage }, label = { Text(stage) })
            }
        }
        FilterChip(
            selected = logarithmic, onClick = { logarithmic = !logarithmic },
            label = { Text("Лог. шкала") },
        )
    }
    if (curves.isEmpty()) return
    val grid = MaterialTheme.colorScheme.outlineVariant
    Canvas(Modifier.fillMaxWidth().height(152.dp).padding(4.dp)) {
        var firstEpoch = Double.POSITIVE_INFINITY
        var lastEpoch = 0.0
        var minimum = Double.POSITIVE_INFINITY
        var maximum = Double.NEGATIVE_INFINITY
        fun scale(loss: Double) = if (logarithmic) log10(loss.coerceAtLeast(1e-12)) else loss
        for ((_, line) in curves) {
            for (p in line.points) {
                if (p.size < 2 || !p[0].isFinite() || !p[1].isFinite()) continue
                firstEpoch = minOf(firstEpoch, p[0])
                lastEpoch = maxOf(lastEpoch, p[0])
                val value = scale(p[1])
                minimum = minOf(minimum, value)
                maximum = maxOf(maximum, value)
            }
        }
        if (!minimum.isFinite()) return@Canvas
        for (i in 0..4) {
            val y = i * size.height / 4
            drawLine(grid, Offset(0f, y), Offset(size.width, y))
        }
        val stroke = Stroke(width = 2.dp.toPx())
        for ((index, line) in curves) {
            val path = Path()
            var end: Offset? = null
            for (p in line.points) {
                if (p.size < 2 || !p[0].isFinite() || !p[1].isFinite()) continue
                val x = if (lastEpoch > firstEpoch) (p[0] - firstEpoch) / (lastEpoch - firstEpoch) else 0.5
                val y = if (maximum > minimum) (scale(p[1]) - minimum) / (maximum - minimum) else 0.5
                val point = Offset(x.toFloat() * size.width, (1f - y.toFloat()) * size.height)
                if (end == null) path.moveTo(point.x, point.y) else path.lineTo(point.x, point.y)
                end = point
            }
            val color = tint(index)
            drawPath(path, color, style = stroke)
            end?.let { drawCircle(color, 3.dp.toPx(), it) }
        }
    }
    Row(
        Modifier.horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(12.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        curves.forEach { (index, line) ->
            val color = tint(index)
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                Canvas(Modifier.size(10.dp)) { drawCircle(color) }
                val latest = line.points.last().getOrNull(1)?.let { String.format(Locale.US, "%.4g", it) } ?: "—"
                Text("${line.label} · $latest", style = MaterialTheme.typography.labelSmall)
            }
        }
    }
}

@Composable
private fun LiveLog(job: TrainingJob) {
    var expanded by rememberSaveable { mutableStateOf(job.running || job.status == "failed") }
    var follow by rememberSaveable { mutableStateOf(true) }
    Disclosure("Журнал обучения", expanded) { expanded = !expanded }
    if (!expanded) return
    val scroll = rememberScrollState()
    val text = remember(job.log) { job.log.joinToString("\n") }
    LaunchedEffect(follow, text, scroll.maxValue) {
        if (follow && scroll.maxValue != Int.MAX_VALUE) scroll.scrollTo(scroll.maxValue)
    }
    Surface(
        modifier = Modifier.fillMaxWidth(), shape = MaterialTheme.shapes.medium,
        color = MaterialTheme.colorScheme.surfaceContainerHighest,
    ) {
        SelectionContainer {
            Text(
                text, fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall,
                modifier = Modifier.fillMaxWidth().heightIn(max = 216.dp).verticalScroll(scroll).padding(12.dp),
            )
        }
    }
    CheckRow("Автопрокрутка", follow, true) { follow = it }
}

private class TrainingMetric(
    val key: String,
    val title: String,
    val nested: String? = null,
    val percent: Boolean = false,
) {
    fun format(values: JsonObject?, mae: JsonObject?): String? {
        val field = values?.get(key)
        val raw = when {
            field is JsonObject && nested != null -> field[nested]
            key == "mae_x" || key == "mae_y" -> field ?: mae?.get(key.takeLast(1))
            else -> field
        }
        val value = (raw as? JsonPrimitive)?.doubleOrNull?.takeIf { it.isFinite() } ?: return null
        val number = if (percent) String.format(Locale.US, "%.1f %%", value * 100)
        else String.format(Locale.US, "%.3f", value)
        return "$title $number"
    }
}

private val trainingMetrics = listOf(
    TrainingMetric("roc_auc", "ROC-AUC"),
    TrainingMetric("pairwise_accuracy", "Парная точность", "accuracy", percent = true),
    TrainingMetric("ndcg_at_k", "NDCG@50", "50"),
    TrainingMetric("auto_error_rate", "Автоошибки", percent = true),
    TrainingMetric("uncertain_share", "В зоне сомнения", percent = true),
    TrainingMetric("spearman", "Spearman"),
    TrainingMetric("anchor_pairwise_accuracy", "Против якорей", "accuracy", percent = true),
    TrainingMetric("within_fold_pairwise_accuracy", "Внутри фолда", "accuracy", percent = true),
    TrainingMetric("confident_pairwise_accuracy", "Пары |ΔElo| ≥ 100", "accuracy", percent = true),
    TrainingMetric("pos_pairwise_accuracy", "Пары внутри импорта", "accuracy", percent = true),
    TrainingMetric("reliable_ndcg_at_k", "NDCG@50 ≥3 боёв", "50"),
    TrainingMetric("reliable_spearman", "Spearman ≥3 боёв"),
    TrainingMetric("rank_import_correlation", "Rank ↔ Import · Spearman", "spearman"),
    TrainingMetric("auto_precision", "Auto-Precision"),
    TrainingMetric("auto_recall", "Auto-Recall"),
    TrainingMetric("precision_at_k", "P@50", "50"),
    TrainingMetric("average_precision", "AP"),
    TrainingMetric("precision", "Precision"),
    TrainingMetric("recall", "Recall"),
    TrainingMetric("f1", "F1"),
    TrainingMetric("mae", "MAE"),
    TrainingMetric("mae_x", "MAE X"),
    TrainingMetric("mae_y", "MAE Y"),
    TrainingMetric("rmse", "RMSE"),
)

@Composable
private fun ActiveMetrics(metrics: JsonObject) {
    val groups = remember(metrics) {
        listOf("validation" to "Валидация", "oof" to "OOF", "train" to "Обучение").mapNotNull { (split, title) ->
            val values = metrics[split] as? JsonObject
            val mae = metrics["${split}_mae"] as? JsonObject
            val items = trainingMetrics.mapNotNull { it.format(values, mae) }
            if (items.isEmpty()) null else title to items
        }
    }
    if (groups.isEmpty()) return
    var expanded by rememberSaveable { mutableStateOf(false) }
    Disclosure("Метрики активной модели", expanded) { expanded = !expanded }
    val displayed = if (expanded) groups else groups.take(1)
    displayed.forEach { (title, items) ->
        Text(title, style = MaterialTheme.typography.labelLarge)
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            val values = if (expanded) items else items.take(6)
            values.forEach { MetricPill(it) }
        }
    }
}

private data class Parameter(
    val key: String,
    val label: String,
    val default: String = "",
    val decimal: Boolean = false,
)

private fun TrainingInfo.parameters(kind: ModelKind): List<Parameter> = buildList {
    if (epochs) {
        if (kind == ModelKind.IMPORT) add(Parameter("epochs", "Число эпох"))
        else {
            add(Parameter("epochs_x", "Эпохи X"))
            add(Parameter("epochs_y", "Эпохи Y"))
        }
    }
    if (learningRate) add(Parameter("learning_rate", "Скорость обучения", decimal = true))
    if (kind == ModelKind.IMPORT) {
        if (pairwiseWeight) add(Parameter("pairwise_weight", "Вес парного BT", "1.0", decimal = true))
        if (playedWeight) add(Parameter("played_weight", "Вес изображений с боями", decimal = true))
        if (unplayedWeight) add(Parameter("unplayed_weight", "Вес изображений без боёв", decimal = true))
        if (dropout) add(Parameter("dropout", "Dropout", "0.3", decimal = true))
        if (batchSize) add(Parameter("batch_size", "Размер батча", (defaultBatch ?: 256).toString()))
        if (ensembleSize) add(Parameter("ensemble_size", "Размер ансамбля", (defaultEnsemble ?: 5).toString()))
    }
}

private fun TrainingInfo.payload(
    kind: ModelKind,
    fields: Map<String, String>,
    offline: Boolean,
    useExternal: Boolean,
    skipOof: Boolean,
    tune: Boolean,
): JsonObject = buildJsonObject {
    put("expected_candidate_revision", candidate?.let { JsonPrimitive(it) } ?: JsonNull)
    for (field in parameters(kind)) {
        val raw = (fields[field.key] ?: field.default).trim()
        if (raw.isEmpty()) continue
        if (field.decimal) {
            val value = raw.replace(',', '.').toDoubleOrNull()
            require(value != null && value.isFinite() && value >= 0) {
                "${field.label} — введите неотрицательное число."
            }
            require(field.key != "learning_rate" || value > 0) { "Скорость обучения должна быть больше нуля." }
            // The import form starts standalone v0.7 (no use_xy), which requires BT supervision.
            require(field.key != "pairwise_weight" || value > 0) { "Вес парного BT должен быть больше нуля." }
            require(field.key != "unplayed_weight" || value > 0) { "Вес изображений без боёв должен быть больше нуля." }
            require(field.key != "dropout" || value < 1) { "Dropout должен быть меньше единицы." }
            put(field.key, value)
        } else {
            val value = raw.toLongOrNull()
            require(value != null && value in 1L..9_007_199_254_740_991L) {
                "${field.label} — введите положительное целое число."
            }
            require(field.key != "ensemble_size" || value <= 16) { "Размер ансамбля — от 1 до 16." }
            put(field.key, value)
        }
    }
    if (kind == ModelKind.IMPORT) {
        if (offline) put("offline", true)
        if (noOof && skipOof) put("no_oof", true)
        else if (tuneThreshold) put("tune_threshold", tune)
    }
    if (external && useExternal && !offline) put("external_embeddings", true)
}

@Composable
private fun TrainingControls(
    kind: ModelKind,
    info: TrainingInfo,
    enabled: Boolean,
    onAction: (TrainingAction) -> Unit,
) {
    var expanded by rememberSaveable { mutableStateOf(false) }
    var fields by rememberSaveable { mutableStateOf<Map<String, String>>(emptyMap()) }
    var offline by rememberSaveable { mutableStateOf(false) }
    var external by rememberSaveable { mutableStateOf(true) }
    var skipOof by rememberSaveable { mutableStateOf(false) }
    var tune by rememberSaveable { mutableStateOf(info.defaultTune ?: true) }
    var problem by remember { mutableStateOf<String?>(null) }

    Disclosure("Параметры запуска", expanded) { expanded = !expanded }
    if (expanded) {
        info.parameters(kind).forEach { field ->
            OutlinedTextField(
                value = fields[field.key] ?: field.default,
                onValueChange = { fields = fields + (field.key to it); problem = null },
                label = { Text(field.label) },
                placeholder = { Text("По умолчанию") },
                enabled = enabled, singleLine = true, modifier = Modifier.fillMaxWidth(),
                keyboardOptions = KeyboardOptions(keyboardType = if (field.decimal) KeyboardType.Decimal else KeyboardType.Number),
            )
        }
        if (kind == ModelKind.IMPORT) {
            if (info.noOof) CheckRow("Пропустить OOF", skipOof, enabled) { skipOof = it }
            if (info.tuneThreshold && !(info.noOof && skipOof)) {
                CheckRow("Подобрать порог по OOF", tune, enabled) { tune = it }
            }
            CheckRow("Обучать офлайн", offline, enabled) { offline = it }
        }
        if (info.external && !offline) {
            CheckRow("Внешние эмбеддинги", external, enabled) { external = it }
        }
    }
    problem?.let { Text(it, color = MaterialTheme.colorScheme.error) }
    Button(
        onClick = {
            try {
                val body = info.payload(kind, fields, offline, external, skipOof, tune)
                problem = null
                onAction(TrainingAction.Start(kind, body))
            } catch (e: IllegalArgumentException) {
                expanded = true
                problem = e.message ?: "Проверьте параметры."
            }
        },
        enabled = enabled, modifier = Modifier.fillMaxWidth(),
    ) {
        Icon(Icons.Rounded.PlayArrow, null)
        Spacer(Modifier.width(6.dp))
        Text("Начать обучение")
    }
    val revision = info.candidate
    if (info.trainedAvailable && !revision.isNullOrBlank()) {
        OutlinedButton(
            onClick = { onAction(TrainingAction.Activate(kind, revision)) },
            enabled = enabled, modifier = Modifier.fillMaxWidth(),
        ) { Text("Активировать чекпойнт") }
    }
}

@Composable
private fun Disclosure(label: String, expanded: Boolean, toggle: () -> Unit) {
    Row(
        Modifier.fillMaxWidth().clickable(onClick = toggle).heightIn(min = 48.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(label, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
        Icon(if (expanded) Icons.Rounded.ExpandLess else Icons.Rounded.ExpandMore, null)
    }
}

@Composable
private fun CheckRow(label: String, value: Boolean, enabled: Boolean, onChange: (Boolean) -> Unit) {
    Row(
        Modifier.fillMaxWidth().toggleable(
            value = value, enabled = enabled, role = Role.Checkbox, onValueChange = onChange,
        ).heightIn(min = 48.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        Text(label, Modifier.weight(1f))
        Checkbox(checked = value, onCheckedChange = null, enabled = enabled)
    }
}
