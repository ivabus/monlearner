package dev.ivabus.monlearner.ui.screens.dashboard

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.gestures.detectTapGestures
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.IntrinsicSize
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CheckCircle
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.EmojiEvents
import androidx.compose.material.icons.rounded.Error
import androidx.compose.material.icons.rounded.Inbox
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Insights
import androidx.compose.material.icons.rounded.MonitorHeart
import androidx.compose.material.icons.rounded.PieChart
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Warning
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.heading
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.compose.LocalLifecycleOwner
import androidx.lifecycle.repeatOnLifecycle
import dev.ivabus.monlearner.core.model.DashboardAlertDTO
import dev.ivabus.monlearner.core.model.DashboardDTO
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.ToastOverlay
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import dev.ivabus.monlearner.ui.theme.ScoreColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import java.time.Instant
import java.time.ZoneId
import java.time.format.DateTimeFormatter
import java.time.format.DateTimeParseException
import java.util.Locale

@Composable
fun DashboardScreen(appState: AppState) {
    if (appState.isTogglingSfw) {
        LoadingStateView("Обновление режима SFW…")
        return
    }

    // Discard the whole snapshot, including any open diagnostics, on a scope change.
    val client = appState.client
    val sfw = appState.sfw
    key(client, appState.sfwNonce, sfw) {
        var dashboard by remember { mutableStateOf<DashboardDTO?>(null) }
        var error by remember { mutableStateOf<String?>(null) }
        var loading by remember { mutableStateOf(true) }
        var revision by remember { mutableIntStateOf(0) }
        var health by remember { mutableStateOf(HealthState()) }
        var healthRevision by remember { mutableIntStateOf(0) }
        val refreshHealth: () -> Unit = { healthRevision++ }
        var diagnostics by rememberSaveable { mutableStateOf(false) }
        val openDiagnostics: () -> Unit = { diagnostics = true }
        val haptic = LocalHapticFeedback.current
        val refresh: () -> Unit = {
            if (!loading) {
                loading = true
                revision++
            }
        }
        val navigate: (String?) -> Unit = {
            haptic.performHapticFeedback(HapticFeedbackType.SegmentTick)
            if (it == "annotation" && !appState.hasXY) {
                appState.showToast("Разметка X/Y недоступна. Проверьте подключение в настройках приложения.")
            } else {
                appState.openDashboardAction(it)
            }
        }

        // One poller for the dashboard and the sheet. Keep the last snapshot during refresh.
        val lifecycle = LocalLifecycleOwner.current.lifecycle
        LaunchedEffect(lifecycle, revision, healthRevision) {
            lifecycle.repeatOnLifecycle(Lifecycle.State.RESUMED) {
                while (isActive) {
                    health = health.copy(loading = true)
                    try {
                        health = HealthState(snapshot = client.get<DeepHealth>("/api/health/deep"))
                    } catch (e: Exception) {
                        if (e is CancellationException) throw e
                        if (appState.handleUnauthorizedIfCurrent(client, e)) return@repeatOnLifecycle
                        health = health.copy(loading = false, error = failure("Не удалось проверить сервер", e))
                    }
                    delay(60_000L)
                }
            }
        }

        LaunchedEffect(revision) {
            error = null
            try {
                val result = client.get<DashboardDTO>("/api/dashboard")
                if (result.sfw == sfw) {
                    dashboard = result
                } else {
                    dashboard = null
                    error = "Режим SFW на сервере изменился. Обновите обзор."
                    if (client === appState.client) appState.refreshSfwIfConnected()
                }
            } catch (e: Exception) {
                if (e is CancellationException) throw e
                if (!appState.handleUnauthorizedIfCurrent(client, e)) {
                    error = failure("Не удалось обновить обзор", e)
                }
            } finally {
                loading = false
            }
        }

        val data = dashboard
        val serverAlerts = health.snapshot?.alerts.orEmpty().filter {
            it.severity == "warn" || it.severity == "warning" || it.severity == "critical" || it.severity == "error"
        }
        if (data == null) {
            val message = error
            if (serverAlerts.isNotEmpty()) {
                LazyColumn(
                    modifier = Modifier.fillMaxSize(),
                    contentPadding = PaddingValues(16.dp),
                    verticalArrangement = Arrangement.spacedBy(12.dp),
                ) {
                    items(serverAlerts) { ServerAlert(it, openDiagnostics) }
                    item {
                        if (message == null || loading) LoadingStateView("Загрузка обзора…")
                        else Notice("warning", "Обзор недоступен", message, "Повторить", refresh)
                    }
                }
            } else if (message == null || loading) {
                LoadingStateView("Загрузка обзора…")
            } else {
                ErrorStateView(message, onRetry = refresh)
            }
        } else {
            PullToRefreshBox(
                isRefreshing = loading,
                onRefresh = refresh,
                modifier = Modifier.fillMaxSize(),
                contentAlignment = Alignment.TopCenter,
            ) {
                BoxWithConstraints(Modifier.widthIn(max = 1120.dp).fillMaxSize()) {
                    val wide = maxWidth >= 700.dp
                    val columns = when {
                        wide -> 4
                        maxWidth < 380.dp && LocalDensity.current.fontScale >= 1.3f -> 1
                        else -> 2
                    }
                    val healthy = health.snapshot?.status == "ok" && serverAlerts.isEmpty() &&
                        health.error == null && error == null
                    LazyColumn(
                        modifier = Modifier.fillMaxSize(),
                        contentPadding = PaddingValues(start = 16.dp, end = 16.dp, bottom = 24.dp),
                        verticalArrangement = Arrangement.spacedBy(12.dp),
                    ) {
                        item {
                            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                                FlowRow(
                                    modifier = Modifier.weight(1f),
                                    horizontalArrangement = Arrangement.spacedBy(8.dp),
                                    verticalArrangement = Arrangement.spacedBy(4.dp),
                                ) {
                                    Detail("Обновлено ${timeLabel(data.generatedAt)}")
                                    if (sfw) MetricPill("Только SFW", tint = LocalSemanticColors.current.positive)
                                }
                                IconButton(onClick = refresh, enabled = !loading) {
                                    Icon(Icons.Rounded.Refresh, "Обновить обзор")
                                }
                            }
                        }
                        error?.let { message ->
                            item { Notice("warning", "Данные устарели", message, "Повторить", refresh) }
                        }
                        item { KpiGrid(data, columns) }
                        items(serverAlerts) { ServerAlert(it, openDiagnostics) }
                        health.error?.let { message ->
                            item { Notice("warning", "Состояние сервера неизвестно", message, "Повторить", refreshHealth) }
                        }
                        items(data.alerts.filter { it.level != "ok" || healthy }) { alert ->
                            DashboardAlert(alert, data, navigate)
                        }
                        item { ReviewSummary(data.review) { navigate("import-review") } }
                        item(key = "activity") { ActivityChart(data) }
                        if (wide) {
                            item {
                                Row(horizontalArrangement = Arrangement.spacedBy(12.dp)) {
                                    Box(Modifier.weight(1f)) { ArenaDetails(data.arena, navigate) }
                                    Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(12.dp)) {
                                        Models(data, navigate)
                                        Services(data.services, openDiagnostics)
                                    }
                                }
                            }
                        } else {
                            item { ArenaDetails(data.arena, navigate) }
                            item { Models(data, navigate) }
                            item { Services(data.services, openDiagnostics) }
                        }
                    }
                }
            }
        }
        if (diagnostics) {
            DiagnosticsSheet(appState, client, health, refreshHealth) { diagnostics = false }
        }
    }
}

@Composable
private fun ServerAlert(alert: DeepHealth.HealthAlert, openDiagnostics: () -> Unit) {
    Notice(alert.severity, alert.title, probeDetail(alert.detail), "Диагностика", openDiagnostics)
}

@Composable
private fun DashboardAlert(alert: DashboardAlertDTO, data: DashboardDTO, navigate: (String?) -> Unit) {
    val training = alert.level == "info" && alert.actionSection == "training"
    if (!data.hasXY && alert.level == "info") {
        if (alert.actionSection == "outliers") return
        if (training && data.models.xyModel?.candidateReady == true && !data.models.importModel.candidateReady) return
    }
    val title = if (!data.hasXY && training && data.models.importModel.candidateReady) {
        "Готов кандидат Import / Rank"
    } else alert.title
    val action = alert.actionLabel?.takeIf {
        !alert.actionSection.isNullOrBlank() && (data.hasXY || alert.actionSection != "outliers")
    }
    Notice(alert.level, title, alert.detail, action) { navigate(alert.actionSection) }
}

@Composable
private fun Notice(
    level: String,
    title: String,
    detail: String,
    action: String? = null,
    onAction: () -> Unit = {},
) {
    val colors = LocalSemanticColors.current
    val (icon, tint) = when (level) {
        "critical", "error" -> Icons.Rounded.Error to colors.negative
        "warning", "warn" -> Icons.Rounded.Warning to colors.warning
        "ok" -> Icons.Rounded.CheckCircle to colors.positive
        else -> Icons.Rounded.Info to colors.info
    }
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.large,
        color = tint.copy(alpha = 0.1f),
        contentColor = MaterialTheme.colorScheme.onSurface,
    ) {
        Row(Modifier.padding(14.dp), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
            Icon(icon, null, Modifier.size(20.dp), tint = tint)
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(3.dp)) {
                Text(title, style = MaterialTheme.typography.titleSmall)
                if (detail.isNotBlank()) Detail(detail)
                if (!action.isNullOrBlank()) {
                    TextButton(onClick = onAction, modifier = Modifier.align(Alignment.End)) { Text(action) }
                }
            }
        }
    }
}

@Composable
private fun Panel(title: String, action: (@Composable () -> Unit)? = null, content: @Composable () -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        shape = MaterialTheme.shapes.extraLarge,
        color = MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(Modifier.padding(16.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                Text(
                    title,
                    modifier = Modifier.weight(1f).semantics { heading() },
                    style = MaterialTheme.typography.titleMedium,
                )
                action?.invoke()
            }
            content()
        }
    }
}

@Composable
private fun Detail(text: String, color: Color = MaterialTheme.colorScheme.onSurfaceVariant) {
    Text(text, style = MaterialTheme.typography.bodySmall, color = color)
}

@Composable
private fun Stat(label: String, value: String, color: Color = MaterialTheme.colorScheme.onSurface) {
    FlowRow(
        modifier = Modifier.fillMaxWidth().semantics(mergeDescendants = true) {},
        horizontalArrangement = Arrangement.SpaceBetween,
    ) {
        Text(
            label,
            modifier = Modifier.padding(end = 10.dp),
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            style = MaterialTheme.typography.bodyMedium,
        )
        Text(value, style = MaterialTheme.typography.bodyMedium, color = color, fontWeight = FontWeight.Medium)
    }
}

@Composable
private fun SectionLabel(text: String) {
    Text(text, Modifier.semantics { heading() }, style = MaterialTheme.typography.titleSmall)
}

@Composable
private fun KpiGrid(data: DashboardDTO, columns: Int) {
    val arena = data.arena
    val model = data.models.importModel
    val review = data.review
    val colors = LocalSemanticColors.current
    Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
        repeat(4 / columns) { row ->
            Row(
                Modifier.fillMaxWidth().height(IntrinsicSize.Max),
                horizontalArrangement = Arrangement.spacedBy(10.dp),
            ) {
                repeat(columns) { col ->
                    val tile = Modifier.weight(1f).fillMaxHeight()
                    when (row * columns + col) {
                        0 -> Kpi(tile, Icons.Rounded.PieChart, colors.teal, "Покрытие Арены", percent(arena.comparedPct)) {
                            Detail("${count(arena.compared)} / ${count(arena.pool)}")
                            Detail("С пружинами ${percent(arena.effectivePct)}")
                            Progress(fraction(arena.compared, arena.pool), colors.teal)
                        }
                        1 -> Kpi(
                            tile, Icons.Rounded.EmojiEvents, colors.info, "Боёв сегодня",
                            "${count(arena.todayMatches)} / ${count(arena.dailyGoal)}",
                        ) {
                            Detail("Всего ${count(arena.activeMatches)}")
                            Progress(fraction(arena.todayMatches, arena.dailyGoal), colors.info)
                        }
                        2 -> Kpi(tile, Icons.Rounded.Inbox, colors.positive, "Лента", count(review.saved24h)) {
                            Detail("Сохранено за 24 ч")
                            Detail("В очереди ${count(review.pendingOps)}")
                            Detail(
                                "Ошибок ${count(review.failedOps)}",
                                if (review.failedOps > 0) colors.negative else MaterialTheme.colorScheme.onSurfaceVariant,
                            )
                        }
                        else -> Kpi(
                            tile, Icons.Rounded.Insights, colors.purple,
                            if (data.hasRank) "Import / Rank" else "Import",
                            if (model.loaded) model.revision?.take(8) ?: "Активна" else "Нет модели",
                        ) {
                            if (model.loaded) {
                                Detail("AUC ${decimal(model.validationAuc)} · ρ ${decimal(model.validationSpearman)}")
                                Detail("Auto-Prec ${rate(model.validationAutoPrec)}")
                            }
                            if (model.candidateReady) Candidate()
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun Kpi(
    modifier: Modifier,
    icon: ImageVector,
    tint: Color,
    title: String,
    value: String,
    content: @Composable () -> Unit,
) {
    Surface(
        modifier = modifier.semantics(mergeDescendants = true) {},
        color = MaterialTheme.colorScheme.surfaceContainer,
        shape = MaterialTheme.shapes.large,
    ) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                Icon(icon, null, Modifier.size(18.dp), tint = tint)
                Text(title, style = MaterialTheme.typography.labelLarge)
            }
            Text(value, style = MaterialTheme.typography.titleLarge, fontWeight = FontWeight.SemiBold)
            content()
        }
    }
}

@Composable
private fun Candidate() {
    MetricPill("Готов кандидат", tint = LocalSemanticColors.current.positive, monospaced = false)
}

@Composable
private fun Progress(value: Float, color: Color) {
    LinearProgressIndicator(
        progress = { value },
        modifier = Modifier.fillMaxWidth().height(6.dp),
        color = color,
        trackColor = color.copy(alpha = 0.14f),
    )
}

@Composable
private fun ReviewSummary(review: DashboardDTO.ReviewOverview, openReview: () -> Unit) {
    Panel("Лента", action = { FilledTonalButton(onClick = openReview) { Text("Открыть Ленту") } }) {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(14.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Detail("Сохранено ${count(review.savedTotal)}")
            Detail("Принято ${count(review.acceptedTotal)}")
            Detail("Отклонено ${count(review.rejectedTotal)}")
        }
    }
}

@Composable
private fun ActivityChart(data: DashboardDTO) {
    val days = data.activity14d.takeLast(14)
    val colors = LocalSemanticColors.current
    val showRatings = data.hasXY && days.any { it.ratings != null }
    val series = buildList {
        add(Triple("Арена", colors.info, days.map { it.arenaMatches }))
        add(Triple("Импорт", colors.teal, days.map { it.reviewDecisions }))
        if (showRatings) add(Triple("Оценки ${data.axisLabels()}", colors.warning, days.map { it.ratings ?: 0 }))
    }
    val peak = days.indices.maxOfOrNull { i -> series.sumOf { it.third[i] } } ?: 0
    Panel("Активность за 14 дней") {
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(14.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            series.forEach { (name, color, values) ->
                Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                    Box(Modifier.size(9.dp).background(color, CircleShape))
                    Detail("$name ${count(values.sum())}")
                }
            }
        }
        if (peak == 0) {
            Detail("За этот период действий нет")
            return@Panel
        }

        val measurer = rememberTextMeasurer()
        val axisStyle = MaterialTheme.typography.labelSmall.copy(color = MaterialTheme.colorScheme.onSurfaceVariant)
        val grid = MaterialTheme.colorScheme.outlineVariant
        val highlight = MaterialTheme.colorScheme.onSurface.copy(alpha = 0.08f)
        var selectedDate by rememberSaveable { mutableStateOf<String?>(null) }
        val maxLabel = measurer.measure(count(peak), style = axisStyle)
        val left = maxLabel.size.width + with(LocalDensity.current) { 10.dp.toPx() }
        val description = days.indices.joinToString(". ") { i ->
            days[i].date + " " + series.joinToString(", ") { (name, _, values) -> "$name ${values[i]}" }
        }
        Canvas(
            Modifier.fillMaxWidth().height(188.dp)
                .semantics { contentDescription = description }
                .pointerInput(days, left) {
                    detectTapGestures { point ->
                        val step = (size.width - left) / days.size
                        if (step > 0f && point.x >= left && point.x < size.width) {
                            val index = ((point.x - left) / step).toInt().coerceAtMost(days.lastIndex)
                            selectedDate = days[index].date
                        }
                    }
                },
        ) {
            fun label(text: String) = measurer.measure(text, style = axisStyle)
            val top = maxLabel.size.height / 2f
            val bottom = size.height - maxLabel.size.height - 8.dp.toPx()
            val step = (size.width - left) / days.size
            if (step <= 0f || bottom <= top) return@Canvas
            val scale = (bottom - top) / peak
            for (tick in listOf(0, peak / 2, peak).distinct()) {
                val y = bottom - tick * scale
                val text = label(count(tick))
                drawLine(grid, Offset(left, y), Offset(size.width, y), 1.dp.toPx())
                drawText(text, topLeft = Offset(left - 8.dp.toPx() - text.size.width, y - text.size.height / 2f))
            }
            val width = minOf(step * 0.65f, 34.dp.toPx())
            // Label backwards so the most recent date always fits on compact screens.
            var nextLeft = size.width
            for (index in days.indices.reversed()) {
                val day = days[index]
                val x = left + (index + 0.5f) * step
                if (day.date == selectedDate) {
                    drawRect(highlight, Offset(x - step / 2f, top), Size(step, bottom - top))
                }
                // Reserve space inside the bar so separators never inflate the day's total.
                val total = series.sumOf { it.third[index] }
                val gaps = (series.count { it.third[index] > 0 } - 1).coerceAtLeast(0)
                val gap = if (gaps == 0) 0f else minOf(1.dp.toPx(), total * scale / (2 * gaps))
                val segmentScale = if (total == 0) 0f else scale - gaps * gap / total
                var y = bottom
                series.forEach { (_, color, values) ->
                    if (values[index] == 0) return@forEach
                    val height = values[index] * segmentScale
                    y -= height
                    drawRect(color, Offset(x - width / 2f, y), Size(width, height))
                    y -= gap
                }
                val text = label(day.date.takeLast(5).split('-').reversed().joinToString("."))
                val start = (x - text.size.width / 2f).coerceAtMost(size.width - text.size.width)
                if (start >= 0f && start + text.size.width <= nextLeft) {
                    drawText(text, topLeft = Offset(start, bottom + 6.dp.toPx()))
                    nextLeft = start - 6.dp.toPx()
                }
            }
        }
        val selected = days.indexOfFirst { it.date == selectedDate }
        if (selected >= 0) {
            Detail(days[selected].date + " · " + series.joinToString(" · ") { (name, _, values) ->
                "$name ${count(values[selected])}"
            })
        }
    }
}

@Composable
private fun ArenaDetails(arena: DashboardDTO.ArenaOverview, navigate: (String?) -> Unit) {
    val colors = LocalSemanticColors.current
    Panel("Арена", action = { TextButton(onClick = { navigate("arena") }) { Text("К боям") } }) {
        Stat("Участвовали в боях", "${count(arena.compared)} · ${percent(arena.comparedPct)}")
        Stat("Связаны пружинами", "+${count(arena.springLinked)}")
        if (arena.matchDepth.isNotEmpty()) {
            SectionLabel("Боёв на изображение")
            arena.matchDepth.forEach { bucket ->
                val share = fraction(bucket.count, arena.pool)
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Stat(bucket.bucket, "${count(bucket.count)} · ${percent(share * 100.0)}")
                    Progress(share, if (bucket.bucket == "0") MaterialTheme.colorScheme.outline else colors.info)
                }
            }
        }
        HorizontalDivider()
        val graph = arena.graph
        SectionLabel("Граф боёв")
        Stat("Компоненты", count(graph.components))
        Stat("Крупнейшая цепь", "${count(graph.giantSize)} · ${percent(graph.giantPct)}")
        Stat("Изолированные пары", count(graph.isolatedPairs))
        Stat("Циклы", count(graph.cycles))
        Stat("Подтверждённые группы", count(arena.variants.confirmedGroups))
        Stat("Кандидаты в варианты", count(arena.variants.pendingCandidates))
        Row {
            TextButton(onClick = { navigate("arena-chains") }) { Text("Цепи") }
            TextButton(onClick = { navigate("arena-variants") }) { Text("Варианты") }
        }
        HorizontalDivider()
        if (arena.byRating.isNotEmpty()) {
            SectionLabel("Покрытие по рейтингам")
            arena.byRating.forEach { rating ->
                Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    Stat(rating.rating, "${count(rating.compared)} / ${count(rating.total)} · ${percent(rating.pct)}")
                    Progress(fraction(rating.compared, rating.total), ScoreColors.forRating(rating.rating))
                }
            }
        }
        SectionLabel("Метки импорта")
        FlowRow(
            horizontalArrangement = Arrangement.spacedBy(6.dp),
            verticalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            MetricPill("Импорт ${count(arena.byLabel.imported)}", tint = colors.positive)
            MetricPill("Отклонено ${count(arena.byLabel.noImport)}", tint = colors.negative)
            MetricPill("Без метки ${count(arena.byLabel.unlabelled)}")
        }
    }
}

@Composable
private fun Models(data: DashboardDTO, navigate: (String?) -> Unit) {
    val model = data.models.importModel
    Panel("Модели", action = { TextButton(onClick = { navigate("training") }) { Text("Обучение") } }) {
        Stat(if (data.hasRank) "Import / Rank" else "Import", model.revision?.take(12) ?: "—")
        if (model.candidateReady) Candidate()
        if (model.loaded) {
            Stat("ROC-AUC / BalAcc", "${decimal(model.validationAuc)} / ${decimal(model.validationBalAcc)}")
            model.trainAuc?.let { Stat("ROC-AUC на обучении", decimal(it)) }
            Stat("Auto-Prec / P@50", "${rate(model.validationAutoPrec)} / ${rate(model.validationP50)}")
            Stat("Порог импорта", decimal(model.threshold))
            model.uncertainty?.takeIf { it.size == 2 }?.let {
                Stat("Зона сомнения", "${decimal(it[0], 2)} … ${decimal(it[1], 2)}")
            }
            if (data.hasRank) {
                SectionLabel("Rank")
                Stat("Спирмен на валидации", decimal(model.validationSpearman))
                Stat("Спирмен на обучении", decimal(model.trainSpearman))
            } else {
                Stat("Спирмен / MAE", "${decimal(model.validationSpearman)} / ${decimal(model.validationMae)}")
            }
            Stat("Парная точность на обучении", rate(model.trainPairwiseAcc))
        } else {
            Detail("Модель импорта не загружена")
        }
        if (data.hasXY) {
            val axes = data.axisLabels()
            data.models.xyModel?.let { xy ->
                HorizontalDivider()
                Stat("Модель $axes", xy.revision?.take(12) ?: "—")
                if (xy.candidateReady) Candidate()
                if (xy.loaded) {
                    xy.encoderName?.let { Detail(it) }
                    Stat("OOF MAE ($axes)", "${decimal(xy.oofMaeX)} / ${decimal(xy.oofMaeY)}")
                    Stat("MAE на обучении ($axes)", "${decimal(xy.trainMaeX)} / ${decimal(xy.trainMaeY)}")
                } else {
                    Detail("Модель $axes не загружена")
                }
            }
            data.annotations?.let { annotations ->
                HorizontalDivider()
                SectionLabel("Разметка $axes")
                Stat("Всего оценок", count(annotations.total))
                if (annotations.meanX != null || annotations.meanY != null) {
                    Stat("Среднее ($axes)", "${signed(annotations.meanX)} / ${signed(annotations.meanY)}")
                }
                Stat("С pHash", percent(annotations.phashPct))
                val q = annotations.quadrants
                Stat("Квадранты ++ / +− / −+ / −−", listOf(q.pp, q.pn, q.np, q.nn).joinToString(" / ") { count(it) })
                val audit = annotations.audit
                Stat("Проверено", if (audit.sampled > 0) "${audit.reviewed} / ${audit.sampled}" else "Аудит не запускался")
                if (audit.reviewed > 0) {
                    Stat("Дрейф ($axes)", "${signed(audit.driftX)} / ${signed(audit.driftY)}")
                    Stat("MAE аудита ($axes)", "${decimal(audit.maeX, 2)} / ${decimal(audit.maeY, 2)}")
                }
                TextButton(onClick = { navigate("annotation") }) { Text("Открыть разметку") }
            }
        }
    }
}

@Composable
private fun Services(services: DashboardDTO.ServicesOverview, onDiagnostics: () -> Unit) {
    val colors = LocalSemanticColors.current
    Panel("Сервисы") {
        val mb = services.monbooru
        when {
            !mb.configured -> Stat("Monbooru", "Не настроен")
            mb.reachable -> Stat("Monbooru", "Доступен", colors.positive)
            else -> Stat("Monbooru", "Нет ответа", colors.negative)
        }
        mb.galleries.forEach { Stat(it.name, it.total?.let(::count) ?: "—") }
        HorizontalDivider()
        val worker = services.worker
        Stat("Обработчик Python", worker.device.ifBlank { "—" })
        Stat("Интерактивная очередь", count(worker.interactiveQueued))
        Stat("Фоновая очередь", count(worker.backgroundQueued))
        Stat("Скорер", if (services.scorer.configured) "Настроен" else "Не настроен")
        val db = services.monembeddb
        Stat("MonEmbedDB", if (db.mode == "off") "Выключен" else db.mode.uppercase().ifBlank { "—" })
        db.target?.takeIf { it.isNotBlank() }?.let { Stat("Адрес", it) }
        FilledTonalButton(onClick = onDiagnostics, modifier = Modifier.fillMaxWidth()) {
            Icon(Icons.Rounded.MonitorHeart, null, Modifier.size(18.dp))
            Text("Диагностика / SLA", Modifier.padding(start = 8.dp))
        }
    }
}

private fun DashboardDTO.axisLabels(): String {
    val x = axes?.x?.trim().orEmpty().ifBlank { "X" }
    val y = axes?.y?.trim().orEmpty().ifBlank { "Y" }
    return "$x / $y"
}

private data class HealthState(
    val snapshot: DeepHealth? = null,
    val error: String? = null,
    val loading: Boolean = false,
)

@Serializable
private data class DeepHealth(
    val status: String,
    @SerialName("uptime_seconds") val uptimeSeconds: Long? = null,
    val services: Map<String, Probe> = emptyMap(),
    val checks: Map<String, Probe> = emptyMap(),
    val alerts: List<HealthAlert> = emptyList(),
    val memory: Memory? = null,
    val backup: Backup? = null,
) {
    @Serializable
    data class Probe(
        val ok: Boolean,
        @SerialName("latency_ms") val latencyMs: Double? = null,
        val detail: String = "",
    )

    @Serializable
    data class HealthAlert(val severity: String, val title: String, val detail: String = "")

    @Serializable
    data class Memory(@SerialName("system_free_mb") val freeMb: Double? = null)

    @Serializable
    data class Backup(
        val ok: Boolean? = null,
        val error: String? = null,
        @SerialName("age_hours") val ageHours: Double? = null,
        @SerialName("verify_ok") val verifyOk: Boolean? = null,
        val stale: Boolean = false,
    )
}

@Serializable
private data class SlaSnapshot(
    @SerialName("total_requests") val totalRequests: Long,
    @SerialName("error_5xx_count") val errors: Long,
    @SerialName("breach_count") val breaches: Long,
    val classes: Map<String, Metrics> = emptyMap(),
    val routes: List<Metrics> = emptyList(),
    @SerialName("slow_requests") val slowRequests: List<SlowRequest> = emptyList(),
) {
    @Serializable
    data class SlowRequest(
        val timestamp: String,
        val route: String,
        val status: Int,
        @SerialName("duration_ms") val durationMs: Double,
        @SerialName("alert_ms") val alertMs: Double? = null,
    )

    @Serializable
    data class Metrics(
        val route: String? = null,
        @SerialName("sla_class") val slaClass: String? = null,
        val count: Long,
        @SerialName("p50_ms") val p50: Double,
        @SerialName("p95_ms") val p95: Double,
        @SerialName("p99_ms") val p99: Double? = null,
        @SerialName("target_p95_ms") val target: Double? = null,
        @SerialName("alert_ms") val alertMs: Double? = null,
        val status: String? = null,
        @SerialName("errors_5xx") val errors: Long,
        val breaches: Long,
    )
}

@Composable
private fun DiagnosticsSheet(
    appState: AppState,
    client: MonLearnerApiClient,
    health: HealthState,
    refreshHealth: () -> Unit,
    dismiss: () -> Unit,
) {
    var revision by remember { mutableIntStateOf(0) }
    var confirm by remember { mutableStateOf(false) }
    var resetting by remember { mutableStateOf(false) }
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    var snapshot by remember(revision) { mutableStateOf<Result<SlaSnapshot>?>(null) }
    LaunchedEffect(revision) {
        refreshHealth()
        snapshot = try {
            Result.success(client.get<SlaSnapshot>("/api/observability/sla"))
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            if (appState.handleUnauthorizedIfCurrent(client, e)) return@LaunchedEffect
            Result.failure(e)
        }
    }
    val sla = snapshot?.getOrNull()
    val busy = health.loading || snapshot == null || resetting
    val retry: () -> Unit = { revision++ }

    ModalBottomSheet(
        onDismissRequest = dismiss,
        modifier = Modifier.fillMaxHeight(0.92f),
        sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
    ) {
        Row(
            Modifier.fillMaxWidth().padding(horizontal = 16.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            Text("Диагностика / SLA", Modifier.weight(1f), style = MaterialTheme.typography.titleLarge)
            IconButton(onClick = retry, enabled = !busy) {
                Icon(Icons.Rounded.Refresh, "Обновить диагностику")
            }
            IconButton(onClick = dismiss) { Icon(Icons.Rounded.Close, "Закрыть") }
        }
        // The shell's toast is behind the modal window.
        ToastOverlay(appState.toast)
        if (busy) LinearProgressIndicator(Modifier.fillMaxWidth())
        LazyColumn(
            modifier = Modifier.fillMaxWidth().weight(1f),
            contentPadding = PaddingValues(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            health.error?.let { message ->
                item { Notice("warning", "Сервер", message, "Повторить", retry) }
            }
            health.snapshot?.let { result ->
                item { HealthDetails(result) }
                items(result.alerts) { alert ->
                    Notice(alert.severity, alert.title, probeDetail(alert.detail))
                }
            }
            snapshot?.exceptionOrNull()?.let { e ->
                item { Notice("warning", "SLA", failure("Не удалось загрузить статистику", e), "Повторить", retry) }
            }
            if (sla != null) {
                item {
                    Panel("Статистика SLA") {
                        Stat("Запросы", count(sla.totalRequests))
                        Stat("Превышения", count(sla.breaches))
                        Stat("Ошибки 5xx", count(sla.errors))
                        for ((name, metrics) in sla.classes) {
                            HorizontalDivider()
                            RequestMetrics(className(name), metrics)
                        }
                        TextButton(
                            onClick = { confirm = true },
                            enabled = !resetting,
                            colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
                        ) {
                            Text(if (resetting) "Сброс…" else "Сбросить SLA")
                        }
                    }
                }
                item {
                    SectionLabel("Медленные запросы")
                    if (sla.slowRequests.isEmpty()) Detail("Медленных запросов нет")
                }
                items(sla.slowRequests) { request ->
                    Column(verticalArrangement = Arrangement.spacedBy(4.dp)) {
                        Text(request.route, style = MaterialTheme.typography.labelLarge)
                        val limit = request.alertMs?.let { " · порог ${decimal(it, 1)} мс" }.orEmpty()
                        Detail(
                            "${timeLabel(request.timestamp)} · HTTP ${request.status} · ${decimal(request.durationMs, 1)} мс$limit",
                            if (request.status >= 500) LocalSemanticColors.current.negative
                            else MaterialTheme.colorScheme.onSurfaceVariant,
                        )
                    }
                }
                item {
                    SectionLabel("Маршруты")
                    if (sla.routes.isEmpty()) Detail("Запросов пока нет")
                }
                items(sla.routes) { metrics ->
                    val name = if (metrics.route == "OTHER") {
                        "Прочие · ${className(metrics.slaClass.orEmpty())}"
                    } else metrics.route ?: "—"
                    RequestMetrics(name, metrics)
                    HorizontalDivider(Modifier.padding(top = 12.dp))
                }
            }
        }
    }

    if (confirm) {
        AlertDialog(
            onDismissRequest = { confirm = false },
            title = { Text("Сбросить статистику SLA?") },
            text = { Text("Сервер обнулит счётчики и очистит список медленных запросов для всех пользователей.") },
            dismissButton = { TextButton(onClick = { confirm = false }) { Text("Отмена") } },
            confirmButton = {
                TextButton(
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
                    onClick = {
                        confirm = false
                        if (!resetting && appState.client === client) {
                            resetting = true
                            scope.launch {
                                try {
                                    val reply = client.postEmpty<Map<String, String>>("/api/observability/sla/reset")
                                    if (appState.client !== client) return@launch
                                    if (reply["status"] == "ok") {
                                        revision++
                                        haptic.performHapticFeedback(HapticFeedbackType.Confirm)
                                        appState.showToast("Статистика SLA сброшена")
                                    } else {
                                        appState.showToast("Сервер не подтвердил сброс SLA", isError = true)
                                    }
                                } catch (e: Exception) {
                                    if (e is CancellationException) throw e
                                    if (appState.handleUnauthorizedIfCurrent(client, e)) return@launch
                                    if (appState.client === client) {
                                        appState.showToast(failure("Не удалось сбросить SLA", e), isError = true)
                                    }
                                } finally {
                                    resetting = false
                                }
                            }
                        }
                    },
                ) { Text("Сбросить") }
            },
        )
    }
}

@Composable
private fun HealthDetails(health: DeepHealth) {
    val colors = LocalSemanticColors.current
    Panel("Сервер") {
        when (health.status) {
            "ok" -> Stat("Состояние", "В норме", colors.positive)
            "critical", "error" -> Stat("Состояние", "Критическое", colors.negative)
            else -> Stat("Состояние", "Есть предупреждения", colors.warning)
        }
        health.uptimeSeconds?.let { seconds ->
            val minutes = seconds / 60
            val uptime = when {
                minutes >= 1440 -> "${minutes / 1440} д ${minutes / 60 % 24} ч"
                minutes >= 60 -> "${minutes / 60} ч ${minutes % 60} мин"
                else -> "$minutes мин ${seconds % 60} с"
            }
            Stat("Время работы", uptime)
        }
        health.memory?.freeMb?.let { Stat("Свободно ОЗУ", "${decimal(it / 1024, 1)} ГБ") }
        health.backup?.let { backup ->
            val age = backup.ageHours?.let { "${decimal(it, 1)} ч назад" }
            val suffix = age?.let { " · $it" }.orEmpty()
            when {
                backup.error == "not configured" -> Stat("Резервная копия", "Не настроена")
                backup.verifyOk == false -> Stat("Резервная копия", "Ошибка проверки", colors.negative)
                backup.ok == false -> Stat("Резервная копия", "Сбой", colors.negative)
                backup.stale -> Stat("Резервная копия", "Устарела$suffix", colors.warning)
                backup.ok == true -> Stat("Резервная копия", "В норме$suffix", colors.positive)
                else -> Stat("Резервная копия", age ?: "Нет данных")
            }
            backup.error?.takeIf { it.isNotBlank() && it != "not configured" }?.let {
                Detail(it, colors.negative)
            }
        }
        HorizontalDivider()
        for ((key, probe) in health.checks + health.services) {
            val name = when (key) {
                "monlearner" -> "MonLearner"
                "python_worker" -> "Python"
                "monbooru" -> "Monbooru"
                "scorer" -> "Скорер"
                "monembeddb" -> "MonEmbedDB"
                else -> key
            }
            when {
                !probe.ok -> Stat(name, "Сбой", colors.negative)
                probe.detail == "not configured" -> Stat(name, "Не настроен")
                probe.detail == "ssh (not probed)" -> Stat(name, "SSH без проверки")
                else -> Stat(name, probe.latencyMs?.let { "Доступен · ${decimal(it, 1)} мс" } ?: "Доступен", colors.positive)
            }
        }
    }
}

@Composable
private fun RequestMetrics(name: String, metrics: SlaSnapshot.Metrics) {
    val colors = LocalSemanticColors.current
    Column(Modifier.fillMaxWidth(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
        when (metrics.status) {
            "ok" -> Stat(name, "В норме", colors.positive)
            "warn", "warning" -> Stat(name, "Предупреждение", colors.warning)
            "critical", "error" -> Stat(name, "Критическое", colors.negative)
            else -> Text(name, style = MaterialTheme.typography.labelLarge)
        }
        val limits = listOfNotNull(
            metrics.target?.let { "Цель p95 ${decimal(it, 1)} мс" },
            metrics.alertMs?.let { "Порог ${decimal(it, 1)} мс" },
        )
        if (limits.isNotEmpty()) Detail(limits.joinToString(" · "))
        if (metrics.count == 0L) {
            Detail("Нет запросов")
        } else {
            val p99 = metrics.p99?.let { " · p99 ${decimal(it, 1)} мс" }.orEmpty()
            Detail("p50 ${decimal(metrics.p50, 1)} мс · p95 ${decimal(metrics.p95, 1)} мс$p99")
            Detail(
                "Запросов ${count(metrics.count)} · превышений ${count(metrics.breaches)} · 5xx ${count(metrics.errors)}",
                if (metrics.errors > 0) colors.negative else MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
    }
}

private fun probeDetail(detail: String): String = when (detail) {
    "missing token" -> "Не задан токен"
    "worker exited" -> "Обработчик завершил работу"
    else -> detail
}

private fun className(name: String): String = when (name) {
    "interactive" -> "Интерактивные"
    "media" -> "Медиа"
    "ml" -> "Машинное обучение"
    "heavy" -> "Тяжёлые операции"
    else -> name
}

// API errors can include the raw response body. Keep it out of the dashboard.
private fun failure(message: String, cause: Throwable): String = when (val status = (cause as? ApiException)?.status) {
    null, 0 -> "$message. Проверьте соединение."
    200 -> "$message. Некорректный ответ сервера."
    else -> "$message (HTTP $status)."
}

private val russian = Locale.forLanguageTag("ru-RU")
private val timeFormat = DateTimeFormatter.ofPattern("HH:mm", russian)

private fun timeLabel(iso: String): String = try {
    timeFormat.format(Instant.parse(iso).atZone(ZoneId.systemDefault()))
} catch (_: DateTimeParseException) {
    iso.ifBlank { "—" }
}

private fun fraction(part: Int, total: Int): Float =
    if (total > 0) (part.toFloat() / total).coerceIn(0f, 1f) else 0f

private fun count(value: Number): String = String.format(russian, "%,d", value.toLong())
private fun decimal(value: Double?, digits: Int = 3): String =
    value?.let { String.format(russian, "%.${digits}f", it) } ?: "—"
private fun signed(value: Double?): String = value?.let { String.format(russian, "%+.2f", it) } ?: "—"
private fun percent(points: Double): String = "${decimal(points, 1)}%"
private fun rate(value: Double?): String = value?.let { percent(it * 100) } ?: "—"
