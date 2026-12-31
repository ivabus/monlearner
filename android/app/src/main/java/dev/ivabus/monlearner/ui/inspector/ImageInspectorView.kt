package dev.ivabus.monlearner.ui.inspector

import android.content.ClipData
import android.text.format.Formatter
import androidx.compose.foundation.background
import androidx.compose.foundation.combinedClickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.automirrored.rounded.OpenInNew
import androidx.compose.material.icons.rounded.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalClipboard
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalUriHandler
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.ArtistStatDTO
import dev.ivabus.monlearner.core.model.ExplainNeighborDTO
import dev.ivabus.monlearner.core.model.ExplainResultDTO
import dev.ivabus.monlearner.core.model.ExplainTagDTO
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.*
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import dev.ivabus.monlearner.ui.theme.ScoreColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlin.math.roundToInt

@Composable
fun ImageInspectorPanel(appState: AppState, isSheet: Boolean = false, onDismiss: (() -> Unit)? = null) {
    val item = appState.inspectedImage
    val details = appState.explainResult
    val haptics = LocalHapticFeedback.current
    val showDetails = item != null && !item.hideScores && !appState.isTogglingSfw
    val id = if (showDetails) details?.imageId?.takeIf { it.isNotBlank() } ?: item?.imageId.orEmpty() else ""
    val dismiss = onDismiss ?: { appState.setInspectorVisible(false) }
    Column(Modifier.fillMaxSize()) {
        Row(
            Modifier.fillMaxWidth().heightIn(min = 56.dp).padding(horizontal = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
        ) {
            if (showDetails && appState.inspectorHistory.isNotEmpty()) {
                IconButton(onClick = {
                    haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                    appState.popInspector()
                }) {
                    Icon(Icons.AutoMirrored.Rounded.ArrowBack, "Предыдущее изображение")
                }
            }
            Text(
                if (id.isBlank()) "Инспектор" else "#$id",
                Modifier.weight(1f).padding(start = 8.dp), style = MaterialTheme.typography.titleMedium,
                maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
            if (item != null && showDetails) {
                IconButton(onClick = { appState.loadExplain(item) }, enabled = !appState.isLoadingExplain) {
                    if (appState.isLoadingExplain) CircularProgressIndicator(Modifier.size(20.dp), strokeWidth = 2.dp)
                    else Icon(Icons.Rounded.Refresh, "Обновить сведения")
                }
            }
            if (isSheet) {
                IconButton(onClick = dismiss) { Icon(Icons.Rounded.Close, "Закрыть инспектор") }
            }
        }
        HorizontalDivider()
        when {
            appState.isTogglingSfw -> LoadingStateView("Изменение режима SFW…")
            item == null -> EmptyStateView(
                "Ничего не выбрано", Icons.Rounded.Image,
                message = "Выберите изображение, чтобы увидеть оценки, теги, статистику художника и похожие работы.",
            )
            else -> key(item.identity, item.hideScores, appState.sfwNonce) {
                BoxWithConstraints(Modifier.fillMaxSize()) {
                    val paired = isSheet && maxWidth >= 648.dp && LocalDensity.current.fontScale <= 1.3f
                    val scroll = Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(14.dp)
                    if (item.hideScores) {
                        val side = when {
                            appState.selectedSection != AppSection.ARENA -> ""
                            item.imageId == "A" || item.imageId == "B" -> " · ${item.imageId}"
                            else -> " · A / B"
                        }
                        Column(scroll, verticalArrangement = Arrangement.spacedBy(14.dp)) {
                            Text("Слепой режим$side", style = MaterialTheme.typography.titleMedium)
                            HeroPreview(appState, item, Modifier.fillMaxWidth().height(268.dp))
                        }
                    } else {
                        fun navigate(destination: AppSection, action: () -> Unit) {
                            action()
                            if (appState.selectedSection != destination) return
                            haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                            if (isSheet) dismiss()
                        }
                        InspectorDetails(
                            appState, item, id, paired, scroll,
                            openViewer = { query -> navigate(AppSection.VIEWER) { appState.openInViewer(query) } },
                            onHeatmap = { gallery ->
                                navigate(AppSection.INFERENCE) { appState.openInInference(item.md5, gallery) }
                            },
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun InspectorPair(paired: Boolean, content: @Composable (Modifier) -> Unit) {
    if (paired) {
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(14.dp)) {
            content(Modifier.weight(1f))
        }
    } else {
        content(Modifier.fillMaxWidth())
    }
}

@Composable
private fun InspectorDetails(
    appState: AppState,
    item: InspectedImage,
    id: String,
    paired: Boolean,
    modifier: Modifier,
    openViewer: (String) -> Unit,
    onHeatmap: (String) -> Unit,
) {
    val details = appState.explainResult
    val gap = Arrangement.spacedBy(14.dp)
    Column(modifier, verticalArrangement = gap) {
        InspectorPair(paired) { cell ->
            Column(cell, verticalArrangement = gap) {
                ImageSummary(appState, item, id, onHeatmap)
            }
            ScoresCard(appState, item, details, cell)
        }
        appState.explainError?.let { error ->
            Text(error, style = MaterialTheme.typography.bodyMedium, color = MaterialTheme.colorScheme.error)
            OutlinedButton(onClick = { appState.loadExplain(item) }) { Text("Повторить") }
        }
        InspectorPair(paired) { cell ->
            ArenaCard(item, details, cell)
            val artists = details?.artistStats.orEmpty()
            if (artists.isNotEmpty()) {
                Column(cell, verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    ArtistStats(artists, openViewer)
                }
            }
        }
        Tags(details?.tags.orEmpty(), openViewer)
        if (appState.config?.similarityEnabled != false && details?.similarityDisabled != true) {
            if (details != null) Neighbors(appState, details)
            else if (appState.isLoadingExplain) {
                Text("Поиск похожих изображений…", style = MaterialTheme.typography.bodyMedium)
            }
        }
        if (item.md5.isNotBlank()) {
            HorizontalDivider()
            Row(verticalAlignment = Alignment.CenterVertically) {
                Column(Modifier.weight(1f)) {
                    Text("MD5", style = MaterialTheme.typography.labelSmall)
                    Text(item.md5, fontFamily = FontFamily.Monospace, style = MaterialTheme.typography.bodySmall)
                }
                CopyButton(item.md5, "MD5")
            }
        }
    }
}

@Composable
private fun HeroPreview(appState: AppState, item: InspectedImage, modifier: Modifier) {
    val serverRating = appState.explainResult?.rating
    val rating = item.rating ?: serverRating
    val verified = rating == null && item.sfwVerified && appState.selectedSection != AppSection.MAP
    val safe = (rating == "general" || verified) && (serverRating == null || serverRating == "general")
    val path = item.previewUrl.ifBlank { item.originalUrl.orEmpty() }
    Box(
        modifier.clip(MaterialTheme.shapes.medium).background(MaterialTheme.colorScheme.surfaceContainerHigh),
        contentAlignment = Alignment.Center,
    ) {
        when {
            appState.sfw && !safe -> Text(
                "Скрыто в режиме SFW", Modifier.padding(8.dp),
                textAlign = TextAlign.Center, style = MaterialTheme.typography.bodySmall,
            )
            path.isBlank() -> Icon(Icons.Rounded.Image, "Нет превью")
            else -> RemoteImage(appState, path, "Превью", Modifier.fillMaxSize().padding(3.dp))
        }
    }
}

@Composable
private fun ImageSummary(appState: AppState, item: InspectedImage, id: String, onHeatmap: (String) -> Unit) {
    val details = appState.explainResult
    val gallery = details?.gallery?.takeIf { it.isNotBlank() } ?: item.gallery
    val external = appState.selectedSection == AppSection.URL_FEED &&
        (item.gallery.isBlank() || item.md5.isBlank())
    val rating = item.rating ?: details?.rating
    val page = details?.page?.takeIf { it.isNotBlank() } ?: item.pageUrl
    val context = LocalContext.current
    val colors = LocalSemanticColors.current
    val meta = buildList {
        val w = details?.width
        val h = details?.height
        if (w != null && h != null && w > 0 && h > 0) add("$w × $h")
        details?.fileSize?.takeIf { it > 0 }?.let { add(Formatter.formatShortFileSize(context, it.toLong())) }
    }.joinToString(" · ")
    val stacked = LocalDensity.current.fontScale > 1.3f
    if (stacked) HeroPreview(appState, item, Modifier.fillMaxWidth().height(180.dp))
    Row(horizontalArrangement = Arrangement.spacedBy(12.dp), verticalAlignment = Alignment.CenterVertically) {
        if (!stacked) HeroPreview(appState, item, Modifier.width(108.dp).height(132.dp))
        Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text(
                    if (id.isBlank()) "Изображение" else "#$id",
                    Modifier.weight(1f, fill = false), style = MaterialTheme.typography.titleMedium,
                )
                if (id.isNotBlank()) CopyButton(id, "ID")
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                if (gallery.isNotBlank()) Text(gallery, style = MaterialTheme.typography.bodySmall)
                if (!rating.isNullOrBlank()) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Box(Modifier.size(7.dp).background(ScoreColors.forRating(rating), CircleShape))
                        Spacer(Modifier.width(4.dp))
                        Text(rating, style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
            (details?.label ?: item.label)?.let { label ->
                MetricPill(
                    if (label == 1) "Принято" else "Отклонено",
                    tint = if (label == 1) colors.positive else colors.negative, monospaced = false,
                )
            }
            if (meta.isNotEmpty()) Text(meta, style = MaterialTheme.typography.bodySmall)
        }
    }
    FlowRow(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
        OutlinedButton(
            onClick = { onHeatmap(gallery) },
            enabled = !external && item.md5.isNotBlank() &&
                (appState.selectedSection != AppSection.INFERENCE || gallery.isNotBlank()),
            contentPadding = PaddingValues(horizontal = 12.dp),
        ) {
            Icon(Icons.Rounded.CenterFocusStrong, null, Modifier.size(18.dp))
            Spacer(Modifier.width(6.dp))
            Text("Хитмап")
        }
        if (!page.isNullOrBlank()) {
            val openPage = pageAction(appState, page)
            OutlinedButton(onClick = openPage, contentPadding = PaddingValues(horizontal = 12.dp)) {
                Icon(Icons.AutoMirrored.Rounded.OpenInNew, null, Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text(if (external) "Источник" else "Monbooru")
            }
        }
    }
}

@Composable
private fun pageAction(appState: AppState, page: String): () -> Unit {
    val uriHandler = LocalUriHandler.current
    return {
        // Arena cards without a SHA-256 may link to the server's original image path.
        val url = if (page.startsWith("/")) appState.client.resolveUrlString(page) else page
        val target = MonLearnerApiClient.validatedServerUrl(url)
        if (target == null) {
            appState.showToast("Некорректная ссылка", isError = true)
        } else {
            try {
                uriHandler.openUri(target.toString())
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                appState.showToast("Не удалось открыть ссылку", isError = true)
            }
        }
    }
}

@Composable
private fun CopyButton(value: String, field: String) {
    val clipboard = LocalClipboard.current.nativeClipboard
    val haptics = LocalHapticFeedback.current
    var copied by remember(value) { mutableStateOf(false) }
    LaunchedEffect(copied) {
        if (copied) {
            delay(1400)
            copied = false
        }
    }
    IconButton(onClick = {
        clipboard.setPrimaryClip(ClipData.newPlainText(field, value))
        haptics.performHapticFeedback(HapticFeedbackType.Confirm)
        copied = true
    }) {
        if (copied) Icon(Icons.Rounded.Check, "Скопировано", tint = LocalSemanticColors.current.positive)
        else Icon(Icons.Rounded.ContentCopy, "Скопировать $field", Modifier.size(20.dp))
    }
}

@Composable
private fun ScoresCard(appState: AppState, item: InspectedImage, details: ExplainResultDTO?, modifier: Modifier) {
    val importScore = details?.importScore ?: item.modelScore
    val rank = details?.rank ?: item.modelRank
    val recommendation = details?.recommendation?.trim()?.takeIf { it.isNotEmpty() }
    val band = details?.uncertaintyBand?.takeIf { it.size == 2 && it[0] <= it[1] }
    if (importScore == null && rank == null && details?.x == null && details?.y == null &&
        recommendation == null && band == null
    ) return
    val axes = details?.axes ?: appState.axes
    val scale = ScoreScaleMode.fromImportMode(appState.config?.activeImport?.mode)
    val colors = LocalSemanticColors.current
    Card(modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(12.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Оценки", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                if (scale == ScoreScaleMode.SIGNED || (importScore == null && band == null)) {
                    Text("−10 … +10", style = MaterialTheme.typography.labelSmall)
                }
            }
            if (recommendation != null) {
                val label = when (recommendation.lowercase()) {
                    "recommended" -> "Рекомендовано"
                    "uncertain" -> "Сомнение"
                    "rejected" -> "Отклонено"
                    else -> recommendation
                }
                MetricPill(label, tint = ScoreColors.forCategory(recommendation), monospaced = false)
            }
            if (importScore != null) {
                val threshold = details?.threshold
                val cutoff = threshold ?: if (scale == ScoreScaleMode.PROBABILITY) 0.5 else 0.0
                val tint = when {
                    recommendation != null -> ScoreColors.forCategory(recommendation)
                    band != null && importScore in band[0]..band[1] -> colors.warning
                    importScore >= cutoff -> colors.positive
                    else -> colors.negative
                }
                ScoreGauge(
                    "Import", importScore, tint, deviation = details?.importStd,
                    threshold = threshold, scale = scale,
                )
            }
            if (band != null) {
                Text(
                    "Зона сомнения: [${scale.format(band[0])}, ${scale.format(band[1])}]",
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
            if (rank != null) ScoreGauge("Rank", rank, colors.purple, deviation = details?.rankStd)
            details?.x?.let { ScoreGauge(axes.styleAxisTitle, it, colors.info) }
            details?.y?.let { ScoreGauge(axes.qualityAxisTitle, it, colors.teal) }
        }
    }
}

@Composable
private fun ArenaCard(item: InspectedImage, details: ExplainResultDTO?, modifier: Modifier) {
    val arena = details?.arena
    val score = arena?.score ?: item.score
    val elo = arena?.elo ?: item.elo
    val matches = arena?.matches ?: item.matches
    if (score == null && elo == null && matches == null) return
    Card(modifier.fillMaxWidth()) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            if (score != null) ScoreGauge("Арена", score, ScoreColors.forScore(score))
            else Text("Арена", style = MaterialTheme.typography.titleMedium)
            if (elo != null || matches != null) {
                Row(Modifier.fillMaxWidth()) {
                    if (elo != null) ArenaMetric("Elo", elo.roundToInt())
                    if (matches != null) ArenaMetric("Боёв", matches)
                }
            }
            if (arena != null) {
                HorizontalDivider()
                Row(Modifier.fillMaxWidth()) {
                    ArenaMetric("Побед", arena.wins)
                    ArenaMetric("Поражений", arena.losses)
                    ArenaMetric("Ничьих", arena.draws)
                }
            }
        }
    }
}

@Composable
private fun RowScope.ArenaMetric(label: String, value: Int) {
    Column(Modifier.weight(1f)) {
        Text(label, style = MaterialTheme.typography.labelSmall, color = MaterialTheme.colorScheme.onSurfaceVariant)
        Text(value.toString(), style = MaterialTheme.typography.titleMedium)
    }
}

@Composable
private fun ArtistStats(artists: List<ArtistStatDTO>, openViewer: (String) -> Unit) {
    Text("Статистика художника", style = MaterialTheme.typography.titleMedium)
    artists.forEach { artist ->
        val rate = artist.rate.coerceIn(0.0, 1.0)
        Card(
            onClick = { openViewer("artist:${artist.artist.replace(' ', '_')}") },
            modifier = Modifier.fillMaxWidth(),
        ) {
            Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text(artist.artist, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
                    Icon(Icons.Rounded.Search, "Работы художника", Modifier.size(20.dp))
                }
                Text(
                    "Принято ${artist.imported} · Отклонено ${artist.rejected} · ${(rate * 100).roundToInt()}%",
                    style = MaterialTheme.typography.bodySmall,
                )
                LinearProgressIndicator(progress = { rate.toFloat() }, modifier = Modifier.fillMaxWidth())
            }
        }
    }
}

@Composable
private fun Tags(tags: List<ExplainTagDTO>, openViewer: (String) -> Unit) {
    if (tags.isEmpty()) return
    val clipboard = LocalClipboard.current.nativeClipboard
    val haptics = LocalHapticFeedback.current
    var expanded by remember { mutableStateOf(false) }
    val limit = 14
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text("Теги (${tags.size})", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
        if (tags.size > limit) {
            TextButton(onClick = { expanded = !expanded }) {
                Text(if (expanded) "Свернуть" else "Все ${tags.size}")
            }
        }
    }
    FlowRow(
        horizontalArrangement = Arrangement.spacedBy(6.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp),
    ) {
        (if (expanded) tags else tags.take(limit)).forEach { tag ->
            val query = if (tag.category == "general") tag.name else tag.id
            val color = ScoreColors.forTagCategory(tag.category)
            Text(
                tag.name,
                Modifier.clip(MaterialTheme.shapes.small).background(color.copy(alpha = 0.14f))
                    .combinedClickable(
                        role = Role.Button,
                        onClickLabel = "Искать в Просмотре",
                        onClick = { openViewer(query) },
                        onLongClickLabel = "Скопировать тег",
                        onLongClick = {
                            clipboard.setPrimaryClip(ClipData.newPlainText("Тег", query))
                            haptics.performHapticFeedback(HapticFeedbackType.LongPress)
                        },
                    ).padding(horizontal = 10.dp, vertical = 9.dp),
                style = MaterialTheme.typography.bodyMedium,
            )
        }
    }
}

private enum class NeighborFilter(val title: String) {
    ALL("Все"), ACCEPTED("Принятые"), REJECTED("Отклонённые")
}

@Composable
private fun Neighbors(appState: AppState, details: ExplainResultDTO) {
    val sfw = appState.sfw
    val groups = remember(details, sfw) {
        fun visible(items: List<ExplainNeighborDTO>) = if (sfw) items.filter { it.rating == "general" } else items
        val all = visible(details.neighbors)
        mapOf(
            NeighborFilter.ALL to all,
            NeighborFilter.ACCEPTED to visible(details.defaultNeighbors ?: all.filter { it.label == 1 }),
            NeighborFilter.REJECTED to visible(details.rejectedNeighbors ?: all.filter { it.label == 0 }),
        )
    }
    var selected by remember { mutableStateOf(NeighborFilter.ALL) }
    val neighbors = groups.getValue(selected)
    Text("Похожие изображения", style = MaterialTheme.typography.titleMedium)
    if (groups.any { (key, items) -> key != NeighborFilter.ALL && items.isNotEmpty() }) {
        FlowRow(
            Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            NeighborFilter.entries.forEach { filter ->
                FilterChip(
                    selected = selected == filter,
                    onClick = { selected = filter },
                    label = { Text("${filter.title} (${groups.getValue(filter).size})") },
                )
            }
        }
    }
    if (neighbors.isEmpty()) {
        Text(
            details.problem ?: "В этой категории нет похожих изображений.",
            style = MaterialTheme.typography.bodyMedium,
        )
    }
    neighbors.take(9).chunked(3).forEach { row ->
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            row.forEach { neighbor ->
                key(neighbor.md5, neighbor.gallery, neighbor.imageId) {
                    NeighborTile(appState, neighbor, Modifier.weight(1f))
                }
            }
            repeat(3 - row.size) { Spacer(Modifier.weight(1f)) }
        }
    }
}

@Composable
private fun NeighborTile(appState: AppState, neighbor: ExplainNeighborDTO, modifier: Modifier) {
    val clipboard = LocalClipboard.current.nativeClipboard
    val haptics = LocalHapticFeedback.current
    val colors = LocalSemanticColors.current
    var menu by remember { mutableStateOf(false) }
    val inspect = {
        menu = false
        haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
        appState.inspectNeighbor(
            InspectedImage(
                md5 = neighbor.md5,
                imageId = neighbor.imageId.orEmpty(),
                gallery = neighbor.gallery.orEmpty(),
                previewUrl = neighbor.previewUrl.orEmpty(),
                pageUrl = neighbor.page,
                rating = neighbor.rating,
                modelScore = neighbor.importScore,
                modelRank = neighbor.rank,
                label = neighbor.label,
            ),
        )
    }
    val percent = (neighbor.similarity * 100).roundToInt()
    Column(
        modifier.clip(MaterialTheme.shapes.small).combinedClickable(
            role = Role.Button, onClickLabel = "Инспектировать", onClick = inspect,
            onLongClickLabel = "Действия с изображением", onLongClick = { menu = true },
        ),
        horizontalAlignment = Alignment.CenterHorizontally,
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        Box(
            Modifier.fillMaxWidth().aspectRatio(1f).clip(MaterialTheme.shapes.small)
                .background(MaterialTheme.colorScheme.surfaceContainerHigh),
            contentAlignment = Alignment.Center,
        ) {
            RemoteImage(
                appState, neighbor.previewUrl.orEmpty(), "Похожее изображение",
                Modifier.fillMaxSize(), maxPixelSize = 220,
            )
            DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                val scale = ScoreScaleMode.fromImportMode(appState.config?.activeImport?.mode)
                val summary = buildList {
                    add("Сходство $percent%")
                    neighbor.importScore?.let { add("Import ${scale.format(it)}") }
                    neighbor.rank?.let { add("Rank ${ScoreScaleMode.SIGNED.format(it)}") }
                    neighbor.x?.let { add("X ${ScoreScaleMode.SIGNED.format(it)}") }
                    neighbor.y?.let { add("Y ${ScoreScaleMode.SIGNED.format(it)}") }
                }
                Text(
                    summary.joinToString(" · "), Modifier.widthIn(max = 280.dp).padding(16.dp),
                    style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
                )
                HorizontalDivider()
                DropdownMenuItem(text = { Text("Инспектировать") }, onClick = inspect)
                neighbor.page?.takeIf { it.isNotBlank() }?.let { page ->
                    val openPage = pageAction(appState, page)
                    DropdownMenuItem(text = { Text("Открыть в Monbooru") }, onClick = {
                        menu = false
                        openPage()
                    })
                }
                DropdownMenuItem(text = { Text("Скопировать MD5") }, onClick = {
                    menu = false
                    clipboard.setPrimaryClip(ClipData.newPlainText("MD5", neighbor.md5))
                    haptics.performHapticFeedback(HapticFeedbackType.Confirm)
                })
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(4.dp)) {
            neighbor.label?.let {
                if (it == 1) Icon(Icons.Rounded.CheckCircle, "Принято", Modifier.size(14.dp), colors.positive)
                else Icon(Icons.Rounded.RemoveCircle, "Отклонено", Modifier.size(14.dp), colors.negative)
            }
            Text("$percent%", style = MaterialTheme.typography.labelMedium)
        }
    }
}
