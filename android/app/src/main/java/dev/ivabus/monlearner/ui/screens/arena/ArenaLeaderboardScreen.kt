package dev.ivabus.monlearner.ui.screens.arena

import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyGridState
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ViewList
import androidx.compose.material.icons.rounded.ArrowDropDown
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.GridView
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilterChip
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.ArenaItemDTO
import dev.ivabus.monlearner.core.model.ArenaSubTab
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.EmptyStateView
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.RemoteImage
import dev.ivabus.monlearner.ui.components.ScoreScaleMode
import dev.ivabus.monlearner.ui.theme.ScoreColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.flow.first
import kotlinx.serialization.Serializable
import java.io.IOException
import kotlin.math.roundToInt

@Serializable
private data class LeaderboardPage(val items: List<ArenaItemDTO>, val total: Int)

private val boardSorts = mapOf(
    "elo_desc" to "Elo ↓", "elo_asc" to "Elo ↑", "score_desc" to "Скор ↓", "score_asc" to "Скор ↑",
    "matches_desc" to "Бои", "conflict_desc" to "Модель",
)
internal val arenaGalleries = mapOf("all" to "Все галереи", "default" to "Основная", "streaming" to "Поток")
private val boardRatings = mapOf(
    "all" to "Все рейтинги", "general" to "General", "sensitive" to "Sensitive",
    "questionable" to "Questionable", "explicit" to "Explicit", "unknown" to "Неизвестен",
)

@Composable
fun ArenaLeaderboardScreen(appState: AppState) {
    var search by rememberSaveable { mutableStateOf("") }
    var tags by rememberSaveable { mutableStateOf("") }
    var showTags by rememberSaveable { mutableStateOf(false) }
    var collapse by rememberArenaOption(appState, "leaderboard.collapse", "1", setOf("0", "1"))
    var sort by rememberArenaOption(appState, "leaderboard.sort", "score_desc", boardSorts.keys)
    var played by rememberArenaOption(appState, "leaderboard.played", "0", setOf("0", "1"))
    var view by rememberArenaOption(appState, "leaderboard.view", "list", setOf("list", "grid"))
    var gallery by rememberArenaOption(appState, "leaderboard.gallery", "all", arenaGalleries.keys)
    var rating by rememberArenaOption(appState, "leaderboard.rating", "all", boardRatings.keys)
    var refresh by remember { mutableIntStateOf(0) }
    val grid = view == "grid"
    val sfw = appState.sfw
    val effectiveRating = if (sfw) "general" else rating
    val client = appState.client
    val haptics = LocalHapticFeedback.current
    Column(Modifier.fillMaxSize()) {
        ArenaTabSearch(search, { search = it }, { refresh++ }) {
            BoardFilters(gallery, effectiveRating, sfw, { gallery = it }, { rating = it })
            IconButton(onClick = {
                haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                view = if (grid) "list" else "grid"
            }) {
                Icon(
                    if (grid) Icons.AutoMirrored.Rounded.ViewList else Icons.Rounded.GridView,
                    if (grid) "Список" else "Сетка",
                )
            }
        }
        Row(
            Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp),
            horizontalArrangement = Arrangement.spacedBy(6.dp),
        ) {
            ArenaOptionMenu(sort, boardSorts) { sort = it }
            FilterChip(
                selected = showTags,
                onClick = { showTags = !showTags; if (!showTags) tags = "" },
                label = { Text("Теги Monbooru") },
            )
            FilterChip(
                selected = played == "1",
                onClick = { played = if (played == "1") "0" else "1" },
                label = { Text("Только с боями") },
            )
            FilterChip(
                selected = collapse == "1",
                onClick = { collapse = if (collapse == "1") "0" else "1" },
                label = { Text("Свернуть варианты") },
            )
        }
        if (showTags) {
            val focus = LocalFocusManager.current
            OutlinedTextField(
                value = tags, onValueChange = { tags = it }, singleLine = true,
                modifier = Modifier.fillMaxWidth().padding(horizontal = 12.dp),
                label = { Text("Теги Monbooru") },
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                keyboardActions = KeyboardActions(onSearch = { focus.clearFocus() }),
                trailingIcon = {
                    IconButton(onClick = { tags = "" }) { Icon(Icons.Rounded.Close, "Очистить теги") }
                },
            )
        }
        if (sort == "conflict_desc") {
            Text(
                "Сначала наибольшие расхождения с моделью", Modifier.padding(horizontal = 16.dp),
                style = MaterialTheme.typography.bodySmall, color = MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        val query = listOf(
            "sort" to sort, "q" to search.trim(), "gallery" to gallery, "rating" to effectiveRating,
            "played_only" to played, "collapse_variants" to collapse, "monbooru_query" to tags.trim(),
        )
        if (appState.isTogglingSfw) {
            LoadingStateView()
        } else key(client, appState.sfwNonce, sfw, query, refresh, appState.arenaDataRevision) {
            val feed = remember {
                ArenaTabFeed<ArenaItemDTO>(
                    48, { it.md5 }, onError = { appState.handleUnauthorizedIfCurrent(client, it) },
                ) { offset, limit ->
                    val page = client.get<LeaderboardPage>(
                        "/api/arena/leaderboard",
                        query + listOf("limit" to limit.toString(), "offset" to offset.toString()),
                    )
                    check(!sfw || page.items.all { it.rating == "general" }) { "Рейтинг не соответствует режиму SFW." }
                    page.items to page.total
                }
            }
            ArenaTabGrid(
                feed, debounce = search.isNotBlank() || tags.isNotBlank(),
                columns = if (grid) GridCells.Adaptive(154.dp) else GridCells.Fixed(1),
                onLoaded = { reconcileArenaInspector(appState, ArenaSubTab.LEADERBOARD, feed.rows.asSequence()) },
            ) { item ->
                ArenaRankedCard(appState, item, grid)
            }
        }
    }
}

@Composable
private fun BoardFilters(
    gallery: String,
    rating: String,
    sfw: Boolean,
    onGallery: (String) -> Unit,
    onRating: (String) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        IconButton(onClick = { expanded = true }) {
            Icon(
                Icons.Rounded.Tune, "Галерея и рейтинг",
                tint = if (gallery != "all" || rating != "all") MaterialTheme.colorScheme.primary
                else MaterialTheme.colorScheme.onSurfaceVariant,
            )
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            arenaGalleries.forEach { (id, label) ->
                DropdownMenuItem(
                    text = { Text(label) },
                    trailingIcon = { if (gallery == id) Icon(Icons.Rounded.Check, null) },
                    onClick = { expanded = false; onGallery(id) },
                )
            }
            HorizontalDivider()
            boardRatings.forEach { (id, label) ->
                DropdownMenuItem(
                    text = { Text(label) },
                    trailingIcon = { if (rating == id) Icon(Icons.Rounded.Check, null) },
                    enabled = !sfw,
                    onClick = { expanded = false; onRating(id) },
                )
            }
        }
    }
}

// Shared by the leaderboard and ranked members of a chain.
@Composable
internal fun ArenaRankedCard(appState: AppState, item: ArenaItemDTO, grid: Boolean = false) {
    val active = appState.inspectedImage?.identity == InspectedImage.fromArena(item).identity
    val variants = item.variantCount ?: 0
    Surface(
        modifier = Modifier.fillMaxWidth().semantics { selected = active },
        shape = MaterialTheme.shapes.large,
        color = if (active) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.surfaceContainerLow,
        onClick = { appState.inspect(InspectedImage.fromArena(item), openPanel = true) },
    ) {
        Row(
            Modifier.padding(10.dp), verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp),
        ) {
            if (!grid) {
                RemoteImage(appState, item.previewUrl, null, Modifier.size(86.dp).clip(MaterialTheme.shapes.medium), 256)
            }
            Column(Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Text("#${item.rank ?: "–"}", style = MaterialTheme.typography.titleSmall)
                    Text(
                        "ID ${item.imageId}", Modifier.weight(1f).padding(start = 8.dp),
                        style = MaterialTheme.typography.labelMedium, color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                    if (variants > 1) {
                        Box(
                            Modifier.size(48.dp).clickable(onClickLabel = "Открыть группу вариантов") {
                                appState.openConfirmedVariantGroup(item.md5)
                            }.semantics { contentDescription = "Вариантов $variants" },
                            contentAlignment = Alignment.Center,
                        ) {
                            MetricPill("×$variants", tint = MaterialTheme.colorScheme.primary)
                        }
                    }
                }
                if (grid) {
                    RemoteImage(
                        appState, item.previewUrl, null,
                        Modifier.fillMaxWidth().aspectRatio(1f).clip(MaterialTheme.shapes.medium), 480,
                    )
                }
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                    MetricPill(ScoreScaleMode.SIGNED.format(item.score), tint = ScoreColors.forScore(item.score))
                    Text("${item.elo.roundToInt()} Elo", style = MaterialTheme.typography.bodyMedium)
                }
                val secondary = MaterialTheme.colorScheme.onSurfaceVariant
                Text(
                    "Поб. ${item.wins} · Пор. ${item.losses} · Нич. ${item.draws}",
                    style = MaterialTheme.typography.bodySmall, color = secondary,
                    modifier = Modifier.semantics {
                        contentDescription = "Побед ${item.wins}, поражений ${item.losses}, ничьих ${item.draws}"
                    },
                )
                val model = item.modelScore?.let { " · Модель ${ScoreScaleMode.SIGNED.format(it)}" }.orEmpty()
                Text("Боёв ${item.matches}$model", style = MaterialTheme.typography.bodySmall, color = secondary)
            }
        }
    }
}

// The three tabs share a query-scoped feed. The cursor counts server rows, including
// duplicates or locally filtered chains. A variant edit invalidates all pending appends.
internal class ArenaTabFeed<T>(
    private val pageSize: Int,
    val id: (T) -> String,
    private val include: (T) -> Boolean = { true },
    private val onError: (Exception) -> Unit,
    private val fetch: suspend (offset: Int, limit: Int) -> Pair<List<T>, Int>,
) {
    val rows = mutableStateListOf<T>()
    private val seen = mutableSetOf<String>()
    private var generation = 0
    var offset by mutableIntStateOf(0)
        private set
    var hasMore by mutableStateOf(true)
        private set
    var error by mutableStateOf<String?>(null)
        private set

    fun invalidate() { generation++ }

    suspend fun load(replace: Boolean = false) {
        val token = ++generation
        var cursor = if (replace) 0 else offset
        val end = if (replace) maxOf(pageSize, offset) else cursor + pageSize
        val batch = mutableListOf<T>()
        error = null
        try {
            var total: Int
            do {
                val page = fetch(cursor, minOf(end - cursor, 50))
                currentCoroutineContext().ensureActive()
                if (generation != token) return
                total = page.second
                check(page.first.isNotEmpty() || cursor >= total) { "Сервер не вернул следующую страницу." }
                cursor += page.first.size
                page.first.filterTo(batch, include)
            } while (cursor < minOf(end, total))
            if (replace) {
                seen.clear()
                rows.clear()
            }
            rows.addAll(batch.filter { seen.add(id(it)) })
            offset = cursor
            hasMore = cursor < total
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            currentCoroutineContext().ensureActive()
            onError(e)
            if (token != generation) return
            if (replace) {
                rows.clear()
                seen.clear()
                offset = 0
                hasMore = true
            }
            error = e.message ?: "Не удалось загрузить данные."
        }
    }
}

@Composable
internal fun <T> ArenaTabGrid(
    feed: ArenaTabFeed<T>,
    state: LazyGridState = rememberLazyGridState(),
    columns: GridCells = GridCells.Fixed(1),
    debounce: Boolean = false,
    paused: Boolean = false,
    onLoaded: () -> Unit = {},
    card: @Composable (T) -> Unit,
) {
    var retry by remember(feed) { mutableIntStateOf(0) }
    val failure = feed.error
    val cursor = feed.offset
    val more = feed.hasMore
    LaunchedEffect(feed, cursor, retry, paused, more) {
        if (paused || !more || (feed.error != null && retry == 0)) return@LaunchedEffect
        if (cursor == 0 && debounce && retry == 0) delay(250)
        if (feed.rows.isNotEmpty()) {
            snapshotFlow { state.layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: -1 }
                .first { it >= maxOf(0, feed.rows.size - 5) }
        }
        feed.load()
        if (cursor == 0) onLoaded()
    }
    when {
        feed.rows.isEmpty() && failure != null -> ErrorStateView(failure, onRetry = { retry++ })
        feed.rows.isEmpty() && more -> LoadingStateView()
        feed.rows.isEmpty() -> EmptyStateView(
            "Ничего не найдено", Icons.Rounded.Search, message = "Измените запрос или фильтры.",
        )
        else -> LazyVerticalGrid(
            columns = columns, state = state, modifier = Modifier.fillMaxSize(),
            contentPadding = PaddingValues(12.dp), horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp),
        ) {
            items(feed.rows.toList(), key = feed.id) { row -> card(row) }
            if (more) {
                item(span = { GridItemSpan(maxLineSpan) }) {
                    Column(Modifier.fillMaxWidth().padding(8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                        if (failure != null) {
                            Text(failure, style = MaterialTheme.typography.bodySmall)
                            TextButton(onClick = { retry++ }) { Text("Повторить") }
                        } else {
                            CircularProgressIndicator(Modifier.size(24.dp), strokeWidth = 2.dp)
                        }
                    }
                }
            }
        }
    }
}

@Composable
internal fun ArenaTabSearch(
    query: String,
    onQuery: (String) -> Unit,
    onRefresh: () -> Unit,
    enabled: Boolean = true,
    actions: @Composable RowScope.() -> Unit = {},
) {
    val focus = LocalFocusManager.current
    Row(Modifier.fillMaxWidth().padding(start = 12.dp, end = 4.dp, top = 6.dp), verticalAlignment = Alignment.CenterVertically) {
        OutlinedTextField(
            value = query, onValueChange = onQuery, singleLine = true, modifier = Modifier.weight(1f),
            enabled = enabled, shape = MaterialTheme.shapes.extraLarge,
            placeholder = { Text("ID или MD5", maxLines = 1) },
            leadingIcon = { Icon(Icons.Rounded.Search, null) },
            trailingIcon = if (query.isBlank()) null else {
                { IconButton(onClick = { onQuery("") }, enabled = enabled) { Icon(Icons.Rounded.Close, "Очистить поиск") } }
            },
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
            keyboardActions = KeyboardActions(onSearch = { focus.clearFocus() }),
        )
        actions()
        IconButton(onClick = onRefresh, enabled = enabled) { Icon(Icons.Rounded.Refresh, "Обновить") }
    }
}

@Composable
internal fun ArenaOptionMenu(
    value: String,
    choices: Map<String, String>,
    enabled: Boolean = true,
    onSelect: (String) -> Unit,
) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        TextButton(onClick = { expanded = true }, enabled = enabled) {
            Text(choices.getValue(value))
            Icon(Icons.Rounded.ArrowDropDown, "Выбрать")
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            choices.forEach { (id, label) ->
                DropdownMenuItem(
                    text = { Text(label) },
                    trailingIcon = { if (id == value) Icon(Icons.Rounded.Check, null) },
                    onClick = { expanded = false; onSelect(id) },
                )
            }
        }
    }
}

@Composable
internal fun rememberArenaOption(
    appState: AppState,
    name: String,
    initial: String,
    allowed: Set<String>,
): MutableState<String> {
    val option = remember(appState, name) { mutableStateOf(initial) }
    LaunchedEffect(appState, name) {
        val key = "arena.$name"
        try {
            var saved = appState.getPreferenceString(key)?.takeIf { it in allowed } ?: initial
            if (option.value == initial) option.value = saved
            snapshotFlow { option.value }.collect { value ->
                if (value != saved) {
                    appState.putPreferenceString(key, value)
                    saved = value
                }
            }
        } catch (_: IOException) {
            appState.showToast("Не удалось сохранить настройки Арены.", isError = true)
        }
    }
    return option
}

internal fun reconcileArenaInspector(appState: AppState, tab: ArenaSubTab, items: Sequence<ArenaItemDTO>) {
    if (appState.selectedSection != AppSection.ARENA || appState.arenaTab != tab || appState.isTogglingSfw) return
    val selected = appState.inspectedImage ?: return
    val item = items.firstOrNull { it.md5 == selected.md5 && it.imageId == selected.imageId && it.gallery == selected.gallery }
    if (item == null) appState.clearInspector()
    else if (InspectedImage.fromArena(item) != selected) appState.inspect(InspectedImage.fromArena(item), openPanel = false)
}
