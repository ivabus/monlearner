package dev.ivabus.monlearner.ui.screens.collection

import android.os.SystemClock
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.displayCutoutPadding
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.imePadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.GridItemSpan
import androidx.compose.foundation.lazy.grid.LazyGridState
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.itemsIndexed
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.pager.HorizontalPager
import androidx.compose.foundation.pager.rememberPagerState
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.selection.toggleable
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.ArrowDropDown
import androidx.compose.material.icons.rounded.BrokenImage
import androidx.compose.material.icons.rounded.Close
import androidx.compose.material.icons.rounded.GridView
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.LocalFireDepartment
import androidx.compose.material.icons.rounded.Pause
import androidx.compose.material.icons.rounded.PhotoLibrary
import androidx.compose.material.icons.rounded.PlayArrow
import androidx.compose.material.icons.rounded.Search
import androidx.compose.material.icons.rounded.Shuffle
import androidx.compose.material.icons.rounded.SkipNext
import androidx.compose.material.icons.rounded.SkipPrevious
import androidx.compose.material.icons.rounded.Tune
import androidx.compose.material3.AssistChip
import androidx.compose.material3.Button
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.FilledIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.material3.rememberModalBottomSheetState
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableFloatStateOf
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateListOf
import androidx.compose.runtime.mutableStateMapOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.focus.onFocusChanged
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalFocusManager
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.platform.LocalView
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.clearAndSetSemantics
import androidx.compose.ui.text.TextRange
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.input.TextFieldValue
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.window.Dialog
import androidx.compose.ui.window.DialogProperties
import androidx.compose.ui.window.DialogWindowProvider
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import androidx.lifecycle.compose.LifecycleResumeEffect
import coil3.network.HttpException
import coil3.request.ErrorResult
import coil3.request.ImageRequest
import coil3.request.SuccessResult
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.ExplainTagDTO
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.model.ViewerSeed
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.EmptyStateView
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.RemoteImage
import dev.ivabus.monlearner.ui.components.ZoomableRemoteImage
import dev.ivabus.monlearner.ui.inspector.ImageInspectorPanel
import dev.ivabus.monlearner.ui.theme.ScoreColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

private const val PREFERENCES = "monlearner.viewer.settings"
private val intervals = listOf(3, 5, 8, 12)
private val defaultGalleries = mapOf("default" to "Основная", "streaming" to "Поток")
private val sorts = mapOf(
    "" to "По умолчанию",
    "newest" to "Новые",
    "filesize" to "Размер файла",
    "order" to "Порядок коллекции",
    "random" to "Случайно",
)
private val orders = mapOf("" to "По умолчанию", "asc" to "По возрастанию", "desc" to "По убыванию")
private val ratings = mapOf(
    "general" to "До general",
    "sensitive" to "До sensitive",
    "questionable" to "До questionable",
    "explicit" to "Все",
)

@Serializable
private enum class TileSize(val title: String, val minWidth: Int) {
    COMPACT("Мелкие", 84), NORMAL("Средние", 112), LARGE("Крупные", 156),
}

@Serializable
private data class ViewerFilters(
    val query: String = "",
    val gallery: String = "default",
    val sort: String = "",
    val order: String = "",
    val maxRating: String = "explicit",
    val hideVariants: Boolean = false,
)

@Serializable
private data class ViewerSettings(
    val filters: ViewerFilters = ViewerFilters(),
    val tileSize: TileSize = TileSize.NORMAL,
    val interval: Int = 5,
)

@Serializable
private data class ViewerItem(
    val id: String,
    val md5: String,
    val gallery: String,
    val rating: String? = null,
    @SerialName("preview_url") val preview: String,
    @SerialName("image_url") val original: String,
    val page: String? = null,
) {
    val key: String get() = "$gallery:$id:$md5"

    fun inspected(sfw: Boolean) = InspectedImage(
        md5 = md5,
        imageId = id,
        gallery = gallery,
        previewUrl = preview,
        originalUrl = original,
        pageUrl = page,
        rating = rating,
        sfwVerified = sfw && rating == "general",
    )
}

@Serializable
private data class ViewerPage(
    val results: List<ViewerItem>,
    val galleries: List<String> = emptyList(),
    val page: Int,
    val total: Int,
    @SerialName("has_more") val hasMore: Boolean,
    @SerialName("variant_check_failed") val failedChecks: Int = 0,
)

@Serializable
private data class ViewerTags(val results: List<ExplainTagDTO>)

// Each submitted search owns its page cursor, seed and deduplication set.
private class ViewerResults(
    private val appState: AppState,
    private val filters: ViewerFilters,
    private val sfw: Boolean,
) {
    private val client = appState.client
    var galleries by mutableStateOf(defaultGalleries)
        private set
    private val seed = if (filters.sort == "random") ViewerSeed.generate() else null
    private val seen = mutableSetOf<String>()
    private var page = 0
    val items = mutableStateListOf<ViewerItem>()
    var total by mutableIntStateOf(0)
        private set
    var failedChecks by mutableIntStateOf(0)
        private set
    var hasMore by mutableStateOf(true)
        private set
    var loading by mutableStateOf(false)
        private set
    var error by mutableStateOf<String?>(null)
        private set
    var paused by mutableStateOf(false)
        private set

    val slideCount: String get() = when {
        !hasMore -> items.size.toString()
        filters.hideVariants -> "${items.size}+"
        else -> total.toString()
    }

    private fun parameters(next: Int): List<Pair<String, String>> = buildList {
        add("page" to next.toString())
        add("limit" to "24")
        add("max_rating" to if (sfw) "general" else filters.maxRating)
        add("gallery" to filters.gallery)
        if (filters.query.isNotBlank()) add("q" to filters.query)
        if (filters.sort.isNotEmpty()) add("sort" to filters.sort)
        if (seed != null) add("seed" to seed)
        else if (filters.order.isNotEmpty()) add("order" to filters.order)
        if (filters.hideVariants) add("skip_variants" to "1")
    }

    suspend fun loadNext() {
        if (loading || !hasMore) return
        loading = true
        paused = false
        error = null
        try {
            // The server paginates before filtering non-photos and derivatives.
            repeat(8) {
                val next = page + 1
                val response = client.get<ViewerPage>("/api/viewer/search", parameters(next))
                check(response.page == next) { "Сервер вернул неверную страницу поиска." }
                page = next
                galleries = response.galleries.filter { it.isNotBlank() }
                    .associateWith { defaultGalleries[it] ?: it }.ifEmpty { defaultGalleries }
                total = response.total
                failedChecks += response.failedChecks
                hasMore = response.hasMore
                val fresh = response.results.filter {
                    (!sfw || it.rating == "general") && seen.add(it.key)
                }
                items.addAll(fresh)
                if (fresh.isNotEmpty() || !hasMore) return
            }
            paused = true
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            appState.handleUnauthorizedIfCurrent(client, e)
            error = e.message ?: "Не удалось загрузить изображения."
        } finally {
            loading = false
        }
    }
}

@Composable
fun ViewerScreen(appState: AppState) {
    var settings by remember(appState) { mutableStateOf<ViewerSettings?>(null) }
    LaunchedEffect(appState) {
        settings = try {
            appState.getPreferenceString(PREFERENCES)?.let {
                MonLearnerJson.decodeFromString(ViewerSettings.serializer(), it)
            } ?: ViewerSettings()
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            ViewerSettings()
        }
    }
    val current = settings
    if (current == null || appState.isTogglingSfw) {
        LoadingStateView(if (appState.isTogglingSfw) "Обновление режима SFW…" else "Загрузка…")
        return
    }

    val pending = appState.pendingViewerQuery
    if (pending != null) {
        LaunchedEffect(pending) {
            settings = current.copy(filters = current.filters.copy(query = pending.trim()))
            appState.pendingViewerQuery = null
        }
        return
    }
    LaunchedEffect(current) {
        try {
            appState.putPreferenceString(PREFERENCES, MonLearnerJson.encodeToString(ViewerSettings.serializer(), current))
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            appState.showToast("Не удалось сохранить параметры просмотра.", isError = true)
        }
    }
    key(appState.client, appState.sfwNonce, appState.sfw) {
        ViewerSession(appState, current) { settings = it }
    }
}

@Composable
private fun ViewerSession(appState: AppState, settings: ViewerSettings, update: (ViewerSettings) -> Unit) {
    val filters = settings.filters
    val focus = LocalFocusManager.current
    val haptic = LocalHapticFeedback.current
    var draft by remember { mutableStateOf(queryValue(filters.query)) }
    var options by remember { mutableStateOf(false) }
    var fullscreen by remember { mutableStateOf(false) }
    var playing by remember { mutableStateOf(false) }
    var revision by remember { mutableIntStateOf(0) }

    fun search(next: ViewerSettings) {
        focus.clearFocus()
        options = false
        val query = draft.text.trim()
        val submitted = next.copy(filters = next.filters.copy(query = query))
        update(submitted)
        draft = queryValue(query)
        if (submitted == settings) revision++
    }

    val shuffle: () -> Unit = {
        haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
        if (fullscreen) draft = queryValue(filters.query)
        search(settings.copy(filters = filters.copy(sort = "random")))
    }

    key(filters, revision) {
        val nonce = appState.sfwNonce
        val sfw = appState.sfw
        val results = remember { ViewerResults(appState, filters, sfw) }
        val grid = rememberLazyGridState()
        var selected by remember { mutableIntStateOf(0) }
        val active = results.items.getOrNull(selected)
        val scope = rememberCoroutineScope()
        val retry: () -> Unit = { scope.launch { results.loadNext() } }

        LaunchedEffect(results) {
            snapshotFlow {
                val count = results.items.size
                val last = if (fullscreen) selected else grid.layoutInfo.visibleItemsInfo.lastOrNull()?.index ?: -1
                if (results.hasMore && results.error == null && !results.paused &&
                    (count == 0 || last >= count - 8)
                ) count else null
            }.collect { count ->
                if (count != null) results.loadNext()
            }
        }

        LaunchedEffect(active, appState.selectedSection, appState.showingMoreRoot, appState.showInspector) {
            if (appState.selectedSection != AppSection.VIEWER || appState.showingMoreRoot ||
                appState.sfwNonce != nonce || appState.isTogglingSfw
            ) return@LaunchedEffect
            val image = active?.inspected(sfw)
            if (image != appState.inspectedImage) {
                if (image == null) appState.clearInspector() else appState.inspect(image, openPanel = false)
            }
        }

        fun exitSlides(index: Int) {
            playing = false
            fullscreen = false
            selected = index
            val item = results.items.getOrNull(index)
            if (item != null && grid.layoutInfo.visibleItemsInfo.none { it.key == item.key }) {
                grid.requestScrollToItem(index)
            }
        }

        if (fullscreen) {
            ViewerSlides(
                appState = appState,
                results = results,
                initialPage = selected,
                playing = playing,
                interval = settings.interval,
                onInterval = { update(settings.copy(interval = it)) },
                onPlay = { playing = !playing },
                onPage = { selected = it },
                onShuffle = shuffle,
                onExit = { exitSlides(it) },
                onRetry = retry,
            )
        } else {
            Column(Modifier.fillMaxSize().imePadding()) {
                ViewerSearch(
                    appState = appState,
                    draft = draft,
                    onEdit = { draft = it },
                    onSubmit = { search(settings) },
                    filters = filters,
                    onOptions = {
                        focus.clearFocus()
                        options = true
                    },
                    onShuffle = shuffle,
                )
                ViewerGrid(appState, results, grid, settings.tileSize, selected, retry) { index ->
                    focus.clearFocus()
                    selected = index
                    appState.inspect(results.items[index].inspected(sfw), openPanel = false)
                    fullscreen = true
                }
            }
        }
        if (options) {
            ViewerOptions(settings, sfw, results.galleries, onDismiss = { options = false }, onApply = { search(it) })
        }
    }
}

private fun queryValue(text: String) = TextFieldValue(text, selection = TextRange(text.length))

@Composable
private fun ViewerSearch(
    appState: AppState,
    draft: TextFieldValue,
    onEdit: (TextFieldValue) -> Unit,
    onSubmit: () -> Unit,
    filters: ViewerFilters,
    onOptions: () -> Unit,
    onShuffle: () -> Unit,
) {
    var focused by remember { mutableStateOf(false) }
    val text = draft.text
    val start = text.indexOfLast { it.isWhitespace() } + 1
    val token = text.substring(start)
    val positive = token.removePrefix("-")
    val category = positive.substringBefore(':', "")
    val prefix = positive.substringAfter(':')
    var suggestions by remember(text, focused, filters.gallery) { mutableStateOf(emptyList<ExplainTagDTO>()) }

    val client = appState.client
    LaunchedEffect(text, focused, filters.gallery, client) {
        if (!focused || positive.isEmpty()) return@LaunchedEffect
        delay(180)
        val query = buildList {
            add("q" to "$prefix*")
            add("gallery" to filters.gallery)
            add("limit" to "16")
            if (category.isNotEmpty()) add("category" to category)
        }
        try {
            suggestions = client.get<ViewerTags>("/api/viewer/tags", query).results
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            appState.handleUnauthorizedIfCurrent(client, e)
            suggestions = emptyList()
        }
    }

    Row(
        Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        OutlinedTextField(
            value = draft,
            onValueChange = onEdit,
            modifier = Modifier.weight(1f).onFocusChanged { focused = it.isFocused },
            shape = CircleShape,
            singleLine = true,
            placeholder = { Text("Поиск по тегам", maxLines = 1, overflow = TextOverflow.Ellipsis) },
            leadingIcon = {
                IconButton(onClick = onSubmit) { Icon(Icons.Rounded.Search, "Найти") }
            },
            trailingIcon = if (text.isNotEmpty()) {
                {
                    IconButton(onClick = {
                        onEdit(queryValue(""))
                        onSubmit()
                    }) { Icon(Icons.Rounded.Close, "Очистить запрос") }
                }
            } else null,
            keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search, autoCorrectEnabled = false),
            keyboardActions = KeyboardActions(onSearch = { onSubmit() }),
        )
        IconButton(onClick = onOptions) {
            Icon(
                Icons.Rounded.Tune,
                "Фильтры и параметры просмотра",
                tint = if (filters == ViewerFilters(query = filters.query)) MaterialTheme.colorScheme.onSurfaceVariant
                else MaterialTheme.colorScheme.primary,
            )
        }
        if (!focused) {
            IconButton(onClick = onShuffle) {
                Icon(
                    Icons.Rounded.Shuffle,
                    "Перемешать",
                    tint = if (filters.sort == "random") MaterialTheme.colorScheme.primary
                    else MaterialTheme.colorScheme.onSurfaceVariant,
                )
            }
        }
    }
    if (suggestions.isNotEmpty()) {
        key(text) {
            LazyRow(
                modifier = Modifier.fillMaxWidth(),
                contentPadding = PaddingValues(horizontal = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
            ) {
                items(suggestions) { tag ->
                    val name = if (tag.category == "general") tag.name else tag.id
                    val replacement = if (token.startsWith("-")) "-$name" else name
                    AssistChip(
                        onClick = { onEdit(queryValue(text.take(start) + replacement + " ")) },
                        label = { Text(replacement, color = ScoreColors.forTagCategory(tag.category)) },
                    )
                }
            }
        }
    }
}

@Composable
private fun ViewerOptions(
    settings: ViewerSettings,
    sfw: Boolean,
    galleries: Map<String, String>,
    onDismiss: () -> Unit,
    onApply: (ViewerSettings) -> Unit,
) {
    var filters by remember { mutableStateOf(settings.filters) }
    var tileSize by remember { mutableStateOf(settings.tileSize) }
    var interval by remember { mutableIntStateOf(settings.interval) }
    ModalBottomSheet(
        onDismissRequest = onDismiss,
        sheetState = rememberModalBottomSheetState(skipPartiallyExpanded = true),
    ) {
        Column(Modifier.fillMaxWidth().padding(horizontal = 20.dp).padding(bottom = 16.dp)) {
            Text("Параметры просмотра", style = MaterialTheme.typography.titleLarge)
            Column(
                Modifier.weight(1f, fill = false).verticalScroll(rememberScrollState()).padding(vertical = 12.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp),
            ) {
                OptionMenu("Галерея", galleries, filters.gallery) { filters = filters.copy(gallery = it) }
                OptionMenu("Сортировка", sorts, filters.sort) { filters = filters.copy(sort = it) }
                if (filters.sort != "random") {
                    OptionMenu("Порядок", orders, filters.order) { filters = filters.copy(order = it) }
                }
                if (!sfw) {
                    OptionMenu("Рейтинг", ratings, filters.maxRating) { filters = filters.copy(maxRating = it) }
                }
                Row(
                    Modifier.fillMaxWidth().toggleable(
                        value = filters.hideVariants,
                        role = Role.Switch,
                        onValueChange = { filters = filters.copy(hideVariants = it) },
                    ),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    Text("Скрывать варианты", modifier = Modifier.weight(1f))
                    Switch(checked = filters.hideVariants, onCheckedChange = null)
                }
                Text("Миниатюры", style = MaterialTheme.typography.titleSmall, modifier = Modifier.padding(top = 8.dp))
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    TileSize.entries.forEach { size ->
                        FilterChip(
                            selected = size == tileSize,
                            onClick = { tileSize = size },
                            label = { Text(size.title) },
                        )
                    }
                }
                Text("Интервал слайд-шоу", style = MaterialTheme.typography.titleSmall)
                FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    intervals.forEach { seconds ->
                        FilterChip(
                            selected = seconds == interval,
                            onClick = { interval = seconds },
                            label = { Text("$seconds с") },
                        )
                    }
                }
            }
            Button(
                onClick = { onApply(ViewerSettings(filters, tileSize, interval)) },
                modifier = Modifier.fillMaxWidth(),
            ) { Text("Применить") }
        }
    }
}

@Composable
private fun OptionMenu(title: String, options: Map<String, String>, value: String, onSelect: (String) -> Unit) {
    var expanded by remember { mutableStateOf(false) }
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(title, modifier = Modifier.weight(1f))
        Box {
            TextButton(onClick = { expanded = true }) {
                Text(options[value] ?: value)
                Icon(Icons.Rounded.ArrowDropDown, contentDescription = null)
            }
            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                options.forEach { (id, label) ->
                    DropdownMenuItem(
                        text = { Text(label) },
                        onClick = {
                            expanded = false
                            onSelect(id)
                        },
                    )
                }
            }
        }
    }
}

@Composable
private fun ViewerGrid(
    appState: AppState,
    results: ViewerResults,
    grid: LazyGridState,
    size: TileSize,
    selected: Int,
    retry: () -> Unit,
    open: (Int) -> Unit,
) {
    if (results.failedChecks > 0) {
        Text(
            "Пропущено без проверки связей · ${results.failedChecks}",
            style = MaterialTheme.typography.labelMedium,
            color = MaterialTheme.colorScheme.onSurfaceVariant,
            modifier = Modifier.padding(horizontal = 16.dp, vertical = 4.dp),
        )
    }
    if (results.items.isEmpty()) {
        ViewerPlaceholder(results, retry)
        return
    }
    LazyVerticalGrid(
        columns = GridCells.Adaptive(size.minWidth.dp),
        state = grid,
        modifier = Modifier.fillMaxSize(),
        contentPadding = PaddingValues(6.dp),
        horizontalArrangement = Arrangement.spacedBy(4.dp),
        verticalArrangement = Arrangement.spacedBy(4.dp),
    ) {
        itemsIndexed(results.items, key = { _, item -> item.key }) { index, item ->
            val shape = RoundedCornerShape(8.dp)
            RemoteImage(
                appState = appState,
                path = item.preview,
                contentDescription = "Изображение №${item.id}",
                modifier = Modifier
                    .aspectRatio(1f)
                    .clip(shape)
                    .background(MaterialTheme.colorScheme.surfaceContainer)
                    .then(
                        if (selected == index) Modifier.border(2.dp, MaterialTheme.colorScheme.primary, shape)
                        else Modifier,
                    )
                    .clickable(onClickLabel = "Открыть на весь экран") { open(index) },
                maxPixelSize = if (size == TileSize.LARGE) 720 else 480,
                contentScale = ContentScale.Crop,
            )
        }
        item(span = { GridItemSpan(maxLineSpan) }) {
            Box(Modifier.fillMaxWidth().padding(12.dp), contentAlignment = Alignment.Center) {
                when {
                    results.loading -> CircularProgressIndicator(Modifier.size(24.dp), strokeWidth = 2.dp)
                    results.paused || results.error != null -> PageRetry(results, retry)
                    else -> Text(
                        "Показано ${results.items.size} из ${results.total}",
                        style = MaterialTheme.typography.labelMedium,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                    )
                }
            }
        }
    }
}

@Composable
private fun ViewerPlaceholder(results: ViewerResults, retry: () -> Unit) {
    val error = results.error
    when {
        error != null -> ErrorStateView(error, retry)
        results.paused -> EmptyStateView(
            title = "На этих страницах нет подходящих изображений",
            icon = Icons.Rounded.PhotoLibrary,
            actionLabel = "Продолжить поиск",
            onAction = retry,
        )
        results.hasMore -> LoadingStateView("Загрузка изображений…")
        else -> EmptyStateView(
            title = "Нет изображений",
            icon = Icons.Rounded.PhotoLibrary,
            message = "Попробуйте изменить запрос или параметры поиска.",
        )
    }
}

@Composable
private fun PageRetry(results: ViewerResults, retry: () -> Unit) {
    Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(horizontal = 12.dp)) {
        Text(
            text = results.error ?: "На этих страницах нет подходящих изображений",
            style = MaterialTheme.typography.bodySmall,
            modifier = Modifier.weight(1f),
            maxLines = 2,
            overflow = TextOverflow.Ellipsis,
        )
        TextButton(onClick = retry) { Text(if (results.paused) "Продолжить" else "Повторить") }
    }
}

@Composable
private fun SlideImage(
    appState: AppState,
    item: ViewerItem,
    loaded: MutableMap<String, Boolean>,
    onTap: () -> Unit,
) {
    val context = LocalContext.current
    val loader = appState.imageLoader
    val client = appState.client
    val nonce = appState.sfwNonce
    // ZoomableRemoteImage has no load callback. Decode once before displaying it,
    // using the same size and cache keys as RemoteImage.
    DisposableEffect(item.key, loader) {
        onDispose { loaded.remove(item.key) }
    }
    LaunchedEffect(item.key, loader) {
        loaded[item.key] = try {
            val url = client.resolveUrlString(item.original)
            val request = ImageRequest.Builder(context).data(url)
                .memoryCacheKey("$url#2048#$nonce")
                .diskCacheKey("$url#$nonce")
                .size(2048, 2048)
                .build()
            val result = loader?.execute(request)
            val failure = (result as? ErrorResult)?.throwable
            if (failure is HttpException) {
                appState.handleUnauthorizedIfCurrent(client, ApiException(failure.response.code, failure.message.orEmpty()))
            }
            result is SuccessResult
        } catch (e: Exception) {
            if (e is CancellationException) throw e
            appState.handleUnauthorizedIfCurrent(client, e)
            false
        }
    }
    when (loaded[item.key]) {
        true -> ZoomableRemoteImage(
            appState = appState, path = item.original, contentDescription = "Изображение №${item.id}",
            modifier = Modifier.fillMaxSize(), maxPixelSize = 2048, instant = true, onSingleTap = onTap,
        )
        else -> Box(Modifier.fillMaxSize().clickable(onClick = onTap), contentAlignment = Alignment.Center) {
            if (loaded[item.key] == false) {
                Icon(Icons.Rounded.BrokenImage, "Не удалось загрузить изображение", tint = Color.White)
            } else CircularProgressIndicator()
        }
    }
}

@Composable
private fun ViewerSlides(
    appState: AppState,
    results: ViewerResults,
    initialPage: Int,
    playing: Boolean,
    interval: Int,
    onInterval: (Int) -> Unit,
    onPlay: () -> Unit,
    onPage: (Int) -> Unit,
    onShuffle: () -> Unit,
    onExit: (Int) -> Unit,
    onRetry: () -> Unit,
) {
    val pager = rememberPagerState(initialPage = initialPage) { results.items.size }
    val page = pager.currentPage
    val current = results.items.getOrNull(page)
    val scope = rememberCoroutineScope()
    val haptic = LocalHapticFeedback.current
    var controls by remember { mutableStateOf(true) }
    val loaded = remember { mutableStateMapOf<String, Boolean>() }
    var inspecting by remember { mutableStateOf(false) }
    var menu by remember { mutableStateOf(false) }
    var resumed by remember { mutableStateOf(false) }
    var progress by remember { mutableFloatStateOf(0f) }

    fun goTo(target: Int) {
        if (target !in results.items.indices || pager.isScrollInProgress) return
        scope.launch { pager.animateScrollToPage(target) }
    }

    LifecycleResumeEffect(Unit) {
        resumed = true
        onPauseOrDispose { resumed = false }
    }
    LaunchedEffect(page) { onPage(page) }
    val atEnd = page == results.items.lastIndex
    val canPlay = results.items.size > 1 || results.hasMore
    val needsRetry = results.error != null || results.paused
    val running = playing && resumed && !menu && !inspecting && !appState.sfwReconcilePending &&
        !pager.isScrollInProgress && current != null && loaded.containsKey(current.key) &&
        canPlay && !needsRetry && !(atEnd && results.hasMore)
    LaunchedEffect(running, page, interval) {
        progress = 0f
        if (!running) return@LaunchedEffect
        val start = SystemClock.elapsedRealtime()
        do {
            delay(40)
            progress = ((SystemClock.elapsedRealtime() - start) / (interval * 1000f)).coerceAtMost(1f)
        } while (progress < 1f)
        goTo(if (page == results.items.lastIndex) 0 else page + 1)
    }

    fun dismissInspector() {
        inspecting = false
        if (appState.selectedSection == AppSection.VIEWER && appState.pendingViewerQuery == null) {
            current?.let { appState.inspect(it.inspected(appState.sfw), openPanel = false) }
        }
    }

    Dialog(
        onDismissRequest = { if (inspecting) dismissInspector() else onExit(page) },
        properties = DialogProperties(usePlatformDefaultWidth = false, decorFitsSystemWindows = false),
    ) {
        BackHandler { if (inspecting) dismissInspector() else onExit(page) }
        val view = LocalView.current
        DisposableEffect(view) {
            val window = (view.parent as? DialogWindowProvider)?.window
            val bars = window?.let { WindowCompat.getInsetsController(it, view) }
            bars?.systemBarsBehavior = WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
            bars?.hide(WindowInsetsCompat.Type.systemBars())
            onDispose { bars?.show(WindowInsetsCompat.Type.systemBars()) }
        }
        Box(Modifier.fillMaxSize().background(Color.Black)) {
            if (appState.sfwReconcilePending) {
                LaunchedEffect(Unit) { onExit(page) }
                return@Box
            }
            if (current == null) {
                Surface(Modifier.fillMaxSize()) { ViewerPlaceholder(results, onRetry) }
            } else {
                HorizontalPager(
                    state = pager,
                    userScrollEnabled = !inspecting,
                    modifier = Modifier.fillMaxSize().then(
                        if (inspecting) Modifier.clearAndSetSemantics {} else Modifier,
                    ),
                    key = { results.items[it].key },
                ) { index ->
                    SlideImage(
                        appState = appState,
                        item = results.items[index],
                        loaded = loaded,
                        onTap = { controls = !controls },
                    )
                }
            }

            if (inspecting) {
                Surface(Modifier.fillMaxSize()) {
                    Box(Modifier.displayCutoutPadding()) {
                        ImageInspectorPanel(appState, isSheet = true, onDismiss = { dismissInspector() })
                    }
                }
                return@Box
            }
            if (!controls && current != null) {
                IconButton(
                    onClick = { controls = true },
                    modifier = Modifier.align(Alignment.TopEnd).displayCutoutPadding().padding(8.dp)
                        .background(Color.Black.copy(alpha = 0.5f), CircleShape),
                ) { Icon(Icons.Rounded.Tune, "Показать управление", tint = Color.White) }
            } else {
                Surface(
                    modifier = Modifier.align(Alignment.TopCenter),
                    color = Color.Black.copy(alpha = 0.65f),
                    contentColor = Color.White,
                ) {
                    Row(
                        Modifier.fillMaxWidth().displayCutoutPadding().padding(horizontal = 8.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                    ) {
                        IconButton(onClick = { onExit(page) }) { Icon(Icons.Rounded.GridView, "К сетке") }
                        if (current != null) {
                            Text(
                                "${page + 1} / ${results.slideCount}",
                                style = MaterialTheme.typography.titleSmall,
                                maxLines = 1,
                                modifier = Modifier.weight(1f),
                            )
                            if (results.loading) {
                                CircularProgressIndicator(Modifier.size(18.dp), color = Color.White, strokeWidth = 2.dp)
                            }
                            IconButton(onClick = onShuffle) { Icon(Icons.Rounded.Shuffle, "Перемешать") }
                            IconButton(onClick = {
                                onExit(page)
                                appState.openInInference(current.md5, current.gallery)
                            }) { Icon(Icons.Rounded.LocalFireDepartment, "Хитмап") }
                            IconButton(enabled = !pager.isScrollInProgress, onClick = {
                                val image = current.inspected(appState.sfw)
                                appState.inspect(image, openPanel = false)
                                if (!appState.showInspector) appState.loadExplain(image)
                                inspecting = true
                            }) { Icon(Icons.Rounded.Info, "Открыть инспектор") }
                        }
                    }
                }
            }

            if (current != null && (controls || needsRetry)) {
                Surface(
                    modifier = Modifier.align(Alignment.BottomCenter),
                    color = Color.Black.copy(alpha = 0.65f),
                    contentColor = Color.White,
                ) {
                    Column(Modifier.fillMaxWidth().displayCutoutPadding()) {
                        if (needsRetry) Surface { PageRetry(results, onRetry) }
                        if (!controls) return@Column
                        if (playing) {
                            LinearProgressIndicator(
                                progress = { progress },
                                modifier = Modifier.fillMaxWidth(),
                                color = Color.White,
                                trackColor = Color.White.copy(alpha = 0.25f),
                            )
                        }
                        Row(
                            Modifier.fillMaxWidth().padding(horizontal = 12.dp, vertical = 8.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.Center,
                        ) {
                            IconButton(onClick = { goTo(page - 1) }, enabled = page > 0) {
                                Icon(Icons.Rounded.SkipPrevious, "Предыдущее изображение")
                            }
                            FilledIconButton(
                                onClick = {
                                    haptic.performHapticFeedback(HapticFeedbackType.TextHandleMove)
                                    onPlay()
                                },
                                enabled = canPlay || playing,
                            ) {
                                if (playing) Icon(Icons.Rounded.Pause, "Пауза")
                                else Icon(Icons.Rounded.PlayArrow, "Запустить слайд-шоу")
                            }
                            IconButton(onClick = { goTo(page + 1) }, enabled = !atEnd) {
                                Icon(Icons.Rounded.SkipNext, "Следующее изображение")
                            }
                            Box {
                                TextButton(onClick = { menu = true }) {
                                    Text("$interval с", color = Color.White)
                                    Icon(Icons.Rounded.ArrowDropDown, "Интервал слайд-шоу", tint = Color.White)
                                }
                                DropdownMenu(expanded = menu, onDismissRequest = { menu = false }) {
                                    intervals.forEach { seconds ->
                                        DropdownMenuItem(
                                            text = { Text("$seconds с") },
                                            onClick = {
                                                menu = false
                                                onInterval(seconds)
                                            },
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
