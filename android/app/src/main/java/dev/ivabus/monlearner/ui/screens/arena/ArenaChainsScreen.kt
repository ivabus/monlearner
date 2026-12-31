package dev.ivabus.monlearner.ui.screens.arena

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.rememberLazyGridState
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.ArrowBack
import androidx.compose.material.icons.rounded.ChevronRight
import androidx.compose.material.icons.rounded.Link
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.VerticalDivider
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.selected
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import dev.ivabus.monlearner.core.model.ArenaItemDTO
import dev.ivabus.monlearner.core.model.ArenaSubTab
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.EmptyStateView
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.RemoteImage
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlin.math.roundToInt

@Serializable
private data class ChainsPage(val total: Int, val chains: List<ChainPreview>, val summary: ChainSummary)

@Serializable
private data class ChainSummary(
    @SerialName("isolated_pairs") val isolatedPairs: Int,
    @SerialName("chains_with_cycles") val withCycles: Int,
)

@Serializable
private data class ChainPreview(
    val id: String,
    val rank: Int,
    val size: Int,
    val cycles: Int,
    @SerialName("matches_count") val matchesCount: Int,
    @SerialName("min_elo") val minElo: Double,
    @SerialName("max_elo") val maxElo: Double,
    @SerialName("preview_items") val previews: List<ArenaItemDTO>,
)

@Serializable
private data class ChainDetail(val nodes: List<ArenaItemDTO>, val edges: List<ChainMatch>)

@Serializable
private data class ChainMatch(
    @SerialName("match_id") val id: String,
    @SerialName("left_md5") val left: String,
    @SerialName("right_md5") val right: String,
    val outcome: String,
)

private val chainFilters = mapOf("all" to "Все", "cycles" to "С циклами", "pairs" to "Изолированные")
private val chainSizes = listOf("2", "3", "5", "10").associateWith { "От $it узлов" }

@Composable
fun ArenaChainsScreen(appState: AppState) {
    var search by rememberSaveable { mutableStateOf("") }
    var filter by rememberArenaOption(appState, "chains.filter", "all", chainFilters.keys)
    var minimum by rememberArenaOption(appState, "chains.minSize", "2", chainSizes.keys)
    val minSize = if (filter == "pairs") "2" else minimum
    var refresh by remember { mutableIntStateOf(0) }
    val client = appState.client
    val sfw = appState.sfw
    val rating = if (sfw) "general" else "all"
    val haptics = LocalHapticFeedback.current
    if (appState.isTogglingSfw) {
        LoadingStateView()
        return
    }
    BoxWithConstraints(Modifier.fillMaxSize()) {
        val wide = maxWidth >= 740.dp
        // Search stays at a stable composition position across query changes.
        var selection by remember(client, appState.sfwNonce, sfw, search, filter, minSize, refresh) {
            mutableStateOf<ChainPreview?>(null)
        }
        val active = selection
        val close = {
            selection = null
            appState.clearInspector()
        }
        BackHandler(enabled = !wide && active != null, onBack = close)
        val query = search.trim()
        val mode = filter
        val feed = remember(client, appState.sfwNonce, sfw, query, mode, minSize, refresh) {
            val sort = when (mode) {
                "pairs" -> "size_asc"
                "cycles" -> "matches_desc"
                else -> "size_desc"
            }
            // The API has no cycle/pair predicate. Page in server order and use
            // the summary to stop at the last matching component.
            val matching: (ChainPreview) -> Boolean = {
                when (mode) {
                    "pairs" -> it.size == 2
                    "cycles" -> it.cycles > 0
                    else -> true
                }
            }
            val seenMatches = mutableSetOf<String>()
            ArenaTabFeed(
                20, ChainPreview::id, matching, onError = { appState.handleUnauthorizedIfCurrent(client, it) },
            ) { offset, limit ->
                val page = client.get<ChainsPage>(
                    "/api/arena/chains",
                    listOf(
                        "sort" to sort, "q" to query, "min_size" to minSize, "rating" to rating,
                        "limit" to limit.toString(), "offset" to offset.toString(),
                    ),
                )
                check(!sfw || page.chains.all { row -> row.previews.all { it.rating == "general" } }) {
                    "Цепи не соответствуют режиму SFW."
                }
                val target = when (mode) {
                    "pairs" -> page.summary.isolatedPairs
                    "cycles" -> page.summary.withCycles
                    else -> page.total
                }
                page.chains.forEach { if (matching(it)) seenMatches.add(it.id) }
                val end = if (seenMatches.size >= target) offset + page.chains.size else page.total
                page.chains to end
            }
        }
        val listState = key(feed) { rememberLazyGridState() }
        Row(Modifier.fillMaxSize()) {
            if (wide || active == null) {
                Column(Modifier.weight(if (wide) 0.44f else 1f)) {
                    ArenaTabSearch(search, { search = it }, { refresh++ })
                    Row(
                        Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp),
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                    ) {
                        ArenaOptionMenu(minSize, chainSizes, enabled = mode != "pairs") { minimum = it }
                        chainFilters.forEach { (id, label) ->
                            FilterChip(selected = mode == id, onClick = { filter = id }, label = { Text(label) })
                        }
                    }
                    ArenaTabGrid(
                        feed, state = listState, debounce = query.isNotEmpty(),
                        onLoaded = {
                            reconcileArenaInspector(appState, ArenaSubTab.CHAINS, feed.rows.asSequence().flatMap { it.previews })
                        },
                    ) { row ->
                        ChainCard(appState, row, active?.id == row.id) {
                            if (active?.id != row.id) {
                                haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                                appState.clearInspector()
                                selection = row
                            }
                        }
                    }
                }
            }
            if (wide) VerticalDivider()
            if (wide || active != null) {
                Column(Modifier.weight(if (wide) 0.56f else 1f)) {
                    if (active == null) {
                        EmptyStateView("Выберите цепь", Icons.Rounded.Link, message = "Здесь появятся участники и бои.")
                    } else key(feed, active.id) {
                        ChainMembers(appState, active, rating, if (wide) null else close)
                    }
                }
            }
        }
    }
}

@Composable
private fun ChainCard(appState: AppState, chain: ChainPreview, active: Boolean, onSelect: () -> Unit) {
    Surface(
        modifier = Modifier.fillMaxWidth().semantics { selected = active },
        onClick = onSelect, shape = MaterialTheme.shapes.large,
        color = if (active) MaterialTheme.colorScheme.secondaryContainer else MaterialTheme.colorScheme.surfaceContainerLow,
    ) {
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Text("Цепь №${chain.rank}", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                MetricPill(
                    "Циклов ${chain.cycles}",
                    tint = if (chain.cycles > 0) LocalSemanticColors.current.warning else MaterialTheme.colorScheme.outline,
                )
                Icon(Icons.Rounded.ChevronRight, null)
            }
            FlowRow(horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                Text("Узлов ${chain.size}", style = MaterialTheme.typography.bodySmall)
                Text("Боёв ${chain.matchesCount}", style = MaterialTheme.typography.bodySmall)
                Text("${chain.minElo.roundToInt()}–${chain.maxElo.roundToInt()} Elo", style = MaterialTheme.typography.bodySmall)
                if (chain.size == 2) MetricPill("Изолированная пара", tint = LocalSemanticColors.current.info, monospaced = false)
            }
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp), verticalAlignment = Alignment.CenterVertically) {
                items(chain.previews, key = { it.md5 }) { item ->
                    RemoteImage(
                        appState, item.previewUrl, "Открыть ID ${item.imageId} в инспекторе",
                        Modifier.size(60.dp).clip(MaterialTheme.shapes.small).clickable {
                            appState.inspect(InspectedImage.fromArena(item), openPanel = true)
                        }, 180,
                    )
                }
                if (chain.size > chain.previews.size) {
                    item { MetricPill("+${chain.size - chain.previews.size}") }
                }
            }
        }
    }
}

// Server edges are newest first. In chronological order each match joining
// already connected nodes adds one independent cycle, including rematches.
private class ChainGraph(val detail: ChainDetail) {
    val nodes = detail.nodes.associateBy { it.md5 }
    val closingMatches: Set<String> = buildSet {
        val parent = mutableMapOf<String, String>()
        fun root(md5: String): String {
            var node = md5
            while (true) {
                val next = parent[node] ?: return node
                parent[node] = parent[next] ?: next
                node = next
            }
        }
        for (edge in detail.edges.asReversed()) {
            val a = root(edge.left)
            val b = root(edge.right)
            if (a == b) add(edge.id) else parent[a] = b
        }
    }
}

@Composable
private fun ChainMembers(appState: AppState, chain: ChainPreview, rating: String, onBack: (() -> Unit)?) {
    var graph by remember { mutableStateOf<ChainGraph?>(null) }
    var error by remember { mutableStateOf<String?>(null) }
    var retry by remember { mutableIntStateOf(0) }
    val client = appState.client
    val nonce = appState.sfwNonce
    LaunchedEffect(client, nonce, chain.id, retry) {
        error = null
        try {
            val result = withContext(Dispatchers.Default) {
                val detail = client.get<ChainDetail>("/api/arena/chain", listOf("id" to chain.id, "rating" to rating))
                check(rating != "general" || detail.nodes.all { it.rating == "general" }) {
                    "Цепь не соответствует режиму SFW."
                }
                ChainGraph(detail)
            }
            if (client === appState.client && nonce == appState.sfwNonce && !appState.isTogglingSfw) graph = result
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            currentCoroutineContext().ensureActive()
            appState.handleUnauthorizedIfCurrent(client, e)
            error = e.message ?: "Не удалось загрузить цепь."
        }
    }
    Row(
        Modifier.fillMaxWidth().padding(horizontal = 8.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (onBack != null) {
            IconButton(onClick = onBack) { Icon(Icons.AutoMirrored.Rounded.ArrowBack, "Назад") }
        }
        Text("Цепь №${chain.rank}", Modifier.padding(start = 4.dp), style = MaterialTheme.typography.titleLarge)
    }
    val current = graph
    val failure = error
    when {
        failure != null -> ErrorStateView(failure, onRetry = { retry++ })
        current == null -> LoadingStateView("Загрузка цепи…")
        else -> {
            var tab by rememberSaveable { mutableStateOf(0) }
            var selectedNode by rememberSaveable { mutableStateOf<String?>(null) }
            val nodes = current.detail.nodes
            val matches = current.detail.edges
            val cycles = remember(current) { matches.filter { it.id in current.closingMatches } }
            val direct = remember(current, selectedNode) {
                val md5 = selectedNode
                if (md5 == null) matches else matches.filter { it.left == md5 || it.right == md5 }
            }
            Row(
                Modifier.horizontalScroll(rememberScrollState()).padding(horizontal = 12.dp),
                horizontalArrangement = Arrangement.spacedBy(6.dp),
            ) {
                listOf("Участники ${nodes.size}", "Бои ${direct.size}", "Циклы ${cycles.size}").forEachIndexed { index, label ->
                    FilterChip(selected = tab == index, onClick = { tab = index }, label = { Text(label) })
                }
            }
            if (tab == 1) {
                LazyRow(
                    contentPadding = PaddingValues(horizontal = 12.dp),
                    horizontalArrangement = Arrangement.spacedBy(6.dp),
                ) {
                    item {
                        FilterChip(selected = selectedNode == null, onClick = { selectedNode = null }, label = { Text("Все бои") })
                    }
                    items(nodes, key = { it.md5 }) { node ->
                        FilterChip(
                            selected = selectedNode == node.md5,
                            onClick = {
                                selectedNode = if (selectedNode == node.md5) null else node.md5
                                if (selectedNode != null) appState.inspect(InspectedImage.fromArena(node), openPanel = false)
                            },
                            leadingIcon = {
                                RemoteImage(appState, node.previewUrl, null, Modifier.size(24.dp).clip(MaterialTheme.shapes.small), 96)
                            },
                            label = { Text("ID ${node.imageId}") },
                        )
                    }
                }
            }
            if (tab == 2 && cycles.isEmpty()) {
                EmptyStateView("В цепи нет циклов", Icons.Rounded.Link)
            } else key(tab, selectedNode) {
                LazyColumn(
                    Modifier.fillMaxSize(), contentPadding = PaddingValues(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp),
                ) {
                    if (tab == 0) {
                        items(nodes, key = { it.md5 }) { item -> ArenaRankedCard(appState, item) }
                    } else {
                        if (tab == 2) {
                            item { Text("Бои, замкнувшие цикл", style = MaterialTheme.typography.labelLarge) }
                        }
                        items(if (tab == 2) cycles else direct, key = { it.id }) { match ->
                            ChainMatchCard(appState, current, match)
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun ChainMatchCard(appState: AppState, graph: ChainGraph, match: ChainMatch) {
    val left = graph.nodes[match.left] ?: return
    val right = graph.nodes[match.right] ?: return
    Surface(color = MaterialTheme.colorScheme.surfaceContainerLow, shape = MaterialTheme.shapes.large) {
        Column(Modifier.fillMaxWidth().padding(8.dp), horizontalAlignment = Alignment.CenterHorizontally) {
            if (match.id in graph.closingMatches) MetricPill("Цикл", tint = LocalSemanticColors.current.warning)
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                listOf(left, right).forEachIndexed { index, item ->
                    val won = match.outcome == if (index == 0) "left" else "right"
                    Column(
                        Modifier.weight(1f).clip(MaterialTheme.shapes.medium).clickable {
                            appState.inspect(InspectedImage.fromArena(item), openPanel = true)
                        }.padding(6.dp),
                        horizontalAlignment = Alignment.CenterHorizontally,
                    ) {
                        RemoteImage(appState, item.previewUrl, null, Modifier.size(76.dp), 224)
                        Text("ID ${item.imageId}", style = MaterialTheme.typography.labelMedium)
                        Text(
                            when {
                                match.outcome == "draw" -> "Ничья"
                                won -> "Победа"
                                else -> "Поражение"
                            },
                            color = if (won) LocalSemanticColors.current.positive else MaterialTheme.colorScheme.onSurfaceVariant,
                            style = MaterialTheme.typography.bodySmall,
                        )
                    }
                }
            }
        }
    }
}
