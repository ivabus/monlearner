package dev.ivabus.monlearner.ui.screens.arena

import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.RemoveCircleOutline
import androidx.compose.material.icons.rounded.Star
import androidx.compose.material.icons.rounded.StarBorder
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Checkbox
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.LocalContentColor
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Tab
import androidx.compose.material3.TabRow
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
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
import androidx.compose.ui.draw.alpha
import androidx.compose.ui.draw.clip
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import dev.ivabus.monlearner.core.model.ArenaItemDTO
import dev.ivabus.monlearner.core.model.ArenaSubTab
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.RemoteImage
import dev.ivabus.monlearner.ui.theme.LocalSemanticColors
import dev.ivabus.monlearner.ui.theme.ScoreColors
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.contentOrNull
import kotlinx.serialization.json.decodeFromJsonElement
import kotlinx.serialization.json.jsonPrimitive
import java.util.Locale
import kotlin.math.roundToInt

@Serializable
private data class VariantPage(
    val total: Int,
    val candidates: List<VariantRow>? = null,
    val groups: List<VariantRow>? = null,
)

@Serializable
private data class VariantRow(
    val id: String? = null,
    val members: List<JsonObject>,
    @SerialName("primary_md5") val primary: String? = null,
    @SerialName("suggested_primary_md5") val suggested: String? = null,
    @SerialName("min_sim") val minSim: Double? = null,
    @SerialName("max_sim") val maxSim: Double? = null,
    @SerialName("span_elo") val spanElo: Double,
    @SerialName("total_matches") val totalMatches: Int,
)

@Serializable
private data class ConfirmVariants(
    val members: List<String>,
    @SerialName("primary_md5") val primary: String,
    @SerialName("excluded_md5s") val excluded: List<String>,
)

@Serializable
private data class DismissVariants(val md5s: List<String>)

@Serializable
private data class UngroupVariants(@SerialName("group_id") val groupId: String, val md5: String? = null)

@Serializable
private data class VariantMutationResult(val removed: Boolean? = null)

@Serializable
private data class PrimaryVariant(
    @SerialName("group_id") val groupId: String,
    @SerialName("primary_md5") val primary: String,
)

private class VariantCluster(row: VariantRow) {
    val groupId = row.id
    val primary = if (groupId == null) row.suggested else row.primary
    val members = row.members.map { MonLearnerJson.decodeFromJsonElement<ArenaItemDTO>(it) }
    val hashes = members.map { it.md5 }
    val key = groupId ?: hashes.sorted().joinToString(",")
    val matches = row.totalMatches
    val span = row.spanElo.roundToInt()
    val similarity = if (row.minSim != null && row.maxSim != null) {
        val low = String.format(Locale.getDefault(), "%.1f", row.minSim * 100)
        val high = String.format(Locale.getDefault(), "%.1f", row.maxSim * 100)
        if (low == high) "$low%" else "$low–$high%"
    } else null

    // scoredCard includes phash in addition to the shared ArenaItemDTO fields.
    // XOR the original 64-bit hashes, never the MD5 identifiers or thumbnail bytes.
    val distance: String? = if (groupId == null) phashRange(row.members) else null
}

private fun phashRange(members: List<JsonObject>): String? {
    val values = members.mapNotNull { member ->
        member["phash"]?.jsonPrimitive?.contentOrNull
            ?.takeIf { it.length == 16 && it.all { c -> c.isDigit() || c.lowercaseChar() in 'a'..'f' } }
            ?.toULongOrNull(16)
    }
    if (values.size < 2) return null
    var low = 64
    var high = 0
    for (i in values.indices) {
        for (j in 0 until i) {
            val bits = (values[i] xor values[j]).countOneBits()
            low = minOf(low, bits)
            high = maxOf(high, bits)
        }
    }
    return if (low == high) "$low бит" else "$low–$high бит"
}

private val variantThresholds = (98 downTo 93).associate { "0.$it" to "Сходство от $it%" }
private val variantSorts = mapOf("sim_desc" to "По сходству", "size_desc" to "По размеру", "elo_spread" to "По разнице Elo")

@Composable
fun ArenaVariantsScreen(appState: AppState) {
    var minSim by rememberArenaOption(appState, "variants.minSim", "0.96", variantThresholds.keys)
    var sort by rememberArenaOption(appState, "variants.sort", "sim_desc", variantSorts.keys)
    var savedView by rememberArenaOption(appState, "variants.view", "candidates", setOf("candidates", "groups"))
    var search by rememberSaveable { mutableStateOf("") }
    var linkedGroup by rememberSaveable { mutableStateOf(false) }
    var refresh by remember { mutableIntStateOf(0) }
    val pending = appState.pendingVariantSearchQuery
    LaunchedEffect(pending) {
        if (pending != null && appState.pendingVariantSearchQuery == pending) {
            search = pending
            linkedGroup = true
            refresh++
            appState.pendingVariantSearchQuery = null
        }
    }
    if (pending != null || appState.isTogglingSfw) {
        LoadingStateView()
        return
    }
    val groups = linkedGroup || savedView == "groups"
    val client = appState.client
    val nonce = appState.sfwNonce
    val sfw = appState.sfw
    val query = search.trim()
    val haptics = LocalHapticFeedback.current
    var busy by remember(client, nonce, sfw) { mutableStateOf(false) }
    Column(Modifier.fillMaxSize()) {
        TabRow(selectedTabIndex = if (groups) 1 else 0) {
            listOf("Кандидаты", "Группы").forEachIndexed { index, label ->
                Tab(
                    selected = groups == (index == 1), enabled = !busy,
                    onClick = {
                        if (linkedGroup && index == 0) search = ""
                        linkedGroup = false
                        savedView = if (index == 0) "candidates" else "groups"
                    },
                    text = { Text(label) },
                )
            }
        }
        ArenaTabSearch(search, { search = it }, { refresh++ }, enabled = !busy)
        FlowRow(modifier = Modifier.padding(horizontal = 12.dp)) {
            if (!groups) ArenaOptionMenu(minSim, variantThresholds, enabled = !busy) { minSim = it }
            val choices = if (groups) variantSorts + ("sim_desc" to "Сначала новые") else variantSorts
            ArenaOptionMenu(sort, choices, enabled = !busy) { sort = it }
        }
        if (busy) LinearProgressIndicator(Modifier.fillMaxWidth())
        // The server exposes descending Elo spread as drift_desc.
        val serverSort = if (sort == "elo_spread") "drift_desc" else sort
        val threshold = minSim
        key(client, nonce, sfw, query, groups, refresh, threshold, serverSort) {
            val scope = rememberCoroutineScope()
            val feed = remember {
                ArenaTabFeed<VariantCluster>(
                    12, VariantCluster::key, onError = { appState.handleUnauthorizedIfCurrent(client, it) },
                ) { offset, limit ->
                    withContext(Dispatchers.Default) {
                        val page = client.get<VariantPage>(
                            "/api/arena/variants",
                            listOf(
                                "view" to if (groups) "groups" else "candidates",
                                "q" to query, "rating" to if (sfw) "general" else "all",
                                "sort" to serverSort, "min_sim" to threshold,
                                "limit" to limit.toString(), "offset" to offset.toString(),
                            ),
                        )
                        val rows = checkNotNull(if (groups) page.groups else page.candidates) {
                            "В ответе нет списка вариантов."
                        }
                        val clusters = rows.map(::VariantCluster)
                        check(clusters.all { (it.groupId != null) == groups && it.members.isNotEmpty() }) {
                            "Сервер вернул некорректную группу."
                        }
                        check(!sfw || clusters.all { row -> row.members.all { it.rating == "general" } }) {
                            "Варианты не соответствуют режиму SFW."
                        }
                        clusters to page.total
                    }
                }
            }
            fun current() = scope.isActive && client === appState.client && nonce == appState.sfwNonce && !appState.isTogglingSfw
            fun reconcile() {
                if (current()) {
                    reconcileArenaInspector(appState, ArenaSubTab.VARIANTS, feed.rows.asSequence().flatMap { it.members })
                }
            }
            fun save(message: String, send: suspend (MonLearnerApiClient) -> VariantMutationResult) {
                if (busy || !current()) return
                busy = true
                feed.invalidate()
                // A tab switch must not lose the confirmation that invalidates Battle.
                appState.backgroundScope.launch {
                    try {
                        val result = send(client)
                        if (client === appState.client) appState.notifyArenaDataChanged()
                        ensureActive()
                        if (!current()) return@launch
                        if (result.removed == false) {
                            appState.showToast("Изображение уже исключено или группа распущена.")
                        } else {
                            haptics.performHapticFeedback(HapticFeedbackType.Confirm)
                            appState.showToast(message)
                        }
                        // A changed primary may move a group to the beginning. Replace
                        // the loaded prefix atomically, respecting the API's 50-row cap.
                        feed.load(replace = true)
                        reconcile()
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        ensureActive()
                        if (appState.handleUnauthorizedIfCurrent(client, e)) return@launch
                        if (current()) appState.showToast(e.message ?: "Не удалось изменить варианты.", isError = true)
                    } finally {
                        busy = false
                    }
                }
            }
            ArenaTabGrid(feed, debounce = query.isNotEmpty(), paused = busy, onLoaded = { reconcile() }) { cluster ->
                // SFW can hide the primary of a confirmed group. The whole group is then read-only.
                val editable = cluster.groupId == null || cluster.primary != null
                VariantCard(appState, cluster, !busy && editable) { message, block -> save(message, block) }
            }
        }
    }
}

@Composable
private fun VariantCard(
    appState: AppState,
    cluster: VariantCluster,
    enabled: Boolean,
    save: (String, suspend (MonLearnerApiClient) -> VariantMutationResult) -> Unit,
) {
    val group = cluster.groupId
    var excluded by rememberSaveable { mutableStateOf(listOf<String>()) }
    var chosen by rememberSaveable { mutableStateOf<String?>(null) }
    var remove by remember { mutableStateOf<ArenaItemDTO?>(null) }
    var dissolve by remember { mutableStateOf(false) }
    val included = cluster.hashes.filterNot { it in excluded }
    val primary = if (group != null) cluster.primary else {
        chosen?.takeIf { it in included } ?: cluster.primary?.takeIf { it in included }
            ?: cluster.members.firstOrNull { it.matches > 0 && it.md5 in included }?.md5 ?: included.firstOrNull()
    }
    val haptics = LocalHapticFeedback.current
    Surface(color = MaterialTheme.colorScheme.surfaceContainerLow, shape = MaterialTheme.shapes.large) {
        Column(Modifier.fillMaxWidth().padding(12.dp), verticalArrangement = Arrangement.spacedBy(10.dp)) {
            FlowRow(horizontalArrangement = Arrangement.spacedBy(8.dp), verticalArrangement = Arrangement.spacedBy(5.dp)) {
                if (group != null) {
                    MetricPill("Подтверждена", tint = LocalSemanticColors.current.positive, monospaced = false)
                } else {
                    cluster.similarity?.let { MetricPill("Сходство $it", tint = LocalSemanticColors.current.info) }
                    cluster.distance?.let { MetricPill("pHash $it") }
                }
                Text("Изображений ${cluster.members.size}", style = MaterialTheme.typography.bodySmall)
                Text("ΔElo ${cluster.span}", style = MaterialTheme.typography.bodySmall)
                Text("Боёв ${cluster.matches}", style = MaterialTheme.typography.bodySmall)
            }
            BoxWithConstraints(Modifier.fillMaxWidth()) {
                val count = cluster.members.size
                val columns = minOf(count, maxOf(2, (maxWidth / 184.dp).toInt()))
                val gap = 8.dp
                val peek = if (columns < count) 18.dp else 0.dp
                val width = ((maxWidth - gap * (columns - 1) - peek) / columns).coerceAtLeast(108.dp)
                LazyRow(horizontalArrangement = Arrangement.spacedBy(gap)) {
                    items(cluster.members, key = { it.md5 }) { item ->
                        val md5 = item.md5
                        val active = md5 == primary
                        val checked = md5 in included
                        val selected = appState.inspectedImage?.identity == InspectedImage.fromArena(item).identity
                        Surface(
                            modifier = Modifier.width(width), shape = MaterialTheme.shapes.medium,
                            color = when {
                                selected -> MaterialTheme.colorScheme.secondaryContainer
                                active -> MaterialTheme.colorScheme.primaryContainer
                                else -> MaterialTheme.colorScheme.surfaceContainer
                            },
                        ) {
                            Column(Modifier.padding(6.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                                RemoteImage(
                                    appState, item.previewUrl, "Открыть ID ${item.imageId} в инспекторе",
                                    Modifier.fillMaxWidth().height(minOf(width, 280.dp)).clip(MaterialTheme.shapes.small)
                                        .alpha(if (checked) 1f else 0.4f).clickable {
                                            appState.inspect(InspectedImage.fromArena(item), openPanel = true)
                                        },
                                    maxPixelSize = 640,
                                )
                                Text("ID ${item.imageId}", style = MaterialTheme.typography.labelLarge)
                                Text("${item.elo.roundToInt()} Elo", style = MaterialTheme.typography.bodySmall)
                                MetricPill(item.rating, tint = ScoreColors.forRating(item.rating), monospaced = false)
                                Row(
                                    Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically,
                                    horizontalArrangement = Arrangement.SpaceEvenly,
                                ) {
                                    if (group == null) {
                                        Checkbox(
                                            checked = checked, enabled = enabled,
                                            modifier = Modifier.semantics { contentDescription = "Включить ID ${item.imageId} в группу" },
                                            onCheckedChange = { include ->
                                                excluded = if (include) excluded - md5 else excluded + md5
                                                if (!include && chosen == md5) chosen = null
                                            },
                                        )
                                    }
                                    IconButton(
                                        enabled = enabled && !active,
                                        onClick = {
                                            if (group == null) {
                                                haptics.performHapticFeedback(HapticFeedbackType.SegmentTick)
                                                chosen = md5
                                                excluded = excluded - md5
                                            } else {
                                                save("Главный вариант изменён") { client ->
                                                    client.post<VariantMutationResult, PrimaryVariant>(
                                                        "/api/arena/variants/primary", PrimaryVariant(group, md5),
                                                    )
                                                }
                                            }
                                        },
                                    ) {
                                        Icon(
                                            if (active) Icons.Rounded.Star else Icons.Rounded.StarBorder,
                                            if (active) "Главный вариант ${item.imageId}" else "Сделать ID ${item.imageId} главным",
                                            tint = if (active) LocalSemanticColors.current.warning else LocalContentColor.current,
                                        )
                                    }
                                    if (group != null) {
                                        IconButton(onClick = { remove = item }, enabled = enabled) {
                                            Icon(
                                                Icons.Rounded.RemoveCircleOutline, "Убрать ID ${item.imageId} из группы",
                                                tint = if (enabled) MaterialTheme.colorScheme.error else LocalContentColor.current,
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if (group == null) {
                FlowRow(
                    modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween,
                    verticalArrangement = Arrangement.spacedBy(4.dp),
                ) {
                    OutlinedButton(
                        enabled = enabled && cluster.hashes.size >= 2,
                        colors = ButtonDefaults.outlinedButtonColors(contentColor = MaterialTheme.colorScheme.error),
                        onClick = {
                            save("Отмечены как разные") { client ->
                                client.post<VariantMutationResult, DismissVariants>(
                                    "/api/arena/variants/dismiss", DismissVariants(cluster.hashes),
                                )
                            }
                        },
                    ) { Text("Разные") }
                    Button(
                        enabled = enabled && included.size >= 2 && primary != null,
                        onClick = {
                            if (primary != null) {
                                val body = ConfirmVariants(included, primary, excluded)
                                save("Группа подтверждена") { client ->
                                    client.post<VariantMutationResult, ConfirmVariants>("/api/arena/variants/confirm", body)
                                }
                            }
                        },
                    ) { Text("Объединить (${included.size})") }
                }
            } else {
                TextButton(
                    onClick = { dissolve = true }, enabled = enabled,
                    colors = ButtonDefaults.textButtonColors(contentColor = MaterialTheme.colorScheme.error),
                ) { Text("Распустить группу") }
            }
        }
    }
    val target = remove
    if (group != null && (dissolve || target != null)) {
        fun cancel() {
            remove = null
            dissolve = false
        }
        AlertDialog(
            onDismissRequest = { cancel() },
            title = { Text(if (target == null) "Распустить группу?" else "Убрать ID ${target.imageId} из группы?") },
            text = {
                Text(
                    if (target == null) "Все изображения сохранятся и снова станут отдельными."
                    else "Изображение сохранится. Если в группе останется один вариант, она будет распущена.",
                )
            },
            dismissButton = { TextButton(onClick = { cancel() }) { Text("Отмена") } },
            confirmButton = {
                TextButton(
                    enabled = enabled,
                    onClick = {
                        cancel()
                        save(if (target == null) "Группа распущена" else "Изображение исключено из группы") { client ->
                            client.post<VariantMutationResult, UngroupVariants>(
                                "/api/arena/variants/ungroup", UngroupVariants(group, target?.md5),
                            )
                        }
                    },
                ) { Text(if (target == null) "Распустить" else "Убрать", color = MaterialTheme.colorScheme.error) }
            },
        )
    }
}
