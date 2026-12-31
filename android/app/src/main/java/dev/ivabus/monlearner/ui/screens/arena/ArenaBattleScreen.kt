package dev.ivabus.monlearner.ui.screens.arena

import android.content.Context
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardActions
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.rounded.Undo
import androidx.compose.material.icons.rounded.ArrowDropDown
import androidx.compose.material.icons.rounded.BrokenImage
import androidx.compose.material.icons.rounded.Check
import androidx.compose.material.icons.rounded.Compare
import androidx.compose.material.icons.rounded.FilterAlt
import androidx.compose.material.icons.rounded.Info
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.SkipNext
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.DropdownMenu
import androidx.compose.material3.DropdownMenuItem
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilledTonalIconButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.key
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.runtime.snapshotFlow
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.hapticfeedback.HapticFeedbackType
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalHapticFeedback
import androidx.compose.ui.semantics.Role
import androidx.compose.ui.semantics.onClick
import androidx.compose.ui.semantics.role
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.lifecycle.ViewModel
import androidx.lifecycle.viewModelScope
import androidx.lifecycle.viewmodel.compose.viewModel
import coil3.memory.MemoryCache
import coil3.network.HttpException
import coil3.request.Disposable
import coil3.request.ErrorResult
import coil3.request.ImageRequest
import coil3.request.SuccessResult
import dev.ivabus.monlearner.core.model.AppSection
import dev.ivabus.monlearner.core.model.ArenaGauntletSeries
import dev.ivabus.monlearner.core.model.ArenaItemDTO
import dev.ivabus.monlearner.core.model.ArenaPairDTO
import dev.ivabus.monlearner.core.model.ArenaPairsResponseDTO
import dev.ivabus.monlearner.core.model.ArenaPlacementSeries
import dev.ivabus.monlearner.core.model.ArenaSide
import dev.ivabus.monlearner.core.model.ArenaStatsDTO
import dev.ivabus.monlearner.core.model.ArenaSubTab
import dev.ivabus.monlearner.core.model.ChallengerSummaryDTO
import dev.ivabus.monlearner.core.model.InspectedImage
import dev.ivabus.monlearner.core.network.ApiException
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.core.state.AppState
import dev.ivabus.monlearner.ui.components.EmptyStateView
import dev.ivabus.monlearner.ui.components.ErrorStateView
import dev.ivabus.monlearner.ui.components.LoadingStateView
import dev.ivabus.monlearner.ui.components.MetricPill
import dev.ivabus.monlearner.ui.components.ZoomableRemoteImage
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.encodeToString
import java.util.Locale
import java.util.UUID
import kotlin.math.roundToInt

private val battleModes = linkedMapOf(
    "mixed" to "Смешанный",
    "smart" to "Умный",
    "bridge" to "Мосты",
    "top" to "Топ",
    "balanced" to "Баланс",
    "random" to "Случайный",
    "cold_spots" to "Белые пятна",
    "disputes" to "Спорные",
    "redemption" to "Реабилитация",
    "same_artist" to "Один автор",
    "explore" to "Исследование",
    "inbox" to "Из ленты",
    "variants" to "Варианты",
    "placement" to "Калибровка",
    "gauntlet" to "Чемпион",
    "challenger" to "Слепой тест A/B",
)

private const val MODE_KEY = "arena.battle.mode"
private const val FILTERS_KEY = "arena.battle.filters"
private const val BT = "bt-map"
private const val PREVIEW_SIZE = 720
private const val ORIGINAL_SIZE = 1600

private val sources = mapOf(
    "all" to "Все источники", "import_dataset" to "Датасет импорта", "inbox" to "Лента", "manual" to "Вручную",
)
private val labels = mapOf("all" to "Все метки", "1" to "Импорт", "0" to "Отклонено", "unlabelled" to "Без метки")
private val ratingModes = mapOf(BT to "BT-MAP", "elo-replay" to "Elo Replay")

@Serializable
private data class BattleFilters(
    val query: String = "",
    val source: String = "all",
    val gallery: String = "all",
    val label: String = "all",
    val ingestDefault: Boolean = false,
    val queryOneSide: Boolean = false,
    val ratingMode: String? = null,
) {
    fun valid() = source in sources && gallery in arenaGalleries && label in labels &&
        (ratingMode == null || ratingMode in ratingModes)
}

@Serializable
private data class IngestRequest(val from: String, @SerialName("rating_mode") val ratingMode: String)

@Serializable
private data class IngestResult(val added: Int)

private fun ArenaPairDTO.allowed(sfw: Boolean) =
    left.md5 != right.md5 && (!sfw || (left.rating == "general" && right.rating == "general"))

private val ArenaItemDTO.preview get() = previewUrl.ifBlank { originalUrl }

// Visual state is invalidated independently of the client-scoped vote queue.
private class BattleViewModel(app: AppState) : ViewModel() {
    var session by mutableStateOf<BattleSession?>(null)
        private set

    init {
        viewModelScope.launch {
            snapshotFlow { Triple(app.client, app.sfwNonce, app.arenaDataRevision) }.collect { (client, nonce, revision) ->
                val previous = session
                if (previous != null && previous.client !== client) previous.votes.reset()
                previous?.close()
                val next = BattleSession(app, nonce, revision, viewModelScope)
                session = next
                // Variant edits usually arrive while the user is still on the Variants tab.
                if (previous != null && previous.client === client && previous.nonce == nonce) next.start()
            }
        }
    }

    override fun onCleared() {
        session?.close()
    }
}

private data class ConfirmedBattle(
    val id: String,
    val pair: ArenaPairDTO,
    val mode: String,
    val filters: BattleFilters,
)

private data class PrefetchSpec(val path: String, val size: Int)

private class BattleSession(val app: AppState, val nonce: Int, private val revision: Int, parent: CoroutineScope) {
    private val scope = CoroutineScope(parent.coroutineContext + SupervisorJob(parent.coroutineContext[Job]))
    val votes = app.getOrPutClientSession("arena.vote.coordinator") { ArenaVoteCoordinator(app.backgroundScope) }
    val client = app.client
    private val queue = mutableListOf<ArenaPairDTO>()
    private val failedMD5s = mutableSetOf<String>()
    private val prefetches = mutableSetOf<Disposable>()
    private val votedCooldown = ArrayDeque<String>()
    private val skippedPairs = ArrayDeque<String>()
    private val gauntletCooldown get() = votedCooldown.toSet() + skippedPairs + votes.reservedPairIds
    private val history = ArrayDeque<ConfirmedBattle>()
    private val finished = mutableSetOf<String>()
    private var placement: ArenaPlacementSeries? = null
    private var gauntlet = ArenaGauntletSeries()
    private val faced = mutableSetOf<String>()
    private val contenders = mutableMapOf<String, MutableList<ArenaPairDTO>>()
    private val scouting = mutableMapOf<String, Job>()
    private var refillJob: Job? = null
    private var started = false

    var mode by mutableStateOf("mixed")
        private set
    var filters by mutableStateOf(BattleFilters())
        private set
    var feedback by mutableStateOf<String?>(null)
        private set
    var stats by mutableStateOf<ArenaStatsDTO?>(null)
        private set
    var pair by mutableStateOf<ArenaPairDTO?>(null)
        private set
    var upcoming by mutableStateOf<List<PrefetchSpec>>(emptyList())
        private set
    private val prefetchedKeys = LinkedHashSet<String>()
    var loading by mutableStateOf(false)
        private set
    var error by mutableStateOf<String?>(null)
        private set
    var busy by mutableStateOf(false)
        private set
    val current get() = scope.isActive && nonce == app.sfwNonce && app.client === client && revision == app.arenaDataRevision
    val unlocked get() = current && !busy && votes.pendingError == null && !app.isTogglingSfw
    val blind get() = mode == "challenger" || pair?.mode == "challenger"
    val ratingMode get() = filters.ratingMode ?: stats?.ratingMode?.takeIf { it in ratingModes } ?: BT
    val progress get() = when (mode) {
        "placement" -> "${placement?.step ?: 1}/${ArenaPlacementSeries.STEPS}"
        "gauntlet" -> "${gauntlet.streak}/${ArenaGauntletSeries.MAX_STREAK}"
        else -> null
    }
    private val undoTarget get() = votes.lastPendingId ?: history.lastOrNull()?.id?.takeIf {
        stats?.canUndo == true && stats?.lastMatch?.matchId == it
    }
    val canUndo get() = unlocked && undoTarget != null

    fun close() {
        scope.cancel()
        clearPrefetches()
        queue.clear()
        clearGauntlet()
        placement = null
        history.clear()
        pair = null
        upcoming = emptyList()
    }

    private fun clearPrefetches() {
        prefetches.forEach { it.dispose() }
        prefetches.clear()
        prefetchedKeys.clear()
    }

    fun trackPrefetch(handle: Disposable) {
        if (!current) return handle.dispose()
        prefetches.removeAll { it.job.isCompleted }
        prefetches.add(handle)
    }

    fun start() {
        if (started || !current || app.isTogglingSfw) return
        started = true
        scope.launch {
            try {
                mode = app.getPreferenceString(MODE_KEY)?.takeIf { it in battleModes } ?: "mixed"
                app.getPreferenceString(FILTERS_KEY)?.let { saved ->
                    filters = MonLearnerJson.decodeFromString(BattleFilters.serializer(), saved)
                        .takeIf { it.valid() } ?: BattleFilters()
                }
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                app.showToast("Не удалось восстановить настройки боя.", isError = true)
            }
            reload()
        }
    }

    private fun updateStats(value: ArenaStatsDTO): Boolean {
        if (!current) return false
        if (value.sfw == true && !app.sfw && !app.isTogglingSfw) {
            app.applySfwState(true, app.sfwVersion, app.sfwEpoch)
            return false
        }
        stats = value
        return true
    }

    fun reload() {
        if (!current || busy) return
        busy = true
        error = null
        scope.launch {
            try {
                if (!votes.awaitIdle() || !current) return@launch
                if (updateStats(client.get<ArenaStatsDTO>("/api/arena/state"))) resetPairs()
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                app.handleUnauthorizedIfCurrent(client, e)
                error = e.message ?: "Не удалось загрузить Арену."
            } finally {
                busy = false
            }
        }
    }

    fun select(mode: String = this.mode, filters: BattleFilters = this.filters) {
        if (!unlocked || stats == null || (mode == this.mode && filters == this.filters)) return
        this.mode = mode
        this.filters = filters
        app.backgroundScope.launch {
            try {
                app.putPreferenceString(MODE_KEY, mode)
                app.putPreferenceString(FILTERS_KEY, MonLearnerJson.encodeToString(filters))
            } catch (e: CancellationException) {
                throw e
            } catch (_: Exception) {
                app.showToast("Не удалось сохранить настройки боя.", isError = true)
            }
        }
        resetPairs()
    }

    private fun cancelRefill() {
        refillJob?.cancel()
        refillJob = null
        loading = false
    }

    private fun resetPairs(restore: ArenaPairDTO? = null) {
        cancelRefill()
        error = null
        queue.clear()
        skippedPairs.clear()
        finished.clear()
        clearPrefetches()
        feedback = null
        placement = restore?.let { restored ->
            restored.placementItems()?.let { (focus, anchor) ->
                newPlacement(focus, anchor).apply { takeNext(mutableListOf(restored)) }
            }
        }
        clearGauntlet()
        pair = restore
        updatePreviews()
        refill(placement?.focusMd5)
    }

    private fun newPlacement(focus: ArenaItemDTO, anchor: ArenaItemDTO) =
        ArenaPlacementSeries(focus, if (focus.matches == 0) anchor.elo else focus.elo)

    private fun finishPlacement() {
        val md5 = placement?.focusMd5 ?: return
        finished.add(md5)
        queue.removeAll { it.focusMd5 == md5 }
        placement = null
    }

    private fun takePlacement(): ArenaPairDTO? {
        placement?.takeNext(queue)?.let { return it }
        finishPlacement()
        val (focus, anchor) = queue.firstOrNull()?.placementItems() ?: return null
        placement = newPlacement(focus, anchor)
        return placement?.takeNext(queue)
    }

    private fun clearGauntlet() {
        scouting.values.forEach { it.cancel() }
        scouting.clear()
        contenders.clear()
        faced.clear()
        gauntlet = ArenaGauntletSeries()
    }

    private fun resetChampion(previous: ArenaPairDTO) {
        cancelRefill()
        clearGauntlet()
        val previousIds = setOf(previous.left.md5, previous.right.md5)
        queue.removeAll { it.left.md5 in previousIds || it.right.md5 in previousIds }
    }

    private fun recordChampion(shown: ArenaPairDTO, winner: ArenaSide) {
        val won = if (winner == ArenaSide.LEFT) shown.left.md5 else shown.right.md5
        val lost = if (winner == ArenaSide.LEFT) shown.right.md5 else shown.left.md5
        scouting.remove(lost)?.cancel()
        contenders.remove(lost)
        if (gauntlet.champion?.md5 != won) faced.clear()
        faced.add(lost)
        gauntlet.recordWin(shown, winner)
    }

    // Ask the server for both possible winners before the tap. Only reuse actual
    // server matchups, including when a filter removes the champion from the pool.
    private fun preloadContenders(champion: String, opponent: String?) {
        if (champion in scouting || champion in contenders) return
        val excluded = failedMD5s.toMutableSet()
        if (champion == gauntlet.champion?.md5) excluded.addAll(faced)
        if (opponent != null) excluded.add(opponent)
        val reserved = votes.reservedPairIds.toMutableSet()
        pair?.let { reserved.add(it.pairId) }
        val params = pairParams(reserved, excluded, champion = champion)
        val job = scope.launch(start = CoroutineStart.LAZY) {
            val result = try {
                client.get<ArenaPairsResponseDTO>("/api/arena/pairs", params)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                ensureActive()
                scouting.remove(champion)
                app.handleUnauthorizedIfCurrent(client, e)
                if (current && pair == null && gauntlet.champion?.md5 == champion) {
                    loading = false
                    error = e.message ?: "Не удалось подобрать соперника."
                }
                return@launch
            }
            ensureActive()
            scouting.remove(champion)
            if (!current) return@launch
            reserved.addAll(gauntletCooldown)
            contenders[champion] = result.pairs.filterTo(mutableListOf()) { p ->
                (p.left.md5 == champion || p.right.md5 == champion) &&
                    p.left.md5 !in excluded && p.right.md5 !in excluded &&
                    playable(p) && reserved.add(p.pairId)
            }
            if (pair == null && gauntlet.champion?.md5 == champion) {
                loading = false
                advance()
            } else updatePreviews()
        }
        scouting[champion] = job
        job.start()
    }

    private fun nextGauntlet(): ArenaPairDTO? {
        val champion = gauntlet.champion?.md5
        val cooldown = gauntletCooldown
        if (champion != null) {
            val batch = contenders[champion] ?: return null
            val next = gauntlet.takeNext(batch, cooldown, requireChampion = true)
            if (batch.isEmpty()) contenders.remove(champion)
            if (next != null) return next
            clearGauntlet()
        }
        queue.removeAll { it.pairId in cooldown }
        return queue.removeFirstOrNull()
    }

    private fun rememberPair(cooldown: ArrayDeque<String>, id: String) {
        cooldown.addLast(id)
        if (cooldown.size > 200) cooldown.removeFirst()
    }

    private fun advance() {
        pair = when (mode) {
            "placement" -> takePlacement()
            "gauntlet" -> nextGauntlet()
            else -> queue.removeFirstOrNull()
        }
        updatePreviews()
        refill()
    }

    private fun updatePreviews() {
        val visible = setOf(pair?.left?.md5, pair?.right?.md5)
        val nextPairs = (contenders.values.mapNotNull { it.firstOrNull() } + queue.take(4))
            .filter { playable(it) }.take(4)
        val previewTargets = nextPairs
            .flatMap { listOf(it.left, it.right) }
            .filterNot { it.md5 in visible }
            .map { it.preview }
            .filter { it.isNotBlank() }
            .distinct()
            .map { PrefetchSpec(it, PREVIEW_SIZE) }
        val originalTargets = nextPairs.take(3)
            .flatMap { listOf(it.left, it.right) }
            .filterNot { it.md5 in visible }
            .mapNotNull { item ->
                item.originalUrl.takeIf { it.isNotBlank() && it != item.preview }
            }
            .distinct()
            .map { PrefetchSpec(it, ORIGINAL_SIZE) }
        upcoming = previewTargets + originalTargets
    }

    fun markPrefetched(key: String): Boolean {
        if (!prefetchedKeys.add(key)) return false
        if (prefetchedKeys.size > 96) {
            val iter = prefetchedKeys.iterator()
            if (iter.hasNext()) {
                iter.next()
                iter.remove()
            }
        }
        return true
    }

    private fun playable(p: ArenaPairDTO) =
        p.allowed(app.sfw) && p.left.md5 !in failedMD5s && p.right.md5 !in failedMD5s

    private fun pairParams(
        reserved: Set<String>,
        excluded: Set<String>,
        focus: String? = null,
        champion: String? = null,
    ) = buildList {
        add("mode" to mode)
        add("count" to when {
            champion != null -> "4"
            mode == "placement" -> "7"
            else -> "8"
        })
        add("rating" to if (app.sfw) "general" else "all")
        add("source" to filters.source)
        add("gallery" to filters.gallery)
        add("label" to filters.label)
        add("ingest_default" to if (filters.ingestDefault) "1" else "0")
        add("query_one_side" to if (filters.queryOneSide) "1" else "0")
        if (filters.query.isNotBlank()) add("query" to filters.query)
        if (reserved.isNotEmpty()) add("exclude" to reserved.joinToString(","))
        if (excluded.isNotEmpty()) add("exclude_md5" to excluded.joinToString(","))
        if (focus != null) add("focus_md5" to focus)
        if (champion != null) add("champion_md5" to champion)
    }

    private fun refill(focus: String? = null) {
        if (loading || !current) return
        if (mode == "gauntlet") {
            val shown = pair
            val champion = gauntlet.champion?.md5
            if (shown != null) {
                val finalDefense = gauntlet.streak == ArenaGauntletSeries.MAX_STREAK - 1
                if (!finalDefense || champion != shown.left.md5) preloadContenders(shown.left.md5, shown.right.md5)
                if (!finalDefense || champion != shown.right.md5) preloadContenders(shown.right.md5, shown.left.md5)
                return
            }
            if (champion != null) {
                loading = true
                preloadContenders(champion, null)
                return
            }
        }
        val excluded = failedMD5s.toMutableSet()
        if (mode == "placement") {
            excluded.addAll(finished)
            // Each batch contains one newcomer. Fetch the next batch during the current series.
            val active = placement?.focusMd5
            if (active != null && focus == null) {
                if (queue.any { it.focusMd5 != active }) return
                excluded.add(active)
            }
        } else if (queue.size > 5) return
        val reserved = queue.mapTo(mutableSetOf()) { it.pairId }
        pair?.let { reserved.add(it.pairId) }
        val pending = votes.reservedPairIds
        reserved.addAll(pending)
        val params = pairParams(reserved, excluded, focus)
        val wasPrefetch = pair != null
        loading = true
        error = null
        refillJob = scope.launch {
            val result = try {
                client.get<ArenaPairsResponseDTO>("/api/arena/pairs", params)
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                ensureActive()
                loading = false
                app.handleUnauthorizedIfCurrent(client, e)
                error = e.message ?: "Не удалось загрузить пары."
                return@launch
            }
            ensureActive()
            if (!current) return@launch
            loading = false
            reserved.addAll(if (mode == "gauntlet") gauntletCooldown else votes.reservedPairIds)
            pair?.let { reserved.add(it.pairId) }
            for (p in result.pairs) {
                if (!playable(p) || p.left.md5 in excluded || p.right.md5 in excluded) continue
                if (mode == "placement") {
                    val newcomer = p.placementItems()?.first ?: continue
                    if (newcomer.md5 in finished) continue
                }
                if (reserved.add(p.pairId)) queue.add(p)
            }
            when {
                pair == null && queue.isNotEmpty() -> advance()
                // The last pair can be voted on and acknowledged while this request is in flight.
                // A fresh request starts without a pair, so an empty pool won't loop.
                pair == null && (wasPrefetch || pending.isNotEmpty() || votes.hasPendingVotes) -> {
                    if (votes.awaitIdle() && current && pair == null) refill()
                }
                else -> {
                    updatePreviews()
                    if (focus != null) refill()
                }
            }
        }
    }

    fun skip(shown: ArenaPairDTO) {
        if (!unlocked || shown !== pair) return
        if (mode == "gauntlet") {
            rememberPair(skippedPairs, shown.pairId)
            resetChampion(shown)
        }
        advance()
    }

    fun imageFailed(md5: String) {
        val shown = pair ?: return
        if (!current || (shown.left.md5 != md5 && shown.right.md5 != md5)) return
        if (!failedMD5s.add(md5)) return
        queue.removeAll { !playable(it) }
        if (mode == "gauntlet") resetChampion(shown)
        if (placement?.focusMd5 == md5) finishPlacement()
        advance()
    }

    fun retryVotes() {
        if (!current) return
        votes.retry()
        scope.launch {
            if (votes.awaitIdle() && current && pair == null && !loading && !busy) {
                if (stats == null) reload() else refill()
            }
        }
    }

    fun vote(shown: ArenaPairDTO, outcome: String) {
        if (!unlocked || pair !== shown || !playable(shown)) return
        val battle = ConfirmedBattle(UUID.randomUUID().toString(), shown, mode, filters)
        val request = ArenaVoteRequest(
            matchId = battle.id, leftMd5 = shown.left.md5, rightMd5 = shown.right.md5,
            winner = outcome, mode = shown.mode, ratingMode = ratingMode,
            pairId = shown.pairId, reason = shown.reason, sfw = app.sfw,
        )
        votes.enqueue(
            client, request, nonce, { app.sfwNonce }, { app.client },
            onSuccess = { result ->
                if (updateStats(result.stats)) {
                    if (result.match?.undone == true) {
                        app.showToast("Этот бой уже отменён.")
                        resetPairs()
                    } else {
                        history.addLast(battle)
                        if (history.size > 10) history.removeFirst()
                        feedback = if (blind || battle.mode == "challenger" || shown.mode == "challenger") null else {
                            String.format(
                                Locale.getDefault(), "A / B   ·   ΔElo %+.1f / %+.1f   ·   ΔScore %+.2f / %+.2f",
                                result.left.deltaElo, result.right.deltaElo, result.left.deltaScore, result.right.deltaScore,
                            )
                        }
                        rememberPair(votedCooldown, shown.pairId)
                        pair = pair?.withRatings(result)
                        queue.replaceAll { it.withRatings(result) }
                        contenders.values.forEach { batch -> batch.replaceAll { it.withRatings(result) } }
                        val inspected = app.inspectedImage?.md5
                        if (app.showInspector && (inspected == request.leftMd5 || inspected == request.rightMd5)) {
                            app.refreshInspector()
                        }
                        result.warning?.let { app.showToast(it, isError = true) }
                    }
                }
            },
            onFailure = { e ->
                if (!app.handleUnauthorizedIfCurrent(client, e) && current) {
                    app.showToast("Голос не подтверждён.", isError = true)
                }
            },
        )
        val winner = when (outcome) {
            "left" -> ArenaSide.LEFT
            "right" -> ArenaSide.RIGHT
            else -> null
        }
        when (mode) {
            "placement" -> {
                if (placement?.step == ArenaPlacementSeries.STEPS) {
                    finishPlacement()
                    app.showToast("Калибровка завершена · 4/4")
                } else {
                    placement?.recordVote(
                        when (winner) {
                            ArenaSide.LEFT -> shown.left.md5
                            ArenaSide.RIGHT -> shown.right.md5
                            null -> null
                        },
                    )
                }
            }
            "gauntlet" -> {
                if (winner == null) {
                    resetChampion(shown)
                } else {
                    recordChampion(shown, winner)
                    if (gauntlet.streak == ArenaGauntletSeries.MAX_STREAK) {
                        app.showToast("Чемпион · 5 побед подряд!")
                        resetChampion(shown)
                    }
                }
            }
        }
        advance()
    }

    private fun ArenaPairDTO.withRatings(result: ArenaVoteResponse): ArenaPairDTO {
        fun updated(item: ArenaItemDTO): ArenaItemDTO {
            val change = when (item.md5) {
                result.left.md5 -> result.left
                result.right.md5 -> result.right
                else -> return item
            }
            return item.copy(elo = change.eloAfter, score = change.scoreAfter, matches = change.matches)
        }
        return copy(left = updated(left), right = updated(right))
    }

    fun skipFailed() {
        if (!current) return
        votes.skipFailed()
        reload()
    }

    fun undo() {
        val target = undoTarget ?: return
        mutate {
            val previous = history.lastOrNull()
            check(previous != null && previous.id == target && stats?.lastMatch?.matchId == target) {
                "Последний бой изменился. Обновляю данные."
            }
            val result: ArenaVoteResponse = client.post(
                "/api/arena/undo", ArenaUndoRequest(target, ratingMode),
            )
            check(result.undoneMatchId == target) { "Сервер не подтвердил отмену боя." }
            if (!updateStats(result.stats)) return@mutate
            history.removeLast()
            votedCooldown.remove(previous.pair.pairId)
            val restore = previous.pair.takeIf {
                mode == previous.mode && filters == previous.filters && playable(it) &&
                    it.left.md5 == result.left.md5 && it.right.md5 == result.right.md5
            }
            resetPairs(restore?.withRatings(result))
            app.showToast("Последний бой отменён.")
        }
    }

    fun ingest() = mutate {
        val result: IngestResult = client.post(
            "/api/arena/ingest", IngestRequest("inbox", ratingMode), timeoutSeconds = 120L,
        )
        if (!current) return@mutate
        app.showToast("Добавлено из ленты · ${result.added}")
        if (updateStats(client.get<ArenaStatsDTO>("/api/arena/state"))) resetPairs()
    }

    fun recompute() = mutate {
        val result: ArenaRecomputeResponse = client.post(
            "/api/arena/recompute", ArenaRecomputeRequest(BT), timeoutSeconds = 180L,
        )
        if (updateStats(result.stats)) {
            resetPairs()
            app.showToast("Рейтинг Bradley–Terry пересчитан.")
        }
    }

    private fun mutate(action: suspend () -> Unit) {
        if (!unlocked) return
        busy = true
        scope.launch {
            try {
                if (votes.awaitIdle() && current && !app.isTogglingSfw) action()
                return@launch
            } catch (e: CancellationException) {
                throw e
            } catch (e: Exception) {
                if (app.handleUnauthorizedIfCurrent(client, e) || !current) return@launch
                app.showToast(e.message ?: "Не удалось обновить Арену.", isError = true)
            } finally {
                busy = false
            }
            reload()
        }
    }
}

@Composable
fun ArenaBattleScreen(appState: AppState) {
    val model: BattleViewModel = viewModel { BattleViewModel(appState) }
    val session = model.session
    if (session == null || !session.current || appState.isTogglingSfw) {
        LoadingStateView("Загрузка Арены…")
        return
    }
    key(session) {
        LaunchedEffect(session) { session.start() }
        val pair = session.pair?.takeIf { it.allowed(appState.sfw) }
        val active = appState.selectedSection == AppSection.ARENA &&
            appState.arenaTab == ArenaSubTab.BATTLE && !appState.showingMoreRoot
        var inspectedSide by remember(pair?.pairId) { mutableStateOf(ArenaSide.LEFT) }
        LaunchedEffect(active, pair, inspectedSide, session.blind) {
            if (!active || !session.current) return@LaunchedEffect
            if (pair == null) {
                appState.clearInspector()
            } else {
                val item = if (inspectedSide == ArenaSide.LEFT) pair.left else pair.right
                val image = InspectedImage.fromArena(item, hideScores = session.blind)
                if (image != appState.inspectedImage) appState.inspect(image, openPanel = false)
            }
        }
        if (active) PrefetchPreviews(session)
        BattleContent(session, pair) { side ->
            if (active && session.current && pair != null && pair.allowed(appState.sfw)) {
                inspectedSide = side
                val item = if (side == ArenaSide.LEFT) pair.left else pair.right
                appState.inspect(InspectedImage.fromArena(item, hideScores = session.blind), openPanel = true)
            }
        }
    }
}

private fun BattleSession.imageRequest(context: Context, path: String, size: Int): ImageRequest {
    val url = client.resolveUrlString(path)
    // Keep both keys identical to RemoteImage, including the SFW generation.
    return ImageRequest.Builder(context).data(url)
        .memoryCacheKey("$url#$size#$nonce")
        .diskCacheKey("$url#$nonce")
        .size(size, size)
        .listener(onError = { _, result -> handleImageError(result) })
        .build()
}

private fun BattleSession.handleImageError(result: ErrorResult) {
    if (!current) return
    val cause = result.throwable as? HttpException ?: return
    val status = cause.response.code
    if (status == 401 || status == 403) {
        app.handleUnauthorizedIfCurrent(client, ApiException(status, cause.message.orEmpty()))
    }
}

@Composable
private fun PrefetchPreviews(session: BattleSession) {
    val loader = session.app.imageLoader ?: return
    val context = LocalContext.current
    val targets = session.upcoming
    // Keep requests alive as the pair becomes visible, but stop them on visual reset.
    LaunchedEffect(loader, session.nonce, targets) {
        for (spec in targets) {
            if (!session.current) return@LaunchedEffect
            val url = session.client.resolveUrlString(spec.path)
            val cacheKey = "$url#${spec.size}#${session.nonce}"
            if (loader.memoryCache?.get(MemoryCache.Key(cacheKey)) != null) continue
            if (session.markPrefetched(cacheKey)) {
                session.trackPrefetch(loader.enqueue(session.imageRequest(context.applicationContext, spec.path, spec.size)))
            }
        }
    }
}

private data class BattleImage(
    val path: String,
    val size: Int,
    val placeholderKey: String? = null,
)

// Prefer already-prefetched original immediately, then prefetched preview with seamless upgrade.
@Composable
private fun battleImage(session: BattleSession, item: ArenaItemDTO): BattleImage? {
    val loader = session.app.imageLoader
    val context = LocalContext.current
    val previewPath = item.preview
    val originalPath = item.originalUrl.takeIf { it.isNotBlank() && it != previewPath }
    val previewUrl = remember(previewPath, session.client) {
        if (previewPath.isBlank()) "" else session.client.resolveUrlString(previewPath)
    }
    val previewKey = remember(previewUrl, session.nonce) {
        if (previewUrl.isBlank()) null else "$previewUrl#$PREVIEW_SIZE#${session.nonce}"
    }
    var image by remember(loader, item.md5, previewPath, originalPath, session.nonce) {
        val originalCached = originalPath?.let { orig ->
            val origUrl = session.client.resolveUrlString(orig)
            val hit = loader?.memoryCache?.get(MemoryCache.Key("$origUrl#$ORIGINAL_SIZE#${session.nonce}"))
            if (hit != null) BattleImage(orig, ORIGINAL_SIZE, previewKey) else null
        }
        val previewCached = if (originalCached == null && previewKey != null) {
            val hit = loader?.memoryCache?.get(MemoryCache.Key(previewKey))
            if (hit != null) BattleImage(previewPath, PREVIEW_SIZE, null) else null
        } else {
            null
        }
        mutableStateOf(originalCached ?: previewCached)
    }
    LaunchedEffect(loader, item.md5, previewPath, originalPath, session.nonce) {
        if (loader != null) {
            if (image == null && previewPath.isNotBlank() &&
                loader.execute(session.imageRequest(context, previewPath, PREVIEW_SIZE)) is SuccessResult
            ) {
                image = BattleImage(previewPath, PREVIEW_SIZE, null)
            }
            if (originalPath != null && image?.path != originalPath &&
                loader.execute(session.imageRequest(context, originalPath, ORIGINAL_SIZE)) is SuccessResult
            ) {
                image = BattleImage(originalPath, ORIGINAL_SIZE, previewKey)
            }
        }
        if (image == null) {
            image = BattleImage("", 0, null)
            if (loader != null) session.imageFailed(item.md5)
        }
    }
    return image
}

@Composable
private fun BattleContent(session: BattleSession, pair: ArenaPairDTO?, inspect: (ArenaSide) -> Unit) {
    val haptics = LocalHapticFeedback.current
    val left = pair?.let { battleImage(session, it.left) }
    val right = pair?.let { battleImage(session, it.right) }
    val ready = session.unlocked && pair != null &&
        !left?.path.isNullOrEmpty() && !right?.path.isNullOrEmpty()
    val vote: (String) -> Unit = { outcome ->
        val current = session.pair
        if (ready && current != null && current.pairId == pair?.pairId && session.unlocked) {
            haptics.performHapticFeedback(
                if (outcome == "draw") HapticFeedbackType.TextHandleMove else HapticFeedbackType.LongPress,
            )
            session.vote(current, outcome)
        }
    }
    var showFilters by remember { mutableStateOf(false) }
    BoxWithConstraints(Modifier.fillMaxSize().padding(horizontal = 6.dp)) {
        val stacked = maxWidth < maxHeight
        val compact = maxWidth < 720.dp
        Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(4.dp)) {
            Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                ModeMenu(session)
                BattleStats(session, Modifier.weight(1f))
                if (!stacked) {
                    BattleActions(session, pair, ready, compact, vote)
                }
                IconButton(
                    onClick = { showFilters = true },
                    enabled = session.stats != null && session.unlocked,
                ) {
                    Icon(
                        Icons.Rounded.FilterAlt, "Фильтры и настройки боя",
                        tint = if (session.filters == BattleFilters()) MaterialTheme.colorScheme.onSurfaceVariant
                        else MaterialTheme.colorScheme.primary,
                    )
                }
            }
            if (showFilters) BattleFilterSheet(session) { showFilters = false }
            if (session.blind) {
                ChallengerBanner(session)
            } else {
                session.feedback?.let { feedback ->
                    Surface(shape = MaterialTheme.shapes.small, color = MaterialTheme.colorScheme.secondaryContainer) {
                        Text(
                            feedback, style = MaterialTheme.typography.labelMedium,
                            modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(6.dp),
                        )
                    }
                }
            }
            val failure = session.votes.pendingError
            if (failure != null) {
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(
                        failure, modifier = Modifier.weight(1f), maxLines = 2,
                        overflow = TextOverflow.Ellipsis, color = MaterialTheme.colorScheme.error,
                        style = MaterialTheme.typography.bodySmall,
                    )
                    TextButton(onClick = { session.retryVotes() }) { Text("Повторить") }
                    TextButton(onClick = { session.skipFailed() }) { Text("Пропустить") }
                }
            }
            Box(Modifier.fillMaxWidth().weight(1f)) {
                if (pair == null) {
                    val error = session.error
                    when {
                        error != null -> ErrorStateView(error, onRetry = { session.reload() })
                        session.loading || session.stats == null || session.busy || session.votes.hasPendingVotes ->
                            LoadingStateView("Подбор пары…")
                        else -> EmptyStateView(
                            title = "Нет подходящих пар",
                            icon = Icons.Rounded.Compare,
                            message = "Измените режим или фильтр по тегам.",
                            actionLabel = "Обновить",
                            onAction = { session.reload() },
                        )
                    }
                } else {
                    val card: @Composable (ArenaSide, Modifier) -> Unit = { side, modifier ->
                        val first = side == ArenaSide.LEFT
                        val item = if (first) pair.left else pair.right
                        BattleCard(
                            session = session,
                            gestureKey = "${pair.pairId}:${item.md5}",
                            image = if (first) left else right,
                            label = if (first) "A" else "B",
                            modifier = modifier,
                            enabled = ready,
                            onVote = { vote(if (first) "left" else "right") },
                            onInspect = { inspect(side) },
                        )
                    }
                    if (stacked) {
                        Column(Modifier.fillMaxSize(), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                            card(ArenaSide.LEFT, Modifier.fillMaxWidth().weight(1f))
                            card(ArenaSide.RIGHT, Modifier.fillMaxWidth().weight(1f))
                        }
                    } else {
                        Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            card(ArenaSide.LEFT, Modifier.weight(1f))
                            card(ArenaSide.RIGHT, Modifier.weight(1f))
                        }
                    }
                }
            }
            if (stacked) {
                Row(
                    Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(4.dp, Alignment.CenterHorizontally),
                    verticalAlignment = Alignment.CenterVertically,
                ) {
                    BattleActions(session, pair, ready, compact = false, vote = vote)
                }
            }
        }
    }
}

@Composable
private fun ModeMenu(session: BattleSession) {
    var expanded by remember { mutableStateOf(false) }
    Box {
        TextButton(
            onClick = { expanded = true },
            enabled = session.stats != null && session.unlocked,
        ) {
            Text(
                battleModes.getValue(session.mode), modifier = Modifier.widthIn(max = 124.dp),
                maxLines = 1, overflow = TextOverflow.Ellipsis,
            )
            Icon(Icons.Rounded.ArrowDropDown, "Режим боя")
        }
        DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
            battleModes.forEach { (id, name) ->
                DropdownMenuItem(
                    text = { Text(name) },
                    trailingIcon = {
                        if (session.mode == id) Icon(Icons.Rounded.Check, "Выбрано")
                    },
                    onClick = {
                        expanded = false
                        session.select(mode = id)
                    },
                )
            }
        }
    }
}

@Composable
private fun BattleStats(session: BattleSession, modifier: Modifier) {
    Row(
        modifier.horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(5.dp),
        verticalAlignment = Alignment.CenterVertically,
    ) {
        if (session.busy || session.votes.hasPendingVotes) {
            CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp)
        }
        session.progress?.let { MetricPill(it, tint = MaterialTheme.colorScheme.tertiary) }
        session.stats?.let { stats ->
            MetricPill(
                "Сегодня ${stats.todayMatches}/${stats.dailyGoal}",
                tint = MaterialTheme.colorScheme.primary,
            )
            MetricPill("Боёв ${stats.activeMatches}")
            MetricPill(if (session.ratingMode == BT) "BT-MAP" else "Elo")
        }
        if (session.filters.query.isNotBlank()) MetricPill(session.filters.query, monospaced = false)
    }
}

@Composable
private fun BattleActions(
    session: BattleSession,
    pair: ArenaPairDTO?,
    ready: Boolean,
    compact: Boolean,
    vote: (String) -> Unit,
) {
    val haptics = LocalHapticFeedback.current
    FilledTonalButton(onClick = { vote("draw") }, enabled = ready) { Text("Ничья", maxLines = 1) }
    val skip: () -> Unit = {
        if (pair != null) {
            haptics.performHapticFeedback(HapticFeedbackType.TextHandleMove)
            session.skip(pair)
        }
    }
    if (compact) {
        IconButton(onClick = skip, enabled = session.unlocked && pair != null) {
            Icon(Icons.Rounded.SkipNext, "Пропустить")
        }
    } else {
        TextButton(onClick = skip, enabled = session.unlocked && pair != null) { Text("Пропустить") }
    }
    IconButton(onClick = { session.undo() }, enabled = session.canUndo) {
        Icon(Icons.AutoMirrored.Rounded.Undo, "Отменить")
    }
    IconButton(onClick = { session.recompute() }, enabled = session.unlocked && session.stats != null) {
        Icon(Icons.Rounded.Refresh, "Пересчёт BT")
    }
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
private fun BattleFilterSheet(session: BattleSession, close: () -> Unit) {
    var draft by remember(session.filters) { mutableStateOf(session.filters) }
    fun applyFilters() {
        session.select(filters = draft.copy(query = draft.query.trim()))
        close()
    }
    ModalBottomSheet(onDismissRequest = close) {
        Column(
            Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp),
        ) {
            Text("Настройки боя", style = MaterialTheme.typography.titleLarge)
            OutlinedTextField(
                value = draft.query, onValueChange = { draft = draft.copy(query = it) },
                label = { Text("Теги Monbooru") }, singleLine = true, modifier = Modifier.fillMaxWidth(),
                keyboardOptions = KeyboardOptions(imeAction = ImeAction.Search),
                keyboardActions = KeyboardActions(onSearch = { applyFilters() }),
            )
            FilterChip(
                selected = draft.queryOneSide, onClick = { draft = draft.copy(queryOneSide = !draft.queryOneSide) },
                label = { Text("Запрос только для одной стороны") },
            )
            FilterChip(
                selected = draft.ingestDefault, onClick = { draft = draft.copy(ingestDefault = !draft.ingestDefault) },
                label = { Text("Подтягивать из default по запросу") },
            )
            BattleOption("Источник", draft.source, sources) { draft = draft.copy(source = it) }
            BattleOption("Галерея", draft.gallery, arenaGalleries) { draft = draft.copy(gallery = it) }
            BattleOption("Метка", draft.label, labels) { draft = draft.copy(label = it) }
            BattleOption("Расчёт рейтинга", draft.ratingMode ?: session.ratingMode, ratingModes) {
                draft = draft.copy(ratingMode = it)
            }
            Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
                TextButton(onClick = { draft = BattleFilters(ratingMode = draft.ratingMode) }) { Text("Сбросить фильтры") }
                FilledTonalButton(onClick = { applyFilters() }, enabled = session.unlocked) { Text("Применить") }
            }
            TextButton(
                onClick = { applyFilters(); session.ingest() },
                enabled = session.unlocked, modifier = Modifier.fillMaxWidth(),
            ) { Text("Подтянуть из ленты") }
        }
    }
}

@Composable
private fun BattleOption(title: String, value: String, choices: Map<String, String>, onSelect: (String) -> Unit) {
    Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
        Text(title, Modifier.weight(1f), style = MaterialTheme.typography.bodyMedium)
        ArenaOptionMenu(value, choices, onSelect = onSelect)
    }
}

@Composable
private fun ChallengerBanner(session: BattleSession) {
    var summary by remember { mutableStateOf<ChallengerSummaryDTO?>(null) }
    var problem by remember { mutableStateOf<String?>(null) }
    LaunchedEffect(session.stats?.lastMatch?.matchId, session.votes.hasPendingVotes) {
        if (session.votes.hasPendingVotes) return@LaunchedEffect
        try {
            summary = session.client.get<ChallengerSummaryDTO>("/api/arena/challenger-summary")
            problem = null
        } catch (e: CancellationException) {
            throw e
        } catch (e: Exception) {
            if (session.app.handleUnauthorizedIfCurrent(session.client, e)) return@LaunchedEffect
            problem = e.message ?: "Не удалось загрузить итоги."
        }
    }
    val data = summary
    val message = when {
        problem != null -> problem.orEmpty()
        data == null -> "Загрузка итогов…"
        !data.available -> data.problem ?: "Нет модели для сравнения"
        else -> buildString {
            append("Голосов ${data.votes} · Кандидат ${data.candidateWins} — ${data.activeWins} Активная")
            data.candidateWinRate?.let { append(" · ${(it * 100).roundToInt()}%") }
            append(" · Ничьих ${data.draws} · Расхождений ${data.reversals}")
        }
    }
    Surface(shape = MaterialTheme.shapes.small, color = MaterialTheme.colorScheme.secondaryContainer) {
        Text(
            message, style = MaterialTheme.typography.labelMedium,
            modifier = Modifier.fillMaxWidth().horizontalScroll(rememberScrollState()).padding(8.dp),
        )
    }
}

@Composable
private fun BattleCard(
    session: BattleSession,
    gestureKey: String,
    image: BattleImage?,
    label: String,
    modifier: Modifier,
    enabled: Boolean,
    onVote: () -> Unit,
    onInspect: () -> Unit,
) {
    // A rating acknowledgement can recompose this card during a tap.
    val latestVote by rememberUpdatedState(onVote)
    val tap = remember(gestureKey) { { latestVote() } }
    Surface(modifier = modifier, shape = MaterialTheme.shapes.medium, color = MaterialTheme.colorScheme.surfaceContainer) {
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            when {
                image == null -> CircularProgressIndicator(Modifier.size(24.dp), strokeWidth = 2.dp)
                image.path.isEmpty() -> Icon(Icons.Rounded.BrokenImage, "Не удалось загрузить изображение $label")
                else -> ZoomableRemoteImage(
                    appState = session.app,
                    path = image.path,
                    gestureKey = gestureKey,
                    maxPixelSize = image.size,
                    placeholderMemoryCacheKey = image.placeholderKey,
                    instant = true,
                    contentDescription = "Изображение $label",
                    modifier = Modifier.fillMaxSize().semantics {
                        role = Role.Button
                        if (enabled) onClick("Выбрать $label") {
                            onVote()
                            true
                        }
                    },
                    onSingleTap = tap,
                )
            }
            FilledTonalIconButton(
                onClick = onInspect,
                modifier = Modifier.align(Alignment.TopEnd).padding(2.dp),
            ) {
                Icon(Icons.Rounded.Info, "Сведения об изображении $label")
            }
        }
    }
}
