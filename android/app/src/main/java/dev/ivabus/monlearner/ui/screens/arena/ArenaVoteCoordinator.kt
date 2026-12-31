package dev.ivabus.monlearner.ui.screens.arena

import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import dev.ivabus.monlearner.core.model.ArenaStatsDTO
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.Job
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.launch
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable

@Serializable
internal data class ArenaVoteRequest(
    @SerialName("match_id") val matchId: String,
    @SerialName("left_md5") val leftMd5: String,
    @SerialName("right_md5") val rightMd5: String,
    @SerialName("outcome") val winner: String,
    val mode: String,
    @SerialName("rating_mode") val ratingMode: String,
    @SerialName("pair_id") val pairId: String,
    val reason: String?,
    val sfw: Boolean,
)

@Serializable
internal data class ArenaVoteResponse(
    @SerialName("state") val stats: ArenaStatsDTO,
    val left: RatingChange,
    val right: RatingChange,
    val match: Match? = null,
    @SerialName("undone_match_id") val undoneMatchId: String? = null,
    @SerialName("pool_added") val poolAdded: Int = 0,
    @SerialName("train_import_tagged") val tagged: List<String> = emptyList(),
    @SerialName("train_import_warning") val warning: String? = null,
) {
    @Serializable
    data class Match(
        @SerialName("match_id") val matchId: String,
        val outcome: String,
        val undone: Boolean,
    )

    @Serializable
    data class RatingChange(
        val md5: String,
        @SerialName("elo_after") val eloAfter: Double,
        @SerialName("score_after") val scoreAfter: Double,
        @SerialName("delta_elo") val deltaElo: Double,
        @SerialName("delta_score") val deltaScore: Double,
        val matches: Int,
    )
}

@Serializable
internal data class ArenaUndoRequest(
    @SerialName("expected_match_id") val expectedMatchId: String,
    @SerialName("rating_mode") val ratingMode: String,
)

@Serializable
internal data class ArenaRecomputeRequest(@SerialName("rating_mode") val ratingMode: String)

@Serializable
internal data class ArenaRecomputeResponse(@SerialName("state") val stats: ArenaStatsDTO)

/** Confined to the UI dispatcher. A failed head keeps its match ID and blocks subsequent votes. */
internal class ArenaVoteCoordinator(
    private val scope: CoroutineScope,
    private val submit: suspend (MonLearnerApiClient, ArenaVoteRequest) -> ArenaVoteResponse =
        { client, request -> client.post("/api/arena/vote", request) },
) {
    private class Pending(
        val client: MonLearnerApiClient,
        val request: ArenaVoteRequest,
        val currentClientProvider: () -> MonLearnerApiClient,
        val expectedNonce: Int,
        val currentNonceProvider: () -> Int,
        val onSuccess: (ArenaVoteResponse) -> Unit,
        val onFailure: (Exception) -> Unit,
    ) {
        fun isCurrent() = client === currentClientProvider()
    }

    private val queue = ArrayDeque<Pending>()
    private var worker: Job? = null
    private var generation = 0
    var inFlightCount by mutableIntStateOf(0)
        private set
    var pendingError by mutableStateOf<String?>(null)
        private set
    val hasPendingVotes get() = inFlightCount > 0
    val reservedPairIds get() = queue.map { it.request.pairId }
    val lastPendingId get() = queue.lastOrNull()?.request?.matchId

    fun enqueue(
        client: MonLearnerApiClient,
        request: ArenaVoteRequest,
        expectedNonce: Int,
        currentNonceProvider: () -> Int,
        currentClientProvider: () -> MonLearnerApiClient,
        onSuccess: (ArenaVoteResponse) -> Unit,
        onFailure: (Exception) -> Unit,
    ) {
        if (queue.firstOrNull()?.isCurrent() == false) reset()
        if (client !== currentClientProvider()) return
        queue.addLast(Pending(client, request, currentClientProvider, expectedNonce, currentNonceProvider, onSuccess, onFailure))
        inFlightCount = queue.size
        start()
    }

    private fun start() {
        if (worker != null || pendingError != null || queue.isEmpty()) return
        val job = scope.launch(start = CoroutineStart.LAZY) {
            try {
                while (queue.isNotEmpty()) {
                    ensureActive()
                    val head = queue.first()
                    if (!head.isCurrent()) return@launch reset()
                    val request = head.request
                    val result = try {
                        val response = submit(head.client, request)
                        ensureActive()
                        if (!head.isCurrent()) return@launch reset()
                        check(
                            response.match != null && response.match.matchId == request.matchId &&
                                response.match.outcome == request.winner &&
                                response.left.md5 == request.leftMd5 && response.right.md5 == request.rightMd5,
                        ) { "Сервер не подтвердил запись боя." }
                        response
                    } catch (e: CancellationException) {
                        throw e
                    } catch (e: Exception) {
                        ensureActive()
                        if (!head.isCurrent()) return@launch reset()
                        pendingError = e.message ?: "Не удалось записать бой."
                        head.onFailure(e)
                        return@launch
                    }
                    queue.removeFirst()
                    inFlightCount = queue.size
                    // SFW invalidates previews and history, but the vote belongs to this server.
                    if (head.expectedNonce == head.currentNonceProvider()) head.onSuccess(result)
                }
            } finally {
                if (worker === coroutineContext[Job]) worker = null
            }
        }
        worker = job
        job.start()
    }

    fun retry() {
        pendingError = null
        start()
    }

    fun skipFailed() {
        if (pendingError == null) return
        queue.removeFirst()
        inFlightCount = queue.size
        retry()
    }

    /** False aborts a dependent mutation if the session changed or a vote needs attention. */
    suspend fun awaitIdle(): Boolean {
        val initial = generation
        while (generation == initial) {
            val active = worker ?: return !hasPendingVotes
            active.join()
        }
        return false
    }

    fun reset() {
        generation++
        worker?.cancel()
        worker = null
        queue.clear()
        inFlightCount = 0
        pendingError = null
    }
}
