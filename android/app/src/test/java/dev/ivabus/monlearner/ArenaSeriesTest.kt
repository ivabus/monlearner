package dev.ivabus.monlearner

import dev.ivabus.monlearner.core.model.ArenaGauntletSeries
import dev.ivabus.monlearner.core.model.ArenaItemDTO
import dev.ivabus.monlearner.core.model.ArenaPairDTO
import dev.ivabus.monlearner.core.model.ArenaPlacementSeries
import dev.ivabus.monlearner.core.model.ArenaSide
import dev.ivabus.monlearner.core.model.ArenaStatsDTO
import dev.ivabus.monlearner.core.network.MonLearnerApiClient
import dev.ivabus.monlearner.core.network.MonLearnerJson
import dev.ivabus.monlearner.ui.screens.arena.ArenaRecomputeRequest
import dev.ivabus.monlearner.ui.screens.arena.ArenaUndoRequest
import dev.ivabus.monlearner.ui.screens.arena.ArenaVoteCoordinator
import dev.ivabus.monlearner.ui.screens.arena.ArenaVoteRequest
import dev.ivabus.monlearner.ui.screens.arena.ArenaVoteResponse
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.ExperimentalCoroutinesApi
import kotlinx.coroutines.async
import kotlinx.coroutines.awaitCancellation
import kotlinx.coroutines.test.runCurrent
import kotlinx.coroutines.test.runTest
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.HttpUrl.Companion.toHttpUrl
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

@OptIn(ExperimentalCoroutinesApi::class)
class ArenaSeriesTest {
    private fun item(id: String, elo: Double = 1500.0) = ArenaItemDTO(md5 = id, elo = elo)

    private fun pair(left: String, right: String) = ArenaPairDTO(
        pairId = listOf(left, right).sorted().joinToString(":"),
        mode = "gauntlet", left = item(left), right = item(right),
    )

    @Test
    fun placementMovesInHalvingStepsAndStopsAtFour() {
        val series = ArenaPlacementSeries(item("focus"))
        assertEquals(1, series.step)
        series.recordVote("focus")
        assertEquals(1680.0, series.targetElo, 0.0)
        series.recordVote("opponent")
        assertEquals(1590.0, series.targetElo, 0.0)
        series.recordVote("focus")
        assertEquals(1635.0, series.targetElo, 0.0)
        assertEquals(4, series.step)
        series.recordVote("opponent")
        assertEquals(4, series.step)
        assertEquals(1635.0, series.targetElo, 0.0)
    }

    @Test
    fun drawPreservesInitialTargetButHalvesNextAdjustment() {
        val series = ArenaPlacementSeries(item("focus"), initialTargetElo = 1250.0)
        series.recordVote(null)
        assertEquals(2, series.step)
        assertEquals(1250.0, series.targetElo, 0.0)
        series.recordVote("other")
        assertEquals(1160.0, series.targetElo, 0.0)
    }

    @Test
    fun placementFindsNearestUnusedOpponentOnEitherSideAndLeavesOtherBatches() {
        val focus = item("f")
        val series = ArenaPlacementSeries(focus)
        val first = ArenaPairDTO("a:f", "placement", item("a"), focus, focusMd5 = "f")
        val second = ArenaPairDTO("b:f", "placement", focus, item("b", 1670.0), focusMd5 = "f")
        val other = first.copy(focusMd5 = "a")
        val reversed = first.copy(left = focus, right = first.left)
        val queue = mutableListOf(other, second, first, reversed)
        assertEquals(first, series.takeNext(queue))
        series.recordVote("f")
        assertEquals(second, series.takeNext(queue))
        assertNull(series.takeNext(queue))
        assertEquals(listOf(other, reversed), queue)
    }

    @Test
    fun gauntletRotatesOpponentsAndKeepsWinnerOnSameSide() {
        val series = ArenaGauntletSeries()
        val queue = mutableListOf(pair("a", "b"), pair("c", "d"), pair("b", "c"), pair("d", "b"), pair("a", "d"))
        assertNull(series.takeNext(queue, emptySet(), requireChampion = true))
        series.recordWin(pair("a", "b"), ArenaSide.RIGHT)
        val next = requireNotNull(series.takeNext(queue, setOf("b:c"), requireChampion = true))
        assertEquals("b:d", next.pairId)
        assertEquals("b", next.right.md5)
        assertEquals("d", next.left.md5)
        series.recordWin(next, ArenaSide.LEFT)
        assertEquals("d", series.champion?.md5)
        assertEquals(ArenaSide.LEFT, series.side)
        assertEquals(1, series.streak)
        val third = requireNotNull(series.takeNext(queue, emptySet(), requireChampion = true))
        assertEquals("d", third.left.md5)
        assertEquals("a", third.right.md5)
        assertNull(series.takeNext(mutableListOf(pair("b", "d")), emptySet(), requireChampion = true))
    }

    @Test
    fun gauntletStopsOfferingChallengersAfterFiveWins() {
        val series = ArenaGauntletSeries()
        val queue = (1..6).map { pair("a", "b$it") }.toMutableList()
        repeat(5) {
            val next = if (it == 0) queue.removeAt(0) else requireNotNull(series.takeNext(queue, emptySet(), requireChampion = true))
            series.recordWin(next, ArenaSide.LEFT)
            assertEquals(it + 1, series.streak)
        }
        assertEquals(5, ArenaGauntletSeries.MAX_STREAK)
        assertNull(series.takeNext(queue, emptySet(), requireChampion = true))
        assertEquals(1, queue.size)
    }

    @Test
    fun gauntletCanRequireServerPairToContainChampion() {
        val series = ArenaGauntletSeries()
        series.recordWin(pair("a", "b"), ArenaSide.LEFT)
        val queue = mutableListOf(pair("c", "d"), pair("e", "a"))
        val next = series.takeNext(queue, emptySet(), requireChampion = true)
        assertEquals("a:e", next?.pairId)
        assertEquals("a", next?.left?.md5)
        assertNull(series.takeNext(mutableListOf(pair("c", "d")), emptySet(), requireChampion = true))
    }

    // The injected transport never opens a socket.
    private var activeClient = MonLearnerApiClient("http://localhost/".toHttpUrl())
    private var nonce = 1

    private fun request(id: String) = ArenaVoteRequest(
        matchId = id, leftMd5 = "a", rightMd5 = id, winner = "left", mode = "random",
        ratingMode = "bt-map", pairId = "a:$id", reason = null, sfw = false,
    )

    private fun response(id: String): ArenaVoteResponse {
        fun change(md5: String) = ArenaVoteResponse.RatingChange(md5, 1510.0, 0.1, 10.0, 0.1, 1)
        return ArenaVoteResponse(
            stats = ArenaStatsDTO(), left = change("a"), right = change(id),
            match = ArenaVoteResponse.Match(id, "left", false),
        )
    }

    private fun ArenaVoteCoordinator.send(id: String, events: MutableList<String>) {
        enqueue(
            activeClient, request(id), nonce, { nonce }, { activeClient },
            onSuccess = { events.add("ok:${it.match?.matchId}") },
            onFailure = { events.add("failed:$id") },
        )
    }

    @Test
    fun fifoIsSingleFlightAndUndoBarrierWaitsForEveryConfirmation() = runTest {
        val events = mutableListOf<String>()
        val gate = CompletableDeferred<Unit>()
        val votes = ArenaVoteCoordinator(this) { _, req ->
            events.add("post:${req.matchId}")
            if (req.matchId == "b") gate.await()
            response(req.matchId)
        }
        votes.send("b", events)
        votes.send("c", events)
        votes.send("d", events)
        val idle = async { votes.awaitIdle() }
        runCurrent()
        assertEquals(listOf("post:b"), events)
        assertEquals(3, votes.inFlightCount)
        assertTrue(votes.hasPendingVotes)
        assertFalse(idle.isCompleted)
        gate.complete(Unit)
        assertTrue(idle.await())
        assertEquals(listOf("post:b", "ok:b", "post:c", "ok:c", "post:d", "ok:d"), events)
        assertEquals(0, votes.inFlightCount)
        assertFalse(votes.hasPendingVotes)
    }

    @Test
    fun resetCancelsWorkerDropsFollowersAndDoesNotAffectNewSession() = runTest {
        val events = mutableListOf<String>()
        val votes = ArenaVoteCoordinator(this) { _, req ->
            if (req.matchId == "b") {
                try {
                    awaitCancellation()
                } finally {
                    events.add("cancel:b")
                }
            }
            response(req.matchId)
        }
        votes.send("b", events)
        votes.send("c", events)
        val idle = async { votes.awaitIdle() }
        runCurrent()
        votes.reset()
        assertFalse(votes.hasPendingVotes)
        votes.send("d", events)
        assertFalse(idle.await())
        assertTrue(votes.awaitIdle())
        assertEquals(listOf("cancel:b", "ok:d"), events)
        assertNull(votes.pendingError)
    }

    @Test
    fun sfwToggleDrainsEarlierVotesInOrderButUpdatesOnlyCurrentUi() = runTest {
        val events = mutableListOf<String>()
        val gate = CompletableDeferred<Unit>()
        val votes = ArenaVoteCoordinator(this) { _, req ->
            events.add("post:${req.matchId}")
            gate.await()
            response(req.matchId)
        }
        votes.send("b", events)
        votes.send("c", events)
        runCurrent()
        assertEquals(listOf("post:b"), events)
        nonce++
        votes.send("d", events)
        assertEquals(3, votes.inFlightCount)
        gate.complete(Unit)
        assertTrue(votes.awaitIdle())
        assertEquals(listOf("post:b", "post:c", "post:d", "ok:d"), events)
        assertFalse(votes.hasPendingVotes)
    }

    @Test
    fun clientChangeDropsFollowersAndSuppressesOldConfirmation() = runTest {
        val events = mutableListOf<String>()
        val votes = ArenaVoteCoordinator(this) { _, req ->
            events.add("post:${req.matchId}")
            if (req.matchId == "b") activeClient = MonLearnerApiClient("http://localhost:8888/".toHttpUrl())
            response(req.matchId)
        }
        votes.send("b", events)
        votes.send("c", events)
        runCurrent()
        assertEquals(listOf("post:b"), events)
        assertFalse(votes.hasPendingVotes)
        votes.send("d", events)
        assertTrue(votes.awaitIdle())
        assertEquals(listOf("post:b", "post:d", "ok:d"), events)
    }

    @Test
    fun failedVoteKeepsItsIdAndFollowersAcrossSfwRetry() = runTest {
        val events = mutableListOf<String>()
        var fail = true
        val votes = ArenaVoteCoordinator(this) { _, req ->
            events.add("post:${req.matchId}")
            if (fail) error("Ошибка сети")
            response(req.matchId)
        }
        votes.send("b", events)
        votes.send("c", events)
        assertFalse(votes.awaitIdle())
        nonce++
        fail = false
        votes.retry()
        assertTrue(votes.awaitIdle())
        assertEquals(listOf("post:b", "failed:b", "post:b", "post:c"), events)
    }

    @Test
    fun mismatchedConfirmationPausesQueueAndRetryUsesOriginalMatchId() = runTest {
        val events = mutableListOf<String>()
        var first = true
        val votes = ArenaVoteCoordinator(this) { _, req ->
            events.add("post:${req.matchId}")
            if (first) {
                first = false
                response("wrong")
            } else response(req.matchId)
        }
        votes.send("b", events)
        votes.send("c", events)
        assertFalse(votes.awaitIdle())
        assertEquals(listOf("post:b", "failed:b"), events)
        assertEquals(2, votes.inFlightCount)
        votes.retry()
        assertTrue(votes.awaitIdle())
        assertEquals(listOf("post:b", "failed:b", "post:b", "ok:b", "post:c", "ok:c"), events)
    }

    @Test
    fun skippingFailedHeadResumesOnlyRemainingVotes() = runTest {
        val events = mutableListOf<String>()
        val votes = ArenaVoteCoordinator(this) { _, req ->
            if (req.matchId == "b") error("Ошибка сети")
            response(req.matchId)
        }
        votes.send("b", events)
        votes.send("c", events)
        assertFalse(votes.awaitIdle())
        assertEquals("Ошибка сети", votes.pendingError)
        votes.skipFailed()
        assertTrue(votes.awaitIdle())
        assertEquals(listOf("failed:b", "ok:c"), events)
        assertNull(votes.pendingError)
    }

    @Test
    fun deserializesVoteAndUndoWithNestedStateAndRatings() {
        fun change(md5: String) =
            """{"md5":"$md5","elo_after":1500,"score_after":0,"delta_elo":1,"delta_score":0.1,"matches":2}"""
        val fields = """
            "state":{"active_matches":9,"last_match":{"match_id":"b"},"rating_mode":"bt-map"},
            "left":${change("a")}, "right":${change("b")}
        """.trimIndent()
        val vote = MonLearnerJson.decodeFromString(
            ArenaVoteResponse.serializer(),
            """{"match":{"match_id":"b","outcome":"draw","undone":false},$fields}""",
        )
        assertEquals("draw", vote.match?.outcome)
        assertEquals("b", vote.stats.lastMatch?.matchId)
        assertEquals(9, vote.stats.activeMatches)
        assertEquals(1500.0, vote.left.eloAfter, 0.0)
        val undo = MonLearnerJson.decodeFromString(
            ArenaVoteResponse.serializer(), """{"undone_match_id":"b",$fields}""",
        )
        assertNull(undo.match)
        assertEquals("b", undo.undoneMatchId)
    }

    @Test
    fun mutationPayloadsUseServerNamesAndStableMatchIds() {
        val json = MonLearnerJson
        val vote = json.parseToJsonElement(json.encodeToString(request("b"))).jsonObject
        assertEquals("left", vote.getValue("outcome").jsonPrimitive.content)
        assertEquals("b", vote.getValue("match_id").jsonPrimitive.content)
        assertEquals("bt-map", vote.getValue("rating_mode").jsonPrimitive.content)
        val undo = json.parseToJsonElement(json.encodeToString(ArenaUndoRequest("b", "bt-map"))).jsonObject
        assertEquals("b", undo.getValue("expected_match_id").jsonPrimitive.content)
        val recompute = json.parseToJsonElement(json.encodeToString(ArenaRecomputeRequest("bt-map"))).jsonObject
        assertEquals("bt-map", recompute.getValue("rating_mode").jsonPrimitive.content)
    }
}
