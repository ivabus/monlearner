package dev.ivabus.monlearner.core.model

import kotlinx.serialization.KSerializer
import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.descriptors.PrimitiveKind
import kotlinx.serialization.descriptors.PrimitiveSerialDescriptor
import kotlinx.serialization.descriptors.SerialDescriptor
import kotlinx.serialization.encoding.Decoder
import kotlinx.serialization.encoding.Encoder
import kotlinx.serialization.json.JsonDecoder
import kotlinx.serialization.json.JsonPrimitive
import java.util.UUID
import kotlin.math.abs
import kotlin.random.Random

/**
 * Decodes either a JSON string or a JSON number into a Kotlin [String].
 * Matches Swift ArenaItemDTO decoding for `image_id`.
 */
object StringOrNumberSerializer : KSerializer<String> {
    override val descriptor: SerialDescriptor =
        PrimitiveSerialDescriptor("StringOrNumber", PrimitiveKind.STRING)

    override fun deserialize(decoder: Decoder): String {
        val jsonDecoder = decoder as? JsonDecoder ?: return decoder.decodeString()
        val element = jsonDecoder.decodeJsonElement()
        return when (element) {
            is JsonPrimitive -> if (element.isString) element.content else element.content
            else -> ""
        }
    }

    override fun serialize(encoder: Encoder, value: String) {
        encoder.encodeString(value)
    }
}

@Serializable
data class Axes(
    val x: String = "X",
    val y: String = "Y",
) {
    val styleAxisTitle: String
        get() {
            val name = x.trim()
            if (name.equals("import", ignoreCase = true)) return "Import"
            val lower = name.lowercase()
            return "X · " + if (lower in setOf("", "x", "style", "стиль")) "Стиль" else name
        }

    val qualityAxisTitle: String
        get() {
            val name = y.trim()
            if (name.equals("rank", ignoreCase = true)) return "Rank"
            val lower = name.lowercase()
            return "Y · " + if (lower in setOf("", "y", "quality", "качество")) "Качество" else name
        }
}

@Serializable
data class ActiveCheckpoint(
    val revision: String = "",
    @SerialName("trained_at") val trainedAt: String? = null,
    @SerialName("activated_at") val activatedAt: String? = null,
)

@Serializable
data class ActiveImport(
    val axes: Axes? = null,
    @SerialName("has_xy") val hasXyRaw: Boolean? = null,
    @SerialName("has_rank") val hasRankRaw: Boolean? = null,
    val mode: String? = null,
    val revision: String = "",
    @SerialName("trained_at") val trainedAt: String? = null,
    @SerialName("activated_at") val activatedAt: String? = null,
    val architecture: String? = null,
) {
    val hasXY: Boolean get() = hasXyRaw ?: (axes != null)
    val hasRank: Boolean get() = hasRankRaw ?: (architecture == "two-head-import-regressor-v1")
}

@Serializable
data class ModelConfig(
    val axes: Axes? = null,
    @SerialName("has_xy") val hasXyRaw: Boolean? = null,
    @SerialName("has_rank") val hasRankRaw: Boolean? = null,
    @SerialName("text_search_enabled") val textSearchEnabledRaw: Boolean? = null,
    @SerialName("similarity_enabled") val similarityEnabledRaw: Boolean? = null,
    val monbooru: Boolean = false,
    val sfw: Boolean? = null,
    @SerialName("sfw_version") val sfwVersion: Int? = null,
    @SerialName("sfw_epoch") val sfwEpoch: String? = null,
    val query: String = "",
    @SerialName("image_size") val imageSize: Int? = null,
    @SerialName("encoder_name") val encoderName: String? = null,
    @SerialName("model_revision") val modelRevision: String? = null,
    @SerialName("active_import") val activeImport: ActiveImport? = null,
    @SerialName("active_xy") val activeXy: ActiveCheckpoint? = null,
) {
    val hasXY: Boolean get() = hasXyRaw ?: (axes != null)
    val hasRank: Boolean get() = hasRankRaw ?: (activeImport?.hasRank == true)
    val textSearchEnabled: Boolean get() = textSearchEnabledRaw ?: true
    val similarityEnabled: Boolean get() = similarityEnabledRaw ?: true
}

@Serializable
data class SfwConfig(
    val sfw: Boolean,
    val version: Int? = null,
    val epoch: String? = null,
)

@Serializable
data class ReloadResult(
    val models: Map<String, String> = emptyMap(),
    @SerialName("model_revision") val modelRevision: String? = null,
    @SerialName("import_revision") val importRevision: String? = null,
)

@Serializable
data class DeployModelsResult(
    val ok: Boolean = false,
    val promoted: List<String>? = null,
    val unchanged: Boolean? = null,
    val warning: String? = null,
    val message: String? = null,
)

// MARK: - Arena Core DTOs

@Serializable
data class ArenaItemDTO(
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val imageId: String = "",
    val md5: String,
    val gallery: String = "default",
    val rating: String = "unknown",
    val source: String = "import_dataset",
    val label: Int? = null,
    @SerialName("preview_url") val previewUrl: String = "",
    @SerialName("original_url") val originalUrl: String = "",
    val page: String? = null,
    @SerialName("init_elo") val initElo: Double = 1500.0,
    val elo: Double = 1500.0,
    val score: Double = 0.0,
    @SerialName("model_score") val modelScore: Double? = null,
    val matches: Int = 0,
    val wins: Int = 0,
    val losses: Int = 0,
    val draws: Int = 0,
    val rank: Int? = null,
    @SerialName("variant_count") val variantCount: Int? = null,
    @SerialName("variant_group_id") val variantGroupId: String? = null,
)

@Serializable
data class ArenaLastMatchDTO(
    @SerialName("match_id") val matchId: String = "",
    val outcome: String? = null,
    @SerialName("left_md5") val leftMd5: String? = null,
    @SerialName("right_md5") val rightMd5: String? = null,
)

@Serializable
data class ArenaStatsDTO(
    val sfw: Boolean? = null,
    @SerialName("items_count") val itemsCount: Int = 0,
    @SerialName("active_matches") val activeMatches: Int = 0,
    @SerialName("compared_items") val comparedItems: Int = 0,
    @SerialName("spring_linked_items") val springLinkedItems: Int? = null,
    @SerialName("rating_mode") val ratingMode: String = "elo",
    @SerialName("can_undo") val canUndo: Boolean = false,
    @SerialName("last_match") val lastMatch: ArenaLastMatchDTO? = null,
    @SerialName("today_matches") val todayMatches: Int = 0,
    @SerialName("daily_goal") val dailyGoal: Int = 50,
)

@Serializable
data class ArenaPairDTO(
    @SerialName("pair_id") val pairId: String,
    val mode: String = "mixed",
    val left: ArenaItemDTO,
    val right: ArenaItemDTO,
    @SerialName("focus_md5") val focusMd5: String? = null,
    val reason: String? = null,
    val artist: String? = null,
    @SerialName("cold_similarity") val coldSimilarity: Double? = null,
) {
    fun placementItems(): Pair<ArenaItemDTO, ArenaItemDTO>? {
        if (left.md5 == right.md5) return null
        return when (focusMd5) {
            left.md5 -> left to right
            right.md5 -> right to left
            else -> null
        }
    }
}

@Serializable
data class ArenaPairsResponseDTO(
    val pairs: List<ArenaPairDTO> = emptyList(),
)

@Serializable
data class ChallengerSummaryDTO(
    val available: Boolean = false,
    val problem: String? = null,
    @SerialName("active_revision") val activeRevision: String? = null,
    @SerialName("candidate_revision") val candidateRevision: String? = null,
    val reversals: Int = 0,
    val votes: Int = 0,
    @SerialName("candidate_wins") val candidateWins: Int = 0,
    @SerialName("active_wins") val activeWins: Int = 0,
    val draws: Int = 0,
    @SerialName("candidate_win_rate") val candidateWinRate: Double? = null,
)

enum class ArenaSide { LEFT, RIGHT }

class ArenaPlacementSeries(
    focus: ArenaItemDTO,
    initialTargetElo: Double? = null,
) {
    companion object {
        const val STEPS = 4
    }

    val focusMd5: String = focus.md5
    var step: Int = 1
        private set
    var targetElo: Double = initialTargetElo ?: focus.elo
        private set
    private var stepSize: Double = 180.0
    private val usedOpponents = mutableSetOf<String>()

    fun recordVote(winnerMd5: String?) {
        if (step >= STEPS) return
        if (winnerMd5 != null) {
            targetElo += if (winnerMd5 == focusMd5) stepSize else -stepSize
        }
        stepSize /= 2.0
        step += 1
    }

    fun takeNext(queue: MutableList<ArenaPairDTO>): ArenaPairDTO? {
        var bestIndex = -1
        var bestAnchor: ArenaItemDTO? = null
        var bestDistance = Double.POSITIVE_INFINITY
        queue.forEachIndexed { index, pair ->
            if (pair.focusMd5 != focusMd5) return@forEachIndexed
            val anchor = pair.placementItems()?.second ?: return@forEachIndexed
            if (anchor.md5 in usedOpponents) return@forEachIndexed
            val distance = abs(anchor.elo - targetElo)
            if (distance < bestDistance) {
                bestIndex = index
                bestAnchor = anchor
                bestDistance = distance
            }
        }
        val anchor = bestAnchor ?: return null
        usedOpponents.add(anchor.md5)
        return queue.removeAt(bestIndex)
    }
}

class ArenaGauntletSeries {
    companion object {
        const val MAX_STREAK = 5
    }

    var champion: ArenaItemDTO? = null
        private set
    var streak: Int = 0
        private set
    var side: ArenaSide? = null
        private set
    private val faced = mutableSetOf<String>()

    fun recordWin(pair: ArenaPairDTO, winSide: ArenaSide) {
        val winner = if (winSide == ArenaSide.LEFT) pair.left else pair.right
        if (champion?.md5 != winner.md5) {
            faced.clear()
            streak = 0
        }
        champion = winner
        side = winSide
        streak += 1
        faced.add(if (winSide == ArenaSide.LEFT) pair.right.md5 else pair.left.md5)
    }

    fun takeNext(
        queue: MutableList<ArenaPairDTO>,
        excludingCooldown: Set<String>,
        requireChampion: Boolean = false,
    ): ArenaPairDTO? {
        val champ = champion ?: return null
        val champSide = side ?: return null
        if (streak >= MAX_STREAK) return null
        while (queue.isNotEmpty()) {
            val pair = queue.removeAt(0)
            if (requireChampion && pair.left.md5 != champ.md5 && pair.right.md5 != champ.md5) continue
            for (item in listOf(pair.left, pair.right)) {
                if (item.md5 == champ.md5 || item.md5 in faced) continue
                val id = listOf(champ.md5, item.md5).sorted().joinToString(":")
                if (id in excludingCooldown) continue
                return ArenaPairDTO(
                    pairId = id,
                    mode = "gauntlet",
                    left = if (champSide == ArenaSide.LEFT) champ else item,
                    right = if (champSide == ArenaSide.RIGHT) champ else item,
                    reason = "gauntlet",
                )
            }
        }
        return null
    }
}

// MARK: - Explain / Neighbors DTO

@Serializable
data class ExplainTagDTO(
    val category: String = "general",
    val name: String = "",
) {
    val id: String get() = "$category:$name"
}

@Serializable
data class ExplainArenaDTO(
    val elo: Double = 1500.0,
    val score: Double = 0.0,
    val matches: Int = 0,
    val wins: Int = 0,
    val losses: Int = 0,
    val draws: Int = 0,
)

@Serializable
data class ExplainNeighborDTO(
    val md5: String,
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val imageId: String? = null,
    val gallery: String? = null,
    val sha256: String? = null,
    val rating: String? = null,
    val similarity: Double = 0.0,
    val label: Int? = null,
    val x: Double? = null,
    val y: Double? = null,
    @SerialName("import_score") val importScore: Double? = null,
    val rank: Double? = null,
    @SerialName("rank_std") val rankStd: Double? = null,
    @SerialName("preview_url") val previewUrl: String? = null,
    val page: String? = null,
)

@Serializable
data class ArtistStatDTO(
    val artist: String = "",
    val imported: Int = 0,
    val rejected: Int = 0,
    val rate: Double = 0.0,
)

@Serializable
data class ExplainResultDTO(
    val md5: String = "",
    val available: Boolean = false,
    val problem: String? = null,
    @Serializable(with = StringOrNumberSerializer::class)
    @SerialName("image_id") val imageId: String? = null,
    val gallery: String? = null,
    val rating: String? = null,
    val width: Int? = null,
    val height: Int? = null,
    @SerialName("file_size") val fileSize: Int? = null,
    val label: Int? = null,
    val page: String? = null,
    val threshold: Double? = null,
    val axes: Axes? = null,
    @SerialName("has_xy") val hasXyRaw: Boolean? = null,
    val tags: List<ExplainTagDTO>? = null,
    val arena: ExplainArenaDTO? = null,
    @SerialName("import_score") val importScore: Double? = null,
    @SerialName("import_std") val importStd: Double? = null,
    val recommendation: String? = null,
    @SerialName("uncertainty_band") val uncertaintyBand: List<Double>? = null,
    val rank: Double? = null,
    @SerialName("rank_std") val rankStd: Double? = null,
    val x: Double? = null,
    val y: Double? = null,
    val neighbors: List<ExplainNeighborDTO> = emptyList(),
    @SerialName("default_neighbors") val defaultNeighbors: List<ExplainNeighborDTO>? = null,
    @SerialName("rejected_neighbors") val rejectedNeighbors: List<ExplainNeighborDTO>? = null,
    @SerialName("similarity_disabled") val similarityDisabled: Boolean? = null,
    @SerialName("artist_stats") val artistStats: List<ArtistStatDTO>? = null,
) {
    val hasXY: Boolean get() = hasXyRaw ?: (axes != null)
}

object ViewerSeed {
    fun generate(): String = Random.nextLong(1L, Long.MAX_VALUE).toString()

    fun isValid(value: String): Boolean =
        value.isNotEmpty() && value.all { it in '0'..'9' } && (value.toLongOrNull() ?: 0L) > 0L
}

// MARK: - Inspector Item Selection

data class InspectedImage(
    val md5: String,
    val imageId: String,
    val gallery: String = "default",
    val previewUrl: String,
    val originalUrl: String? = null,
    val pageUrl: String? = null,
    val rating: String? = null,
    val elo: Double? = null,
    val score: Double? = null,
    val modelScore: Double? = null,
    val modelRank: Double? = null,
    val matches: Int? = null,
    val label: Int? = null,
    val sfwVerified: Boolean = false,
    val hideScores: Boolean = false,
) {
    data class Identity(val md5: String, val gallery: String, val imageId: String)

    val identity: Identity get() = Identity(md5 = md5, gallery = gallery, imageId = imageId)

    companion object {
        fun fromArena(item: ArenaItemDTO, hideScores: Boolean = false): InspectedImage =
            InspectedImage(
                md5 = item.md5,
                imageId = item.imageId,
                gallery = item.gallery,
                previewUrl = item.previewUrl,
                originalUrl = item.originalUrl.ifBlank { null },
                pageUrl = item.page,
                rating = item.rating,
                elo = if (hideScores) null else item.elo,
                score = if (hideScores) null else item.score,
                modelRank = if (hideScores) null else item.modelScore,
                matches = if (hideScores) null else item.matches,
                label = if (hideScores) null else item.label,
                sfwVerified = item.rating == "general",
                hideScores = hideScores,
            )
    }
}

// MARK: - System & Coverage Dashboard (/api/dashboard)

@Serializable
data class DashboardAlertDTO(
    val level: String = "info",
    val title: String = "",
    val detail: String = "",
    @SerialName("action_label") val actionLabel: String? = null,
    @SerialName("action_href") val actionHref: String? = null,
    @SerialName("action_section") val actionSection: String? = null,
) {
    val id: String get() = "$level|$title"
}

@Serializable
data class DashboardDTO(
    @SerialName("generated_at") val generatedAt: String = "",
    val sfw: Boolean = false,
    val axes: Axes? = null,
    @SerialName("has_xy") val hasXyRaw: Boolean? = null,
    @SerialName("has_rank") val hasRankRaw: Boolean? = null,
    val alerts: List<DashboardAlertDTO> = emptyList(),
    val arena: ArenaOverview = ArenaOverview(),
    val annotations: AnnotationsOverview? = null,
    val review: ReviewOverview = ReviewOverview(),
    val models: ModelsOverview = ModelsOverview(),
    @SerialName("activity_14d") val activity14d: List<ActivityDay> = emptyList(),
    val services: ServicesOverview = ServicesOverview(),
) {
    val hasXY: Boolean get() = hasXyRaw ?: (axes != null)
    val hasRank: Boolean get() = hasRankRaw ?: models.hasRank

    @Serializable
    data class MatchDepthBucket(
        val bucket: String = "",
        val count: Int = 0,
    )

    @Serializable
    data class ArenaGraph(
        val components: Int = 0,
        @SerialName("giant_size") val giantSize: Int = 0,
        @SerialName("giant_pct") val giantPct: Double = 0.0,
        @SerialName("isolated_pairs") val isolatedPairs: Int = 0,
        val cycles: Int = 0,
        @SerialName("chains_with_cycles") val chainsWithCycles: Int = 0,
    )

    @Serializable
    data class ArenaVariants(
        @SerialName("confirmed_groups") val confirmedGroups: Int = 0,
        @SerialName("grouped_items") val groupedItems: Int = 0,
        @SerialName("pending_candidates") val pendingCandidates: Int = 0,
        val dismissed: Int = 0,
    )

    @Serializable
    data class RatingCoverage(
        val rating: String = "",
        val total: Int = 0,
        val compared: Int = 0,
        val pct: Double = 0.0,
        @SerialName("avg_elo") val avgElo: Double? = null,
        @SerialName("avg_score") val avgScore: Double? = null,
    )

    @Serializable
    data class SourceCoverage(
        val source: String = "",
        val total: Int = 0,
        val compared: Int = 0,
    )

    @Serializable
    data class LabelCounts(
        @SerialName("import") val imported: Int = 0,
        @SerialName("no_import") val noImport: Int = 0,
        val unlabelled: Int = 0,
    )

    @Serializable
    data class ArenaOverview(
        val pool: Int = 0,
        val compared: Int = 0,
        @SerialName("compared_pct") val comparedPct: Double = 0.0,
        @SerialName("spring_linked") val springLinked: Int = 0,
        @SerialName("effective_covered") val effectiveCovered: Int = 0,
        @SerialName("effective_pct") val effectivePct: Double = 0.0,
        val unplayed: Int = 0,
        @SerialName("active_matches") val activeMatches: Int = 0,
        val draws: Int = 0,
        @SerialName("today_matches") val todayMatches: Int = 0,
        @SerialName("daily_goal") val dailyGoal: Int = 50,
        @SerialName("rating_mode") val ratingMode: String = "elo",
        @SerialName("pending_bt_matches") val pendingBtMatches: Int = 0,
        @SerialName("elo_median") val eloMedian: Double? = null,
        @SerialName("elo_std") val eloStd: Double? = null,
        @SerialName("elo_max") val eloMax: Double? = null,
        @SerialName("match_depth") val matchDepth: List<MatchDepthBucket> = emptyList(),
        val graph: ArenaGraph = ArenaGraph(),
        val variants: ArenaVariants = ArenaVariants(),
        @SerialName("by_rating") val byRating: List<RatingCoverage> = emptyList(),
        @SerialName("by_source") val bySource: List<SourceCoverage> = emptyList(),
        @SerialName("by_label") val byLabel: LabelCounts = LabelCounts(),
    )

    @Serializable
    data class Quadrants(
        val pp: Int = 0,
        val pn: Int = 0,
        val np: Int = 0,
        val nn: Int = 0,
    )

    @Serializable
    data class AuditSummary(
        val sampled: Int = 0,
        val reviewed: Int = 0,
        @SerialName("mae_x") val maeX: Double? = null,
        @SerialName("mae_y") val maeY: Double? = null,
        @SerialName("drift_x") val driftX: Double? = null,
        @SerialName("drift_y") val driftY: Double? = null,
    )

    @Serializable
    data class AnnotationsOverview(
        val total: Int = 0,
        @SerialName("with_phash") val withPhash: Int = 0,
        @SerialName("phash_pct") val phashPct: Double = 0.0,
        @SerialName("mean_x") val meanX: Double? = null,
        @SerialName("mean_y") val meanY: Double? = null,
        val quadrants: Quadrants = Quadrants(),
        val audit: AuditSummary = AuditSummary(),
    )

    @Serializable
    data class ReviewOverview(
        @SerialName("pending_ops") val pendingOps: Int = 0,
        @SerialName("failed_ops") val failedOps: Int = 0,
        @SerialName("saved_total") val savedTotal: Int = 0,
        @SerialName("saved_24h") val saved24h: Int = 0,
        @SerialName("accepted_total") val acceptedTotal: Int = 0,
        @SerialName("rejected_total") val rejectedTotal: Int = 0,
    )

    @Serializable
    data class ImportModelOverview(
        val axes: Axes? = null,
        @SerialName("has_xy") val hasXyRaw: Boolean? = null,
        @SerialName("has_rank") val hasRankRaw: Boolean? = null,
        val loaded: Boolean = false,
        val mode: String? = null,
        val architecture: String? = null,
        val revision: String? = null,
        @SerialName("trained_at") val trainedAt: String? = null,
        @SerialName("activated_at") val activatedAt: String? = null,
        val threshold: Double? = null,
        val uncertainty: List<Double>? = null,
        @SerialName("candidate_ready") val candidateReady: Boolean = false,
        @SerialName("validation_auc") val validationAuc: Double? = null,
        @SerialName("validation_bal_acc") val validationBalAcc: Double? = null,
        @SerialName("validation_spearman") val validationSpearman: Double? = null,
        @SerialName("validation_mae") val validationMae: Double? = null,
        @SerialName("validation_auto_prec") val validationAutoPrec: Double? = null,
        @SerialName("validation_p50") val validationP50: Double? = null,
        @SerialName("train_pairwise_acc") val trainPairwiseAcc: Double? = null,
        @SerialName("train_spearman") val trainSpearman: Double? = null,
        @SerialName("train_auc") val trainAuc: Double? = null,
    ) {
        val hasXY: Boolean get() = hasXyRaw ?: (axes != null)
        val hasRank: Boolean get() = hasRankRaw ?: (loaded && architecture == "two-head-import-regressor-v1")
    }

    @Serializable
    data class XYModelOverview(
        val loaded: Boolean = false,
        @SerialName("encoder_name") val encoderName: String? = null,
        @SerialName("image_size") val imageSize: Int? = null,
        val revision: String? = null,
        @SerialName("trained_at") val trainedAt: String? = null,
        @SerialName("activated_at") val activatedAt: String? = null,
        @SerialName("candidate_ready") val candidateReady: Boolean = false,
        @SerialName("oof_mae_x") val oofMaeX: Double? = null,
        @SerialName("oof_mae_y") val oofMaeY: Double? = null,
        @SerialName("train_mae_x") val trainMaeX: Double? = null,
        @SerialName("train_mae_y") val trainMaeY: Double? = null,
    )

    @Serializable
    data class ModelsOverview(
        val axes: Axes? = null,
        @SerialName("has_xy") val hasXyRaw: Boolean? = null,
        @SerialName("has_rank") val hasRankRaw: Boolean? = null,
        @SerialName("import_model") val importModel: ImportModelOverview = ImportModelOverview(),
        @SerialName("xy_model") val xyModel: XYModelOverview? = null,
    ) {
        val hasXY: Boolean get() = hasXyRaw ?: (axes != null)
        val hasRank: Boolean get() = hasRankRaw ?: importModel.hasRank
    }

    @Serializable
    data class ActivityDay(
        val date: String = "",
        @SerialName("arena_matches") val arenaMatches: Int = 0,
        val ratings: Int? = null,
        @SerialName("review_decisions") val reviewDecisions: Int = 0,
    )

    @Serializable
    data class GalleryCount(
        val name: String = "",
        val total: Int? = null,
    )

    @Serializable
    data class MonbooruService(
        val configured: Boolean = false,
        val reachable: Boolean = false,
        val url: String = "",
        val galleries: List<GalleryCount> = emptyList(),
    )

    @Serializable
    data class WorkerService(
        @SerialName("interactive_queued") val interactiveQueued: Int = 0,
        @SerialName("background_queued") val backgroundQueued: Int = 0,
        val device: String = "",
    )

    @Serializable
    data class ScorerService(
        val configured: Boolean = false,
    )

    @Serializable
    data class MonEmbedDBService(
        val mode: String = "",
        val target: String? = null,
    )

    @Serializable
    data class ServicesOverview(
        val monbooru: MonbooruService = MonbooruService(),
        val worker: WorkerService = WorkerService(),
        val scorer: ScorerService = ScorerService(),
        val monembeddb: MonEmbedDBService = MonEmbedDBService(),
    )
}

// MARK: - App Navigation & State Models

sealed interface ServerStatus {
    data object Disconnected : ServerStatus
    data object Starting : ServerStatus
    data object Connected : ServerStatus
    data class AuthorizationFailed(val status: Int) : ServerStatus
    data class Failed(val message: String) : ServerStatus
}

enum class AppWorkspace(
    val rawValue: String,
    val title: String,
    val isPrimary: Boolean,
) {
    DASHBOARD("dashboard", "Обзор", true),
    ARENA("arena", "Арена", true),
    INBOX("inbox", "Лента", true),
    COLLECTION("collection", "Коллекция", false),
    AUDIT("audit", "Аудит", false),
    MODELS("models", "Модели", false),
    ;

    fun sections(hasXY: Boolean): List<AppSection> = when (this) {
        DASHBOARD -> listOf(AppSection.DASHBOARD)
        ARENA -> listOf(AppSection.ARENA)
        INBOX -> listOf(AppSection.IMPORT_REVIEW, AppSection.URL_FEED)
        COLLECTION -> if (hasXY) listOf(AppSection.VIEWER, AppSection.MAP, AppSection.AXIS_VIEW)
            else listOf(AppSection.VIEWER, AppSection.MAP)
        AUDIT -> if (hasXY) listOf(
            AppSection.SIMILAR,
            AppSection.IMPORT_OUTLIERS,
            AppSection.OUTLIERS,
            AppSection.ANNOTATION,
        ) else listOf(AppSection.SIMILAR, AppSection.IMPORT_OUTLIERS)
        MODELS -> listOf(AppSection.INFERENCE, AppSection.TRAINING)
    }

    val defaultSection: AppSection get() = sections(hasXY = false).first()

    companion object {
        val primaryWorkspaces: List<AppWorkspace> = entries.filter { it.isPrimary }
        val exploreWorkspaces: List<AppWorkspace> = entries.filter { !it.isPrimary }
        fun fromRaw(raw: String?): AppWorkspace? = entries.firstOrNull { it.rawValue == raw }
    }
}

enum class AppSection(
    val rawValue: String,
    val workspace: AppWorkspace,
    val title: String,
    val subTabTitle: String = title,
) {
    DASHBOARD("dashboard", AppWorkspace.DASHBOARD, "Обзор"),
    ARENA("arena", AppWorkspace.ARENA, "Арена"),
    IMPORT_REVIEW("import-review", AppWorkspace.INBOX, "Входящие"),
    URL_FEED("url-feed", AppWorkspace.INBOX, "По URL"),
    VIEWER("viewer", AppWorkspace.COLLECTION, "Просмотр"),
    MAP("map", AppWorkspace.COLLECTION, "Карта"),
    AXIS_VIEW("axis-view", AppWorkspace.COLLECTION, "Оси"),
    SIMILAR("similar", AppWorkspace.AUDIT, "Похожие"),
    IMPORT_OUTLIERS("import-outliers", AppWorkspace.AUDIT, "Выбросы"),
    OUTLIERS("outliers", AppWorkspace.AUDIT, "Выбросы X/Y", "X/Y"),
    ANNOTATION("annotation", AppWorkspace.AUDIT, "Разметка X/Y", "Разметка"),
    INFERENCE("inference", AppWorkspace.MODELS, "Инференс"),
    TRAINING("training", AppWorkspace.MODELS, "Обучение"),
    ;

    fun availableSection(hasXY: Boolean): AppSection {
        if (hasXY) return this
        return when (this) {
            AXIS_VIEW -> MAP
            OUTLIERS, ANNOTATION -> IMPORT_OUTLIERS
            else -> this
        }
    }

    companion object {
        fun fromRaw(raw: String?): AppSection? = entries.firstOrNull { it.rawValue == raw }
    }
}

enum class ArenaSubTab(val rawValue: String, val title: String) {
    BATTLE("battle", "Бой"),
    LEADERBOARD("leaderboard", "Рейтинг"),
    CHAINS("chains", "Цепи"),
    VARIANTS("variants", "Варианты"),
    ;

    companion object {
        fun fromRaw(raw: String?): ArenaSubTab? = entries.firstOrNull { it.rawValue == raw }
    }
}

enum class ThemeMode(val rawValue: String, val title: String) {
    SYSTEM("system", "Системная"),
    LIGHT("light", "Светлая"),
    DARK("dark", "Тёмная"),
    ;

    companion object {
        fun fromRaw(raw: String?): ThemeMode = entries.firstOrNull { it.rawValue == raw } ?: SYSTEM
    }
}

data class ToastMessage(
    val id: String = UUID.randomUUID().toString(),
    val text: String,
    val isError: Boolean = false,
)
