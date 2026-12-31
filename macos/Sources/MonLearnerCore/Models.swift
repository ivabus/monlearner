import Foundation

public struct Axes: Codable, Sendable, Equatable {
    public let x: String
    public let y: String

    public init(x: String = "X", y: String = "Y") {
        self.x = x
        self.y = y
    }
}

public struct ActiveCheckpoint: Codable, Sendable, Equatable {
    public let revision: String
    public let trained_at: String?
    public let activated_at: String?
}

public struct ActiveImport: Codable, Sendable, Equatable {
    public let axes: Axes?
    private let has_xy: Bool?
    private let has_rank: Bool?
    public var hasXY: Bool { has_xy ?? (axes != nil) }
    public var hasRank: Bool { has_rank ?? (architecture == "two-head-import-regressor-v1") }
    public let mode: String?
    public let revision: String
    public let trained_at: String?
    public let activated_at: String?
    public let architecture: String?
}

public struct ModelConfig: Codable, Sendable, Equatable {
    public let axes: Axes?
    private let has_xy: Bool?
    private let has_rank: Bool?
    private let text_search_enabled: Bool?
    private let similarity_enabled: Bool?
    // Older servers only sent the axis names. An explicit false takes precedence.
    public var hasXY: Bool { has_xy ?? (axes != nil) }
    public var hasRank: Bool { has_rank ?? (active_import?.hasRank == true) }
    public var textSearchEnabled: Bool { text_search_enabled ?? true }
    public var similarityEnabled: Bool { similarity_enabled ?? true }
    public let monbooru: Bool
    public let sfw: Bool?
    public let sfw_version: Int?
    public let sfw_epoch: String?
    public let query: String
    public let image_size: Int?
    public let encoder_name: String?
    public let model_revision: String?
    public let active_import: ActiveImport?
    public let active_xy: ActiveCheckpoint?
}

public struct SfwConfig: Codable, Sendable, Equatable {
    public let sfw: Bool
    public let version: Int?
    public let epoch: String?
}

public struct ReloadResult: Codable, Sendable, Equatable {
    public let models: [String: String]
    public let model_revision: String?
    public let import_revision: String?
}

public struct DeployModelsResult: Codable, Sendable, Equatable {
    public let ok: Bool
    public let promoted: [String]?
    public let unchanged: Bool?
    public let warning: String?
    public let message: String?
}

// MARK: - Arena Core DTOs

public struct ArenaItemDTO: Codable, Sendable, Identifiable, Equatable {
    public var id: String { md5 }
    public let image_id: String
    public let md5: String
    public let gallery: String
    public let rating: String
    public let source: String
    public let label: Int?
    public let preview_url: String
    public let original_url: String
    public let page: String?
    public let init_elo: Double
    public let elo: Double
    public let score: Double
    public let model_score: Double?
    public let matches: Int
    public let wins: Int
    public let losses: Int
    public let draws: Int
    public let rank: Int?
    public let variant_count: Int?
    public let variant_group_id: String?

    private enum CodingKeys: String, CodingKey {
        case image_id, md5, gallery, rating, source, label, preview_url, original_url, page
        case init_elo, elo, score, model_score, matches, wins, losses, draws, rank
        case variant_count, variant_group_id
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        if let s = try? c.decode(String.self, forKey: .image_id) {
            image_id = s
        } else if let n = try? c.decode(Int.self, forKey: .image_id) {
            image_id = String(n)
        } else {
            image_id = ""
        }
        md5 = try c.decode(String.self, forKey: .md5)
        gallery = try c.decodeIfPresent(String.self, forKey: .gallery) ?? "default"
        rating = try c.decodeIfPresent(String.self, forKey: .rating) ?? "unknown"
        source = try c.decodeIfPresent(String.self, forKey: .source) ?? "import_dataset"
        label = try c.decodeIfPresent(Int.self, forKey: .label)
        preview_url = try c.decodeIfPresent(String.self, forKey: .preview_url) ?? ""
        original_url = try c.decodeIfPresent(String.self, forKey: .original_url) ?? ""
        page = try c.decodeIfPresent(String.self, forKey: .page)
        init_elo = try c.decodeIfPresent(Double.self, forKey: .init_elo) ?? 1500
        elo = try c.decodeIfPresent(Double.self, forKey: .elo) ?? 1500
        score = try c.decodeIfPresent(Double.self, forKey: .score) ?? 0
        model_score = try c.decodeIfPresent(Double.self, forKey: .model_score)
        matches = try c.decodeIfPresent(Int.self, forKey: .matches) ?? 0
        wins = try c.decodeIfPresent(Int.self, forKey: .wins) ?? 0
        losses = try c.decodeIfPresent(Int.self, forKey: .losses) ?? 0
        draws = try c.decodeIfPresent(Int.self, forKey: .draws) ?? 0
        rank = try c.decodeIfPresent(Int.self, forKey: .rank)
        variant_count = try c.decodeIfPresent(Int.self, forKey: .variant_count)
        variant_group_id = try c.decodeIfPresent(String.self, forKey: .variant_group_id)
    }
}

public struct ArenaLastMatchDTO: Codable, Sendable, Equatable {
    public let match_id: String
    public let outcome: String?
    public let left_md5: String?
    public let right_md5: String?
}

public struct ArenaStatsDTO: Codable, Sendable, Equatable {
    public let sfw: Bool?
    public let items_count: Int
    public let active_matches: Int
    public let compared_items: Int
    public let spring_linked_items: Int?
    public let rating_mode: String
    public let can_undo: Bool
    public let last_match: ArenaLastMatchDTO?
    public let today_matches: Int
    public let daily_goal: Int
}

public struct ArenaPairDTO: Codable, Sendable, Identifiable, Equatable {
    public var id: String { pair_id }
    public let pair_id: String
    public let mode: String
    public let left: ArenaItemDTO
    public let right: ArenaItemDTO
    public let focus_md5: String?
    public let reason: String?
    public let artist: String?
    public let cold_similarity: Double?

    public init(
        pair_id: String, mode: String, left: ArenaItemDTO, right: ArenaItemDTO,
        focus_md5: String? = nil, reason: String? = nil, artist: String? = nil, cold_similarity: Double? = nil
    ) {
        self.pair_id = pair_id
        self.mode = mode
        self.left = left
        self.right = right
        self.focus_md5 = focus_md5
        self.reason = reason
        self.artist = artist
        self.cold_similarity = cold_similarity
    }

    package var placementItems: (focus: ArenaItemDTO, anchor: ArenaItemDTO)? {
        guard left.md5 != right.md5 else { return nil }
        if focus_md5 == left.md5 { return (left, right) }
        if focus_md5 == right.md5 { return (right, left) }
        return nil
    }
}

package struct ArenaPlacementSeries {
    package static let steps = 4
    package let focusMD5: String
    package private(set) var step = 1
    package private(set) var targetElo: Double
    private var stepSize = 180.0
    private var usedOpponents: Set<String> = []

    package init(focus: ArenaItemDTO, initialTargetElo: Double? = nil) {
        focusMD5 = focus.md5
        targetElo = initialTargetElo ?? focus.elo
    }

    // A draw counts as a vote but leaves the estimate unchanged.
    package mutating func recordVote(winnerMD5: String?) {
        guard step < Self.steps else { return }
        if let winnerMD5 { targetElo += winnerMD5 == focusMD5 ? stepSize : -stepSize }
        stepSize /= 2
        step += 1
    }

    package mutating func takeNext(from queue: inout [ArenaPairDTO]) -> ArenaPairDTO? {
        var best: (index: Int, anchor: ArenaItemDTO, distance: Double)?
        for (index, pair) in queue.enumerated() where pair.focus_md5 == focusMD5 {
            guard let anchor = pair.placementItems?.anchor, !usedOpponents.contains(anchor.md5) else { continue }
            let distance = abs(anchor.elo - targetElo)
            if distance < (best?.distance ?? .infinity) { best = (index, anchor, distance) }
        }
        guard let best else { return nil }
        usedOpponents.insert(best.anchor.md5)
        return queue.remove(at: best.index)
    }
}

package enum ArenaSide { case left, right }

package struct ArenaGauntletSeries {
    package static let maxStreak = 5
    package private(set) var champion: ArenaItemDTO?
    package private(set) var streak = 0
    package private(set) var side: ArenaSide?
    package private(set) var faced: Set<String> = []

    package init() {}

    package mutating func recordWin(in pair: ArenaPairDTO, side: ArenaSide) {
        let winner = side == .left ? pair.left : pair.right
        if champion?.md5 != winner.md5 {
            faced.removeAll()
            streak = 0
        }
        champion = winner
        self.side = side
        streak += 1
        faced.insert(side == .left ? pair.right.md5 : pair.left.md5)
    }

    package func takeNext(
        from queue: inout [ArenaPairDTO], excluding cooldown: Set<String>, requireChampion: Bool = false
    ) -> ArenaPairDTO? {
        guard let champion, let side, streak < Self.maxStreak else { return nil }
        while !queue.isEmpty {
            let pair = queue.removeFirst()
            // Only the server knows which card satisfies a one-sided tag query.
            if requireChampion && pair.left.md5 != champion.md5 && pair.right.md5 != champion.md5 { continue }
            for item in [pair.left, pair.right] where item.md5 != champion.md5 && !faced.contains(item.md5) {
                let id = [champion.md5, item.md5].sorted().joined(separator: ":")
                guard !cooldown.contains(id) else { continue }
                return ArenaPairDTO(
                    pair_id: id, mode: "gauntlet",
                    left: side == .left ? champion : item, right: side == .right ? champion : item,
                    reason: "gauntlet"
                )
            }
        }
        return nil
    }
}

public struct ArenaPairsResponseDTO: Codable, Sendable, Equatable {
    public let pairs: [ArenaPairDTO]
}

public struct ChallengerSummaryDTO: Codable, Sendable, Equatable {
    public let available: Bool
    public let problem: String?
    public let active_revision: String?
    public let candidate_revision: String?
    public let reversals: Int
    public let votes: Int
    public let candidate_wins: Int
    public let active_wins: Int
    public let draws: Int
    public let candidate_win_rate: Double?
}

// MARK: - Explain / Neighbors DTO (shared by Inspector, Import Review, Outliers)

public struct ExplainTagDTO: Codable, Sendable, Identifiable, Equatable {
    public var id: String { "\(category):\(name)" }
    public let category: String
    public let name: String
}

public struct ExplainArenaDTO: Codable, Sendable, Equatable {
    public let elo: Double
    public let score: Double
    public let matches: Int
    public let wins: Int
    public let losses: Int
    public let draws: Int
}

public struct ExplainNeighborDTO: Codable, Sendable, Identifiable, Equatable {
    public var id: String { md5 }
    public let md5: String
    public let image_id: String?
    public let gallery: String?
    public let sha256: String?
    public let rating: String?
    public let similarity: Double
    public let label: Int?
    public let x: Double?
    public let y: Double?
    public let import_score: Double?
    public let rank: Double?
    public let rank_std: Double?
    public let preview_url: String?
    public let page: String?
}

public struct ArtistStatDTO: Codable, Sendable, Identifiable, Equatable {
    public var id: String { artist }
    public let artist: String
    public let imported: Int
    public let rejected: Int
    public let rate: Double
}

public struct ExplainResultDTO: Codable, Sendable, Equatable {
    public let md5: String
    public let available: Bool
    public let problem: String?
    public let image_id: String?
    public let gallery: String?
    public let rating: String?
    public let width: Int?
    public let height: Int?
    public let file_size: Int?
    public let label: Int?
    public let page: String?
    public let threshold: Double?
    public let axes: Axes?
    private let has_xy: Bool?
    public var hasXY: Bool { has_xy ?? (axes != nil) }
    public let tags: [ExplainTagDTO]?
    public let arena: ExplainArenaDTO?
    public let import_score: Double?
    public let import_std: Double?
    public let rank: Double?
    public let rank_std: Double?
    public let x: Double?
    public let y: Double?
    public let neighbors: [ExplainNeighborDTO]
    public let default_neighbors: [ExplainNeighborDTO]?
    public let rejected_neighbors: [ExplainNeighborDTO]?
    public let similarity_disabled: Bool?
    public let artist_stats: [ArtistStatDTO]?
}

public enum ViewerSeed {
    public static func generate() -> String {
        String(Int64.random(in: 1...Int64.max))
    }

    public static func isValid(_ value: String) -> Bool {
        value.utf8.allSatisfy { (48...57).contains($0) } && (Int64(value) ?? 0) > 0
    }
}

// MARK: - Inspector Item Selection

public struct InspectedImage: Sendable, Equatable, Identifiable {
    public struct Identity: Hashable, Sendable {
        public let md5: String
        public let gallery: String
        public let imageID: String
    }

    public var identity: Identity { Identity(md5: md5, gallery: gallery, imageID: imageID) }
    public var id: Identity { identity }
    public let md5: String
    public let imageID: String
    public let gallery: String
    public let previewURL: String
    public let originalURL: String?
    public let pageURL: String?
    public let rating: String?
    public let elo: Double?
    public let score: Double?
    public let modelScore: Double?
    public let modelRank: Double?
    public let matches: Int?
    public let label: Int?
    public let sfwVerified: Bool
    public let hideScores: Bool

    public init(
        md5: String,
        imageID: String,
        gallery: String = "default",
        previewURL: String,
        originalURL: String? = nil,
        pageURL: String? = nil,
        rating: String? = nil,
        elo: Double? = nil,
        score: Double? = nil,
        modelScore: Double? = nil,
        modelRank: Double? = nil,
        matches: Int? = nil,
        label: Int? = nil,
        sfwVerified: Bool = false,
        hideScores: Bool = false
    ) {
        self.md5 = md5
        self.imageID = imageID
        self.gallery = gallery
        self.previewURL = previewURL
        self.originalURL = originalURL
        self.pageURL = pageURL
        self.rating = rating
        self.elo = elo
        self.score = score
        self.modelScore = modelScore
        self.modelRank = modelRank
        self.matches = matches
        self.label = label
        self.sfwVerified = sfwVerified
        self.hideScores = hideScores
    }

    public init(arena item: ArenaItemDTO, hideScores: Bool = false) {
        self.init(
            md5: item.md5,
            imageID: item.image_id,
            gallery: item.gallery,
            previewURL: item.preview_url,
            originalURL: item.original_url,
            pageURL: item.page,
            rating: item.rating,
            elo: hideScores ? nil : item.elo,
            score: hideScores ? nil : item.score,
            modelRank: hideScores ? nil : item.model_score,
            matches: hideScores ? nil : item.matches,
            label: hideScores ? nil : item.label,
            sfwVerified: item.rating == "general",
            hideScores: hideScores
        )
    }
}

// MARK: - System & Coverage Dashboard (/api/dashboard)

public struct DashboardAlertDTO: Decodable, Sendable, Identifiable {
    public var id: String { "\(level)|\(title)" }
    public let level: String
    public let title: String
    public let detail: String
    public let action_label: String?
    public let action_href: String?
    public let action_section: String?
}

public struct DashboardDTO: Decodable, Sendable {
    public struct MatchDepthBucket: Decodable, Sendable, Identifiable {
        public var id: String { bucket }
        public let bucket: String
        public let count: Int
    }

    public struct ArenaGraph: Decodable, Sendable {
        public let components: Int
        public let giant_size: Int
        public let giant_pct: Double
        public let isolated_pairs: Int
        public let cycles: Int
        public let chains_with_cycles: Int
    }

    public struct ArenaVariants: Decodable, Sendable {
        public let confirmed_groups: Int
        public let grouped_items: Int
        public let pending_candidates: Int
        public let dismissed: Int
    }

    public struct RatingCoverage: Decodable, Sendable, Identifiable {
        public var id: String { rating }
        public let rating: String
        public let total: Int
        public let compared: Int
        public let pct: Double
        public let avg_elo: Double?
        public let avg_score: Double?
    }

    public struct SourceCoverage: Decodable, Sendable, Identifiable {
        public var id: String { source }
        public let source: String
        public let total: Int
        public let compared: Int
    }

    public struct LabelCounts: Decodable, Sendable {
        public let `import`: Int
        public let no_import: Int
        public let unlabelled: Int
    }

    public struct ArenaOverview: Decodable, Sendable {
        public let pool: Int
        public let compared: Int
        public let compared_pct: Double
        public let spring_linked: Int
        public let effective_covered: Int
        public let effective_pct: Double
        public let unplayed: Int
        public let active_matches: Int
        public let draws: Int
        public let today_matches: Int
        public let daily_goal: Int
        public let rating_mode: String
        public let pending_bt_matches: Int
        public let elo_median: Double?
        public let elo_std: Double?
        public let elo_max: Double?
        public let match_depth: [MatchDepthBucket]
        public let graph: ArenaGraph
        public let variants: ArenaVariants
        public let by_rating: [RatingCoverage]
        public let by_source: [SourceCoverage]
        public let by_label: LabelCounts
    }

    public struct Quadrants: Decodable, Sendable {
        public let pp: Int
        public let pn: Int
        public let np: Int
        public let nn: Int
    }

    public struct AuditSummary: Decodable, Sendable {
        public let sampled: Int
        public let reviewed: Int
        public let mae_x: Double?
        public let mae_y: Double?
        public let drift_x: Double?
        public let drift_y: Double?
    }

    public struct AnnotationsOverview: Decodable, Sendable {
        public let total: Int
        public let with_phash: Int
        public let phash_pct: Double
        public let mean_x: Double?
        public let mean_y: Double?
        public let quadrants: Quadrants
        public let audit: AuditSummary
    }

    public struct ReviewOverview: Decodable, Sendable {
        public let pending_ops: Int
        public let failed_ops: Int
        public let saved_total: Int
        public let saved_24h: Int
        public let accepted_total: Int
        public let rejected_total: Int
    }

    public struct ImportModelOverview: Decodable, Sendable {
        public let axes: Axes?
        private let has_xy: Bool?
        private let has_rank: Bool?
        public var hasXY: Bool { has_xy ?? (axes != nil) }
        public var hasRank: Bool { has_rank ?? (loaded && architecture == "two-head-import-regressor-v1") }
        public let loaded: Bool
        public let mode: String?
        public let architecture: String?
        public let revision: String?
        public let trained_at: String?
        public let activated_at: String?
        public let threshold: Double?
        public let uncertainty: [Double]?
        public let candidate_ready: Bool
        public let validation_auc: Double?
        public let validation_bal_acc: Double?
        public let validation_spearman: Double?
        public let validation_mae: Double?
        public let validation_auto_prec: Double?
        public let validation_p50: Double?
        public let train_pairwise_acc: Double?
        public let train_spearman: Double?
        public let train_auc: Double?
    }

    public struct XYModelOverview: Decodable, Sendable {
        public let loaded: Bool
        public let encoder_name: String?
        public let image_size: Int?
        public let revision: String?
        public let trained_at: String?
        public let activated_at: String?
        public let candidate_ready: Bool
        public let oof_mae_x: Double?
        public let oof_mae_y: Double?
        public let train_mae_x: Double?
        public let train_mae_y: Double?
    }

    public struct ModelsOverview: Decodable, Sendable {
        public let axes: Axes?
        private let has_xy: Bool?
        private let has_rank: Bool?
        public var hasXY: Bool { has_xy ?? (axes != nil) }
        public var hasRank: Bool { has_rank ?? import_model.hasRank }
        public let import_model: ImportModelOverview
        public let xy_model: XYModelOverview?
    }

    public struct ActivityDay: Decodable, Sendable, Identifiable {
        public var id: String { date }
        public let date: String
        public let arena_matches: Int
        public let ratings: Int?
        public let review_decisions: Int
    }

    public struct GalleryCount: Decodable, Sendable, Identifiable {
        public var id: String { name }
        public let name: String
        public let total: Int?
    }

    public struct MonbooruService: Decodable, Sendable {
        public let configured: Bool
        public let reachable: Bool
        public let url: String
        public let galleries: [GalleryCount]
    }

    public struct WorkerService: Decodable, Sendable {
        public let interactive_queued: Int
        public let background_queued: Int
        public let device: String
    }

    public struct ScorerService: Decodable, Sendable {
        public let configured: Bool
    }

    public struct MonEmbedDBService: Decodable, Sendable {
        public let mode: String
        public let target: String?
    }

    public struct ServicesOverview: Decodable, Sendable {
        public let monbooru: MonbooruService
        public let worker: WorkerService
        public let scorer: ScorerService
        public let monembeddb: MonEmbedDBService
    }

    public let generated_at: String
    public let sfw: Bool
    public let axes: Axes?
    private let has_xy: Bool?
    private let has_rank: Bool?
    public var hasXY: Bool { has_xy ?? (axes != nil) }
    public var hasRank: Bool { has_rank ?? models.hasRank }
    public let alerts: [DashboardAlertDTO]
    public let arena: ArenaOverview
    public let annotations: AnnotationsOverview?
    public let review: ReviewOverview
    public let models: ModelsOverview
    public let activity_14d: [ActivityDay]
    public let services: ServicesOverview
}
