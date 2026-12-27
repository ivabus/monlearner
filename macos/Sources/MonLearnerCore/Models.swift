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
    public let mode: String?
    public let revision: String
    public let trained_at: String?
    public let activated_at: String?
    public let architecture: String?
}

public struct ModelConfig: Codable, Sendable, Equatable {
    public let axes: Axes
    public let monbooru: Bool
    public let sfw: Bool?
    public let sfw_version: Int?
    public let sfw_epoch: String?
    public let query: String
    public let image_size: Int
    public let encoder_name: String
    public let model_revision: String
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
    public let tags: [ExplainTagDTO]?
    public let arena: ExplainArenaDTO?
    public let import_score: Double?
    public let import_std: Double?
    public let x: Double?
    public let y: Double?
    public let neighbors: [ExplainNeighborDTO]
    public let default_neighbors: [ExplainNeighborDTO]?
    public let rejected_neighbors: [ExplainNeighborDTO]?
    public let artist_stats: [ArtistStatDTO]?
}

// MARK: - Inspector Item Selection

public struct InspectedImage: Sendable, Equatable, Identifiable {
    public var id: String { md5 }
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
            modelScore: hideScores ? nil : item.model_score,
            matches: hideScores ? nil : item.matches,
            label: hideScores ? nil : item.label,
            sfwVerified: item.rating == "general",
            hideScores: hideScores
        )
    }
}
