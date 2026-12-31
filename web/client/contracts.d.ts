export type Axis = "x" | "y";
export type Axes = Record<Axis, string>;
export type Point = Record<Axis, number>;

export interface ModelCapabilities {
  has_xy?: boolean;
  has_rank?: boolean;
}

export interface PredictionPoint {
  x?: number | null;
  y?: number | null;
}

export interface ImageKey {
  image_id: string;
  md5: string;
}

export interface Rating extends Point, ImageKey {
  name?: string;
  timestamp?: string;
  phash?: string;
}

export interface RatingEdit extends Point, ImageKey {
  previous: Point;
}

export interface RatingCount {
  count: number;
}

export interface ScorerSource {
  url: string;
  gallery: string;
  galleries: string[];
  query: string;
  can_go_back: boolean;
}

export interface ScorerState extends ScorerSource, RatingCount, ModelCapabilities {
  configured: boolean;
  axes: Axes;
  annotation_prefetch: boolean;
  annotation_queue_by_image: boolean;
  sfw_epoch?: string;
  sfw_version?: number;
}

export interface ActiveCheckpoint extends ModelCapabilities {
  revision: string;
  trained_at: string | null;
  activated_at: string | null;
}

export interface ActiveImport extends ActiveCheckpoint {
  mode: ImportMode;
  architecture: string | null;
}

export interface ModelConfig extends ModelCapabilities {
  axes: Axes | null;
  monbooru: boolean;
  text_search_enabled?: boolean;
  similarity_enabled?: boolean;
  sfw?: boolean;
  sfw_version?: number;
  sfw_epoch?: string;
  query: string;
  image_size: number;
  encoder_name: string;
  model_revision: string;
  active_import: ActiveImport | null;
  active_xy: ActiveCheckpoint | null;
}

export interface SfwConfig {
  sfw: boolean;
  version?: number;
  epoch?: string;
}

interface ModelPrediction extends PredictionPoint, ModelCapabilities {
  import_score?: number | null;
  rank?: number | null;
  std?: number | null;
  rank_std?: number | null;
  threshold?: number | null;
  uncertainty_band?: ImportBand | null;
}

export interface GalleryPrediction extends ModelPrediction {
  recommendation?: ImportCategory | null;
  md5: string;
  model_axes: Axes | null;
  model_revision: string;
}

export interface InferenceResponse extends ModelPrediction {
  axes: Axes | null;
  md5: string;
  gallery?: string;
  image_id?: string;
  preview: string;
  name: string;
  page: string | null;
  encoder_name: string;
  image_size: number;
  model_revision: string;
  recommendation: ModelCapabilities & {
    mode?: ImportMode;
    score: number;
    std?: number | null;
    rank?: number | null;
    rank_std?: number | null;
    calibrated: boolean;
    threshold: number | null;
    uncertainty?: ImportBand | null;
    uncertainty_band?: ImportBand | null;
    category: ImportCategory;
    revision: string;
    import_trained_at: string | null;
    import_activated_at: string | null;
    import_architecture: string | null;
  } | null;
  recommendation_error: string | null;
  activations: HeadLayers;
}

// The graph inspector uses undefined for missing outputs.
export type InferenceResult = Omit<InferenceResponse, Axis> & Partial<Point>;

export interface TensorView {
  name: string;
  operation: string | null;
  shape: [rows: number, columns: number];
  grid: [rows: number, columns: number];
  range: [min: number, max: number];
  limit: number;
  values: number[];
  network?: WeightNetwork;
  input?: { values: number[]; limit: number };
}

export interface WeightNetwork {
  shape: [outputs: number, inputs: number];
  inputs: number[];
  outputs: number[];
  values: number[];
  limit: number;
  overview?: { inputs: number[]; outputs: number[]; values: number[]; limit: number };
}

export type NeuronSide = "input" | "output";
export type InferenceHead = "x" | "y" | "import";
export type HeadLayers = Partial<Record<InferenceHead, TensorView[]>>;

export interface ModelGraphLayer {
  label: string;
  detail: string;
  name: string | null;
  width: number | null;
  sources: string[];
}

export interface ModelGraphNode {
  id: string;
  label: string;
  detail: string;
  tone: "io" | "encoder" | "layer" | "merge";
  inputs: string[];
  layers: ModelGraphLayer[];
}

export type ModelWeights = ModelCapabilities & Record<"xy" | "import", {
  revision: string;
  layers: HeadLayers;
  graphs: Partial<Record<InferenceHead, ModelGraphNode[]>>;
} | null>;

export interface MapRating extends Omit<Rating, Axis>, ModelPrediction {
  gallery?: string;
  label?: number;
  xy_source?: "tags";
  manual_rating?: Point;
}

export type ImportCategory = "recommended" | "uncertain" | "rejected";
export type ImportMode = "regression" | "classification";
export type ImportBand = [number, number];

export interface ImportPrediction {
  score: number;
  std?: number | null;
  rank?: number | null;
  rank_std?: number | null;
  category: ImportCategory;
  color?: string;
  rankColor?: string;
}

export type MapImport = ModelCapabilities & {
  mode?: ImportMode;
  score_range?: [number, number];
  model_revision: string;
} & ({
  available: false;
} | {
  available: true;
  predictions: Record<string, ImportPrediction>;
  threshold: number;
  uncertainty: ImportBand | null;
  problem: string | null;
  pending?: number;
  total?: number;
});

export interface MapResponse extends ModelCapabilities {
  ratings: MapRating[];
  total?: number;
  axes?: Axes;
  model_axes?: Axes;
  warning: string | null;
  gallery_count?: number | null;
  recommendations?: MapImport | null;
}

// The manual ratings endpoint used by the axis editor always returns complete points.
export type MapData = Omit<MapResponse, "ratings"> & { ratings: (MapRating & Point)[] };

export type MapUpdate =
  | ({ kind: "map"; loading?: boolean } & MapResponse)
  | { kind: "map-points"; ratings: MapRating[]; total: number; warning: string | null; loading: boolean }
  | ({ kind: "import" } & MapImport)
  | { kind: "import-error"; error: string };

export type PredictionSource = "final" | "oof";
export type ReviewAxis = Axis | "both";

export interface OutlierRating extends Rating {
  prediction: Point;
  distance: number;
}

export interface OutliersData {
  ratings: OutlierRating[];
  axes: Axes;
  model_axes: Axes;
  encoder_name: string;
  image_size: number;
  model_revision: string;
  total: number;
  skipped: number;
  problem: string | null;
  warning: string | null;
  prediction_source: PredictionSource;
  oof_available: boolean;
}

export interface ImportOutlier extends ImageKey {
  gallery: string;
  label: 0 | 1;
  predicted: 0 | 1;
  fold: string | null;
  score: number;
  distance: number;
  uncertain: boolean;
  arena_elo?: number | null;
  arena_matches?: number;
  arena_wins?: number;
  arena_losses?: number;
  arena_draws?: number;
  arena_conflict?: boolean;
}

export interface ImportReport {
  mode?: ImportMode;
  threshold: number;
  total: number;
  skipped: number;
  sources: Record<PredictionSource, { scored: number; errors: ImportOutlier[] }>;
  filename: string;
  modified: string;
}

export interface ImportTags {
  training: boolean;
  importing: boolean;
  rejecting: boolean;
  inbox: boolean;
  default_exists: boolean;
  default_importing: boolean;
  default_rejecting: boolean;
}

export interface ImportDecisionResult {
  report: ImportReport | null;
  warning?: string;
}

export interface ImageSize {
  width: number;
  height: number;
  file_size: number | null;
}

export interface SimilarRating extends Rating {
  size: ImageSize | null;
}

export type SimilarMetric = "phash" | "embedding";

export type SimilarDistance = { bits: number; similarity?: never } | { bits?: never; similarity: number };

export type SimilarPair = SimilarDistance & {
  left: SimilarRating;
  right: SimilarRating;
  gap: number;
  smaller: 0 | 1 | null;
};

interface SimilarPage {
  rated: number;
  hashed: number;
  metric?: SimilarMetric;
  covered?: number;
  count: number;
  page: number;
  pages: number;
}

export interface SimilarData extends SimilarPage {
  axes: Axes;
  warning: string | null;
  pairs: SimilarPair[];
}

export interface SimilarRecommendation extends ImageKey {
  gallery: string;
  label: 0 | 1;
  page: string;
}

export interface SimilarRecommendationData extends SimilarPage {
  pairs: (SimilarDistance & { left: SimilarRecommendation; right: SimilarRecommendation })[];
}

export interface ImportReviewCard extends ImageKey {
  import_score?: number | null;
  import_std?: number | null;
  import_score_mode?: ImportMode | null;
  rank?: number | null;
  rank_std?: number | null;
  gallery: "default" | "streaming";
  training_sample: boolean;
  sha256: string;
  phash?: string;
  width?: number;
  height?: number;
  tags: { category: string; name: string }[];
  page: string;
  point: Point | null;
  recommendation: ImportCategory | null;
}

export interface ImportReviewPage {
  cards: ImportReviewCard[];
  before: string | null;
}

export type ModelKind = "xy" | "import";
export type ReloadOutcome = "loaded" | "current" | "missing" | "failed" | "unavailable";

export interface ReloadResult extends ModelCapabilities {
  has_xy: boolean;
  models: Record<ModelKind, ReloadOutcome>;
  model_revision: string;
  import_revision: string;
}

export interface DeployModelsResult {
  ok: boolean;
  promoted?: ModelKind[];
  unchanged?: boolean;
  warning?: string | null;
  message?: string;
}

export interface TrainingInfo extends ModelCapabilities {
  model_type?: string | null;
  revision?: string | null;
  candidate_revision?: string | null;
  trained_at?: string | null;
  activated_at?: string | null;
  architecture?: string | null;
  checkpoint?: string | null;
  encoder?: string | null;
  data?: string[];
  source?: string | null;
  output?: string;
  report?: string | null;
  trained_available?: boolean;
  activates?: boolean;
  supports_epochs?: boolean;
  supports_learning_rate?: boolean;
  supports_pairwise_weight?: boolean;
  supports_dropout?: boolean;
  supports_played_weight?: boolean;
  supports_unplayed_weight?: boolean;
  supports_batch_size?: boolean;
  default_batch_size?: number | null;
  supports_ensemble_size?: boolean;
  default_ensemble_size?: number | null;
  supports_no_oof?: boolean;
  supports_tune_threshold?: boolean;
  default_tune_threshold?: boolean | null;
  supports_external_embeddings?: boolean;
  metrics?: Record<string, Record<string, unknown> | null> | null;
}

export interface TrainingRequest {
  epochs?: number;
  epochs_x?: number;
  epochs_y?: number;
  learning_rate?: number;
  pairwise_weight?: number;
  dropout?: number;
  played_weight?: number;
  unplayed_weight?: number;
  batch_size?: number;
  ensemble_size?: number;
  no_oof?: boolean;
  tune_threshold?: boolean;
  offline?: boolean;
  external_embeddings?: boolean;
}

export interface TrainingLossSeries {
  label: string;
  metric: string;
  planned_epochs?: number;
  points: [epoch: number, loss: number][];
}

export interface TrainingState extends ModelCapabilities {
  status: "idle" | "running" | "failed" | "succeeded" | "unavailable";
  message: string;
  log: string[];
  run_id: string | null;
  log_path?: string;
  loss: TrainingLossSeries[];
  model_revision: string;
  info?: TrainingInfo;
}

export interface AuditIdentity {
  source: string;
  position: number;
  md5: string;
  original_timestamp: string;
}

export interface ExplainNeighbor extends PredictionPoint, ModelCapabilities {
  md5: string;
  image_id?: string | null;
  gallery?: string | null;
  sha256?: string | null;
  rating?: string | null;
  similarity: number;
  label?: 0 | 1 | null;
  import_score?: number | null;
  rank?: number | null;
  rank_std?: number | null;
  preview_url?: string | null;
  page?: string | null;
}

export interface ExplainArenaInfo {
  elo: number;
  score: number;
  matches: number;
  wins: number;
  losses: number;
  draws: number;
}

export interface ExplainResult extends PredictionPoint, ModelCapabilities {
  md5: string;
  available: boolean;
  problem?: string | null;
  image_id?: string | null;
  gallery?: string | null;
  rating?: string | null;
  width?: number | null;
  height?: number | null;
  file_size?: number | null;
  label?: 0 | 1 | null;
  page?: string | null;
  threshold?: number | null;
  axes?: { x: string; y: string } | null;
  tags?: { category: string; name: string }[];
  arena?: ExplainArenaInfo | null;
  import_score?: number | null;
  import_std?: number | null;
  rank?: number | null;
  rank_std?: number | null;
  neighbors: ExplainNeighbor[];
  default_neighbors?: ExplainNeighbor[];
  rejected_neighbors?: ExplainNeighbor[];
  similarity_disabled?: boolean;
  artist_stats?: { artist: string; imported: number; rejected: number; rate: number }[];
}

export interface ModelCompareMover {
  md5: string;
  image_id?: string | null;
  gallery?: string | null;
  active_score: number;
  candidate_score: number;
  delta: number;
  flip?: -1 | 0 | 1;
  label?: 0 | 1 | null;
  preview_url?: string | null;
  page?: string | null;
}

export interface ModelCompareResult {
  kind: ModelKind;
  available: boolean;
  problem?: string | null;
  active_revision: string | null;
  candidate_revision: string | null;
  compared: number;
  active_metrics: Record<string, number | null>;
  candidate_metrics: Record<string, number | null>;
  delta_metrics: Record<string, number | null>;
  threshold_flips?: { total: number; to_recommended: number; to_rejected: number } | null;
  top_movers: ModelCompareMover[];
  top_flips?: ModelCompareMover[];
}

export interface SemanticSearchResult {
  available: boolean;
  problem?: string | null;
  query: string;
  negative_query?: string | null;
  scores: Record<string, number>;
  ranked: { md5: string; score: number; percentile: number }[];
  coverage: number;
}

export interface TasteConceptScore {
  positive: string;
  negative: string;
  x_corr?: number | null;
  y_corr?: number | null;
  import_corr?: number | null;
  support: number;
}

export interface TasteVocabularyResult {
  available: boolean;
  problem?: string | null;
  coverage: number;
  concepts: TasteConceptScore[];
}

export interface ChallengerSummary {
  available: boolean;
  problem?: string | null;
  active_revision: string | null;
  candidate_revision: string | null;
  reversals: number;
  votes: number;
  candidate_wins: number;
  active_wins: number;
  draws: number;
  candidate_win_rate: number | null;
}

export interface ConceptExemplar {
  md5: string;
  image_id?: string | null;
  gallery?: string | null;
  artist?: string | null;
  projection: number;
  score?: number | null;
  preview_url?: string | null;
  page?: string | null;
}

export interface ConceptTagEvidence {
  tag: string;
  category: string;
  log_odds: number;
  top_count: number;
  bottom_count: number;
  artists: number;
  heldout_consistent?: boolean;
}

export interface ConceptAxis {
  axis_id: string;
  index: number;
  variance_ratio: number;
  score_corr: number | null;
  dino_share: number;
  siglip_share: number;
  label_status: "verified_tags" | "visual_only";
  positive_tags: ConceptTagEvidence[];
  negative_tags: ConceptTagEvidence[];
  positive_exemplars: ConceptExemplar[];
  negative_exemplars: ConceptExemplar[];
  steerable: boolean;
}

export interface BlindSpotCluster {
  cluster_id: number;
  count: number;
  mae: number;
  overall_mae: number;
  signed_bias: number;
  replicated: boolean;
  eval_mae?: number | null;
  eval_bias?: number | null;
  exemplars: ConceptExemplar[];
}

export interface ConceptDiscoveryResult {
  available: boolean;
  problem?: string | null;
  head: "xy" | "import";
  axis: "x" | "y" | "x-y" | "import";
  revision: string | null;
  analyzed: number;
  global_r2: number | null;
  mean_grad_cosine: number | null;
  effective_rank: number | null;
  encoder_share: { dino: number; siglip: number; xy?: number; rating?: number };
  axes: ConceptAxis[];
  blind_spots: BlindSpotCluster[];
}

export interface ConceptAxisSearchResult {
  available: boolean;
  problem?: string | null;
  axis_id: string;
  direction: 1 | -1;
  results: {
    md5: string;
    image_id?: string | null;
    gallery?: string | null;
    similarity: number;
    preview_url?: string | null;
    page?: string | null;
  }[];
}

export type HeatmapHead = InferenceHead | "rank";

export interface PatchHeatmapResult {
  available: boolean;
  problem?: string | null;
  head: HeatmapHead;
  model_revision?: string | null;
  grid_rows: number;
  grid_cols: number;
  /** Signed attribution values in [-1, 1], row-major length = grid_rows * grid_cols */
  combined: number[];
  dino?: number[];
  siglip?: number[];
  dino_share: number;
  siglip_share: number;
  /** Normalized content crop box inside the padded square [x0, y0, x1, y1] in [0, 1] */
  content_box: [number, number, number, number];
}

export interface DashboardAlert {
  level: "warning" | "info" | "ok";
  title: string;
  detail: string;
  action_label?: string;
  action_href?: string;
  action_section?: "arena" | "arena-variants" | "arena-chains" | "import-review" | "training" | "annotation";
}

export interface DashboardResponse extends ModelCapabilities {
  generated_at: string;
  sfw: boolean;
  axes: Axes;
  alerts: DashboardAlert[];
  arena: {
    pool: number;
    compared: number;
    compared_pct: number;
    spring_linked: number;
    effective_covered: number;
    effective_pct: number;
    unplayed: number;
    active_matches: number;
    draws: number;
    today_matches: number;
    daily_goal: number;
    rating_mode: string;
    pending_bt_matches: number;
    elo_median: number | null;
    elo_std: number | null;
    elo_max: number | null;
    match_depth: Array<{ bucket: string; count: number }>;
    graph: {
      components: number;
      giant_size: number;
      giant_pct: number;
      isolated_pairs: number;
      cycles: number;
      chains_with_cycles: number;
    };
    variants: {
      confirmed_groups: number;
      grouped_items: number;
      pending_candidates: number;
      dismissed: number;
    };
    by_rating: Array<{
      rating: string;
      total: number;
      compared: number;
      pct: number;
      avg_elo: number | null;
      avg_score: number | null;
    }>;
    by_source: Array<{ source: string; total: number; compared: number }>;
    by_label: { import: number; no_import: number; unlabelled: number };
  };
  annotations: {
    total: number;
    with_phash: number;
    phash_pct: number;
    mean_x: number | null;
    mean_y: number | null;
    quadrants: { pp: number; pn: number; np: number; nn: number };
    audit: {
      sampled: number;
      reviewed: number;
      mae_x: number | null;
      mae_y: number | null;
      drift_x: number | null;
      drift_y: number | null;
    };
  };
  review: {
    pending_ops: number;
    failed_ops: number;
    saved_total: number;
    saved_24h: number;
    accepted_total: number;
    rejected_total: number;
  };
  models: ModelCapabilities & {
    import_model: ModelCapabilities & {
      loaded: boolean;
      mode: string | null;
      architecture: string | null;
      revision: string | null;
      trained_at: string | null;
      activated_at: string | null;
      threshold: number | null;
      uncertainty: [number, number] | null;
      candidate_ready: boolean;
      validation_auc: number | null;
      validation_bal_acc: number | null;
      validation_spearman: number | null;
      validation_mae: number | null;
      validation_auto_prec: number | null;
      validation_p50: number | null;
      train_pairwise_acc: number | null;
      train_spearman: number | null;
      train_auc: number | null;
    };
    xy_model: ModelCapabilities & {
      loaded: boolean;
      encoder_name: string | null;
      image_size: number | null;
      revision: string | null;
      trained_at: string | null;
      activated_at: string | null;
      candidate_ready: boolean;
      oof_mae_x: number | null;
      oof_mae_y: number | null;
      train_mae_x: number | null;
      train_mae_y: number | null;
    };
  };
  activity_14d: Array<{
    date: string;
    arena_matches: number;
    ratings: number;
    review_decisions: number;
  }>;
  services: {
    monbooru: {
      configured: boolean;
      reachable: boolean;
      url: string;
      galleries: Array<{ name: string; total: number | null }>;
    };
    worker: {
      interactive_queued: number;
      background_queued: number;
      device: string;
    };
    scorer: { configured: boolean };
    monembeddb: { mode: "url" | "ssh" | "off"; target: string | null };
  };
}
