import { statSync } from "node:fs";
import { basename, join } from "node:path";
import { checksum, HttpError, identity, PHASH } from "./http.ts";
import { assertSfwAllowed } from "./sfw.ts";
import { csv, overwrite, ratingTime } from "./storage.ts";

export const ELO_CENTER = 1500;
export const ELO_BOOTSTRAP_SCALE = 150;
export const MIN_ELO_STD = 1e-3;
export const ELO_LOGIT_SCALE = 400 / Math.LN10;
export const BT_AUTO_FLUSH_INTERVAL = 25;
export const BT_PRIOR_STD = 200;
export const BT_GROUP_PRIOR_STD = 75;
const BT_MAX_ITERATIONS = 1000;
export const PHASH_GROUP_MAX_BITS = 9;
export const ARENA_VARIANTS_FILENAME = "arena-variants.json";
export const ARENA_VARIANT_GROUPS_FILENAME = "arena-variant-groups.json";
export const VARIANT_GROUP_PRIOR_STD = 20.0;
export const VARIANT_MIN_SIMILARITY = 0.93;
export const VARIANT_HARD_SIMILARITY = 0.96;
export const VARIANT_PRIOR_STD_MIN = 60.0;
export const VARIANT_PRIOR_STD_MAX = 110.0;
export const NORM_SIGMA_SPAN = 3;
export const ARENA_ITEMS_COLUMNS =
  "md5,image_id,gallery,sha256,phash,rating,label,source,init_elo,elo,score,matches,wins,losses,draws,updated_at";
export const ARENA_MATCHES_COLUMNS =
  "match_id,timestamp,left_md5,right_md5,left_image_id,right_image_id,left_gallery,right_gallery,outcome,left_elo_before,right_elo_before,left_elo_after,right_elo_after,k_factor,mode,undone";

export const GALLERIES = ["default", "streaming"] as const;
export const RATINGS = ["general", "sensitive", "questionable", "explicit", "unknown"] as const;
export const SOURCES = ["import_dataset", "inbox", "manual"] as const;
export const OUTCOMES = ["left", "right", "draw"] as const;
export const RATING_MODES = ["bt-map", "elo-replay"] as const;
export const MATCH_MODES = [
  "mixed", "balanced", "random", "explore", "inbox", "smart", "bridge", "top", "variants", "challenger",
  "placement", "gauntlet", "cold_spots", "disputes", "redemption", "same_artist",
] as const;

export type ArenaGallery = typeof GALLERIES[number];
export type ArenaRating = typeof RATINGS[number];
export type ArenaSource = typeof SOURCES[number];
export type ArenaOutcome = typeof OUTCOMES[number];
export type ArenaRatingMode = typeof RATING_MODES[number];
export type ArenaMatchMode = typeof MATCH_MODES[number];
export type VariantPair = readonly [string, string, number];
export interface VariantGroup {
  id: string;
  primary_md5: string;
  members: string[];
  updated_at: string;
}
export interface ArenaVariantGroupsData {
  groups: VariantGroup[];
  dismissed: readonly [string, string][];
}
export interface EloScale {
  center: number;
  std: number;
  sigma_span: number;
}
export interface ArenaItem {
  md5: string;
  image_id: string;
  gallery: ArenaGallery;
  sha256: string;
  phash: string;
  rating: ArenaRating;
  label: 0 | 1 | null;
  source: ArenaSource;
  init_elo: number;
  elo: number;
  score: number;
  matches: number;
  wins: number;
  losses: number;
  draws: number;
  updated_at: string;
}

export type ArenaInput =
  & Omit<
    ArenaItem,
    "elo" | "score" | "matches" | "wins" | "losses" | "draws" | "updated_at"
  >
  & Partial<Pick<ArenaItem, "elo">>;

export interface ArenaMatch {
  match_id: string;
  timestamp: string;
  left_md5: string;
  right_md5: string;
  left_image_id: string;
  right_image_id: string;
  left_gallery: ArenaGallery;
  right_gallery: ArenaGallery;
  outcome: ArenaOutcome;
  left_elo_before: number;
  right_elo_before: number;
  left_elo_after: number;
  right_elo_after: number;
  k_factor: number;
  mode: ArenaMatchMode;
  undone: boolean;
}

export function adaptiveKFactor(matches: number) {
  return Math.max(16, 48 / Math.sqrt(1 + Math.max(0, matches) / 4));
}

export function eloExpected(left: number, right: number) {
  const d = (left - right) / ELO_LOGIT_SCALE;
  const e = Math.exp(-Math.abs(d));
  return (d >= 0 ? 1 : e) / (1 + e);
}

export function outcomeValue(outcome: ArenaOutcome) {
  return outcome === "left" ? 1 : outcome === "right" ? 0 : 0.5;
}

export function distribution(values: number[]) {
  const n = values.length;
  if (!n) return { min: 0, max: 0, median: 0, mean: 0, std: 0 };
  values.sort((a, b) => a - b);
  const magnitude = Math.max(Math.abs(values[0]), Math.abs(values[n - 1]));
  // Bound the sum of squared deviations even for extreme finite Elo priors.
  const scale = magnitude > Math.sqrt(Number.MAX_VALUE / n) / 2 ? magnitude : 1;
  const avg = values.reduce((sum, v) => sum + v / scale, 0) / n;
  const mean = avg * scale;
  const deviation = Math.sqrt(values.reduce((sum, v) => sum + (v / scale - avg) ** 2, 0) / n);
  const std = Math.min(magnitude, deviation * scale);
  const median = values[Math.floor((n - 1) / 2)] / 2 + values[Math.floor(n / 2)] / 2;
  return { min: values[0], max: values[n - 1], median, mean, std };
}

function scoreFor(elo: number, scale: EloScale) {
  const delta = elo - scale.center, denominator = scale.sigma_span * scale.std;
  const z = Number.isFinite(delta) && Number.isFinite(denominator)
    ? delta / denominator
    : (elo / scale.std - scale.center / scale.std) / scale.sigma_span;
  return 10 * Math.tanh(z);
}

function eloScale(items: ArenaItem[], sigmaSpan = NORM_SIGMA_SPAN) {
  if (!Number.isFinite(sigmaSpan) || sigmaSpan <= 0) {
    throw new HttpError(400, "Проверьте диапазон нормализации Elo.");
  }
  if (items.some(item => !Number.isFinite(item.elo))) throw new HttpError(400, "Некорректный рейтинг Elo.");
  let minInit = Infinity, maxInit = -Infinity, finiteInit = true;
  for (const item of items) {
    if (!Number.isFinite(item.init_elo)) {
      finiteInit = false;
      break;
    }
    if (item.init_elo < minInit) minInit = item.init_elo;
    if (item.init_elo > maxInit) maxInit = item.init_elo;
  }
  if (items.length && finiteInit && maxInit - minInit < MIN_ELO_STD) {
    const played = items.filter((item) => item.matches > 0).map((item) => item.elo);
    if (played.length >= 2) {
      const playedStats = distribution(played);
      if (playedStats.std >= MIN_ELO_STD) {
        return {
          scale: { center: playedStats.median, std: playedStats.std, sigma_span: sigmaSpan },
          flat: false,
        };
      }
    }
  }
  const stats = distribution(items.map((item) => item.elo));
  const center = items.length ? stats.median : ELO_CENTER;
  const flat = stats.std < MIN_ELO_STD;
  const std = flat ? ELO_BOOTSTRAP_SCALE : stats.std;
  return { scale: { center, std, sigma_span: sigmaSpan }, flat };
}

export function normalizeEloScores(items: ArenaItem[], sigmaSpan = NORM_SIGMA_SPAN): EloScale {
  const { scale, flat } = eloScale(items, sigmaSpan);
  for (const item of items) item.score = flat ? 0 : scoreFor(item.elo, scale);
  return scale;
}

function popcount32(x: number) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

function validPhash(hash: unknown): hash is string {
  return typeof hash === "string" && PHASH.test(hash);
}

export function activePhashGroups(
  items: readonly Pick<ArenaItem, "phash">[],
  matchedIndices: Iterable<number>,
  maxBits = PHASH_GROUP_MAX_BITS,
) {
  const matched = new Set<string>();
  for (const i of matchedIndices) {
    const hash = items[i]?.phash;
    if (validPhash(hash)) matched.add(hash.toLowerCase());
  }
  if (!matched.size) return [];

  // Identical hashes have the same neighbours. Expand each one only once.
  const byHash = new Map<string, number | number[]>();
  for (let i = 0; i < items.length; i++) {
    const hash = items[i].phash;
    if (!validPhash(hash)) continue;
    const key = hash.toLowerCase(), indices = byHash.get(key);
    if (indices === undefined) byHash.set(key, i);
    else if (typeof indices === "number") byHash.set(key, [indices, i]);
    else indices.push(i);
  }
  const n = byHash.size, lo = new Uint32Array(n), hi = new Uint32Array(n);
  const members: (number | number[])[] = [], seeds: number[] = [];
  // With at most nine differences, one of five disjoint 12-bit blocks must
  // differ by at most one bit. Probe those buckets, then check all 64 bits.
  // For small pools or wider radii just scan one compact list.
  const blocks = n >= 1024 && maxBits <= 9 ? 5 : 1;
  const masks = [0];
  if (blocks > 1) {
    for (let bit = 0; bit < 12; bit++) masks.push(1 << bit);
  }
  // Store the bucket lists in flat arrays. A full Arena scan otherwise
  // allocates tens of thousands of small arrays for each summary.
  const first = new Int32Array(blocks === 1 ? 1 : blocks << 12).fill(-1);
  const next = new Int32Array(n * blocks), previous = new Int32Array(n * blocks).fill(-1);
  const visited = new Uint8Array(n);
  let remaining = n;
  function key(i: number, block: number) {
    if (blocks === 1) return 0;
    const shift = block * 6;
    return (block << 12) | (((hi[i] >>> shift) & 63) << 6) | ((lo[i] >>> shift) & 63);
  }
  byHash.forEach((indices, hash) => {
    const i = members.push(indices) - 1;
    if (matched.has(hash)) seeds.push(i);
    lo[i] = parseInt(hash.slice(8), 16);
    hi[i] = parseInt(hash.slice(0, 8), 16);
    for (let b = 0; b < blocks; b++) {
      const bucket = key(i, b), head = first[bucket];
      next[i * blocks + b] = head;
      if (head >= 0) previous[head * blocks + b] = i;
      first[bucket] = i;
    }
  });

  // Remove a discovered hash from every unvisited list in constant time.
  function visit(i: number) {
    remaining--;
    visited[i] = 1;
    for (let b = 0; b < blocks; b++) {
      const pos = i * blocks + b, before = previous[pos], after = next[pos];
      if (before < 0) first[key(i, b)] = after;
      else next[before * blocks + b] = after;
      if (after >= 0) previous[after * blocks + b] = before;
    }
  }

  function expand(i: number, group: number[]) {
    for (let b = 0; b < blocks; b++) {
      const base = key(i, b);
      for (const mask of masks) {
        // visit unlinks j but preserves its own next pointer.
        for (let j = first[base ^ mask]; j >= 0; j = next[j * blocks + b]) {
          if (popcount32(lo[i] ^ lo[j]) + popcount32(hi[i] ^ hi[j]) <= maxBits) {
            visit(j);
            group.push(j);
          }
        }
      }
    }
  }

  const groups: number[][] = [];
  for (const seed of seeds) {
    if (visited[seed]) continue;
    visit(seed);
    const component = [seed];
    for (let head = 0; remaining && head < component.length; head++) expand(component[head], component);
    if (component.length === 1) {
      const indices = members[seed];
      if (Array.isArray(indices)) groups.push(indices);
    } else {
      const group = component.flatMap((i) => members[i]);
      groups.push(group.sort((a, b) => a - b));
    }
  }
  return groups;
}

type Edge = { left: number; right: number; value: number };
type VariantEdge = { left: number; right: number; weight: number };
type IndexedVariant = { left: number; right: number; sim: number };

function compareMd5(a: string, b: string) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function indexPairKey(a: number, b: number) {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

// A dismissed link can split a pHash component. Only search from played
// members so a detached, entirely unplayed component stays at its priors.
function splitPhashGroup(
  items: ArenaItem[],
  group: number[],
  matched: Set<number>,
  dismissed: Set<string>,
) {
  const hashes = group.map((i) => ({
    i, hi: parseInt(items[i].phash.slice(0, 8), 16), lo: parseInt(items[i].phash.slice(8), 16),
  }));
  const remaining = new Set(hashes);
  const components: number[][] = [];
  for (const seed of hashes) {
    if (!matched.has(seed.i) || !remaining.delete(seed)) continue;
    const queue = [seed];
    for (const a of queue) {
      if (!remaining.size) break;
      for (const b of remaining) {
        if (popcount32(a.hi ^ b.hi) + popcount32(a.lo ^ b.lo) > PHASH_GROUP_MAX_BITS) continue;
        if (dismissed.has(indexPairKey(a.i, b.i))) continue;
        remaining.delete(b);
        queue.push(b);
      }
    }
    if (queue.length >= 2) components.push(queue.map(({ i }) => i));
  }
  return components;
}

function groupMembership(count: number, groups: number[][]) {
  const membership = new Int32Array(count).fill(-1);
  groups.forEach((group, g) => {
    for (const i of group) membership[i] = g;
  });
  return membership;
}

function activeSprings(
  items: ArenaItem[],
  matchedIndices: number[],
  byMd5: Map<string, number>,
  variantPairs: readonly VariantPair[],
  variantGroups: readonly (VariantGroup | readonly string[])[],
  dismissedPairs: readonly [string, string][],
  collectEdges = true,
) {
  const matched = new Set(matchedIndices);
  const dismissed = new Set<string>(), dismissedNodes = new Set<number>();
  for (const [a, b] of dismissedPairs) {
    const ia = byMd5.get(a), ib = byMd5.get(b);
    if (ia === undefined || ib === undefined || ia === ib) continue;
    dismissed.add(indexPairKey(ia, ib));
    dismissedNodes.add(ia);
    dismissedNodes.add(ib);
  }

  const confirmedGroups: number[][] = [];
  for (const group of variantGroups) {
    const members = new Set<number>();
    for (const md5 of "members" in group ? group.members : group) {
      const i = byMd5.get(md5);
      if (i !== undefined) members.add(i);
    }
    const indices = [...members].sort((a, b) => a - b);
    if (indices.length >= 2 && indices.some((i) => matched.has(i))) confirmedGroups.push(indices);
  }
  const confirmedGroupOf = groupMembership(items.length, confirmedGroups);
  const groups: number[][] = [];
  for (const raw of activePhashGroups(items, matchedIndices)) {
    const components = dismissed.size && raw.some((i) => dismissedNodes.has(i))
      ? splitPhashGroup(items, raw, matched, dismissed)
      : [raw];
    for (const group of components) {
      const g = confirmedGroupOf[group[0]];
      if (g < 0 || !group.every((i) => confirmedGroupOf[i] === g)) groups.push(group);
    }
  }

  const active = new Set(matched);
  for (const group of groups) for (const i of group) active.add(i);
  for (const group of confirmedGroups) for (const i of group) active.add(i);
  const canonical = new Map<string, IndexedVariant>();
  if (variantPairs.length) {
    const phashGroupOf = groupMembership(items.length, groups);
    for (const [a, b, sim] of variantPairs) {
      if (!Number.isFinite(sim) || sim < VARIANT_HARD_SIMILARITY) continue;
      const ia = byMd5.get(a), ib = byMd5.get(b);
      if (ia === undefined || ib === undefined || ia === ib) continue;
      const key = indexPairKey(ia, ib);
      if (dismissed.has(key)) continue;
      if (confirmedGroupOf[ia] >= 0 && confirmedGroupOf[ia] === confirmedGroupOf[ib]) continue;
      if (phashGroupOf[ia] >= 0 && phashGroupOf[ia] === phashGroupOf[ib]) continue;
      // Only played items recruit neighbours. Keep all eligible edges inside the resulting subgraph.
      if (matched.has(ia)) active.add(ib);
      if (matched.has(ib)) active.add(ia);
      if (!collectEdges) continue;
      const previous = canonical.get(key);
      if (!previous || sim > previous.sim) canonical.set(key, { left: ia, right: ib, sim: Math.min(1, sim) });
    }
  }
  const activeVariants: IndexedVariant[] = [];
  for (const pair of canonical.values()) {
    if (active.has(pair.left) && active.has(pair.right)) activeVariants.push(pair);
  }
  return { indices: [...active], groups, confirmedGroups, activeVariants };
}

export function variantSpringWeight(sim: number, degA: number, degB: number): number {
  const clamped = Math.min(VARIANT_HARD_SIMILARITY, Math.max(VARIANT_MIN_SIMILARITY, sim));
  const t = (clamped - VARIANT_MIN_SIMILARITY) / (VARIANT_HARD_SIMILARITY - VARIANT_MIN_SIMILARITY);
  const std = VARIANT_PRIOR_STD_MAX - t * (VARIANT_PRIOR_STD_MAX - VARIANT_PRIOR_STD_MIN);
  const basePrec = (ELO_LOGIT_SCALE / std) ** 2;
  return basePrec / Math.max(1, 0.5 * (degA + degB));
}

function localVariantEdges(pairs: IndexedVariant[], local: Int32Array, count: number): VariantEdge[] {
  if (!pairs.length) return [];
  const degree = new Int32Array(count);
  for (const pair of pairs) {
    const a = local[pair.left], b = local[pair.right];
    pair.left = Math.min(a, b);
    pair.right = Math.max(a, b);
    degree[pair.left]++;
    degree[pair.right]++;
  }
  pairs.sort((a, b) => a.left - b.left || a.right - b.right);
  return pairs.map(({ left, right, sim }) => ({
    left, right, weight: variantSpringWeight(sim, degree[left], degree[right]),
  }));
}

function fitBradleyTerry(
  nodes: ArenaItem[],
  edges: Edge[],
  priorStd: number,
  groups: number[][],
  groupPrecision: number,
  confirmedGroups: number[][],
  variantEdges: VariantEdge[],
) {
  const scale = ELO_LOGIT_SCALE, lambda = (scale / priorStd) ** 2;
  const confirmedPrecision = (scale / VARIANT_GROUP_PRIOR_STD) ** 2;
  const prior = Float64Array.from(nodes, (item) => item.init_elo / scale);
  const u = Float64Array.from(nodes, (item) => item.elo / scale);
  const gradient = new Float64Array(nodes.length), diagonal = new Float64Array(nodes.length);
  const rightGradient = new Float64Array(nodes.length), rightDiagonal = new Float64Array(nodes.length);
  const variantSize = variantEdges.length ? nodes.length : 0;
  const varLeftGrad = new Float64Array(variantSize), varRightGrad = new Float64Array(variantSize);
  const varLeftDiag = new Float64Array(variantSize), varRightDiag = new Float64Array(variantSize);

  // The likelihood only sees differences within a component. The Gaussian
  // prior fixes its mean exactly, even when thousands of edges dominate it.
  const parent = Int32Array.from(nodes, (_, i) => i);
  const size = new Int32Array(nodes.length).fill(1);
  function root(i: number) {
    while (parent[i] !== i) i = parent[i] = parent[parent[i]];
    return i;
  }
  function connect(i: number, j: number) {
    let a = root(i), b = root(j);
    if (a === b) return;
    if (size[a] < size[b]) [a, b] = [b, a];
    parent[b] = a;
    size[a] += size[b];
  }
  for (const edge of edges) connect(edge.left, edge.right);
  for (const group of [...groups, ...confirmedGroups]) {
    for (let j = 1; j < group.length; j++) connect(group[0], group[j]);
  }
  for (const edge of variantEdges) connect(edge.left, edge.right);
  for (let i = 0; i < parent.length; i++) parent[i] = root(i);
  const offsets = new Float64Array(nodes.length);
  function recenter(x: Float64Array) {
    offsets.fill(0);
    for (let i = 0; i < x.length; i++) offsets[parent[i]] += x[i] - prior[i];
    for (let i = 0; i < x.length; i++) x[i] -= offsets[parent[i]] / size[parent[i]];
  }
  recenter(u);

  function baseDerivatives() {
    // Match NumPy's separate left and right bincount reductions.
    gradient.fill(0);
    diagonal.fill(0);
    rightGradient.fill(0);
    rightDiagonal.fill(0);
    for (const { left, right, value } of edges) {
      const d = u[left] - u[right];
      const negLogP = Math.max(-d, 0) + Math.log1p(Math.exp(-Math.abs(d)));
      const p = Math.exp(-negLogP);
      gradient[left] += p - value;
      rightGradient[right] += p - value;
      // Twice the diagonal bounds each match's two-node Hessian.
      const curvature = 2 * p * (1 - p);
      diagonal[left] += curvature;
      rightDiagonal[right] += curvature;
    }
    for (let i = 0; i < u.length; i++) {
      gradient[i] = lambda * (u[i] - prior[i]) + (gradient[i] - rightGradient[i]);
      diagonal[i] = lambda + diagonal[i] + rightDiagonal[i];
    }
    if (variantEdges.length) {
      // NumPy reduces the springs separately, after the match contributions.
      varLeftGrad.fill(0);
      varRightGrad.fill(0);
      varLeftDiag.fill(0);
      varRightDiag.fill(0);
      for (const { left, right, weight } of variantEdges) {
        const vdiff = u[left] - u[right];
        const vforce = weight * vdiff;
        const vcurv = 2 * weight;
        varLeftGrad[left] += vforce;
        varRightGrad[right] += vforce;
        varLeftDiag[left] += vcurv;
        varRightDiag[right] += vcurv;
      }
      for (let i = 0; i < u.length; i++) {
        gradient[i] += varLeftGrad[i] - varRightGrad[i];
        diagonal[i] += varLeftDiag[i] + varRightDiag[i];
      }
    }
  }

  function addGroupDerivatives(groupList: number[][], prec: number) {
    for (const group of groupList) {
      let mean = 0;
      for (const i of group) mean += u[i];
      mean /= group.length;
      // The projection that subtracts the mean has largest eigenvalue one.
      for (const i of group) {
        gradient[i] += prec * (u[i] - mean);
        diagonal[i] += prec;
      }
    }
  }

  function shiftGroups(groupList: number[][]) {
    let change = 0;
    for (const group of groupList) {
      let gSum = 0, hSum = 0;
      for (const i of group) {
        gSum += gradient[i];
        hSum += diagonal[i];
      }
      const shift = Math.max(-2, Math.min(2, gSum / hSum));
      for (const i of group) u[i] -= shift;
      change = Math.max(change, Math.abs(shift));
    }
    recenter(u);
    return change;
  }

  for (let iteration = 0; iteration < BT_MAX_ITERATIONS; iteration++) {
    baseDerivatives();
    if (groups.length) addGroupDerivatives(groups, groupPrecision);
    if (confirmedGroups.length) addGroupDerivatives(confirmedGroups, confirmedPrecision);
    let change = 0, maxGrad = 0;
    for (let i = 0; i < u.length; i++) {
      maxGrad = Math.max(maxGrad, Math.abs(gradient[i]));
      const step = Math.max(-2, Math.min(2, gradient[i] / diagonal[i]));
      u[i] -= step;
      change = Math.max(change, Math.abs(step));
    }
    recenter(u);

    // A shared shift preserves its own group penalty, but overlapping groups
    // from the other family still contribute to the derivatives.
    if (groups.length) {
      baseDerivatives();
      if (confirmedGroups.length) addGroupDerivatives(confirmedGroups, confirmedPrecision);
      change = Math.max(change, shiftGroups(groups));
    }
    if (confirmedGroups.length) {
      baseDerivatives();
      if (groups.length) addGroupDerivatives(groups, groupPrecision);
      change = Math.max(change, shiftGroups(confirmedGroups));
    }
    if (change < 1e-7 && maxGrad < 1e-5) break;
  }
  nodes.forEach((item, i) => item.elo = u[i] * scale);
}

function countOutcome(left: ArenaItem, right: ArenaItem, value: number) {
  left.matches++;
  right.matches++;
  if (value === 0.5) {
    left.draws++;
    right.draws++;
  } else {
    (value ? left : right).wins++;
    (value ? right : left).losses++;
  }
}

export function validatePrior(priorStd: unknown): asserts priorStd is number {
  const precision = typeof priorStd === "number" ? (ELO_LOGIT_SCALE / priorStd) ** 2 : NaN;
  if (
    typeof priorStd !== "number" || !Number.isFinite(priorStd) || priorStd <= 0 ||
    !Number.isFinite(precision) || precision === 0
  ) {
    throw new HttpError(400, "Укажите положительное стандартное отклонение априорного рейтинга.");
  }
}

function validateGroupPrior(std: unknown) {
  if (std !== null && std !== 0) validatePrior(std);
}

function validateBtBounds(
  prior: number, group: number | null, count: number, maxElo: number,
  hasVariants = false, hasConfirmedGroups = false,
) {
  const precision = (ELO_LOGIT_SCALE / prior) ** 2 + (group ? (ELO_LOGIT_SCALE / group) ** 2 : 0) +
    (hasConfirmedGroups ? (ELO_LOGIT_SCALE / VARIANT_GROUP_PRIOR_STD) ** 2 : 0) +
    (group && hasVariants ? 2 * (ELO_LOGIT_SCALE / VARIANT_PRIOR_STD_MIN) ** 2 : 0);
  // Recentering can triple the initial magnitude. Each iteration has up to three
  // steps capped at 2, each followed by recentering. Bound differences and
  // whole-group derivative sums before a vote can enter the journal.
  const span = 6 * (maxElo / ELO_LOGIT_SCALE) + (hasConfirmedGroups ? 24 : 16) * BT_MAX_ITERATIONS;
  if (!Number.isFinite(Math.max(1, precision) * span * Math.max(1, count))) {
    throw new HttpError(400, "Слишком большой диапазон значений для расчёта BT-MAP.");
  }
}

export function recomputeArenaRatings(
  items: ArenaItem[],
  matches: ArenaMatch[],
  mode: ArenaRatingMode = "bt-map",
  priorStd = BT_PRIOR_STD,
  groupPriorStd: number | null = BT_GROUP_PRIOR_STD,
  variantPairs: readonly VariantPair[] = [],
  variantGroups: readonly (VariantGroup | readonly string[])[] = [],
  dismissedPairs: readonly [string, string][] = [],
) {
  validatePrior(priorStd);
  validateGroupPrior(groupPriorStd);
  if (mode === "bt-map") {
    const maxElo = items.reduce((max, row) => Math.max(max, Math.abs(row.init_elo), Math.abs(row.elo)), 0);
    validateBtBounds(
      priorStd, groupPriorStd, items.length, maxElo, variantPairs.length > 0, !!groupPriorStd && variantGroups.length > 0,
    );
  }
  const byMd5 = new Map<string, number>();
  for (let i = 0; i < items.length; i++) {
    const item = items[i];
    item.matches =
      item.wins =
      item.losses =
      item.draws =
        0;
    if (mode === "elo-replay") item.elo = item.init_elo;
    byMd5.set(item.md5, i);
  }
  const edges: Edge[] = [];
  // Imported journals can be out of order. Equal timestamps retain CSV order.
  const ordered = mode === "elo-replay"
    ? matches.toSorted((a, b) => ratingTime(a.timestamp) - ratingTime(b.timestamp))
    : matches;
  let activeMatches = 0;
  for (const match of ordered) {
    if (match.undone) continue;
    const a = byMd5.get(match.left_md5), b = byMd5.get(match.right_md5);
    if (a === undefined || b === undefined) continue;
    const left = items[a], right = items[b];
    if (left === right) throw new HttpError(409, "В журнале Арены некорректная пара.");
    const value = outcomeValue(match.outcome);
    if (mode === "elo-replay") {
      const delta = value - eloExpected(left.elo, right.elo);
      left.elo += adaptiveKFactor(left.matches) * delta;
      right.elo -= adaptiveKFactor(right.matches) * delta;
    } else {
      edges.push({ left: a, right: b, value });
    }
    activeMatches++;
    countOutcome(left, right, value);
  }
  const matchedIndices: number[] = [];
  for (let i = 0; i < items.length; i++) {
    if (items[i].matches) matchedIndices.push(i);
  }
  const activeItems = matchedIndices.length;
  const { indices, groups, confirmedGroups, activeVariants } = mode === "bt-map" && edges.length && groupPriorStd
    ? activeSprings(items, matchedIndices, byMd5, variantPairs, variantGroups, dismissedPairs)
    : { indices: matchedIndices, groups: [], confirmedGroups: [], activeVariants: [] };
  const springLinkedItems = indices.length - activeItems;
  // Match Python's reduction order across item and journal permutations.
  const hasSprings = groups.length > 0 || confirmedGroups.length > 0 || activeVariants.length > 0;
  if (hasSprings) indices.sort((a, b) => compareMd5(items[a].md5, items[b].md5));
  const local = new Int32Array(items.length).fill(-1);
  indices.forEach((i, j) => local[i] = j);
  if (edges.length) {
    for (const edge of edges) {
      edge.left = local[edge.left];
      edge.right = local[edge.right];
    }
    if (hasSprings) {
      // Python sorts outcomes lexically (draw, left, right).
      const order = [2, 0, 1];
      edges.sort((a, b) => a.left - b.left || a.right - b.right || order[2 * a.value] - order[2 * b.value]);
    }
    const toLocalGroups = (list: number[][]) =>
      list.map((group) => group.map((i) => local[i]).sort((a, b) => a - b)).sort((a, b) => a[0] - b[0]);
    const groupPrecision = groupPriorStd ? (ELO_LOGIT_SCALE / groupPriorStd) ** 2 : 0;
    const variantEdges = localVariantEdges(activeVariants, local, indices.length);
    fitBradleyTerry(
      indices.map((i) => items[i]), edges, priorStd, toLocalGroups(groups), groupPrecision,
      toLocalGroups(confirmedGroups), variantEdges,
    );
  }
  for (let i = 0; i < items.length; i++) {
    if (local[i] < 0) items[i].elo = items[i].init_elo;
  }
  return { scale: normalizeEloScores(items), activeItems, activeMatches, springLinkedItems };
}

export function choice<const T extends string>(value: unknown, allowed: readonly T[], field: string): T {
  if (typeof value !== "string" || !allowed.includes(value as T)) {
    throw new HttpError(400, `Проверьте поле ${field}.`);
  }
  return value as T;
}

export function arenaMetadata(row: Record<string, unknown>): Omit<ArenaInput, "elo" | "init_elo"> {
  const sha256 = row.sha256 ?? "", phash = row.phash ?? "";
  const normalize = (value: unknown) =>
    choice(typeof value === "string" ? value.trim().toLowerCase() : value, RATINGS, "rating");
  let rating = row.rating == null ? undefined : normalize(row.rating);
  if (Array.isArray(row.tags)) {
    for (const tag of row.tags) {
      if (tag?.category !== "rating") continue;
      const name = normalize(tag.name);
      if (rating != null && rating !== name) throw new HttpError(400, "Противоречивые рейтинги изображения.");
      rating = name;
    }
  }
  if (
    typeof sha256 !== "string" || (sha256 && !/^[a-f0-9]{64}$/i.test(sha256)) ||
    typeof phash !== "string" || (phash && !PHASH.test(phash))
  ) {
    throw new HttpError(400, "Проверьте SHA-256 и pHash изображения.");
  }
  let label = row.label ?? null;
  if (label === "") label = null;
  if (label === "1" || label === "0") label = Number(label);
  if (label !== null && label !== 0 && label !== 1) throw new HttpError(400, "Проверьте метку импорта.");
  return {
    ...identity(row.image_id, row.md5),
    gallery: choice(row.gallery, GALLERIES, "gallery"),
    sha256: sha256.toLowerCase(),
    phash: phash.toLowerCase(),
    rating: rating ?? "unknown",
    label,
    source: choice(row.source ?? "manual", SOURCES, "source"),
  };
}

function numeric(value: string, count = false) {
  const n = Number(value);
  if (!value.trim() || !Number.isFinite(n) || (count && (!Number.isSafeInteger(n) || n < 0))) {
    throw new Error();
  }
  return n;
}

function parseItem(row: Record<string, string>): ArenaItem {
  return {
    ...arenaMetadata(row),
    init_elo: numeric(row.init_elo),
    elo: numeric(row.elo),
    score: numeric(row.score),
    matches: numeric(row.matches, true),
    wins: numeric(row.wins, true),
    losses: numeric(row.losses, true),
    draws: numeric(row.draws, true),
    updated_at: row.updated_at,
  };
}

function parseMatch(row: Record<string, string>): ArenaMatch {
  const left = identity(row.left_image_id, row.left_md5), right = identity(row.right_image_id, row.right_md5);
  const undone = row.undone.toLowerCase();
  if (!row.match_id || left.md5 === right.md5 || !["", "0", "1", "true", "false"].includes(undone)) {
    throw new Error();
  }
  return {
    match_id: row.match_id,
    timestamp: row.timestamp,
    left_md5: left.md5,
    right_md5: right.md5,
    left_image_id: left.image_id,
    right_image_id: right.image_id,
    left_gallery: choice(row.left_gallery, GALLERIES, "left_gallery"),
    right_gallery: choice(row.right_gallery, GALLERIES, "right_gallery"),
    outcome: choice(row.outcome, OUTCOMES, "outcome"),
    left_elo_before: numeric(row.left_elo_before),
    right_elo_before: numeric(row.right_elo_before),
    left_elo_after: numeric(row.left_elo_after),
    right_elo_after: numeric(row.right_elo_after),
    k_factor: numeric(row.k_factor),
    mode: choice(row.mode, MATCH_MODES, "mode"),
    undone: undone === "1" || undone === "true",
  };
}

function revision(path: string) {
  const s = statSync(path, { bigint: true, throwIfNoEntry: false });
  return {
    key: s ? `${s.dev}:${s.ino}:${s.size}:${s.mtimeNs}:${s.ctimeNs}` : "",
    mtime: s?.mtimeNs ?? 0n,
    empty: !s?.size,
  };
}

export function readArenaVariants(path: string): VariantPair[] {
  try {
    const data = JSON.parse(Deno.readTextFileSync(path));
    if (
      !data || typeof data !== "object" || Array.isArray(data) ||
      data.version !== 1 || !Array.isArray(data.pairs)
    ) throw new Error();
    const pairs = new Map<string, VariantPair>();
    for (const entry of data.pairs) {
      if (!Array.isArray(entry) || entry.length !== 3) throw new Error();
      const a = checksum(entry[0]), b = checksum(entry[1]), sim = entry[2];
      if (typeof sim !== "number" || !Number.isFinite(sim) || sim > 1 + 1e-5) throw new Error();
      if (a === b || sim < VARIANT_MIN_SIMILARITY) continue;
      const [left, right] = a < b ? [a, b] : [b, a];
      const key = left + right, previous = pairs.get(key);
      if (!previous || sim > previous[2]) pairs.set(key, [left, right, Math.min(1, sim)]);
    }
    return [...pairs.values()].sort((a, b) => compareMd5(a[0], b[0]) || compareMd5(a[1], b[1]));
  } catch (error) {
    if (error instanceof Deno.errors.NotFound) return [];
    throw new HttpError(500, "Не удалось прочитать arena-variants.json.");
  }
}

function uniqueMd5s(values: unknown): string[] {
  if (!Array.isArray(values)) throw new HttpError(400, "Укажите список MD5.");
  return [...new Set(values.map(checksum))].sort(compareMd5);
}

function addDismissal(pairs: Map<string, [string, string]>, a: string, b: string) {
  if (a === b) return;
  if (a > b) [a, b] = [b, a];
  pairs.set(a + b, [a, b]);
}

function sortedDismissals(pairs: Map<string, [string, string]>) {
  return [...pairs.values()].sort((a, b) => compareMd5(a[0], b[0]) || compareMd5(a[1], b[1]));
}

export function readArenaVariantGroups(path: string): ArenaVariantGroupsData {
  try {
    const data = JSON.parse(Deno.readTextFileSync(path));
    if (
      !data || typeof data !== "object" || Array.isArray(data) || data.version !== 1 ||
      !Array.isArray(data.groups) || !Array.isArray(data.dismissed)
    ) throw new Error();
    const ids = new Set<string>(), assigned = new Set<string>();
    const groups: VariantGroup[] = [];
    for (const entry of data.groups) {
      if (!entry || typeof entry !== "object" || Array.isArray(entry)) throw new Error();
      const { id, updated_at = "" } = entry;
      if (typeof id !== "string" || !id || ids.has(id) || typeof updated_at !== "string") throw new Error();
      const primary_md5 = checksum(entry.primary_md5), members = uniqueMd5s(entry.members);
      if (members.length < 2 || !members.includes(primary_md5)) throw new Error();
      for (const md5 of members) {
        if (assigned.has(md5)) throw new Error();
        assigned.add(md5);
      }
      ids.add(id);
      groups.push({ id, primary_md5, members, updated_at });
    }
    const dismissed = new Map<string, [string, string]>();
    for (const pair of data.dismissed) {
      if (!Array.isArray(pair) || pair.length !== 2) throw new Error();
      addDismissal(dismissed, checksum(pair[0]), checksum(pair[1]));
    }
    return { groups, dismissed: sortedDismissals(dismissed) };
  } catch (error) {
    if (error instanceof Deno.errors.NotFound) return { groups: [], dismissed: [] };
    throw new HttpError(500, "Не удалось прочитать arena-variant-groups.json.");
  }
}

function writeArenaVariantGroups(path: string, data: ArenaVariantGroupsData) {
  overwrite(path, JSON.stringify({
    version: 1, updated_at: new Date().toISOString(), groups: data.groups, dismissed: data.dismissed,
  }));
}

function groupsByMember(groups: VariantGroup[]) {
  const byMember = new Map<string, VariantGroup>();
  for (const group of groups) {
    for (const md5 of group.members) byMember.set(md5, group);
  }
  return byMember;
}

function readValidationMd5s(path: string, items: ArenaItem[], variantGroups: readonly VariantGroup[]) {
  const excluded = new Set<string>();
  const samples: Pick<ArenaItem, "md5" | "phash">[] = [];
  try {
    const data = JSON.parse(Deno.readTextFileSync(path));
    if (!data || typeof data !== "object" || Array.isArray(data)) throw new Error();
    const { validation_md5s = [], validation_samples = [] } = data;
    if (!Array.isArray(validation_md5s) || !Array.isArray(validation_samples)) throw new Error();
    for (const md5 of validation_md5s) excluded.add(checksum(md5));
    for (const sample of validation_samples) {
      if (!Array.isArray(sample) || sample.length !== 2) throw new Error();
      const md5 = checksum(sample[0]), phash = sample[1];
      excluded.add(md5);
      if (phash === "") continue;
      if (!validPhash(phash)) throw new Error();
      samples.push({ md5, phash });
    }
  } catch (error) {
    if (error instanceof Deno.errors.NotFound) return excluded;
    throw new HttpError(500, "Не удалось прочитать arena-validation.json.");
  }
  if (!excluded.size) return excluded;
  // Use MD5 as the union-find node so copies with different pHashes stay connected.
  // Confirmed groups are disjoint, so each starts as a tree rooted at its primary.
  const parent = new Map<string, string>();
  for (const { primary_md5, members } of variantGroups) {
    for (const md5 of members) parent.set(md5, primary_md5);
  }
  function root(md5: string) {
    let next = parent.get(md5) ?? md5;
    while (next !== md5) {
      const grandparent = parent.get(next) ?? next;
      parent.set(md5, grandparent);
      md5 = next;
      next = grandparent;
    }
    return md5;
  }
  // Only components touching a validation sample or a variant can reach the holdout.
  const rows = [...items, ...samples], seeds: number[] = [];
  for (const [i, { md5 }] of rows.entries()) {
    if (excluded.has(md5) || parent.has(md5)) seeds.push(i);
  }
  for (const group of activePhashGroups(rows, seeds)) {
    const first = root(rows[group[0]].md5);
    for (const i of group) parent.set(root(rows[i].md5), first);
  }
  const heldOut = new Set(Array.from(excluded, root));
  for (const { md5 } of items) if (heldOut.has(root(md5))) excluded.add(md5);
  return excluded;
}

class ArenaCsv<T extends object> {
  private fields: (keyof T)[];
  private needsSeparator = false;
  private truncatedTail = false;

  constructor(
    readonly path: string,
    private columns: string,
    private parse: (row: Record<string, string>) => T,
  ) {
    this.fields = columns.split(",") as (keyof T)[];
  }

  read(journal = false): T[] {
    this.truncatedTail = false;
    let text = Deno.readTextFileSync(this.path).replace(/^\uFEFF/, "");
    this.needsSeparator = !/[\r\n]$/.test(text);
    if (journal && this.needsSeparator) {
      // Appended records contain no quoted newlines. A process killed in a
      // short write may leave a prefix of the final record. Keep complete
      // unterminated CSV records from external writers.
      const end = Math.max(text.lastIndexOf("\n"), text.lastIndexOf("\r")) + 1;
      const tail = text.slice(end);
      if (end && tail.split(",").length < this.fields.length) {
        text = text.slice(0, end);
        this.truncatedTail = true;
        this.needsSeparator = false;
      }
    }
    const [header, ...rows] = csv(text);
    if (header?.join(",") !== this.columns) {
      throw new HttpError(500, `Не удалось прочитать заголовок ${basename(this.path)}.`);
    }
    return rows.map((cells, i) => {
      try {
        if (cells.length !== header.length) throw new Error();
        return this.parse(Object.fromEntries(header.map((name, j) => [name, cells[j]])));
      } catch {
        throw new HttpError(500, `Некорректная строка ${i + 2} в ${basename(this.path)}.`);
      }
    });
  }

  repairTail(rows: T[]) {
    if (this.truncatedTail) this.write(rows);
  }

  private line(row: T) {
    return this.fields.map((key) => {
      const value = row[key];
      const field = typeof value === "boolean" ? String(Number(value)) : String(value ?? "");
      return /[",\r\n]/.test(field) ? `"${field.replaceAll('"', '""')}"` : field;
    }).join(",");
  }

  write(rows: T[]) {
    overwrite(this.path, [this.columns, ...rows.map((row) => this.line(row)), ""].join("\r\n"));
    this.needsSeparator = this.truncatedTail = false;
  }

  append(row: T, empty: boolean) {
    if (empty) return this.write([row]);
    const line = (this.needsSeparator ? "\r\n" : "") + this.line(row) + "\r\n";
    const bytes = new TextEncoder().encode(line);
    using file = Deno.openSync(this.path, { write: true, create: true, append: true });
    for (let offset = 0; offset < bytes.length;) offset += file.writeSync(bytes.subarray(offset));
    file.syncSync();
    this.needsSeparator = false;
  }
}

export interface ArenaFilters {
  source?: ArenaSource | "all";
  gallery?: ArenaGallery | "all";
  rating?: ArenaRating | "all";
  label?: "all" | "1" | "0" | "unlabelled" | 0 | 1;
  allowedMd5s?: ReadonlySet<string>;
  played_only?: boolean;
}

export function filterItems(items: ArenaItem[], opts: ArenaFilters) {
  return items.filter((item) =>
    (!opts.allowedMd5s || opts.allowedMd5s.has(item.md5)) &&
    (!opts.played_only || item.matches > 0) &&
    (!opts.source || opts.source === "all" || item.source === opts.source) &&
    (!opts.gallery || opts.gallery === "all" || item.gallery === opts.gallery) &&
    (!opts.rating || opts.rating === "all" || item.rating === opts.rating) &&
    (opts.label === undefined || opts.label === "all" ||
      (opts.label === "unlabelled" ? item.label === null : item.label === Number(opts.label)))
  );
}

export const SORT_FIELDS = [
  "elo",
  "score",
  "matches",
  "wins",
  "losses",
  "draws",
  "init_elo",
  "updated_at",
] as const;

export const CHAIN_SORTS = [
  "size_desc",
  "size_asc",
  "matches_desc",
  "top_elo_desc",
  "recent_desc",
] as const;

export type ChainSort = typeof CHAIN_SORTS[number];

export interface ChainsOptions extends ArenaFilters {
  sfw?: boolean;
  sort?: ChainSort;
  min_size?: number;
  q?: string;
  limit?: number;
  offset?: number;
  preview_limit?: number;
}

interface RawChain {
  id: string;
  nodes: ArenaItem[];
  edges: ArenaMatch[];
  degrees: Map<string, number>;
  size: number;
  matches_count: number;
  cycles: number;
  min_elo: number;
  max_elo: number;
  span_elo: number;
  last_match_at: string;
}

function buildMatchChains(items: readonly ArenaItem[], matches: readonly ArenaMatch[], sfw = false): RawChain[] {
  const byMd5 = new Map<string, ArenaItem>();
  for (const item of items) {
    if (sfw && item.rating !== "general") continue;
    byMd5.set(item.md5, item);
  }
  const adj = new Map<string, ArenaMatch[]>();
  for (const match of matches) {
    if (match.undone) continue;
    if (!byMd5.has(match.left_md5) || !byMd5.has(match.right_md5)) continue;
    if (match.left_md5 === match.right_md5) continue;
    let leftList = adj.get(match.left_md5);
    if (!leftList) adj.set(match.left_md5, leftList = []);
    leftList.push(match);
    let rightList = adj.get(match.right_md5);
    if (!rightList) adj.set(match.right_md5, rightList = []);
    rightList.push(match);
  }
  const visited = new Set<string>();
  const chains: RawChain[] = [];
  for (const startMd5 of adj.keys()) {
    if (visited.has(startMd5)) continue;
    const queue = [startMd5];
    visited.add(startMd5);
    const nodes: ArenaItem[] = [];
    const seenMatches = new Set<string>();
    const edges: ArenaMatch[] = [];
    const degrees = new Map<string, number>();
    let minMd5 = startMd5;
    for (let head = 0; head < queue.length; head++) {
      const md5 = queue[head];
      if (md5 < minMd5) minMd5 = md5;
      const item = byMd5.get(md5)!;
      nodes.push(item);
      const incident = adj.get(md5)!;
      degrees.set(md5, incident.length);
      for (const match of incident) {
        if (!seenMatches.has(match.match_id)) {
          seenMatches.add(match.match_id);
          edges.push(match);
        }
        const other = match.left_md5 === md5 ? match.right_md5 : match.left_md5;
        if (!visited.has(other)) {
          visited.add(other);
          queue.push(other);
        }
      }
    }
    nodes.sort((a, b) => (b.elo !== a.elo ? b.elo - a.elo : a.md5.localeCompare(b.md5)));
    edges.sort((a, b) => (b.timestamp !== a.timestamp ? b.timestamp.localeCompare(a.timestamp) : a.match_id.localeCompare(b.match_id)));
    const max_elo = nodes[0].elo;
    const min_elo = nodes[nodes.length - 1].elo;
    chains.push({
      id: minMd5,
      nodes,
      edges,
      degrees,
      size: nodes.length,
      matches_count: edges.length,
      cycles: Math.max(0, edges.length - (nodes.length - 1)),
      min_elo,
      max_elo,
      span_elo: max_elo - min_elo,
      last_match_at: edges[0]?.timestamp ?? "",
    });
  }
  return chains;
}

interface LeaderboardOptions extends ArenaFilters {
  collapse_variants?: boolean;
  sort?: typeof SORT_FIELDS[number];
  conflictScores?: ReadonlyMap<string, number>;
  order?: "asc" | "desc";
  offset?: number;
  limit?: number;
  page?: number;
  q?: string;
}

type LeaderboardItem = ArenaItem & { variant_count?: number; variant_group_id?: string };

function collapseVariants(rows: ArenaItem[], groups: VariantGroup[]): LeaderboardItem[] {
  const byMember = groupsByMember(groups);
  const representatives = new Map<string, Required<LeaderboardItem>>();
  const result: LeaderboardItem[] = [];
  for (const item of rows) {
    const group = byMember.get(item.md5);
    if (!group) {
      result.push(item);
      continue;
    }
    // Reserve the first visible rank, even if the primary appears later.
    const previous = representatives.get(group.id);
    if (!previous) {
      const representative = { ...item, variant_count: 1, variant_group_id: group.id };
      representatives.set(group.id, representative);
      result.push(representative);
    } else {
      if (item.md5 === group.primary_md5) Object.assign(previous, item);
      previous.variant_count++;
    }
  }
  return result;
}

function changes(item: ArenaItem) {
  const { md5, elo: elo_before, score: score_before } = item;
  return () => ({
    md5,
    elo_before,
    elo_after: item.elo,
    delta_elo: item.elo - elo_before,
    score_before,
    score_after: item.score,
    delta_score: item.score - score_before,
    matches: item.matches,
  });
}

interface Vote {
  pendingItems?: readonly ArenaItem[];
  sfw?: boolean;
  matchId?: string;
  leftMd5: string;
  rightMd5: string;
  outcome: ArenaOutcome;
  mode: ArenaMatchMode;
  ratingMode?: ArenaRatingMode;
  priorStd?: number;
  groupPriorStd?: number | null;
}

interface UpsertOptions {
  insertOnly?: boolean;
  overwrite?: boolean;
  priorStd?: number;
  groupPriorStd?: number | null;
  sfw?: boolean;
}

interface ArenaMeta {
  rating_mode: ArenaRatingMode;
  prior_std: number;
  group_prior_std?: number | null;
  pending_bt_matches: number;
  last_recomputed_match_id: string | null;
  updated_at: string;
}

function readMeta(path: string, count: number, maxElo: number) {
  const text = Deno.readTextFileSync(path);
  try {
    // Older Web checkpoints recorded the mode but omitted the prior.
    const meta: Omit<ArenaMeta, "prior_std"> & { prior_std?: number } = JSON.parse(text);
    if (
      !meta || !RATING_MODES.includes(meta.rating_mode) ||
      !Number.isSafeInteger(meta.pending_bt_matches) || meta.pending_bt_matches < 0 ||
      (meta.last_recomputed_match_id !== null &&
        (typeof meta.last_recomputed_match_id !== "string" || !meta.last_recomputed_match_id.trim())) ||
      typeof meta.updated_at !== "string" || !meta.updated_at.trim()
    ) throw new Error("Некорректная структура файла.");
    if (meta.prior_std !== undefined) validatePrior(meta.prior_std);
    else console.warn("В arena-meta.json нет prior_std. Пересчитываю рейтинги со стандартным значением.");
    if (meta.group_prior_std !== undefined) validateGroupPrior(meta.group_prior_std);
    if (meta.rating_mode === "bt-map") {
      const group = meta.group_prior_std === undefined ? BT_GROUP_PRIOR_STD : meta.group_prior_std;
      validateBtBounds(meta.prior_std ?? BT_PRIOR_STD, group, count, maxElo);
    }
    return meta;
  } catch {
    console.warn("Не удалось прочитать arena-meta.json. Восстанавливаю рейтинги из CSV.");
    return undefined;
  }
}

function localDay(date: Date) {
  return date.getFullYear() * 10000 + (date.getMonth() + 1) * 100 + date.getDate();
}

function activeMatch(match: ArenaMatch, items: Map<string, ArenaItem>) {
  return !match.undone && items.has(match.left_md5) && items.has(match.right_md5);
}

function generalMatch(match: ArenaMatch, items: Map<string, ArenaItem>) {
  return items.get(match.left_md5)?.rating === "general" && items.get(match.right_md5)?.rating === "general";
}

function checkUndo(match: ArenaMatch | undefined, items: Map<string, ArenaItem>, expected?: string, sfw = false) {
  if (sfw && match) assertSfwAllowed(generalMatch(match, items), true);
  if (expected !== undefined && match?.match_id !== expected) {
    throw new HttpError(409, "Последний бой изменился в другой вкладке. Обновите состояние.");
  }
}

type Change = ReturnType<ReturnType<typeof changes>>;
type Recorded = { match: ArenaMatch; left?: Change; right?: Change };

export class ArenaStore {
  private readonly items: ArenaCsv<ArenaItem>;
  private readonly matches: ArenaCsv<ArenaMatch>;
  private readonly lockPath: string;
  private readonly metaPath: string;
  private readonly validationPath: string;
  private validationCache?: { key: string; md5s: Set<string> };
  private readonly variantsPath: string;
  private variantsCache?: { key: string; pairs: readonly VariantPair[] };
  private readonly variantGroupsPath: string;
  private variantGroupsCache?: { key: string; data: ArenaVariantGroupsData };
  private cachedRevision?: ReturnType<ArenaStore["revisions"]>;
  private itemsCache: ArenaItem[] = [];
  private matchesCache: ArenaMatch[] = [];
  private byMd5 = new Map<string, ArenaItem>();
  private byId = new Map<string, Recorded>();
  private eloScale = eloScale([]).scale;
  private pendingBtMatches = 0;
  private dirtyItems = false;
  private ratingMode: ArenaRatingMode = "bt-map";
  private priorStd = BT_PRIOR_STD;
  private maxPriorElo = 0;
  private groupPriorStd: number | null = BT_GROUP_PRIOR_STD;
  private lastRecomputedMatchId: string | null = null;
  private lastMatch?: ArenaMatch;
  private activeMatches = 0;
  private comparedItems = 0;
  private springLinkedItems = 0;
  private bySource = { import_dataset: 0, inbox: 0, manual: 0 };
  private daily = new Map<number, number>();

  constructor(directory: string, readonly autoFlushInterval = BT_AUTO_FLUSH_INTERVAL) {
    if (!Number.isSafeInteger(autoFlushInterval) || autoFlushInterval < 1) {
      throw new RangeError("Некорректный интервал пересчёта Арены.");
    }
    Deno.mkdirSync(directory, { recursive: true });
    this.items = new ArenaCsv(join(directory, "arena-items.csv"), ARENA_ITEMS_COLUMNS, parseItem);
    this.matches = new ArenaCsv(join(directory, "arena-matches.csv"), ARENA_MATCHES_COLUMNS, parseMatch);
    this.lockPath = join(directory, "arena.lock");
    this.metaPath = join(directory, "arena-meta.json");
    this.validationPath = join(directory, "arena-validation.json");
    this.variantsPath = join(directory, ARENA_VARIANTS_FILENAME);
    this.variantGroupsPath = join(directory, ARENA_VARIANT_GROUPS_FILENAME);
    using _lock = this.lock();
  }

  private revisions() {
    const items = revision(this.items.path), matches = revision(this.matches.path);
    const meta = revision(this.metaPath), variants = revision(this.variantsPath);
    const variantGroups = revision(this.variantGroupsPath);
    const key = [items.key, matches.key, meta.key, variants.key, variantGroups.key].join("|");
    return { items, matches, meta, variants, variantGroups, key };
  }

  // Reads may have to repair a stale checkpoint. Hold one exclusive lock from
  // revision check through recovery and any subsequent mutation or snapshot.
  private lock(expectedMatchId?: string, sfwUndo = false) {
    const file = Deno.openSync(this.lockPath, { create: true, write: true, mode: 0o600 });
    try {
      file.lockSync(true);
      const rev = this.revisions();
      if (this.cachedRevision?.key !== rev.key) this.reload(rev, expectedMatchId, sfwUndo);
      else checkUndo(this.lastMatch, this.byMd5, expectedMatchId, sfwUndo);
      return file;
    } catch (error) {
      file.close();
      throw error;
    }
  }

  private reload(rev: ReturnType<ArenaStore["revisions"]>, expectedMatchId?: string, sfwUndo = false) {
    const matches = rev.matches.empty ? [] : this.matches.read(true);
    const items = rev.items.key ? this.items.read() : [];
    const byMd5 = new Map<string, ArenaItem>();
    let maxElo = 0;
    for (const item of items) {
      if (byMd5.has(item.md5)) {
        throw new HttpError(500, "Повторяющийся MD5 в arena-items.csv.");
      }
      byMd5.set(item.md5, item);
      maxElo = Math.max(maxElo, Math.abs(item.init_elo));
    }
    checkUndo(matches.findLast(m => activeMatch(m, byMd5)), byMd5, expectedMatchId, sfwUndo);
    const meta = rev.meta.key ? readMeta(this.metaPath, items.length, maxElo) : undefined;
    const itemsChanged = this.cachedRevision && this.cachedRevision.items.key !== rev.items.key;
    this.cachedRevision = undefined;
    this.ratingMode = meta?.rating_mode ?? "bt-map";
    this.priorStd = meta?.prior_std ?? BT_PRIOR_STD;
    this.groupPriorStd = meta?.group_prior_std === undefined ? BT_GROUP_PRIOR_STD : meta.group_prior_std;
    if (!rev.matches.empty) this.matches.repairTail(matches);
    this.itemsCache = items;
    this.matchesCache = matches;
    this.byMd5 = byMd5;
    this.byId = new Map(matches.map((match) => [match.match_id, { match }]));
    this.indexCounters();
    this.lastRecomputedMatchId = meta?.last_recomputed_match_id ?? null;
    this.pendingBtMatches = meta?.pending_bt_matches ?? 0;
    const recorded = items.reduce((n, item) => n + item.matches, 0) / 2;
    if (matches.length === 0 && (recorded > 0 || this.pendingBtMatches > 0 || this.lastRecomputedMatchId !== null)) {
      throw new HttpError(
        500,
        "Журнал матчей arena-matches.csv отсутствует или пуст, но в arena-items.csv / arena-meta.json есть сыгранные матчи.",
      );
    }
    // A Python checkpoint may replace the items while the journal has a newer
    // mtime. Still detect edits to the journal alone, even with unchanged IDs.
    const newerJournal = rev.matches.mtime > rev.items.mtime &&
      !(meta && (itemsChanged || rev.meta.mtime >= rev.matches.mtime));
    this.dirtyItems =
      (!!rev.meta.key && (meta?.prior_std === undefined || meta?.group_prior_std === undefined)) ||
      this.pendingBtMatches > 0 ||
      newerJournal ||
      recorded !== this.activeMatches ||
      (!!meta && this.lastRecomputedMatchId !== (this.lastMatch?.match_id ?? null));
    if (this.dirtyItems) {
      // The journal is durable before the sidecar. Its tail or counts
      // can reveal an interrupted vote even if the sidecar is still clean.
      for (const match of matches) {
        if (!activeMatch(match, this.byMd5)) continue;
        for (const md5 of [match.left_md5, match.right_md5]) {
          const item = this.byMd5.get(md5);
          if (item && ratingTime(match.timestamp) > ratingTime(item.updated_at)) {
            item.updated_at = match.timestamp;
          }
        }
      }
      this.rebuild();
    } else {
      this.eloScale = eloScale(items).scale;
      this.springLinkedItems = this.computeSpringLinkedItems();
      this.lastRecomputedMatchId = this.lastMatch?.match_id ?? null;
      this.cachedRevision = this.revisions();
    }
  }

  private readVariantsLocked(): readonly VariantPair[] {
    const key = revision(this.variantsPath).key;
    if (this.variantsCache?.key !== key) {
      this.variantsCache = { key, pairs: readArenaVariants(this.variantsPath) };
    }
    return this.variantsCache.pairs;
  }

  readVariants(): readonly VariantPair[] {
    using _lock = this.lock();
    return this.readVariantsLocked();
  }

  private readVariantGroupsLocked(): ArenaVariantGroupsData {
    const key = revision(this.variantGroupsPath).key;
    if (this.variantGroupsCache?.key !== key) {
      this.variantGroupsCache = { key, data: readArenaVariantGroups(this.variantGroupsPath) };
    }
    return this.variantGroupsCache.data;
  }

  readVariantGroups(): ArenaVariantGroupsData {
    using _lock = this.lock();
    return structuredClone(this.readVariantGroupsLocked());
  }

  private saveVariantGroupsLocked(data: ArenaVariantGroupsData) {
    writeArenaVariantGroups(this.variantGroupsPath, data);
    this.variantGroupsCache = undefined;
  }

  private checkVariantMembers(members: string[], sfw: boolean, excluded = false) {
    if (members.length > 64 || (!excluded && members.length < 2)) {
      throw new HttpError(400, excluded ? "Можно исключить до 64 изображений." : "Выберите от 2 до 64 изображений.");
    }
    for (const md5 of members) {
      const item = this.byMd5.get(md5);
      if (!item) throw new HttpError(404, "Изображение не найдено в Арене.");
      assertSfwAllowed(item.rating === "general", sfw);
    }
  }

  private checkGroupSfw(group: VariantGroup, sfw: boolean) {
    if (sfw) assertSfwAllowed(group.members.every((md5) => this.byMd5.get(md5)?.rating === "general"), sfw);
  }

  private bestVariant(members: string[], preferPlayed = false) {
    // Members are in MD5 order, so equal ratings keep the smallest MD5.
    const played = preferPlayed ? members.filter((md5) => this.byMd5.get(md5)?.matches) : [];
    const candidates = played.length ? played : members;
    const elo = (md5: string) => this.byMd5.get(md5)?.elo ?? -Infinity;
    return candidates.reduce((best, md5) => elo(md5) > elo(best) ? md5 : best);
  }

  private detachVariants(group: VariantGroup, removing: Set<string>): VariantGroup[] {
    const members = group.members.filter((md5) => !removing.has(md5));
    if (members.length === group.members.length) return [group];
    if (members.length < 2) return [];
    const primary_md5 = removing.has(group.primary_md5) ? this.bestVariant(members) : group.primary_md5;
    return [{ ...group, members, primary_md5, updated_at: new Date().toISOString() }];
  }

  confirmVariantGroup(input: {
    members: string[];
    primaryMd5?: string;
    excludedMd5s?: string[];
    sfw?: boolean;
  }): { group: VariantGroup; state: ReturnType<ArenaStore["stats"]> } {
    using _lock = this.lock();
    const sfw = !!input.sfw;
    const members = uniqueMd5s(input.members), memberSet = new Set(members);
    this.checkVariantMembers(members, sfw);
    const excluded = uniqueMd5s(input.excludedMd5s ?? []).filter((md5) => !memberSet.has(md5));
    this.checkVariantMembers(excluded, sfw, true);
    const primary_md5 = input.primaryMd5 === undefined ? this.bestVariant(members, true) : checksum(input.primaryMd5);
    if (!memberSet.has(primary_md5)) throw new HttpError(400, "Основное изображение должно входить в группу.");

    const vg = this.readVariantGroupsLocked();
    if (sfw) {
      for (const existing of vg.groups) {
        if (existing.members.some((md5) => memberSet.has(md5))) this.checkGroupSfw(existing, sfw);
      }
    }
    const groups = vg.groups.flatMap((group) => this.detachVariants(group, memberSet));
    const group = {
      id: "vg_" + crypto.randomUUID().slice(0, 12), primary_md5, members, updated_at: new Date().toISOString(),
    };
    groups.push(group);
    const dismissed = new Map<string, [string, string]>();
    for (const [a, b] of vg.dismissed) {
      if (!memberSet.has(a) || !memberSet.has(b)) addDismissal(dismissed, a, b);
    }
    for (const kept of members) {
      for (const other of excluded) addDismissal(dismissed, kept, other);
    }
    this.saveVariantGroupsLocked({ groups, dismissed: sortedDismissals(dismissed) });
    this.rebuild();
    return { group: { ...group, members: [...members] }, state: this.statsLocked(sfw) };
  }

  dismissVariantPairs(md5s: string[], sfw = false): {
    dismissed_added: number;
    state: ReturnType<ArenaStore["stats"]>;
  } {
    using _lock = this.lock();
    const unique = uniqueMd5s(md5s);
    this.checkVariantMembers(unique, sfw);
    const vg = this.readVariantGroupsLocked(), byMember = groupsByMember(vg.groups);
    const dismissed = new Map<string, [string, string]>();
    for (const [a, b] of vg.dismissed) addDismissal(dismissed, a, b);
    for (let i = 0; i < unique.length; i++) {
      const group = byMember.get(unique[i]);
      for (let j = i + 1; j < unique.length; j++) {
        if (group && group === byMember.get(unique[j])) continue;
        addDismissal(dismissed, unique[i], unique[j]);
      }
    }
    const dismissed_added = dismissed.size - vg.dismissed.length;
    if (dismissed_added) {
      this.saveVariantGroupsLocked({ groups: vg.groups, dismissed: sortedDismissals(dismissed) });
      this.rebuild();
    }
    return { dismissed_added, state: this.statsLocked(sfw) };
  }

  ungroupVariants(input: { groupId?: string; md5?: string; sfw?: boolean }): {
    removed: boolean;
    state: ReturnType<ArenaStore["stats"]>;
  } {
    using _lock = this.lock();
    const sfw = !!input.sfw, md5 = input.md5 === undefined ? undefined : checksum(input.md5);
    if (!input.groupId && !md5) throw new HttpError(400, "Укажите группу или MD5 изображения.");
    const vg = this.readVariantGroupsLocked();
    const target = vg.groups.find((group) =>
      (!input.groupId || group.id === input.groupId) && (!md5 || group.members.includes(md5))
    );
    if (!target) return { removed: false, state: this.statsLocked(sfw) };
    this.checkGroupSfw(target, sfw);
    const remaining = md5 ? this.detachVariants(target, new Set([md5])) : [];
    const groups = vg.groups.flatMap((group) => group === target ? remaining : [group]);
    this.saveVariantGroupsLocked({ groups, dismissed: vg.dismissed });
    this.rebuild();
    return { removed: true, state: this.statsLocked(sfw) };
  }

  setVariantPrimary(groupId: string, primaryMd5: string, sfw = false): { group: VariantGroup } {
    using _lock = this.lock();
    const primary_md5 = checksum(primaryMd5), vg = this.readVariantGroupsLocked();
    const target = vg.groups.find((group) => group.id === groupId);
    if (!target) throw new HttpError(404, "Группа вариантов не найдена.");
    if (!target.members.includes(primary_md5)) throw new HttpError(400, "Основное изображение должно входить в группу.");
    this.checkGroupSfw(target, sfw);
    const updated = { ...target, primary_md5, updated_at: new Date().toISOString() };
    const groups = vg.groups.map((group) => group === target ? updated : group);
    this.saveVariantGroupsLocked({ groups, dismissed: vg.dismissed });
    this.cachedRevision = this.revisions();
    return { group: { ...updated, members: [...updated.members] } };
  }

  private computeSpringLinkedItems() {
    if (this.ratingMode !== "bt-map" || !this.groupPriorStd || !this.comparedItems) return 0;
    const matched: number[] = [];
    const variants = this.readVariantsLocked(), vg = this.readVariantGroupsLocked();
    const needIndex = variants.length || vg.groups.length || vg.dismissed.length;
    const byMd5 = new Map<string, number>();
    for (let i = 0; i < this.itemsCache.length; i++) {
      if (this.itemsCache[i].matches) matched.push(i);
      if (needIndex) byMd5.set(this.itemsCache[i].md5, i);
    }
    const { indices } = activeSprings(this.itemsCache, matched, byMd5, variants, vg.groups, vg.dismissed, false);
    return indices.length - matched.length;
  }

  private countMatch(match: ArenaMatch) {
    this.lastMatch = match;
    this.activeMatches++;
    const day = localDay(new Date(ratingTime(match.timestamp)));
    this.daily.set(day, (this.daily.get(day) ?? 0) + 1);
  }

  private indexCounters() {
    this.lastMatch = undefined;
    this.activeMatches = this.comparedItems = 0;
    this.bySource = { import_dataset: 0, inbox: 0, manual: 0 };
    this.maxPriorElo = 0;
    this.daily.clear();
    for (const item of this.itemsCache) {
      this.bySource[item.source]++;
      this.maxPriorElo = Math.max(this.maxPriorElo, Math.abs(item.init_elo));
      if (item.matches) this.comparedItems++;
    }
    for (const match of this.matchesCache) if (activeMatch(match, this.byMd5)) this.countMatch(match);
  }

  private counters(sfw: boolean) {
    const last = this.lastMatch;
    const visible = last && (!sfw || generalMatch(last, this.byMd5));
    return {
      sfw,
      items_count: this.itemsCache.length,
      active_matches: this.activeMatches,
      total_matches: this.matchesCache.length,
      compared_items: this.comparedItems,
      spring_linked_items: this.springLinkedItems,
      by_source: { ...this.bySource },
      can_undo: !!visible,
      last_match: visible ? { ...last } : null,
      rating_mode: this.ratingMode,
      prior_std: this.priorStd,
      group_prior_std: this.groupPriorStd,
      today_matches: this.daily.get(localDay(new Date())) ?? 0,
      daily_goal: 100,
      pending_bt_matches: this.pendingBtMatches,
    };
  }

  private saveMeta() {
    const meta: ArenaMeta = {
      rating_mode: this.ratingMode,
      prior_std: this.priorStd,
      group_prior_std: this.groupPriorStd,
      pending_bt_matches: this.pendingBtMatches,
      last_recomputed_match_id: this.lastRecomputedMatchId,
      updated_at: new Date().toISOString(),
    };
    overwrite(this.metaPath, JSON.stringify(meta));
    this.cachedRevision = this.revisions();
  }

  private rebuild(mode = this.ratingMode, priorStd = this.priorStd, groupPriorStd = this.groupPriorStd) {
    this.cachedRevision = undefined;
    // Live votes have provisional Elo updates that journal recovery never saw.
    // Start both checkpoint paths at the priors so stopping tolerances cannot cause drift.
    if (mode === "bt-map") {
      for (const item of this.itemsCache) item.elo = item.init_elo;
    }
    const useSprings = mode === "bt-map" && groupPriorStd;
    const variantPairs = useSprings ? this.readVariantsLocked() : [];
    const vg = useSprings ? this.readVariantGroupsLocked() : { groups: [], dismissed: [] };
    const result = recomputeArenaRatings(
      this.itemsCache, this.matchesCache, mode, priorStd, groupPriorStd, variantPairs, vg.groups, vg.dismissed,
    );
    this.items.write(this.itemsCache);
    this.eloScale = result.scale;
    this.springLinkedItems = result.springLinkedItems;
    this.ratingMode = mode;
    this.priorStd = priorStd;
    this.groupPriorStd = groupPriorStd;
    this.indexCounters();
    this.lastRecomputedMatchId = this.lastMatch?.match_id ?? null;
    this.pendingBtMatches = 0;
    this.dirtyItems = false;
    this.saveMeta();
    return result;
  }

  flush(ratingMode?: ArenaRatingMode, priorStd?: number, groupPriorStd?: number | null) {
    using _lock = this.lock();
    if (this.dirtyItems || this.pendingBtMatches) this.rebuild(ratingMode, priorStd, groupPriorStd);
  }

  readSnapshot({ withValidation = false, extraItems = [] }: {
    withValidation?: boolean;
    extraItems?: readonly ArenaItem[];
  } = {}) {
    using _lock = this.lock();
    const extras = extraItems.filter((item) => !this.byMd5.has(item.md5));
    const items = extras.length ? [...this.itemsCache, ...extras] : this.itemsCache;
    let validationMd5s: Set<string> | undefined;
    if (withValidation && extras.length) {
      validationMd5s = readValidationMd5s(this.validationPath, items, this.readVariantGroupsLocked().groups);
    } else if (withValidation) {
      const rev = this.cachedRevision!;
      const key = `${rev.items.key}|${rev.variantGroups.key}|${revision(this.validationPath).key}`;
      if (this.validationCache?.key !== key) {
        const md5s = readValidationMd5s(this.validationPath, items, this.readVariantGroupsLocked().groups);
        this.validationCache = { key, md5s };
      }
      validationMd5s = new Set(this.validationCache.md5s);
    }
    return {
      items: items.map((item) => ({ ...item })),
      matches: this.matchesCache.map((match) => ({ ...match })),
      centerElo: this.eloScale.center,
      priorStd: this.priorStd,
      validationMd5s,
    };
  }

  ratingByMd5(md5: string): string | undefined {
    using _lock = this.lock();
    return this.byMd5.get(md5.toLowerCase())?.rating;
  }

  itemByMd5(md5: string): ArenaItem | undefined {
    using _lock = this.lock();
    const row = this.byMd5.get(md5.toLowerCase());
    return row ? { ...row } : undefined;
  }

  readItems() {
    using _lock = this.lock();
    return this.itemsCache.map((item) => ({ ...item }));
  }
  readMatches() {
    using _lock = this.lock();
    return this.matchesCache.map((match) => ({ ...match }));
  }

  private voteResult({ match, left, right }: Recorded, sfw: boolean) {
    // Older CSV rows only store Elo. Project those historical endpoints onto
    // the current scale on a retry after a restart.
    const change = (md5: string, before: number, after: number) => {
      const score_before = scoreFor(before, this.eloScale), score_after = scoreFor(after, this.eloScale);
      return {
        md5,
        elo_before: before,
        elo_after: after,
        delta_elo: after - before,
        score_before,
        score_after,
        delta_score: score_after - score_before,
        matches: this.byMd5.get(md5)?.matches ?? 0,
      };
    };
    return {
      match: { ...match },
      left: left ? { ...left } : change(match.left_md5, match.left_elo_before, match.left_elo_after),
      right: right ? { ...right } : change(match.right_md5, match.right_elo_before, match.right_elo_after),
      state: this.counters(sfw),
    };
  }

  private validateJournalPriors(
    mode = this.ratingMode, prior = this.priorStd, group = this.groupPriorStd,
    pendingItems: readonly ArenaItem[] = [],
  ) {
    validatePrior(prior);
    validateGroupPrior(group);
    if (mode === "bt-map") {
      const hasVariants = !!group && this.readVariantsLocked().length > 0;
      const hasConfirmedGroups = !!group && this.readVariantGroupsLocked().groups.length > 0;
      const maxElo = pendingItems.reduce((max, row) => Math.max(max, Math.abs(row.init_elo)), this.maxPriorElo);
      validateBtBounds(
        prior, group, this.itemsCache.length + pendingItems.length, maxElo, hasVariants, hasConfirmedGroups,
      );
    }
  }

  recordVote({
    leftMd5, rightMd5, outcome, mode, ratingMode, priorStd, groupPriorStd, matchId, sfw = false, pendingItems = [],
  }: Vote) {
    using _lock = this.lock();
    leftMd5 = checksum(leftMd5);
    rightMd5 = checksum(rightMd5);
    let left = this.byMd5.get(leftMd5), right = this.byMd5.get(rightMd5);
    const pendingLeft = left ? undefined : pendingItems.find((item) => item.md5 === leftMd5);
    const pendingRight = right ? undefined : pendingItems.find((item) => item.md5 === rightMd5);
    left ??= pendingLeft;
    right ??= pendingRight;
    assertSfwAllowed(left?.rating === "general" && right?.rating === "general", sfw);
    if (leftMd5 === rightMd5) throw new HttpError(400, "Нельзя сравнивать изображение с самим собой.");
    if (!left || !right) throw new HttpError(404, "Изображение не найдено в Арене.");
    if (matchId !== undefined) {
      if (!/^[a-zA-Z0-9_-]{1,64}$/.test(matchId)) throw new HttpError(400, "Проверьте поле match_id.");
      const existing = this.byId.get(matchId);
      if (existing) {
        const { match } = existing;
        if (match.left_md5 !== leftMd5 || match.right_md5 !== rightMd5 || match.outcome !== outcome) {
          throw new HttpError(
            409,
            "Конфликт идемпотентности: этот match_id уже использован для другого боя.",
          );
        }
        return this.voteResult(existing, sfw);
      }
    }
    priorStd ??= this.priorStd;
    if (groupPriorStd === undefined) groupPriorStd = this.groupPriorStd;
    const pending = [pendingLeft, pendingRight].filter((item) => item !== undefined);
    this.validateJournalPriors(ratingMode, priorStd, groupPriorStd, pending);
    const modeChanged = ratingMode !== undefined && ratingMode !== this.ratingMode;
    const poolAdded = pending.length
      ? this.upsertItemsLocked(pending, ratingMode, { insertOnly: true, priorStd, groupPriorStd }).added
      : 0;
    if (poolAdded) {
      left = this.byMd5.get(leftMd5)!;
      right = this.byMd5.get(rightMd5)!;
    } else if (modeChanged) {
      this.rebuild(ratingMode, priorStd, groupPriorStd);
    }
    const leftChange = changes(left), rightChange = changes(right);
    const kLeft = adaptiveKFactor(left.matches), kRight = adaptiveKFactor(right.matches);
    const value = outcomeValue(outcome), delta = value - eloExpected(left.elo, right.elo);
    const match: ArenaMatch = {
      match_id: matchId ?? crypto.randomUUID(),
      timestamp: new Date().toISOString(),
      left_md5: leftMd5,
      right_md5: rightMd5,
      left_image_id: left.image_id,
      right_image_id: right.image_id,
      left_gallery: left.gallery,
      right_gallery: right.gallery,
      outcome,
      left_elo_before: left.elo,
      right_elo_before: right.elo,
      left_elo_after: left.elo + kLeft * delta,
      right_elo_after: right.elo - kRight * delta,
      k_factor: (kLeft + kRight) / 2,
      mode,
      undone: false,
    };
    // Invalidate first so any I/O failure forces a reload before the next operation.
    this.cachedRevision = undefined;
    this.matches.append(match, revision(this.matches.path).empty);
    this.matchesCache.push(match);
    this.countMatch(match);
    this.comparedItems += Number(!left.matches) + Number(!right.matches);
    countOutcome(left, right, value);
    left.elo = match.left_elo_after;
    right.elo = match.right_elo_after;
    left.score = scoreFor(left.elo, this.eloScale);
    right.score = scoreFor(right.elo, this.eloScale);
    left.updated_at = right.updated_at = match.timestamp;
    const hadSprings = this.ratingMode === "bt-map" && !!this.groupPriorStd;
    this.ratingMode = ratingMode ?? this.ratingMode;
    this.priorStd = priorStd;
    this.groupPriorStd = groupPriorStd;
    this.dirtyItems = true;
    this.pendingBtMatches++;
    if (modeChanged || this.pendingBtMatches >= this.autoFlushInterval) {
      this.rebuild();
    } else {
      const hasSprings = this.ratingMode === "bt-map" && !!this.groupPriorStd;
      if (hadSprings !== hasSprings || (hasSprings && (left.matches === 1 || right.matches === 1))) {
        this.springLinkedItems = this.computeSpringLinkedItems();
      }
      this.saveMeta();
    }
    const recorded = { match, left: leftChange(), right: rightChange() };
    this.byId.set(match.match_id, recorded);
    return { ...this.voteResult(recorded, sfw), ...(poolAdded ? { pool_added: poolAdded } : {}) };
  }

  undoLastVote(
    ratingMode?: ArenaRatingMode,
    priorStd?: number,
    expectedMatchId?: string,
    groupPriorStd?: number | null,
    sfw = false,
  ) {
    using _lock = this.lock(expectedMatchId, sfw);
    const match = this.lastMatch;
    if (!match) throw new HttpError(409, "Нет сравнений для отмены.");
    this.validateJournalPriors(ratingMode, priorStd, groupPriorStd);
    const left = this.byMd5.get(match.left_md5), right = this.byMd5.get(match.right_md5);
    if (!left || !right) throw new HttpError(409, "Изображение из сравнения отсутствует в Арене.");
    const leftChange = changes(left), rightChange = changes(right);
    this.cachedRevision = undefined;
    match.undone = true;
    left.updated_at = right.updated_at = new Date().toISOString();
    this.matches.write(this.matchesCache);
    this.rebuild(ratingMode, priorStd, groupPriorStd);
    return {
      undone_match_id: match.match_id,
      left: leftChange(),
      right: rightChange(),
      state: this.counters(sfw),
    };
  }

  recompute(
    mode?: ArenaRatingMode,
    priorStd?: number,
    groupPriorStd?: number | null,
    sfw = false,
    resetInitElo = false,
  ) {
    using _lock = this.lock();
    const start = performance.now();
    if (resetInitElo) {
      const nextMode = mode ?? this.ratingMode;
      const nextPrior = priorStd ?? this.priorStd;
      const nextGroup = groupPriorStd === undefined ? this.groupPriorStd : groupPriorStd;
      if (nextMode === "bt-map") {
        validatePrior(nextPrior);
        validateGroupPrior(nextGroup);
        validateBtBounds(nextPrior, nextGroup, this.itemsCache.length, this.itemsCache.length ? ELO_CENTER : 0);
      }
      this.cachedRevision = undefined;
      for (const item of this.itemsCache) {
        item.init_elo = ELO_CENTER;
        item.elo = ELO_CENTER;
      }
      this.maxPriorElo = this.itemsCache.length ? ELO_CENTER : 0;
    }
    const result = this.rebuild(mode, priorStd, groupPriorStd);
    return {
      ...result,
      mode: this.ratingMode,
      elapsed_ms: performance.now() - start,
      state: this.counters(sfw),
    };
  }

  upsertItems(
    incoming: ArenaInput[],
    ratingMode?: ArenaRatingMode,
    options: boolean | UpsertOptions = {},
  ) {
    using _lock = this.lock();
    return this.upsertItemsLocked(incoming, ratingMode, typeof options === "boolean"
      ? { insertOnly: options }
      : options);
  }

  private upsertItemsLocked(
    incoming: ArenaInput[],
    ratingMode: ArenaRatingMode | undefined,
    { insertOnly, overwrite, priorStd, groupPriorStd, sfw }: UpsertOptions,
  ) {
    if (groupPriorStd !== undefined) validateGroupPrior(groupPriorStd);
    const prepared = incoming.map((row) => {
      const { init_elo, elo = init_elo } = row;
      if (!Number.isFinite(init_elo) || !Number.isFinite(elo)) {
        throw new HttpError(400, "Некорректный рейтинг Elo.");
      }
      const metadata = { ...arenaMetadata(row), init_elo };
      if (sfw) {
        const previous = this.byMd5.get(metadata.md5);
        if (!previous || !insertOnly) {
          assertSfwAllowed(metadata.rating === "general" && (!previous || previous.rating === "general"), sfw);
        }
      }
      return { metadata, elo };
    });
    const updated_at = new Date().toISOString();
    let added = 0, updated = 0, skipped = 0;
    for (const { metadata, elo } of prepared) {
      const previous = this.byMd5.get(metadata.md5);
      if (previous) {
        // Import review can rediscover a labelled image under a different
        // gallery/ID. Only fill a missing pHash unless replacement was requested.
        const patch = metadata.source === "inbox" && !overwrite
          ? { phash: previous.phash || metadata.phash }
          : metadata;
        if (
          insertOnly ||
          Object.entries(patch).every(([key, value]) => previous[key as keyof ArenaItem] === value)
        ) {
          skipped++;
          continue;
        }
        this.cachedRevision = undefined;
        Object.assign(previous, patch, { updated_at });
        updated++;
      } else {
        this.cachedRevision = undefined;
        const item = { ...metadata, elo, score: 0, matches: 0, wins: 0, losses: 0, draws: 0, updated_at };
        this.itemsCache.push(item);
        this.byMd5.set(item.md5, item);
        added++;
      }
    }
    if (added || updated) this.rebuild(ratingMode, priorStd, groupPriorStd);
    return { added, updated, skipped, items: this.itemsCache.length };
  }

  stats(sfw = false) {
    using _lock = this.lock();
    return this.statsLocked(sfw);
  }

  private statsLocked(sfw: boolean) {
    return {
      ...this.counters(sfw),
      elo_stats: distribution(this.itemsCache.map((item) => item.elo)),
      score_stats: distribution(this.itemsCache.map((item) => item.score)),
    };
  }

  leaderboard(opts: LeaderboardOptions = {}) {
    using _lock = this.lock();
    const q = opts.q?.trim().toLowerCase();
    const scores = opts.conflictScores;
    const rows = filterItems(this.itemsCache, opts).filter((item) =>
      (!scores || scores.has(item.md5)) && (!q || item.image_id.includes(q) || item.md5.includes(q))
    );
    const sort = opts.sort ?? "elo", direction = opts.order === "asc" ? 1 : -1;
    rows.sort((a, b) => {
      if (scores) {
        const gapA = Math.abs(a.score - scores.get(a.md5)!);
        const gapB = Math.abs(b.score - scores.get(b.md5)!);
        return gapB - gapA || b.matches - a.matches || b.elo - a.elo || a.md5.localeCompare(b.md5);
      }
      const x = a[sort], y = b[sort];
      if (x !== y) return direction * (x < y ? -1 : 1);
      if (sort === "score" && a.elo !== b.elo) return direction * (a.elo < b.elo ? -1 : 1);
      return a.md5.localeCompare(b.md5);
    });
    const ranked: LeaderboardItem[] = opts.collapse_variants
      ? collapseVariants(rows, this.readVariantGroupsLocked().groups)
      : rows;
    const limit = Math.max(1, Math.min(200, Math.trunc(opts.limit ?? 50)));
    const offset = Math.max(0, Math.trunc(opts.offset ?? ((opts.page ?? 1) - 1) * limit));
    const items = ranked.slice(offset, offset + limit).map((item) => ({ ...item }));
    return { total: ranked.length, limit, offset, items };
  }

  chains(opts: ChainsOptions = {}) {
    const { items, matches } = this.readSnapshot();
    const sfw = Boolean(opts.sfw || opts.rating === "general");
    const allChains = buildMatchChains(items, matches, sfw);
    const q = opts.q?.trim().toLowerCase() ?? "";
    const hasItemFilter = Boolean(
      q || opts.allowedMd5s ||
      (opts.source && opts.source !== "all") ||
      (opts.gallery && opts.gallery !== "all") ||
      (opts.rating && opts.rating !== "all") ||
      (opts.label !== undefined && opts.label !== "all"),
    );
    const matchedByChain = new Map<string, Set<string>>();
    const matching = hasItemFilter
      ? allChains.filter((chain) => {
        const subset = filterItems(chain.nodes, opts).filter((item) =>
          !q || item.image_id.includes(q) || item.md5.includes(q)
        );
        if (!subset.length) return false;
        matchedByChain.set(chain.id, new Set(subset.map((item) => item.md5)));
        return true;
      })
      : allChains;

    let total_nodes = 0, total_matches = 0, largest_size = 0, isolated_pairs = 0, chains_ge_3 = 0;
    let cycles = 0, chains_with_cycles = 0;
    for (const chain of matching) {
      total_nodes += chain.size;
      total_matches += chain.matches_count;
      cycles += chain.cycles;
      if (chain.cycles > 0) chains_with_cycles++;
      if (chain.size > largest_size) largest_size = chain.size;
      if (chain.size === 2) isolated_pairs++;
      if (chain.size >= 3) chains_ge_3++;
    }

    const minSize = Math.max(2, Math.trunc(opts.min_size ?? 2));
    const filtered = matching.filter((chain) => chain.size >= minSize);
    const sort: ChainSort = opts.sort ?? "size_desc";
    filtered.sort((a, b) => {
      if (sort === "size_asc") {
        return a.size - b.size || a.matches_count - b.matches_count || b.max_elo - a.max_elo || a.id.localeCompare(b.id);
      }
      if (sort === "matches_desc") {
        return b.matches_count - a.matches_count || b.size - a.size || b.max_elo - a.max_elo || a.id.localeCompare(b.id);
      }
      if (sort === "top_elo_desc") {
        return b.max_elo - a.max_elo || b.size - a.size || a.id.localeCompare(b.id);
      }
      if (sort === "recent_desc") {
        return b.last_match_at.localeCompare(a.last_match_at) || b.size - a.size || a.id.localeCompare(b.id);
      }
      return b.size - a.size || b.matches_count - a.matches_count || b.max_elo - a.max_elo || a.id.localeCompare(b.id);
    });

    const limit = Math.max(1, Math.min(50, Math.trunc(opts.limit ?? 20)));
    const offset = Math.max(0, Math.trunc(opts.offset ?? 0));
    const previewLimit = Math.max(2, Math.min(24, Math.trunc(opts.preview_limit ?? 12)));
    const page = filtered.slice(offset, offset + limit).map((chain, i) => {
      const matched = matchedByChain.get(chain.id);
      let preview = chain.nodes.slice(0, previewLimit);
      if (q && matched?.size) {
        // Ensure a searched ID/MD5 is always visible in the chain preview strip.
        const inPreview = new Set(preview.map((item) => item.md5));
        const extra = chain.nodes.filter((item) => matched.has(item.md5) && !inPreview.has(item.md5));
        if (extra.length) preview = [...extra.slice(0, 3), ...preview].slice(0, previewLimit);
      }
      return {
        id: chain.id,
        rank: offset + i + 1,
        size: chain.size,
        matches_count: chain.matches_count,
        cycles: chain.cycles,
        min_elo: chain.min_elo,
        max_elo: chain.max_elo,
        span_elo: chain.span_elo,
        last_match_at: chain.last_match_at,
        preview_items: preview,
        has_more_items: chain.size > preview.length,
        matched_md5s: q && matched ? [...matched] : [],
      };
    });
    return {
      summary: {
        total_chains: matching.length,
        total_nodes,
        total_matches,
        largest_size,
        isolated_pairs,
        chains_ge_3,
        cycles,
        chains_with_cycles,
      },
      total: filtered.length,
      limit,
      offset,
      chains: page,
    };
  }

  chainDetail(chainId: string, opts: { sfw?: boolean } = {}) {
    const id = chainId.trim().toLowerCase();
    if (!/^[0-9a-f]{32}$/.test(id)) throw new HttpError(400, "Некорректный идентификатор цепи.");
    const { items, matches } = this.readSnapshot();
    const chain = buildMatchChains(items, matches, Boolean(opts.sfw)).find((entry) =>
      entry.id === id || entry.degrees.has(id)
    );
    if (!chain) throw new HttpError(404, "Цепь не найдена.");
    return {
      id: chain.id,
      size: chain.size,
      matches_count: chain.matches_count,
      cycles: chain.cycles,
      min_elo: chain.min_elo,
      max_elo: chain.max_elo,
      span_elo: chain.span_elo,
      last_match_at: chain.last_match_at,
      nodes: chain.nodes.map((item) => ({ item, degree: chain.degrees.get(item.md5) ?? 0 })),
      edges: chain.edges.map((match) => ({
        match_id: match.match_id,
        left_md5: match.left_md5,
        right_md5: match.right_md5,
        outcome: match.outcome,
        left_elo_before: match.left_elo_before,
        right_elo_before: match.right_elo_before,
        timestamp: match.timestamp,
        mode: match.mode,
      })),
    };
  }
}
