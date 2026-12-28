import { join } from "node:path";
import type { ChallengerSummary } from "../client/contracts.d.ts";
import {
  activePhashGroups,
  type ArenaFilters,
  type ArenaItem,
  type ArenaMatch,
  type ArenaMatchMode,
  arenaMetadata,
  type ArenaStore,
  BT_PRIOR_STD,
  CHAIN_SORTS,
  choice,
  ELO_CENTER,
  ELO_LOGIT_SCALE,
  eloExpected,
  filterItems,
  GALLERIES,
  MATCH_MODES,
  OUTCOMES,
  PHASH_GROUP_MAX_BITS,
  RATING_MODES,
  RATINGS,
  SORT_FIELDS,
  SOURCES,
  validatePrior,
  VARIANT_HARD_SIMILARITY,
  VARIANT_MIN_SIMILARITY,
  type VariantGroup,
  type VariantPair,
} from "./arena-storage.ts";
import {
  boundedText,
  checksum,
  type Context,
  HttpError,
  identity,
  IMAGE_MIMES,
  IMAGE_QUERY,
  json,
  object,
  PHASH,
  readJson,
  type Router,
} from "./http.ts";
import { base64 } from "./inference.ts";
import { type ImageRow, type Monbooru, monbooruEndpoint, searchQuery } from "./monbooru.ts";
import { ROOT } from "./options.ts";
import { captureSfw, guardSfwRoutes, routerSfw } from "./predict.ts";
import { assertSfwAllowed, isGeneralRating, withSfwQuery } from "./sfw.ts";
import { exists } from "./storage.ts";

export interface ChallengerScores {
  available: boolean;
  problem?: string | null;
  active_revision: string | null;
  candidate_revision: string | null;
  active: Record<string, number>;
  candidate: Record<string, number>;
}

export interface ArenaDeps {
  rng?: () => number;
  isSfw?: () => boolean;
  getModelScores?: () => Promise<ReadonlyMap<string, number>>;
  getChallengerScores?: (signal?: AbortSignal) => Promise<ChallengerScores>;
  getArenaSignals?: () => Promise<{
    uncertaintyByMd5?: ReadonlyMap<string, number>;
    disagreementByMd5?: ReadonlyMap<string, number>;
  }>;
  uncertaintyByMd5?: ReadonlyMap<string, number>;
  disagreementByMd5?: ReadonlyMap<string, number>;
  thresholdElo?: number;
  getThresholdElo?: () => Promise<number | undefined>;
  store: ArenaStore;
  arenaDir: string;
  getMonbooru: () => Monbooru;
  scoreBootstrap?: (
    items: Array<{ md5: string; sha256?: string; data?: string }>,
    signal?: AbortSignal,
  ) => Promise<Record<string, number>>;
  bootstrapCheckpointPath: string;
  checkpointPath: string;
  cacheDir: string;
  device: string;
  weights?: string;
  monembeddb?: () => { url?: string; ssh?: string };
  monbooruForward?: { source: string; port: number };
  reportPath?: string;
  importDataset?: string;
  heavyJob?: { busy: boolean };
}

interface PairOptions extends ArenaFilters {
  rng?: () => number;
  mode?: ArenaMatchMode;
  challengerScores?: ChallengerScores;
  count?: number;
  priorStd?: number;
  validationMd5s?: ReadonlySet<string>;
  anchorMd5s?: ReadonlySet<string>;
  variantPairs?: readonly VariantPair[];
  variantGroups?: readonly VariantGroup[];
  dismissedPairs?: readonly [string, string][];
  modelScores?: ReadonlyMap<string, number>;
  getArenaSignals?: () => Promise<{
    uncertaintyByMd5?: ReadonlyMap<string, number>;
    disagreementByMd5?: ReadonlyMap<string, number>;
  }>;
  uncertaintyByMd5?: ReadonlyMap<string, number>;
  disagreementByMd5?: ReadonlyMap<string, number>;
  thresholdElo?: number;
  exclude_md5?: Iterable<string> | string;
  exclude?: Iterable<string | readonly [string, string]> | string;
}

function parsePhash(hash: string) {
  return PHASH.test(hash) ? BigInt("0x" + hash) : null;
}

export function phashDistance(a: string, b: string): number | null {
  const left = parsePhash(a), right = parsePhash(b);
  return left === null || right === null ? null : bitCount(left ^ right);
}

// Count bits in parallel within each byte, then sum the four byte counts.
function popcount32(x: number) {
  x -= (x >>> 1) & 0x55555555;
  x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
  return Math.imul((x + (x >>> 4)) & 0x0f0f0f0f, 0x01010101) >>> 24;
}

function bitCount(bits: bigint) {
  return popcount32(Number(bits >> 32n)) + popcount32(Number(BigInt.asUintN(32, bits)));
}

function pairKey(a: string, b: string) {
  return a < b ? `${a}:${b}` : `${b}:${a}`;
}

function compareMd5(a: string, b: string) {
  return a < b ? -1 : a > b ? 1 : 0;
}

function byRating(a: ArenaItem, b: ArenaItem) {
  return b.elo - a.elo || compareMd5(a.md5, b.md5);
}

function representatives(pool: ArenaItem[], groups?: readonly VariantGroup[], anchors?: ReadonlySet<string>) {
  if (!groups?.length) return pool;
  const visible = new Map(pool.map(item => [item.md5, item]));
  for (const group of groups) {
    const members = group.members.flatMap(md5 => visible.get(md5) ?? []);
    if (members.length < 2) continue;
    const anchored = anchors?.size ? members.filter(item => anchors.has(item.md5)) : [];
    const eligible = anchored.length ? anchored : members;
    const keep = eligible.find(item => item.md5 === group.primary_md5) ?? eligible.sort(byRating)[0];
    for (const item of members) if (item !== keep) visible.delete(item.md5);
  }
  return [...visible.values()];
}

function weighted(items: number[], weight: (item: number) => number, rng: () => number) {
  let total = 0, selected: number | undefined;
  for (const item of items) {
    const w = weight(item);
    total += w;
    if (w > 0 && rng() * total < w) selected = item;
  }
  return selected;
}

function randomItem(items: number[], rng: () => number) {
  return items[Math.floor(rng() * items.length)];
}

function fisherWeight(left: ArenaItem, right: ArenaItem) {
  const p = eloExpected(left.elo, right.elo);
  return p * (1 - p);
}

function matchComponents(
  items: ArenaItem[],
  matches: ArenaMatch[],
  onMatch?: (a: number, b: number) => void,
) {
  const parent = new Uint32Array(items.length), compSize = new Uint32Array(items.length).fill(1);
  const index = new Map<string, number>();
  for (let i = 0; i < items.length; i++) {
    index.set(items[i].md5, i);
    parent[i] = i;
  }
  function find(node: number) {
    while (parent[node] !== node) {
      parent[node] = parent[parent[node]];
      node = parent[node];
    }
    return node;
  }
  function union(a: number, b: number) {
    let rootA = find(a), rootB = find(b);
    if (rootA === rootB) return;
    if (compSize[rootA] < compSize[rootB]) [rootA, rootB] = [rootB, rootA];
    parent[rootB] = rootA;
    compSize[rootA] += compSize[rootB];
  }
  // Past opponents still contribute information even outside the current filters.
  function observe(left: string, right: string) {
    const a = index.get(left), b = index.get(right);
    if (a === undefined || b === undefined || a === b) return;
    onMatch?.(a, b);
    union(a, b);
  }
  for (const match of matches) {
    if (!match.undone) observe(match.left_md5, match.right_md5);
  }
  return { index, find, compSize, observe, union };
}

function bridgeBatch(items: ArenaItem[], matches: ArenaMatch[], pool: ArenaItem[], indices: number[]) {
  const { index, find, compSize, union } = matchComponents(items, matches);
  const members = new Map<number, number[]>();
  for (const i of indices) {
    const root = find(index.get(pool[i].md5)!);
    if (!members.has(root)) members.set(root, []);
    members.get(root)!.push(i);
  }
  // Full component sizes determine priority, but only visible members can play.
  const [giantRoot, ...smaller] = [...members.keys()].sort((a, b) => compSize[b] - compSize[a]);
  const giant = members.get(giantRoot)!;
  for (const root of smaller) {
    const group = members.get(root)!;
    if (group.length > 1) group.sort((a, b) => pool[b].elo - pool[a].elo);
  }
  return function chooseBridge(eligible: (a: number, b: number) => boolean) {
    for (const root of smaller) {
      if (find(root) === giantRoot) continue;
      const group = members.get(root)!;
      for (const a of group) {
        let closest, gap = Infinity;
        for (const b of giant) {
          const distance = Math.abs(pool[a].elo - pool[b].elo);
          if (distance >= gap || !eligible(a, b)) continue;
          closest = b;
          gap = distance;
          if (gap === 0) break;
        }
        if (closest === undefined) continue;
        // Union by size keeps giantRoot stable, including when sizes are equal.
        union(giantRoot, root);
        for (const i of group) giant.push(i);
        return { left: pool[a], right: pool[closest] };
      }
    }
  };
}

function smartBatch(
  items: ArenaItem[],
  matches: ArenaMatch[],
  pool: ArenaItem[],
  indices: number[],
  opts: PairOptions,
) {
  const rng = opts.rng ?? Math.random;
  const priorStd = opts.priorStd ?? BT_PRIOR_STD;
  validatePrior(priorStd);
  const precision = new Float64Array(items.length).fill((ELO_LOGIT_SCALE / priorStd) ** 2);
  const { index, find, compSize, observe } = matchComponents(items, matches, (a, b) => {
    const w = fisherWeight(items[a], items[b]);
    precision[a] += w;
    precision[b] += w;
  });

  const threshold = opts.thresholdElo ?? ELO_CENTER, limit = 128, anchorLimit = 24;
  const disByMd5 = opts.disagreementByMd5;
  const anchors: number[] = [];
  const ranked: { i: number; distance: number; tie: number }[] = [];
  for (const i of indices) {
    const { md5, elo, matches } = pool[i], node = index.get(md5)!;
    const gap = Math.abs(elo - threshold);
    // Keep the closest established opponents even if newcomers fill the shortlist.
    if (matches >= 3 && indices.length > limit) {
      let pos = anchors.length;
      while (pos && gap < Math.abs(pool[anchors[pos - 1]].elo - threshold)) pos--;
      if (pos < anchorLimit) {
        anchors.splice(pos, 0, i);
        if (anchors.length > anchorLimit) anchors.pop();
      }
    }
    const std = opts.uncertaintyByMd5?.get(md5) ?? 0;
    const dis = disByMd5?.get(md5) ?? 0;
    const disBoost = Number.isFinite(dis) && dis > 0 ? 1 + Math.min(dis, 4) * 0.45 : 1;
    const stdBoost = Number.isFinite(std) && std > 0 ? 1 + Math.min(std, 4) : 1;
    const boost = (matches ? 1 : 5.39) * stdBoost * disBoost;
    const distance = gap * Math.sqrt(precision[node]) / ELO_LOGIT_SCALE / boost;
    if (ranked.length === limit && distance > ranked[limit - 1].distance) continue;
    // Weighted random tie-breaking also covers galleries initialized at a single Elo.
    const tie = -Math.log1p(-rng()) / boost;
    let lo = 0, hi = ranked.length;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1, other = ranked[mid];
      if (distance < other.distance || (distance === other.distance && tie < other.tie)) hi = mid;
      else lo = mid + 1;
    }
    if (lo === limit) continue;
    ranked.splice(lo, 0, { i, distance, tie });
    if (ranked.length > limit) ranked.pop();
  }
  // Resolve the maps once per shortlisted item, outside the pair scoring loop.
  function candidate(i: number) {
    const md5 = pool[i].md5;
    return { i, node: index.get(md5)!, dis: disByMd5?.get(md5) ?? 0 };
  }
  const shortlist = ranked.map(({ i }) => candidate(i));
  if (anchors.length) {
    const reserved = new Set(anchors);
    const included = new Set(shortlist.map(({ i }) => i));
    for (const i of anchors) {
      if (included.has(i)) continue;
      const pos = shortlist.findLastIndex((row) => !reserved.has(row.i));
      shortlist[pos] = candidate(i);
    }
  }
  if (opts.anchorMd5s?.size) {
    const querySet = opts.anchorMd5s;
    const included = new Set(shortlist.map(({ i }) => i));
    const queryCandidates = indices.filter((i) => querySet.has(pool[i].md5) && !included.has(i));
    const injectLimit = Math.min(48, queryCandidates.length, Math.floor(shortlist.length / 2));
    for (let k = 0; k < injectLimit; k++) {
      const pick = queryCandidates[Math.floor((k * queryCandidates.length) / injectLimit)];
      const pos = shortlist.findLastIndex((row) => !querySet.has(pool[row.i].md5));
      if (pos < 0) break;
      shortlist[pos] = candidate(pick);
    }
  }
  const hasAnyAnchorInShortlist = shortlist.some(({ i }) => pool[i].matches >= 3);

  function choose(eligible: (a: number, b: number) => boolean) {
    const preferAnchor = rng() < 0.25;
    let best, bestGain = -1;
    for (let i = 0; i < shortlist.length; i++) {
      const a = shortlist[i], left = pool[a.i], variance = 1 / precision[a.node];
      const rootA = find(a.node);
      for (let j = i + 1; j < shortlist.length; j++) {
        const b = shortlist[j], right = pool[b.i];
        if (!eligible(a.i, b.i)) continue;
        let gain = 0.5 * Math.log1p(fisherWeight(left, right) * (variance + 1 / precision[b.node]));
        const rootB = find(b.node), differentComp = rootA !== rootB;
        const hasAnchor = left.matches >= 3 || right.matches >= 3;
        const bothUnplayed = left.matches === 0 && right.matches === 0;
        if (differentComp && hasAnchor) gain *= 1.35;
        else if (differentComp && compSize[rootA] > 1 && compSize[rootB] > 1) gain *= 1.25;
        if (bothUnplayed && hasAnyAnchorInShortlist) gain *= 0.72;
        if (preferAnchor && hasAnchor && (left.matches === 0 || right.matches === 0)) gain *= 1.15;
        if ((left.rating === "general") !== (right.rating === "general")) gain *= 1.12;
        const pairDis = a.dis + b.dis;
        if (Number.isFinite(pairDis) && pairDis > 0) gain *= 1 + Math.min(pairDis, 4) * 0.12;
        if (gain > bestGain) {
          best = { left, right };
          bestGain = gain;
        }
      }
    }
    return best;
  }
  return { choose, observe };
}

function challengerRows(pool: ArenaItem[], scores: ChallengerScores) {
  return pool.flatMap(({ md5 }, i) => {
    const active = scores.active[md5], candidate = scores.candidate[md5];
    return Number.isFinite(active) && Number.isFinite(candidate)
      ? [{ i, active, candidate, delta: candidate - active }]
      : [];
  });
}

type ChallengerRow = ReturnType<typeof challengerRows>[number];

// Count ordering inversions in O(n log n) without materializing the pairs.
// Opposite tie breaks count a tie in just one model as a disagreement.
function reversals(
  rows: ChallengerRow[],
  selection?: { count: number; eligible: (a: number, b: number) => boolean },
) {
  const best: { a: number; b: number; gain: number }[] = [];
  let total = 0, cutoff = -Infinity;
  rows.sort((a, b) => a.active - b.active || b.candidate - a.candidate);
  const buffer = rows.slice();
  function merge(start: number, end: number) {
    if (end - start < 2) return;
    const mid = (start + end) >>> 1;
    merge(start, mid);
    merge(mid, end);
    let i = start, k = start, maxDelta = -Infinity;
    for (let j = mid; j < end; j++) {
      const b = rows[j];
      // The left prefix prefers b under the active model and loses that
      // preference under the candidate. Identical scores in both are skipped.
      while (i < mid && (rows[i].candidate > b.candidate ||
        (rows[i].candidate === b.candidate && rows[i].active < b.active))) {
        maxDelta = Math.max(maxDelta, rows[i].delta);
        buffer[k++] = rows[i++];
      }
      total += i - start;
      if (selection && maxDelta - b.delta > cutoff) {
        for (let p = start; p < i; p++) {
          const a = rows[p], gain = a.delta - b.delta;
          if (gain <= cutoff || !selection.eligible(a.i, b.i)) continue;
          let pos = best.length;
          while (pos && best[pos - 1].gain < gain) pos--;
          best.splice(pos, 0, { a: a.i, b: b.i, gain });
          if (best.length > selection.count) best.pop();
          if (best.length === selection.count) cutoff = best.at(-1)!.gain;
        }
      }
      buffer[k++] = b;
    }
    while (i < mid) buffer[k++] = rows[i++];
    for (let p = start; p < end; p++) rows[p] = buffer[p];
  }
  merge(0, rows.length);
  return { total, best };
}

function challengerSummary(store: ArenaStore, scores: ChallengerScores, sfw: boolean): ChallengerSummary {
  const { available, problem, active_revision, candidate_revision } = scores;
  const summary: ChallengerSummary = {
    available, problem: problem ?? null, active_revision, candidate_revision,
    reversals: 0, votes: 0, candidate_wins: 0, active_wins: 0, draws: 0, candidate_win_rate: null,
  };
  if (!available) return summary;
  const { items, matches, validationMd5s } = store.readSnapshot({ withValidation: true });
  const variantPairs = store.readVariants();
  const { groups, dismissed } = store.readVariantGroups();
  const dismissedSet = new Set(dismissed.map(([a, b]) => pairKey(a, b)));
  const visible = items.filter(item => (!sfw || item.rating === "general") && !validationMd5s?.has(item.md5));
  const pool = representatives(visible, groups);
  const rows = challengerRows(pool, scores);
  const byMd5 = new Map(rows.map(row => [pool[row.i].md5, row]));
  summary.reversals = reversals(rows).total;
  // Count each playable reversal once, independent of temporary cooldown.
  // Only members of the same pHash component can be near duplicates.
  const scored = summary.reversals ? rows.map(row => pool[row.i]) : [];
  for (const group of activePhashGroups(scored, scored.keys())) {
    // A large set of identical hashes can be subtracted in one merge pass.
    if (group.length > 2 && group.every(i => scored[i].phash === scored[group[0]].phash)) {
      summary.reversals -= reversals(group.map(i => rows[i])).total;
      continue;
    }
    for (let i = 0; i < group.length; i++) {
      const a = rows[group[i]];
      for (let j = 0; j < i; j++) {
        const b = rows[group[j]];
        if (Math.sign(a.active - b.active) === Math.sign(a.candidate - b.candidate)) continue;
        if (phashDistance(pool[a.i].phash, pool[b.i].phash)! <= PHASH_GROUP_MAX_BITS) summary.reversals--;
      }
    }
  }
  // Restore explicit exceptions after the bulk subtraction for identical hashes.
  for (const [left, right] of dismissed) {
    const a = byMd5.get(left), b = byMd5.get(right);
    if (!a || !b || Math.sign(a.active - b.active) === Math.sign(a.candidate - b.candidate)) continue;
    const dist = phashDistance(pool[a.i].phash, pool[b.i].phash);
    if (dist !== null && dist <= PHASH_GROUP_MAX_BITS) summary.reversals++;
  }
  if (summary.reversals > 0 && variantPairs.length) {
    for (const [md5A, md5B, sim] of variantPairs) {
      if (sim < VARIANT_HARD_SIMILARITY || dismissedSet.has(pairKey(md5A, md5B))) continue;
      const a = byMd5.get(md5A), b = byMd5.get(md5B);
      if (!a || !b) continue;
      if (Math.sign(a.active - b.active) === Math.sign(a.candidate - b.candidate)) continue;
      const dist = phashDistance(pool[a.i].phash, pool[b.i].phash);
      if (dist !== null && dist <= PHASH_GROUP_MAX_BITS) continue;
      summary.reversals--;
    }
    if (summary.reversals < 0) summary.reversals = 0;
  }
  // A change of representative must not erase votes from earlier tournaments.
  const voteRows = groups.length
    ? new Map(challengerRows(visible, scores).map(row => [visible[row.i].md5, row]))
    : byMd5;
  for (const match of matches) {
    if (match.undone || match.mode !== "challenger") continue;
    const left = voteRows.get(match.left_md5), right = voteRows.get(match.right_md5);
    if (!left || !right) continue;
    const active = Math.sign(left.active - right.active), candidate = Math.sign(left.candidate - right.candidate);
    if (active === candidate) continue;
    summary.votes++;
    const winner = match.outcome === "left" ? 1 : match.outcome === "right" ? -1 : 0;
    if (winner && winner === candidate) summary.candidate_wins++;
    else if (winner && winner === active) summary.active_wins++;
    else summary.draws++;
  }
  const decisive = summary.candidate_wins + summary.active_wins;
  if (decisive) summary.candidate_win_rate = summary.candidate_wins / decisive;
  return summary;
}

interface PairMetadata {
  similarity?: number | null;
  phash_bits?: number | null;
}

function anchorFilter(anchorSet: ReadonlySet<string> | undefined, nonAnchorExists: boolean) {
  return function anchorOk(left: ArenaItem, right: ArenaItem) {
    if (!anchorSet) return true;
    const a = anchorSet.has(left.md5), b = anchorSet.has(right.md5);
    return nonAnchorExists ? a !== b : a || b;
  };
}

function variantBatch(
  pool: ArenaItem[],
  phashBits: (bigint | null)[],
  matches: ArenaMatch[],
  opts: PairOptions,
  blocked: Map<string, Set<string>>,
  recent: ArenaMatch[],
  count: number,
) {
  const rng = opts.rng ?? Math.random;
  const anchorSet = opts.anchorMd5s;
  if (anchorSet && !pool.some((item) => anchorSet.has(item.md5))) return [];
  const anchorOk = anchorFilter(anchorSet, !!anchorSet && pool.some((item) => !anchorSet.has(item.md5)));
  const poolByMd5 = new Map(pool.map((item, i) => [item.md5, i]));
  type Candidate = PairMetadata & { i: number; j: number; matched: boolean; priority: number };
  const candidates = new Map<number, Candidate>();
  // Use pool indices to avoid storing two MD5 strings per edge in dense groups.
  const keyOf = (a: number, b: number) => Math.min(a, b) * pool.length + Math.max(a, b);
  function candidate(a: number, b: number) {
    const key = keyOf(a, b);
    let row = candidates.get(key);
    if (!row) {
      row = { i: Math.min(a, b), j: Math.max(a, b), matched: false, priority: 0 };
      candidates.set(key, row);
    }
    return row;
  }
  for (const [a, b, sim] of opts.variantPairs ?? []) {
    if (!Number.isFinite(sim) || sim < VARIANT_MIN_SIMILARITY) continue;
    const i = poolByMd5.get(a), j = poolByMd5.get(b);
    if (i === undefined || j === undefined || i === j || !anchorOk(pool[i], pool[j])) continue;
    const row = candidate(i, j);
    row.similarity = Math.max(row.similarity ?? 0, sim);
    // An embedding edge can lie outside the bounded scan of a large component.
    const left = phashBits[i], right = phashBits[j];
    if (left !== null && right !== null) {
      const bits = bitCount(left ^ right);
      if (bits <= PHASH_GROUP_MAX_BITS) row.phash_bits = bits;
    }
  }
  for (const group of activePhashGroups(pool, pool.keys())) {
    // Components are transitive. Verify direct distances and bound work for large series.
    if (group.length <= 256) {
      for (let u = 0; u < group.length; u++) {
        const i = group[u];
        for (let v = u + 1; v < group.length; v++) {
          const j = group[v];
          if (!anchorOk(pool[i], pool[j])) continue;
          const bits = bitCount(phashBits[i]! ^ phashBits[j]!);
          if (bits <= PHASH_GROUP_MAX_BITS) candidate(i, j).phash_bits = bits;
        }
      }
    } else {
      const anchors = anchorSet ? group.filter((i) => anchorSet.has(pool[i].md5)) : [];
      if (anchors.length) {
        for (const i of anchors) {
          let found = 0;
          for (const j of group) {
            if (i === j || !anchorOk(pool[i], pool[j])) continue;
            const bits = bitCount(phashBits[i]! ^ phashBits[j]!);
            if (bits <= PHASH_GROUP_MAX_BITS) {
              candidate(i, j).phash_bits = bits;
              if (++found >= 64) break;
            }
          }
        }
      } else {
        for (let u = 0; u < group.length; u++) {
          const i = group[u], end = Math.min(group.length, u + 65);
          for (let v = u + 1; v < end; v++) {
            const j = group[v];
            if (!anchorOk(pool[i], pool[j])) continue;
            const bits = bitCount(phashBits[i]! ^ phashBits[j]!);
            if (bits <= PHASH_GROUP_MAX_BITS) candidate(i, j).phash_bits = bits;
          }
        }
      }
    }
  }
  if (!candidates.size) return [];
  const everMatched = new Set<string>();
  for (const match of matches) {
    if (!match.undone) everMatched.add(pairKey(match.left_md5, match.right_md5));
  }
  const ranked: Candidate[] = [];
  for (const row of candidates.values()) {
    const left = pool[row.i], right = pool[row.j];
    if (!anchorOk(left, right) || blocked.get(left.md5)?.has(right.md5)) continue;
    const drift = Math.abs(left.elo - right.elo);
    const hasPlayed = left.matches > 0 || right.matches > 0;
    row.matched = everMatched.size > 0 && everMatched.has(pairKey(left.md5, right.md5));
    row.priority = drift + (row.similarity ?? 0.99) * 100 + (hasPlayed ? 40 : 0) + rng() * 15;
    ranked.push(row);
  }
  ranked.sort((a, b) => Number(a.matched) - Number(b.matched) || b.priority - a.priority);
  const uses = new Uint8Array(pool.length);
  const selected: Candidate[] = [], deferred: Candidate[] = [];
  for (const row of ranked) {
    if (uses[row.i] >= 2 || uses[row.j] >= 2) {
      if (deferred.length < count) deferred.push(row);
      continue;
    }
    uses[row.i]++;
    uses[row.j]++;
    selected.push(row);
    if (selected.length === count) return selected;
  }
  selected.push(...deferred.slice(0, count - selected.length));
  // The cooldown list already omits explicit exclusions and repeated occurrences.
  while (selected.length < count && recent.length) {
    const match = recent.pop()!;
    const a = poolByMd5.get(match.left_md5), b = poolByMd5.get(match.right_md5);
    if (a === undefined || b === undefined || !anchorOk(pool[a], pool[b])) continue;
    const row = candidates.get(keyOf(a, b));
    if (row) selected.push(row);
  }
  return selected;
}

export function selectPairs(items: ArenaItem[], matches: ArenaMatch[], opts: PairOptions = {}) {
  const rng = opts.rng ?? Math.random;
  const omitted = new Set(opts.validationMd5s);
  const failed = typeof opts.exclude_md5 === "string" ? [opts.exclude_md5] : opts.exclude_md5 ?? [];
  for (const entry of failed) {
    for (const md5 of entry.split(",").filter(Boolean)) omitted.add(checksum(md5));
  }
  const filtered = filterItems(items, opts);
  const available = omitted.size ? filtered.filter((item) => !omitted.has(item.md5)) : filtered;
  const requestedMode = opts.mode ?? "mixed";
  const pool = requestedMode === "variants" ? available : representatives(available, opts.variantGroups, opts.anchorMd5s);
  const pairs: (PairMetadata & { pair_id: string; mode: ArenaMatchMode; left: ArenaItem; right: ArenaItem })[] = [];
  function present(left: ArenaItem, right: ArenaItem, mode: ArenaMatchMode, meta?: PairMetadata) {
    // One independent flip per presentation, including rematches. The key stays unordered.
    if (rng() < 0.5) [left, right] = [right, left];
    pairs.push({ pair_id: pairKey(left.md5, right.md5), mode, left, right, ...meta });
  }
  const blocked = new Map<string, Set<string>>();
  function block(a: string, b: string, lookup = blocked) {
    if (!lookup.has(a)) lookup.set(a, new Set());
    lookup.get(a)!.add(b);
  }
  function exclude(a: string, b: string) {
    block(a, b);
    block(b, a);
  }
  const entries = typeof opts.exclude === "string" ? [opts.exclude] : opts.exclude ?? [];
  const hashes = Array.from(entries).filter(Boolean).flatMap((entry) =>
    typeof entry === "string" ? entry.split(/[:,;|-]/) : [...entry]
  );
  if (hashes.length % 2) throw new HttpError(400, "Проверьте список исключённых пар.");
  for (let i = 0; i < hashes.length; i += 2) exclude(checksum(hashes[i]), checksum(hashes[i + 1]));

  if (pool.length < 2) return pairs;
  // Only the most recent occurrence of each pair can expire. Keep explicit
  // exclusions out of the cooldown so they can never be relaxed.
  const recent: ArenaMatch[] = [];
  for (let i = matches.length - 1, seen = 0; i >= 0 && seen < 200; i--) {
    const match = matches[i];
    if (match.undone) continue;
    seen++;
    if (blocked.get(match.left_md5)?.has(match.right_md5)) continue;
    recent.push(match);
    exclude(match.left_md5, match.right_md5);
  }
  // Cache small groups of repeated hashes without building a second index
  // for galleries where almost every image has a different hash.
  const groupLimit = 64;
  const groups = new Map<string, bigint | null>();
  const phashBits = pool.map(({ phash }) => {
    if (groups.size > groupLimit) return parsePhash(phash);
    const cached = groups.get(phash);
    if (cached !== undefined) return cached;
    const bits = parsePhash(phash);
    groups.set(phash, bits);
    return bits;
  });
  const count = Math.min(12, Math.max(1, Math.trunc(opts.count ?? 6)));
  if (requestedMode === "variants") {
    const batch = variantBatch(pool, phashBits, matches, opts, blocked, recent, count);
    for (const { i, j, similarity, phash_bits } of batch) {
      present(pool[i], pool[j], "variants", { similarity, phash_bits });
    }
    return pairs;
  }
  const dismissedSet = new Set((opts.dismissedPairs ?? []).map(([a, b]) => pairKey(a, b)));
  const samples = groups.size <= groupLimit ? [...groups.values()] : phashBits;
  const isolated = new Set<bigint | null>();
  if (!dismissedSet.size && samples.every((bits) => bits !== null)) {
    // By the triangle inequality every pair in this ball is at most 8 bits apart.
    const pivot = samples[0];
    if (samples.every((bits) => bitCount(bits ^ pivot) <= 4)) return pairs;
    // Don't spend the probe budget on a large group with no possible opponent.
    if (samples.length <= groupLimit) {
      for (const a of samples) {
        if (samples.every((b) => bitCount(a ^ b) <= PHASH_GROUP_MAX_BITS)) isolated.add(a);
      }
      if (isolated.size === samples.length) return pairs;
    }
  }
  const indices: number[] = [];
  for (let i = 0; i < pool.length; i++) {
    if (!isolated.size || !isolated.has(phashBits[i])) indices.push(i);
  }
  const opponents: number[] = [];
  let byElo: number[] | undefined;
  const weight = (i: number) => 1 / Math.sqrt(1 + pool[i].matches);
  let hardVariants: Map<string, Set<string>> | undefined;
  if (opts.variantPairs?.length) {
    const inPool = new Set(pool.map((item) => item.md5));
    hardVariants = new Map();
    for (const [a, b, sim] of opts.variantPairs) {
      if (sim >= VARIANT_HARD_SIMILARITY && inPool.has(a) && inPool.has(b) && !dismissedSet.has(pairKey(a, b))) {
        block(a, b, hardVariants);
        block(b, a, hardVariants);
      }
    }
  }
  const smart = requestedMode === "smart" || requestedMode === "mixed"
    ? smartBatch(items, matches, pool, indices, opts)
    : undefined;
  function distinct(a: number, b: number) {
    if (dismissedSet.size && dismissedSet.has(pairKey(pool[a].md5, pool[b].md5))) return true;
    if (hardVariants?.get(pool[a].md5)?.has(pool[b].md5)) return false;
    const left = phashBits[a], right = phashBits[b];
    return left === null || right === null || bitCount(left ^ right) > PHASH_GROUP_MAX_BITS;
  }

  const anchorSet = opts.anchorMd5s;
  const anchorIndices = anchorSet ? indices.filter((i) => anchorSet.has(pool[i].md5)) : undefined;
  if (anchorIndices && !anchorIndices.length) return pairs;
  const nonAnchorIndices = anchorSet ? indices.filter((i) => !anchorSet.has(pool[i].md5)) : undefined;
  const anchorOk = anchorFilter(anchorSet, !!nonAnchorIndices?.length);

  function eligible(a: number, b: number) {
    const left = pool[a], right = pool[b];
    return left.md5 !== right.md5 && !blocked.get(left.md5)?.has(right.md5) && distinct(a, b) && anchorOk(left, right);
  }

  if (opts.mode === "challenger") {
    if (!opts.challengerScores?.available) return pairs;
    const rows = challengerRows(pool, opts.challengerScores);
    for (const { a, b } of reversals(rows, { count, eligible }).best) {
      present(pool[b], pool[a], "challenger");
    }
    return pairs;
  }

  const bridgeItems = opts.rating === "general" ? items.filter((item) => item.rating === "general") : items;
  const bridge = requestedMode === "bridge" ? bridgeBatch(bridgeItems, matches, pool, indices) : undefined;
  const tierSize = Math.min(indices.length, Math.max(16, Math.min(250, Math.ceil(indices.length * 0.10))));
  const eloOrdered = requestedMode === "top"
    ? indices.toSorted((a, b) => pool[b].elo - pool[a].elo)
    : [];
  const topTier = requestedMode === "top" ? eloOrdered.slice(0, tierSize) : [];
  const contenderTier: number[] = [];
  if (requestedMode === "top" && !anchorSet && eloOrdered.length > tierSize) {
    const inTop = new Set(topTier);
    const seen = new Set<number>();
    const bandEnd = Math.min(eloOrdered.length, tierSize * 5);
    for (let k = tierSize; k < bandEnd; k++) {
      const idx = eloOrdered[k];
      seen.add(idx);
      contenderTier.push(idx);
    }
    if (opts.modelScores?.size) {
      const byModel = indices
        .filter((i) => !inTop.has(i) && !seen.has(i) && Number.isFinite(opts.modelScores!.get(pool[i].md5)))
        .toSorted((a, b) => opts.modelScores!.get(pool[b].md5)! - opts.modelScores!.get(pool[a].md5)!)
        .slice(0, 150);
      for (const idx of byModel) contenderTier.push(idx);
    }
  }
  const contenderWeight = (i: number) => (pool[i].matches <= 1 ? 3 : 1) / Math.sqrt(1 + pool[i].matches);

  function chooseTopQualifier() {
    if (!contenderTier.length || !topTier.length) return;
    const first = weighted(contenderTier, contenderWeight, rng)!;
    const start = contenderTier.indexOf(first);
    const probes = Math.min(contenderTier.length, 64);
    for (let i = 0; i < probes; i++) {
      const a = contenderTier[(start + i) % contenderTier.length];
      const left = pool[a], denied = blocked.get(left.md5);
      let length = 0;
      for (const b of topTier) {
        const other = pool[b];
        if (other.md5 === left.md5 || denied?.has(other.md5) || !anchorOk(left, other)) continue;
        opponents[length++] = b;
      }
      if (!length) continue;
      opponents.length = length;
      const pickOpponent = () =>
        weighted(opponents, (j) => weight(j) / (1 + Math.abs(left.elo - pool[j].elo) / 140), rng)!;
      const b = pickOpponent();
      if (distinct(a, b)) return { left, right: pool[b] };
      length = 0;
      for (const j of opponents) {
        if (distinct(a, j)) opponents[length++] = j;
      }
      opponents.length = length;
      if (length) return { left, right: pool[pickOpponent()] };
    }
  }

  function choose(candidates: number[], mode: "random" | "balanced" | "explore" | "inbox" | "top") {
    let sourceCandidates = candidates;
    if (anchorSet) {
      const anchored = candidates.filter((i) => anchorSet.has(pool[i].md5));
      sourceCandidates = anchored.length ? anchored : anchorIndices!;
    }
    if (!sourceCandidates.length) return;
    const opponentPool = anchorSet && nonAnchorIndices!.length ? nonAnchorIndices! : indices;
    if (mode === "random") {
      for (let i = 0; i < 32; i++) {
        const a = randomItem(sourceCandidates, rng), b = randomItem(opponentPool, rng);
        if (eligible(a, b)) return { left: pool[a], right: pool[b] };
      }
    }
    const ordered = mode === "explore" || mode === "inbox"
      ? (anchorSet ? opponentPool.toSorted((a, b) => pool[a].elo - pool[b].elo) : (byElo ??= indices.toSorted((a, b) => pool[a].elo - pool[b].elo)))
      : mode === "top"
        ? (anchorSet ? topTier.filter((i) => !nonAnchorIndices!.length || !anchorSet.has(pool[i].md5)) : candidates)
        : opponentPool;
    const effectiveOrdered = ordered.length ? ordered : opponentPool;
    const first = mode === "balanced" || mode === "top"
      ? weighted(sourceCandidates, weight, rng)!
      : randomItem(sourceCandidates, rng);
    const start = sourceCandidates.indexOf(first);
    function draw(left: ArenaItem) {
      if (mode === "top") {
        return weighted(opponents, (j) => 1 / (1 + Math.abs(left.elo - pool[j].elo) / 80), rng)!;
      }
      if (mode === "balanced") {
        return weighted(opponents, (j) => weight(j) / (1 + Math.abs(left.elo - pool[j].elo) / 50), rng)!;
      }
      if (mode === "random") return randomItem(opponents, rng);
      const quantile = (Math.floor(rng() * 5) + rng()) / 5;
      return opponents[Math.floor(quantile * opponents.length)];
    }
    // Exhaust small pools. Bound both anchor probes and work per mode on large pools.
    const probes = mode === "top"
      ? sourceCandidates.length
      : Math.min(sourceCandidates.length, 128, Math.ceil(32768 / Math.max(1, effectiveOrdered.length)));
    for (let i = 0; i < probes; i++) {
      const a = sourceCandidates[(start + i) % sourceCandidates.length];
      const left = pool[a], denied = blocked.get(left.md5);
      let length = 0;
      for (const b of effectiveOrdered) {
        const other = pool[b];
        if (other.md5 === left.md5 || denied?.has(other.md5) || !anchorOk(left, other)) continue;
        if (mode === "balanced" && Math.abs(other.elo - left.elo) > 220) continue;
        opponents[length++] = b;
      }
      if (!length) continue;
      opponents.length = length;
      // Usually a single hash comparison suffices. On a collision compact
      // the same buffer in place, preserving Elo order for quantile draws.
      const b = draw(left);
      if (distinct(a, b)) return { left, right: pool[b] };
      length = 0;
      for (const j of opponents) {
        if (distinct(a, j)) opponents[length++] = j;
      }
      opponents.length = length;
      if (length) return { left, right: pool[draw(left)] };
    }
  }
  // When fresh choices run out, reuse the oldest eligible pair first.
  let byMd5: Map<string, number> | undefined;
  function rematch(mode: ArenaMatchMode) {
    if (!recent.length) return;
    byMd5 ??= new Map(indices.map((i) => [pool[i].md5, i]));
    while (recent.length) {
      const match = recent.pop()!;
      const a = byMd5.get(match.left_md5), b = byMd5.get(match.right_md5);
      if (a === undefined || b === undefined || a === b || !distinct(a, b)) continue;
      const left = pool[a], right = pool[b];
      if (!anchorOk(left, right)) continue;
      if (mode === "balanced" && Math.abs(left.elo - right.elo) > 220) continue;
      return { left, right };
    }
  }
  let freshCache: number[] | undefined;
  let batchMode = requestedMode;
  for (let i = 0; i < count; i++) {
    let mode = batchMode;
    if (mode === "mixed") {
      const draw = rng();
      mode = draw < 0.35 ? "smart" : draw < 0.65 ? "balanced" : draw < 0.85 ? "random" : "explore";
    }
    let selected;
    if (mode === "bridge" || mode === "top") {
      if (mode === "bridge") {
        selected = bridge!(eligible);
      } else {
        const tryQualifier = !anchorSet && contenderTier.length > 0 && rng() >= 0.72;
        selected = tryQualifier ? (chooseTopQualifier() ?? choose(topTier, "top")) : choose(topTier, "top");
      }
      if (!selected) mode = batchMode = "balanced";
    }
    if (mode === "smart") {
      selected = smart!.choose(eligible);
      if (!selected) mode = "balanced";
    }
    if (mode === "explore" || mode === "inbox") {
      const fresh = freshCache ??= indices.filter((j) =>
        pool[j].source === "inbox" || (mode === "explore" && !pool[j].matches)
      );
      selected = choose(fresh, mode);
      if (!selected) mode = "balanced";
      else if (selected.left.source === "inbox") mode = "inbox";
    }
    if (mode === "balanced") {
      selected = choose(indices, mode);
      if (!selected && requestedMode !== "balanced") mode = "random";
    }
    if (mode === "random") selected = choose(indices, mode);
    selected ??= rematch(mode);
    if (!selected) break;
    const { left, right } = selected;
    smart?.observe(left.md5, right.md5);
    exclude(left.md5, right.md5);
    present(left, right, mode);
  }
  return pairs;
}

function variantMetrics(members: ArenaItem[]) {
  let min_elo = Infinity, max_elo = -Infinity, total_matches = 0;
  for (const item of members) {
    min_elo = Math.min(min_elo, item.elo);
    max_elo = Math.max(max_elo, item.elo);
    total_matches += item.matches;
  }
  return { min_elo, max_elo, span_elo: max_elo - min_elo, total_matches };
}

type SimilarityGraph = Map<string, Map<string, number>>;

function* partitionVariants(nodes: string[], graph: SimilarityGraph, dismissedSet: ReadonlySet<string>) {
  const conflicts = (a: string, b: string) => dismissedSet.size > 0 && dismissedSet.has(pairKey(a, b));
  if (nodes.length <= 16) {
    let clean = true;
    for (let i = 0; clean && i < nodes.length; i++) {
      for (let j = i + 1; j < nodes.length; j++) {
        if (conflicts(nodes[i], nodes[j])) {
          clean = false;
          break;
        }
      }
    }
    if (clean) {
      yield nodes;
      return;
    }
  }
  // Update incident weights as each card is removed, without rescanning all edges.
  const remaining = new Map<string, number>();
  for (const node of nodes) {
    let sum = 0;
    for (const sim of graph.get(node)!.values()) sum += sim;
    remaining.set(node, sum);
  }
  while (remaining.size > 1) {
    let seed = "", best = 0;
    for (const [node, sum] of remaining) {
      if (sum > best || (sum === best && node < seed)) {
        seed = node;
        best = sum;
      }
    }
    if (best < VARIANT_MIN_SIMILARITY / 2) break; // Only isolated nodes and rounding error remain.
    const neighbors = [...graph.get(seed)!].filter(([node]) => remaining.has(node))
      .sort(([a, x], [b, y]) => y - x || compareMd5(a, b));
    const card = [seed];
    for (const [node] of neighbors) {
      if (card.length >= 16) break;
      if (card.some((member) => conflicts(member, node))) continue;
      card.push(node);
    }
    if (card.length >= 2) yield card;
    for (const node of card) remaining.delete(node);
    for (const node of card) {
      for (const [other, sim] of graph.get(node)!) {
        if (remaining.has(other)) remaining.set(other, remaining.get(other)! - sim);
      }
    }
  }
}

export function buildVariantCandidateClusters(
  visibleByMd5: ReadonlyMap<string, ArenaItem>,
  variantPairs: readonly VariantPair[],
  minSim = VARIANT_HARD_SIMILARITY,
  dismissedSet: ReadonlySet<string> = new Set(),
  groupedMd5s: ReadonlySet<string> = new Set(),
) {
  const graph: SimilarityGraph = new Map();
  function connect(a: string, b: string, sim: number) {
    if (!graph.has(a)) graph.set(a, new Map());
    const edges = graph.get(a)!;
    edges.set(b, Math.max(edges.get(b) ?? 0, sim));
  }
  for (const [a, b, sim] of variantPairs) {
    if (a === b || !Number.isFinite(sim) || sim < minSim || !visibleByMd5.has(a) || !visibleByMd5.has(b) ||
      groupedMd5s.has(a) || groupedMd5s.has(b) || dismissedSet.has(pairKey(a, b))) continue;
    connect(a, b, sim);
    connect(b, a, sim);
  }
  const seen = new Set<string>();
  const clusters = [];
  for (const root of graph.keys()) {
    if (seen.has(root)) continue;
    const nodes = [root];
    seen.add(root);
    for (const node of nodes) {
      for (const other of graph.get(node)!.keys()) {
        if (seen.has(other)) continue;
        seen.add(other);
        nodes.push(other);
      }
    }
    for (const ids of partitionVariants(nodes, graph, dismissedSet)) {
      let min_sim = Infinity, max_sim = -Infinity, sum = 0, count = 0;
      for (let i = 0; i < ids.length; i++) {
        const edges = graph.get(ids[i])!;
        for (let j = 0; j < i; j++) {
          const sim = edges.get(ids[j]);
          if (sim === undefined) continue;
          min_sim = Math.min(min_sim, sim);
          max_sim = Math.max(max_sim, sim);
          sum += sim;
          count++;
        }
      }
      const members = ids.map(md5 => visibleByMd5.get(md5)!).sort(byRating);
      const played = members.findIndex(item => item.matches > 0);
      if (played > 0) members.unshift(...members.splice(played, 1));
      clusters.push({
        members, suggested_primary_md5: members[0].md5, min_sim, avg_sim: sum / count, max_sim,
        ...variantMetrics(members),
      });
    }
  }
  return clusters;
}

function variantHashes(value: unknown) {
  if (!Array.isArray(value)) throw new HttpError(400, "Укажите список MD5.");
  return value.map(checksum);
}

function variantGroupId(value: unknown) {
  if (typeof value !== "string" || !value.trim()) throw new HttpError(400, "Проверьте идентификатор группы.");
  return value;
}

function filters(params: URLSearchParams, sfw: boolean): ArenaFilters {
  return {
    source: choice(params.get("source") ?? "all", ["all", ...SOURCES], "source"),
    gallery: choice(params.get("gallery") ?? "all", ["all", ...GALLERIES], "gallery"),
    rating: sfw ? "general" : choice(params.get("rating") ?? "all", ["all", ...RATINGS], "rating"),
    label: choice(params.get("label") ?? "all", ["all", "1", "0", "unlabelled"], "label"),
  };
}

function integer(value: unknown, fallback: number) {
  if (value == null) return fallback;
  if (typeof value === "string" && /^-?\d+$/.test(value)) value = Number(value);
  if (typeof value !== "number" || !Number.isSafeInteger(value)) {
    throw new HttpError(400, "Укажите целое число.");
  }
  return value;
}

function ratingOptions(body: Record<string, unknown>, vote = false) {
  const mode = body.rating_mode ?? (vote ? undefined : body.mode);
  const ratingMode = mode === undefined ? undefined : choice(mode, RATING_MODES, "rating_mode");
  const priorStd = body.prior_std;
  if (priorStd !== undefined) validatePrior(priorStd);
  const groupPriorStd = body.group_prior_std;
  if (groupPriorStd !== undefined && groupPriorStd !== null && groupPriorStd !== 0) {
    validatePrior(groupPriorStd);
  }
  return { ratingMode, priorStd, groupPriorStd };
}

function optionalId(value: unknown) {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || !value.trim()) throw new HttpError(400, "Проверьте идентификатор боя.");
  return value;
}

function card(item: ArenaItem, source: Monbooru) {
  const { gallery, image_id, md5 } = item;
  const url = `/api/arena/image?${new URLSearchParams({ gallery, image_id, md5 })}`;
  const original = `${url}&kind=original`;
  const page = item.sha256 ? `${source.endpoint}/i/${item.sha256}` : original;
  return { ...item, preview_url: `${url}&kind=thumb`, original_url: original, monbooru_url: page, page };
}

function scoredCard(item: ArenaItem, source: Monbooru, scores: ReadonlyMap<string, number>) {
  return { ...card(item, source), model_score: scores.get(item.md5) ?? null };
}

async function imageResponse(deps: ArenaDeps, params: URLSearchParams, signal: AbortSignal) {
  const { image_id, md5 } = identity(params.get("image_id"), params.get("md5"));
  const gallery = choice(params.get("gallery"), GALLERIES, "gallery");
  const kind = choice(params.get("kind") ?? "thumb", ["thumb", "original"], "kind");
  function storedAllowed() {
    const rating = deps.store.ratingByMd5(md5);
    return rating === undefined || rating === "general";
  }
  if (deps.isSfw?.()) assertSfwAllowed(storedAllowed(), true);
  const source = deps.getMonbooru();
  async function openImage(gallery: string, image_id: string) {
    const metadata = await source.open(`images/${image_id}`, gallery, {}, { signal });
    let actual, row: ImageRow;
    try {
      row = await metadata.json();
      actual = { ...identity(row.id, row.md5), gallery: row.gallery };
    } catch {
      signal.throwIfAborted();
      throw new HttpError(502, "Monbooru вернул некорректные данные изображения.");
    }
    assertSfwAllowed(isGeneralRating(row), Boolean(deps.isSfw?.()));
    if (
      actual.image_id !== image_id || actual.md5 !== md5 || (actual.gallery && actual.gallery !== gallery)
    ) {
      throw new HttpError(409, "Файл в галерее изменился. Обновите страницу.");
    }
    const file = await source.open(
      `images/${image_id}/${kind === "thumb" ? "thumbnail" : "file"}`,
      gallery,
      {},
      { signal },
    );
    return { file, row };
  }

  const { file, row } = await openImage(gallery, image_id).catch(async (error) => {
    if (!(error instanceof HttpError && error.status === 404)) throw error;
    // Approval can move the original from streaming and assign it a new ID.
    for (const row of await source.matches([md5], "md5", "", signal)) {
      if (row.is_missing || row.md5?.toLowerCase() !== md5) continue;
      const target = source.galleryFor(row);
      const id = identity(row.id, row.md5).image_id;
      if (target === gallery && id === image_id) continue;
      try {
        return await openImage(target, id);
      } catch (other) {
        if (!(other instanceof HttpError && other.status === 404)) throw other;
      }
    }
    throw error;
  });
  const mime = file.headers.get("content-type")?.split(";", 1)[0].trim().toLowerCase();
  if (!file.body || !mime || (!IMAGE_MIMES.has(mime) && mime !== "image/jxl")) {
    await file.body?.cancel();
    throw new HttpError(502, "Monbooru не вернул изображение.");
  }
  if (deps.isSfw?.() && (!isGeneralRating(row) || !storedAllowed())) {
    await file.body.cancel();
    throw new HttpError(403, "Изображение скрыто глобальным режимом SFW.");
  }
  return new Response(file.body, {
    headers: {
      "Content-Type": mime,
      "Cache-Control": deps.isSfw ? "private, no-cache" : "private, max-age=300",
    },
  });
}

type Metadata = ReturnType<typeof arenaMetadata>;

function metadata(input: unknown) {
  const row = object(input);
  return arenaMetadata({ ...row, image_id: row.image_id ?? row.id });
}

function hasMetaTag(row: ImageRow, name: string) {
  return Array.isArray(row.tags) && row.tags.some(tag => tag?.category === "meta" && tag.name === name);
}

function tagLabel(row: ImageRow): 0 | 1 | null {
  if (hasMetaTag(row, "no_import")) return 0;
  if (hasMetaTag(row, "import")) return 1;
  return null;
}

async function inbox(deps: ArenaDeps, limit: number, signal: AbortSignal, sfw: boolean) {
  const seen = new Set(deps.store.readItems().map((item) => item.md5));
  const items: Metadata[] = [];
  const query = withSfwQuery(`${IMAGE_QUERY} inbox:true -meta:import -meta:no_import -meta:validation`, sfw);
  for await (const row of deps.getMonbooru().scan("streaming", query, "desc", undefined, 50, signal)) {
    if (row.is_missing || (sfw && !isGeneralRating(row))) continue;
    if (hasMetaTag(row, "validation")) continue;
    try {
      if (seen.has(checksum(row.md5))) continue;
      const item = metadata({ ...row, gallery: "streaming", source: "inbox", label: null });
      items.push(item);
      seen.add(item.md5);
    } catch {
      throw new HttpError(502, "Monbooru вернул некорректные данные изображения.");
    }
    if (items.length >= limit) break;
  }
  return items;
}

async function defaultGalleryRows(
  deps: ArenaDeps,
  rawQuery: string,
  limit: number,
  signal: AbortSignal,
  sfw: boolean,
) {
  const query = boundedText(rawQuery, 1024, "Запрос monbooru").trim();
  const source = deps.getMonbooru();
  if (!source.config.token) throw new HttpError(409, "Подключите Monbooru для загрузки изображений из default.");
  const { items: existing, validationMd5s } = deps.store.readSnapshot({ withValidation: true });
  const seen = new Set(existing.map((item) => item.md5));
  const incoming: Metadata[] = [];
  const effective = searchQuery(withSfwQuery(query ? `${query} -meta:validation` : "-meta:validation", sfw), IMAGE_QUERY);
  for await (const row of source.scan("default", effective, "desc", undefined, 100, signal)) {
    if (row.is_missing || !row.md5 || (sfw && !isGeneralRating(row)) || hasMetaTag(row, "validation")) continue;
    try {
      const md5 = checksum(row.md5);
      if (seen.has(md5) || validationMd5s?.has(md5)) continue;
      const item = metadata({ ...row, gallery: "default", source: "manual", label: tagLabel(row) });
      incoming.push(item);
      seen.add(md5);
    } catch {
      throw new HttpError(502, "Monbooru вернул некорректные данные изображения.");
    }
    if (incoming.length >= limit) break;
  }
  return incoming;
}

async function initialRatings(deps: ArenaDeps, items: Metadata[], signal: AbortSignal) {
  const scores: Record<string, number> = {};
  const predict = deps.scoreBootstrap;
  if (predict && items.length) {
    try {
      Object.assign(scores, await predict(items.map(({ md5, sha256 }) => ({ md5, sha256 })), signal));
      const misses = items.filter((item) => !Number.isFinite(scores[item.md5]));
      if (misses.length && exists(deps.bootstrapCheckpointPath)) {
        const source = deps.getMonbooru();
        for (let start = 0; start < misses.length; start += 4) {
          const batch = await Promise.all(
            misses.slice(start, start + 4).map(async ({ md5, gallery, image_id, sha256 }) => {
              try {
                const file = await source.original(md5, gallery, image_id, signal);
                return { md5, sha256, data: base64(file.bytes) };
              } catch (error) {
                if (!(error instanceof HttpError)) throw error;
                return null;
              }
            }),
          );
          const inputs = batch.filter((input) => input !== null);
          if (inputs.length) Object.assign(scores, await predict(inputs, signal));
        }
      }
    } catch {
      signal.throwIfAborted();
      // Initial ratings are optional. Keep any completed predictions.
    }
  }
  signal.throwIfAborted();
  return items.map((item) => ({
    ...item,
    init_elo: Number.isFinite(scores[item.md5]) ? scores[item.md5] : ELO_CENTER,
  }));
}

async function tagTrainImport(
  deps: ArenaDeps,
  item: ArenaItem,
  sfwEnabled: boolean,
  signal: AbortSignal,
): Promise<"tagged" | "skipped"> {
  const source = deps.getMonbooru();
  if (!source.config.token) return "skipped";
  const meta = await source.open(`images/${item.image_id}`, item.gallery, {}, { signal });
  const row: ImageRow = await meta.json();
  if (
    row.is_missing || !row.md5 || checksum(row.md5) !== item.md5 ||
    (sfwEnabled && !isGeneralRating(row)) ||
    hasMetaTag(row, "train_import") || hasMetaTag(row, "import") ||
    hasMetaTag(row, "no_import") || hasMetaTag(row, "validation")
  ) {
    return "skipped";
  }
  const res = await source.open(`images/${item.image_id}/tags`, item.gallery, {}, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ tags: ["meta:train_import"], via: "monlearner" }),
    signal,
  });
  await res.body?.cancel();
  return "tagged";
}

interface JobState {
  status: "idle" | "running" | "failed" | "succeeded";
  message: string;
  log: string[];
  run_id: string | null;
}

function terminate(child: Deno.ChildProcess) {
  try {
    child.kill("SIGTERM");
  } catch { /* Already exited. */ }
  const timer = setTimeout(() => {
    try {
      child.kill("SIGKILL");
    } catch { /* Already exited. */ }
  }, 3_000);
  return child.status.finally(() => clearTimeout(timer));
}

class BootstrapJob {
  state: JobState = { status: "idle", message: "", log: [], run_id: null };
  private child?: Deno.ChildProcess;
  private finished = Promise.resolve();
  private closed = false;
  private starting = false;

  constructor(private onSuccess: () => void) {}

  private async log(stream: ReadableStream<Uint8Array<ArrayBuffer>>, token: string) {
    const line = (text: string) => {
      if (token) text = text.replaceAll(token, "***");
      text = text.trimEnd().slice(0, 2000);
      if (!text) return;
      if (text.startsWith("MONLEARNER_PROGRESS\t")) {
        this.state.message = text = text.slice("MONLEARNER_PROGRESS\t".length);
      }
      this.state.log.push(text);
      if (this.state.log.length > 40) this.state.log.shift();
    };
    let pending = "";
    for await (const chunk of stream.pipeThrough(new TextDecoderStream())) {
      const lines = (pending + chunk).split("\n");
      pending = lines.pop()!.slice(0, 4096);
      for (const text of lines) line(text);
    }
    if (pending) line(pending);
  }

  private async monitor(child: Deno.ChildProcess, token: string) {
    const streams = [child.status, this.log(child.stdout, token), this.log(child.stderr, token)] as const;
    try {
      const [exit] = await Promise.all(streams);
      if (exit.success) this.onSuccess();
      this.state.status = exit.success ? "succeeded" : "failed";
      this.state.message = exit.success
        ? "Арена инициализирована."
        : `Ошибка инициализации Арены. Код выхода ${exit.code}.`;
    } catch {
      await terminate(child);
      await Promise.allSettled(streams);
      this.state.status = "failed";
      this.state.message = "Не удалось прочитать журнал инициализации Арены.";
    } finally {
      this.child = undefined;
    }
  }

  async start(deps: ArenaDeps, request: Request) {
    if (this.closed || this.starting || this.child) {
      throw new HttpError(409, "Инициализация Арены уже идёт или сервер остановлен.");
    }
    const heavyJob = deps.heavyJob;
    if (heavyJob?.busy) throw new HttpError(409, "Дождитесь завершения текущего обучения.");
    this.starting = true;
    if (heavyJob) heavyJob.busy = true;
    try {
      const body = await readJson(request);
      if (this.closed) throw new HttpError(409, "Сервер остановлен.");
      return this.spawn(deps, body);
    } finally {
      this.starting = false;
      if (heavyJob && !this.child) heavyJob.busy = false;
    }
  }

  private spawn(deps: ArenaDeps, body: Record<string, unknown>) {
    for (const key of ["offline", "external_embeddings"]) {
      if (body[key] !== undefined && typeof body[key] !== "boolean") {
        throw new HttpError(400, `Проверьте поле ${key}.`);
      }
    }
    const offline = body.offline === true;
    const source = offline ? undefined : deps.getMonbooru().config;
    if (source && !source.token) throw new HttpError(409, "Подключите Monbooru или выберите офлайн-режим.");
    const args = [
      "-u",
      "python/cli.py",
      "init-arena",
      "--arena-dir",
      deps.arenaDir,
      "--checkpoint",
      deps.checkpointPath,
      "--cache",
      deps.cacheDir,
      "--device",
      deps.device,
    ];
    if (deps.bootstrapCheckpointPath !== join(deps.arenaDir, "arena-bootstrap.pt")) {
      args.push("--bootstrap-output", deps.bootstrapCheckpointPath);
    }
    if (deps.weights) args.push("--weights", deps.weights);
    if (source) {
      args.push("--monbooru-url", monbooruEndpoint(source.url, deps.monbooruForward));
      const embed = body.external_embeddings === false ? undefined : deps.monembeddb?.();
      if (embed?.url) args.push("--monembeddb-url", embed.url);
      else if (embed?.ssh) args.push("--monembeddb-ssh", embed.ssh);
    } else {
      args.push("--offline");
      const dataset = deps.importDataset ??
        (deps.reportPath && exists(deps.reportPath) ? deps.reportPath : undefined);
      if (dataset) args.push("--dataset", dataset);
    }
    const python = join(ROOT, ".venv/bin/python"), local = exists(python);
    const token = source?.token ?? "";
    this.state = { status: "running", message: "Инициализирую Арену…", log: [], run_id: crypto.randomUUID() };
    try {
      this.child = new Deno.Command(local ? python : "uv", {
        args: local
          ? args
          : ["run", "--locked", ...(offline ? ["--offline"] : []), "--project", ROOT, "python", ...args],
        cwd: ROOT,
        stdin: "null",
        stdout: "piped",
        stderr: "piped",
        env: { MONLEARNER_TRAINING_PROGRESS: "1", MONBOORU_TOKEN: token },
      }).spawn();
    } catch {
      this.state.status = "failed";
      this.state.message = "Не удалось запустить инициализацию Арены.";
      throw new HttpError(502, this.state.message);
    }
    this.finished = this.monitor(this.child, token).finally(() => {
      if (deps.heavyJob) deps.heavyJob.busy = false;
    });
    return this.state;
  }

  async close() {
    this.closed = true;
    if (this.child) await terminate(this.child);
    await this.finished;
  }
}

export function registerArena(router: Router, deps: ArenaDeps): () => Promise<void> {
  const { store } = deps;
  async function getModelScores() {
    try {
      return await deps.getModelScores?.() ?? new Map<string, number>();
    } catch {
      return new Map<string, number>();
    }
  }
  const sfw = () => deps.isSfw?.() ?? routerSfw.get(router)?.enabled() ?? false;
  const sfwVersion = () => routerSfw.get(router)?.version() ?? 0;
  const guard = guardSfwRoutes(sfw, sfwVersion);
  const job = new BootstrapJob(() => store.flush());
  const queryCache = new Map<string, { at: number; md5s: ReadonlySet<string>; scannedDefault: boolean }>();
  const pendingDefaultItems = new Map<string, ArenaItem>();
  const taggedTrainImport = new Set<string>();

  async function resolveQueryFilter(
    rawQuery: string,
    gallery: ArenaFilters["gallery"],
    ingestDefault: boolean,
    signal: AbortSignal,
    ingestLimit = 50,
  ): Promise<{ allowedMd5s?: ReadonlySet<string>; extraItems: ArenaItem[] }> {
    const trimmed = boundedText(rawQuery, 1024, "Запрос monbooru").trim();
    if (!trimmed) return { allowedMd5s: undefined, extraItems: [] };
    const source = deps.getMonbooru();
    if (!source.config.token) throw new HttpError(409, "Подключите Monbooru для фильтрации по запросу.");
    const enabled = sfw(), version = sfwVersion();
    const galleries = gallery && gallery !== "all" ? [gallery] : [...GALLERIES];
    const shouldScanDefault = ingestDefault && galleries.includes("default");
    const cacheKey = JSON.stringify([
      source.config.url, source.config.token, version, enabled, galleries.join(","), trimmed,
    ]);
    const cached = queryCache.get(cacheKey);
    const collectPending = (md5s: ReadonlySet<string>) => {
      if (!shouldScanDefault) return [];
      const extra: ArenaItem[] = [];
      for (const md5 of md5s) {
        const candidate = pendingDefaultItems.get(md5);
        if (!candidate || store.itemByMd5(md5)) continue;
        if (enabled && candidate.rating !== "general") continue;
        extra.push(candidate);
      }
      return extra;
    };
    if (cached && Date.now() - cached.at <= 30_000 && (!shouldScanDefault || cached.scannedDefault)) {
      return { allowedMd5s: cached.md5s, extraItems: collectPending(cached.md5s) };
    }
    const snapshot = shouldScanDefault ? store.readSnapshot({ withValidation: true }) : undefined;
    const seen = shouldScanDefault ? new Set(snapshot!.items.map((item) => item.md5)) : undefined;
    const validationMd5s = snapshot?.validationMd5s;
    const allowedMd5s = new Set<string>();
    const incoming: Metadata[] = [];
    const effective = searchQuery(withSfwQuery(trimmed, enabled), IMAGE_QUERY);
    for (const target of galleries) {
      for await (const row of source.scan(target, effective, "asc", undefined, 200, signal)) {
        if (sfw() !== enabled || sfwVersion() !== version) {
          throw new HttpError(403, "Режим SFW изменился во время запроса — повторите запрос");
        }
        if (row.is_missing || !row.md5 || (enabled && !isGeneralRating(row))) continue;
        let md5: string;
        try {
          md5 = checksum(row.md5);
        } catch {
          continue;
        }
        allowedMd5s.add(md5);
        if (
          shouldScanDefault && target === "default" && incoming.length < ingestLimit &&
          !seen!.has(md5) && !pendingDefaultItems.has(md5) &&
          !validationMd5s?.has(md5) && !hasMetaTag(row, "validation")
        ) {
          try {
            incoming.push(metadata({ ...row, gallery: "default", source: "manual", label: tagLabel(row) }));
            seen!.add(md5);
          } catch { /* Skip malformed candidate metadata during query lookup. */ }
        }
      }
    }
    if (incoming.length) {
      const scored = await initialRatings(deps, incoming, signal);
      if (sfw() !== enabled || sfwVersion() !== version) {
        throw new HttpError(403, "Режим SFW изменился во время запроса — повторите запрос");
      }
      const now = new Date().toISOString();
      for (const row of scored) {
        if (pendingDefaultItems.size >= 500) pendingDefaultItems.delete(pendingDefaultItems.keys().next().value!);
        pendingDefaultItems.set(row.md5, {
          ...row,
          elo: row.init_elo,
          score: 0,
          matches: 0,
          wins: 0,
          losses: 0,
          draws: 0,
          updated_at: now,
        });
      }
    }
    if (queryCache.size >= 8) queryCache.delete(queryCache.keys().next().value!);
    queryCache.set(cacheKey, { at: Date.now(), md5s: allowedMd5s, scannedDefault: shouldScanDefault });
    return { allowedMd5s, extraItems: collectPending(allowedMd5s) };
  }

  async function challengerScores(signal: AbortSignal): Promise<ChallengerScores> {
    if (deps.getChallengerScores) return await deps.getChallengerScores(signal);
    return {
      available: false, problem: "Нет обученного чекпойнта для сравнения.",
      active_revision: null, candidate_revision: null, active: {}, candidate: {},
    };
  }

  router.get("/api/arena/state", () =>
    json({
      ...store.stats(sfw()),
      bootstrap_job: job.state,
    }));
  router.get("/api/arena/challenger-summary", async ({ request }) => {
    const scores = await challengerScores(request.signal);
    return json(challengerSummary(store, scores, sfw()));
  });
  router.get("/api/arena/pairs", async ({ url, request }) => {
    const params = url.searchParams;
    const mode = choice(params.get("mode") ?? "mixed", MATCH_MODES, "mode");
    const includeValidation = choice(
      params.get("include_validation") ?? "0",
      ["0", "1"],
      "include_validation",
    );
    const ingestDefault = choice(
      params.get("ingest_default") ?? "0",
      ["0", "1"],
      "ingest_default",
    ) === "1";
    const queryOneSide = choice(
      params.get("query_one_side") ?? "0",
      ["0", "1"],
      "query_one_side",
    ) === "1";
    const filter = filters(params, sfw());
    const rawQuery = params.get("query") ?? params.get("monbooru_query") ?? "";
    const { allowedMd5s, extraItems } = await resolveQueryFilter(
      rawQuery, filter.gallery, ingestDefault, request.signal,
    );
    const scores = mode === "challenger" ? await challengerScores(request.signal) : undefined;
    const needsSignals = mode === "smart" || mode === "mixed";
    const signals = needsSignals ? await deps.getArenaSignals?.() : undefined;
    const modelScores = mode === "top" ? await getModelScores() : undefined;
    const thresholdElo = needsSignals ? await deps.getThresholdElo?.() : undefined;
    const sfwNow = sfw();
    const effectiveFilter = sfwNow ? { ...filter, rating: "general" as const } : filter;
    const safeExtraItems = sfwNow ? extraItems.filter((item) => item.rating === "general") : extraItems;
    const { items, matches, validationMd5s, centerElo, priorStd } = store.readSnapshot({
      withValidation: mode === "challenger" || includeValidation === "0",
      extraItems: safeExtraItems,
    });
    const variantPairs = store.readVariants();
    const { groups: variantGroups, dismissed: dismissedPairs } = store.readVariantGroups();
    const pairs = selectPairs(items, matches, {
      ...effectiveFilter,
      allowedMd5s: queryOneSide && allowedMd5s ? undefined : allowedMd5s,
      anchorMd5s: queryOneSide && allowedMd5s ? allowedMd5s : undefined,
      variantPairs,
      variantGroups,
      dismissedPairs,
      modelScores,
      rng: deps.rng,
      validationMd5s,
      priorStd,
      thresholdElo: thresholdElo ?? deps.thresholdElo ?? centerElo,
      uncertaintyByMd5: signals?.uncertaintyByMd5 ?? (needsSignals ? deps.uncertaintyByMd5 : undefined),
      disagreementByMd5: signals?.disagreementByMd5 ?? (needsSignals ? deps.disagreementByMd5 : undefined),
      mode,
      challengerScores: scores,
      count: integer(params.get("count"), 6),
      exclude: params.getAll("exclude").filter(Boolean),
      exclude_md5: params.getAll("exclude_md5"),
    });
    const source = deps.getMonbooru();
    return json({
      pairs: pairs.map((pair) => ({
        ...pair,
        left: card(pair.left, source),
        right: card(pair.right, source),
      })),
    });
  });
  router.get(
    "/api/arena/image",
    ({ url, request }) => imageResponse(deps, url.searchParams, request.signal),
  );
  router.post("/api/arena/vote", async ({ request }) => {
    const body = await readJson(request);
    const options = ratingOptions(body, true);
    const mode = choice(body.mode ?? "mixed", MATCH_MODES, "mode");
    const leftMd5 = checksum(body.left_md5);
    const rightMd5 = checksum(body.right_md5);
    const sfwEnabled = sfw();
    const toInsert: ArenaItem[] = [];
    for (const md5 of [leftMd5, rightMd5]) {
      const pending = pendingDefaultItems.get(md5);
      if (pending) toInsert.push(pending);
    }
    const result = store.recordVote({
      matchId: optionalId(body.match_id),
      leftMd5,
      rightMd5,
      sfw: sfwEnabled,
      outcome: choice(body.outcome, OUTCOMES, "outcome"),
      mode,
      pendingItems: toInsert,
      ...options,
    });
    for (const row of toInsert) pendingDefaultItems.delete(row.md5);
    const trainImportTagged: string[] = [];
    let trainImportWarning: string | undefined;
    for (const md5 of [leftMd5, rightMd5]) {
      if (taggedTrainImport.has(md5)) continue;
      const item = store.itemByMd5(md5);
      if (!item || item.label !== null) continue;
      try {
        const outcome = await tagTrainImport(deps, item, sfw(), request.signal);
        taggedTrainImport.add(md5);
        if (outcome === "tagged") trainImportTagged.push(md5);
      } catch {
        trainImportWarning = "Голос сохранён, но не удалось добавить meta:train_import в Monbooru.";
      }
    }
    return json({
      ...result,
      ...(trainImportTagged.length ? { train_import_tagged: trainImportTagged } : {}),
      ...(trainImportWarning ? { train_import_warning: trainImportWarning } : {}),
    });
  });
  router.post("/api/arena/undo", async ({ request }) => {
    const body = await readJson(request);
    const { ratingMode, priorStd, groupPriorStd } = ratingOptions(body);
    return json(store.undoLastVote(ratingMode, priorStd, optionalId(body.expected_match_id), groupPriorStd, sfw()));
  });
  router.post("/api/arena/recompute", async ({ request }) => {
    const { ratingMode, priorStd, groupPriorStd } = ratingOptions(await readJson(request));
    return json(store.recompute(ratingMode, priorStd, groupPriorStd, sfw()));
  });
  router.get("/api/arena/leaderboard", async ({ url, request }) => {
    const params = url.searchParams;
    const sort = params.get("sort") ?? "elo";
    const suffix = /_(asc|desc)$/.exec(sort);
    const modelScores = await getModelScores();
    const filter = filters(params, sfw());
    const { allowedMd5s } = await resolveQueryFilter(
      params.get("monbooru_query") ?? "", filter.gallery, false, request.signal,
    );
    const playedOnly = params.get("played_only") === "1" || params.get("played_only") === "true";
    const collapseVariants = params.get("collapse_variants") === "1" || params.get("collapse_variants") === "true";
    const effectiveFilter = sfw() ? { ...filter, rating: "general" as const } : filter;
    const board = store.leaderboard({
      ...effectiveFilter,
      allowedMd5s,
      played_only: playedOnly,
      collapse_variants: collapseVariants,
      sort: sort === "conflict_desc"
        ? undefined
        : choice(sort.replace(/_(asc|desc)$/, ""), SORT_FIELDS, "sort"),
      conflictScores: sort === "conflict_desc" ? modelScores : undefined,
      order: choice(params.get("order") ?? suffix?.[1] ?? "desc", ["asc", "desc"], "order"),
      q: params.get("q") ?? params.get("query") ?? "",
      limit: integer(params.get("limit"), 50),
      offset: params.has("offset") ? integer(params.get("offset"), 0) : undefined,
      page: integer(params.get("page"), 1),
    });
    const source = deps.getMonbooru();
    return json({
      ...board,
      items: board.items.map((item, i) => ({
        ...scoredCard(item, source, modelScores),
        rank: board.offset + i + 1,
      })),
    });
  });
  router.get("/api/arena/variants", async ({ url }) => {
    const params = url.searchParams;
    const view = choice(params.get("view") ?? "candidates", ["candidates", "groups"], "view");
    const sort = choice(params.get("sort") ?? "sim_desc", ["sim_desc", "drift_desc", "size_desc"], "sort");
    const minSim = Number(params.get("min_sim") ?? VARIANT_HARD_SIMILARITY);
    if (!Number.isFinite(minSim) || minSim < VARIANT_MIN_SIMILARITY || minSim > 0.99) {
      throw new HttpError(400, "Проверьте поле min_sim.");
    }
    const limit = integer(params.get("limit"), 12), offset = integer(params.get("offset"), 0);
    if (limit < 1 || limit > 50 || offset < 0) throw new HttpError(400, "Проверьте limit и offset.");
    const q = (params.get("q") ?? "").trim().toLowerCase();
    const filter = filters(params, sfw());
    const modelScores = await getModelScores();
    const items = store.readItems();
    const variantPairs = store.readVariants();
    const { groups, dismissed } = store.readVariantGroups();
    const effectiveFilter = sfw() ? { ...filter, rating: "general" as const } : filter;
    const visibleByMd5 = new Map(filterItems(items, effectiveFilter).map(item => [item.md5, item]));
    const dismissedSet = new Set(dismissed.map(([a, b]) => pairKey(a, b)));
    const groupedMd5s = new Set(groups.flatMap(group => group.members));
    const allCandidates = buildVariantCandidateClusters(visibleByMd5, variantPairs, minSim, dismissedSet, groupedMd5s);
    const visibleGroups = groups.flatMap(({ id, primary_md5, updated_at, members: ids }) => {
      const members = ids.flatMap(md5 => visibleByMd5.get(md5) ?? []);
      if (!members.length) return [];
      return [{
        id, updated_at, members, ...variantMetrics(members),
        primary_md5: visibleByMd5.has(primary_md5) ? primary_md5 : null,
      }];
    });
    const visibleDismissed = dismissed.filter(([a, b]) => visibleByMd5.has(a) && visibleByMd5.has(b)).length;
    const summary = {
      groups_count: visibleGroups.length,
      grouped_items: visibleGroups.reduce((sum, group) => sum + group.members.length, 0),
      dismissed_pairs: visibleDismissed,
      candidate_clusters: allCandidates.length,
    };
    const source = deps.getMonbooru();
    const matches = (item: ArenaItem) => String(item.image_id).includes(q) || item.md5.includes(q);
    const scored = (item: ArenaItem) => scoredCard(item, source, modelScores);
    if (view === "groups") {
      const rows = visibleGroups.filter(group => !q || group.id.toLowerCase().includes(q) || group.members.some(matches));
      rows.sort((a, b) => {
        if (sort === "size_desc") return b.members.length - a.members.length;
        if (sort === "drift_desc") return b.span_elo - a.span_elo;
        return b.updated_at.localeCompare(a.updated_at) || b.max_elo - a.max_elo;
      });
      return json({
        view, summary, total: rows.length, limit, offset,
        groups: rows.slice(offset, offset + limit).map(row => ({ ...row, members: row.members.map(scored) })),
      });
    }
    const rows = allCandidates.filter(cluster => !q || cluster.members.some(matches));
    rows.sort((a, b) => {
      const sim = b.avg_sim - a.avg_sim, drift = b.span_elo - a.span_elo, size = b.members.length - a.members.length;
      if (sort === "size_desc") return size || sim || drift;
      if (sort === "drift_desc") return drift || sim || size;
      return sim || drift || size;
    });
    return json({
      view, summary, total: rows.length, limit, offset,
      candidates: rows.slice(offset, offset + limit).map(row => ({ ...row, members: row.members.map(scored) })),
    });
  });
  router.post("/api/arena/variants/confirm", async ({ request }) => {
    const body = await readJson(request);
    return json(store.confirmVariantGroup({
      members: variantHashes(body.members),
      primaryMd5: body.primary_md5 === undefined ? undefined : checksum(body.primary_md5),
      excludedMd5s: body.excluded_md5s === undefined ? undefined : variantHashes(body.excluded_md5s),
      sfw: sfw(),
    }));
  });
  router.post("/api/arena/variants/dismiss", async ({ request }) => {
    const body = await readJson(request);
    return json(store.dismissVariantPairs(variantHashes(body.md5s), sfw()));
  });
  router.post("/api/arena/variants/ungroup", async ({ request }) => {
    const body = await readJson(request);
    return json(store.ungroupVariants({
      groupId: body.group_id === undefined ? undefined : variantGroupId(body.group_id),
      md5: body.md5 === undefined ? undefined : checksum(body.md5),
      sfw: sfw(),
    }));
  });
  router.post("/api/arena/variants/primary", async ({ request }) => {
    const body = await readJson(request);
    return json(store.setVariantPrimary(variantGroupId(body.group_id), checksum(body.primary_md5), sfw()));
  });
  router.get("/api/arena/chains", guard(async ({ url, request }, enabled) => {
    const params = url.searchParams;
    const modelScores = await getModelScores();
    const filter = filters(params, enabled);
    const { allowedMd5s } = await resolveQueryFilter(
      params.get("monbooru_query") ?? "", filter.gallery, false, request.signal,
    );
    const data = store.chains({
      ...filter,
      sfw: enabled,
      allowedMd5s,
      sort: choice(params.get("sort") ?? "size_desc", CHAIN_SORTS, "sort"),
      min_size: integer(params.get("min_size"), 2),
      q: params.get("q") ?? params.get("query") ?? "",
      limit: integer(params.get("limit"), 20),
      offset: integer(params.get("offset"), 0),
    });
    const source = deps.getMonbooru();
    return json({
      ...data,
      chains: data.chains.map((chain) => ({
        ...chain,
        preview_items: chain.preview_items.map((item) => scoredCard(item, source, modelScores)),
      })),
    });
  }));
  const chainDetail = guard(async ({ url, params }: Context, enabled) => {
    const id = params.id ?? url.searchParams.get("id") ?? "";
    const rating = enabled ? "general" : choice(url.searchParams.get("rating") ?? "all", ["all", ...RATINGS], "rating");
    const modelScores = await getModelScores();
    const detail = store.chainDetail(id, { sfw: enabled || rating === "general" });
    const source = deps.getMonbooru();
    return json({
      ...detail,
      nodes: detail.nodes.map(({ item, degree }, i) => ({
        ...scoredCard(item, source, modelScores),
        degree,
        rank: i + 1,
      })),
    });
  });
  router.get("/api/arena/chain/:id", chainDetail);
  router.get("/api/arena/chain", chainDetail);
  router.post("/api/arena/ingest", async ({ request }) => {
    const { sfw: enabled, checkSfw } = captureSfw(sfw, sfwVersion);
    const body = await readJson(request);
    const { ratingMode, priorStd, groupPriorStd } = ratingOptions(body);
    if (body.overwrite !== undefined && typeof body.overwrite !== "boolean") {
      throw new HttpError(400, "Проверьте поле overwrite.");
    }
    const insertOnly = body.from !== undefined || body.overwrite !== true;
    let skipped = 0;
    let rows: Metadata[];
    if (body.from === "inbox" && body.items === undefined) {
      rows = await inbox(deps, Math.min(50, Math.max(1, integer(body.limit, 20))), request.signal, enabled);
    } else if (body.from === "default" && body.items === undefined) {
      const rawQuery = body.query === undefined ? "" : String(body.query);
      rows = await defaultGalleryRows(
        deps, rawQuery, Math.min(200, Math.max(1, integer(body.limit, 50))), request.signal, enabled,
      );
    } else if (body.from === undefined && Array.isArray(body.items)) {
      rows = body.items.map(metadata);
      const ratings = new Map<string, Metadata["rating"]>();
      for (const { md5, rating } of rows) {
        if (ratings.has(md5) && ratings.get(md5) !== rating) {
          throw new HttpError(400, "Противоречивые рейтинги изображения.");
        }
        ratings.set(md5, rating);
      }
      if (enabled) {
        const existing = new Map(store.readItems().map((row) => [row.md5, row.rating]));
        if (insertOnly) {
          rows = rows.filter((row) => {
            if (!existing.has(row.md5)) return true;
            skipped++;
            return false;
          });
        }
        for (const row of rows) {
          assertSfwAllowed((!existing.has(row.md5) || existing.get(row.md5) === "general") &&
            (row.rating === "unknown" || row.rating === "general"), enabled);
        }
        if (rows.length) {
          const source = deps.getMonbooru();
          for (const row of rows) {
            const response = await source.open(`images/${row.image_id}`, row.gallery, {}, { signal: request.signal });
            const meta: ImageRow = await response.json();
            checkSfw();
            assertSfwAllowed(Boolean(
              meta && !meta.is_missing && String(meta.id) === row.image_id &&
              meta.md5?.toLowerCase() === row.md5 && (!meta.gallery || meta.gallery === row.gallery) &&
              isGeneralRating(meta),
            ), enabled);
            row.rating = "general";
          }
        }
      }
    } else throw new HttpError(400, "Укажите изображения или выберите загрузку из ленты.");
    checkSfw();
    const scored = await initialRatings(deps, rows, request.signal);
    checkSfw();
    queryCache.clear();
    const result = store.upsertItems(scored, ratingMode, {
      insertOnly,
      overwrite: body.overwrite === true,
      priorStd,
      groupPriorStd,
      sfw: enabled,
    });
    return json({ ...result, skipped: result.skipped + skipped });
  });
  router.get("/api/arena/bootstrap", () => json(job.state));
  router.post(
    "/api/arena/bootstrap",
    async ({ request }) => json(await job.start(deps, request), 202),
  );
  return async () => {
    try {
      await job.close();
    } finally {
      store.flush();
    }
  };
}
