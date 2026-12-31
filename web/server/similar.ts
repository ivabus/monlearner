import { type Annotation, type ImageSize, partialPoint, ratingEntries } from "./annotation.ts";
import {
  digest,
  equalPoint,
  HttpError,
  identity,
  IMAGE_MIMES,
  json,
  key,
  type Rating,
  readJson,
  type Router,
} from "./http.ts";
import type { Inference } from "./inference.ts";
import { generalMatches, snapshot } from "./maps.ts";
import type { Monbooru } from "./monbooru.ts";
import { guardSfwRoutes, routerSfw } from "./predict.ts";
import { galleryName, type Labelled, type Recommendations } from "./recommendations.ts";
import { assertSfwAllowed, isGeneralRating } from "./sfw.ts";

const PAGE_SIZE = 12;
type Item = (Rating | Labelled) & { sha256?: string };
type Pair<T> = {
  left: T;
  right: T;
  bits?: number;
  similarity?: number;
  gap?: number | null;
};

function bitCount(value: number) {
  value -= value >>> 1 & 0x55555555;
  value = (value & 0x33333333) + (value >>> 2 & 0x33333333);
  return ((value + (value >>> 4) & 0x0F0F0F0F) * 0x01010101) >>> 24;
}

export function phashPairs<T extends Item>(
  items: T[],
  mode: string,
  axis: "both" | "x" | "y",
  maxBits: number,
  minGap: number,
  page: number,
  bucketPageSize = PAGE_SIZE,
) {
  const list = items.filter((row) => row.phash).map((row) => ({
    row,
    high: parseInt(row.phash!.slice(0, 8), 16),
    low: parseInt(row.phash!.slice(8), 16),
  }));
  function distance(left: typeof list[number], right: typeof list[number]) {
    return bitCount(left.high ^ right.high) + bitCount(left.low ^ right.low);
  }
  if (mode === "recommender") {
    const left = list.filter(({ row }) => "label" in row && row.label === 1);
    const right = list.filter(({ row }) => "label" in row && row.label === 0);
    const buckets = Array.from({ length: maxBits + 1 }, () => 0);
    for (const a of left) {
      for (const b of right) {
        const bits = distance(a, b);
        if (bits <= maxBits) buckets[bits]++;
      }
    }
    const count = buckets.reduce((sum, size) => sum + size, 0),
      pages = Math.max(1, Math.ceil(count / bucketPageSize));
    page = Math.min(page, pages);
    let offset = (page - 1) * bucketPageSize;
    const windows = buckets.map((length) => {
      const window = [
        Math.max(0, offset),
        Math.min(length, offset + bucketPageSize),
      ];
      offset -= length;
      return window;
    });
    const pairs: Pair<T>[] = [];
    if (count) {
      for (const a of left) {
        for (const b of right) {
          const bits = distance(a, b);
          if (bits > maxBits) continue;
          const window = windows[bits];
          if (window[1]-- > 0 && window[0]-- <= 0) {
            pairs.push({ left: a.row, right: b.row, bits });
          }
        }
        if (
          pairs.length >= Math.min(bucketPageSize, count - (page - 1) * bucketPageSize)
        ) break;
      }
    }
    pairs.sort((a, b) => a.bits! - b.bits!);
    return { covered: list.length, count, page, pages, pairs };
  }

  const pairs: Pair<T>[] = [];
  let limit = page * PAGE_SIZE;
  const compare = (a: Pair<T>, b: Pair<T>) => b.gap! - a.gap! || a.bits! - b.bits!;
  function scan(visit: (left: T, right: T, gap: number, bits: number) => void) {
    for (let i = 0; i < list.length; i++) {
      const a = list[i];
      for (let j = i + 1; j < list.length; j++) {
        const b = list[j], left = a.row, right = b.row;
        if (!("x" in left && "x" in right)) continue;
        const bits = distance(a, b);
        if (bits > maxBits) continue;
        const gap = axis === "both"
          ? Math.hypot(left.x - right.x, left.y - right.y)
          : Math.abs(left[axis] - right[axis]);
        if (gap > 0 && gap >= minGap) visit(left, right, gap, bits);
      }
    }
  }
  let count = 0, skip = 0, boundaryGap = Infinity, boundaryBits = 0;
  const deep = limit > 4096;
  if (deep) {
    // Select the first visible rank by the bytes of its positive IEEE-754 gap.
    // Even a wildly out-of-range page must not allocate one object per match.
    const bytes = new DataView(new ArrayBuffer(8));
    let low = 0, high = Infinity;
    for (let pos = 0; pos < 8; pos++) {
      const buckets = new Float64Array(256);
      scan((_l, _r, gap) => {
        if (gap < low || gap > high) return;
        bytes.setFloat64(0, gap);
        buckets[bytes.getUint8(pos)]++;
      });
      if (!pos) {
        count = buckets.reduce((a, b) => a + b, 0);
        page = Math.min(page, Math.max(1, Math.ceil(count / PAGE_SIZE)));
        skip = (page - 1) * PAGE_SIZE;
      }
      if (!count) break;
      let b = 255;
      while (skip >= buckets[b]) skip -= buckets[b--];
      bytes.setFloat64(0, low);
      bytes.setUint8(pos, b);
      low = bytes.getFloat64(0);
      for (let suffix = pos + 1; suffix < 8; suffix++) bytes.setUint8(suffix, 255);
      high = bytes.getFloat64(0);
    }
    boundaryGap = low;
    if (count) {
      const buckets = new Float64Array(65);
      scan((_l, _r, gap, bits) => {
        if (gap === boundaryGap) buckets[bits]++;
      });
      while (skip >= buckets[boundaryBits]) skip -= buckets[boundaryBits++];
    }
    limit = PAGE_SIZE;
  }
  scan((left, right, gap, bits) => {
    if (!deep) count++;
    else if (
      gap > boundaryGap ||
      (gap === boundaryGap && (bits < boundaryBits || (bits === boundaryBits && skip-- > 0)))
    ) return;
    if (pairs.length >= limit) {
      const cutoff = pairs[limit - 1];
      if (gap < cutoff.gap! || (gap === cutoff.gap && bits >= cutoff.bits!)) return;
    }
    pairs.push({ left, right, bits, gap });
    if (pairs.length === limit || pairs.length === limit * 2) {
      pairs.sort(compare);
      pairs.length = limit;
    }
  });
  pairs.sort(compare);
  const pages = Math.max(1, Math.ceil(count / PAGE_SIZE));
  page = Math.min(page, pages);
  return {
    covered: list.length,
    count,
    page,
    pages,
    pairs: deep ? pairs.slice(0, PAGE_SIZE) : pairs.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE),
  };
}

// Serialize CPU-bound searches; do not clone a second gallery until its turn.
let searchQueue: Promise<unknown> = Promise.resolve();
let pendingSearches = 0;
let searchWorker: Worker | undefined;
let idleTimer: ReturnType<typeof setTimeout> | undefined;
function phashPage<T extends Item>(...args: Parameters<typeof phashPairs<T>>) {
  if (pendingSearches >= 4) throw new HttpError(503, "Поиск занят, повторите запрос позже.");
  pendingSearches++;
  const result = searchQueue.then(() =>
    new Promise<ReturnType<typeof phashPairs<T>>>((resolve, reject) => {
      clearTimeout(idleTimer);
      const worker = searchWorker ??= new Worker(new URL("./phash-worker.ts", import.meta.url).href, {
        type: "module",
      });
      const stop = () => {
        worker.terminate();
        searchWorker = undefined;
      };
      worker.onmessage = ({ data }) => {
        idleTimer = setTimeout(stop, 30_000);
        resolve(data);
      };
      worker.onerror = (event) => {
        event.preventDefault();
        stop();
        reject(new Error(event.message));
      };
      try {
        worker.postMessage(args);
      } catch (error) {
        stop();
        reject(error);
      }
    })
  );
  searchQueue = result.catch(() => {}).finally(() => {
    pendingSearches--;
  });
  return result;
}

function smaller(left?: ImageSize | null, right?: ImageSize | null) {
  if (!left || !right) return null;
  const difference = left.width * left.height - right.width * right.height;
  if (difference) return difference < 0 ? 0 : 1;
  return left.file_size && right.file_size && left.file_size !== right.file_size
    ? (left.file_size < right.file_size ? 0 : 1)
    : null;
}

function removalInfo(row: Rating, aliases: Rating[] = []) {
  if (!aliases.length) return { affected_count: 1 };
  // A changed hidden row can leave both the visible point and the count intact.
  const values = [row, ...aliases].map(({ image_id, md5, x, y, timestamp, phash }) =>
    [image_id, md5, x, y, timestamp, phash]
  );
  return { affected_count: values.length, affected_revision: digest(JSON.stringify(values), "sha256") };
}

function distinct(rows: Rating[]) {
  const unique = new Map<string, Rating>();
  for (const row of rows) {
    const existing = unique.get(row.md5);
    if (!existing) unique.set(row.md5, { ...row });
    else if (!existing.phash && row.phash) existing.phash = row.phash;
  }
  return unique;
}

// Cache at most one bounded window per snapshot/config, including in-flight work.
// A partially populated feature store may gain coverage without a checkpoint change.
export function pairWindows<T>() {
  type Result = { covered: number; count: number; pairs: Pair<T>[] };
  const cache = new WeakMap<object, { key: string; result: Promise<Result>; expires: number }>();
  return async (snapshot: object, filters: unknown[], page: number, expected: number,
    load: (window: number, size: number) => Promise<Result>) => {
    const span = 32, window = Math.ceil(page / span), key = JSON.stringify([...filters, window]);
    let entry = cache.get(snapshot);
    if (entry?.key !== key || entry.expires < Date.now()) {
      const result = load(window, PAGE_SIZE * span);
      const next = { key, result, expires: Infinity };
      cache.set(snapshot, entry = next);
      void result.then(({ covered }) => {
        if (covered < expected) next.expires = Date.now() + 5000;
      }, () => { if (cache.get(snapshot) === next) cache.delete(snapshot); });
    }
    const { covered, count, pairs } = await entry.result;
    const pages = Math.max(1, Math.ceil(count / PAGE_SIZE));
    page = Math.min(page, pages);
    const offset = ((page - 1) % span) * PAGE_SIZE;
    return { covered, count, page, pages, pairs: pairs.slice(offset, offset + PAGE_SIZE) };
  };
}

export function registerSimilar(
  router: Router,
  annotation: Annotation,
  recommendations: Recommendations,
  worker: Inference,
  isSfw: () => boolean = () => routerSfw.get(router)?.enabled() ?? false,
  sfwVersion: () => number = () => routerSfw.get(router)?.version() ?? 0,
  features: { disableSimilarity?: boolean } = {},
) {
  const guard = guardSfwRoutes(isSfw, sfwVersion);
  const phashPageWindow = pairWindows<Labelled>(), embeddingPage = pairWindows<Labelled>();
  const xyPage = pairWindows<Rating>();

  async function candidates<T extends Item>(source: Monbooru, items: T[], sfw: boolean, signal: AbortSignal) {
    if (!sfw || !items.length) return items;
    const matches = await generalMatches(source, items.map(row => row.md5), signal);
    // Manual ratings follow the MD5 across moves. A training label belongs to
    // one specific gallery row, even when another copy is general.
    if ("label" in items[0]) {
      const allowed = new Set(matches.map(row => `${row.gallery}:${row.id}:${row.md5?.toLowerCase()}`));
      return items.filter(row => "label" in row && allowed.has(`${row.gallery}:${key(row)}`));
    }
    const allowed = new Set(matches.map(row => row.md5?.toLowerCase()));
    return items.filter(row => allowed.has(row.md5));
  }

  router.get(
    "/api/similar/:asset(original|image)/:image_id/:md5",
    async ({ url, params, request }) => {
      const id = identity(params.image_id, params.md5);
      const gallery = url.searchParams.has("gallery") ? galleryName(url.searchParams.get("gallery")) : null;
      const source = gallery === null ? annotation.source() : recommendations.source();
      async function generalRow() {
        const rows = await generalMatches(source, [id.md5], request.signal);
        const row = rows.find(row => row.md5?.toLowerCase() === id.md5 &&
          (gallery === null || (String(row.id) === id.image_id && source.galleryFor(row) === gallery)));
        assertSfwAllowed(!!row, true);
        return row;
      }
      const checked = isSfw() ? await generalRow() : undefined;
      const file = gallery === null ? await source.original(id.md5) : await recommendations.file(
        source,
        gallery,
        id.image_id,
        id.md5,
      );
      if (isSfw()) {
        // A cached direct original may only contain an ID and gallery.
        const row = file.row.rating != null || file.row.tags ? file.row : checked ?? await generalRow();
        assertSfwAllowed(!!row && isGeneralRating(row), true);
      }
      return new Response(file.bytes, {
        headers: {
          "Content-Type": IMAGE_MIMES.has(file.mime) || file.mime === "image/jxl"
            ? file.mime
            : "application/octet-stream",
          "Cache-Control": "private, no-cache",
        },
      });
    },
  );

  router.get("/api/similar", async ({ url, request }) => {
    const params = url.searchParams;
    const sfw = isSfw(), version = sfwVersion();
    const stale = () => sfw !== isSfw() || version !== sfwVersion();
    const mode = params.get("mode") ?? "xy",
      metric = params.get("metric") ?? "phash",
      axis = params.get("axis") ?? "both";
    const maxBits = Number(params.get("max_bits") ?? "6"),
      minSimilarity = Number(params.get("min_similarity") ?? "90");
    const minGap = Number(params.get("min_gap") ?? "3"),
      page = Number(params.get("page") ?? "1");
    if (
      !["xy", "recommender"].includes(mode) ||
      !["phash", "embedding"].includes(metric) ||
      (axis !== "x" && axis !== "y" && axis !== "both") ||
      !Number.isInteger(maxBits) || maxBits < 0 || maxBits > 64 ||
      !(minSimilarity >= -100 && minSimilarity <= 100) ||
      !(minGap >= 0 && minGap <= 29) || !Number.isSafeInteger(page) || page < 1
    ) {
      throw new HttpError(400, "Проверьте ось, пороги и номер страницы.");
    }
    if (metric === "embedding" && features.disableSimilarity) {
      throw new HttpError(503, "Поиск похожих по эмбеддингам отключён на сервере.");
    }
    // A window computed without filtering cannot be exposed after a live toggle.
    const hiddenPage = () => json({
      pairs: [], page: 1, pages: 1, count: 0, covered: 0, rated: 0, hashed: 0, metric,
      ...(mode === "xy" ? { axes: annotation.store.config.axes, warning: null } : {}),
    });
    const models = metric === "embedding" ? await worker.info() : undefined;
    const kind = mode === "recommender" && models?.import ? "import" : "xy";
    const revision = models?.[kind]?.revision;
    async function checkRevision() {
      const current = await worker.info();
      const active = mode === "recommender" && current.import ? "import" : "xy";
      if (active !== kind || current[active]?.revision !== revision) {
        throw new HttpError(409, "Модель изменилась во время запроса — повторите запрос");
      }
    }
    if (mode === "recommender") {
      const training = await recommendations.trainingImages(
        "",
        params.get("refresh") === "1",
        metric === "embedding" && params.get("continuation") === "1",
        sfw,
      );
      const source = recommendations.source();
      const rows = await candidates(source, training, sfw, request.signal);
      const visibility = sfw ? rows.map(row => `${row.gallery}:${key(row)}`) : false;
      const result = metric === "phash"
        ? await phashPageWindow(training, [visibility, maxBits], page, 0,
          (w, size) => phashPage(rows, mode, axis, maxBits, minGap, w, size))
        : revision
        ? await embeddingPage(training, [visibility, kind, revision, minSimilarity], page, rows.length,
          async (w, size) => {
            const found = await worker.similarity(kind, rows, null, minSimilarity / 100, w, 0, size);
            await checkRevision();
            return found;
          })
        : phashPairs([], mode, axis, maxBits, minGap, page);
      if (models) await checkRevision();
      if (stale()) return hiddenPage();
      const label = ({ image_id, gallery, md5, label, sha256 }: Labelled) => ({
        image_id,
        gallery,
        md5,
        label,
        page: `${source.endpoint}/i/${sha256}`,
      });
      const pairs = result.pairs.map(({ left, right, gap: _, ...distance }) => {
        if (
          right.gallery < left.gallery ||
          (right.gallery === left.gallery &&
            BigInt(right.image_id) < BigInt(left.image_id))
        ) [left, right] = [right, left];
        return { ...distance, left: label(left), right: label(right) };
      });
      return json({
        ...result,
        pairs,
        metric,
        hashed: metric === "phash" ? result.covered : 0,
        rated: rows.length,
      });
    }

    if (metric === "phash") await annotation.fillPhashes();
    const { ratings, warning } = snapshot(annotation);
    const ratingsRevision = annotation.store.snapshotRevision;
    const aliases = annotation.store.snapshotAliases;
    const source = annotation.source();
    const rows = await candidates(source, [...distinct(ratings).values()], sfw, request.signal);
    let result;
    if (metric === "phash") {
      result = await phashPage(rows, mode, axis, maxBits, minGap, page);
    } else if (!revision || !rows.length) {
      result = phashPairs<Rating>([], mode, axis, maxBits, minGap, page);
    } else {
      const visibility = sfw ? rows.map(row => row.md5) : false;
      result = await xyPage(source.config, [visibility, ratingsRevision, revision, axis, minSimilarity, minGap], page, rows.length, async (w, size) => {
        let found = await worker.similarity("xy", rows, axis, minSimilarity / 100, w, minGap, size);
        await checkRevision();
        if (found.missing?.length && source.config.token) {
          const hashes = new Map<string, string>();
          try {
            const matches = sfw ? await generalMatches(source, found.missing, request.signal) : await source.matches(found.missing);
            for (const row of matches) {
              if (row.md5 && row.sha256) hashes.set(row.md5.toLowerCase(), row.sha256);
            }
          } catch (error) {
            if (!(error instanceof HttpError)) throw error;
          }
          if (hashes.size) {
            await checkRevision();
            found = await worker.similarity(
              "xy",
              rows.map((row) => ({ ...row, sha256: hashes.get(row.md5) })),
              axis,
              minSimilarity / 100,
              w,
              minGap,
              size,
            );
          }
          await checkRevision();
        }
        const { missing: _, ...pageResult } = found;
        return pageResult;
      });
    }
    if (stale()) return hiddenPage();
    let details;
    try {
      details = await annotation.details(
        result.pairs.flatMap(({ left, right }) => [left, right]),
      );
    } catch (error) {
      if (!(error instanceof HttpError)) throw error;
      details = new Map<string, { name: string; size: ImageSize | null }>();
    }
    if (models) await checkRevision();
    if (stale()) return hiddenPage();
    const display = (row: Rating & { sha256?: string }) => {
      const { sha256: _, ...fields } = row;
      return {
        size: null as ImageSize | null,
        ...fields,
        ...details.get(key(row)),
      };
    };
    const pairs = result.pairs.map(({ left, right, ...fields }) => {
      const l = display(left), r = display(right);
      const chosen = smaller(l.size, r.size);
      const target = chosen === 0 ? left : chosen === 1 ? right : null;
      const affected = target ? removalInfo(target, aliases.get(target.md5)) : { affected_count: 0 };
      return { ...fields, left: l, right: r, smaller: chosen, ...affected };
    });
    return json({
      ...result,
      pairs,
      axes: annotation.store.config.axes,
      warning,
      rated: rows.length,
      metric,
      hashed: metric === "phash" ? result.covered : 0,
    });
  });

  for (const action of ["remove-smaller", "save-and-remove"]) {
    router.post(`/api/similar/${action}`, guard(async ({ request }, sfw, checkSfw) => {
      const body = await readJson(request);
      checkSfw();
      const entries = ratingEntries(body.entries);
      const chosen = body.smaller;
      if ((chosen !== 0 && chosen !== 1) || entries[0].md5 === entries[1].md5) {
        throw new HttpError(
          400,
          "Укажите два разных изображения и какое из них убрать.",
        );
      }
      const changes = action === "save-and-remove" ? partialPoint(body) : undefined;
      const details = await annotation.details(entries);
      checkSfw();
      if (sfw) {
        const matches = await generalMatches(annotation.source(), entries.map(row => row.md5), request.signal);
        assertSfwAllowed(entries.every(entry => matches.some(row => row.md5?.toLowerCase() === entry.md5)), true);
      }
      if (
        smaller(
          details.get(key(entries[0]))?.size,
          details.get(key(entries[1]))?.size,
        ) !== chosen
      ) {
        throw new HttpError(
          409,
          "Не удалось подтвердить, какое изображение меньше. Обновите список пар.",
        );
      }
      checkSfw();
      return annotation.store.updateWithAliases((ratings, groups) => {
        if (entries.some(entry => !equalPoint(ratings.get(key(entry)), entry))) {
          throw new HttpError(409, "Оценки пары изменились. Обновите список пар.");
        }
        const removed = ratings.get(key(entries[chosen]))!;
        const aliases = groups.get(removed.md5) ?? [];
        const affected = removalInfo(removed, aliases);
        if (aliases.length && (body.affected_count === undefined || body.affected_revision === undefined)) {
          throw new HttpError(409, `Нужно подтвердить удаление всех оценок с этим MD5 (${affected.affected_count}).`);
        }
        if (
          (body.affected_count !== undefined && body.affected_count !== affected.affected_count) ||
          body.affected_revision !== affected.affected_revision
        ) {
          throw new HttpError(409, "Состав оценок изображения изменился. Обновите список пар.");
        }
        checkSfw();
        ratings.delete(key(removed));
        let kept;
        if (changes) {
          const previous = ratings.get(key(entries[1 - chosen]))!;
          const { image_id, md5 } = previous;
          const current = {
            ...previous,
            ...changes,
            timestamp: new Date().toISOString(),
          };
          ratings.set(key(current), current);
          kept = { image_id, md5, previous, current };
        }
        return json({
          removed,
          affected_count: affected.affected_count,
          ...(aliases.length ? { aliases } : {}),
          ...(kept ? { kept } : {}),
        });
      });
    }));
  }
}
