import {
  boundedText,
  checksum,
  digest,
  equalPoint,
  HttpError,
  identity,
  IMAGE_MIMES,
  json,
  key,
  object,
  PHASH,
  type Point,
  point,
  type Rating,
  readJson,
  type Router,
} from "./http.ts";
import { imagePhash, type ImageRow, Monbooru, type MonbooruForward, parseConnection, searchQuery } from "./monbooru.ts";
import { guardSfwRoutes, routerSfw } from "./predict.ts";
import { assertSfwAllowed, isGeneralRating, SFW_QUERY, withSfwQuery } from "./sfw.ts";
import { type AuditIdentity, type ImportReviews, type Ratings, ratingTime, type SourceConfig } from "./storage.ts";

const QUEUE_SIZE = 8;
const PAGE_SIZE = 40;
const MD5_QUERY = /^(?:(?:md5|hash):\s*)?("?)([0-9a-f]{32})\1$/i;

export function newest(ratings: Map<string, Rating>) {
  return [...ratings.values()].reverse().map(row => ({ row, at: ratingTime(row.timestamp) }))
    .sort((a, b) => b.at - a.at).map(item => item.row);
}

export function partialPoint(input: Record<string, unknown>): Partial<Point> {
  const values: Partial<Point> = {};
  if ("x" in input) values.x = point({ x: input.x, y: 0 }).x;
  if ("y" in input) values.y = point({ x: 0, y: input.y }).y;
  if (!Object.keys(values).length) {
    throw new HttpError(400, "Введите оценку хотя бы по одной оси.");
  }
  return values;
}

export function ratingEntries(input: unknown, min = 2, max = 2) {
  if (!Array.isArray(input) || input.length < min || input.length > max) {
    throw new HttpError(400, "Проверьте число изображений.");
  }
  const entries = input.map(object).map((row) => ({
    ...identity(row.image_id, row.md5),
    ...point(row),
  }));
  if (new Set(entries.map(key)).size !== entries.length) {
    throw new HttpError(400, "Выберите разные изображения.");
  }
  return entries;
}

const ISO_TIMESTAMP = /^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d{1,9})?)?(?:Z|[+-]\d{2}:?\d{2})?)?$/;

function savedRating(input: unknown) {
  const row = object(input);
  if (
    typeof row.timestamp !== "string" || typeof row.phash !== "string" ||
    (row.timestamp && (!ISO_TIMESTAMP.test(row.timestamp.trim()) || !Number.isFinite(ratingTime(row.timestamp)))) ||
    (row.phash && !PHASH.test(row.phash))
  ) {
    throw new HttpError(400, "Проверьте сохранённую оценку.");
  }
  return {
    ...point(row),
    timestamp: row.timestamp,
    phash: row.phash.toLowerCase(),
  };
}

function auditIdentity(input: unknown): AuditIdentity {
  const { source, position, md5, original_timestamp } = object(input);
  if (
    typeof source !== "string" || typeof position !== "number" || !Number.isSafeInteger(position) ||
    position < 1 || typeof original_timestamp !== "string" || original_timestamp.length > 80
  ) throw new HttpError(400, "Проверьте данные контрольной выборки.");
  return { source, position, md5: checksum(md5), original_timestamp: original_timestamp.trim() };
}

function sameRating(
  a: Omit<Rating, "image_id" | "md5"> | undefined,
  b: Omit<Rating, "image_id" | "md5">,
) {
  return !!a && equalPoint(a, b) && a.timestamp === b.timestamp &&
    (a.phash ?? "") === (b.phash ?? "");
}

function matchesIdentity(row: ImageRow, target: { image_id: string | number; md5: string }) {
  return !row.is_missing && String(row.id) === String(target.image_id) && row.md5?.toLowerCase() === target.md5;
}

export interface ImageSize {
  width: number;
  height: number;
  file_size: number | null;
}
type Progress = {
  at: number;
  total: number;
  galleries: [string, number][];
  checked: Set<string>;
  matches: Map<string, string>;
  tail: Promise<unknown>;
};

export class Annotation {
  private warmed = new Set<string>();
  private progressCache = new WeakMap<
    SourceConfig,
    Map<string, Promise<Progress>>
  >();
  private phashCheck = 0;

  constructor(
    readonly store: Ratings,
    readonly galleries: string[],
    private readonly warm: (
      md5: string,
      sha256: string,
      bytes: Uint8Array,
    ) => Promise<unknown>,
    private readonly reviews?: ImportReviews,
    private readonly sourceConfig = () => store.config,
    private readonly forward?: MonbooruForward,
    private readonly onSourceChange?: (url: string) => void,
    private readonly isSfw: () => boolean = () => false,
  ) {}

  source(config = this.sourceConfig()) {
    return new Monbooru(config, this.galleries, this.forward, this.isSfw);
  }
  groups(source: Monbooru) {
    return this.galleries.length ? this.galleries : [source.gallery];
  }

  async assertRatingTargetsVisible(targets: { md5: string }[], signal: AbortSignal) {
    const hashes = [...new Set(targets.map(({ md5 }) => md5))];
    const rows = await this.source().matches(hashes, "md5", SFW_QUERY, signal);
    const visible = new Set(rows.filter(row => !row.is_missing && isGeneralRating(row))
      .map(row => row.md5?.toLowerCase()));
    assertSfwAllowed(hashes.every(md5 => visible.has(md5)), true);
  }

  private connection() {
    const source = this.sourceConfig();
    const { url, gallery, token } = source;
    const { query } = this.store.config;
    return {
      url,
      gallery,
      query,
      galleries: this.galleries,
      can_go_back: !!token &&
        (!!this.store.previous(source) || this.store.size > 0),
    };
  }

  private async imageResponse(
    source: Monbooru,
    row: ImageRow,
    options: {
      md5?: string;
      point?: Point | [number, number] | null;
      lookup?: boolean;
      cursor?: string;
      excluded?: (md5: string) => boolean;
    } = {},
  ) {
    if (row.is_missing || ((this.isSfw() || source.sfw) && !isGeneralRating(row))) return undefined;
    const image_id = String(row.id), reported = row.md5?.toLowerCase();
    if (
      reported && (options.excluded?.(reported) ||
        (options.md5 && reported !== options.md5))
    ) return undefined;
    try {
      const file = await source.file(row);
      assertSfwAllowed(isGeneralRating(row), this.isSfw() || source.sfw);
      const md5 = digest(file.bytes);
      if ((this.isSfw() || source.sfw) && reported !== md5) return undefined;
      if ((options.md5 && options.md5 !== md5) || options.excluded?.(md5)) return undefined;
      const sha256 = digest(file.bytes, "sha256");
      const isOriginal = IMAGE_MIMES.has(file.mime);
      const { bytes, mime } = isOriginal ? file : await source.file(row, true);
      if (!IMAGE_MIMES.has(mime)) return undefined;
      const headers = new Headers({
        "Content-Type": mime,
        "X-Image-Id": image_id,
        "X-Image-MD5": md5,
        "X-Image-Page": `${source.endpoint}/i/${sha256}`,
        "X-Image-Gallery": encodeURIComponent(source.galleryFor(row)),
      });
      if (options.point) {
        const { x, y } = Array.isArray(options.point)
          ? { x: options.point[0], y: options.point[1] }
          : options.point;
        headers.set("X-Rating-X", String(x));
        headers.set("X-Rating-Y", String(y));
      }
      const phash = imagePhash(row);
      if (
        phash && (!row.sha256 || row.sha256 === sha256) &&
        (!reported || reported === md5)
      ) headers.set("X-Image-PHash", phash);
      if (options.lookup) headers.set("X-Image-MD5-Lookup", "1");
      if (options.cursor) headers.set("X-Image-Queue-Cursor", options.cursor);
      if (
        isOriginal && !this.warmed.has(md5) && this.warmed.size < QUEUE_SIZE + 1
      ) {
        this.warmed.add(md5);
        void this.warm(md5, sha256, bytes).catch(() => {}).finally(() => this.warmed.delete(md5));
      }
      assertSfwAllowed(isGeneralRating(row) && reported === md5, this.isSfw() || source.sfw);
      return new Response(bytes, { headers });
    } catch (error) {
      if (!(error instanceof HttpError && [404, 413].includes(error.status))) {
        throw error;
      }
      return undefined;
    }
  }

  private async lookup(source: Monbooru, md5: string) {
    const rating = this.store.getByMd5(md5);
    for (const gallery of this.groups(source)) {
      const indexed = (await source.search(gallery, `${searchQuery("")} AND md5:${md5}`, {
        limit: PAGE_SIZE,
        sort: "id",
      }, true)).results;
      if (rating && !indexed.some(row => String(row.id) === rating.image_id)) {
        indexed.push(
          ...(await source.search(gallery, `id:${rating.image_id}`, {
            limit: PAGE_SIZE,
            sort: "id",
          }, true)).results,
        );
      }
      for (const row of indexed) {
        const response = await this.imageResponse(source, row, {
          md5,
          point: rating,
          lookup: true,
        });
        if (response) return response;
      }
    }
    throw new HttpError(
      404,
      "Картинка с таким MD5 не найдена в подключённых галереях.",
      "empty_query",
    );
  }

  private async blindReview(source: Monbooru, query: string, after: string) {
    const ratings = this.store.read();
    const md5 = MD5_QUERY.exec(query)?.[2].toLowerCase();
    const keys = [...ratings.keys()].filter((id) =>
      id > after && (!md5 || ratings.get(id)!.md5 === md5)
    ).sort();
    for (let start = 0; start < keys.length; start += PAGE_SIZE) {
      const batch = keys.slice(start, start + PAGE_SIZE).map((id) => ratings.get(id)!);
      const rows = await source.matches(
        [...new Set(batch.map((rating) => rating.image_id))], "id", md5 ? "" : searchQuery(query),
      );
      const byId = new Map<string, ImageRow[]>();
      for (const row of rows) {
        const list = byId.get(String(row.id)) ?? [];
        list.push(row);
        byId.set(String(row.id), list);
      }
      const missingMd5s = [...new Set(batch.filter(r => !byId.get(r.image_id)?.some(row =>
        matchesIdentity(row, r)
      )).map(r => r.md5))];
      const byMd5 = new Map<string, ImageRow[]>();
      if (missingMd5s.length) {
        for (const row of await source.matches(missingMd5s, "md5", md5 ? "" : searchQuery(query))) {
          const hash = row.md5?.toLowerCase();
          if (!hash) continue;
          const list = byMd5.get(hash) ?? [];
          list.push(row);
          byMd5.set(hash, list);
        }
      }
      for (const rating of batch) {
        const candidates = [...(byId.get(rating.image_id) ?? []), ...(byMd5.get(rating.md5) ?? [])];
        for (const row of candidates) {
          const response = await this.imageResponse(source, row, { md5: rating.md5, cursor: key(rating) });
          if (response) {
            response.headers.set("X-Review-Timestamp", rating.timestamp.trim());
            return response;
          }
        }
      }
    }
    throw new HttpError(404, "Больше нет доступных картинок для переоценки по этому запросу.", "exhausted");
  }

  private async auditImage(source: Monbooru, after: number, reviews: ImportReviews) {
    if (!reviews.ratingAuditMetrics(source.url)?.sampled) {
      const ratings = [...this.store.read().values()].filter((row) => row.image_id !== "local");
      const sample = ratings.map((row) => ({ row, order: digest(`42:${row.md5}`, "sha256") }))
        .sort((a, b) =>
          a.order.localeCompare(b.order) || ratingTime(b.row.timestamp) - ratingTime(a.row.timestamp) ||
          key(a.row).localeCompare(key(b.row))
        );
      const distinct = new Map<string, Rating>();
      for (const { row } of sample) {
        if (!distinct.has(row.md5)) distinct.set(row.md5, row);
        if (distinct.size === 100) break;
      }
      reviews.startRatingAudit(source.url, [...distinct.values()]);
    }
    const pending = reviews.ratingAuditItems(source.url, after);
    for (let start = 0; start < pending.length; start += PAGE_SIZE) {
      const batch = pending.slice(start, start + PAGE_SIZE);
      const matches = await source.matches([...new Set(batch.map(({ image_id }) => image_id))], "id");
      // Another gallery can already be using the sampled ID for different bytes.
      const missingMd5s = batch.filter(entry => !matches.some(row => matchesIdentity(row, entry)))
        .map(entry => entry.md5);
      const md5Matches = missingMd5s.length ? await source.matches(missingMd5s, "md5") : [];
      for (const entry of batch) {
        const candidates = [
          ...matches.filter((row) => String(row.id) === entry.image_id),
          ...md5Matches.filter((row) => row.md5?.toLowerCase() === entry.md5),
        ];
        for (const row of candidates) {
          const response = await this.imageResponse(source, row, { md5: entry.md5, cursor: String(entry.position) });
          if (response) {
            response.headers.set("X-Review-Timestamp", entry.timestamp);
            response.headers.set("X-Audit-Review", "1");
            const audit = JSON.stringify(entry.audit_identity).replace(
              /[^\x20-\x7e]/g, char => "\\u" + char.charCodeAt(0).toString(16).padStart(4, "0"),
            );
            response.headers.set("X-Audit-Identity", audit);
            response.headers.delete("X-Image-Page");
            return response;
          }
        }
      }
    }
    const { reviewed, sampled } = reviews.ratingAuditMetrics(source.url)!;
    throw new HttpError(404, `Контроль X/Y · переоценено ${reviewed} из ${sampled}.`, "exhausted");
  }

  private async random(
    source: Monbooru,
    query: string,
    params: URLSearchParams,
  ) {
    if (!source.config.token) {
      throw new HttpError(400, "Сначала подключите monbooru.");
    }
    const lookup = MD5_QUERY.exec(query);
    if (lookup) return await this.lookup(source, lookup[2].toLowerCase());
    const excludedMd5s = new Set<string>();
    const excluded = (md5: string) => excludedMd5s.has(md5) || !!this.store.getByMd5(md5);
    const images = params.getAll("exclude_image"),
      hashes = params.getAll("exclude_md5");
    if (images.length + hashes.length > QUEUE_SIZE) {
      throw new HttpError(400, "Слишком много исключений очереди разметки.");
    }
    for (const value of images) {
      const [id, md5] = value.split(":");
      excludedMd5s.add(identity(id, md5).md5);
    }
    for (const hash of hashes) excludedMd5s.add(checksum(hash));
    const galleries = this.groups(source);
    const after = params.get("after");
    const cursor = after && /^([1-9]\d{0,8}):(\d{1,6}):(\d{1,3})$/.exec(after);
    if (
      after &&
      (!cursor || +cursor[2] >= galleries.length || +cursor[3] >= PAGE_SIZE)
    ) {
      throw new HttpError(400, "Проверьте позицию в очереди разметки.");
    }
    const [page, firstGallery, firstOffset] = cursor ? cursor.slice(1).map(Number) : [1, 0, -1];
    let any = !!cursor;
    let active = galleries.map((gallery, index) => ({ gallery, index }));
    const previous: { row: ImageRow; cursor: string }[] = [];
    const previousId = params.get("previous"),
      previousGallery = params.get("previous_gallery");
    for (let n = page; active.length; n++) {
      const more = [];
      for (const group of active) {
        if (n === page && group.index < firstGallery) {
          more.push(group);
          continue;
        }
        const { results, rawCount = results.length } = await source.search(
          group.gallery,
          searchQuery(query),
          { page: n, sort: "random", seed: 42, limit: PAGE_SIZE, include_total: "false" },
          galleries.length > 1,
        );
        any ||= results.length > 0;
        if (rawCount >= PAGE_SIZE) more.push(group);
        const first = n === page && group.index === firstGallery ? firstOffset + 1 : 0;
        for (let offset = first; offset < results.length; offset++) {
          const row = results[offset], cursor = `${n}:${group.index}:${offset}`;
          if (
            previousId === String(row.id) &&
            (!previousGallery || previousGallery === row.gallery)
          ) {
            previous.push({ row, cursor });
            continue;
          }
          const response = await this.imageResponse(source, row, {
            excluded,
            cursor,
          });
          if (response) return response;
        }
      }
      active = more;
    }
    if (!any) {
      throw new HttpError(
        404,
        query ? "По этому запросу изображения не найдены." : "В подключённых галереях пока нет изображений.",
        "empty_query",
      );
    }
    if (params.get("exclude_previous") !== "1") {
      for (const { row, cursor } of previous) {
        const response = await this.imageResponse(source, row, {
          excluded,
          cursor,
        });
        if (response) return response;
      }
    }
    throw new HttpError(404, "Больше нет изображений для оценки", "exhausted");
  }

  private async history(
    source: Monbooru,
    imageId?: string,
    md5?: string,
    gallery = "",
  ) {
    if (!source.config.token) {
      throw new HttpError(400, "Сначала подключите monbooru.");
    }
    const step = !imageId ? this.store.previous(source.config) : null;
    const target = imageId && md5
      ? {
        image_id: imageId,
        md5,
        gallery,
        point: this.store.getByMd5(md5),
      }
      : step;
    if (
      target &&
      this.groups(source).some((name) => !target.gallery || !name || name === target.gallery)
    ) {
      const ids = [String(target.image_id)];
      const candidates = target.gallery
        ? await new Monbooru(source.config, [target.gallery], source.forward, () => source.sfw).matches(ids, "id")
        : await source.matches(ids, "id");
      const byMd5 = candidates.some(row => matchesIdentity(row, target))
        ? []
        : await source.matches([target.md5], "md5");
      for (const row of [...candidates, ...byMd5]) {
        const response = await this.imageResponse(source, row, {
          md5: target.md5,
          point: target.point,
        });
        if (response) return response;
      }
    }
    if (!imageId) {
      const history = newest(this.store.read());
      for (let start = 0; start < history.length; start += PAGE_SIZE) {
        const batch = history.slice(start, start + PAGE_SIZE);
        const indexed = await source.matches([
          ...new Set(batch.map((row) => row.image_id)),
        ], "id");
        const missingMd5s = [...new Set(batch.filter(r => !indexed.some(row => matchesIdentity(row, r)))
          .map(r => r.md5))];
        const md5Indexed = missingMd5s.length ? await source.matches(missingMd5s, "md5") : [];
        for (const rating of batch) {
          const candidates = [
            ...indexed.filter((row) => String(row.id) === rating.image_id),
            ...md5Indexed.filter((row) => row.md5?.toLowerCase() === rating.md5),
          ];
          for (const row of candidates) {
            const response = await this.imageResponse(source, row, {
              md5: rating.md5,
              point: rating,
            });
            if (response) return response;
          }
        }
      }
    }
    throw new HttpError(
      404,
      "В подключённых галереях нет доступной предыдущей картинки.",
    );
  }

  async progress(source: Monbooru, query: string, retried = false): Promise<{ total: number; rated: number }> {
    if (!source.config.token) {
      throw new HttpError(400, "Сначала подключите monbooru.");
    }
    const md5 = MD5_QUERY.exec(query)?.[2];
    const q = searchQuery(md5 ? `md5:${md5.toLowerCase()}` : query);
    let periods = this.progressCache.get(source.config);
    if (!periods) {
      periods = new Map();
      this.progressCache.set(source.config, periods);
    }
    const cacheKey = withSfwQuery(q, source.sfw);
    let pending = periods.get(cacheKey);
    let cached = await pending;
    if (!cached || Date.now() - cached.at >= 60_000) {
      const galleries = this.groups(source);
      pending = Promise.all(galleries.map(async (gallery) => {
        const { total } = await source.search(gallery, q, {
          limit: 1,
          sort: "id",
        }, galleries.length > 1);
        if (!Number.isSafeInteger(total) || total! < 0) {
          throw new HttpError(
            502,
            "monbooru не вернул число результатов поиска.",
          );
        }
        return [gallery, total!] as [string, number];
      })).then((galleries) => ({
        at: Date.now(),
        galleries,
        total: galleries.reduce((sum, [, count]) => sum + count, 0),
        checked: new Set<string>(),
        matches: new Map<string, string>(),
        tail: Promise.resolve(),
      }));
      if (periods.size >= 24) periods.delete(periods.keys().next().value!);
      periods.set(cacheKey, pending);
      try {
        cached = await pending;
      } catch (error) {
        if (periods.get(cacheKey) === pending) periods.delete(cacheKey);
        throw error;
      }
    }
    const entry = cached;
    const run = entry.tail.catch(() => {}).then(async () => {
      const ratedMd5s = new Set(this.store.md5s());
      const unchecked = [...ratedMd5s].filter(md5 => !entry.checked.has(md5));
      for (let start = 0; start < unchecked.length; start += PAGE_SIZE) {
        const batch = unchecked.slice(start, start + PAGE_SIZE);
        const terms = batch.map((md5) => `md5:${md5}`).join(" OR ");
        const hashes = new Set(batch);
        for (const [gallery, total] of entry.galleries) {
          if (!total) continue;
          for (
            const row of await (async () => {
              const matches: ImageRow[] = [];
              for (let page = 1;; page++) {
                const { results, rawCount = results.length } = await source.search(
                  gallery,
                  `${q} AND ( ${terms} )`,
                  { page, limit: 200, sort: "id" },
                  entry.galleries.length > 1,
                );
                matches.push(...results);
                if (rawCount < 200) return matches;
              }
            })()
          ) {
            const md5 = row.md5?.toLowerCase() ?? "";
            if (hashes.has(md5)) entry.matches.set(`${gallery}:${row.id}`, md5);
          }
        }
        for (const md5 of hashes) entry.checked.add(md5);
      }
      return [...entry.matches.values()].filter(md5 => ratedMd5s.has(md5)).length;
    });
    entry.tail = run;
    const rated = await run;
    if (rated > entry.total) {
      if (periods.get(cacheKey) === pending) periods.delete(cacheKey);
      if (!retried) return this.progress(source, query, true);
      return { total: rated, rated };
    }
    return { total: entry.total, rated };
  }

  async details(entries: { image_id: string; md5: string }[]) {
    const result = new Map<string, { name: string; size: ImageSize | null }>();
    const source = this.source();
    const rows = (await source.matches([...new Set(entries.map(({ md5 }) => md5))]))
      .filter((row) => !row.is_missing);
    const byMd5 = Map.groupBy(rows, (row) => row.md5?.toLowerCase());
    for (const entry of entries) {
      const candidates = byMd5.get(entry.md5);
      const row = candidates?.find(({ id }) => String(id) === entry.image_id) ??
        candidates?.[0];
      if (!row) continue;
      const { width, height, file_size } = row;
      const size = width && height && width > 0 && height > 0
        ? {
          width,
          height,
          file_size: file_size && file_size > 0 ? file_size : null,
        }
        : null;
      result.set(key(entry), {
        name: `${source.galleryFor(row) || "monbooru"} #${row.id}`,
        size,
      });
    }
    return result;
  }

  async fillPhashes() {
    if (!this.sourceConfig().token || Date.now() - this.phashCheck < 300_000) {
      return;
    }
    this.phashCheck = Date.now();
    const missing = [...this.store.read().values()].filter((row) => !row.phash);
    if (!missing.length) return;
    try {
      const source = this.source();
      const indexed = [
        ...await source.matches([
          ...new Set(missing.map((row) => row.image_id)),
        ], "id"),
        ...await source.matches([...new Set(missing.map((row) => row.md5))]),
      ];
      const byId = new Map<string, string>(), byMd5 = new Map<string, string>();
      for (const row of indexed) {
        const phash = imagePhash(row);
        if (!phash || row.is_missing) continue;
        const md5 = row.md5?.toLowerCase();
        if (!md5) {
          try {
            const { bytes } = await source.file(row);
            if (row.sha256 && row.sha256 !== digest(bytes, "sha256")) continue;
            byId.set(
              key({ image_id: String(row.id), md5: digest(bytes) }),
              phash,
            );
          } catch {
            continue;
          }
        } else {
          byId.set(key({ image_id: String(row.id), md5 }), phash);
          byMd5.set(md5, phash);
        }
      }
      this.store.updateWithAliases(ratings => {
        let changed = false;
        for (const [id, saved] of ratings) {
          const phash = byId.get(id) ?? byMd5.get(saved.md5);
          if (phash && !saved.phash) {
            ratings.set(id, { ...saved, phash });
            changed = true;
          }
        }
        return changed;
      });
    } catch (error) {
      if (!(error instanceof HttpError)) throw error;
    }
  }

  register(router: Router) {
    const store = this.store;
    // The global SFW state is registered after the annotation routes.
    const queueScope = () => {
      const state = routerSfw.get(router);
      const sfw = state?.enabled() ?? this.isSfw();
      return { sfw, sfw_epoch: state?.epoch() ?? "", sfw_version: state?.version() ?? Number(sfw) };
    };
    function staleScope(): never {
      throw new HttpError(409, "Запрос, подключение или режим SFW изменились. Обновите разметку.", "queue_scope");
    }
    function checkRequestedScope(params: URLSearchParams, onStale: () => never) {
      const scope = queueScope();
      if ((params.has("sfw_epoch") || params.has("sfw_version")) &&
        (params.get("sfw_epoch") !== scope.sfw_epoch || params.get("sfw_version") !== String(scope.sfw_version))) {
        onStale();
      }
      return scope;
    }
    const guardSfw = guardSfwRoutes(() => queueScope().sfw, () => queueScope().sfw_version);
    const guardImage = (handler: Parameters<typeof guardSfw>[0]) =>
      guardSfw(async (context, sfw, checkSfw) => {
        const { sfw_epoch, sfw_version } = checkRequestedScope(context.url.searchParams, () => {
          throw new HttpError(403, "Режим SFW изменился. Обновите разметку.");
        });
        const response = await handler(context, sfw, checkSfw);
        if (context.request.method !== "POST") {
          response.headers.set("X-SFW-Epoch", sfw_epoch);
          response.headers.set("X-SFW-Version", String(sfw_version));
        }
        return response;
      });
    router.get(
      "/api/state",
      () =>
        json({
          ...this.connection(),
          ...queueScope(),
          configured: !!this.sourceConfig().token,
          axes: store.config.axes,
          count: store.size,
          annotation_prefetch: true,
          annotation_queue_by_image: true,
        }),
    );
    router.get(
      "/api/query-progress",
      ({ url }) =>
        this.progress(
          this.source(),
          boundedText(
            url.searchParams.get("query") ?? store.config.query,
            1024,
            "Запрос monbooru",
          ),
        ).then(json),
    );
    for (const path of ["/api/random", "/api/queue"]) {
      router.get(path, async ({ url }) => {
        const params = url.searchParams;
        const { sfw_epoch, sfw_version } = checkRequestedScope(params, staleScope);
        try {
          const response = await this.random(
            this.source(),
            boundedText(
              params.get("query") ?? store.config.query,
              1024,
              "Запрос monbooru",
            ),
            params,
          );
          response.headers.set("X-SFW-Epoch", sfw_epoch);
          response.headers.set("X-SFW-Version", String(sfw_version));
          return response;
        } finally {
          const current = queueScope();
          if (current.sfw_epoch !== sfw_epoch || current.sfw_version !== sfw_version) staleScope();
        }
      });
    }
    router.get("/api/blind-review", ({ url }) => {
      if (!this.sourceConfig().token) throw new HttpError(400, "Сначала подключите monbooru.");
      return this.blindReview(
        this.source(),
        boundedText(url.searchParams.get("query") ?? store.config.query, 1024, "Запрос monbooru"),
        url.searchParams.get("after") ?? "",
      );
    });
    const reviews = this.reviews;
    if (reviews) {
      router.get("/api/blind-audit", guardImage(({ url }) => {
        const source = this.source();
        if (!source.config.token) throw new HttpError(400, "Сначала подключите monbooru.");
        const after = url.searchParams.get("after") ?? "0";
        if (!/^\d{1,3}$/.test(after)) throw new HttpError(400, "Некорректная позиция контрольной выборки.");
        return this.auditImage(source, Number(after), reviews);
      }));
      router.post("/api/blind-audit", guardImage(async ({ request }, sfw, checkSfw) => {
        const body = await readJson(request);
        const source = this.source();
        const audit = body.audit_identity === undefined ? undefined : auditIdentity(body.audit_identity);
        const originalTimestamp = body.review_timestamp === undefined
          ? audit?.original_timestamp : body.review_timestamp;
        if (typeof originalTimestamp !== "string" || originalTimestamp.length > 80) {
          throw new HttpError(400, "Нужна исходная ревизия оценки.");
        }
        const row = { ...identity(body.image_id, body.md5), ...point(body), timestamp: new Date().toISOString() };
        if (sfw) await this.assertRatingTargetsVisible([row], request.signal);
        checkSfw();
        if (!reviews.reviewRatingAudit(source.url, row, originalTimestamp.trim(), audit)) {
          throw new HttpError(409, "Эта оценка уже записана. Загрузите следующую картинку.");
        }
        return json(reviews.ratingAuditMetrics(source.url));
      }));
      router.get("/api/blind-audit/metrics", () => json(reviews.ratingAuditMetrics(this.source().url)));
    }
    router.get("/api/previous", guardImage(() => this.history(this.source())));
    for (const path of ["/api/previous/:image_id/:md5", "/api/image/:image_id/:md5"]) {
      router.get(path, guardImage(({ url, params }) => {
        const id = identity(params.image_id, params.md5);
        return this.history(
          this.source(),
          id.image_id,
          id.md5,
          boundedText(url.searchParams.get("gallery") ?? "", 256, "Имя галереи"),
        );
      }));
    }
    router.get("/ratings.csv", () =>
      new Response(store.export(), {
        headers: {
          "Content-Type": "text/csv",
          "Content-Disposition": 'attachment; filename="ratings.csv"',
          "Cache-Control": "no-store",
        },
      }));
    router.post("/api/source", async ({ request }) => {
      const config = parseConnection(await readJson(request), this.sourceConfig());
      const source = this.source(config);
      const groups = this.groups(source);
      let available = false;
      for (const gallery of groups) {
        try {
          await source.search(gallery, searchQuery(""), {
            limit: 1,
            sort: "id",
          }, false, request.signal, true);
          available = true;
        } catch (error) {
          if (
            !(error instanceof HttpError && groups.length > 1 &&
              error.code === "invalid_gallery")
          ) throw error;
        }
      }
      if (!available) {
        throw new HttpError(
          502,
          "В monbooru нет ни одной из выбранных галерей.",
          "invalid_gallery",
        );
      }
      const { url, token, gallery, query } = config;
      store.configure({ url, token, gallery, query });
      this.phashCheck = 0;
      this.onSourceChange?.(url);
      return json(this.connection());
    });
    router.post("/api/query", async ({ request }) => {
      const body = await readJson(request);
      if (!this.sourceConfig().token) {
        throw new HttpError(400, "Сначала подключите monbooru.");
      }
      store.configure({
        query: boundedText(body.query, 1024, "Запрос monbooru"),
      });
      const { query, can_go_back } = this.connection();
      return json({ query, can_go_back });
    });
    router.post("/api/axes", async ({ request }) => {
      const body = await readJson(request);
      const axes = {
        x: boundedText(body.x, 48, "Название") || "X",
        y: boundedText(body.y, 48, "Название") || "Y",
      };
      store.configure({ axes });
      return json(axes);
    });
    router.post("/api/rating", guardSfw(async ({ request }, sfw, checkSfw) => {
      const body = await readJson(request);
      const id = identity(body.image_id, body.md5);
      const expected = body.review_timestamp;
      if (body.expected_unrated !== undefined && typeof body.expected_unrated !== "boolean") {
        throw new HttpError(400, "Проверьте поле expected_unrated.");
      }
      if (expected !== undefined && typeof expected !== "string") {
        throw new HttpError(400, "Проверьте исходную ревизию оценки.");
      }
      const phash = body.phash;
      if (phash != null && (typeof phash !== "string" || !PHASH.test(phash))) {
        throw new HttpError(400, "Некорректный pHash изображения.");
      }
      const row = {
        ...id,
        ...point(body),
        timestamp: new Date().toISOString(),
        phash: phash?.toLowerCase() || "",
      };
      if (sfw) await this.assertRatingTargetsVisible([row], request.signal);
      checkSfw();
      const count = store.saveOne(row, expected, body.expected_unrated === true);
      return json({ count });
    }));
    for (const mode of ["pair", "edit"]) {
      router.post(`/api/rating-${mode}`, guardSfw(async ({ request }, sfw, checkSfw) => {
        const body = await readJson(request);
        const entries = ratingEntries(body.entries, mode === "pair" ? 2 : 1);
        const changes = entries.map((entry, i) => ({
          ...entry,
          ...partialPoint(
            mode === "pair" ? body : object((body.entries as Record<string, unknown>[])[i].changes),
          ),
          previous: entry,
        }));
        if (sfw) await this.assertRatingTargetsVisible(changes, request.signal);
        checkSfw();
        const ratings = store.update(ratings => {
          if (
            changes.some((change) => !equalPoint(ratings.get(key(change)), change)) &&
            entries.some((entry) => !equalPoint(ratings.get(key(entry)), entry))
          ) {
            throw new HttpError(
              409,
              "Оценки пары изменились. Обновите список пар.",
            );
          }
          store.change(ratings, changes);
          return ratings;
        });
        return json({
          count: ratings.size,
          ...(mode === "edit" ? { ratings: entries.map((entry) => ratings.get(key(entry))) } : {}),
        });
      }));
    }
    router.post("/api/rating-restore", guardSfw(async ({ request }, sfw, checkSfw) => {
      const body = await readJson(request);
      const id = identity(body.image_id, body.md5);
      const restored = { ...id, ...savedRating(body) };
      const aliases = body.aliases ?? [];
      if (!Array.isArray(aliases)) {
        throw new HttpError(400, "Проверьте оценки копий изображения.");
      }
      const copies = aliases.map(object).map(entry => {
        const candidate = identity(entry.image_id, entry.md5);
        const copy = { ...candidate, ...savedRating(entry) };
        if (candidate.md5 !== id.md5 || ratingTime(copy.timestamp) > ratingTime(restored.timestamp)) {
          throw new HttpError(400, "Проверьте оценки копий изображения.");
        }
        return copy;
      });
      const kept = body.kept == null ? null : object(body.kept);
      const other = kept && identity(kept.image_id, kept.md5);
      if (sfw) await this.assertRatingTargetsVisible(other ? [id, other] : [id], request.signal);
      checkSfw();
      const ratings = store.updateWithAliases((ratings, groups) => {
        const existing = ratings.values().find(row => row.md5 === id.md5);
        const oldCopies = groups.get(id.md5) ?? [];
        if (existing && (
          existing.image_id !== id.image_id || !sameRating(existing, restored) ||
          oldCopies.length !== copies.length ||
          copies.some((copy, i) => oldCopies[i].image_id !== copy.image_id || !sameRating(oldCopies[i], copy))
        )) {
          throw new HttpError(409, "У изображения уже есть новая оценка.");
        }
        if (kept && other) {
          const previous = savedRating(kept.previous),
            current = savedRating(kept.current);
          if (other.md5 === id.md5) {
            throw new HttpError(
              400,
              "Второе изображение должно отличаться от удалённого.",
            );
          }
          if (
            !sameRating(ratings.get(key(other)), current) &&
            !sameRating(ratings.get(key(other)), previous)
          ) {
            throw new HttpError(
              409,
              "Оценка второго изображения уже изменилась.",
            );
          }
          ratings.set(key(other), { ...other, ...previous });
        }
        ratings.set(key(id), restored);
        groups.set(id.md5, copies);
        return ratings;
      });
      return json({ count: ratings.size });
    }));
    router.post("/api/previous", guardImage(async ({ request }, _sfw, checkSfw) => {
      const body = await readJson(request);
      checkSfw();
      const source = this.sourceConfig();
      const { url, gallery, token } = source;
      const { query } = store.config;
      if (!token) throw new HttpError(400, "Сначала подключите monbooru.");
      const row = identity(body.image_id, body.md5);
      const queued = body.queued == null ? null : object(body.queued);
      const scope = queueScope();
      const checkScope = (origin: Record<string, unknown>) => {
        if ((scope.sfw_epoch || scope.sfw_version || "sfw_epoch" in origin || "sfw_version" in origin) &&
          (origin.sfw_epoch !== scope.sfw_epoch || origin.sfw_version !== scope.sfw_version)) staleScope();
      };
      // Older prefetched requests carry the scope only on the next image.
      if (!queued || "sfw_epoch" in body || "sfw_version" in body) checkScope(body);
      if (queued) {
        checkScope(queued);
        if (queued.query !== query || queued.url !== url || queued.source_gallery !== gallery) staleScope();
        const { md5 } = identity(queued.image_id, queued.md5);
        if (store.getByMd5(md5)) {
          throw new HttpError(
            409,
            "Следующее изображение уже размечено.",
            "queue_stale",
          );
        }
      }
      const rating = body.point != null ? point(body.point) : null;
      store.remember({
        ...row,
        gallery: boundedText(body.gallery || gallery, 256, "Имя галереи"),
        point: rating ? [rating.x, rating.y] : null,
      }, source);
      return json({ can_go_back: true, ...scope });
    }));
  }
}
