import { checksum, HttpError, json, Router } from "./http.ts";
import type { ImageRow, Monbooru } from "./monbooru.ts";
import { assertSfwAllowed, isGeneralRating, withSfwQuery } from "./sfw.ts";

const PHOTO_TYPES = new Set(["jpeg", "jpg", "png", "webp", "gif", "avif", "jxl"]);
const RATINGS = ["general", "sensitive", "questionable", "explicit"] as const;
type MaxRating = (typeof RATINGS)[number];

const SORTS = new Set(["", "newest", "filesize", "order", "random"]);
const ORDERS = new Set(["", "asc", "desc"]);

export function normalizeMaxRating(value: string | null): MaxRating {
  return RATINGS.includes(value as MaxRating) ? (value as MaxRating) : "explicit";
}

export function withRatingCeiling(query: string, maximum: MaxRating): string {
  const idx = RATINGS.indexOf(maximum);
  const restrictions = RATINGS.slice(idx + 1).map((r) => `-rating:${r}`).join(" ");
  const trimmed = query.trim();
  if (!trimmed) return restrictions;
  return [restrictions, `( ${trimmed} )`].filter(Boolean).join(" AND ");
}

function isPhotoType(fileType: unknown): boolean {
  if (typeof fileType !== "string" || !fileType.trim()) return true;
  return PHOTO_TYPES.has(fileType.trim().toLowerCase());
}

function imageRating(row: ImageRow): string | null {
  const rating = row.rating?.trim() || (Array.isArray(row.tags)
    ? row.tags.find(tag => tag?.category === "rating")?.name?.trim()
    : undefined);
  return rating?.toLowerCase() || null;
}

async function mapConcurrent<T, R>(
  items: T[],
  limit: number,
  worker: (item: T) => Promise<R>,
): Promise<R[]> {
  const results = new Array<R>(items.length);
  let next = 0;
  async function run() {
    while (next < items.length) {
      const i = next++;
      results[i] = await worker(items[i]);
    }
  }
  await Promise.all(Array.from({ length: Math.min(limit, items.length) }, run));
  return results;
}

interface ViewerSearchRow extends ImageRow {
  file_type?: string;
}

export function registerViewer(
  router: Router,
  getMonbooru: () => Monbooru,
  isSfw: () => boolean,
) {
  router.get("/api/viewer/search", async ({ url, request }) => {
    const sfwAtStart = isSfw();
    const monbooru = getMonbooru();
    const signal = request.signal;

    const rawQuery = (url.searchParams.get("q") ?? "").trim();
    const gallery = (url.searchParams.get("gallery") ?? "").trim();
    const requestedMax = normalizeMaxRating(url.searchParams.get("max_rating"));
    const effectiveMax: MaxRating = sfwAtStart ? "general" : requestedMax;
    const sort = (url.searchParams.get("sort") ?? "").trim();
    const order = (url.searchParams.get("order") ?? "").trim();
    const seed = (url.searchParams.get("seed") ?? "").trim();
    const page = Math.max(1, Math.trunc(Number(url.searchParams.get("page")) || 1));
    const limit = Math.min(100, Math.max(1, Math.trunc(Number(url.searchParams.get("limit")) || 24)));
    const skipVariants = ["1", "true", "yes"].includes(
      (url.searchParams.get("skip_variants") ?? "").toLowerCase(),
    );

    if (!SORTS.has(sort)) throw new HttpError(400, "Неизвестная сортировка.");
    if (!ORDERS.has(order)) throw new HttpError(400, "Неизвестный порядок сортировки.");

    const finalQuery = sfwAtStart ? withSfwQuery(rawQuery, true) : withRatingCeiling(rawQuery, effectiveMax);

    const params: Record<string, string | number> = { page, limit };
    if (finalQuery) params.q = finalQuery;
    if (sort) params.sort = sort;
    if (order) params.order = order;
    if (sort === "random" && seed) params.seed = seed;

    const response = await monbooru.open("images/search", gallery, params, { signal });
    const payload = await response.json() as {
      results?: ViewerSearchRow[];
      total?: number;
      page?: number;
      limit?: number;
    };

    if (!sfwAtStart && isSfw()) {
      throw new HttpError(403, "Включён режим SFW.");
    }

    const rawRows = Array.isArray(payload.results) ? payload.results : [];
    const total = Number(payload.total) || 0;
    const actualLimit = Number(payload.limit) || limit;
    const actualPage = Number(payload.page) || page;

    let skippedNonPhotos = 0;
    let skippedVariants = 0;
    let variantCheckFailed = 0;

    const maxRank = RATINGS.indexOf(effectiveMax);
    const photos: ViewerSearchRow[] = [];
    for (const row of rawRows) {
      if (row.is_missing || !row.md5) continue;
      if (sfwAtStart) {
        if (!isGeneralRating(row)) continue;
      } else {
        const rating = imageRating(row);
        if (rating) {
          const rank = RATINGS.indexOf(rating as MaxRating);
          if (rank < 0 || rank > maxRank) continue;
        }
      }
      if (!isPhotoType(row.file_type)) {
        skippedNonPhotos++;
        continue;
      }
      photos.push(row);
    }

    let kept = photos;
    if (skipVariants && photos.length > 0) {
      const flags = await mapConcurrent(photos, 4, async (row) => {
        try {
          const g = monbooru.galleryFor(row, gallery);
          const relRes = await monbooru.open(`images/${row.id}/relations`, g, {}, { signal });
          const rel = await relRes.json();
          if (Array.isArray(rel.derivative_sources)) return rel.derivative_sources.length > 0;
          // Older Monbooru versions returned a single nullable source.
          if ("derivative_source" in rel) return rel.derivative_source != null;
          return null;
        } catch (err) {
          if (signal.aborted || (err instanceof Error && err.name === "AbortError")) throw err;
          return null;
        }
      });
      kept = [];
      for (let i = 0; i < photos.length; i++) {
        if (flags[i] === null) variantCheckFailed++;
        else if (flags[i]) skippedVariants++;
        else kept.push(photos[i]);
      }
    }

    if (isSfw()) {
      kept = kept.filter((row) => isGeneralRating(row));
    }

    const results = kept.map((row) => {
      const g = monbooru.galleryFor(row, gallery);
      const id = String(row.id);
      const md5 = String(row.md5).toLowerCase();
      const gQuery = g ? `?gallery=${encodeURIComponent(g)}` : "";
      return {
        id,
        md5,
        gallery: g,
        rating: imageRating(row),
        width: typeof row.width === "number" ? row.width : null,
        height: typeof row.height === "number" ? row.height : null,
        file_type: typeof row.file_type === "string" ? row.file_type : "",
        tags: Array.isArray(row.tags)
          ? row.tags.map((t) => ({ category: t.category ?? "general", name: t.name ?? "" }))
          : [],
        preview_url: `/api/viewer/thumbnail/${encodeURIComponent(id)}/${md5}${gQuery}`,
        image_url: `/api/viewer/image/${encodeURIComponent(id)}/${md5}${gQuery}`,
        page: `${monbooru.url}/images/${encodeURIComponent(id)}${gQuery}`,
      };
    });

    return json({
      results,
      page: actualPage,
      limit: actualLimit,
      total,
      has_more: actualPage * actualLimit < total && rawRows.length > 0,
      skipped_non_photos: skippedNonPhotos,
      skipped_variants: skippedVariants,
      variant_check_failed: variantCheckFailed,
      galleries: monbooru.galleries,
    });
  });

  router.get("/api/viewer/tags", async ({ url, request }) => {
    const monbooru = getMonbooru();
    const q = (url.searchParams.get("q") ?? "").trim();
    const category = (url.searchParams.get("category") ?? "").trim();
    const gallery = (url.searchParams.get("gallery") ?? "").trim();
    const limit = Math.min(50, Math.max(1, Math.trunc(Number(url.searchParams.get("limit")) || 20)));

    const params: Record<string, string | number> = { page: 1, limit };
    if (q) params.q = q;
    if (category) params.category = category;

    const response = await monbooru.open("tags", gallery, params, { signal: request.signal });
    const payload = await response.json() as {
      results?: { name?: string; category?: string; color?: string | null }[];
    };
    const results = (Array.isArray(payload.results) ? payload.results : []).map((t) => ({
      name: String(t.name ?? ""),
      category: String(t.category ?? "general"),
      color: typeof t.color === "string" ? t.color : null,
    })).filter((t) => t.name);
    return json({ results });
  });

  async function serveAsset(
    id: string,
    rawMd5: string,
    gallery: string,
    thumb: boolean,
    signal: AbortSignal,
  ) {
    const md5 = checksum(rawMd5);
    if (!/^\d+$/.test(id)) throw new HttpError(400, "Некорректный ID изображения.");
    const monbooru = getMonbooru();

    if (thumb) {
      const resolvedGallery = gallery || monbooru.gallery;
      // An empty selector follows the active gallery, which can change between requests.
      if (!resolvedGallery) throw new HttpError(409, "Не указана галерея миниатюры.");
      const meta = await monbooru.open(`images/${id}`, resolvedGallery, {}, { signal });
      const row = await meta.json() as ImageRow;
      if (row.md5?.toLowerCase() !== md5) {
        throw new HttpError(409, "MD5 изображения не совпадает с запрошенным.");
      }
      assertSfwAllowed(isGeneralRating(row), isSfw());
      const { bytes, mime } = await monbooru.file({ id, gallery: resolvedGallery, md5 }, true, signal);
      assertSfwAllowed(isGeneralRating(row), isSfw());
      return new Response(bytes, {
        headers: {
          "content-type": mime || "image/jpeg",
          "cache-control": "private, no-store",
        },
      });
    }

    const original = await monbooru.original(md5, gallery || undefined, id, signal);
    if (isSfw()) {
      assertSfwAllowed(isGeneralRating(original.row), true);
    }
    return new Response(original.bytes, {
      headers: {
        "content-type": original.mime || "application/octet-stream",
        "cache-control": "private, no-store",
      },
    });
  }

  router.get(
    "/api/viewer/image/:id/:md5",
    ({ params, url, request }) =>
      serveAsset(
        params.id,
        params.md5,
        (url.searchParams.get("gallery") ?? "").trim(),
        false,
        request.signal,
      ),
  );

  router.get(
    "/api/viewer/thumbnail/:id/:md5",
    ({ params, url, request }) =>
      serveAsset(params.id, params.md5, (url.searchParams.get("gallery") ?? "").trim(), true, request.signal),
  );
}
