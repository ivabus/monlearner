import { digest, HttpError, IMAGE_QUERY, PHASH, readBytes } from "./http.ts";
import { assertSfwAllowed, isGeneralRating, withSfwQuery } from "./sfw.ts";
import type { SourceConfig } from "./storage.ts";

export interface Tag {
  category: string;
  name: string;
}
export interface ImageRow {
  id: number | string;
  gallery?: string;
  md5?: string;
  sha256?: string;
  phash?: string;
  rating?: string | null;
  tags?: Tag[];
  width?: number;
  height?: number;
  file_size?: number;
  import_score?: number | null;
  import_score_mode?: "classification" | "regression" | null;
  rank?: number | null;
  recommended?: "true" | "maybe" | "false" | null;
  thumbnail_url?: string;
  is_missing?: boolean;
}

export function searchQuery(query: string, filter = IMAGE_QUERY): string {
  return query ? `${filter} AND ( ${query} )` : filter;
}

export function parseConnection(
  body: Record<string, unknown>,
  previous: SourceConfig,
) {
  if (
    typeof body.url !== "string" || typeof (body.gallery ?? "") !== "string" ||
    typeof (body.token ?? "") !== "string"
  ) {
    throw new HttpError(400, "Проверьте поля подключения.");
  }
  const url = body.url.trim().replace(/\/+$/, "");
  try {
    const parsed = new URL(url);
    if (
      !["http:", "https:"].includes(parsed.protocol) || parsed.username ||
      parsed.password || parsed.search ||
      parsed.hash || parsed.port === "0" || /\s/.test(url)
    ) throw new Error();
  } catch {
    throw new HttpError(
      400,
      "Укажите адрес monbooru, например http://127.0.0.1:8455.",
    );
  }
  const token = (body.token as string | undefined)?.trim() ||
    (url === previous.url ? previous.token : "");
  if (!/^[!-~]+$/.test(token)) {
    throw new HttpError(400, "Введите API-токен monbooru с правом read.");
  }
  return {
    ...previous,
    url,
    token,
    gallery: (body.gallery as string | undefined)?.trim() ?? "",
    query: "",
  };
}

const transferCapabilities = new WeakMap<SourceConfig, { until: number; supported: boolean }>();

export interface MonbooruForward {
  source: string;
  port: number;
}

interface SearchPage {
  results: (ImageRow & { gallery: string })[];
  total?: number;
  rawCount?: number;
  rawLastId?: string;
}

// Keep the original URL as the key for queued decisions and review history.
export function monbooruEndpoint(url: string, forward?: MonbooruForward) {
  const base = url.replace(/\/+$/, "");
  return forward?.source === base ? `http://127.0.0.1:${forward.port}` : base;
}

export class Monbooru {
  constructor(
    readonly config: SourceConfig,
    readonly galleries: string[],
    readonly forward?: MonbooruForward,
    private readonly sfwCheck: boolean | (() => boolean) = false,
  ) {}

  get sfw(): boolean {
    return typeof this.sfwCheck === "function" ? this.sfwCheck() : this.sfwCheck;
  }

  get url() {
    return this.config.url.replace(/\/+$/, "");
  }
  get endpoint() {
    return monbooruEndpoint(this.url, this.forward);
  }
  get gallery() {
    return this.config.gallery || "";
  }

  galleryFor(row: ImageRow, gallery = ""): string {
    return gallery || row.gallery ||
      decodeURIComponent(
        /^\/thumbnails\/([^/]+)\/\d+\.jpg$/.exec(row.thumbnail_url ?? "")
          ?.[1] ?? "",
      ) ||
      this.gallery;
  }

  async open(
    endpoint: string,
    gallery: string,
    params: Record<string, string | number> = {},
    options: RequestInit = {},
  ) {
    if (!this.config.token) {
      throw new HttpError(409, "Подключите monbooru в настройках разметки.");
    }
    const url = new URL(`${this.endpoint}/api/v1/${endpoint}`);
    for (const [name, value] of Object.entries(params)) {
      url.searchParams.set(name, String(value));
    }
    if (gallery) url.searchParams.set("gallery", gallery);
    const headers = new Headers(options.headers);
    headers.set("Authorization", `Bearer ${this.config.token}`);
    let response: Response;
    try {
      response = await fetch(url, {
        ...options,
        headers,
        redirect: "error",
        signal: AbortSignal.any([
          AbortSignal.timeout(options.body ? 120_000 : 20_000),
          ...(options.signal ? [options.signal] : []),
        ]),
      });
    } catch {
      options.signal?.throwIfAborted();
      throw new HttpError(
        502,
        "Не удалось связаться с monbooru. Проверьте адрес и доступность сервера.",
      );
    }
    if (!response.ok) {
      let code: string | null = null;
      if ([400, 409, 412].includes(response.status)) {
        try {
          code = JSON.parse(
            new TextDecoder().decode(await readBytes(response, 4096)),
          ).code ?? null;
        } catch { /* Upstream may omit an error body. */ }
      } else await response.body?.cancel();
      const messages: Record<number, string> = {
        400: "Проверьте фильтр и имя галереи в настройках подключения.",
        401: "monbooru отклонил токен. Проверьте права.",
        403: "Проверьте права токена для галереи.",
        404: "Файл не найден в галерее monbooru.",
        503: "В monbooru сейчас нет доступной активной галереи.",
      };
      throw new HttpError(
        response.status,
        messages[response.status] || `monbooru вернул HTTP ${response.status}.`,
        code,
      );
    }
    return response;
  }

  // Probe the contract, never retry a refused/ambiguous mutation via multipart.
  async supportsVerifiedTransfer() {
    const cached = transferCapabilities.get(this.config);
    if (cached && cached.until > Date.now()) return cached.supported;
    let supported = false;
    try {
      const { paths } = await (await this.open("openapi.json", "")).json();
      supported = paths?.["/images/{id}/transfer-copy"]?.post?.operationId === "verifiedTransferCopy" &&
        paths?.["/images/{id}/verify-file"]?.get?.operationId === "verifyOriginalFile";
    } catch (error) {
      if (!(error instanceof HttpError && error.status === 404)) throw error;
    }
    transferCapabilities.set(this.config, { until: Date.now() + 60_000, supported });
    return supported;
  }

  async search(
    gallery: string,
    q: string,
    options: Record<string, string | number>,
    allowMissing = false,
    signal?: AbortSignal,
    bypassSfw = false,
  ): Promise<SearchPage> {
    const enforceSfw = this.sfw && !bypassSfw;
    try {
      const response = await this.open("images/search", gallery, {
        ...options,
        q: withSfwQuery(q, enforceSfw),
      }, { signal });
      const { results, total } = await response.json() as {
        results: ImageRow[];
        total?: number;
      };
      if (
        !Array.isArray(results) ||
        results.some((item) => !item || !/^[1-9]\d{0,18}$/.test(String(item.id)))
      ) {
        throw new Error("invalid search results");
      }
      return {
        rawCount: results.length,
        rawLastId: results.length ? String(results.at(-1)!.id) : undefined,
        results: (enforceSfw ? results.filter(isGeneralRating) : results).map((item) => ({
          ...item,
          gallery: this.galleryFor(item, gallery),
        })),
        total,
      };
    } catch (error) {
      signal?.throwIfAborted();
      if (error instanceof HttpError) {
        if (allowMissing && error.code === "invalid_gallery") {
          return {
            results: [],
            rawCount: 0,
            total: 0,
          };
        }
        throw error;
      }
      throw new HttpError(
        502,
        "Ответ monbooru не соответствует API /api/v1/images/search.",
      );
    }
  }

  async matches(values: string[], field = "md5", query = "", signal?: AbortSignal, bypassSfw = false) {
    if (!values.length) return [];
    const galleries = this.galleries.length ? this.galleries : [this.gallery];
    const found: ImageRow[] = [];
    for (let start = 0; start < values.length; start += 40) {
      const batch = values.slice(start, start + 40);
      const terms = batch.map((value) => `${field}:${value}`).join(" OR ");
      const q = query ? `( ${query} ) AND ( ${terms} )` : terms;
      const selected = new Set(batch);
      const pages = await Promise.all(
        galleries.map((gallery) =>
          this.search(
            gallery,
            q,
            { sort: "id", limit: batch.length, include_total: "false" },
            galleries.length > 1,
            signal,
            bypassSfw,
          )
        ),
      );
      for (const { results } of pages) {
        found.push(
          ...results.filter((row) =>
            selected.has(
              String(
                field === "hash" ? row.sha256 : field === "id" ? row.id : row.md5,
              ).toLowerCase(),
            )
          ),
        );
      }
    }
    return found;
  }

  async *scan(
    gallery: string,
    q: string,
    order: "asc" | "desc" = "asc",
    cursor?: string,
    limit = 200,
    signal?: AbortSignal,
  ) {
    function advance(id: string) {
      if (cursor && (order === "asc" ? BigInt(id) <= BigInt(cursor) : BigInt(id) >= BigInt(cursor))) {
        throw new HttpError(502, "monbooru вернул изображения в неверном порядке ID.");
      }
      cursor = id;
    }
    while (true) {
      const { results, rawLastId } = await this.search(
        gallery,
        cursor ? `${q} id:${order === "asc" ? ">" : "<"}${cursor}` : q,
        {
          sort: "id",
          order,
          limit,
          include_total: "false",
        },
        false,
        signal,
      );
      if (!results.length && !rawLastId) return;
      for (const row of results) {
        advance(String(row.id));
        yield row;
      }
      // The trailing rows (or the entire page) may have been filtered out.
      if (rawLastId && rawLastId !== String(results.at(-1)?.id)) advance(rawLastId);
    }
  }

  async file(row: ImageRow, thumb = false, signal?: AbortSignal) {
    const response = await this.open(
      `images/${row.id}/${thumb ? "thumbnail" : "file"}`,
      this.galleryFor(row),
      {},
      { signal },
    );
    let bytes: Uint8Array<ArrayBuffer>;
    try {
      bytes = await readBytes(response, thumb ? 1024 * 1024 : undefined);
    } catch (error) {
      signal?.throwIfAborted();
      if (error instanceof HttpError) throw error;
      throw new HttpError(502, "monbooru передал файл не полностью.");
    }
    const length = response.headers.get("content-length");
    if (
      length && !response.headers.get("content-encoding") &&
      bytes.length !== Number(length)
    ) {
      throw new HttpError(502, "monbooru передал файл не полностью.");
    }
    if (!bytes.length) throw new HttpError(404, "Файл изображения пуст.");
    return {
      bytes,
      mime: response.headers.get("content-type")?.split(";", 1)[0].toLowerCase() ||
        "",
    };
  }

  async original(md5: string, gallery?: string, id?: string, signal?: AbortSignal, bypassSfw = false) {
    const direct = gallery && id ? { id, gallery } : undefined;
    const candidates: ImageRow[] = direct ? [direct] : await this.matches([md5], "md5", "", signal, bypassSfw);
    const details = async ({ id, gallery }: { id: string; gallery: string }): Promise<ImageRow> => {
      const metadata = await this.open(`images/${id}`, gallery, {}, { signal });
      return { ...await metadata.json(), id, gallery };
    };
    let mismatched = false;
    for (const candidate of candidates) {
      if (candidate.is_missing) continue;
      let row = candidate;
      if (this.sfw && !bypassSfw) {
        if (direct) row = await details(direct);
        assertSfwAllowed(isGeneralRating(row), true);
      }
      try {
        const { bytes, mime } = await this.file(row, false, signal);
        if (digest(bytes) === md5) {
          if (this.sfw && !bypassSfw) {
            // Direct requests started with SFW off have no rating yet.
            if (direct && row === direct) row = await details(direct);
            assertSfwAllowed(isGeneralRating(row), true);
          }
          return {
            bytes,
            mime,
            row,
            page: `${this.endpoint}/i/${digest(bytes, "sha256")}`,
          };
        }
        mismatched = true;
      } catch (error) {
        if (!(error instanceof HttpError && error.status === 404)) throw error;
      }
    }
    throw new HttpError(
      mismatched ? 409 : 404,
      mismatched
        ? "MD5 оригинала отличается от сохранённой оценки."
        : "Изображение отсутствует в подключённых галереях.",
    );
  }

  async thumbnail(md5: string, signal?: AbortSignal, bypassSfw = false) {
    for (const row of await this.matches([md5], "md5", "", signal, bypassSfw)) {
      if (row.is_missing) continue;
      assertSfwAllowed(isGeneralRating(row), this.sfw && !bypassSfw);
      try {
        const { bytes, mime } = await this.file(row, true, signal);
        if (mime === "image/jpeg" && bytes[0] === 255 && bytes[1] === 216) {
          assertSfwAllowed(isGeneralRating(row), this.sfw && !bypassSfw);
          return bytes;
        }
      } catch (error) {
        if (
          !(error instanceof HttpError &&
            [400, 404, 405, 413, 501].includes(error.status))
        ) throw error;
      }
    }
    return null;
  }
}

export function imagePhash(row: ImageRow) {
  return row.phash && PHASH.test(row.phash) ? row.phash.toLowerCase() : undefined;
}
