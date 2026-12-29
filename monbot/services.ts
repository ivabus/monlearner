export interface Tag {
  category: string;
  name: string;
}

export interface Image {
  id: number;
  sha256: string;
  md5?: string;
  canonical_path: string;
  aliases?: string[];
  is_inbox: boolean;
  is_missing?: boolean;
  ingested_at?: string;
  recommended?: string | null;
  tags: Tag[];
  source?: string;
  url?: string;
  original_source?: string;
  sources?: { site: string; url: string; post_id: string; original?: string }[];
}

export function matchesRating(image: Image, rating: string) {
  if (rating === "all") return true;
  const ratings = image.tags.filter((tag) => tag.category === "rating");
  if (rating === "unrated") return ratings.length === 0;
  return ratings.length > 0 && ratings.every((tag) => tag.name === rating);
}

export interface Score {
  x?: number;
  y?: number;
  sha256?: string;
  revision?: string;
  rank?: number;
  import_score?: number;
  import_std?: number;
  recommendation?: RankedRecommendation;
  import_threshold?: number;
  import_band?: [number, number];
}

const savedRecommendations = {
  recommended: "true",
  uncertain: "maybe",
  rejected: "false",
} as const;
const savedValues = new Set<string>(Object.values(savedRecommendations));

export function hasSavedRecommendation(image: Image) {
  return savedValues.has(image.recommended ?? "");
}

type RankedRecommendation = keyof typeof savedRecommendations;
type Recommendation = RankedRecommendation | "unavailable" | "all";

export function savedRecommendationStatus(
  image: Image,
): Exclude<Recommendation, "all"> {
  switch (image.recommended) {
    case "true":
      return "recommended";
    case "maybe":
      return "uncertain";
    case "false":
      return "rejected";
    default:
      return "unavailable";
  }
}

export function recommendationStatus(
  score?: Score,
): Exclude<Recommendation, "all"> {
  if (score?.recommendation) return score.recommendation;
  if (score?.import_score == null || score.import_threshold == null) {
    return "unavailable";
  }
  const {
    import_score: value,
    import_threshold: threshold,
    import_band: band,
  } = score;
  if (band && value >= band[0] && value <= band[1]) return "uncertain";
  return value >= threshold ? "recommended" : "rejected";
}

export function compareScores(a: { score?: Score }, b: { score?: Score }) {
  const left = a.score?.import_score ?? -Infinity;
  const right = b.score?.import_score ?? -Infinity;
  return left === right ? 0 : right - left;
}

export function formatImportScore(score: Score) {
  const std = score.import_std;
  const spread = typeof std === "number" && Number.isFinite(std) && std >= 0
    ? ` ±${formatScore(std)}`
    : "";
  return formatScore(score.import_score) + spread;
}

export function rankLabel(score?: Score) {
  return Number.isFinite(score?.rank)
    ? ` · Rank ${formatScore(score?.rank, true)}`
    : "";
}

function formatScore(value?: number, signed = false) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  const magnitude = Math.abs(value);
  const tiny = signed && magnitude > 0 && magnitude < 0.005;
  return value.toLocaleString("ru-RU", {
    ...(tiny ? { maximumSignificantDigits: 2 } : { maximumFractionDigits: 2 }),
    signDisplay: signed ? "exceptZero" : "auto",
    notation: magnitude >= 1e6 || (tiny && magnitude < 1e-6)
      ? "scientific"
      : "standard",
  });
}

export function scoreAxes(image: Image, score?: Score) {
  const stored = (category: string) => {
    const tag = image.tags.find((item) => item.category === category);
    return tag?.name ? Number(tag.name) : undefined;
  };
  return {
    x: formatScore(score?.x ?? stored("style"), true),
    y: formatScore(score?.y ?? stored("quality"), true),
  };
}

export function explainScore(image: Image, score?: Score) {
  const { x, y } = scoreAxes(image, score);
  const value = score?.import_score;
  const threshold = score?.import_threshold;
  const margin = value != null && threshold != null
    ? value - threshold
    : undefined;
  const band = score?.import_band;
  const std = score?.import_std;
  return [
    `X ${x} · Y ${y}`,
    `Импорт ${formatScore(value)} · Порог ${formatScore(threshold)}`,
    `Отступ от порога ${formatScore(margin, true)}`,
    `Зона неопределённости ${
      band ? `от ${formatScore(band[0])} до ${formatScore(band[1])}` : "—"
    }`,
    `Разброс ансамбля (σ) ${
      formatScore(std != null && std >= 0 ? std : undefined)
    }`,
  ].join("\n");
}

export type Decision =
  | "reject"
  | "reject_train"
  | "import"
  | "import_train"
  | "remove";

export type DecisionWarning =
  | "source_retained"
  | "files_retained"
  | "cleanup_unconfirmed";

type DecisionResult =
  | { outcome: "applied"; warning?: DecisionWarning }
  | { outcome: "stale" | "unavailable"; warning?: never };

export function groupDecision<T>(
  cards: T[],
  action: Exclude<Decision, "remove"> | "rest",
) {
  return {
    decision: action === "rest" ? "reject" as const : action,
    targets: action === "rest" ? cards.slice(1) : cards,
    individual: action === "rest" ? cards.slice(0, 1) : [],
  };
}

export async function* applyGroupDecisions<T extends { image: Image }>(
  gallery: Monbooru,
  { decision, targets, individual }: ReturnType<typeof groupDecision<T>>,
) {
  // The session owns this queue. Keep the anchor, failures and all untried
  // cards recoverable before handing each result to the decision logger.
  let next = individual.length;
  individual.push(...targets);
  for (const card of targets) {
    let result: DecisionResult;
    try {
      result = await gallery.decide(card.image, decision);
    } catch {
      next++;
      yield { card, outcome: "failed" as const, warning: undefined };
      continue;
    }
    individual.splice(next, 1);
    yield { card, ...result };
  }
}

export class HttpError extends Error {
  constructor(public status: number, service: string) {
    super(`${service}: HTTP ${status}`);
  }
}

export function endpoint(base: string, path: string): string {
  return `${base.replace(/\/+$/, "")}/${path}`;
}

export function telegramError(error: unknown, pattern: RegExp) {
  if (!error || typeof error !== "object") return false;
  if ("description" in error && typeof error.description === "string") {
    return pattern.test(error.description);
  }
  return error instanceof Error && pattern.test(error.message);
}

export class PendingDeletes {
  private messages = new Map<string, { chatId: number; messageId: number }>();
  private inFlight = new Set<string>();

  constructor(
    private remove: (chatId: number, messageId: number) => Promise<unknown>,
  ) {}

  get size() {
    return this.messages.size;
  }

  add(chatId: number, messageId: number) {
    this.messages.set(`${chatId}:${messageId}`, { chatId, messageId });
  }

  async retry() {
    await Promise.all([...this.messages].map(async ([key, message]) => {
      if (this.inFlight.has(key)) return;
      this.inFlight.add(key);
      try {
        await this.remove(message.chatId, message.messageId);
      } catch (error) {
        if (!telegramError(error, /message to delete not found/i)) return;
      } finally {
        this.inFlight.delete(key);
      }
      this.messages.delete(key);
    }));
  }
}

export class GlobalSfw {
  private cached?: { enabled: boolean; until: number };
  private pending?: Promise<boolean>;

  constructor(
    private url: string,
    private token?: string,
    private fetcher = fetch,
    private now = Date.now,
  ) {}

  enabled(forceRefresh = false): Promise<boolean> {
    if (!forceRefresh) {
      if (this.pending) return this.pending;
      if (this.cached && this.cached.until > this.now()) {
        return Promise.resolve(this.cached.enabled);
      }
    }
    this.cached = undefined;
    const request: Promise<boolean> = this.refresh().then((enabled) => {
      // An older request must never overwrite a later forced check.
      if (this.pending !== request) return this.pending ?? this.enabled();
      this.cached = { enabled, until: this.now() + 5_000 };
      return enabled;
    }).finally(() => {
      if (this.pending === request) this.pending = undefined;
    });
    this.pending = request;
    return request;
  }

  private async refresh(): Promise<boolean> {
    const response = await this.fetcher(endpoint(this.url, "api/sfw"), {
      headers: this.token ? { Authorization: `Bearer ${this.token}` } : {},
      redirect: "error",
      cache: "no-store",
      signal: AbortSignal.timeout(3_000),
    });
    if (!response.ok) {
      await response.body?.cancel();
      throw new HttpError(response.status, "MonLearner SFW");
    }
    const state = await response.json();
    if (typeof state?.sfw !== "boolean") {
      throw new Error("Неверный ответ MonLearner SFW");
    }
    return state.sfw;
  }
}

const IMAGE_QUERY = "mime:jpeg,png,webp,avif,jxl,gif";
const IMPORT_METADATA = [
  "meta:train",
  "meta:train_import",
  "meta:validation",
] as const;

function tagNames(tags: Tag[]) {
  return new Set(
    tags.map(({ category, name }) => category ? `${category}:${name}` : name),
  );
}

export async function runFfmpeg(
  input: ReadableStream<Uint8Array>,
  args: string[],
  path = Deno.env.get("FFMPEG_PATH") ?? "ffmpeg",
  timeoutMs = 25_000,
) {
  let process: Deno.ChildProcess;
  try {
    process = new Deno.Command(path, {
      args: ["-hide_banner", "-loglevel", "error", ...args],
      stdin: "piped",
      stdout: "piped",
      stderr: "null",
    }).spawn();
  } catch (error) {
    void input.cancel().catch(() => {});
    throw error;
  }
  const pipe = new AbortController();
  let killTimer: ReturnType<typeof setTimeout> | undefined;
  const terminate = (signal: Deno.Signal) => {
    try {
      process.kill(signal);
    } catch (error) {
      if (!(error instanceof Deno.errors.NotFound)) throw error;
    }
  };
  const timer = setTimeout(() => {
    terminate("SIGTERM");
    pipe.abort();
    killTimer = setTimeout(() => terminate("SIGKILL"), 2_000);
  }, timeoutMs);
  // Release both locks even if the upstream source never settles cancel().
  const writing = input.pipeTo(process.stdin, {
    signal: pipe.signal,
    preventCancel: true,
  }).catch(() => {
    void input.cancel().catch(() => {});
  });
  const exited = process.status.then(() => {
    clearTimeout(timer);
    clearTimeout(killTimer);
    pipe.abort();
  });
  try {
    const output = await process.output();
    return output.success && killTimer === undefined
      ? output.stdout
      : new Uint8Array();
  } finally {
    await exited;
    await writing;
  }
}

export async function resizePhoto(
  input: ReadableStream<Uint8Array>,
): Promise<Blob | undefined> {
  const stdout = await runFfmpeg(input, [
    "-f",
    "image2pipe",
    "-i",
    "pipe:0",
    "-frames:v",
    "1",
    "-vf",
    "scale='min(iw,2400)':'min(ih,2400)':force_original_aspect_ratio=decrease:flags=lanczos,pad='max(iw,ceil(ih/19))':'max(ih,ceil(iw/19))':(ow-iw)/2:(oh-ih)/2",
    "-c:v",
    "mjpeg",
    "-q:v",
    "3",
    "-f",
    "image2pipe",
    "pipe:1",
  ]);
  if (stdout.length > 0 && stdout.length <= 10_000_000) {
    return new Blob([stdout], { type: "image/jpeg" });
  }
}

export class Monbooru {
  private verifiedTransfer?: { supported: boolean; until: number };

  constructor(
    private url: string,
    private token: string,
    private fetcher = fetch,
  ) {}

  private async request(
    path: string,
    gallery = "streaming",
    init: RequestInit = {},
  ) {
    const headers = new Headers(init.headers);
    headers.set("Authorization", `Bearer ${this.token}`);
    headers.set("X-Monbooru-Gallery", gallery);
    const response = await this.fetcher(endpoint(this.url, `api/v1/${path}`), {
      ...init,
      headers,
      redirect: "error",
      signal: AbortSignal.timeout(
        path.endsWith("/file") || init.body instanceof FormData
          ? 120_000
          : 20_000,
      ),
    });
    if (!response.ok) {
      await response.body?.cancel();
      throw new HttpError(response.status, "Monbooru");
    }
    return response;
  }

  async inboxCountSince(timestamp: string): Promise<number> {
    const params = new URLSearchParams({
      q: `inbox:true date:>${timestamp}`,
      limit: "1",
    });
    const response = await this.request(`images/search?${params}`);
    const { total } = await response.json() as { total: number };
    return total;
  }

  private async search(
    q: string,
    limit: number,
    gallery = "streaming",
    sort = "id",
  ) {
    const params = new URLSearchParams({
      q,
      limit: String(limit),
      sort,
      order: "desc",
    });
    const response = await this.request(`images/search?${params}`, gallery);
    return ((await response.json()) as { results: Image[] }).results;
  }

  private inboxFilters(rating: string, unavailableOnly = false) {
    return [
      "inbox:true",
      IMAGE_QUERY,
      "-meta:import",
      "-meta:no_import",
      "-meta:train_import",
      // ID-sorted search can omit the saved recommendation from its response.
      ...(unavailableOnly
        ? [...savedValues].map((v) => `-recommended:${v}`)
        : []),
      rating === "all"
        ? ""
        : rating === "unrated"
        ? "-cat:rating"
        : `rating:${rating}`,
    ];
  }

  inbox(
    rating: string,
    limit: number,
    before?: number,
    unavailableOnly = false,
  ) {
    const terms = this.inboxFilters(rating, unavailableOnly);
    if (before !== undefined) terms.push(`id:<${before}`);
    return this.search(terms.filter(Boolean).join(" "), limit);
  }

  async *expiryInbox(rating: string) {
    const limit = 200;
    for (const category of Object.values(savedRecommendations)) {
      let before: number | undefined;
      while (true) {
        const terms = [...this.inboxFilters(rating), `recommended:${category}`];
        if (before !== undefined) terms.push(`id:<${before}`);
        const images = await this.search(
          terms.filter(Boolean).join(" "),
          limit,
        );
        for (const image of images) {
          if (matchesRating(image, rating)) {
            // ID-sorted results omit the saved category carried by the query.
            yield {
              ...image,
              recommended: image.recommended === undefined
                ? category
                : image.recommended,
            };
          }
        }
        if (images.length < limit) break;
        const last = images.at(-1)!.id;
        if (before !== undefined && last >= before) {
          throw new Error("Monbooru не продвинул курсор очереди очистки");
        }
        before = last;
      }
    }
  }

  async rankedInbox(
    rating: string,
    recommendation: RankedRecommendation,
    limit: number,
    after?: ImportCursor,
  ) {
    const category = savedRecommendations[recommendation];
    const terms = [...this.inboxFilters(rating), `recommended:${category}`];
    const params = new URLSearchParams({
      q: terms.filter(Boolean).join(" "),
      sort: "import_score",
      order: "desc",
      limit: String(limit),
      include_total: "false",
    });
    if (after) {
      params.set("after_import_score", `${after.import_score}~${after.id}`);
    }
    let response: Response;
    try {
      response = await this.request(`images/search?${params}`);
    } catch (error) {
      if (error instanceof HttpError && [400, 501].includes(error.status)) {
        return;
      }
      throw error;
    }
    const { results } = await response.json() as {
      results: (Image & ImportCursor & { recommended: string })[];
    };
    // Older servers can silently ignore the sort or cursor.
    let previous = after;
    for (const row of results) {
      if (
        row.recommended !== category || !Number.isFinite(row.import_score) ||
        Math.abs(row.import_score) > 10 || (previous &&
          (row.import_score > previous.import_score ||
            (row.import_score === previous.import_score &&
              row.id >= previous.id)))
      ) return;
      previous = row;
    }
    if (!after && !results.length) return;
    return results;
  }

  async relatedIds(id: number): Promise<number[]> {
    const response = await this.request(`images/${id}/relations`);
    const relations = await response.json() as {
      duplicate_group?: { member_ids: number[] };
      alternate_group?: { member_ids: number[] };
      version_parent?: number;
      version_child?: number;
      derivative_sources?: number[];
      derivatives?: number[];
    };
    return [
      ...new Set([
        id,
        ...(relations.duplicate_group?.member_ids ?? []),
        ...(relations.alternate_group?.member_ids ?? []),
        relations.version_parent,
        relations.version_child,
        ...(relations.derivative_sources ?? []),
        ...(relations.derivatives ?? []),
      ].filter((member): member is number =>
        typeof member === "number" && Number.isSafeInteger(member) && member > 0
      )),
    ];
  }

  relatedInbox(
    rating: string,
    ids: number[],
    unavailableOnly = false,
    includeSaved = false,
  ) {
    const query = [
      ...this.inboxFilters(rating, unavailableOnly),
      `( ${ids.map((id) => `id:${id}`).join(" OR ")} )`,
    ];
    return this.search(
      query.filter(Boolean).join(" "),
      ids.length,
      "streaming",
      includeSaved ? "import_score" : "id",
    );
  }

  async withSavedRecommendation(image: Image, rating: string): Promise<Image> {
    const [saved] = await this.relatedInbox(rating, [image.id], false, true);
    return saved?.id === image.id && saved.sha256 === image.sha256
      ? { ...image, recommended: saved.recommended }
      : image;
  }

  async image(id: number, gallery = "streaming"): Promise<Image> {
    return await (await this.request(`images/${id}`, gallery)).json() as Image;
  }

  async still(id: number, resize = false): Promise<Blob | undefined> {
    const response = await this.request(`images/${id}/still`);
    const size = Number(response.headers.get("content-length"));
    if (!resize && size > 0 && size <= 10_000_000) {
      const photo = await response.blob();
      if (photo.size <= 10_000_000) return photo;
      return resizePhoto(photo.stream());
    }
    if (response.body) return resizePhoto(response.body);
  }

  async thumbnail(id: number) {
    const response = await this.request(`images/${id}/thumbnail`);
    return new Uint8Array(await response.arrayBuffer());
  }

  private async supportsVerifiedTransfer(): Promise<boolean> {
    if (this.verifiedTransfer && this.verifiedTransfer.until > Date.now()) {
      return this.verifiedTransfer.supported;
    }
    let supported = false;
    try {
      const response = await this.request("openapi.json", "streaming");
      const { paths } = await response.json() as {
        paths?: Record<string, Record<string, { operationId?: string }>>;
      };
      supported = paths?.["/images/{id}/transfer-copy"]?.post?.operationId ===
          "verifiedTransferCopy" &&
        paths?.["/images/{id}/verify-file"]?.get?.operationId ===
          "verifyOriginalFile";
    } catch (error) {
      if (!(error instanceof HttpError && error.status === 404)) throw error;
    }
    this.verifiedTransfer = { supported, until: Date.now() + 60_000 };
    return supported;
  }

  private async setLabel(
    image: Image,
    importing: boolean,
    train: boolean,
    gallery = "streaming",
    copied = false,
    carry: readonly string[] = [],
  ) {
    const present = tagNames(image.tags);
    const desired = importing ? "meta:import" : "meta:no_import";
    const opposite = importing ? "meta:no_import" : "meta:import";
    const required = [
      ...new Set([
        desired,
        ...(train ? ["meta:train"] : []),
        ...(copied ? ["meta:streaming"] : []),
        ...carry,
      ]),
    ];
    const add = required.filter((tag) => !present.has(tag));
    const remove = present.has(opposite) ? [opposite] : [];
    for (
      const [method, tags] of [["POST", add], ["DELETE", remove]] as const
    ) {
      if (!tags.length) continue;
      const response = await this.request(`images/${image.id}/tags`, gallery, {
        method,
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tags, via: "monbot" }),
      });
      const result = (await response.json()) as Tag[] | { tags: Tag[] };
      const applied = tagNames(Array.isArray(result) ? result : result.tags);
      if (tags.some((tag) => applied.has(tag) !== (method === "POST"))) {
        throw new Error("Monbooru не подтвердил служебные теги");
      }
    }
    return required;
  }

  private async copy(image: Image): Promise<Image> {
    if (!/^[a-f0-9]{64}$/.test(image.sha256)) {
      throw new Error("Некорректный SHA-256");
    }
    const [existing] = await this.search(`hash:${image.sha256}`, 1, "default");
    if (existing) {
      if (existing.sha256 !== image.sha256) {
        throw new Error("Monbooru вернул другой файл");
      }
      return existing;
    }
    if (
      image.md5 && /^[a-f0-9]{32}$/.test(image.md5) &&
      await this.supportsVerifiedTransfer()
    ) {
      let saved: Image;
      const deadline = Date.now() + 15_000;
      for (;;) {
        try {
          const response = await this.request(
            `images/${image.id}/transfer-copy?gallery=streaming`,
            "streaming",
            {
              method: "POST",
              headers: { "Content-Type": "application/json" },
              body: JSON.stringify({
                target: "default",
                sha256: image.sha256,
                md5: image.md5,
              }),
            },
          );
          saved = await response.json() as Image;
          break;
        } catch (error) {
          if (
            !(error instanceof HttpError && error.status === 409) ||
            Date.now() >= deadline
          ) throw error;
          await new Promise((resolve) => setTimeout(resolve, 500));
        }
      }
      if (saved.sha256 !== image.sha256 || saved.md5 !== image.md5) {
        throw new Error("Monbooru не подтвердил копию в default");
      }
      return saved;
    }
    const original = await this.request(`images/${image.id}/file`);
    const file = await original.blob();
    const digest = new Uint8Array(
      await crypto.subtle.digest("SHA-256", await file.arrayBuffer()),
    ).toHex();
    if (digest !== image.sha256) throw new Error("Оригинал изменился");
    const tagSet = new Set(
      image.tags.filter(({ category, name }) =>
        category !== "meta" || (name !== "no_import" && name !== "import")
      ).map(({ category, name }) => category ? `${category}:${name}` : name),
    );
    const form = new FormData();
    form.set(
      "file",
      file,
      image.canonical_path.split(/[\\/]/).at(-1) || "image",
    );
    form.set("client_tags", JSON.stringify([...tagSet].sort()));
    form.set("via", "monbot");
    const source = image.sources?.find((item) => item.url === image.url) ??
      image.sources?.[0];
    const site = source?.site || image.source;
    const url = source?.url || image.url;
    const originalUrl = source?.original || image.original_source;
    if (site) form.set("source", site);
    if (url) form.set("url", url);
    if (source?.post_id) form.set("post_id", source.post_id);
    if (originalUrl) form.set("original", originalUrl);
    const response = await this.request("images", "default", {
      method: "POST",
      body: form,
    });
    const result = await response.json() as { image?: Image } & Partial<Image>;
    const copy = (result.image ?? result) as Image;
    if (copy.sha256 !== image.sha256) {
      throw new Error("Monbooru не подтвердил копию в default");
    }
    return copy;
  }

  private async verifyDefaultCopy(copy: Image, expected: Image) {
    if (
      expected.md5 && /^[a-f0-9]{32}$/.test(expected.md5) &&
      await this.supportsVerifiedTransfer()
    ) {
      const params = new URLSearchParams({
        md5: expected.md5,
        sha256: expected.sha256,
      });
      const response = await this.request(
        `images/${copy.id}/verify-file?${params}`,
        "default",
      );
      const proof = await response.json();
      if (
        proof.verified !== true || proof.gallery !== "default" ||
        proof.id !== String(copy.id) || proof.md5 !== expected.md5 ||
        proof.sha256 !== expected.sha256
      ) throw new Error("Не удалось проверить копию в default");
      return;
    }
    const response = await this.request(`images/${copy.id}/file`, "default");
    const digest = new Uint8Array(
      await crypto.subtle.digest("SHA-256", await response.arrayBuffer()),
    ).toHex();
    if (digest !== expected.sha256) {
      throw new Error("Не удалось проверить копию в default");
    }
  }

  private async guardedDelete(
    image: Image,
    protectedTag: "import" | "no_import",
    protectedNames: string[],
  ): Promise<DecisionResult> {
    try {
      const removed = await this.request(
        `images/${image.id}/guarded`,
        "streaming",
        {
          method: "DELETE",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sha256: image.sha256,
            tag_category: "meta",
            tag_name: protectedTag,
            protected_tag_names: protectedNames,
          }),
        },
      );
      if (removed.status === 200) {
        const result = await removed.json();
        if (Number(result.kept_changed_files) > 0) {
          return { outcome: "applied", warning: "files_retained" };
        }
      } else {
        await removed.body?.cancel();
        if (removed.status !== 204) {
          throw new Error("Monbooru не подтвердил удаление");
        }
      }
      return { outcome: "applied" };
    } catch (error) {
      if (error instanceof HttpError && error.status === 412) {
        return { outcome: "stale" };
      }
      if (error instanceof HttpError && error.status === 404) {
        // A server without the guarded route can also return 404.
        try {
          await this.image(image.id);
          return { outcome: "stale" };
        } catch (checkError) {
          if (checkError instanceof HttpError && checkError.status === 404) {
            return { outcome: "applied" };
          }
          throw checkError;
        }
      }
      throw error;
    }
  }

  private checkSeparateFiles(image: Image, copies: Image[]) {
    const paths = new Set([image.canonical_path, ...image.aliases ?? []]);
    if (
      copies.some((copy) =>
        [copy.canonical_path, ...copy.aliases ?? []].some((path) =>
          paths.has(path)
        )
      )
    ) throw new HttpError(409, "Оригинал используется обеими галереями");
  }

  async decide(
    expected: Image,
    decision: Decision,
  ): Promise<DecisionResult> {
    // Only a missing source card is terminal. A 404 during transfer or
    // labelling must leave the decision available for retry.
    const image = await this.image(expected.id).catch((error) => {
      if (!(error instanceof HttpError && error.status === 404)) throw error;
    });
    if (!image) return { outcome: "unavailable" };
    if (!image.is_inbox || image.sha256 !== expected.sha256) {
      return { outcome: "stale" };
    }
    if (decision === "remove") {
      const copies = await this.search(`hash:${image.sha256}`, 8, "default");
      this.checkSeparateFiles(image, copies);
      return await this.guardedDelete(image, "import", [
        "no_import",
        "train_import",
        "validation",
      ]);
    }
    const importing = decision === "import" || decision === "import_train";
    const train = decision.endsWith("_train");
    if (importing) {
      const copy = await this.copy(image);
      this.checkSeparateFiles(image, [copy]);
      await this.verifyDefaultCopy(copy, image);
      const sourceTags = tagNames(image.tags);
      const carried = IMPORT_METADATA.filter((tag) => sourceTags.has(tag));
      const required = await this.setLabel(
        copy,
        true,
        train,
        "default",
        true,
        carried,
      );
      const confirmImport = async () => {
        const latest = await this.image(copy.id, "default");
        const labels = tagNames(latest.tags);
        if (
          latest.id !== copy.id || latest.sha256 !== image.sha256 ||
          latest.is_missing || latest.canonical_path !== copy.canonical_path ||
          labels.has("meta:no_import") || required.some((tag) =>
            !labels.has(tag)
          )
        ) throw new Error("Не удалось подтвердить импорт в default");
        this.checkSeparateFiles(image, [latest]);
      };
      await confirmImport();
      // Block training tags added after the snapshot used for the copy.
      const uncarried = IMPORT_METADATA.filter((tag) => !carried.includes(tag))
        .map((tag) => tag.slice("meta:".length));
      // A conflicting decision may have changed default during cleanup.
      let cleanup: DecisionResult;
      try {
        cleanup = await this.guardedDelete(image, "no_import", uncarried);
      } catch {
        await confirmImport();
        return { outcome: "applied", warning: "cleanup_unconfirmed" };
      }
      if (cleanup.outcome === "stale") {
        await confirmImport();
        return { outcome: "applied", warning: "source_retained" };
      }
      return cleanup;
    }
    const approved = (row: Image) => tagNames(row.tags).has("meta:import");
    // A previous import can leave its streaming original in the inbox.
    if (approved(image)) return { outcome: "stale" };
    const [existing] = await this.search(`hash:${image.sha256}`, 1, "default");
    if (existing) {
      if (approved(existing)) return { outcome: "stale" };
      const copy = await this.image(existing.id, "default");
      if (
        copy.id !== existing.id || copy.sha256 !== image.sha256 ||
        approved(copy)
      ) return { outcome: "stale" };
      await this.setLabel(copy, false, train, "default");
    }
    await this.setLabel(image, false, train, "streaming");
    const patched = await this.request(`images/${image.id}`, "streaming", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ is_inbox: false }),
    });
    await patched.body?.cancel();
    return { outcome: "applied" };
  }
}

export class RevisionChanged extends Error {
  constructor() {
    super("Версия Rust-оценщика изменилась во время разбора");
  }
}

export class ScoreRevision {
  constructor(public value?: string) {}

  pin(revision?: string) {
    if (typeof revision !== "string" || !revision) return;
    if (this.value && this.value !== revision) throw new RevisionChanged();
    this.value = revision;
  }
}

export class Scorer {
  revision?: string;

  constructor(
    private url: string,
    private token: string,
    private request = fetch,
  ) {}

  private async fetchResponse(path: string, init: RequestInit = {}) {
    const headers = new Headers(init.headers);
    headers.set("Authorization", `Bearer ${this.token}`);
    const response = await this.request(endpoint(this.url, path), {
      ...init,
      headers,
      redirect: "error",
      signal: AbortSignal.timeout(10_000),
    });
    if (!response.ok) {
      await response.body?.cancel();
      throw new HttpError(response.status, "Rust-оценщик");
    }
    return response;
  }

  async checkRevision(scan: ScoreRevision) {
    const response = await this.fetchResponse("health");
    const { revision } = await response.json();
    if (typeof revision !== "string" || !revision) {
      throw new Error("Некорректный ответ Rust-оценщика");
    }
    this.revision = revision;
    scan.pin(revision);
  }

  async scores(images: Image[], scan?: ScoreRevision) {
    const pending = images.flatMap(({ md5, sha256 }, index) =>
      md5 && /^[a-f0-9]{32}$/.test(md5) && /^[a-f0-9]{64}$/.test(sha256)
        ? [{ index, md5, sha256 }]
        : []
    );
    const scores: (Score | undefined)[] = images.map(() => undefined);
    if (!pending.length) return scores;
    const response = await this.fetchResponse("score-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(pending.map(({ md5, sha256 }) => ({ md5, sha256 }))),
    });
    const { revision, results } = (await response.json()) as {
      revision?: string;
      results: (Score & { cache_miss?: boolean })[];
    };
    if (!Array.isArray(results) || results.length !== pending.length) {
      throw new Error("Некорректный ответ Rust-оценщика");
    }
    const batch = new ScoreRevision();
    batch.pin(revision);
    for (const score of results) batch.pin(score?.revision);
    if (batch.value) this.revision = batch.value;
    scan?.pin(batch.value);
    pending.forEach(({ index, sha256 }, position) => {
      const score = results[position];
      if (score?.sha256 === sha256 && !score.cache_miss) {
        scores[index] = { ...score, revision: batch.value };
      }
    });
    return scores;
  }
}

interface ImportCursor {
  id: number;
  import_score: number;
}

export interface RankedImage {
  id: number;
  sha256: string;
  score?: Score;
}

export class RankedFeed {
  private revision = new ScoreRevision();
  private entries: RankedImage[] = [];
  private index = 0;
  private after?: ImportCursor;
  private done = false;
  private seen = new Set<number>();

  constructor(
    private gallery: Monbooru,
    private scorer: Scorer | undefined,
    private rating: string,
    private recommendation: Recommendation,
    private expiring?: (revision: ScoreRevision) => Promise<RankedImage[]>,
  ) {}

  private async scan() {
    if (!this.scorer && this.recommendation !== "unavailable") return [];
    const limit = 64;
    let before: number | undefined;
    const ranked: RankedImage[] = [];
    while (true) {
      const images = await this.gallery.inbox(
        this.rating,
        limit,
        before,
        !this.scorer,
      );
      if (!images.length) break;
      const scores = await this.scorer?.scores(images, this.revision);
      for (const [index, image] of images.entries()) {
        if (!this.scorer && hasSavedRecommendation(image)) continue;
        const { id, sha256 } = image;
        const score = scores?.[index];
        if (recommendationStatus(score) === this.recommendation) {
          ranked.push({ id, sha256, score });
        }
      }
      if (images.length < limit) break;
      before = images.at(-1)!.id;
    }
    return ranked.sort((a, b) => compareScores(a, b) || b.id - a.id);
  }

  private async load() {
    const recommendation = this.recommendation;
    if (
      !this.expiring && recommendation !== "all" &&
      recommendation !== "unavailable"
    ) {
      const limit = 16;
      const page = await this.gallery.rankedInbox(
        this.rating,
        recommendation,
        limit,
        this.after,
      );
      if (page) {
        if (!page.length && this.after) {
          await this.scorer?.checkRevision(this.revision);
          this.entries = [];
          this.done = true;
          return;
        }
        // Keep the saved score and category together. Only enrich a matching prediction.
        const scores = await this.scorer?.scores(page, this.revision).catch(
          (error) => {
            if (error instanceof RevisionChanged) throw error;
            return undefined;
          },
        );
        this.entries = page.map(({ id, sha256, import_score }, index) => {
          const live = scores?.[index];
          const score = live?.import_score === import_score
            ? live
            : { import_score };
          return { id, sha256, score: { ...score, recommendation } };
        });
        const last = page.at(-1);
        if (last) this.after = { id: last.id, import_score: last.import_score };
        this.done = page.length < limit;
        return;
      }
    }
    this.entries = await (this.expiring?.(this.revision) ?? this.scan());
    this.done = true;
  }

  private reset() {
    this.revision = new ScoreRevision();
    this.entries = [];
    this.index = 0;
    this.after = undefined;
    this.done = false;
  }

  async next() {
    let restarted = false;
    while (true) {
      try {
        // A different session may have observed a reload since the last card.
        if (this.revision.value) this.revision.pin(this.scorer?.revision);
        if (this.index >= this.entries.length) {
          if (this.done) return;
          await this.load();
          this.index = 0;
          continue;
        }
      } catch (error) {
        if (!(error instanceof RevisionChanged)) throw error;
        this.reset();
        if (restarted) throw error;
        restarted = true;
        continue;
      }
      const entry = this.entries[this.index];
      if (this.seen.has(entry.id)) {
        this.index++;
        continue;
      }
      const image = await this.gallery.image(entry.id).catch((error) => {
        if (!(error instanceof HttpError && error.status === 404)) throw error;
        return undefined;
      });
      this.index++;
      if (
        image?.sha256 !== entry.sha256 || !image.is_inbox ||
        !matchesRating(image, this.rating) ||
        (!this.scorer && this.recommendation === "unavailable" &&
          hasSavedRecommendation(image))
      ) continue;
      this.seen.add(entry.id);
      return { image, score: entry.score };
    }
  }
}
