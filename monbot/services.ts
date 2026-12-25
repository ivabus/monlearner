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
  ingested_at?: string;
  tags: Tag[];
  source?: string;
  url?: string;
  original_source?: string;
  sources?: { site: string; url: string; post_id: string; original?: string }[];
}

export interface Score {
  x?: number;
  y?: number;
  sha256?: string;
  revision?: string;
  import_score?: number;
  import_threshold?: number;
  import_band?: [number, number];
}

export type Decision =
  | "reject"
  | "reject_train"
  | "import"
  | "import_train"
  | "remove";

export class HttpError extends Error {
  constructor(public status: number, service: string) {
    super(`${service}: HTTP ${status}`);
  }
}

export function endpoint(base: string, path: string): string {
  return `${base.replace(/\/+$/, "")}/${path}`;
}

const IMAGE_QUERY = "mime:jpeg,png,webp,avif,jxl,gif";
const IMPORT_METADATA = [
  "meta:train",
  "meta:train_import",
  "meta:validation",
] as const;

export class Monbooru {
  private verifiedTransfer?: { supported: boolean; until: number };

  constructor(private url: string, private token: string) {}

  private async request(
    path: string,
    gallery = "streaming",
    init: RequestInit = {},
  ) {
    const headers = new Headers(init.headers);
    headers.set("Authorization", `Bearer ${this.token}`);
    headers.set("X-Monbooru-Gallery", gallery);
    const response = await fetch(endpoint(this.url, `api/v1/${path}`), {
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

  private inboxFilters(rating: string) {
    return [
      "inbox:true",
      IMAGE_QUERY,
      "-meta:import",
      "-meta:no_import",
      "-meta:train_import",
      rating === "all"
        ? ""
        : rating === "unrated"
        ? "-cat:rating"
        : `rating:${rating}`,
    ];
  }

  inbox(rating: string, limit: number, before?: number) {
    const terms = this.inboxFilters(rating);
    if (before !== undefined) terms.push(`id:<${before}`);
    return this.search(terms.filter(Boolean).join(" "), limit);
  }

  randomInbox(rating: string, excluded: Set<number>, indexedOnly: boolean) {
    const terms = this.inboxFilters(rating);
    if (indexedOnly) terms.push("recommended:false");
    for (const id of excluded) terms.push(`-id:${id}`);
    return this.search(
      terms.filter(Boolean).join(" "),
      indexedOnly ? 8 : 24,
      "streaming",
      "random",
    );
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

  relatedInbox(rating: string, ids: number[]) {
    const query = [
      ...this.inboxFilters(rating),
      `( ${ids.map((id) => `id:${id}`).join(" OR ")} )`,
    ];
    return this.search(query.filter(Boolean).join(" "), ids.length);
  }

  async image(id: number): Promise<Image> {
    return await (await this.request(`images/${id}`)).json() as Image;
  }

  async still(id: number, resize = false): Promise<Blob | undefined> {
    const response = await this.request(`images/${id}/still`);
    const size = Number(response.headers.get("content-length"));
    if (!resize && size > 0 && size <= 10_000_000) {
      const photo = await response.blob();
      if (photo.size <= 10_000_000) return photo;
      return this.resizePhoto(photo.stream());
    }
    if (response.body) return this.resizePhoto(response.body);
  }

  private async resizePhoto(
    input: ReadableStream<Uint8Array>,
  ): Promise<Blob | undefined> {
    let ffmpeg: Deno.ChildProcess;
    try {
      ffmpeg = new Deno.Command(Deno.env.get("FFMPEG_PATH") ?? "ffmpeg", {
        args: [
          "-hide_banner",
          "-loglevel",
          "error",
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
        ],
        stdin: "piped",
        stdout: "piped",
        stderr: "null",
        signal: AbortSignal.timeout(25_000),
      }).spawn();
    } catch (error) {
      await input.cancel();
      throw error;
    }
    const output = ffmpeg.output();
    await input.pipeTo(ffmpeg.stdin).catch(() => {});
    const { success, stdout } = await output;
    if (success && stdout.length > 0 && stdout.length <= 10_000_000) {
      return new Blob([stdout], { type: "image/jpeg" });
    }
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
    const present = new Set(
      image.tags.map(({ category, name }) =>
        category ? `${category}:${name}` : name
      ),
    );
    const desired = importing ? "meta:import" : "meta:no_import";
    const opposite = importing ? "meta:no_import" : "meta:import";
    const add = [
      ...new Set([
        desired,
        ...(train ? ["meta:train"] : []),
        ...(copied ? ["meta:streaming"] : []),
        ...carry,
      ]),
    ].filter((tag) => !present.has(tag));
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
      const applied = new Set(
        (Array.isArray(result) ? result : result.tags).map((
          { category, name },
        ) => category ? `${category}:${name}` : name),
      );
      if (tags.some((tag) => applied.has(tag) !== (method === "POST"))) {
        throw new Error("Monbooru не подтвердил служебные теги");
      }
    }
  }

  private carriedMetadata(image: Image): string[] {
    const present = new Set(
      image.tags.map(({ category, name }) =>
        category ? `${category}:${name}` : name
      ),
    );
    return IMPORT_METADATA.filter((tag) => present.has(tag));
  }

  private async copy(image: Image, train: boolean): Promise<Image> {
    if (!/^[a-f0-9]{64}$/.test(image.sha256)) {
      throw new Error("Некорректный SHA-256");
    }
    const carry = this.carriedMetadata(image);
    const [existing] = await this.search(`hash:${image.sha256}`, 1, "default");
    if (existing) {
      if (existing.sha256 !== image.sha256) {
        throw new Error("Monbooru вернул другой файл");
      }
      await this.setLabel(existing, true, train, "default", true, carry);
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
            `images/${image.id}/transfer-copy`,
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
      await this.setLabel(saved, true, train, "default", true, carry);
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
        category !== "meta" || name !== "no_import"
      ).map(({ category, name }) => category ? `${category}:${name}` : name),
    );
    tagSet.add("meta:streaming");
    tagSet.add("meta:import");
    if (train) tagSet.add("meta:train");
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
    const applied = new Set(
      (copy.tags ?? []).map(({ category, name }) =>
        category ? `${category}:${name}` : name
      ),
    );
    if (
      copy.sha256 !== image.sha256 || !applied.has("meta:streaming") ||
      !applied.has("meta:import") ||
      carry.some((tag) => !applied.has(tag)) ||
      (train && !applied.has("meta:train"))
    ) throw new Error("Monbooru не подтвердил копию в default");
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
      await response.body?.cancel();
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

  async decide(expected: Image, decision: Decision) {
    const image = await this.image(expected.id);
    if (!image.is_inbox || image.sha256 !== expected.sha256) return false;
    if (decision === "remove") {
      const paths = new Set([image.canonical_path, ...image.aliases ?? []]);
      const copies = await this.search(`hash:${image.sha256}`, 8, "default");
      if (
        copies.some((copy) =>
          [copy.canonical_path, ...copy.aliases ?? []].some((path) =>
            paths.has(path)
          )
        )
      ) throw new HttpError(409, "Оригинал используется обеими галереями");
      try {
        const removed = await this.request(
          `images/${image.id}/guarded`,
          "streaming",
          {
            method: "DELETE",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              sha256: image.sha256,
              protected_tag_names: ["import"],
            }),
          },
        );
        await removed.body?.cancel();
        return true;
      } catch (error) {
        if (error instanceof HttpError && error.status === 412) return false;
        throw error;
      }
    }
    const importing = decision === "import" || decision === "import_train";
    const train = decision.endsWith("_train");
    if (importing) {
      await this.setLabel(image, true, train, "streaming");
      const copy = await this.copy(image, train);
      await this.verifyDefaultCopy(copy, image);
      try {
        const removed = await this.request(
          `images/${image.id}/guarded`,
          "streaming",
          {
            method: "DELETE",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ sha256: image.sha256, sha256_only: true }),
          },
        );
        await removed.body?.cancel();
      } catch (error) {
        if (!(error instanceof HttpError && error.status === 404)) throw error;
      }
      return true;
    }
    await this.setLabel(image, false, train, "streaming");
    const [existing] = await this.search(`hash:${image.sha256}`, 1, "default");
    if (existing && existing.sha256 === image.sha256) {
      await this.setLabel(existing, false, train, "default");
    }
    const patched = await this.request(`images/${image.id}`, "streaming", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ is_inbox: false }),
    });
    await patched.body?.cancel();
    return true;
  }
}

export class Scorer {
  revision?: string;

  constructor(
    private url: string,
    private token: string,
    private request = fetch,
  ) {}

  async scores(images: Image[]) {
    const pending = images.flatMap(({ md5, sha256 }, index) =>
      md5 && /^[a-f0-9]{32}$/.test(md5) && /^[a-f0-9]{64}$/.test(sha256)
        ? [{ index, md5, sha256 }]
        : []
    );
    const scores: (Score | undefined)[] = images.map(() => undefined);
    if (!pending.length) return scores;
    const response = await this.request(endpoint(this.url, "score-batch"), {
      method: "POST",
      headers: {
        Authorization: `Bearer ${this.token}`,
        "Content-Type": "application/json",
      },
      body: JSON.stringify(pending.map(({ md5, sha256 }) => ({ md5, sha256 }))),
      redirect: "error",
      signal: AbortSignal.timeout(10_000),
    });
    if (!response.ok) {
      await response.body?.cancel();
      throw new HttpError(response.status, "Rust-оценщик");
    }
    const { revision, results } = (await response.json()) as {
      revision?: string;
      results: (Score & { cache_miss?: boolean })[];
    };
    if (!Array.isArray(results) || results.length !== pending.length) {
      throw new Error("Некорректный ответ Rust-оценщика");
    }
    if (typeof revision === "string" && revision) this.revision = revision;
    pending.forEach(({ index, sha256 }, position) => {
      const score = results[position];
      if (score?.sha256 === sha256 && !score.cache_miss) {
        scores[index] = revision && !score.revision
          ? { ...score, revision }
          : score;
      }
    });
    return scores;
  }
}
