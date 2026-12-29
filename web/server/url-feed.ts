import http from "node:http";
import { BlockList, connect, isIP, type Socket } from "node:net";
import { lookup } from "node:dns/promises";
import { once } from "node:events";
import { basename, dirname, join } from "node:path";
import { digest, HttpError, json, MAX_BYTES, readBytes, readJson, type Router } from "./http.ts";
import { base64, type Inference, type ModelInfo, parseScorerItem } from "./inference.ts";
import { type ImageRow, Monbooru } from "./monbooru.ts";
import { ROOT } from "./options.ts";
import { captureSfw, guardedNdjson } from "./predict.ts";
import type { SfwState } from "./sfw.ts";

const SAMPLE_LIMIT = 16 * 1024 * 1024;
const TOKEN_BUDGET = 16 * 1024 * 1024;
const USER_AGENT = "MonLearner/0.7 (URL feed)";
const ORIGIN = "monlearner-url-feed";
// Production keeps the server, streaming checkout and config under the same mon/ directory.
const MON_ROOT = basename(dirname(ROOT)) === "mon" ? dirname(ROOT) : join(dirname(ROOT), "mon");
const GDL_CONFIG = join(MON_ROOT, "config/gallery-dl.json");
const DANBOORU_CONFIGS = [
  join(ROOT, ".monlearner/danbooru.json"),
  join(MON_ROOT, "monlearner-streaming/.monlearner/danbooru.json"),
];
const nativeHosts = new Map([
  ["danbooru.donmai.us", "danbooru"],
  ["safebooru.donmai.us", "safebooru"],
  ["aibooru.online", "aibooru"],
]);
type Gallery = "default" | "streaming";
interface ImportTarget {
  gallery: Gallery;
  decision?: "accept" | "reject";
  required: string[];
  opposite?: string;
}
type Metadata = Record<string, unknown>;
type Mode = NonNullable<ModelInfo["import_mode"]>;
type Band = [number, number] | null;
interface Entry {
  id: string;
  source: string;
  source_id: string;
  post_url: string;
  file_url: string | null;
  sample_url: string;
  can_import: boolean;
  declared_md5: string | null;
  md5: string | null;
  width: number | null;
  height: number | null;
  file_ext: string;
  file_size: number | null;
  rating: string | null;
  artist: string | null;
  tags: string[];
  withheld_categories: string[];
  parent_url: string | null;
  source_origin_url: string | null;
}
interface Policy {
  threshold: number;
  band: Band;
  score_mode: Mode;
}
export interface UrlFeedItem extends Entry, Policy {
  source_index: number;
  preview_url: string;
  already_in_gallery: Gallery | null;
  already_decided: "import" | "no_import" | null;
  existing_image_id: number | null;
  import_score: number | null;
  import_std: number | null;
  rank: number | null;
  rank_std: number | null;
  recommendation: "recommended" | "uncertain" | "rejected" | null;
  score_source: "cache" | "sample" | null;
  import_token: string;
}

const blocked = new BlockList();
for (
  const [prefix, bits] of [
    ["0.0.0.0", 8],
    ["10.0.0.0", 8],
    ["100.64.0.0", 10],
    ["127.0.0.0", 8],
    ["169.254.0.0", 16],
    ["172.16.0.0", 12],
    ["192.168.0.0", 16],
    ["192.0.0.0", 24],
    ["198.18.0.0", 15],
    ["224.0.0.0", 3],
  ] as const
) blocked.addSubnet(prefix, bits);

function publicAddress(host: string) {
  // Only global unicast IPv6. Exclude transition mechanisms and IPv4-mapped addresses.
  return isIP(host) === 6
    ? /^[23][a-f0-9]{3}:/i.test(host) && !/^(?:2002:|2001:0?:)/i.test(host)
    : isIP(host) === 4 && !blocked.check(host);
}

export function validateFeedUrl(value: unknown): URL {
  const url = typeof value === "string" && value.length <= 8192 ? URL.parse(value) : null;
  const host = url?.hostname.replace(/^\[|\]$/g, "").replace(/\.+$/, "") ?? "";
  if (
    !url || !/^https?:$/.test(url.protocol) || url.username || url.password || url.port === "0" ||
    !host || /(?:^|\.)(?:localhost|local|internal)$/.test(host) ||
    (isIP(host) ? !publicAddress(host) : !host.includes(".") || !/^[a-z0-9.-]+$/.test(host))
  ) {
    throw new HttpError(400, "Укажите публичный HTTP(S)-адрес.");
  }
  url.hostname = isIP(host) === 6 ? `[${host}]` : host;
  url.hash = "";
  return url;
}

async function destination(url: URL) {
  const host = url.hostname.replace(/^\[|\]$/g, "");
  const addresses = await lookup(host, { all: true });
  if (!addresses.length || addresses.some(({ address }) => !publicAddress(address))) {
    throw new HttpError(400, "Локальный адрес запрещён.");
  }
  return (addresses.find((a) => a.family === 4) ?? addresses[0]).address;
}

// Resolve and connect to the checked IP in one place, including redirects made
// inside gallery-dl. HTTPS stays end-to-end TLS with the original hostname.
export async function publicNetwork() {
  const sockets = new Set<Socket>();
  const track = (socket: Socket) => {
    sockets.add(socket);
    socket.on("error", () => socket.destroy());
    socket.once("close", () => sockets.delete(socket));
  };
  const proxy = http.createServer(async (req, res) => {
    try {
      const url = validateFeedUrl(req.url);
      if (url.protocol !== "http:") throw new Error();
      const hostname = await destination(url);
      if (res.destroyed) return;
      const headers: http.OutgoingHttpHeaders = { ...req.headers, host: url.host };
      delete headers["proxy-authorization"];
      delete headers["proxy-connection"];
      const upstream = http.request({
        hostname,
        port: url.port || 80,
        method: req.method,
        headers,
        path: url.pathname + url.search,
        agent: false,
      }, (reply) => {
        res.writeHead(reply.statusCode ?? 502, reply.headers);
        reply.on("error", () => res.destroy()).pipe(res);
      });
      upstream.on("error", () => res.destroy());
      res.once("close", () => upstream.destroy());
      req.pipe(upstream);
    } catch {
      res.writeHead(403).end();
    }
  });
  proxy.on("connection", track);
  proxy.on("connect", async (req, socket, head) => {
    try {
      const url = validateFeedUrl("https://" + req.url);
      const host = await destination(url);
      if (socket.destroyed) return;
      const upstream = connect(Number(url.port || 443), host);
      track(upstream);
      socket.once("close", () => upstream.destroy());
      upstream.once("close", () => socket.destroy());
      upstream.once("connect", () => {
        socket.write("HTTP/1.1 200 Connection Established\r\n\r\n");
        if (head.length) upstream.write(head);
        socket.pipe(upstream).pipe(socket);
      });
    } catch {
      socket.destroy();
    }
  });
  proxy.listen(0, "127.0.0.1");
  await once(proxy, "listening");
  const address = proxy.address() as { port: number };
  const url = `http://127.0.0.1:${address.port}`;
  const client = Deno.createHttpClient({ proxy: { url } });
  return {
    proxy: url,
    fetch: (target: URL, init: RequestInit) => fetch(target, { ...init, client }),
    [Symbol.dispose]() {
      client.close();
      proxy.close();
      for (const socket of sockets) socket.destroy();
    },
  };
}
type Network = Awaited<ReturnType<typeof publicNetwork>>;

async function external(
  network: Network,
  target: string,
  signal: AbortSignal,
  headers: Headers,
  max: number,
  image: boolean,
) {
  let url = validateFeedUrl(target);
  for (let hop = 0; hop <= 5; hop++) {
    signal.throwIfAborted();
    headers.set("User-Agent", USER_AGENT);
    const response = await network.fetch(url, { signal, redirect: "manual", headers }).catch(() => {
      signal.throwIfAborted();
      throw new HttpError(502, "Не удалось подключиться к источнику.");
    });
    if (response.status === 401 && headers.has("Authorization")) {
      await response.body?.cancel();
      headers.delete("Authorization");
      continue;
    }
    if ([301, 302, 303, 307, 308].includes(response.status)) {
      await response.body?.cancel();
      const location = response.headers.get("location");
      if (!location) break;
      const next = validateFeedUrl(URL.parse(location, url)?.href);
      if (next.origin !== url.origin) headers.delete("Authorization");
      url = next;
      continue;
    }
    const mime = response.headers.get("content-type")?.split(";")[0].trim().toLowerCase() ?? "";
    if (!response.ok || (image && !/^image\/(?:jpeg|jpg|png|webp|gif|avif|jxl)$/.test(mime))) {
      await response.body?.cancel();
      throw new HttpError(
        502,
        response.ok ? "Источник вернул не изображение." : `Источник вернул HTTP ${response.status}.`,
      );
    }
    const bytes = await readBytes(response, max);
    if (!bytes.length) throw new HttpError(502, "Источник вернул пустой файл.");
    return { bytes, mime };
  }
  throw new HttpError(502, "Некорректное перенаправление источника.");
}

class DownloadSlots {
  private waiting = new Set<() => void>();
  constructor(private free: number) {}

  async acquire(signal: AbortSignal) {
    signal.throwIfAborted();
    if (this.free > 0) this.free--;
    else {
      const { promise, resolve, reject } = Promise.withResolvers<void>();
      const cancel = () => {
        if (this.waiting.delete(resolve)) reject(signal.reason);
      };
      this.waiting.add(resolve);
      signal.addEventListener("abort", cancel, { once: true });
      try {
        await promise;
      } finally {
        signal.removeEventListener("abort", cancel);
      }
    }
    return {
      [Symbol.dispose]: () => {
        const next = this.waiting.values().next().value;
        if (next) {
          this.waiting.delete(next);
          next();
        } else this.free++;
      },
    };
  }
}

const previews = new DownloadSlots(6);
const originals = new DownloadSlots(2);
const NO_ORIGINAL = "У поста отсутствует ссылка на оригинал.";

function download(network: Network, entry: Entry, signal: AbortSignal, original = false) {
  const target = original ? entry.file_url : entry.sample_url;
  if (!target) throw new HttpError(409, NO_ORIGINAL);
  const post = new URL(entry.post_url);
  const referer = /(^|\.)pximg\.net$/.test(validateFeedUrl(target).hostname)
    ? "https://www.pixiv.net/"
    : post.origin + post.pathname;
  return external(
    network,
    target,
    AbortSignal.any([signal, AbortSignal.timeout(original ? 90_000 : 20_000)]),
    new Headers({ Referer: referer }),
    original ? MAX_BYTES : SAMPLE_LIMIT,
    true,
  );
}

function record(value: unknown): Metadata {
  return value && typeof value === "object" && !Array.isArray(value) ? value as Metadata : {};
}
function str(value: unknown) {
  return typeof value === "string" ? value.trim() : "";
}
function positive(value: unknown) {
  const n = Number(value);
  return Number.isSafeInteger(n) && n > 0 ? n : null;
}
function link(value: unknown) {
  try {
    return validateFeedUrl(value).href;
  } catch {
    return null;
  }
}
const ratings = new Map([
  ["g", "general"],
  ["s", "sensitive"],
  ["q", "questionable"],
  ["e", "explicit"],
  ["r-18", "explicit"],
  ["r-18g", "explicit"],
  ...["general", "sensitive", "questionable", "explicit"].map((v) => [v, v] as const),
]);
const categories = ["artist", "copyright", "character", "meta", "general"];
function tagsFor(m: Metadata) {
  const tags = new Set<string>();
  const known = new Set<string>();
  const withheld = new Set<string>();
  function add(category: string, value: unknown) {
    const name = str(value).replace(/\s+/g, "_");
    if (
      !name || name.length > 200 || (category === "general" && known.has(name)) ||
      (category === "meta" &&
        /^(?:import|no_import|manual_search|train|train_import|streaming|validation)$/i.test(name))
    ) return;
    known.add(name);
    const tag = category + ":" + name;
    if (tags.size < 300) tags.add(tag);
    else if (!tags.has(tag)) withheld.add(category);
  }
  for (const category of categories) {
    const value = m["tag_string_" + category] ?? m["tags_" + category] ?? record(m.tags)[category];
    for (const name of Array.isArray(value) ? value : str(value).split(/\s+/)) add(category, name);
  }
  const artist = m.artist ?? m.author ?? m.user;
  for (const name of Array.isArray(artist) ? artist : [artist]) add("artist", record(name).name ?? name);
  const values = m.tag_string ?? m.tags;
  for (const value of Array.isArray(values) ? values : str(values).split(/\s+/)) {
    const category = str(record(value).category);
    const name = str(record(value).name ?? value);
    const match = /^(artist|character|copyright|general|meta):(.+)$/.exec(name);
    add(match?.[1] ?? (categories.includes(category) ? category : "general"), match?.[2] ?? name);
  }
  return { tags: [...tags], withheld_categories: [...withheld] };
}

function postId(m: Metadata) {
  const id = m.tweet_id ?? m.post_id ?? m.id ?? m.illust_id;
  return typeof id === "number" ? String(id) : str(id);
}

function parentUrl(m: Metadata, post: string) {
  const id = positive(m.parent_id);
  if (id) {
    const url = new URL(post);
    if (/^\d+$/.test(url.searchParams.get("id") ?? "")) {
      url.searchParams.set("id", String(id));
      return url.href;
    }
    if (/\/(?:posts|post\/show)\/\d+\/?$/.test(url.pathname)) {
      url.pathname = url.pathname.replace(/\d+(?=\/?$)/, String(id));
      return url.href;
    }
  }
  return link(m.parent_url) ?? link(m.parent) ?? link(record(m.parent).url);
}

function entry(m: Metadata, source: string, post: string, file: string, native: boolean): Entry | null {
  const file_url = link(file);
  if (!file_url && !native) return null;
  const sample_url = link(m.large_file_url) ?? link(m.sample_url) ?? link(m.preview_url) ??
    link(m.preview_file_url) ?? link(record(m.image_urls).large) ?? file_url;
  if (!sample_url) return null;
  const ext = (str(m.file_ext) || str(m.extension) ||
    /\.([a-z0-9]+)$/i.exec(new URL(file_url ?? sample_url).pathname)?.[1] || "")
    .toLowerCase().replace(/^\./, "");
  if (!/^(?:jpeg|jpg|webp|png|avif|gif|jxl)$/.test(ext)) return null;
  const { tags, withheld_categories } = tagsFor(m);
  const source_id = postId(m).slice(0, 64);
  const md5 = str(m.md5).toLowerCase();
  const declared_md5 = /^[a-f0-9]{32}$/.test(md5) ? md5 : null;
  const parent = parentUrl(m, post);
  return {
    id: native ? `${source}:${source_id}` : `${source}:${source_id}:${digest(file_url!)}`,
    source,
    source_id,
    post_url: post,
    parent_url: parent === post ? null : parent,
    file_url,
    sample_url,
    can_import: file_url !== null,
    declared_md5,
    md5: declared_md5,
    width: positive(m.image_width ?? m.width),
    height: positive(m.image_height ?? m.height),
    file_ext: ext,
    file_size: positive(m.file_size ?? m.filesize),
    rating: ratings.get(str(m.rating).toLowerCase()) ?? null,
    artist: tags.filter((t) => t.startsWith("artist:")).map((t) => t.slice(7)).join(", ") || null,
    tags,
    withheld_categories,
    source_origin_url: link(m.source ?? m.source_url ?? m.original),
  };
}

function cursorNumber(cursor: unknown, prefix: string, fallback: number) {
  if (cursor == null || cursor === "") return fallback;
  if (typeof cursor === "string" && cursor.startsWith(prefix)) {
    const part = cursor.slice(prefix.length);
    if (/^\d{1,9}$/.test(part) && (positive(part) || (part === "0" && prefix === "gdl:offset:"))) {
      return Number(part);
    }
  }
  throw new HttpError(400, "Некорректный курсор.");
}

export function parseDanbooru(url: URL, sfw: boolean, cursor?: unknown) {
  const source = nativeHosts.get(url.hostname);
  const path = url.pathname.replace(/\/$/, "").replace(/\.json$/, "");
  const single = /^\/posts\/(\d+)$/.exec(path)?.[1];
  const pool = /^\/pools\/(\d+)$/.exec(path)?.[1];
  if (!source || url.port || (!single && !pool && path !== "/posts" && path !== "/favorites")) {
    throw new HttpError(400, "Укажите страницу постов, поста, пула или избранного.");
  }
  const query = url.searchParams;
  const page = cursorNumber(cursor, "danbooru:page:", positive(query.get("page")) ?? 1);
  if (page > 999_999_999) throw new HttpError(400, "Некорректный номер страницы.");
  let tags = query.get("tags")?.trim() || "";
  let userId = null;
  if (path === "/favorites" && !/(^|\s)ordfav:\S+/i.test(tags)) {
    const fav = query.get("ordfav");
    if (fav) tags = `ordfav:${fav} ${tags}`.trim();
    else if (!(userId = positive(query.get("user_id")))) {
      throw new HttpError(400, "Укажите пользователя избранного.");
    }
  }
  if (sfw) tags = [...tags.split(/\s+/).filter((t) => t && !/^-?rating:/i.test(t)), "rating:g"].join(" ");
  return { source, single, pool, userId, tags, page, origin: "https://" + url.hostname };
}

async function credentials() {
  for (const path of DANBOORU_CONFIGS) {
    try {
      const { login, api_key } = JSON.parse(await Deno.readTextFile(path));
      if (str(login) && str(api_key)) return "Basic " + btoa(str(login) + ":" + str(api_key));
    } catch { /* Optional, use anonymous access. */ }
  }
}

interface Scan {
  url: URL;
  limit: number;
  pages: number;
  cursor: unknown;
  sfw: boolean;
}
interface Page {
  source: string;
  items: Entry[];
  next_cursor: string | null;
}

async function danbooru(scan: Scan, network: Network, signal: AbortSignal): Promise<Page> {
  const { url, limit, pages, sfw } = scan;
  const { source, single, pool, origin, tags, page, userId } = parseDanbooru(url, sfw, scan.cursor);
  const auth = source === "aibooru" ? undefined : await credentials();
  async function get(path: string) {
    const headers = new Headers();
    if (auth) headers.set("Authorization", auth);
    const { bytes } = await external(
      network,
      origin + path,
      AbortSignal.any([signal, AbortSignal.timeout(20_000)]),
      headers,
      SAMPLE_LIMIT,
      false,
    );
    return JSON.parse(new TextDecoder().decode(bytes));
  }
  const items = new Map<string, Entry>();
  const poolIds = pool ? (await get(`/pools/${pool}.json`)).post_ids : null;
  if (pool && !Array.isArray(poolIds)) throw new HttpError(502, "Не удалось прочитать пул.");
  let search = tags;
  if (userId) {
    const name = str((await get(`/users/${userId}.json`)).name);
    if (!name) throw new HttpError(502, "Пользователь не найден.");
    search = `ordfav:${name} ${tags}`.trim();
  }
  let next_cursor: string | null = null;
  for (let i = page; i < page + pages; i++) {
    signal.throwIfAborted();
    const ids = poolIds?.slice((i - 1) * limit, i * limit).filter(positive);
    if (ids && !ids.length) break;
    const params = new URLSearchParams({
      tags: ids ? `id:${ids.join(",")} order:custom${sfw ? " rating:g" : ""}` : search,
      limit: String(limit),
      page: String(ids ? 1 : i),
    });
    const data = single ? [await get(`/posts/${single}.json`)] : await get("/posts.json?" + params);
    if (!Array.isArray(data)) throw new HttpError(502, "Некорректный ответ Danbooru.");
    for (const value of data.slice(0, limit)) {
      const m = record(value);
      if (!positive(m.id) || m.is_deleted || m.is_banned || (sfw && m.rating !== "g")) continue;
      const item = entry(
        m,
        source,
        `${origin}/posts/${m.id}`,
        str(m.file_url),
        true,
      );
      if (item) items.set(item.id, item);
    }
    const more = !single && (poolIds ? i * limit < poolIds.length : data.length >= limit);
    next_cursor = more ? `danbooru:page:${i + 1}` : null;
    if (!more) break;
  }
  return { source, items: [...items.values()], next_cursor };
}

export function parseGalleryDump(dump: unknown, url: URL, sfw: boolean, limit = 500) {
  if (typeof dump === "string") {
    // gallery-dl emits numeric tweet IDs that exceed JavaScript's safe integer range.
    dump = JSON.parse(
      dump,
      (key, value, context?: { source?: string }) =>
        key === "tweet_id" && typeof value === "number" ? context?.source ?? value : value,
    );
  }
  if (!Array.isArray(dump)) throw new HttpError(502, "Некорректный ответ gallery-dl.");
  const items = new Map<string, Entry>();
  const pages = new Map<string, Set<number>>();
  let directory: Metadata = {};
  let count = 0, failed = false;
  for (const row of dump) {
    if (!Array.isArray(row)) continue;
    if (row[0] === -1) failed = true;
    if (row[0] === 2) directory = record(row[1]);
    if (row[0] !== 3 || count >= limit) continue;
    count++;
    const data = record(row[2]);
    const parentId = postId(directory), fileId = postId(data);
    // Compare the full IDs before truncating them for Monbooru. A directory can span posts.
    const samePost = Boolean(fileId && parentId === fileId);
    const m = fileId && parentId && !samePost ? data : {
      ...directory,
      rating: samePost ? directory.rating : undefined,
      ...data,
    };
    const source = (str(m.category) || url.hostname).slice(0, 200);
    const id = postId(m).slice(0, 64);
    let post = link(m.post_url) ?? link(m.webpage_url);
    if (!post && /^\d+$/.test(String(id))) {
      if (source === "pixiv") post = `https://www.pixiv.net/artworks/${id}`;
      if (source === "twitter") post = `https://x.com/i/status/${id}`;
      if (["gelbooru", "rule34", "safebooru"].includes(source)) {
        post = `${url.origin}/index.php?page=post&s=view&id=${id}`;
      }
      if (source === "yandere" || source === "konachan") post = `${url.origin}/post/show/${id}`;
    }
    const item = entry(m, source, post ?? url.href, str(row[1]) || str(m.file_url), false);
    if (!item?.file_url || items.has(item.file_url)) continue;
    // A feed's fallback URL alone is not evidence that unrelated posts form a set.
    const indexed = Number(m.count) > 1 && (m.num != null || m.page != null);
    if (post || indexed) {
      const base = item.post_url;
      const used = pages.get(base) ?? new Set<number>();
      // gallery-dl numbers Twitter photos from 1 and Pixiv pages from 0.
      // Keep the index even when a scan starts partway through an artwork.
      let page = indexed ? positive(m.num ?? m.page) ?? 0 : used.size;
      if (indexed && source === "twitter" && m.num != null && page > 0) page--;
      if (used.has(page)) page = used.size;
      while (used.has(page)) page++;
      used.add(page);
      pages.set(base, used);
      if (page > 0) {
        item.post_url = `${base}#page=${page}`;
        item.parent_url ??= base;
      }
    }
    items.set(item.file_url, item);
  }
  if (failed && !count) throw new HttpError(502, "gallery-dl не удалось получить публикации.");
  return { items: [...items.values()].filter((item) => !sfw || item.rating === "general"), count };
}

function launch(args: string[]) {
  for (const bin of ["gallery-dl", "/opt/homebrew/bin/gallery-dl"]) {
    try {
      return new Deno.Command(bin, { args, stdin: "null", stdout: "piped", stderr: "null" }).spawn();
    } catch (error) {
      if (!(error instanceof Deno.errors.NotFound)) throw error;
    }
  }
  throw new HttpError(503, "Для этой площадки нужен gallery-dl на сервере.");
}

async function galleryDl(scan: Scan, network: Network, parent: AbortSignal): Promise<Page> {
  const offset = cursorNumber(scan.cursor, "gdl:offset:", 0);
  const end = offset + scan.limit * scan.pages;
  const args = [
    "--no-download",
    "--dump-json",
    "--resolve-json",
    "--range",
    `${offset + 1}-${end}`,
    "--proxy",
    network.proxy,
    "-o",
    "extractor.proxy-env=false",
  ];
  if (await Deno.stat(GDL_CONFIG).then((s) => s.isFile, () => false)) args.push("--config", GDL_CONFIG);
  const signal = AbortSignal.any([parent, AbortSignal.timeout(45_000)]);
  signal.throwIfAborted();
  const child = launch([...args, "--", scan.url.href]);
  const kill = () => {
    try {
      child.kill("SIGKILL");
    } catch { /* Already exited. */ }
  };
  signal.addEventListener("abort", kill, { once: true });
  try {
    const bytes = await readBytes(new Response(child.stdout), SAMPLE_LIMIT);
    const status = await child.status;
    signal.throwIfAborted();
    if (!status.success) throw new HttpError(502, "gallery-dl не удалось обработать ссылку.");
    const { items, count } = parseGalleryDump(
      new TextDecoder().decode(bytes),
      scan.url,
      scan.sfw,
      end - offset,
    );
    return {
      source: items[0]?.source ?? scan.url.hostname,
      items,
      next_cursor: count === end - offset ? `gdl:offset:${end}` : null,
    };
  } finally {
    signal.removeEventListener("abort", kill);
    kill();
    await child.status;
  }
}

class Tokens {
  private entries = new Map<string, { item: UrlFeedItem; expires: number; size: number }>();
  private bytes = 0;
  private remove(token: string) {
    const value = this.entries.get(token);
    if (value) {
      this.entries.delete(token);
      this.bytes -= value.size;
    }
    return value;
  }
  put(item: UrlFeedItem) {
    // Estimate retained UTF-16 text plus per-tag overhead, without keeping a second copy.
    const size = JSON.stringify(item).length * 2 + item.tags.length * 32;
    this.remove(item.import_token);
    this.entries.set(item.import_token, { item, size, expires: Date.now() + 7_200_000 });
    this.bytes += size;
    while (this.entries.size > 2000 || this.bytes > TOKEN_BUDGET) {
      this.remove(this.entries.keys().next().value!);
    }
  }
  get(token: string) {
    const value = this.remove(token);
    if (!value || value.expires <= Date.now()) {
      throw new HttpError(404, "Ссылка устарела. Повторите сканирование.");
    }
    this.entries.set(token, value);
    this.bytes += value.size;
    return value.item;
  }
}

interface Options {
  getMonbooru: () => Monbooru;
  sfw: Pick<SfwState, "enabled" | "version">;
  worker: Pick<Inference, "info" | "predictImport">;
  scorerUrl?: string;
  scorerTokenFile?: string;
  network?: typeof publicNetwork;
}
type Input = { md5: string } | { file: string; no_cache: true };
type Score = ReturnType<typeof parseScorerItem>;
type Warning = { type: "warning"; message: string };
interface Scorer {
  policy: Policy;
  has_rank: boolean;
  predict: (inputs: Input[], signal: AbortSignal) => Promise<Score[] | Warning>;
}

async function scorer(options: Options, signal: AbortSignal): Promise<Scorer> {
  const { scorerUrl, scorerTokenFile, worker } = options;
  if (scorerUrl) {
    const headers = new Headers({ "Content-Type": "application/json" });
    if (scorerTokenFile) {
      headers.set("Authorization", "Bearer " + (await Deno.readTextFile(scorerTokenFile)).trim());
    }
    const send = async (rows?: Input[]) => {
      const result = await fetch(scorerUrl + (rows ? "/score-batch" : "/health"), {
        method: rows ? "POST" : "GET",
        headers,
        redirect: "error",
        body: rows && JSON.stringify(rows),
        signal: AbortSignal.any([signal, AbortSignal.timeout(rows ? 30_000 : 3_000)]),
      });
      if (!result.ok && !(rows && [429, 503, 504].includes(result.status))) {
        await result.body?.cancel();
        throw new HttpError(502, `Скорер вернул HTTP ${result.status}.`);
      }
      return result;
    };
    const health = await (await send()).json();
    const mode = health.import_score_mode;
    if (!["regression", "classification"].includes(mode) || !Number.isFinite(health.import_threshold)) {
      throw new HttpError(503, "Модель импорта не загружена.");
    }
    return {
      policy: { threshold: health.import_threshold, band: health.import_band ?? null, score_mode: mode },
      has_rank: health.has_rank === true,
      async predict(rows) {
        const response = await send(rows);
        if (!response.ok) {
          await response.body?.cancel();
          signal.throwIfAborted();
          return {
            type: "warning",
            message: `Скорер временно недоступен (HTTP ${response.status}). Часть изображений без оценки.`,
          };
        }
        const { results, revision } = await response.json();
        if (revision !== health.revision || !Array.isArray(results) || results.length !== rows.length) {
          throw new HttpError(502, "Скорер сменил модель или вернул неполный ответ.");
        }
        return rows.map((row, i) => {
          const result = results[i];
          if (
            !result || (result.revision && result.revision !== revision) ||
            ("md5" in row && result.md5 && result.md5 !== row.md5) ||
            ("file" in row && result.file && result.file !== row.file)
          ) return null;
          return parseScorerItem(result, mode);
        });
      },
    };
  }
  const model = (await worker.info()).import;
  if (!model) throw new HttpError(503, "Модель импорта не загружена.");
  const mode = model.import_mode ?? "classification";
  return {
    policy: {
      threshold: model.threshold ?? (mode === "regression" ? 0 : 0.5),
      band: model.uncertainty,
      score_mode: mode,
    },
    has_rank: model.has_rank === true,
    async predict(rows, signal) {
      const inputs = await Promise.all(rows.map(async (row) => {
        if ("md5" in row) return row;
        const bytes = await Deno.readFile(row.file, { signal });
        return { md5: digest(bytes), data: base64(bytes), no_cache: row.no_cache };
      }));
      const result = await worker.predictImport(inputs, model.revision, { signal });
      return inputs.map(({ md5 }) =>
        parseScorerItem({
          revision: model.revision,
          import_score: result.values[md5],
          import_std: result.std?.[md5],
          rank: result.rank?.[md5],
          rank_std: result.rank_std?.[md5],
        }, mode)
      );
    },
  };
}

function client(options: Options, galleries: Gallery[]) {
  const base = options.getMonbooru();
  return new Monbooru(base.config, galleries, base.forward, () => options.sfw.enabled());
}

interface Match {
  gallery: Gallery;
  row: ImageRow;
}

function priorDecision(matches: { gallery: Gallery; row: unknown }[]): UrlFeedItem["already_decided"] {
  const rejects = matches.filter(({ row }) => hasTag(row, "meta:no_import"));
  if (rejects.length) {
    // A streaming reject is only complete after the inbox PATCH.
    return rejects.some(({ gallery, row }) => gallery === "default" || record(row).is_inbox !== true)
      ? "no_import"
      : null;
  }
  return matches.some(({ gallery, row }) => hasTag(row, "meta:import") || gallery === "default")
    ? "import"
    : null;
}

async function existing(options: Options, items: Entry[], signal: AbortSignal) {
  const hashes = [...new Set(items.flatMap((item) => item.md5 ? [item.md5] : []))];
  const found = new Map<string, Match[]>();
  const deadline = AbortSignal.any([signal, AbortSignal.timeout(3_000)]);
  await Promise.all((["default", "streaming"] as const).map(async (gallery) => {
    const db = client(options, [gallery]);
    try {
      for (let i = 0; i < hashes.length; i += 40) {
        for (const row of await db.matches(hashes.slice(i, i + 40), "md5", "", deadline)) {
          const key = row.md5!.toLowerCase();
          const matches = found.get(key) ?? [];
          matches.push({ gallery, row });
          found.set(key, matches);
        }
      }
    } catch {
      signal.throwIfAborted();
    }
  }));
  return found;
}

function buildItem(
  entry: Entry,
  source_index: number,
  policy: Policy,
  matches: Match[] = [],
): UrlFeedItem {
  const import_token = crypto.randomUUID();
  const duplicate = matches.find(({ gallery }) => gallery === "default") ?? matches[0];
  return {
    ...entry,
    source_index,
    ...policy,
    import_token,
    preview_url: "/api/url-feed/preview?token=" + import_token,
    already_in_gallery: duplicate?.gallery ?? null,
    already_decided: priorDecision(matches),
    existing_image_id: duplicate ? Number(duplicate.row.id) : null,
    import_score: null,
    import_std: null,
    rank: null,
    rank_std: null,
    recommendation: null,
    score_source: null,
  };
}

function applyScore(item: UrlFeedItem, score: Score, source: "sample" | "cache") {
  if (score?.import_score == null) return;
  const value = score.import_score;
  item.import_score = value;
  item.import_std = score.import_std ?? null;
  item.rank = score.rank;
  item.rank_std = score.rank_std ?? null;
  item.score_source = source;
  item.recommendation = item.band && value >= item.band[0] && value <= item.band[1]
    ? "uncertain"
    : value >= item.threshold
    ? "recommended"
    : "rejected";
}

async function samples(batch: UrlFeedItem[], model: Scorer, network: Network, signal: AbortSignal) {
  const dir = await Deno.makeTempDir({ dir: "/tmp", prefix: "monlearner-url-feed-" });
  try {
    const files = await Promise.all(batch.map(async (item, index) => {
      try {
        using _slot = await previews.acquire(signal);
        const { bytes } = await download(network, item, signal);
        const file = join(dir, String(index) + "." + item.file_ext);
        await Deno.writeFile(file, bytes, { signal });
        return { item, file };
      } catch {
        // A missing sample must not prevent preview/import of other entries.
        return null;
      }
    }));
    signal.throwIfAborted();
    const ready = files.filter((row) => row !== null);
    if (!ready.length) return;
    // Never associate a resized file with the digest of the original.
    const scores = await model.predict(ready.map(({ file }) => ({ file, no_cache: true })), signal);
    if (!Array.isArray(scores)) return scores;
    ready.forEach(({ item }, i) => applyScore(item, scores[i], "sample"));
  } finally {
    await Deno.remove(dir, { recursive: true });
  }
}

function message(error: unknown) {
  if (error instanceof HttpError) return error.message;
  if (error instanceof DOMException && error.name === "TimeoutError") return "Время ожидания ответа истекло.";
  return "Не удалось получить данные источника или скорера.";
}

async function* frames(scan: Scan, options: Options, tokens: Tokens, signal: AbortSignal) {
  try {
    signal.throwIfAborted();
    using network = await (options.network ?? publicNetwork)();
    const page = await (nativeHosts.has(scan.url.hostname) ? danbooru : galleryDl)(scan, network, signal);
    signal.throwIfAborted();
    const [model, found] = await Promise.all([
      scorer(options, signal),
      existing(options, page.items, signal),
    ]);
    signal.throwIfAborted();
    const items = page.items.map((row, index) =>
      buildItem(row, index, model.policy, found.get(row.md5 ?? ""))
    );
    const pagination = { next_cursor: page.next_cursor, has_more: page.next_cursor !== null };
    const total = items.length, duplicates = items.filter((i) => i.already_in_gallery).length;
    let scored = 0, cached = 0;
    yield {
      type: "meta",
      ...model.policy,
      has_rank: model.has_rank,
      source: page.source,
      normalized_url: scan.url.href,
      total_found: total,
      duplicates,
      ...pagination,
    };
    signal.throwIfAborted();
    const lookups = items.filter((i) => i.md5);
    let lookupFailed = false;
    if (lookups.length) {
      // At most five pages of 100, within the 512-item cache budget.
      const hits = await model.predict(lookups.map((item) => ({ md5: item.md5! })), signal);
      signal.throwIfAborted();
      if (!Array.isArray(hits)) {
        lookupFailed = true;
        yield hits;
      }
      for (const [i, item] of lookups.entries()) {
        signal.throwIfAborted();
        if (Array.isArray(hits)) {
          applyScore(item, hits[i], "cache");
          if (!item.score_source) continue;
          cached++;
          scored++;
        }
        tokens.put(item);
        yield { type: "item", item };
      }
      signal.throwIfAborted();
      if (cached) yield { type: "progress", scored, cached, duplicates, total };
    }
    // A busy scorer is not a cache miss. Don't retry the whole lookup batch as files.
    const missing = items.filter((item) => !item.score_source && !(lookupFailed && item.md5));
    for (let i = 0; i < missing.length; i += 4) {
      signal.throwIfAborted();
      const batch = missing.slice(i, i + 4);
      const warning = await samples(batch, model, network, signal);
      signal.throwIfAborted();
      if (warning) yield warning;
      for (const item of batch) {
        signal.throwIfAborted();
        if (item.score_source) scored++;
        tokens.put(item);
        yield { type: "item", item };
      }
      signal.throwIfAborted();
      yield { type: "progress", scored, cached, duplicates, total };
    }
    signal.throwIfAborted();
    yield { type: "done", scored, cached, total, duplicates, ...pagination };
  } catch (error) {
    if (!signal.aborted) yield { type: "error", error: message(error) };
  }
}

function allowed(item: Entry, options: Options) {
  if (options.sfw.enabled() && item.rating !== "general") throw new HttpError(403, "Скрыто режимом SFW.");
}

function importTarget(decision: unknown, gallery: unknown = "default"): ImportTarget {
  if (decision === "accept") {
    return {
      decision,
      gallery: "default",
      required: ["meta:import", "meta:manual_search"],
      opposite: "meta:no_import",
    };
  }
  if (decision === "reject") {
    return {
      decision,
      gallery: "streaming",
      required: ["meta:no_import", "meta:manual_search"],
      opposite: "meta:import",
    };
  }
  if (decision !== undefined) throw new HttpError(400, "Некорректное решение.");
  if (gallery !== "default" && gallery !== "streaming") throw new HttpError(400, "Некорректная галерея.");
  return {
    gallery,
    required: [gallery === "default" ? "meta:import" : "meta:streaming", "meta:manual_search"],
  };
}

function savedImage(result: unknown) {
  return record(record(result).image ?? result);
}

function hasTag(result: unknown, required: string) {
  const tags = Array.isArray(result) ? result : savedImage(result).tags;
  return Array.isArray(tags) &&
    tags.some((tag) => tag === required || `${record(tag).category}:${record(tag).name}` === required);
}

function confirmsTag(result: unknown, required: string) {
  const rejected = record(result).rejected_tags ?? savedImage(result).rejected_tags;
  return !(Array.isArray(rejected) && rejected.includes(required)) && hasTag(result, required);
}

function provenance(item: Entry) {
  return {
    source: item.source,
    post_id: item.source_id,
    url: item.post_url.slice(0, 2048),
    parent_url: item.parent_url?.slice(0, 2048),
    original: item.source_origin_url?.slice(0, 2048),
    source_md5: item.declared_md5,
    post_width: item.width,
    post_height: item.height,
    post_ext: item.file_ext,
    post_size: item.file_size,
  };
}

async function enrich(db: Monbooru, gallery: Gallery, id: number, item: Entry, signal: AbortSignal) {
  if (!item.post_url && !item.parent_url) return;
  try {
    const response = await db.open(`images/${id}/enrich`, gallery, {}, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        ...provenance(item),
        // MergeSource skips source tag reconciliation for an empty list.
        tags: [],
        withheld_categories: ["artist", "character", "copyright", "general", "meta", "rating"],
      }),
      signal,
    });
    await response.body?.cancel();
  } catch (error) {
    signal.throwIfAborted();
    // Older Monbooru versions may not support metadata-only updates.
    if (!(error instanceof HttpError && [404, 405, 501].includes(error.status))) throw error;
  }
}

async function upload(
  item: UrlFeedItem,
  target: ImportTarget,
  options: Options,
  network: Network,
  signal: AbortSignal,
) {
  const { gallery, required, opposite, decision } = target;
  const db = client(options, [gallery]);
  async function closeInbox(id: number) {
    // PATCH is idempotent. Retry once if the first response fails to confirm the flag.
    for (let attempt = 0; attempt < 2; attempt++) {
      allowed(item, options);
      try {
        const response = await db.open(`images/${id}`, "streaming", {}, {
          method: "PATCH",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ is_inbox: false }),
          signal,
        });
        const saved = savedImage(await response.json());
        if (saved.is_inbox === false) return saved;
      } catch (error) {
        signal.throwIfAborted();
        if (error instanceof HttpError && error.status < 500) throw error;
      }
    }
    throw new HttpError(502, "Monbooru не подтвердил удаление из входящих.");
  }

  async function changeTags(gallery: Gallery, id: number, method: "POST" | "DELETE", tags: string[]) {
    allowed(item, options);
    const response = await db.open(`images/${id}/tags`, gallery, {}, {
      method,
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tags, via: ORIGIN }),
      signal,
    });
    return await response.json();
  }

  function verifyRequired(result: unknown, required: string[]) {
    for (const tag of required) {
      if (!confirmsTag(result, tag)) {
        throw new HttpError(502, `Monbooru не подтвердил добавление тега ${tag}.`);
      }
    }
  }

  async function reconcile(result: unknown, gallery: Gallery, required: string[]) {
    const image = savedImage(result);
    const image_id = positive(image.id);
    if (!image_id) throw new HttpError(502, "Monbooru не подтвердил ID изображения.");
    allowed(item, options);
    // A swipe settles the streaming inbox even when the target is default.
    if (decision && gallery === "streaming" && image.is_inbox !== false) {
      const saved = await closeInbox(image_id);
      if (Array.isArray(saved.tags)) result = saved;
    }
    const missing = required.filter((tag) => !confirmsTag(result, tag));
    if (missing.length) {
      result = await changeTags(gallery, image_id, "POST", missing);
      // Keep the old label if Monbooru refused its replacement.
      verifyRequired(result, required);
    }
    if (opposite && hasTag(result, opposite)) {
      result = await changeTags(gallery, image_id, "DELETE", [opposite]);
      if (hasTag(result, opposite)) {
        throw new HttpError(502, `Monbooru не подтвердил удаление тега ${opposite}.`);
      }
      verifyRequired(result, required);
    }
    return { image_id, result };
  }

  async function confirm(saved: unknown, status: "existing" | "duplicate" | "imported", md5: string) {
    const { image_id, result } = await reconcile(saved, gallery, required);
    if (decision) {
      allowed(item, options);
      const other = gallery === "default" ? "streaming" : "default";
      // matches() takes a search expression as its third argument. Scope the client instead.
      const copies = await client(options, [other]).matches([md5], "md5", "", signal);
      for (const copy of copies) {
        await reconcile(copy, other, decision === "accept" ? ["meta:import"] : required);
      }
    }
    if (status === "existing") {
      allowed(item, options);
      await enrich(db, gallery, image_id, item, signal);
    }
    item.md5 = md5;
    item.already_in_gallery = gallery;
    item.already_decided = decision === "reject" ? "no_import" : priorDecision([{ gallery, row: result }]);
    item.existing_image_id = image_id;
    return { image_id, status: status === "existing" ? "duplicate" : status, md5 };
  }
  allowed(item, options);
  if (item.md5) {
    const [existing] = await db.matches([item.md5], "md5", "", signal);
    allowed(item, options);
    if (existing) return confirm(existing, "existing", item.md5);
  }
  // Keep the slot until the multipart upload releases the original bytes.
  using _slot = await originals.acquire(signal);
  allowed(item, options);
  const { bytes, mime } = await download(network, item, signal, true);
  allowed(item, options);
  if (item.file_size && bytes.byteLength !== item.file_size) {
    throw new HttpError(409, "Размер оригинала не совпадает с данными источника.");
  }
  const md5 = digest(bytes);
  if (item.md5 && item.md5 !== md5) {
    throw new HttpError(409, "MD5 оригинала не совпадает с данными источника.");
  }
  if (!item.md5) {
    const [existing] = await db.matches([md5], "md5", "", signal);
    allowed(item, options);
    if (existing) return confirm(existing, "existing", md5);
  }
  const body = new FormData();
  const tags = item.tags.filter((tag) => tag !== opposite);
  if (item.rating) tags.push("rating:" + item.rating);
  const fields = {
    gallery,
    ...provenance(item),
    via: ORIGIN,
    origin: ORIGIN,
    // Monbooru multipart calls the source claim "md5", unlike JSON enrichment.
    md5: item.declared_md5,
    tags: JSON.stringify(tags),
    withheld_categories: item.withheld_categories.length ? JSON.stringify(item.withheld_categories) : null,
    client_tags: JSON.stringify(required),
  };
  for (const [key, value] of Object.entries(fields)) if (value != null) body.set(key, String(value));
  body.set("file", new Blob([bytes], { type: mime }), md5 + "." + item.file_ext);
  signal.throwIfAborted();
  const response = await db.open("images", gallery, {}, { method: "POST", body, signal });
  const result = await response.json();
  return confirm(result, response.status === 200 ? "duplicate" : "imported", md5);
}

function clamp(value: unknown, fallback: number, max: number) {
  return typeof value === "number" && Number.isFinite(value)
    ? Math.min(max, Math.max(1, Math.trunc(value)))
    : fallback;
}

export function registerUrlFeed(router: Router, options: Options) {
  const tokens = new Tokens();
  router.post("/api/url-feed/scan", async ({ request }) => {
    const body = await readJson(request);
    const { sfw, checkSfw } = captureSfw(() => options.sfw.enabled(), () => options.sfw.version());
    const url = validateFeedUrl(body.url);
    const rawLimit = url.searchParams.get("limit") ?? "";
    const limit = nativeHosts.has(url.hostname) && /^\d+$/.test(rawLimit) ? positive(rawLimit) : null;
    const scan = {
      url,
      limit: clamp(body.limit, limit && limit <= 100 ? limit : 40, 100),
      pages: clamp(body.pages, 1, 5),
      cursor: body.cursor,
      sfw: sfw || Boolean(body.sfw),
    };
    return guardedNdjson((signal) => frames(scan, options, tokens, signal), request.signal, checkSfw);
  });
  router.get("/api/url-feed/preview", async ({ request, url }) => {
    const item = tokens.get(url.searchParams.get("token") ?? "");
    allowed(item, options);
    using _slot = await previews.acquire(request.signal);
    allowed(item, options);
    using network = await (options.network ?? publicNetwork)();
    const { bytes, mime } = await download(network, item, request.signal);
    allowed(item, options);
    return new Response(bytes, {
      headers: { "Content-Type": mime, "Cache-Control": "no-store" },
    });
  });
  router.post("/api/url-feed/import", async ({ request }) => {
    const body = await readJson(request);
    const ids = body.tokens;
    const target = importTarget(body.decision, body.gallery);
    const { gallery, decision } = target;
    if (
      !Array.isArray(ids) || !ids.length || ids.length > 50 ||
      ids.some((id) => typeof id !== "string" || !id || id.length > 128)
    ) {
      throw new HttpError(400, "Укажите от 1 до 50 токенов импорта.");
    }
    using network = await (options.network ?? publicNetwork)();
    const results = new Array(ids.length);
    const tasks = new Map<string, { token: string; task: ReturnType<typeof upload> }>();
    let next = 0;
    const run = async () => {
      while (next < ids.length) {
        request.signal.throwIfAborted();
        const index = next++, token = ids[index];
        try {
          const item = tokens.get(token);
          allowed(item, options);
          if (!item.can_import) throw new HttpError(409, NO_ORIGINAL);
          const key = item.declared_md5 ?? token;
          const previous = tasks.get(key);
          const task = previous?.task ?? upload(item, target, options, network, request.signal);
          if (!previous) tasks.set(key, { token, task });
          const result = await task;
          allowed(item, options);
          if (previous) {
            // Different posts can share bytes while naming different parents.
            if (previous.token !== token) {
              await enrich(client(options, [gallery]), gallery, result.image_id, item, request.signal);
            }
            item.already_in_gallery = gallery;
            item.existing_image_id = result.image_id;
          }
          results[index] = {
            token,
            decision,
            gallery,
            ...result,
            status: previous ? "duplicate" : result.status,
          };
        } catch (error) {
          request.signal.throwIfAborted();
          results[index] = { token, status: "error", decision, error: message(error) };
        }
      }
    };
    await Promise.all([run(), run()]);
    return json({ results });
  });
}
