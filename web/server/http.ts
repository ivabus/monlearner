import { createHash } from "node:crypto";
import type { SlaTracker } from "./observability.ts";

export const MAX_BYTES = 64 * 1024 * 1024;
export const IMAGE_QUERY = "mime:jpeg,png,webp,avif,jxl,gif";
export const DEFAULT_GALLERIES = ["default", "streaming"];
export const PHASH = /^[a-f0-9]{16}$/i;
export const IMAGE_MIMES = new Set([
  "image/jpeg",
  "image/png",
  "image/webp",
  "image/avif",
  "image/gif",
]);

export class HttpError extends Error {
  constructor(
    public status: number,
    message: string,
    public code: string | null = null,
  ) {
    super(message);
  }
}

export function digest(data: Uint8Array | string, algorithm = "md5"): string {
  return createHash(algorithm).update(data).digest("hex");
}

export function checksum(value: unknown): string {
  if (typeof value !== "string" || !/^[a-f0-9]{32}$/i.test(value)) {
    throw new HttpError(400, "Некорректный MD5.");
  }
  return value.toLowerCase();
}

export function identity(imageId: unknown, md5: unknown) {
  const id = typeof imageId === "number" && Number.isSafeInteger(imageId) ? String(imageId) : imageId;
  if (
    typeof id !== "string" || !/^\d{1,20}$/.test(id) ||
    (BigInt(id) <= 0n || BigInt(id) >= 2n ** 63n)
  ) {
    throw new HttpError(400, "Некорректный ID изображения.");
  }
  return { image_id: String(BigInt(id)), md5: checksum(md5) };
}

export function key(row: { image_id: string; md5: string }): string {
  return `${row.image_id}:${row.md5}`;
}

export interface Point {
  x: number;
  y: number;
}
export interface Rating extends Point {
  image_id: string;
  md5: string;
  timestamp: string;
  phash?: string;
  name?: string;
}
export interface Change extends Point {
  image_id: string;
  md5: string;
  previous: Point;
}

export function object(input: unknown): Record<string, unknown> {
  if (input === null || typeof input !== "object" || Array.isArray(input)) {
    throw new HttpError(400, "Ожидается объект JSON.");
  }
  return input as Record<string, unknown>;
}

export function point(input: unknown): Point {
  const { x, y } = object(input);
  if (
    typeof x !== "number" || typeof y !== "number" || !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    Math.abs(x) > 10 || Math.abs(y) > 10
  ) throw new HttpError(400, "Допустимы координаты от −10 до +10.");
  return { x, y };
}

export function equalPoint(left: Point | undefined, right: Point): boolean {
  return left?.x === right.x && left.y === right.y;
}

export function parseChanges(input: unknown): Change[] {
  if (!Array.isArray(input) || !input.length) {
    throw new HttpError(400, "Выберите оценки для сохранения.");
  }
  const seen = new Set<string>();
  return input.map((item) => {
    const row = object(item);
    const id = identity(row.image_id, row.md5);
    if (seen.has(key(id))) {
      throw new HttpError(400, "В группе повторяется изображение.");
    }
    seen.add(key(id));
    return { ...id, ...point(row), previous: point(row.previous) };
  });
}

export function boundedText(
  value: unknown,
  size: number,
  label: string,
): string {
  if (typeof value !== "string" || value.length > size) {
    throw new HttpError(400, `${label} — не больше ${size} символов.`);
  }
  return value.trim();
}

export function json(data: unknown, status = 200): Response {
  return Response.json(data, { status });
}

export function requireJson(request: Request) {
  if (
    request.headers.get("content-type")?.split(";", 1)[0].trim()
      .toLowerCase() !== "application/json"
  ) {
    throw new HttpError(415, "Ожидается JSON.");
  }
}

export async function readJson(request: Request, limit = 1024 * 1024) {
  requireJson(request);
  try {
    const text = new TextDecoder("utf-8", { fatal: true }).decode(await readBytes(request, limit));
    return object(JSON.parse(text, (key, value: unknown) => {
      // JSON escapes can introduce lone surrogates even in valid UTF-8.
      if (!key.isWellFormed() || (typeof value === "string" && !value.isWellFormed())) {
        throw new HttpError(400, "Некорректный Unicode в JSON.");
      }
      return value;
    }));
  } catch (error) {
    if (error instanceof HttpError) throw error;
    throw new HttpError(400, "Некорректный JSON.");
  }
}

export async function readBytes(
  message: Request | Response,
  limit = MAX_BYTES,
) {
  if (Number(message.headers.get("content-length")) > limit) {
    await message.body?.cancel();
    throw new HttpError(413, "Файл изображения превышает допустимый размер.");
  }
  if (!message.body) return new Uint8Array();
  const chunks: Uint8Array[] = [];
  let size = 0;
  const reader = message.body.getReader();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > limit) {
        await reader.cancel();
        throw new HttpError(
          413,
          "Файл изображения превышает допустимый размер.",
        );
      }
      chunks.push(value);
    }
  } finally {
    reader.releaseLock();
  }
  const bytes = new Uint8Array(size);
  let offset = 0;
  for (const chunk of chunks) {
    bytes.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return bytes;
}

export function jpeg(
  bytes: Uint8Array<ArrayBuffer>,
  headers: HeadersInit = {},
): Response {
  const resultHeaders = new Headers(headers);
  resultHeaders.set("content-type", "image/jpeg");
  return new Response(bytes, { headers: resultHeaders });
}

export function ndjson(
  frames: AsyncIterable<unknown> | ((signal: AbortSignal) => AsyncIterable<unknown>),
  signal?: AbortSignal,
): Response {
  const abort = new AbortController();
  const combined = signal ? AbortSignal.any([signal, abort.signal]) : abort.signal;
  const iterator = (typeof frames === "function" ? frames(combined) : frames)[Symbol.asyncIterator]();
  const encoder = new TextEncoder();
  return new Response(
    new ReadableStream({
      async pull(controller) {
        try {
          const { done, value } = await iterator.next();
          if (abort.signal.aborted) return;
          if (done) controller.close();
          else controller.enqueue(encoder.encode(JSON.stringify(value) + "\n"));
        } catch (error) {
          if (!abort.signal.aborted) controller.error(error);
        }
      },
      async cancel() {
        abort.abort();
        await iterator.return?.();
      },
    }),
    { headers: { "content-type": "application/x-ndjson" } },
  );
}

export class Router {
  private routes: { method: string; pattern: URLPattern; handler: Handler }[] = [];

  constructor(private readonly tracker?: SlaTracker) {}

  add(method: string, pathname: string, handler: Handler) {
    this.routes.push({
      method,
      pattern: new URLPattern({ pathname }),
      handler,
    });
  }

  get(pathname: string, handler: Handler) {
    this.add("GET", pathname, handler);
  }
  post(pathname: string, handler: Handler) {
    this.add("POST", pathname, handler);
  }

  async respond(
    request: Request,
    hooks?: { before(): void; onError(error: unknown): Response },
  ): Promise<Response> {
    const url = new URL(request.url);
    if (!this.tracker && !hooks) return this.dispatch(request, url);
    const finish = this.tracker?.start(request.method, url.pathname);
    let handlerStarted: number | undefined;
    let response: Response;
    try {
      hooks?.before();
      handlerStarted = performance.now();
      response = await this.dispatch(request, url);
    } catch (error) {
      if (!hooks) {
        const status = request.signal.aborted ? 499 : error instanceof HttpError ? error.status : 500;
        finish?.(status, handlerStarted);
        throw error;
      }
      response = hooks.onError(error);
    }

    // Stop at response headers. Reading or cloning the body would buffer streaming responses.
    const metrics = finish?.(response.status, handlerStarted, response.headers.get("Server-Timing"));
    if (metrics) {
      try {
        response.headers.set("X-Request-Id", metrics.id);
      } catch {
        // Fetch and Response.redirect() return immutable headers.
        response = new Response(response.body, response);
        response.headers.set("X-Request-Id", metrics.id);
      }
      response.headers.append("Server-Timing", metrics.timing);
    }
    return response;
  }

  private async dispatch(request: Request, url: URL): Promise<Response> {
    for (const { method, pattern, handler } of this.routes) {
      if (
        method !== request.method &&
        !(method === "GET" && request.method === "HEAD")
      ) continue;
      const match = pattern.exec(url);
      if (match) {
        const params = Object.fromEntries(
          Object.entries(match.pathname.groups).map((
            [name, value],
          ) => [name, decodeURIComponent(value ?? "")]),
        );
        const response = await handler({ request, url, params });
        if (request.method !== "HEAD") return response;
        await response.body?.cancel();
        return new Response(null, response);
      }
    }
    throw new HttpError(404, "Страница не найдена.");
  }
}

export interface Context {
  request: Request;
  url: URL;
  params: Record<string, string>;
}
type Handler = (context: Context) => Response | Promise<Response>;
