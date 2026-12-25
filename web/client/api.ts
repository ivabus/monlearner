import type { Point, RatingCount } from "./contracts.js";

export class HttpError extends Error {
  constructor(message: string, readonly status: number, readonly code?: string) {
    super(message);
  }
}

export async function request(path: string, options?: RequestInit): Promise<Response> {
  const response = await fetch(path, options);
  if (!response.ok) {
    const data: { error?: string; code?: string | null } | null = await response.json().catch(() => null);
    throw new HttpError(data?.error || `Сервер вернул HTTP ${response.status}.`, response.status, data?.code ?? undefined);
  }
  return response;
}

export async function json<Result = unknown>(path: string, body?: object): Promise<Result> {
  const response = await request(path, body === undefined ? undefined : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return response.json();
}

export async function readJsonLines<Result>(response: Response, signal: AbortSignal, apply: (row: Result) => void) {
  if (!response.body) throw new Error("Сервер не передал данные.");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  try {
    while (!signal.aborted) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += value;
      const lines = buffer.split("\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) if (line && !signal.aborted) apply(JSON.parse(line) as Result);
    }
    if (buffer.trim() && !signal.aborted) apply(JSON.parse(buffer) as Result);
  } finally {
    await reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export function writeRating(id: string, md5: string, point: Point, phash?: string | null) {
  return json<RatingCount>("/api/rating", { image_id: id, md5, phash, ...point });
}
