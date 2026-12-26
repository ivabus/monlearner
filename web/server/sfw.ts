import { join } from "node:path";
import { HttpError } from "./http.ts";
import { overwrite } from "./storage.ts";

export const SFW_QUERY = "rating:general";

export function isGeneralRating(row: {
  rating?: string | null;
  tags?: { category: string; name: string }[] | null;
}): boolean {
  const general = (name: unknown) => typeof name === "string" && name.trim().toLowerCase() === "general";
  let rated = row.rating != null;
  if (rated && !general(row.rating)) return false;
  if (Array.isArray(row.tags)) {
    for (const tag of row.tags) {
      if (tag?.category !== "rating") continue;
      if (!general(tag.name)) return false;
      rated = true;
    }
  }
  return rated;
}

export function withSfwQuery(query: string, sfw: boolean): string {
  if (!sfw) return query;
  const trimmed = query.trim();
  return trimmed ? `( ${trimmed} ) AND ${SFW_QUERY}` : SFW_QUERY;
}

export function assertSfwAllowed(
  allowed: boolean,
  sfw: boolean,
  message = "Изображение скрыто глобальным режимом SFW.",
): void {
  if (sfw && !allowed) throw new HttpError(403, message);
}

export class SfwState {
  private readonly path: string;
  private readonly bootId = crypto.randomUUID();
  private value = false;
  private revision = 0;

  constructor(directory: string) {
    this.path = join(directory, "sfw.json");
    try {
      const parsed = JSON.parse(Deno.readTextFileSync(this.path));
      // Older files persisted only the flag and timestamp.
      const { sfw, revision = 0 } = parsed;
      if (typeof sfw !== "boolean" || !Number.isSafeInteger(revision) || revision < 0) {
        throw new Error("Некорректное значение sfw или revision.");
      }
      this.value = sfw;
      this.revision = revision;
    } catch (cause) {
      if (cause instanceof Deno.errors.NotFound) return;
      throw new Error(`Не удалось загрузить настройки SFW из ${this.path}.`, { cause });
    }
  }

  enabled(): boolean {
    return this.value;
  }

  version(): number {
    return this.revision;
  }

  epoch(): string {
    return this.bootId;
  }

  set(next: boolean): boolean {
    if (typeof next !== "boolean") {
      throw new HttpError(400, "Поле sfw должно быть логическим значением.");
    }
    const revision = this.revision + 1;
    if (!Number.isSafeInteger(revision)) throw new Error("Исчерпан диапазон версий SFW.");
    overwrite(
      this.path,
      JSON.stringify({ sfw: next, revision, updated_at: new Date().toISOString() }),
    );
    this.value = next;
    this.revision = revision;
    return this.value;
  }
}
