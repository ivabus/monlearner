import type { Image } from "./services.ts";

export const day = 24 * 60 * 60 * 1000;
let envRetention: string | undefined;
try {
  envRetention = Deno.env.get("STREAMING_TTL_DAYS");
} catch {
  // Optional when running under restricted --allow-env (e.g. unit tests).
}
const overrideRetentionDays = envRetention !== undefined
  ? Number(envRetention)
  : undefined;
if (
  overrideRetentionDays !== undefined &&
  (!Number.isSafeInteger(overrideRetentionDays) || overrideRetentionDays <= 0)
) {
  throw new Error("STREAMING_TTL_DAYS должен быть целым положительным числом");
}
const rejectedRetention = (overrideRetentionDays ?? 2) * day;
const recommendedRetention = (overrideRetentionDays ?? 5) * day;
const protectedMetaTags = new Set([
  "train",
  "import",
  "no_import",
  "train_import",
  "validation",
]);
const clock = new Intl.DateTimeFormat("ru-RU", {
  timeZone: "Europe/Moscow",
  day: "numeric",
  month: "short",
  hour: "2-digit",
  minute: "2-digit",
});

export type ExpiryRecommendation =
  | "recommended"
  | "uncertain"
  | "rejected"
  | "unavailable";

export function expiryTime(
  image: Image,
  recommendation: ExpiryRecommendation = "unavailable",
): number | undefined {
  if (
    image.tags.some(({ category, name }) =>
      category === "meta" && protectedMetaTags.has(name)
    )
  ) return;
  if (recommendation === "unavailable") return;
  const ingested = Date.parse(image.ingested_at ?? "");
  if (!Number.isFinite(ingested)) return;
  const ttl = recommendation === "rejected"
    ? rejectedRetention
    : recommendedRetention;
  return ingested + ttl;
}

export function expiryLabel(time: number, now = Date.now()): string {
  return time <= now
    ? "Под удаление при ближайшей очистке"
    : `Под удаление с ${clock.format(time)} МСК`;
}

export function expiryBreakdown(deadlines: number[], now: number): string[] {
  const counts = [0, 0, 0, 0];
  for (const deadline of deadlines) {
    const elapsed = deadline - now;
    counts[
      elapsed <= 0 ? 0 : elapsed <= day ? 1 : elapsed <= 2 * day ? 2 : 3
    ]++;
  }
  return [
    "На ближайшей очистке",
    "В течение 24 ч",
    "Через 24–48 ч",
    "Позже 48 ч",
  ]
    .map((label, index) => {
      const percent = deadlines.length
        ? Math.round(counts[index] / deadlines.length * 100)
        : 0;
      return `${label} · ${counts[index]} (${percent}%)`;
    });
}
