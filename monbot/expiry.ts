import { type Image, savedRecommendationStatus } from "./services.ts";

export const day = 24 * 60 * 60 * 1000;
const retention = {
  rejected: 2 * day,
  recommended: 5 * day,
  uncertain: 5 * day,
};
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

export function expiryTime(image: Image): number | undefined {
  if (
    image.tags.some(({ category, name }) =>
      category === "meta" && protectedMetaTags.has(name)
    )
  ) return;
  const recommendation = savedRecommendationStatus(image);
  if (recommendation === "unavailable") return;
  const ingested = Date.parse(image.ingested_at ?? "");
  if (!Number.isFinite(ingested)) return;
  return ingested + retention[recommendation];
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
