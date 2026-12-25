import { HttpError, identity, object, readJson, type Router } from "./http.ts";
import type { ImportReviews } from "./storage.ts";

const events = new Set([
  "visit_started",
  "visit_finished",
  "feed_changed",
  "feed_exhausted",
  "feed_error",
  "card_shown",
  "card_skipped",
  "card_stale",
  "card_error",
  "card_retry",
  "recommendation_shown",
  "source_opened",
  "decision_selected",
  "decision_confirmed",
  "decision_cancelled",
  "decision_submission_failed",
  "decision_retry_requested",
]);
const ratings = ["general", "sensitive", "questionable", "explicit", "unrated", "all"];
const recommendations = ["recommended", "uncertain", "rejected"];
const actions = ["reject", "import", "reject_train", "import_train", "delete"];
const reasons = ["open", "restored", "leave", "filter", "reload", "preview", "tags", "preview_and_tags"];

function option(value: unknown, values: string[]) {
  if (value === undefined) return undefined;
  if (typeof value !== "string" || !values.includes(value)) {
    throw new HttpError(400, "Некорректное событие разметки.");
  }
  return value;
}

export function reviewVisitId(value: unknown): string | null {
  if (value === undefined) return null;
  if (typeof value !== "string" || !/^[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12}$/.test(value)) {
    throw new HttpError(400, "Некорректный ID захода.");
  }
  return value;
}

export function reviewRecommendation(value: unknown) {
  return option(value, recommendations);
}

export function registerReviewActivity(router: Router, reviews: ImportReviews) {
  router.post("/api/import-review/activity", async ({ request }) => {
    const body = await readJson(request);
    const visitId = reviewVisitId(body.visit_id);
    const { event, sequence, client_at: clientAt } = body;
    if (
      !visitId || typeof event !== "string" || !events.has(event) ||
      typeof sequence !== "number" || !Number.isSafeInteger(sequence) || sequence < 1 ||
      typeof clientAt !== "string" || clientAt.length !== 24 || !Number.isFinite(Date.parse(clientAt))
    ) {
      throw new HttpError(400, "Некорректное событие разметки.");
    }
    const details = object(body.details);
    const image = details.image_id === undefined ? undefined : identity(details.image_id, details.md5);
    reviews.recordReviewEvent(visitId, event, {
      ...image,
      gallery: image ? option(details.gallery, ["default", "streaming"]) ?? "streaming" : undefined,
      rating: option(details.rating, ratings),
      recommendation_filter: option(details.recommendation_filter, [...recommendations, "all"]),
      recommendation: reviewRecommendation(details.recommendation),
      action: option(details.action, actions),
      reason: option(details.reason, reasons),
      operation_id: reviewVisitId(details.operation_id) ?? undefined,
    }, { sequence, at: clientAt });
    return new Response(null, { status: 204 });
  });
}
