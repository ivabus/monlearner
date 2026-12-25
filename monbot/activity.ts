import type { Decision } from "./services.ts";

type Action = Decision | "skip";
export type Outcome =
  | "applied"
  | "skipped"
  | "stale"
  | "unavailable"
  | "failed";
export const idleAfter = 15 * 60_000;

const logPath = "monbot-activity.jsonl";

export class Visit {
  readonly id = crypto.randomUUID();
  readonly startedAt = Date.now();
  lastAt = this.startedAt;
  private readonly shown = new Set<number>();
  private readonly skipped = new Set<number>();
  private readonly applied = new Map<number, Decision>();
  private errors = 0;

  constructor(
    private readonly userId: number,
    filters: object,
    reason: string,
  ) {
    this.event("visit_started", { filters, reason });
  }

  event(event: string, details: object = {}) {
    this.lastAt = Date.now();
    try {
      Deno.writeTextFileSync(
        logPath,
        JSON.stringify({
          at: new Date(this.lastAt).toISOString(),
          source: "telegram",
          visit_id: this.id,
          user_id: this.userId,
          event,
          ...details,
        }) + "\n",
        { append: true, mode: 0o600 },
      );
    } catch (error) {
      console.error("Не удалось записать событие Monbot", error);
    }
  }

  view(imageId: number, details: object) {
    this.shown.add(imageId);
    this.event("card_shown", details);
  }

  decision(imageId: number, action: Action, outcome: Outcome, details: object) {
    if (outcome === "applied" && action !== "skip") {
      this.applied.set(imageId, action);
    }
    if (outcome === "skipped") this.skipped.add(imageId);
    if (outcome === "failed") this.errors++;
    this.event("decision", { ...details, action, outcome });
  }

  finish(reason: string) {
    const actions = [...this.applied.values()];
    const counts = {
      viewed: this.shown.size,
      imported: actions.filter((action) => action.startsWith("import")).length,
      rejected: actions.filter((action) => action.startsWith("reject")).length,
      train: actions.filter((action) => action.endsWith("_train")).length,
      removed: actions.filter((action) => action === "remove").length,
      skipped: this.skipped.size,
      errors: this.errors,
    };
    const durationSeconds = Math.floor((this.lastAt - this.startedAt) / 1000);
    this.event("visit_finished", {
      reason,
      duration_seconds: durationSeconds,
      counts,
    });
    const duration = durationSeconds < 60
      ? `${durationSeconds} с`
      : `${Math.floor(durationSeconds / 60)} мин`;
    const lines = [
      `<b>Заход · ${duration}</b>`,
      `Просмотрено ${counts.viewed} · Импорт ${counts.imported} · Отклонено ${counts.rejected}`,
      [
        `Пропущено ${counts.skipped}`,
        counts.train && `+ train ${counts.train}`,
        counts.removed && `Удалено ${counts.removed}`,
        counts.errors && `Ошибок решений ${counts.errors}`,
      ].filter(Boolean).join(" · "),
    ];
    return lines.join("\n");
  }
}
