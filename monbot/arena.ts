import type { Api, Context, InputFile } from "grammy";
import type { DeepHealth, SlaStatus } from "./alerts.ts";
import {
  endpoint,
  HttpError,
  PendingDeletes,
  resizePhoto,
  runFfmpeg,
  telegramError,
} from "./services.ts";

const modes = {
  mixed: "Смешанный",
  top: "Топ",
  challenger: "Слепой",
  disputes: "Спорные",
  placement: "Новые",
  same_artist: "Один художник",
  balanced: "Равные",
} as const;
type Mode = keyof typeof modes;
type MatchMode =
  | Mode
  | "random"
  | "smart"
  | "bridge"
  | "cold_spots"
  | "redemption"
  | "explore"
  | "inbox"
  | "variants"
  | "gauntlet";
type Outcome = "left" | "draw" | "right";

interface ArenaItem {
  md5: string;
  image_id: string;
  gallery: string;
  rating: string;
  matches: number;
  elo: number;
  score: number;
  wins: number;
  losses: number;
  draws: number;
  page: string;
  preview_url: string;
  original_url: string;
}
interface Pair {
  pair_id: string;
  mode: MatchMode;
  left: ArenaItem;
  right: ArenaItem;
}
interface State {
  sfw: boolean;
  items_count: number;
  active_matches: number;
  today_matches: number;
  daily_goal: number;
}
interface Vote {
  match_id?: string;
  left_md5: string;
  right_md5: string;
  mode: MatchMode;
  outcome: Outcome;
}
interface Change {
  md5: string;
  delta_elo: number;
  elo_after: number;
  matches: number;
}
interface Changes {
  left: Change;
  right: Change;
  state: State;
}
interface VoteResult extends Changes {
  match: Vote & { match_id: string; undone?: boolean };
  train_import_warning?: string;
}

export class MonLearnerClient {
  constructor(
    private url: string,
    private token: string,
    private fetcher = fetch,
  ) {}

  private async request(path: string, body?: object, signal?: AbortSignal) {
    const timeout = AbortSignal.timeout(20_000);
    const response = await this.fetcher(endpoint(this.url, path), {
      method: body ? "POST" : "GET",
      headers: {
        Authorization: `Bearer ${this.token}`,
        ...(body ? { "Content-Type": "application/json" } : {}),
      },
      body: body && JSON.stringify(body),
      redirect: "error",
      cache: "no-store",
      signal: signal ? AbortSignal.any([signal, timeout]) : timeout,
    });
    if (!response.ok) {
      await response.body?.cancel();
      throw new HttpError(response.status, "MonLearner");
    }
    return response;
  }

  async arenaPair(
    mode: MatchMode,
    count = 2,
    exclude?: string,
    excludeMd5: Iterable<string> = [],
    sfw = false,
  ): Promise<{ pairs: Pair[] }> {
    const params = new URLSearchParams({ mode, count: String(count) });
    if (exclude) params.set("exclude", exclude);
    for (const md5 of excludeMd5) params.append("exclude_md5", md5);
    if (sfw) params.set("rating", "general");
    return await (await this.request(`api/arena/pairs?${params}`)).json();
  }

  async arenaVote(body: Vote): Promise<VoteResult> {
    return await (await this.request("api/arena/vote", body)).json();
  }

  async arenaUndo(
    expected_match_id?: string,
  ): Promise<Changes & { undone_match_id: string }> {
    return await (await this.request("api/arena/undo", { expected_match_id }))
      .json();
  }

  async arenaStatus(): Promise<State> {
    return await (await this.request("api/arena/state")).json();
  }

  private image(path: string) {
    if (!path.startsWith("/api/arena/image?")) {
      throw new Error("Неверный адрес изображения");
    }
    return this.request(path.slice(1));
  }

  async fetchImage(previewPath: string) {
    return new Uint8Array(await (await this.image(previewPath)).arrayBuffer());
  }

  async zoomPhoto(item: ArenaItem) {
    const { body } = await this.image(item.original_url);
    const photo = body && await resizePhoto(body);
    return photo
      ? await photo.bytes()
      : await this.fetchImage(item.preview_url);
  }

  async deepHealth(signal?: AbortSignal): Promise<DeepHealth> {
    return await (await this.request("api/health/deep", undefined, signal))
      .json();
  }

  async slaStatus(): Promise<SlaStatus> {
    return await (await this.request("api/observability/sla")).json();
  }
}

// Decode independently so even mixed formats and sizes yield exactly two fixed-size frames.
export async function composePairCollage(
  left: Uint8Array,
  right: Uint8Array,
  ffmpegPath?: string,
) {
  const size = 800;
  const frame = async (input: Uint8Array) => {
    const data = await runFfmpeg(new Blob([input.slice()]).stream(), [
      "-f",
      "image2pipe",
      "-i",
      "pipe:0",
      "-frames:v",
      "1",
      "-vf",
      `scale=${size}:${size}:force_original_aspect_ratio=decrease:flags=lanczos,pad=${size}:${size}:(ow-iw)/2:(oh-ih)/2`,
      "-pix_fmt",
      "rgb24",
      "-f",
      "rawvideo",
      "pipe:1",
    ], ffmpegPath);
    if (data.length !== size * size * 3) {
      throw new Error("Не удалось прочитать изображение Арены");
    }
    return data;
  };
  const frames = await Promise.all([frame(left), frame(right)]);
  const jpeg = await runFfmpeg(new Blob(frames).stream(), [
    "-f",
    "rawvideo",
    "-pixel_format",
    "rgb24",
    "-video_size",
    `${size}x${size}`,
    "-i",
    "pipe:0",
    "-vf",
    "tile=2x1:padding=6:color=black",
    "-frames:v",
    "1",
    "-c:v",
    "mjpeg",
    "-q:v",
    "3",
    "-f",
    "image2pipe",
    "pipe:1",
  ], ffmpegPath);
  if (!jpeg.length) throw new Error("Не удалось собрать коллаж Арены");
  return jpeg;
}

interface Prepared {
  pair: Pair;
  photo: Uint8Array;
  queued?: Pair;
}
interface Session {
  key: string;
  mode: Mode;
  sfw: boolean;
  messageId?: number;
  displayedPair?: Pair;
  current?: Pair;
  next?: Promise<Prepared | undefined>;
  last?: { matchId: string; pair: Pair; mode: Mode };
  lastVotedPairId?: string;
  failedPreviews: Set<string>;
  zoom: number[];
}

function keyboard(session: Session, selectMode = false) {
  const button = (text: string, action: string) => ({
    text,
    callback_data: `arena:${action}:${session.key}`,
  });
  if (selectMode) {
    const buttons = Object.entries(modes).map(([mode, label]) =>
      button(label, mode)
    );
    buttons.push(button("Назад", "back"));
    const inline_keyboard = [];
    while (buttons.length) inline_keyboard.push(buttons.splice(0, 2));
    return { inline_keyboard };
  }
  const undo = button("↩️ Отмена", "undo");
  const inline_keyboard = session.current
    ? [
      [
        button("⬅️ 1 · Левая", "left"),
        button("🤝 Ничья", "draw"),
        button("2 · Правая ➡️", "right"),
      ],
      [button("⏭ Пропуск", "skip"), undo, button("🔍 По отдельности", "zoom")],
    ]
    : [[button("Обновить", "skip"), undo]];
  inline_keyboard.push([
    button(`🔀 Режим: ${modes[session.mode]}`, "mode"),
    button("📊 Статус", "status"),
  ]);
  return { inline_keyboard };
}

const plurals = new Intl.PluralRules("ru");
function caption(mode: Mode, pair: Pair, state: State, feedback: string) {
  const blind = mode === "challenger" || pair.mode === "challenger";
  const line = ({ image_id, elo, matches }: ArenaItem) => {
    const form = plurals.select(matches);
    const noun = form === "one" ? "бой" : form === "few" ? "боя" : "боёв";
    return blind
      ? `#${image_id}`
      : `#${image_id} · Elo ${Math.round(elo)} (${matches} ${noun})`;
  };
  return [
    `🏟 ${modes[mode]} · Сегодня ${state.today_matches} / ${state.daily_goal}`,
    `1️⃣ ${line(pair.left)}`,
    `2️⃣ ${line(pair.right)}`,
    feedback,
  ].filter(Boolean).join("\n");
}

function voteFeedback(pair: Pair, result: VoteResult) {
  const outcome = result.match.outcome;
  let text = "✓ Ничья";
  if (outcome !== "draw") {
    const delta = Math.round(result[outcome].delta_elo);
    text = `✓ #${pair[outcome].image_id}`;
    if (pair.mode !== "challenger") {
      text += ` ${delta >= 0 ? "+" : ""}${delta} Elo`;
    }
  }
  return [text, result.train_import_warning].filter(Boolean).join("\n");
}

// A queued pair can include one of the just-rated pictures.
function updateRatings(pair: Pair, changes: Changes) {
  for (const item of [pair.left, pair.right]) {
    const change = [changes.left, changes.right].find((c) =>
      c.md5 === item.md5
    );
    if (change) {
      item.elo = change.elo_after;
      item.matches = change.matches;
    }
  }
}

function isGeneral(pair: Pair) {
  return pair.left.rating === "general" && pair.right.rating === "general";
}

export class ArenaSessions {
  private sessions = new Map<number, Session>();
  private deletes: PendingDeletes;
  private sfw = false;

  constructor(
    private client: MonLearnerClient,
    private api: Api,
    private getSfw: (force: boolean) => Promise<boolean>,
    private photoInput: (bytes: Uint8Array) => InputFile | string,
    private compose = composePairCollage,
  ) {
    this.deletes = new PendingDeletes((chatId, messageId) =>
      this.api.deleteMessage(chatId, messageId)
    );
  }

  get size() {
    return this.sessions.size;
  }

  get hasPendingDeletes() {
    return this.deletes.size > 0;
  }

  retryDeletes() {
    return this.deletes.retry();
  }

  private clearZoom(id: number, session: Session) {
    for (const messageId of session.zoom) this.deletes.add(id, messageId);
    session.zoom = [];
  }

  private clearDisplay(id: number, session: Session) {
    if (session.messageId) this.deletes.add(id, session.messageId);
    session.messageId = undefined;
    session.displayedPair = undefined;
    this.clearZoom(id, session);
  }

  async reset() {
    for (const [id, session] of this.sessions) this.clearDisplay(id, session);
    this.sessions.clear();
    await this.retryDeletes();
  }

  private applySfw(id: number, session: Session, enabled: boolean) {
    if (enabled && !session.sfw) {
      session.next = undefined;
      session.failedPreviews = new Set();
    }
    session.sfw = enabled;
    if (enabled && session.displayedPair && !isGeneral(session.displayedPair)) {
      session.current = undefined;
      session.key = crypto.randomUUID();
      this.clearDisplay(id, session);
    }
  }

  async invalidateSfw(enabled: boolean) {
    this.sfw = enabled;
    for (const [id, session] of this.sessions) {
      this.applySfw(id, session, enabled);
    }
    await this.retryDeletes();
  }

  private async preparePhoto(pair: Pair, failedPreviews: Set<string>) {
    const [left, right] = await Promise.allSettled([
      this.client.fetchImage(pair.left.preview_url),
      this.client.fetchImage(pair.right.preview_url),
    ]);
    if (left.status === "rejected") failedPreviews.add(pair.left.md5);
    if (right.status === "rejected") failedPreviews.add(pair.right.md5);
    if (left.status === "rejected" || right.status === "rejected") return;
    try {
      return await this.compose(left.value, right.value);
    } catch {
      failedPreviews.add(pair.left.md5);
      failedPreviews.add(pair.right.md5);
    }
  }

  private async prepare(
    session: Session,
    mode: Mode,
    sfw: boolean,
    queued?: Pair,
    exclude?: string,
  ): Promise<Prepared | undefined> {
    const failedPreviews = session.failedPreviews;
    const eligible = (pair: Pair) =>
      (!sfw || isGeneral(pair)) && !failedPreviews.has(pair.left.md5) &&
      !failedPreviews.has(pair.right.md5);
    const request = async () =>
      (await this.client.arenaPair(mode, 2, exclude, failedPreviews, sfw))
        .pairs;
    const prepareBatch = async (pairs: Pair[]) => {
      for (const [index, pair] of pairs.entries()) {
        if (!eligible(pair)) continue;
        const photo = await this.preparePhoto(pair, failedPreviews);
        if (photo) {
          return { pair, photo, queued: pairs.slice(index + 1).find(eligible) };
        }
      }
    };
    const before = failedPreviews.size;
    const prepared = await prepareBatch(queued ? [queued] : await request());
    if (prepared) {
      // Retire temporary exclusions after a clean fetch, not on an empty prefetch.
      if (!queued && failedPreviews.size === before) failedPreviews.clear();
      return prepared;
    }
    if (queued || failedPreviews.size > before) {
      return await prepareBatch(await request());
    }
  }

  private async refreshSfw(id: number, session: Session, stateSfw = false) {
    let enabled = true;
    try {
      enabled = await this.getSfw(true) || stateSfw;
    } catch {
      // Only general media is safe when the live mode cannot be verified.
    }
    if (this.sessions.get(id) === session) this.applySfw(id, session, enabled);
  }

  async start(ctx: Context) {
    const id = ctx.chat!.id;
    const session: Session = this.sessions.get(id) ??
      {
        key: crypto.randomUUID(),
        mode: "mixed",
        sfw: this.sfw,
        failedPreviews: new Set<string>(),
        zoom: [],
      };
    this.sessions.set(id, session);
    try {
      await this.show(ctx, session, session.mode);
    } finally {
      await this.retryDeletes();
    }
  }

  private async show(
    ctx: Context,
    session: Session,
    mode: Mode,
    feedback = "",
    changes?: Changes,
    restore?: Pair,
  ) {
    const id = ctx.chat!.id;
    const sameMode = !restore && mode === session.mode;
    const exclude = session.lastVotedPairId ??
      (sameMode ? session.current?.pair_id : undefined);
    let sfw = session.sfw || changes?.state.sfw === true;
    const next = sameMode && sfw === session.sfw ? session.next : undefined;
    let [prepared, state] = await Promise.all([
      next?.then((value) =>
        value ?? this.prepare(session, mode, sfw, undefined, exclude)
      ) ?? this.prepare(session, mode, sfw, restore, exclude),
      changes?.state ?? this.client.arenaStatus(),
    ]);
    while (this.sessions.get(id) === session) {
      if (
        await this.showPrepared(
          ctx,
          session,
          mode,
          state,
          sfw,
          feedback,
          prepared,
          changes,
        )
      ) {
        return;
      }
      if (this.sessions.get(id) !== session) return;
      sfw = true;
      prepared = await this.prepare(session, mode, sfw, undefined, exclude);
    }
  }

  private async showPrepared(
    ctx: Context,
    session: Session,
    mode: Mode,
    state: State,
    sfw: boolean,
    feedback: string,
    prepared?: Prepared,
    changes?: Changes,
  ) {
    const id = ctx.chat!.id;
    await this.refreshSfw(id, session, state.sfw);
    if (this.sessions.get(id) !== session) return true;
    if (session.sfw && !sfw) return false;
    if (!prepared) {
      session.failedPreviews.clear();
      if (!session.current && session.messageId) {
        await this.api.editMessageCaption(id, session.messageId, {
          caption: [feedback, "Пары закончились. Выберите другой режим."]
            .filter(Boolean).join("\n"),
          reply_markup: keyboard(session),
        });
      } else {
        await ctx.reply(
          [feedback, `Нет доступных пар · ${modes[mode]}`]
            .filter(Boolean).join("\n"),
        );
      }
      return true;
    }
    const { pair, photo } = prepared;
    if (changes) updateRatings(pair, changes);
    const updated: Session = {
      key: crypto.randomUUID(),
      mode,
      sfw,
      current: pair,
      displayedPair: pair,
      last: session.last,
      failedPreviews: new Set([...session.failedPreviews].slice(-32)),
      zoom: [],
    };
    const text = caption(mode, pair, state, feedback);
    const options = { reply_markup: keyboard(updated) };
    const media = this.photoInput(photo);
    updated.messageId = session.messageId;
    if (updated.messageId) {
      try {
        await this.api.editMessageMedia(id, updated.messageId, {
          type: "photo",
          media,
          caption: text,
        }, options);
      } catch (error) {
        if (
          !telegramError(
            error,
            /message to edit not found|message can.t be edited/i,
          )
        ) {
          throw error;
        }
        this.clearDisplay(id, session);
        updated.messageId = undefined;
        await this.refreshSfw(id, session, state.sfw);
        if (this.sessions.get(id) !== session) return true;
        if (session.sfw && !sfw) return false;
      }
    }
    if (!updated.messageId) {
      updated.messageId = (await ctx.replyWithPhoto(media, {
        ...options,
        caption: text,
        disable_notification: true,
      })).message_id;
    }
    if (this.sessions.get(id) !== session) {
      this.deletes.add(id, updated.messageId);
      return true;
    }
    if (session.sfw && !isGeneral(pair)) {
      this.deletes.add(id, updated.messageId);
      this.clearDisplay(id, session);
      session.current = undefined;
      session.key = crypto.randomUUID();
      return false;
    }
    updated.sfw = session.sfw;
    this.sessions.set(id, updated);
    updated.next = this.prepare(
      updated,
      mode,
      updated.sfw,
      prepared.queued,
      pair.pair_id,
    )
      .catch(() => undefined);
    this.clearZoom(id, session);
    return true;
  }

  // The write has succeeded. Never let a failed image download re-enable the old vote.
  private async afterChange(
    ctx: Context,
    session: Session,
    mode: Mode,
    feedback: string,
    changes: Changes,
    restore?: Pair,
  ) {
    session.current = undefined;
    session.key = crypto.randomUUID();
    this.clearZoom(ctx.chat!.id, session);
    try {
      await this.show(ctx, session, mode, feedback, changes, restore);
    } catch (error) {
      if (this.sessions.get(ctx.chat!.id) !== session) throw error;
      if (session.messageId) {
        await ctx.editMessageCaption({
          caption:
            `${feedback}\nНе удалось загрузить пару. Нажмите «Обновить».`,
          reply_markup: keyboard(session),
        });
      } else {
        await ctx.reply(
          `${feedback}\nНе удалось загрузить пару. Откройте /arena.`,
        );
      }
    }
  }

  async handle(ctx: Context, action: string, key: string) {
    try {
      await this.handleAction(ctx, action, key);
    } finally {
      await this.retryDeletes();
    }
  }

  private async handleAction(ctx: Context, action: string, key: string) {
    const id = ctx.chat!.id;
    const session = this.sessions.get(id);
    if (
      !session || session.key !== key ||
      session.messageId !== ctx.callbackQuery?.message?.message_id
    ) {
      await ctx.answerCallbackQuery({
        text: "Пара устарела. Откройте /arena.",
      });
      return;
    }
    if (action === "status") {
      const state = await this.client.arenaStatus();
      await ctx.answerCallbackQuery({
        show_alert: true,
        text:
          `Сегодня ${state.today_matches} / ${state.daily_goal}\nБоёв ${state.active_matches} · Изображений ${state.items_count}`,
      });
      return;
    }
    if (action === "undo" && !session.last) {
      await ctx.answerCallbackQuery({
        text: "В этом чате пока нечего отменять.",
      });
      return;
    }
    void ctx.answerCallbackQuery().catch(() => {});
    if (action === "mode" || action === "back") {
      try {
        await ctx.editMessageReplyMarkup({
          reply_markup: keyboard(session, action === "mode"),
        });
      } catch (error) {
        if (!telegramError(error, /message is not modified/i)) throw error;
      }
    } else if (Object.hasOwn(modes, action)) {
      await this.show(ctx, session, action as Mode);
    } else if (action === "skip") {
      await this.show(ctx, session, session.mode);
    } else if (action === "undo" && session.last) {
      const { matchId, pair, mode } = session.last;
      const result = await this.client.arenaUndo(matchId);
      session.last = undefined;
      session.next = undefined;
      await this.afterChange(
        ctx,
        session,
        mode,
        "↩️ Голос отменён",
        result,
        pair,
      );
    } else if (session.current) {
      const pair = session.current;
      if (action === "zoom") {
        if (session.zoom.length) return;
        const photos = await Promise.allSettled(
          [pair.left, pair.right].map((item) => this.client.zoomPhoto(item)),
        );
        const media = photos.flatMap((photo) =>
          photo.status === "fulfilled"
            ? [{
              type: "photo" as const,
              media: this.photoInput(photo.value),
            }]
            : []
        );
        await this.refreshSfw(id, session);
        if (this.sessions.get(id) !== session) return;
        if (session.sfw && !isGeneral(pair)) {
          await this.show(ctx, session, session.mode);
          return;
        }
        for (const photo of photos) {
          if (photo.status === "rejected") throw photo.reason;
        }
        const messages = await ctx.replyWithMediaGroup(
          media,
          { disable_notification: true },
        );
        if (
          this.sessions.get(id) !== session || (session.sfw && !isGeneral(pair))
        ) {
          for (const message of messages) {
            this.deletes.add(id, message.message_id);
          }
        } else {
          session.zoom.push(...messages.map((message) => message.message_id));
        }
      } else if (action === "left" || action === "right" || action === "draw") {
        const result = await this.client.arenaVote({
          left_md5: pair.left.md5,
          right_md5: pair.right.md5,
          mode: pair.mode,
          outcome: action,
          match_id: key,
        });
        const undone = result.match.undone === true;
        if (!undone) {
          session.last = {
            matchId: result.match.match_id,
            pair,
            mode: session.mode,
          };
        } else if (session.last?.matchId === result.match.match_id) {
          session.last = undefined;
        }
        session.lastVotedPairId = pair.pair_id;
        await this.afterChange(
          ctx,
          session,
          session.mode,
          undone ? "↩️ Голос уже отменён" : voteFeedback(pair, result),
          result,
        );
      }
    }
  }
}
