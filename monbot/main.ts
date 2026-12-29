import {
  Bot,
  type Context,
  GrammyError,
  InlineKeyboard,
  InputFile,
} from "grammy";
import { formatHealth, formatSla, startAlertPoller } from "./alerts.ts";
import { ArenaSessions, MonLearnerClient } from "./arena.ts";
import { idleAfter, type Outcome, Visit } from "./activity.ts";
import { day, expiryBreakdown, expiryLabel, expiryTime } from "./expiry.ts";
import {
  applyGroupDecisions,
  compareScores,
  type Decision,
  type DecisionWarning,
  explainScore,
  formatImportScore,
  GlobalSfw,
  groupDecision,
  hasSavedRecommendation,
  HttpError,
  type Image,
  matchesRating,
  Monbooru,
  PendingDeletes,
  RankedFeed,
  type RankedImage,
  rankLabel,
  recommendationStatus,
  RevisionChanged,
  savedRecommendationStatus,
  type Score,
  scoreAxes,
  Scorer,
  ScoreRevision,
} from "./services.ts";

const ratings = [
  ["general", "general"],
  ["sensitive", "sensitive"],
  ["questionable", "questionable"],
  ["explicit", "explicit"],
  ["unrated", "Без rating"],
  ["all", "Все"],
] as const;
type Rating = typeof ratings[number][0];

const recommendationLabels = {
  all: "Все",
  recommended: "Рекомендован",
  uncertain: "Сомнителен",
  rejected: "Не рекомендован",
  unavailable: "Без рекомендации",
} as const;

type Recommendation = keyof typeof recommendationLabels;

const labels = {
  reject: "no_import",
  reject_train: "no_import + train",
  import: "import",
  import_train: "import + train",
  remove: "Убрать",
  skip: "Пропустить",
} satisfies Record<Decision | "skip", string>;

const warningLabels = {
  source_retained: "Исходник остался в streaming",
  files_retained: "Изменённые файлы сохранены на диске",
  cleanup_unconfirmed: "Удаление из streaming не подтверждено",
} satisfies Record<DecisionWarning, string>;

const groupLogOutcomes = {
  applied: "Готово",
  failed: "Не удалось",
  stale: "Карточка изменилась",
  unavailable: "Пост недоступен",
  skipped: "skipped",
} satisfies Record<Outcome, string>;

function appliedLabel(decision: Decision) {
  if (decision === "import") return "Импортировано в default";
  if (decision === "import_train") return "Импортировано в default + train";
  if (decision === "remove") return "Удалено из streaming";
  return labels[decision];
}

function env(name: string) {
  const value = Deno.env.get(name);
  if (!value) throw new Error(`Укажите ${name}`);
  return value;
}

function html(value: string) {
  return value.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(
    ">",
    "&gt;",
  );
}

function webUrl(value: string | undefined): URL | undefined {
  if (!value) return;
  try {
    const url = new URL(value);
    if (
      (url.protocol === "https:" || url.protocol === "http:") &&
      !url.username && !url.password
    ) return url;
  } catch {
    // Source metadata can also contain plain text or a non-web URI.
  }
}

function sourceLinks(image: Image, includeMonbooru: boolean): string {
  const sources = image.sources ?? [];
  const original = [
    image.original_source,
    ...sources.map((source) => source.original),
  ]
    .map(webUrl).find((url) =>
      url !== undefined && url.hostname !== "danbooru.donmai.us"
    );
  const danbooru = [image.url, ...sources.map((source) => source.url)]
    .map(webUrl).find((url) =>
      url?.hostname === "danbooru.donmai.us" &&
      /^\/posts\/\d+\/?$/.test(url.pathname)
    );
  const postId = sources.find((source) =>
    source.site === "danbooru" && /^\d+$/.test(source.post_id)
  )?.post_id;
  const post = danbooru ??
    (postId
      ? new URL(`https://danbooru.donmai.us/posts/${postId}`)
      : undefined);
  const links: string[] = [];
  if (
    includeMonbooru && monbooruWebUrl && /^[a-f0-9]{64}$/.test(image.sha256)
  ) {
    const url = new URL(`i/${image.sha256}`, monbooruWebUrl);
    links.push(
      `<a href="${html(url.href).replaceAll('"', "&quot;")}">Monbooru</a>`,
    );
  }
  if (original) {
    links.push(
      `<a href="${html(original.href).replaceAll('"', "&quot;")}">Оригинал</a>`,
    );
  }
  if (post) {
    links.push(
      `<a href="${html(post.href).replaceAll('"', "&quot;")}">Danbooru</a>`,
    );
  }
  return links.join(" · ");
}

function caption(
  { image, score, groupPosition }: Card,
  includeMonbooru = false,
  includeDeadline = true,
) {
  const lines: string[] = groupPosition ? [`Группа · ${groupPosition}`] : [];
  for (
    const [category, label] of [["artist", "Artist"], [
      "copyright",
      "Copyright",
    ], ["character", "Персонажи"]]
  ) {
    const tags = image.tags.filter((tag) => tag.category === category).map((
      tag,
    ) => tag.name);
    if (!tags.length) continue;
    const characters = Array.from(tags.join(", "));
    const list = characters.length > 230
      ? characters.slice(0, 229).join("") + "…"
      : characters.join("");
    lines.push(`<b>${label}</b> · <code>${html(list)}</code>`);
  }
  if (lines.length) lines.push("");
  const { x, y } = scoreAxes(image, score);
  lines.push(
    `<b>X</b> <code>${x}</code> · <b>Y</b> <code>${y}</code>${
      rankLabel(score)
    }`,
  );
  const status = recommendationStatus(score);
  if (status === "unavailable") {
    lines.push("Рекомендация недоступна");
  } else {
    lines.push(
      `Импорт <b>${recommendationLabels[status].toLowerCase()}</b> · <code>${
        formatImportScore(score!)
      }</code>`,
    );
  }
  const deadline = includeDeadline ? expiryTime(image) : undefined;
  if (deadline !== undefined) lines.push(expiryLabel(deadline));
  const links = sourceLinks(image, includeMonbooru);
  if (links) lines.push("", links);
  return lines.join("\n");
}

interface Card {
  image: Image;
  score?: Score;
  preview?: Blob | Uint8Array;
  groupPosition?: string;
}

interface Session {
  rating: Rating;
  recommendation: Recommendation;
  expiryOnly: boolean;
  visit?: Visit;
  before?: number;
  ranked?: RankedFeed;
  active?: { card: Card; messageId: number; key: string };
  display?: { id: number; photo: boolean };
  displayKind?: string;
  notice?: string;
  pending?: Card;
  activeGroup?: {
    cards: Card[];
    expanded: boolean;
    messageId: number;
    key: string;
    peers: number;
    index: number;
  };
  individualGroup?: { cards: Card[]; index: number };
  seenGroupMembers?: Set<number>;
}

type Filters = Pick<Session, "rating" | "recommendation" | "expiryOnly">;
type SavedSettings = Partial<Filters> & {
  reminders?: boolean;
  lastExpiryReminder?: string;
  lastInboxView?: string;
  lastInboxReminder?: string;
};
const filtersPath = "monbot-filters.json";
const temporaryFiltersPath = "monbot-filters.json.tmp";

function readFilters(): Record<string, SavedSettings> {
  try {
    const data: unknown = JSON.parse(Deno.readTextFileSync(filtersPath));
    if (typeof data === "object" && data !== null && !Array.isArray(data)) {
      return data as Record<string, SavedSettings>;
    }
    console.warn("Файл фильтров Monbot имеет неверный формат");
  } catch (error) {
    if (!(error instanceof Deno.errors.NotFound)) {
      console.warn("Не удалось прочитать файл фильтров Monbot");
    }
  }
  return {};
}

let savedFilters = readFilters();

function saveFilters(userId: number, settings: SavedSettings) {
  const snapshot = {
    ...savedFilters,
    [userId]: { ...savedFilters[userId], ...settings },
  };
  Deno.writeTextFileSync(
    temporaryFiltersPath,
    JSON.stringify(snapshot) + "\n",
    { mode: 0o600 },
  );
  Deno.renameSync(temporaryFiltersPath, filtersPath);
  savedFilters = snapshot;
}

const allowedUsers = env("TELEGRAM_USER_IDS")
  .split(",").map((id) => id.trim());
if (allowedUsers.some((id) => !/^[1-9][0-9]*$/.test(id))) {
  throw new Error(
    "TELEGRAM_USER_IDS должен содержать Telegram ID через запятую",
  );
}
const monbooruUrl = env("MONBOORU_URL");
const monbooru = new Monbooru(monbooruUrl, env("MONBOORU_TOKEN"));
const monbooruWebUrl = webUrl(
  (Deno.env.get("MONBOORU_WEB_URL") ?? monbooruUrl).replace(/\/+$/, "") + "/",
);
const scorerUrl = Deno.env.get("SCORER_URL");
const scorer = scorerUrl
  ? new Scorer(scorerUrl, env("SCORER_TOKEN"))
  : undefined;
const monlearnerUrl = Deno.env.get("MONLEARNER_URL")?.trim();
const token = monlearnerUrl ? monlearnerToken() : undefined;
const learner = monlearnerUrl && token
  ? new MonLearnerClient(monlearnerUrl, token)
  : undefined;
const sfw = monlearnerUrl ? new GlobalSfw(monlearnerUrl, token) : undefined;
const pollSeconds = learner ? interval("ALERT_POLL_SECONDS", 120) : 0;
const cooldownMinutes = learner ? interval("ALERT_COOLDOWN_MINUTES", 30) : 0;
const bot = new Bot(env("BOT_TOKEN"));
const sessions = new Map<number, Session>();
const handlingUpdate = new Set<number>();
let sfwEnabled = false;
let sfwRefresh: Promise<boolean> | undefined;
const pendingDeletes = new PendingDeletes((chatId, messageId) =>
  bot.api.deleteMessage(chatId, messageId)
);
const arena = learner && sfw
  ? new ArenaSessions(
    learner,
    bot.api,
    (forceRefresh) => sfw.enabled(forceRefresh),
    (bytes) => new InputFile(bytes, "arena.jpg"),
  )
  : undefined;

function interval(name: string, fallback: number) {
  const raw = Deno.env.get(name)?.trim();
  if (!raw) return fallback;
  const value = Number(raw);
  if (!Number.isSafeInteger(value) || value < 0 || value > 2_147_483) {
    throw new Error(`${name} должен быть целым числом от 0 до 2147483`);
  }
  return value;
}

function monlearnerToken() {
  const token = Deno.env.get("MONLEARNER_TOKEN")?.trim();
  if (token) return token;
  throw new Error("При заданном MONLEARNER_URL укажите MONLEARNER_TOKEN");
}

class SfwSelectionChanged extends Error {}

function refreshSfw(forceRefresh = false): Promise<boolean> | undefined {
  if (!sfw) return;
  if (forceRefresh && sfwRefresh) {
    return sfwRefresh.then(() => refreshSfw(true)!);
  }
  return sfwRefresh ??= applySfw(sfw, forceRefresh).finally(() => {
    sfwRefresh = undefined;
  });
}

async function applySfw(state: GlobalSfw, forceRefresh: boolean) {
  const enabled = await state.enabled(forceRefresh).catch(() => {
    console.warn("Не удалось проверить режим SFW MonLearner");
    return undefined;
  });
  const effective = enabled ?? true;
  if (effective === sfwEnabled) return enabled !== undefined;
  sfwEnabled = effective;
  const previous = [...sessions];
  sessions.clear();
  await arena?.invalidateSfw(effective);

  const text = effective
    ? "Режим SFW включён. /next откроет карточки general."
    : "Режим SFW выключен. /next продолжит просмотр.";
  await Promise.all(previous.map(async ([userId, current]) => {
    finishVisit(current, "sfw_changed");
    const display = current.display;
    if (!display) return;
    try {
      const options = { reply_markup: new InlineKeyboard() };
      if (display.photo) {
        await bot.api.editMessageMedia(userId, display.id, {
          type: "photo",
          media: new InputFile(compactPhoto, "closed.png"),
          caption: text,
        }, options);
      } else {
        await bot.api.editMessageText(userId, display.id, text, options);
      }
    } catch {
      pendingDeletes.add(userId, display.id);
    }
  }));
  await pendingDeletes.retry();
  return enabled !== undefined;
}

bot.use(async (ctx, next) => {
  const userId = ctx.from?.id;
  if (
    ctx.chat?.type !== "private" || !userId ||
    !allowedUsers.includes(String(userId))
  ) return;
  handlingUpdate.add(userId);
  try {
    await refreshSfw();
    await next();
  } finally {
    handlingUpdate.delete(userId);
  }
});

function session(userId: number, filters?: Partial<Filters>): Session {
  const previous = sessions.get(userId);
  if (previous && !filters) return previous;
  const stored = savedFilters[userId];
  const savedRating = ratings.find(([value]) => value === stored?.rating)?.[0];
  const selectedRating = filters?.rating ?? savedRating ??
    previous?.rating ?? "general";
  const savedRecommendation = Object.keys(recommendationLabels).find(
    (value) => value === stored?.recommendation,
  ) as Recommendation | undefined;
  const current: Session = {
    display: previous?.display,
    displayKind: previous?.displayKind,
    rating: sfwEnabled ? "general" : selectedRating,
    recommendation: filters?.recommendation ?? previous?.recommendation ??
      savedRecommendation ?? "all",
    expiryOnly: filters?.expiryOnly ?? previous?.expiryOnly ??
      (stored?.expiryOnly === true),
  };
  if (
    filters?.rating || filters?.recommendation ||
    filters?.expiryOnly !== undefined
  ) {
    saveFilters(userId, {
      rating: selectedRating,
      recommendation: current.recommendation,
      expiryOnly: current.expiryOnly,
    });
  }
  sessions.set(userId, current);
  return current;
}

async function clear(ctx: Context, current?: Session) {
  if (current?.activeGroup && ctx.chat) {
    const { messageId } = current.activeGroup;
    current.activeGroup = undefined;
    await ctx.api.editMessageReplyMarkup(ctx.chat.id, messageId).catch(
      () => {},
    );
  }
  const active = current?.active;
  if (active && current && ctx.chat) {
    current.active = undefined;
    await ctx.api.editMessageReplyMarkup(ctx.chat.id, active.messageId).catch(
      () => {},
    );
  }
}

async function inboxDeadlines(rating: Rating) {
  const candidates = new Map<number, { image: Image; deadline: number }>();
  for await (const image of monbooru.expiryInbox(rating)) {
    const deadline = expiryTime(image);
    if (deadline === undefined) candidates.delete(image.id);
    else candidates.set(image.id, { image, deadline });
  }
  return [...candidates.values()];
}

function matchesExpiry(image: Image, current: Session, cutoff: number) {
  return (expiryTime(image) ?? Infinity) <= cutoff &&
    (current.recommendation === "all" ||
      savedRecommendationStatus(image) === current.recommendation);
}

async function rankExpiring(current: Session): Promise<RankedImage[]> {
  if (current.recommendation === "unavailable") return [];
  const cutoff = Date.now() + day;
  return (await inboxDeadlines(current.rating))
    .filter(({ image }) => matchesExpiry(image, current, cutoff))
    .sort((a, b) => a.deadline - b.deadline || a.image.id - b.image.id)
    .map(({ image: { id, sha256 } }) => ({ id, sha256 }));
}

async function expirySummary(
  rating: Rating,
): Promise<{ text: string; urgent: number }> {
  const now = Date.now();
  const candidates = await inboxDeadlines(rating);
  const deadlines = candidates.map(({ deadline }) => deadline);
  const urgent = candidates.filter(({ deadline }) => deadline <= now + day);
  const lines = [
    `Сроки очистки inbox · Rating ${
      ratings.find(([value]) => value === rating)![1]
    }`,
    `Картинок без защищающих тегов с известным сроком · ${deadlines.length}`,
    "",
    ...expiryBreakdown(deadlines, now),
  ];
  if (urgent.length) {
    const counts = {
      recommended: 0,
      uncertain: 0,
      rejected: 0,
      unavailable: 0,
    };
    for (const { image } of urgent) {
      counts[savedRecommendationStatus(image)]++;
    }
    lines.push(
      "",
      `Рекомендации среди ближайших к удалению · ${urgent.length}`,
    );
    for (
      const status of [
        "recommended",
        "uncertain",
        "rejected",
        "unavailable",
      ] as const
    ) {
      const count = counts[status];
      lines.push(
        `${recommendationLabels[status]} · ${count} (${
          Math.round(count / urgent.length * 100)
        }%)`,
      );
    }
  }
  lines.push(
    "",
    "Срок считается от добавления в streaming: 2 суток для не рекомендованных, 5 суток для рекомендованных и сомнительных.",
    "/expiring — очередь ближайших к удалению.",
  );
  return { text: lines.join("\n"), urgent: urgent.length };
}

const reminderClock = new Intl.DateTimeFormat("sv-SE", {
  timeZone: "Europe/Moscow",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  hourCycle: "h23",
});
let checkingReminders = false;
async function sendExpiryReminders() {
  if (checkingReminders || (sfw && handlingUpdate.size)) return;
  const [date, hour] = reminderClock.format(new Date()).split(" ");
  if (Number(hour) < 10) return;
  checkingReminders = true;
  try {
    if (await refreshSfw() === false) return;
    const summaries = new Map<
      Rating,
      Awaited<ReturnType<typeof expirySummary>>
    >();
    for (const userId of allowedUsers) {
      const stored = savedFilters[userId];
      if (!stored?.reminders || stored.lastExpiryReminder === date) continue;
      const rating = session(Number(userId)).rating;
      let summary = summaries.get(rating);
      if (!summary) {
        summary = await expirySummary(rating);
        summaries.set(rating, summary);
      }
      const { text, urgent } = summary;
      if (
        !savedFilters[userId]?.reminders ||
        session(Number(userId)).rating !== rating
      ) continue;
      if (urgent) {
        await bot.api.sendMessage(userId, `Напоминание об очистке\n\n${text}`);
      }
      saveFilters(Number(userId), { lastExpiryReminder: date });
    }
  } catch {
    console.warn("Не удалось проверить напоминания об очистке");
  } finally {
    checkingReminders = false;
  }
}

const inboxReminderThreshold = 1000;
let checkingInboxReminders = false;

function inboxViewTime(): string {
  const now = new Date();
  const pad = (value: number) => String(value).padStart(2, "0");
  return `${now.getFullYear()}-${pad(now.getMonth() + 1)}-${
    pad(now.getDate())
  }T${pad(now.getHours())}:${pad(now.getMinutes())}:${pad(now.getSeconds())}`;
}

async function sendInboxReminders() {
  if (checkingInboxReminders) return;
  checkingInboxReminders = true;
  try {
    for (const userId of allowedUsers) {
      const stored = savedFilters[userId];
      const since = stored?.lastInboxView;
      if (!stored?.reminders || !since || stored.lastInboxReminder === since) {
        continue;
      }
      const count = await monbooru.inboxCountSince(since);
      const current = savedFilters[userId];
      if (
        count < inboxReminderThreshold || !current?.reminders ||
        current.lastInboxView !== since
      ) continue;
      await bot.api.sendMessage(
        userId,
        `Пора разобрать inbox. После последнего просмотра во входящих streaming накопилось новых картинок: ${
          count.toLocaleString("ru-RU")
        }.\n\n/start — открыть подборку.`,
      );
      saveFilters(Number(userId), { lastInboxReminder: since });
    }
  } catch {
    console.warn("Не удалось проверить напоминания о новых картинках");
  } finally {
    checkingInboxReminders = false;
  }
}

async function nextRankedCard(current: Session): Promise<Card | undefined> {
  const feed = current.ranked ??= new RankedFeed(
    monbooru,
    scorer,
    current.rating,
    current.recommendation,
    current.expiryOnly ? () => rankExpiring(current) : undefined,
  );
  while (true) {
    const entry = await feed.next();
    if (!entry) return;
    if (current.seenGroupMembers?.has(entry.image.id)) continue;
    const image = await monbooru.withSavedRecommendation(
      entry.image,
      current.rating,
    ).catch(
      (error) => {
        if (current.expiryOnly) throw error;
        return entry.image;
      },
    );
    if (
      current.expiryOnly && !matchesExpiry(image, current, Date.now() + day)
    ) {
      continue;
    }
    const [preview, score] = await Promise.all([
      monbooru.still(image.id).catch(() => undefined),
      current.expiryOnly
        ? scorer?.scores([image]).then(([score]) => score).catch(() =>
          undefined
        )
        : entry.score,
    ]);
    return { image, preview, score };
  }
}

async function loadCard(current: Session): Promise<Card | undefined> {
  if (current.expiryOnly || current.recommendation !== "all") {
    return await nextRankedCard(current);
  }
  const [image] = await monbooru.inbox(current.rating, 1, current.before);
  if (!image) return;
  const [preview, score, detail, saved] = await Promise.all([
    monbooru.still(image.id).catch(() => undefined),
    scorer?.scores([image]).then(([score]) => score).catch(() => {
      console.warn("Прогноз временно недоступен");
      return undefined;
    }),
    monbooru.image(image.id).catch(() => undefined),
    monbooru.withSavedRecommendation(image, current.rating).catch(() => image),
  ]);
  return {
    image: detail?.sha256 === image.sha256
      ? { ...detail, recommended: saved.recommended ?? detail.recommended }
      : saved,
    preview,
    score,
  };
}

async function groupFor(
  anchor: Card,
  current: Session,
): Promise<{ cards: Card[]; peers: number } | undefined> {
  const ids = await monbooru.relatedIds(anchor.image.id).catch(() => []);
  const remaining = ids.filter((id) => !current.seenGroupMembers?.has(id));
  if (remaining.length < 2) return;
  const images: Image[] = [];
  let peers = 0;
  const unavailableOnly = !scorer && current.recommendation === "unavailable";
  const peersRating = sfwEnabled ? "general" : "all";
  const sameFilter = current.rating === peersRating && !unavailableOnly;
  for (let offset = 0; offset < ids.length; offset += 32) {
    const page = ids.slice(offset, offset + 32);
    const [inbox, filtered] = await Promise.all([
      monbooru.relatedInbox(peersRating, page, false, sameFilter),
      sameFilter
        ? undefined
        : monbooru.relatedInbox(current.rating, page, unavailableOnly, true),
    ]);
    peers += inbox.length;
    images.push(...(filtered ?? inbox));
  }
  const eligible = images.filter((image) =>
    !current.seenGroupMembers?.has(image.id) &&
    matchesRating(image, current.rating) &&
    !(unavailableOnly && hasSavedRecommendation(image))
  );
  if (eligible.length < 2) return;
  const cards: Card[] = [];
  const revision = new ScoreRevision(anchor.score?.revision);
  for (let offset = 0; offset < eligible.length; offset += 64) {
    const batch = eligible.slice(offset, offset + 64);
    const scores = await scorer?.scores(batch, revision).catch((error) => {
      if (error instanceof RevisionChanged) throw error;
      return undefined;
    });
    for (const [index, image] of batch.entries()) {
      if (
        image.id === anchor.image.id && image.sha256 !== anchor.image.sha256
      ) return;
      const score = image.id === anchor.image.id
        ? anchor.score ?? scores?.[index]
        : scores?.[index];
      if (
        current.expiryOnly
          ? matchesExpiry(image, current, Date.now() + day)
          : current.recommendation === "all" ||
            recommendationStatus(score) === current.recommendation
      ) {
        const preview = image.id === anchor.image.id
          ? anchor.preview
          : undefined;
        cards.push({ image, score, preview });
      }
    }
  }
  if (
    cards.length < 2 || !cards.some(({ image }) => image.id === anchor.image.id)
  ) return;
  cards.sort((a, b) =>
    Number(b.image.id === anchor.image.id) -
      Number(a.image.id === anchor.image.id) ||
    compareScores(a, b) ||
    a.image.id - b.image.id
  );
  return { cards, peers };
}

function photoInput(photo: Blob) {
  const extension = photo.type === "image/png"
    ? "png"
    : photo.type === "image/webp"
    ? "webp"
    : "jpg";
  return new InputFile(
    async () => new Uint8Array(await photo.arrayBuffer()),
    `image.${extension}`,
  );
}

const decisionLog = "monbot-decisions.jsonl";
function appendDecisionLog(entry?: object) {
  try {
    Deno.writeTextFileSync(
      decisionLog,
      entry ? JSON.stringify(entry) + "\n" : "",
      {
        append: true,
        mode: 0o600,
      },
    );
  } catch (error) {
    console.error("Не удалось записать решение Monbot", error);
  }
}
appendDecisionLog();

function logDecision(
  ctx: Context,
  visit: Visit,
  card: Card,
  action: Decision | "skip",
  outcome: Outcome,
  grouped = false,
  warning?: DecisionWarning,
) {
  const { image, score } = card;
  visit.decision(image.id, action, outcome, {
    ...cardDetails(card),
    grouped: grouped || Boolean(card.groupPosition),
    warning,
  });
  const entry = {
    at: new Date().toISOString(),
    userId: ctx.from?.id,
    action: grouped && action === "skip" ? action : labels[action],
    outcome: grouped ? groupLogOutcomes[outcome] : outcome,
    warning,
    grouped,
    gallery: "streaming",
    imageId: image.id,
    sha256: image.sha256,
    monbooru: monbooruWebUrl
      ? new URL(`i/${image.sha256}`, monbooruWebUrl).href
      : undefined,
    url: image.url,
    original: image.original_source ||
      image.sources?.find((source) => source.original)?.original,
    score,
  };
  appendDecisionLog(entry);
}

function cardDetails({ image, score }: Card) {
  return {
    gallery: "streaming",
    image_id: String(image.id),
    sha256: image.sha256,
    recommendation: recommendationStatus(score),
    score,
  };
}

function visitFor(ctx: Context, current: Session, reason: string) {
  const { rating, recommendation, expiryOnly } = current;
  return current.visit ??= new Visit(ctx.from!.id, {
    rating,
    recommendation,
    expiry_only: expiryOnly,
  }, reason);
}

function finishVisit(current: Session, reason: string) {
  const visit = current.visit;
  current.visit = undefined;
  return visit?.finish(reason);
}

function finishIdleVisits() {
  const now = Date.now();
  for (const [userId, current] of sessions) {
    if (
      !current.visit || handlingUpdate.has(userId) ||
      now - current.visit.lastAt < idleAfter
    ) continue;
    const summary = finishVisit(current, "idle")!;
    void bot.api.sendMessage(userId, summary, {
      parse_mode: "HTML",
      disable_notification: true,
    }).catch((error) =>
      console.error("Не удалось отправить сводку Monbot", error)
    );
  }
}

function mediaRejected(error: unknown) {
  return error instanceof GrammyError && [400, 413].includes(error.error_code);
}

async function renderCard(
  ctx: Context,
  current: Session,
  text: string,
  keyboard?: InlineKeyboard,
  photo?: InputFile,
): Promise<number> {
  const checkSelection = async () => {
    if (!keyboard || !sfw) return;
    const unsafe = current.rating !== "general";
    const checked = await refreshSfw(unsafe);
    if (
      sessions.get(ctx.from!.id) !== current ||
      (unsafe && (!checked || sfwEnabled))
    ) {
      throw new SfwSelectionChanged();
    }
  };
  await checkSelection();
  const display = current.display;
  const options = { parse_mode: "HTML" as const, reply_markup: keyboard };
  const chatId = ctx.chat!.id;
  if (display) {
    try {
      if (photo) {
        await ctx.api.editMessageMedia(chatId, display.id, {
          type: "photo",
          media: photo,
          caption: text,
          parse_mode: "HTML",
          show_caption_above_media: true,
        }, { reply_markup: keyboard });
        display.photo = true;
      } else if (display.photo) {
        await ctx.api.editMessageCaption(chatId, display.id, {
          ...options,
          caption: text,
          show_caption_above_media: true,
        });
      } else {
        await ctx.api.editMessageText(chatId, display.id, text, {
          ...options,
          link_preview_options: { is_disabled: true },
        });
      }
      return display.id;
    } catch (error) {
      if (
        error instanceof GrammyError &&
        /message is not modified/i.test(error.description)
      ) return display.id;
      if (
        !(error instanceof GrammyError &&
          /message to edit not found|message can.t be edited/i.test(
            error.description,
          ))
      ) throw error;
      pendingDeletes.add(chatId, display.id);
      current.display = undefined;
      await pendingDeletes.retry();
      await checkSelection();
    }
  }
  const message = photo
    ? await ctx.replyWithPhoto(photo, {
      ...options,
      caption: text,
      show_caption_above_media: true,
      disable_notification: true,
    })
    : await ctx.reply(text, {
      ...options,
      link_preview_options: { is_disabled: true },
      disable_notification: true,
    });
  current.display = { id: message.message_id, photo: Boolean(photo) };
  return message.message_id;
}

const compactPhoto = Uint8Array.fromBase64(
  "iVBORw0KGgoAAAANSUhEUgAAAPAAAAAYCAIAAABLIOcqAAAAYElEQVR4nO3SsQkAIBDAwB/Hwsr9h3MJQQgHN0CKzNoHMuZ7ATxkaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkGJoUQ5NiaFIMTYqhSTE0KYYmxdCkXEp4x6b8JkM1AAAAAElFTkSuQmCC",
);

async function compactCard(ctx: Context, current: Session, text: string) {
  const photo = current.display?.photo
    ? new InputFile(compactPhoto, "done.png")
    : undefined;
  await renderCard(ctx, current, text, undefined, photo);
  current.display = undefined;
  current.displayKind = undefined;
  current.notice = undefined;
}

async function closeSelection(
  ctx: Context,
  current: Session,
  reason: string,
  text?: string,
) {
  const summary = finishVisit(current, reason);
  if (current.display || summary || text) {
    await compactCard(
      ctx,
      current,
      [text ?? "Подборка закрыта", summary].filter(Boolean).join("\n\n"),
    );
  }
  current.active = undefined;
  current.activeGroup = undefined;
}

async function beginDisplay(ctx: Context, current: Session, kind: string) {
  if (current.display && current.displayKind !== kind) {
    await compactCard(
      ctx,
      current,
      current.notice ? html(current.notice) : "Карточка закрыта",
    );
  }
  current.displayKind = kind;
}

async function restartSelection(
  ctx: Context,
  reason: string,
  filters: Partial<Filters> = {},
): Promise<Session> {
  const userId = ctx.from!.id;
  const previous = sessions.get(userId);
  if (previous) await closeSelection(ctx, previous, reason);
  const current = session(userId, filters);
  visitFor(ctx, current, reason);
  return current;
}

function cardText(current: Session, text: string) {
  return current.notice ? `<b>${html(current.notice)}</b>\n\n${text}` : text;
}

function expandedGroupKeyboard(size: number, index: number, key: string) {
  return new InlineKeyboard()
    .text(`Отклонить ${size}`, `group:reject:${key}`).text(
      `Импортировать ${size}`,
      `group:import:${key}`,
    ).row()
    .text(`Отклонить ${size} + train`, `group:reject_train:${key}`).text(
      `Импортировать ${size} + train`,
      `group:import_train:${key}`,
    ).row()
    .text("Разобрать по одному", `group:individual:${key}`).row()
    .text("‹", `group:prev:${key}`).text(
      `Кадр ${index + 1} из ${size}`,
      `group:preview:${key}`,
    ).text("›", `group:next:${key}`).row()
    .text("Пропустить группу", `group:skip:${key}`);
}

async function showGroup(
  ctx: Context,
  current: Session,
  cards: Card[],
  peers: number,
  index = 0,
  expanded = false,
) {
  await beginDisplay(ctx, current, `group:${cards[0].image.id}`);
  const counts = { recommended: 0, uncertain: 0, rejected: 0, unavailable: 0 };
  const scores = cards.flatMap(({ score }) =>
    score?.import_score == null ? [] : [score.import_score]
  );
  for (const { score } of cards) counts[recommendationStatus(score)]++;
  const stats = Object.entries(counts).filter(([, count]) => count)
    .map(([status, count]) =>
      `${recommendationLabels[status as Recommendation]} · ${count}`
    ).join("\n");
  const range = scores.length
    ? `\nБаллы импорта · ${Math.min(...scores).toFixed(2)}–${
      Math.max(...scores).toFixed(2)
    }`
    : "";
  const size = cards.length;
  const key = crypto.randomUUID().slice(0, 8);
  const keyboard = expanded
    ? expandedGroupKeyboard(size, index, key)
    : new InlineKeyboard()
      .text(`Ещё ${size - 1} вариантов`, `group:expand:${key}`)
      .text(`Отклонить остальные ${size - 1}`, `group:rest:${key}`)
      .text("Пропустить группу", `group:skip:${key}`);
  const { image, preview, score } = cards[index];
  const text = cardText(
    current,
    `Связанные посты · ${size} из ${peers} во входящих\n\n${stats}${range}\nКадр ${
      index + 1
    } из ${size}${
      score?.import_score == null ? "" : ` · ${formatImportScore(score)}`
    }${rankLabel(score)}`,
  );
  let messageId: number | undefined;
  for (const resize of [false, true]) {
    const photo = !resize && preview instanceof Blob
      ? preview
      : await monbooru.still(image.id, resize).catch(() => undefined);
    if (!photo) continue;
    try {
      messageId = await renderCard(
        ctx,
        current,
        text,
        keyboard,
        photoInput(photo),
      );
      break;
    } catch (error) {
      if (!mediaRejected(error)) throw error;
    }
  }
  const hasPhoto = messageId !== undefined;
  messageId ??= await renderCard(
    ctx,
    current,
    `${text}\nФото этого кадра недоступно.`,
    keyboard,
    current.display?.photo
      ? new InputFile(compactPhoto, "unavailable.png")
      : undefined,
  );
  current.activeGroup = { cards, messageId, key, peers, index, expanded };
  visitFor(ctx, current, "continue").view(image.id, {
    ...cardDetails(cards[index]),
    grouped: true,
    group_size: size,
    group_index: index + 1,
    media_available: hasPhoto,
  });
  current.notice = undefined;
}

async function nextGroupMember(current: Session): Promise<Card | undefined> {
  const group = current.individualGroup;
  if (!group) return;
  while (group.index < group.cards.length) {
    const card = group.cards[group.index];
    const detail = await monbooru.image(card.image.id).catch((error) => {
      if (!(error instanceof HttpError && error.status === 404)) throw error;
      return undefined;
    });
    if (
      !detail?.is_inbox || detail.sha256 !== card.image.sha256 ||
      !matchesRating(detail, current.rating) ||
      (!scorer && current.recommendation === "unavailable" &&
        hasSavedRecommendation(detail))
    ) {
      group.index++;
      continue;
    }
    const image = current.expiryOnly
      ? await monbooru.withSavedRecommendation(detail, current.rating)
      : {
        ...detail,
        recommended: detail.recommended ?? card.image.recommended,
      };
    group.index++;
    if (
      current.expiryOnly && !matchesExpiry(image, current, Date.now() + day)
    ) {
      continue;
    }
    const preview = card.preview ??
      await monbooru.still(image.id).catch(() => undefined);
    return {
      image,
      preview,
      score: card.score,
      groupPosition: `${group.index} из ${group.cards.length}`,
    };
  }
  current.individualGroup = undefined;
}

async function nextMainCard(current: Session): Promise<Card | undefined> {
  while (true) {
    const card = await loadCard(current);
    if (
      !card || (matchesRating(card.image, current.rating) &&
        !current.seenGroupMembers?.has(card.image.id))
    ) return card;
    current.before = card.image.id;
  }
}

function recordView(userId: number) {
  const viewedAt = inboxViewTime();
  if (savedFilters[userId]?.lastInboxView !== viewedAt) {
    saveFilters(userId, { lastInboxView: viewedAt });
  }
}

async function show(ctx: Context, current: Session) {
  const visit = visitFor(ctx, current, "next");
  // A failed Telegram upload can be retried with /next without losing the candidate.
  const card = current.pending ?? await nextGroupMember(current) ??
    await nextMainCard(current);
  if (!card) {
    await closeSelection(
      ctx,
      current,
      "exhausted",
      cardText(
        current,
        "Во входящих больше нет карточек по этому фильтру. /start обновит список.",
      ),
    );
    return;
  }
  current.pending = card;
  if (!card.groupPosition) {
    const group = await groupFor(card, current).catch(() => undefined);
    if (group) {
      await showGroup(ctx, current, group.cards, group.peers);
      current.pending = undefined;
      current.before = card.image.id;
      recordView(ctx.from!.id);
      return;
    }
  }
  await beginDisplay(
    ctx,
    current,
    card.groupPosition ? "group-individual" : "single",
  );
  const key = crypto.randomUUID().slice(0, 8);
  const keyboard = new InlineKeyboard()
    .text(labels.reject, `decision:reject:${key}`).text(
      labels.import,
      `decision:import:${key}`,
    ).row()
    .text(labels.reject_train, `decision:reject_train:${key}`).text(
      labels.import_train,
      `decision:import_train:${key}`,
    ).row()
    .text(labels.remove, `decision:remove:${key}`)
    .text("Почему?", `decision:explain:${key}`).row()
    .text(labels.skip, `decision:skip:${key}`);
  const text = cardText(current, caption(card));
  let messageId: number | undefined;
  const tryPhoto = (photo: Blob) =>
    renderCard(ctx, current, text, keyboard, photoInput(photo)).catch(
      (error) => {
        if (!mediaRejected(error)) throw error;
        return undefined;
      },
    );
  if (card.preview instanceof Blob) {
    messageId = await tryPhoto(card.preview);
    if (!messageId) {
      card.preview = await monbooru.still(card.image.id, true).catch(() =>
        undefined
      );
      if (card.preview) messageId = await tryPhoto(card.preview);
    }
  }
  let hasPhoto = messageId !== undefined;
  if (!messageId) {
    const thumbnail = card.preview instanceof Uint8Array
      ? card.preview
      : await monbooru.thumbnail(card.image.id).catch(() => undefined);
    hasPhoto = Boolean(thumbnail);
    messageId = thumbnail
      ? await renderCard(
        ctx,
        current,
        text,
        keyboard,
        new InputFile(thumbnail, "preview.jpg"),
      )
      : await renderCard(
        ctx,
        current,
        `${text}\nФото этого поста недоступно.`,
        new InlineKeyboard().text("Почему?", `decision:explain:${key}`)
          .text(labels.skip, `decision:skip:${key}`),
        current.display?.photo
          ? new InputFile(compactPhoto, "unavailable.png")
          : undefined,
      );
  }
  current.active = { card, messageId, key };
  current.notice = undefined;
  current.pending = undefined;
  if (!card.groupPosition) current.before = card.image.id;
  visit.view(card.image.id, {
    ...cardDetails(card),
    grouped: Boolean(card.groupPosition),
    media_available: hasPhoto,
  });
  recordView(ctx.from!.id);
}

if (learner && arena) {
  const commands = bot.errorBoundary(async ({ ctx, error }) => {
    const status = error instanceof HttpError ? error.status : undefined;
    console.warn("Ошибка запроса MonLearner", status ?? "");
    const text = status === 409
      ? "Состояние Арены изменилось. Обновите пару через /arena."
      : "Не удалось выполнить запрос. Повторите команду.";
    await ctx.reply(text).catch(() => {});
  });
  commands.command("arena", (ctx) => arena.start(ctx));
  commands.callbackQuery(
    /^arena:([a-z_]+):([a-f0-9-]+)$/,
    (ctx) => arena.handle(ctx, ctx.match[1], ctx.match[2]),
  );
  commands.command("health", async (ctx) => {
    const [health, sla] = await Promise.all([
      learner.deepHealth(),
      learner.slaStatus().catch(() => undefined),
    ]);
    await ctx.reply(formatHealth(health, sla).slice(0, 4096));
  });
  commands.command("sla", async (ctx) => {
    await ctx.reply(formatSla(await learner.slaStatus()).slice(0, 4096));
  });
}

bot.command("start", async (ctx) => {
  const current = await restartSelection(ctx, "start");
  const rating = ratings.find(([value]) => value === current.rating)![1];
  await ctx.reply(
    `Текущий режим\nRating · ${rating}\nРекомендация · ${
      recommendationLabels[current.recommendation]
    }\nОчередь · ${current.expiryOnly ? "Близко к удалению" : "Обычная"}`,
  );
  await show(ctx, current);
});

bot.command("next", async (ctx) => {
  const current = session(ctx.from!.id);
  if (current.active || current.activeGroup) {
    visitFor(ctx, current, "next").event("action", {
      action: "next",
      outcome: "card_active",
    });
    await ctx.reply("Решение или «Пропустить» доступны под текущей карточкой.");
    return;
  }
  await show(ctx, current);
});

bot.command("done", async (ctx) => {
  const current = sessions.get(ctx.from!.id);
  if (!current?.visit && !current?.display) {
    await ctx.reply("Нет активного захода. /start откроет входящие.");
    return;
  }
  await closeSelection(
    ctx,
    current,
    "done",
    "Заход завершён. /next продолжит просмотр.",
  );
});

bot.command("expiry", async (ctx) => {
  const { text } = await expirySummary(session(ctx.from!.id).rating);
  await ctx.reply(text);
});

bot.command("expiring", async (ctx) => {
  const userId = ctx.from!.id;
  const previous = session(userId);
  const current = await restartSelection(ctx, "expiry_filter", {
    expiryOnly: !previous.expiryOnly,
  });
  await ctx.reply(
    current.expiryOnly
      ? "Очередь ближайших к удалению · ближайшие 24 часа, сначала самые срочные. Фильтры rating и рекомендации сохранены."
      : "Обычная очередь. Фильтры rating и рекомендации сохранены.",
  );
  await show(ctx, current);
});

bot.command("reminders", async (ctx) => {
  const userId = ctx.from!.id;
  const reminders = !savedFilters[userId]?.reminders;
  saveFilters(userId, {
    reminders,
    lastInboxView: savedFilters[userId]?.lastInboxView ?? inboxViewTime(),
  });
  await ctx.reply(
    reminders
      ? "Напоминания включены. После 10:00 МСК бот пришлёт сводку по очистке, если есть срочные картинки в текущем rating. Бот также напомнит о разборе, когда во всём inbox streaming накопится 1000 новых картинок после последнего просмотра."
      : "Напоминания выключены.",
  );
});

bot.command("rating", async (ctx) => {
  if (sfwEnabled) {
    await ctx.reply("В режиме SFW доступны только изображения general.");
    return;
  }
  const keyboard = new InlineKeyboard();
  ratings.forEach(([value, label], index) => {
    keyboard.text(label, `rating:${value}`);
    if (index % 2 === 1) keyboard.row();
  });
  await ctx.reply("Какой rating показывать?", { reply_markup: keyboard });
});

bot.callbackQuery(/^rating:(.+)$/, async (ctx) => {
  const rating = ratings.find(([value]) => value === ctx.match[1])?.[0];
  if (!rating) {
    await ctx.answerCallbackQuery("Неизвестный фильтр");
    return;
  }
  if (sfwEnabled && rating !== "general") {
    await ctx.answerCallbackQuery(
      "В режиме SFW доступен только rating general.",
    );
    return;
  }
  await ctx.answerCallbackQuery();
  const current = await restartSelection(ctx, "rating_filter", { rating });
  await ctx.editMessageText(
    `Фильтр rating · ${ratings.find(([value]) => value === rating)![1]}`,
  );
  await show(ctx, current);
});

bot.command("recommendation", async (ctx) => {
  const current = session(ctx.from!.id);
  const keyboard = new InlineKeyboard();
  for (const [value, label] of Object.entries(recommendationLabels)) {
    keyboard.text(label, `recommendation:${value}`).row();
  }
  await ctx.reply(
    `Фильтр рекомендации · ${recommendationLabels[current.recommendation]}`,
    {
      reply_markup: keyboard,
    },
  );
});

bot.callbackQuery(
  /^recommendation:(all|recommended|uncertain|rejected|unavailable)$/,
  async (ctx) => {
    const recommendation = ctx.match[1] as Recommendation;
    await ctx.answerCallbackQuery();
    const current = await restartSelection(ctx, "recommendation_filter", {
      recommendation,
    });
    await ctx.editMessageText(
      `Фильтр рекомендации · ${recommendationLabels[recommendation]}`,
    );
    await show(ctx, current);
  },
);

bot.callbackQuery(
  /^group:(expand|rest|reject|reject_train|import|import_train|individual|skip|prev|next|preview):([a-f0-9]{8})$/,
  async (ctx) => {
    const current = sessions.get(ctx.from.id);
    const group = current?.activeGroup;
    const action = ctx.match[1] as
      | Exclude<Decision, "remove">
      | "expand"
      | "rest"
      | "individual"
      | "skip"
      | "prev"
      | "next"
      | "preview";
    const collapsedAction = action === "expand" || action === "rest";
    const allowed = action === "skip" ||
      (group?.expanded ? !collapsedAction : collapsedAction);
    if (
      !current || !group ||
      group.messageId !== ctx.callbackQuery.message?.message_id ||
      group.key !== ctx.match[2] || !allowed
    ) {
      current?.visit?.event("action", {
        action: "group_callback",
        outcome: "stale",
      });
      await ctx.answerCallbackQuery("Карточка группы устарела. Открой /start.");
      return;
    }
    await ctx.answerCallbackQuery();
    const visit = visitFor(ctx, current, "continue");
    visit.event("group_action", {
      ...cardDetails(group.cards[group.index]),
      action,
      group_size: group.cards.length,
      group_index: group.index + 1,
    });
    if (action === "expand") {
      const key = crypto.randomUUID().slice(0, 8);
      await ctx.editMessageReplyMarkup({
        reply_markup: expandedGroupKeyboard(
          group.cards.length,
          group.index,
          key,
        ),
      });
      current.activeGroup = { ...group, expanded: true, key };
      return;
    }
    if (action === "prev" || action === "next") {
      const index =
        (group.index + (action === "next" ? 1 : -1) + group.cards.length) %
        group.cards.length;
      await showGroup(ctx, current, group.cards, group.peers, index, true);
      return;
    }
    if (action === "preview") return;
    await clear(ctx, current);
    const seen = current.seenGroupMembers ??= new Set<number>();
    for (const { image } of group.cards) seen.add(image.id);
    if (action === "individual" || action === "skip") {
      if (action === "individual") {
        current.individualGroup = { cards: group.cards, index: 0 };
      }
      if (action === "skip") {
        for (const card of group.cards) {
          logDecision(ctx, visit, card, action, "skipped", true);
        }
      }
      current.notice = action === "individual"
        ? `Разбор по одному · ${group.cards.length}`
        : `Группа пропущена · ${group.cards.length}`;
      await show(ctx, current);
      return;
    }
    const plan = groupDecision(group.cards, action);
    current.individualGroup = { cards: plan.individual, index: 0 };
    let applied = 0;
    const warnings = new Map<DecisionWarning, number>();
    for await (
      const { card, outcome, warning } of applyGroupDecisions(monbooru, plan)
    ) {
      if (outcome === "applied") applied++;
      if (warning) warnings.set(warning, (warnings.get(warning) ?? 0) + 1);
      logDecision(ctx, visit, card, plan.decision, outcome, true, warning);
    }
    current.notice = [
      `${appliedLabel(plan.decision)} · ${applied} из ${plan.targets.length}`,
      ...Array.from(
        warnings,
        ([warning, count]) => `${warningLabels[warning]} · ${count}`,
      ),
    ].join("\n");
    await show(ctx, current);
  },
);

bot.callbackQuery(
  /^decision:(reject|reject_train|import|import_train|remove|skip|explain):([a-f0-9]{8})$/,
  async (ctx) => {
    const current = sessions.get(ctx.from.id);
    const active = current?.active;
    if (
      !current || !active ||
      active.messageId !== ctx.callbackQuery.message?.message_id ||
      active.key !== ctx.match[2]
    ) {
      current?.visit?.event("action", {
        action: "decision_callback",
        outcome: "stale",
      });
      await ctx.answerCallbackQuery("Карточка устарела. Открой /start.");
      return;
    }
    if (ctx.match[1] === "explain") {
      await ctx.answerCallbackQuery({
        text: explainScore(active.card.image, active.card.score),
        show_alert: true,
      });
      return;
    }
    const decision = ctx.match[1] as Decision | "skip";
    await ctx.answerCallbackQuery();
    const visit = visitFor(ctx, current, "continue");
    let outcome: Outcome = "skipped";
    let warning: DecisionWarning | undefined;
    if (decision !== "skip") {
      try {
        ({ outcome, warning } = await monbooru.decide(
          active.card.image,
          decision,
        ));
      } catch (error) {
        logDecision(ctx, visit, active.card, decision, "failed");
        throw error;
      }
    }
    const status = decision === "skip"
      ? "Пропущено"
      : outcome === "applied"
      ? appliedLabel(decision)
      : outcome === "unavailable"
      ? "Пост недоступен"
      : "Карточка уже изменилась";
    logDecision(ctx, visit, active.card, decision, outcome, false, warning);
    current.notice = warning ? `${status} · ${warningLabels[warning]}` : status;
    await clear(ctx, current);
    await show(ctx, current);
  },
);

bot.catch(async ({ ctx, error }) => {
  if (error instanceof SfwSelectionChanged) {
    await ctx.reply("Режим SFW изменился. /next обновит подборку.")
      .catch(() => {});
    return;
  }
  sessions.get(ctx.from!.id)?.visit?.event("error", {
    status: error instanceof HttpError
      ? error.status
      : error instanceof GrammyError
      ? error.error_code
      : undefined,
  });
  console.error(
    error instanceof HttpError ? error.message : "Ошибка обработки запроса",
  );
  await ctx.reply(
    error instanceof HttpError && error.message.startsWith("Rust-оценщик")
      ? "Не удалось получить рекомендации. Повтори через /next или смени фильтр через /recommendation."
      : "Не удалось выполнить действие. Повтори его или используй /next.",
  ).catch(() => {});
});

let stopAlerts: (() => void) | undefined;
const timers: ReturnType<typeof setInterval>[] = [];
function shutdown() {
  stopAlerts?.();
  void bot.stop().catch(() =>
    console.warn("Не удалось завершить опрос Telegram")
  );
}
Deno.addSignalListener("SIGINT", shutdown);
Deno.addSignalListener("SIGTERM", shutdown);
try {
  await bot.start({
    allowed_updates: ["message", "callback_query"],
    onStart: async () => {
      try {
        await bot.api.setMyCommands([
          {
            command: "start",
            description: "Начать просмотр с текущими фильтрами",
          },
          ...(learner
            ? [
              { command: "arena", description: "Сравнивать пары изображений" },
              {
                command: "health",
                description: "Сервисы, память и резервная копия",
              },
              { command: "sla", description: "Задержки и нарушения SLA" },
            ]
            : []),
          { command: "rating", description: "Выбрать рейтинг изображений" },
          { command: "expiry", description: "Посмотреть сроки очистки и доли" },
          {
            command: "expiring",
            description: "Переключить очередь ближайших к удалению",
          },
          {
            command: "reminders",
            description: "Включить или выключить напоминания",
          },
          {
            command: "recommendation",
            description: "Выбрать рекомендацию на импорт",
          },
          { command: "next", description: "Продолжить просмотр после сбоя" },
          {
            command: "done",
            description: "Завершить заход и показать статистику",
          },
        ], { scope: { type: "all_private_chats" } });
      } catch (error) {
        console.warn(
          "Не удалось обновить меню команд Telegram",
          error instanceof GrammyError ? error.error_code : "",
        );
      }
      if (learner) {
        stopAlerts = startAlertPoller({
          client: learner,
          intervalSeconds: pollSeconds,
          cooldownSeconds: cooldownMinutes * 60,
          userIds: allowedUsers.map(Number),
          send: (userId, text, signal) =>
            bot.api.sendMessage(
              userId,
              text.slice(0, 4096),
              { link_preview_options: { is_disabled: true } },
              // grammY types this as the Node abort-controller shim.
              signal as unknown as Parameters<typeof bot.api.sendMessage>[3],
            ),
        });
      }
      timers.push(setInterval(() => {
        finishIdleVisits();
        void sendExpiryReminders();
        void sendInboxReminders();
      }, 60_000));
      if (sfw) {
        timers.push(setInterval(() => {
          if (pendingDeletes.size) void pendingDeletes.retry();
          if (arena?.hasPendingDeletes) void arena.retryDeletes();
          if ((sessions.size || arena?.size) && !handlingUpdate.size) {
            void refreshSfw();
          }
        }, 5_000));
      }
      console.log("Monbot запущен");
    },
  });
} finally {
  stopAlerts?.();
  for (const timer of timers) clearInterval(timer);
  Deno.removeSignalListener("SIGINT", shutdown);
  Deno.removeSignalListener("SIGTERM", shutdown);
}
