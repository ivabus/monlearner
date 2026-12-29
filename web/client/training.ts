import type {
  Axes, BlindSpotCluster, ConceptAxis, ConceptAxisSearchResult, ConceptDiscoveryResult, ConceptExemplar,
  MapData, ModelCompareResult, ModelConfig, TasteConceptScore, TasteVocabularyResult, TrainingInfo, TrainingRequest, TrainingState,
} from "./contracts.js";
import { errorMessage } from "./dom.js";
import { HttpError, json, request } from "./api.js";
import { setXYNavigation } from "./map.js";
import { setupLossChart } from "./training-loss.js";
import { checkpointChanged, checkpointDate, onSfwChange, setActionLabel, setupModelReload } from "./ui.js";

const paths = { xy: "/api/training", import: "/api/training/import" };
const pollInterval = 1000;
let hasXY = true;
const number = new Intl.NumberFormat("ru", { maximumSignificantDigits: 5 });
const signed = new Intl.NumberFormat("ru", { maximumSignificantDigits: 5, signDisplay: "exceptZero" });
const correlation = new Intl.NumberFormat("ru", { minimumFractionDigits: 3, signDisplay: "exceptZero" });
const percent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });
const decimal = new Intl.NumberFormat("ru", { maximumFractionDigits: 3 });

function format(value: unknown, formatter = decimal) {
  return typeof value === "number" && Number.isFinite(value) ? formatter.format(value) : "—";
}

function record(value: unknown): Record<string, unknown> | undefined {
  if (value && typeof value === "object" && !Array.isArray(value)) return value as Record<string, unknown>;
}

function metricTable(headers: string[]) {
  const table = document.createElement("table");
  const header = table.createTHead().insertRow();
  for (const label of headers) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = label;
    header.append(th);
  }
  const body = table.createTBody();
  function add(label: string, cells: string[]) {
    const row = body.insertRow();
    const th = document.createElement("th");
    th.scope = "row";
    th.textContent = label;
    row.append(th);
    for (const cell of cells) row.insertCell().textContent = cell;
  }
  return { table, add };
}

function renderMetrics(summary: HTMLDetailsElement, model: TrainingInfo) {
  const { metrics, architecture } = model;
  const showXY = model.has_xy ?? hasXY;
  const isDirect = Boolean(architecture && /\bBCE\b/i.test(architecture));
  const output = summary.querySelector<HTMLElement>("[data-metrics]")!;
  output.replaceChildren();
  summary.hidden = true;
  const splits = [["validation", "Валидация"], ["train", "Обучение"], ["oof", "OOF"]].flatMap(([key, label]) => {
    const xy = metrics?.[`${key}_mae`];
    const values: Record<string, unknown> | undefined = metrics?.[key] ?? (xy ? { mae_x: xy.x, mae_y: xy.y } : undefined);
    return values && Object.keys(values).length ? [{ label, values }] : [];
  });
  if (!splits.length) return;

  const main = metricTable(["Метрика", ...splits.map(split => split.label)]);
  const rows: [string, string, Intl.NumberFormat?][] = [["Изображения", "images"]];
  if (showXY && !isDirect) rows.push(["MAE X", "mae_x"], ["MAE Y", "mae_y"]);
  if (!isDirect) rows.push(
    ["MAE", "mae"], ["RMSE", "rmse"], ["MedAE", "median_ae"],
    ["P90", "p90_ae"], ["R²", "r2"], ["Bias", "bias", correlation],
  );
  rows.push(
    ["Spearman (все)", "spearman"],
    ["Spearman (сыгравшие ≥1)", "compared_spearman"],
    ["Spearman (≥3 боёв)", "reliable_spearman"],
    ["Kendall (≥3 боёв)", "reliable_kendall"],
    ["NDCG@50 (≥3 боёв)", "reliable_ndcg_at_k"],
    ["Top-10% overlap", "top10_overlap", percent],
    ["Spearman внутри импорта", "pos_compared_spearman"],
    ["Spearman ≥3 внутри импорта", "pos_reliable_spearman"],
    ["Парная точность", "pairwise_accuracy", percent],
    ["Парная против якорей (Val)", "anchor_pairwise_accuracy", percent],
    ["Парная внутри фолда (OOF)", "within_fold_pairwise_accuracy", percent],
    ["Парная уверенные (|ΔElo|≥100)", "confident_pairwise_accuracy", percent],
    ["Парная внутри импорта", "pos_pairwise_accuracy", percent],
    ["Грубые инверсии (≥20% ранга)", "severe_inversion_rate", percent],
    ["Корреляция Rank ↔ Import (Spearman)", "rank_import_spearman"],
    ["Корреляция Rank ↔ Import (Pearson)", "rank_import_pearson"],
    ["Rank ↔ Import внутри импорта", "rank_import_pos_spearman"],
    ["Rank ↔ Import среди сыгравших", "rank_import_played_spearman"],
    ["ROC-AUC", "roc_auc"], ["AP", "average_precision"], ["BalAcc", "balanced_accuracy"],
    ["F1", "f1"], ["Precision", "precision"], ["Recall", "recall"],
  );
  if (isDirect) rows.push(["Специфичность", "specificity"]);
  rows.push(
    ["P@50", "precision_at_k"], ["NDCG@50 (импорт)", "ndcg_at_k"],
    ["В зоне сомнения", "uncertain_share", percent],
  );
  if (isDirect) {
    rows.push(
      ["Auto-Precision", "auto_precision"], ["Auto-Recall", "auto_recall"],
      ["Доля автоошибок", "auto_error_rate", percent],
    );
  } else {
    rows.push(
      ["Auto-Precision вне зоны сомнения", "auto_precision"],
      ["MAE сыгравших", "compared_mae"],
    );
  }
  for (const [label, key, formatter] of rows) {
    const cells = splits.map(({ values }) => {
      if (key.startsWith("rank_import_")) {
        const corr = record(values.rank_import_correlation);
        const sub = key.slice("rank_import_".length);
        return format(corr?.[sub], formatter);
      }
      if (key === "severe_inversion_rate") {
        const directPairs = record(values.pairwise_accuracy);
        const anchorPairs = record(values.anchor_pairwise_accuracy);
        const raw = directPairs?.severe_inversion_rate ?? anchorPairs?.severe_inversion_rate;
        return format(raw, formatter);
      }
      const value = values[key];
      if (key === "precision_at_k" || key === "ndcg_at_k" || key === "reliable_ndcg_at_k") {
        return format(record(value)?.["50"], formatter);
      }
      if (key.endsWith("pairwise_accuracy")) return format(record(value)?.accuracy ?? value, formatter);
      return format(value, formatter);
    });
    if (cells.some(cell => cell !== "—")) main.add(label, cells);
  }
  if (main.table.tBodies[0].rows.length) output.append(main.table);

  const columns = [
    ["N", "images"], ["MAE", "mae"], ["ROC-AUC", "roc_auc"], ["BalAcc", "balanced_accuracy"],
    ["Prec", "precision"], ["Rec", "recall"],
  ].filter(([, key]) => !isDirect || key !== "mae");
  const slices = metricTable(["Срез", ...columns.map(([label]) => label)]);
  for (const { label, values } of splits) {
    const ratings = record(values.by_rating);
    const groups = [["X > 0, Y > 0", showXY ? values.positive_xy : null], ...Object.entries(ratings ?? {})] as const;
    for (const [name, group] of groups) {
      const slice = record(group);
      if (!slice) continue;
      const cells = columns.map(([, key]) => format(slice[key]));
      if (cells.some(cell => cell !== "—")) slices.add(`${label} · ${name}`, cells);
    }
  }
  if (slices.table.tBodies[0].rows.length) {
    slices.table.createCaption().textContent = "Срезы по оценкам и рейтингу";
    output.append(slices.table);
  }
  summary.hidden = !output.childElementCount;
}

function element<Tag extends keyof HTMLElementTagNameMap>(tag: Tag, className: string, text?: string) {
  const node = document.createElement(tag);
  node.className = className;
  if (text) node.textContent = text;
  return node;
}

async function postConcepts<Result>(path: string, body: object, signal: AbortSignal): Promise<Result> {
  const response = await request(path, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body), signal, cache: "no-store",
  });
  return response.json();
}

function conceptOverview(data: ConceptDiscoveryResult) {
  const overview = element("div", "concept-overview");
  const { dino, siglip, xy, rating } = data.encoder_share;
  const contribution = element("div", "concept-contribution");
  const bar = element("div", "concept-bar");
  bar.setAttribute("aria-hidden", "true");
  for (const [label, share] of [["DINOv3", dino], ["SigLIP 2", siglip], ["X/Y", xy], ["Рейтинг", rating]] as const) {
    if (share == null || (!hasXY && label === "X/Y")) continue;
    const segment = document.createElement("span");
    segment.style.width = `${100 * Math.max(0, Math.min(1, share))}%`;
    bar.append(segment);
    contribution.append(element("span", "concept-key", `${label} ${format(share, percent)}`));
  }
  contribution.prepend(element("strong", "concept-caption", "Вклад в оценку"), bar);
  overview.append(contribution);
  for (const [label, value] of [
    ["Глобальность · R²", data.global_r2], ["Средний cos градиентов", data.mean_grad_cosine],
    ["Эффективный ранг", data.effective_rank], ["Изображения", data.analyzed],
  ] as const) {
    const stat = element("div", "concept-stat");
    stat.append(element("span", "concept-caption", label), element("strong", "concept-value", format(value)));
    overview.append(stat);
  }
  return overview;
}

type ConceptImage = ConceptExemplar | ConceptAxisSearchResult["results"][number];

function thumbnail(item: Pick<ConceptExemplar, "md5" | "image_id" | "gallery" | "preview_url" | "page">) {
  const { image_id, gallery, md5 } = item;
  const key = image_id && `${encodeURIComponent(image_id)}/${encodeURIComponent(md5)}`;
  const inGallery = gallery === "default" || gallery === "streaming";
  const path = inGallery ? "import-outliers" : "map";
  const query = inGallery ? `?gallery=${gallery}` : "";
  const preview = item.preview_url || (key && `/api/${path}/thumbnail/${key}${query}`);
  const page = item.page || (key && `/api/${path}/image/${key}${query}`) || preview;
  const label = image_id ? `#${image_id}` : md5.slice(0, 8);
  const tile = element("a", "concept-tile", label);
  tile.title = label;
  if (page) {
    tile.href = page;
    if (!["http:", "https:"].includes(tile.protocol)) tile.removeAttribute("href");
    tile.target = "_blank";
    tile.rel = "noopener noreferrer";
  }
  if (preview) {
    const image = new Image();
    image.loading = "lazy";
    image.alt = label;
    image.addEventListener("error", () => tile.replaceChildren(label), { once: true });
    image.src = preview;
    tile.replaceChildren(image);
  }
  return tile;
}

function thumbnails(items: ConceptImage[], projectionLabel = "Проекция") {
  const strip = element("div", "concept-strip");
  for (const item of items) {
    const tile = thumbnail(item);
    const detail = "similarity" in item
      ? `Сходство ${format(item.similarity)}`
      : [item.artist, `${projectionLabel} ${format(item.projection, correlation)}`, item.score != null && `Оценка ${format(item.score)}`]
        .filter(Boolean).join(" · ");
    tile.title = `${tile.title} · ${detail}`;
    strip.append(tile);
  }
  return strip;
}

function conceptDirection(axis: ConceptAxis, direction: 1 | -1, signal: AbortSignal) {
  const positive = direction === 1;
  const sign = positive ? "+" : "−";
  const side = element("div", "concept-direction");
  const tags = positive ? axis.positive_tags : axis.negative_tags;
  const heading = element("div", "concept-tags");
  heading.append(element("strong", "concept-sign", sign));
  if (axis.label_status === "verified_tags") {
    for (const tag of tags) {
      const badge = element("span", "concept-tag", tag.tag);
      badge.title = `Danbooru · ${tag.category} · +/−: ${tag.top_count}/${tag.bottom_count} · авторов: ${tag.artists} · log odds: ${format(tag.log_odds)}`;
      heading.append(badge);
    }
  }
  if (heading.childElementCount === 1) heading.append(positive ? "Положительный полюс" : "Отрицательный полюс");
  side.append(heading, thumbnails(positive ? axis.positive_exemplars : axis.negative_exemplars));

  const search = element("button", "concept-search", `Найти в streaming (${sign})`);
  search.type = "button";
  search.setAttribute("aria-label", `Найти в streaming (${sign}), ось ${axis.index}`);
  const status = element("p", "status");
  status.setAttribute("role", "status");
  const matches = element("div", "concept-matches");
  side.append(search, status, matches);
  if (!axis.steerable) {
    search.disabled = true;
    search.title = "Для этой оси поиск по изображениям недоступен.";
    return side;
  }
  search.addEventListener("click", async () => {
    search.disabled = true;
    matches.replaceChildren();
    status.dataset.error = "false";
    status.textContent = "Ищу изображения в streaming…";
    try {
      const data = await postConcepts<ConceptAxisSearchResult>("/api/concepts/search-axis", {
        axis_id: axis.axis_id, direction, gallery: "streaming", top_k: 24,
      }, signal);
      if (signal.aborted) return;
      if (!data.available || !data.results.length) {
        status.textContent = data.problem || "В streaming нет подходящих изображений.";
        return;
      }
      if (data.axis_id !== axis.axis_id || data.direction !== direction) throw new Error("Сервер вернул другую ось или направление.");
      status.textContent = `Найдено в streaming · ${format(data.results.length)}`;
      matches.append(thumbnails(data.results));
    } catch (error) {
      if (signal.aborted) return;
      status.dataset.error = "true";
      status.textContent = errorMessage(error);
    } finally {
      search.disabled = false;
    }
  });
  return side;
}

function conceptAxis(axis: ConceptAxis, signal: AbortSignal) {
  const card = element("section", "concept-axis");
  const header = element("div", "concept-header");
  header.append(
    element("h3", "concept-title", `Ось ${axis.index}`),
    element("span", "concept-badge", axis.label_status === "visual_only" ? "Только визуальный кластер" : "Проверенные теги Danbooru"),
    element("span", "concept-stat", `Доля дисперсии ${format(axis.variance_ratio, percent)}`),
    element("span", "concept-stat", `Spearman с оценкой ${format(axis.score_corr, correlation)}`),
    element("span", "concept-stat", `DINOv3 ${format(axis.dino_share, percent)} · SigLIP 2 ${format(axis.siglip_share, percent)}`),
  );
  card.append(header, conceptDirection(axis, 1, signal), conceptDirection(axis, -1, signal));
  return card;
}

function blindSpots(clusters: BlindSpotCluster[]) {
  const section = element("section", "concept-blind-spots");
  section.append(element("h3", "concept-title", "Слепые пятна модели"));
  const replicated = clusters.filter(cluster => cluster.replicated);
  if (!replicated.length) section.append(element("p", "plot-hint", "Нет подтверждённых кластеров ошибок."));
  for (const cluster of replicated) {
    const card = element("div", "concept-cluster");
    const header = element("div", "concept-header");
    header.append(
      element("strong", "concept-title", `Кластер ${cluster.cluster_id}`),
      element("span", "concept-stat", `Изображения · ${format(cluster.count)}`),
      element("span", "concept-stat", `MAE ${format(cluster.mae)} · общая MAE ${format(cluster.overall_mae)}`),
      element("span", "concept-stat", `Смещение ${format(cluster.signed_bias, correlation)}`),
    );
    if (cluster.eval_mae != null) {
      header.append(element("span", "concept-stat", `Проверка · MAE ${format(cluster.eval_mae)} · смещение ${format(cluster.eval_bias, correlation)}`));
    }
    card.append(header, thumbnails(cluster.exemplars, "Ошибка"));
    section.append(card);
  }
  return section;
}

type TrainingAxes = Axes | [string, string];

function setupModelConcepts(panel: HTMLElement) {
  const axis = panel.querySelector<HTMLSelectElement>("[data-concept-axis]")!;
  const discover = panel.querySelector<HTMLButtonElement>("[data-discover-concepts]")!;
  const status = panel.querySelector<HTMLElement>("[data-concept-status]")!;
  const results = panel.querySelector<HTMLElement>("#concept-results")!;
  function updateAxes(axes: TrainingAxes) {
    const [x, y] = Array.isArray(axes) ? axes : [axes.x, axes.y];
    for (const option of axis.options) {
      if (option.value === "x") option.textContent = `X · ${x}`;
      if (option.value === "y") option.textContent = `Y · ${y}`;
      if (option.value === "x-y") option.textContent = `X − Y · ${x} − ${y}`;
    }
  }
  // All searches belong to the discovery that supplied their axis IDs.
  let session: AbortController | undefined;
  function clear() {
    session?.abort();
    session = undefined;
    discover.disabled = false;
    results.hidden = true;
    results.replaceChildren();
    status.textContent = "";
    status.dataset.error = "false";
  }
  onSfwChange(clear);
  window.addEventListener("pagehide", clear);
  axis.addEventListener("change", clear);
  discover.addEventListener("click", async () => {
    clear();
    const controller = session = new AbortController();
    const { signal } = controller;
    discover.disabled = true;
    status.textContent = "Извлекаю оси и проверяю кластеры ошибок…";
    try {
      const data = await postConcepts<ConceptDiscoveryResult>("/api/concepts/discover", {
        head: axis.value === "import" ? "import" : "xy", axis: axis.value, n_axes: 12,
      }, signal);
      if (signal.aborted) return;
      if (!data.available) {
        status.textContent = data.problem || "Анализ модели пока недоступен.";
        return;
      }
      status.textContent = data.axes.length ? `Найдено осей · ${data.axes.length}` : "Устойчивых осей не найдено.";
      results.replaceChildren(conceptOverview(data), ...data.axes.map(item => conceptAxis(item, signal)), blindSpots(data.blind_spots));
      results.hidden = false;
    } catch (error) {
      if (signal.aborted) return;
      status.dataset.error = "true";
      status.textContent = `Не удалось извлечь концепты. ${errorMessage(error)}`;
    } finally {
      if (session === controller) discover.disabled = false;
    }
  });
  return { clear, updateAxes };
}

function tasteRow(concept: TasteConceptScore) {
  const row = document.createElement("tr");
  const label = document.createElement("th");
  label.scope = "row";
  label.textContent = `${concept.positive} ↔ ${concept.negative}`;
  const support = document.createElement("small");
  support.textContent = `Изображений · ${concept.support.toLocaleString("ru")}`;
  label.append(support);
  row.append(label);
  for (const value of hasXY ? [concept.x_corr, concept.y_corr, concept.import_corr] : [concept.import_corr]) {
    const cell = row.insertCell();
    if (value == null || !Number.isFinite(value)) {
      cell.textContent = "—";
      continue;
    }
    const bar = document.createElement("span");
    bar.className = "taste-bar";
    bar.setAttribute("aria-hidden", "true");
    bar.dataset.negative = String(value < 0);
    bar.style.setProperty("--extent", `${Math.min(1, Math.abs(value)) * 50}%`);
    cell.append(bar, correlation.format(value));
  }
  return row;
}

function setupTasteVocabulary(panel: HTMLElement) {
  const analyze = panel.querySelector<HTMLButtonElement>("[data-analyze-taste]")!;
  const status = panel.querySelector<HTMLElement>("[data-taste-status]")!;
  const results = panel.querySelector<HTMLElement>("#taste-results")!;
  const body = results.querySelector("tbody")!;
  let pending: AbortController | undefined;

  function clear() {
    pending?.abort();
    pending = undefined;
    analyze.disabled = false;
    status.dataset.error = "false";
    status.textContent = "";
    results.hidden = true;
    body.replaceChildren();
  }

  onSfwChange(clear);
  analyze.addEventListener("click", async () => {
    clear();
    const controller = pending = new AbortController();
    analyze.disabled = true;
    status.textContent = "Сопоставляю понятия с оценками…";
    try {
      const response = await request("/api/search/taste-vocabulary", { signal: controller.signal, cache: "no-store" });
      const data: TasteVocabularyResult = await response.json();
      if (controller.signal.aborted) return;
      if (!data.available) {
        status.textContent = "Анализ недоступен. " + (data.problem || "Проверьте, что модель SigLIP 2 доступна локально.");
        return;
      }
      if (!data.concepts.length) {
        status.textContent = "Недостаточно данных для анализа понятий.";
        return;
      }
      body.replaceChildren(...data.concepts.map(tasteRow));
      status.textContent = `Изображений в анализе · ${data.coverage.toLocaleString("ru")}`;
      results.hidden = false;
    } catch (error) {
      if (controller.signal.aborted) return;
      status.dataset.error = "true";
      status.textContent = `Не удалось выполнить анализ. ${errorMessage(error)}`;
    } finally {
      if (pending === controller) {
        pending = undefined;
        analyze.disabled = false;
      }
    }
  });
  return clear;
}

async function renderChanges(output: HTMLElement, data: ModelCompareResult, signal: AbortSignal) {
  const grid = element("div", "comparison-grid");
  const seen = new Set<string>();
  const missing = new Map<string, HTMLAnchorElement>();
  let flips = 0;
  const crossings = data.top_flips?.filter(item => item.flip) ?? [];
  for (const item of [...crossings, ...data.top_movers]) {
    const md5 = item.md5.toLowerCase();
    if (seen.has(md5) || (item.flip && flips >= 4)) continue;
    seen.add(md5);
    const card = element("figure", "comparison-card");
    const caption = element("figcaption", "comparison-scores");
    if (item.flip) {
      flips++;
      const badge = element("strong", "comparison-flip", item.flip === 1 ? "+импорт" : "−отклонить");
      badge.dataset.flip = String(item.flip);
      caption.append(badge);
    }
    caption.append(
      element("span", "", `${format(item.active_score, number)} → ${format(item.candidate_score, number)}`),
      element("strong", "", `Δ ${format(item.delta, signed)}`),
    );
    const tile = thumbnail(item);
    if (!item.preview_url && !item.image_id) missing.set(md5, tile);
    card.append(tile, caption);
    grid.append(card);
    if (seen.size === 8) break;
  }
  if (seen.size) output.prepend(element("p", "plot-hint", "Оценки · активная → кандидат"), grid);

  // X/Y checkpoints store only hashes. Resolve them through the SFW-filtered ratings map.
  if (!missing.size) return;
  try {
    const response = await request("/api/map", { signal, cache: "no-store" });
    const { ratings }: MapData = await response.json();
    if (signal.aborted) return;
    for (const row of ratings) missing.get(row.md5.toLowerCase())?.replaceWith(thumbnail(row));
  } catch {
    // Keep the hash and scores when thumbnails are unavailable.
  }
}

function renderComparison(output: HTMLElement, data: ModelCompareResult, signal: AbortSignal) {
  function table(title: string, label: string) {
    const table = document.createElement("table");
    table.style.cssText = "width:100%;border-spacing:0 6px;text-align:right";
    table.createCaption().textContent = title;
    const row = table.createTHead().insertRow();
    for (const text of [label, "Активная", ".trained/", "Δ"]) {
      const th = document.createElement("th");
      th.scope = "col";
      th.textContent = text;
      row.append(th);
    }
    row.cells[0].style.textAlign = "left";
    const body = table.createTBody();
    output.append(table);
    return (name: string, active: number | null, candidate: number | null, delta: number | null) => {
      const row = body.insertRow();
      const key = row.insertCell();
      key.style.cssText = "text-align:left;overflow-wrap:anywhere";
      key.textContent = name;
      for (const score of [active, candidate]) row.insertCell().textContent = score == null ? "—" : number.format(score);
      row.insertCell().textContent = delta == null ? "—" : signed.format(delta);
      return key;
    };
  }
  const metrics = new Set([...Object.keys(data.active_metrics), ...Object.keys(data.candidate_metrics), ...Object.keys(data.delta_metrics)]);
  if (metrics.size) {
    const add = table("Метрики · Δ = кандидат − активная", "Метрика");
    for (const key of metrics) add(key, data.active_metrics[key], data.candidate_metrics[key], data.delta_metrics[key]);
  }
  const flips = data.threshold_flips;
  if (flips) {
    const summary = document.createElement("p");
    summary.textContent = `Порог пересекли ${flips.total} · в рекомендации ${flips.to_recommended} · из рекомендаций ${flips.to_rejected}`;
    output.append(summary);
  }
  if (data.top_movers.length) {
    const add = table(data.kind === "xy" ? "Наибольший сдвиг по одной из осей" : "Наибольшие изменения оценки", "Изображение");
    for (const item of data.top_movers) {
      const label = item.image_id ? `#${item.image_id}` : item.md5.slice(0, 10);
      add(label, item.active_score, item.candidate_score, item.delta).title = item.md5;
    }
  }
  return renderChanges(output, data, signal);
}

const idle: Partial<Record<TrainingState["status"], string>> = { idle: "Можно запустить обучение.", unavailable: "Обучение недоступно для текущего запуска сервера." };

function setupJob(card: HTMLElement, onActivate: () => Promise<unknown>) {
  const action = card.querySelector<HTMLButtonElement>("button[data-start]")!;
  const activate = card.querySelector<HTMLButtonElement>("button[data-activate]")!;
  const activationStatus = card.querySelector<HTMLElement>("[data-activation-status]")!;
  const compare = card.querySelector<HTMLButtonElement>("button[data-compare]")!;
  const comparison = card.querySelector<HTMLElement>("[data-comparison]")!;
  const comparisonStatus = card.querySelector<HTMLElement>("[data-comparison-status]")!;
  const comparisonResults = card.querySelector<HTMLElement>("[data-comparison-results]")!;
  const epochs = Array.from(card.querySelectorAll<HTMLInputElement>("[data-epochs]"));
  const learningRate = card.querySelector<HTMLInputElement>("[data-learning-rate]");
  const importFields = (["pairwise_weight", "dropout", "played_weight", "unplayed_weight", "batch_size", "ensemble_size"] as const).flatMap(key => {
    const input = card.querySelector<HTMLInputElement>(`[data-${key.replaceAll("_", "-")}]`);
    return input ? [{ key, input }] : [];
  });
  const offline = card.querySelector<HTMLInputElement>("input[data-offline]");
  const noOof = card.querySelector<HTMLInputElement>("input[data-no-oof]");
  const tuneThreshold = card.querySelector<HTMLInputElement>("input[data-tune-threshold]");
  const external = card.querySelector<HTMLInputElement>("input[data-external-embeddings]")!;
  const info = card.querySelector<HTMLElement>(".model-info")!;
  const metrics = card.querySelector<HTMLDetailsElement>(".metrics-summary")!;
  const status = card.querySelector<HTMLElement>("[data-status]")!;
  const log = card.querySelector<HTMLElement>("[data-log]")!;
  const details = card.querySelector<HTMLDetailsElement>("[data-journal]")!;
  const chart = card.querySelector<HTMLElement>("[data-loss]");
  const showLoss = chart ? setupLossChart(chart) : undefined;
  const kind = card.dataset.training === "import" ? "import" : "xy";
  const path = paths[kind];
  let busy = false;
  let running = false;
  let trainedAvailable = false;
  let capabilities: TrainingInfo = {};
  let tuneThresholdChoice: boolean | undefined;
  let timer: number | undefined;
  let retryDelay = 0;
  let infoText = "";
  let comparisonRequest: AbortController | null = null;
  let comparedRevision: string | null = null;
  let pairwiseRun: { id: string | null; enabled: boolean } | undefined;

  function hideComparison() {
    comparisonRequest?.abort();
    comparisonRequest = null;
    comparedRevision = null;
    comparison.hidden = true;
    comparisonResults.replaceChildren();
    comparisonStatus.textContent = "";
    compare.setAttribute("aria-expanded", "false");
    setActionLabel(compare, "Сравнить с активной");
  }

  async function loadComparison(signal: AbortSignal): Promise<ModelCompareResult> {
    const response = await request(`/api/models/compare?kind=${kind}`, { signal, cache: "no-store" });
    return response.json();
  }

  onSfwChange(hideComparison);
  window.addEventListener("pagehide", hideComparison);
  compare.addEventListener("click", async () => {
    if (!comparison.hidden) return hideComparison();
    if (busy || running || !trainedAvailable) return;
    const controller = new AbortController();
    comparisonRequest = controller;
    compare.setAttribute("aria-expanded", "true");
    setActionLabel(compare, "Скрыть сравнение");
    comparison.hidden = false;
    comparisonStatus.dataset.error = "false";
    comparisonStatus.textContent = "Сравниваю прогнозы моделей…";
    try {
      const data = await loadComparison(controller.signal);
      if (controller.signal.aborted) return;
      comparedRevision = data.candidate_revision;
      if (!data.available) {
        comparisonStatus.textContent = data.problem || "Сравнение пока недоступно.";
        return;
      }
      const active = data.active_revision?.slice(0, 12) ?? "—";
      const candidate = data.candidate_revision?.slice(0, 12) ?? "—";
      comparisonStatus.textContent = `Сравнено изображений — ${data.compared} · ${active} → ${candidate}`;
      await renderComparison(comparisonResults, data, controller.signal);
    } catch (error) {
      if (controller.signal.aborted) return;
      comparisonStatus.dataset.error = "true";
      comparisonStatus.textContent = errorMessage(error);
    } finally {
      if (comparisonRequest === controller) comparisonRequest = null;
    }
  });

  function showInfo(model: TrainingInfo & { axes?: TrainingAxes }, logPath?: string) {
    const fingerprint = JSON.stringify([model, logPath]);
    if (fingerprint === infoText) return;
    infoText = fingerprint;
    for (const { key, input } of importFields) {
      if (key === "batch_size") input.placeholder = String(model.default_batch_size ?? 256);
      if (key === "ensemble_size") {
        input.placeholder = String(model.default_ensemble_size ?? 5);
        input.defaultValue = input.placeholder;
      }
    }
    if (kind === "xy" && model.axes) concepts.updateAxes(model.axes);
    renderMetrics(metrics, model);
    const fields: [string, string | null | undefined, (string | null)?][] = [
      ["Активная модель", [model.checkpoint, model.encoder].filter(Boolean).join(" · ") || "Не загружена"],
      ["Тип модели", model.model_type ?? "—"],
      ["ID ревизии", model.revision?.slice(0, 12) || "—", model.revision],
      ["Дата обучения", checkpointDate(model.trained_at)],
      ["Активирован", checkpointDate(model.activated_at)],
      ["Архитектура", model.architecture],
      ["Выход обучения", model.output],
      ["Полный журнал", logPath],
      [
        "Активация",
        model.trained_available
          ? (kind === "xy"
            ? "Обученный чекпойнт X/Y готов — сначала активируйте его и переобучите рекомендатель, затем нажмите «Загрузить модели»."
            : "Обученный чекпойнт готов — нажмите «Активировать обученную модель» или «Загрузить модели».")
          : "Кнопка «Загрузить модели» активирует обученные чекпойнты и раскатывает их на рантайм.",
      ],
    ];
    info.replaceChildren(...fields.filter(([, value]) => value).flatMap(([label, value, title]) => {
      const term = document.createElement("dt");
      const description = document.createElement("dd");
      term.textContent = label;
      description.textContent = value ?? null;
      if (title) description.title = title;
      return [term, description];
    }));
  }

  function syncThreshold() {
    if (!tuneThreshold) return;
    const available = !!capabilities.supports_tune_threshold && !noOof?.checked;
    tuneThreshold.disabled = action.disabled || !available;
    tuneThreshold.checked = available && (tuneThresholdChoice ?? capabilities.default_tune_threshold ?? true);
  }

  function disableControls(disabled: boolean, disableCompare = disabled) {
    action.disabled = disabled;
    activate.hidden = !trainedAvailable;
    activate.disabled = disabled || !trainedAvailable;
    compare.hidden = !trainedAvailable;
    compare.disabled = disableCompare || !trainedAvailable;
    for (const field of epochs) field.disabled = disabled || !capabilities.supports_epochs;
    if (learningRate) learningRate.disabled = disabled || !capabilities.supports_learning_rate;
    for (const { key, input } of importFields) {
      input.disabled = disabled || !capabilities[`supports_${key}`];
    }
    if (offline) offline.disabled = disabled;
    if (noOof) noOof.disabled = disabled || !capabilities.supports_no_oof;
    syncThreshold();
    external.disabled = disabled || !capabilities.supports_external_embeddings || !!offline?.checked;
  }

  async function check(start = false) {
    if (card.hidden || busy || (start && action.disabled)) return;
    const hyperparameters: TrainingRequest = {};
    if (start) {
      if (capabilities.supports_epochs) {
        for (const field of epochs) {
          if (!field.reportValidity()) return;
          const key = field.dataset.epochs as "epochs" | "epochs_x" | "epochs_y";
          if (field.value) hyperparameters[key] = field.valueAsNumber;
        }
      }
      if (learningRate && capabilities.supports_learning_rate) {
        learningRate.setCustomValidity(learningRate.value && learningRate.valueAsNumber <= 0
          ? "Learning rate должен быть больше нуля."
          : "");
        if (!learningRate.reportValidity()) return;
        if (learningRate.value) hyperparameters.learning_rate = learningRate.valueAsNumber;
      }
      for (const { key, input } of importFields) {
        if (!capabilities[`supports_${key}`]) continue;
        if (key === "dropout") {
          const value = input.valueAsNumber;
          input.setCustomValidity(input.value && !(value >= 0 && value < 1)
            ? "Dropout должен быть не меньше нуля и меньше единицы."
            : "");
        }
        if (key === "unplayed_weight") {
          input.setCustomValidity(input.value && input.valueAsNumber <= 0 ? "Вес несыгравших должен быть больше нуля." : "");
        }
        if (!input.reportValidity()) return;
        if (input.value) hyperparameters[key] = input.valueAsNumber;
      }
    }
    clearTimeout(timer);
    hideComparison();
    if (start) activationStatus.textContent = "";
    busy = true;
    disableControls(true);
    try {
      const body: TrainingRequest | undefined = start
        ? {
          ...hyperparameters,
          ...(capabilities.supports_no_oof && noOof?.checked && { no_oof: noOof.checked }),
          ...(capabilities.supports_tune_threshold && tuneThreshold && { tune_threshold: tuneThreshold.checked }),
          ...(offline?.checked && { offline: true }),
          ...(capabilities.supports_external_embeddings && external.checked && !offline?.checked && { external_embeddings: true }),
        }
        : undefined;
      const data = await json<TrainingState>(path, body);
      capabilities = data.info ?? {};
      trainedAvailable = capabilities.trained_available === true;
      showInfo(capabilities, data.log_path);
      running = data.status === "running";
      disableControls(running || data.status === "unavailable", running);
      status.dataset.error = String(data.status === "failed");
      status.textContent = data.message || idle[data.status] || "Обучение завершено.";
      if (start && kind === "import") {
        pairwiseRun = { id: data.run_id, enabled: (hyperparameters.pairwise_weight ?? 0.25) > 0 };
      }
      showLoss?.(data, pairwiseRun?.id === data.run_id ? pairwiseRun.enabled : undefined);
      const text = data.log.join("\n");
      if (text !== log.textContent) {
        const atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 4;
        log.textContent = text;
        if (atEnd) log.scrollTop = log.scrollHeight;
      }
      details.hidden = !data.log.length;
      if (data.status === "failed" && data.log.length) details.open = true;
      retryDelay = 0;
    } catch (error) {
      status.dataset.error = "true";
      status.textContent = errorMessage(error);
      // A lost Start response may hide a running job. Only retry the status GET.
      const reconcile = !start || !(error instanceof HttpError) || error.status >= 500 ||
        error.status === 408 || error.status === 409;
      if (reconcile) retryDelay = Math.min(30_000, retryDelay * 2 || pollInterval);
      disableControls(reconcile);
    } finally {
      busy = false;
      if (running || retryDelay) timer = setTimeout(check, retryDelay || pollInterval);
    }
  }

  action.addEventListener("click", () => check(true));
  activate.addEventListener("click", async () => {
    if (busy || running || !trainedAvailable) return;
    busy = true;
    disableControls(true);
    activationStatus.dataset.error = "false";
    activationStatus.textContent = "";
    let lookup: AbortController | undefined;
    let submitted = false;
    try {
      let revision = capabilities.candidate_revision ?? comparedRevision;
      if (!revision) {
        hideComparison();
        lookup = comparisonRequest = new AbortController();
        activationStatus.textContent = "Проверяю ревизию кандидата…";
        const data = await loadComparison(lookup.signal);
        lookup.signal.throwIfAborted();
        revision = data.candidate_revision;
        if (!revision) throw new Error(data.problem || "Не удалось определить ревизию кандидата.");
        activationStatus.textContent = "";
      }
      const name = kind === "xy" ? "модели X/Y" : "рекомендателя";
      if (!window.confirm(`Заменить активный чекпойнт ${name} на кандидата ${revision.slice(0, 12)}?`)) return;
      hideComparison();
      activationStatus.textContent = "Активирую обученный чекпойнт…";
      submitted = true;
      await json("/api/training/activate", { kind, expected_revision: revision });
      activationStatus.textContent = "Обученная модель активирована локально.";
    } catch (error) {
      if (!submitted && lookup?.signal.aborted) {
        activationStatus.textContent = "";
        return;
      }
      activationStatus.dataset.error = "true";
      activationStatus.textContent = errorMessage(error);
    } finally {
      if (comparisonRequest === lookup) comparisonRequest = null;
      busy = false;
      // Promotion can update the worker before a later step fails.
      if (submitted) await Promise.all([checkpointChanged(), onActivate()]);
      else disableControls(false);
    }
  });
  learningRate?.addEventListener("input", () => learningRate.setCustomValidity(""));
  noOof?.addEventListener("change", syncThreshold);
  tuneThreshold?.addEventListener("change", () => { tuneThresholdChoice = tuneThreshold.checked; });
  for (const { input } of importFields) input.addEventListener("input", () => input.setCustomValidity(""));
  card.addEventListener("invalid", () => {
    card.querySelector<HTMLDetailsElement>(".training-options")!.open = true;
  }, true);
  offline?.addEventListener("change", () => {
    external.disabled = busy || running || !capabilities.supports_external_embeddings || offline.checked;
  });
  return check;
}

const concepts = setupModelConcepts(document.querySelector<HTMLElement>("[data-model-concepts]")!);
const clearTaste = setupTasteVocabulary(document.querySelector<HTMLElement>("[data-taste-vocabulary]")!);
const importCard = document.querySelector<HTMLElement>('[data-training="import"]')!;
const xyCard = document.querySelector<HTMLElement>('[data-training="xy"]')!;
const checkImport = setupJob(importCard, refreshModels);
const checkXY = setupJob(xyCard, refreshModels);

async function refreshCapabilities() {
  const config = await json<ModelConfig>("/api/config").catch(() => null);
  hasXY = config ? (config.has_xy ?? config.active_import?.has_xy) !== false : hasXY;
  setXYNavigation(hasXY);
  xyCard.hidden = !hasXY;
  importCard.style.gridColumn = hasXY ? "" : "1 / -1";
  for (const header of document.querySelectorAll<HTMLElement>("[data-taste-xy]")) header.hidden = !hasXY;
  const axis = document.querySelector<HTMLSelectElement>("[data-concept-axis]")!;
  for (const option of axis.options) {
    if (option.value !== "import") option.hidden = option.disabled = !hasXY;
  }
  if (!hasXY) axis.value = "import";
  if (config?.axes) concepts.updateAxes(config.axes);
  if (hasXY) await checkXY();
}

async function refreshModels() {
  concepts.clear();
  clearTaste();
  // Rank / Import can be trained before either checkpoint exists.
  await Promise.all([checkImport(), refreshCapabilities()]);
}
window.addEventListener("pageshow", event => { if (event.persisted) void refreshModels(); });
setupModelReload(refreshModels);
void refreshModels();
