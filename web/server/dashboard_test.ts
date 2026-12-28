import assert from "node:assert/strict";
import { join } from "node:path";
import { ArenaStore } from "./arena-storage.ts";
import { buildDashboard } from "./dashboard.ts";
import type { Inference } from "./inference.ts";
import type { Monbooru } from "./monbooru.ts";
import { ImportReviews, Ratings } from "./storage.ts";

const md5 = (n: number) => n.toString(16).padStart(32, "0");
const sha = (n: number) => n.toString(16).padStart(64, "0");

Deno.test("dashboard computes coverage, match depth, graph chains, 14d activity, and strict SFW filtering", async () => {
  const dir = Deno.makeTempDirSync({ prefix: "monlearner-dash-" });
  try {
    const arenaStore = new ArenaStore(join(dir, "arena"));
    arenaStore.upsertItems([
      { image_id: "1", md5: md5(1), sha256: sha(1), gallery: "default", source: "import_dataset", rating: "general", label: 1, phash: "0123456789abcdef", init_elo: 1500 },
      { image_id: "2", md5: md5(2), sha256: sha(2), gallery: "default", source: "import_dataset", rating: "general", label: 1, phash: "fedcba9876543210", init_elo: 1500 },
      { image_id: "3", md5: md5(3), sha256: sha(3), gallery: "streaming", source: "inbox", rating: "general", label: null, phash: "", init_elo: 1500 },
      { image_id: "4", md5: md5(4), sha256: sha(4), gallery: "default", source: "import_dataset", rating: "explicit", label: 0, phash: "", init_elo: 1500 },
      { image_id: "5", md5: md5(5), sha256: sha(5), gallery: "default", source: "import_dataset", rating: "explicit", label: 1, phash: "", init_elo: 1500 },
    ]);
    arenaStore.recordVote({ leftMd5: md5(1), rightMd5: md5(2), outcome: "left", mode: "mixed" });
    arenaStore.recordVote({ leftMd5: md5(4), rightMd5: md5(5), outcome: "right", mode: "mixed" });

    const ratings = new Ratings(join(dir, "ratings"));
    const now = new Date().toISOString();
    ratings.saveOne({ image_id: "1", md5: md5(1), x: 5, y: 7, timestamp: now, phash: "0123456789abcdef" });
    ratings.saveOne({ image_id: "2", md5: md5(2), x: -2, y: 3, timestamp: now, phash: "" });

    const reviews = new ImportReviews(join(dir, "reviews.sqlite3"));
    reviews.recordReviewEvent("visit-1", "decision_saved", { md5: md5(3), action: "import" });

    const fakeWorker = {
      info: () =>
        Promise.resolve({
          xy: {
            revision: "xyrev12345678",
            encoder_name: "fusion-v03",
            image_size: 384,
            fusion: true,
            backbone: "fusion-v03",
            axes: { x: "Стиль", y: "Качество" },
            oof_available: true,
            threshold: null,
            uncertainty: null,
            metrics: { oof_mae: { x: 1.12, y: 1.34 }, train_mae: { x: 0.8, y: 0.9 } },
          },
          import: {
            revision: "imprev98765432",
            import_mode: "regression",
            import_architecture: "xy-style-import-regressor-v1",
            encoder_name: "fusion-v03",
            image_size: 384,
            fusion: true,
            backbone: "fusion-v03",
            axes: { x: "Стиль", y: "Качество" },
            oof_available: false,
            threshold: 0.25,
            uncertainty: [-1.2, 1.8],
            metrics: {
              validation: { roc_auc: 0.912, balanced_accuracy: 0.84, spearman: 0.81, mae: 2.4, auto_precision: 0.95, precision_at_k: { "50": 1.0 } },
              train: { pairwise_accuracy: { accuracy: 0.88 }, spearman: 0.85, roc_auc: 0.94 },
            },
          },
        }),
      cachedInfo: () => undefined,
      metrics: () => ({ queued: { interactive: 0, background: 1 }, operations: {} }),
    } as unknown as Inference;

    const fakeMonbooru = {
      search: (gallery: string) => Promise.resolve({ total: gallery === "default" ? 120 : 45, results: [] }),
    } as unknown as Monbooru;

    let sfw = false;
    const deps = {
      arenaStore,
      ratings,
      reviews,
      worker: fakeWorker,
      getMonbooru: () => fakeMonbooru,
      getSource: () => ({ url: "http://127.0.0.1:8455", gallery: "", token: "tok", query: "", axes: { x: "Стиль", y: "Качество" } }),
      galleries: ["default", "streaming"],
      device: "mps",
      scorerConfigured: true,
      monembeddb: () => ({ url: "http://127.0.0.1:18458" }),
      candidates: { xy: join(dir, "missing-xy.pt"), import: join(dir, "missing-imp.pt") },
      isSfw: () => sfw,
    };

    const full = await buildDashboard(deps);
    assert.equal(full.sfw, false);
    assert.equal(full.arena.pool, 5);
    assert.equal(full.arena.compared, 4);
    assert.equal(full.arena.compared_pct, 80);
    assert.equal(full.arena.active_matches, 2);
    assert.equal(full.arena.graph.components, 2);
    assert.equal(full.arena.graph.isolated_pairs, 2);
    assert.deepEqual(full.arena.match_depth.map((b) => b.count), [1, 4, 0, 0, 0]);
    assert.equal(full.annotations.total, 2);
    assert.equal(full.annotations.with_phash, 1);
    assert.equal(full.annotations.quadrants.pp, 1);
    assert.equal(full.annotations.quadrants.np, 1);
    assert.equal(full.review.saved_24h, 1);
    assert.equal(full.models.import_model.validation_auc, 0.912);
    assert.equal(full.models.import_model.validation_p50, 1.0);
    assert.equal(full.models.import_model.train_pairwise_acc, 0.88);
    assert.equal(full.models.xy_model.oof_mae_x, 1.12);
    assert.equal(full.activity_14d.length, 14);
    assert.equal(full.activity_14d.at(-1)?.arena_matches, 2);
    assert.equal(full.activity_14d.at(-1)?.ratings, 2);
    assert.equal(full.activity_14d.at(-1)?.review_decisions, 1);
    assert.equal(full.services.monbooru.reachable, true);
    assert.deepEqual(full.services.monbooru.galleries, [{ name: "default", total: 120 }, { name: "streaming", total: 45 }]);

    // SFW must strictly filter out non-general items and matches!
    sfw = true;
    const sfwDash = await buildDashboard(deps);
    assert.equal(sfwDash.sfw, true);
    assert.equal(sfwDash.arena.pool, 3);
    assert.equal(sfwDash.arena.compared, 2);
    assert.equal(sfwDash.arena.active_matches, 1);
    assert.deepEqual(sfwDash.arena.by_rating.map((r) => r.rating), ["general"]);
    assert.equal(sfwDash.arena.today_matches, 1);
    assert.equal(sfwDash.arena.pending_bt_matches, 1);

    arenaStore.recordVote({ leftMd5: md5(3), rightMd5: md5(4), outcome: "left", mode: "mixed" });
    arenaStore.recordVote({ leftMd5: md5(1), rightMd5: md5(4), outcome: "right", mode: "mixed" });
    const mixed = await buildDashboard(deps);
    assert.deepEqual(mixed.arena, sfwDash.arena);
    assert.equal(arenaStore.stats().compared_items, 5);

    // Only the hidden opponent plays. Its visible neighbour must not gain coverage.
    arenaStore.undoLastVote();
    arenaStore.undoLastVote();
    arenaStore.confirmVariantGroup({ members: [md5(3), md5(4)] });
    assert.equal(arenaStore.stats().spring_linked_items, 1);
    assert.equal((await buildDashboard(deps)).arena.spring_linked, 0);

    sfw = false;
    Deno.writeTextFileSync(join(dir, "arena", "arena-variants.json"), JSON.stringify({
      version: 1,
      pairs: [
        [md5(1), md5(3), 0.99], // Already grouped on one side.
        [md5(1), md5(5), 0.95],
        [md5(1), md5(2), 0.96],
        [md5(2), md5(5), 0.98],
      ],
    }));
    assert.equal((await buildDashboard(deps)).arena.variants.pending_candidates, 1);
    arenaStore.dismissVariantPairs([md5(1), md5(2)]);
    arenaStore.dismissVariantPairs([md5(2), md5(5)]);
    assert.equal((await buildDashboard(deps)).arena.variants.pending_candidates, 0);

    // The chains route caps a page at 50 components.
    arenaStore.upsertItems(Array.from({ length: 102 }, (_, i) => ({
      image_id: String(10 + i), md5: md5(10 + i), sha256: sha(10 + i), gallery: "default",
      source: "manual", rating: "general", label: null, phash: "", init_elo: 1500,
    })));
    for (let i = 10; i < 112; i += 2) {
      const pair = { leftMd5: md5(i), rightMd5: md5(i + 1), outcome: "draw", mode: "mixed" } as const;
      arenaStore.recordVote(pair);
      arenaStore.recordVote(pair);
    }
    const graph = (await buildDashboard(deps)).arena.graph;
    assert.equal(graph.components, 53);
    assert.equal(graph.cycles, 51);
    assert.equal(graph.chains_with_cycles, 51);

    reviews.close();
  } finally {
    Deno.removeSync(dir, { recursive: true });
  }
});
