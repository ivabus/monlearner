import assert from "node:assert/strict";
import { Monbooru, monbooruEndpoint } from "./monbooru.ts";
import { DEFAULT_SOURCE } from "./storage.ts";

Deno.test("forwarding only routes the selected Monbooru address and keeps its history key", () => {
  const url = "http://gallery.local:8455";
  const forward = { source: url, port: 18455 };
  const config = { ...DEFAULT_SOURCE, url: url + "/" };
  const source = new Monbooru(config, ["default", "streaming"], forward);
  assert.equal(source.url, url);
  assert.equal(source.endpoint, "http://127.0.0.1:18455");
  assert.equal(monbooruEndpoint(config.url, forward), source.endpoint);
  assert.equal(monbooruEndpoint("http://another.local:8455", forward), "http://another.local:8455");
  assert.equal(monbooruEndpoint("http://gallery.local:8455/other", forward), "http://gallery.local:8455/other");
  assert.equal(new Monbooru(config, []).endpoint, url);
});
