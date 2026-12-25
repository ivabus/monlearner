"""Optional Chromium pass: observe UI readiness in animation frames, not HTTP completion."""

SCRIPT = """() => {
  const traces = window.feedTimings = [];
  function begin(event) { traces.push({event, start: performance.now()}); }
  traces.push({event: 'open', start: 0});
  document.addEventListener('click', e => {
    if (e.target.closest('#review-skip')) begin('skip_prepared');
  }, true);
  document.addEventListener('change', e => {
    if (e.target.closest('#review-recommendation')) begin('change_filter');
  }, true);
  function frame() {
    const t = traces.at(-1), now = performance.now() - t.start;
    const img = document.querySelector('#review-image img');
    if (img?.naturalWidth && img.getClientRects().length) {
      t.image_ms ??= now;
      if (document.querySelector('[data-review-action=reject]:enabled')) t.action_ms ??= now;
      if (document.querySelector('#review-probability-row:not([hidden])')) t.probability_ms ??= now;
    }
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
}"""


def measure(port, gallery, samples):
    from playwright.sync_api import sync_playwright

    timings = []
    gallery.delay = 0.010
    try:
        with sync_playwright() as playwright, playwright.chromium.launch() as browser:
            for run in range(samples + 1):
                page = browser.new_page()
                errors = []
                page.on("pageerror", lambda error, seen=errors: seen.append(str(error)))
                page.add_init_script("(" + SCRIPT + ")()")
                page.goto(f"http://127.0.0.1:{port}/import-review")
                for index, event in enumerate(("open", "skip_prepared", "change_filter")):
                    if event == "skip_prepared":
                        page.wait_for_function(
                            "/готово [1-8]/.test(document.querySelector('#review-queue')?.textContent)"
                        )
                        page.locator("#review-skip").click()
                    if event == "change_filter":
                        page.locator("#review-recommendation").select_option("uncertain")
                    page.wait_for_function(
                        "i => feedTimings[i]?.action_ms != null && feedTimings[i]?.probability_ms != null",
                        arg=index,
                    )
                    sample = page.evaluate("i => feedTimings[i]", index)
                    assert sample["event"] == event
                    sample.pop("start")
                    timings.append({"run": run, **sample})
                if run == samples:
                    # Let the final prefetch finish before the harness stops the worker.
                    page.wait_for_load_state("networkidle")
                assert not errors, errors
                page.close()
    finally:
        gallery.delay = 0
    return timings
