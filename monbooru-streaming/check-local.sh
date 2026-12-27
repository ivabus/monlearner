#!/usr/bin/env bash
# Run from a macOS checkout with the locked encoder assets available to rust-infer/build.rs.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"

(
    uv run --locked python -m unittest discover -s python
    uv run --locked python -m unittest discover -s monbooru-streaming
) &
python_pid=$!

(
    npm --prefix web ci
    deno task --config web/deno.json test
    deno task --config web/deno.json check
    deno task --config web/deno.json build
) &
web_pid=$!

(
    cargo test --locked --manifest-path monembeddb/Cargo.toml
    cargo test --locked --manifest-path rust-infer/Cargo.toml --all-features
) &
rust_pid=$!

(
    swift test --package-path macos --disable-xctest --enable-swift-testing
) &
swift_pid=$!

bot=${MONBOT_DIR:-$root/monbot}
if [[ -z "${MONBOT_DIR:-}" && ! -f "$bot/deno.json" ]]; then
    bot="$root/../monbot"
fi
if [[ -f "$bot/deno.json" ]]; then
    (
        cd "$bot"
        deno task check
        deno test --frozen
    ) &
    bot_pid=$!
else
    printf '[SKIP] Monbot (no deno.json under %s)\n' "$bot" >&2
fi

failed=0
wait_suite() {
    if wait "$2"; then
        printf '[PASS] %s\n' "$1"
    else
        printf '[FAIL] %s (exit %d)\n' "$1" "$?" >&2
        failed=1
    fi
}

wait_suite Python "$python_pid"
wait_suite 'Deno Web' "$web_pid"
if [[ -n "${bot_pid:-}" ]]; then
    wait_suite Monbot "$bot_pid"
fi
wait_suite Rust "$rust_pid"
wait_suite Swift "$swift_pid"
exit "$failed"
