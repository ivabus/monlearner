#!/usr/bin/env bash
# Run from a macOS checkout with the locked encoder assets available to rust-infer/build.rs.
set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
cd "$root"
uv run --locked python -m unittest discover -s python
uv run --locked python -m unittest discover -s monbooru-streaming
npm --prefix web ci
deno task --config web/deno.json test
deno task --config web/deno.json check
deno task --config web/deno.json build
cargo test --locked --manifest-path monembeddb/Cargo.toml
cargo test --locked --manifest-path rust-infer/Cargo.toml
bot=${MONBOT_DIR:-$root/../monbot}
if [[ -f "$bot/deno.json" ]]; then
    cd "$bot"
    deno task check
    deno test --frozen
else
    printf 'Monbot not checked: no deno.json under %s\n' "$bot" >&2
fi
