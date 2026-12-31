#!/bin/sh
# Resolve current once so even a concurrent switch cannot mix the two assets.
set -eu
root=$(CDPATH='' cd -P "$(dirname "$0")" && pwd -P)
release=$(CDPATH='' cd -P "$root/current" && pwd -P)
if [ "$(dirname "$release")" != "$root/releases" ]; then
    echo "Invalid current scorer release: $release" >&2
    exit 1
fi
if [ "$#" -lt 2 ] || [ "$1" != --device ]; then
    echo 'Expected --device cpu|metal as the first launcher argument' >&2
    exit 2
fi
device="$2"
shift 2
dtype=""
if [ "$#" -ge 2 ] && [ "$1" = --dtype ]; then
    dtype="$2"
    shift 2
fi
head="$release/head.safetensors"
# The scorer only parses --architecture before --device. Its build default can differ from the head.
architecture=$(python3 -I -B - "$head" <<'PY'
import json
import sys

with open(sys.argv[1], "rb") as stream:
    size = int.from_bytes(stream.read(8), "little")
    if not 0 < size <= 1024 * 1024:
        sys.exit("Invalid scorer head header size")
    version = json.loads(stream.read(size)).get("__metadata__", {}).get("architecture", "")
    if version not in ("", "0.3", "0.5", "0.6", "0.7"):
        sys.exit(f"Unsupported scorer head architecture: {version!r}")
    print(version)
PY
)
export MONLEARNER_WEIGHTS_DIR="$root/encoders"
if [ -n "$dtype" ]; then
    set -- --device "$device" --dtype "$dtype" --head "$head" "$@"
else
    set -- --device "$device" --head "$head" "$@"
fi
# Keep the binary default for bootstrap releases without architecture metadata.
if [ -n "$architecture" ]; then
    set -- --architecture "$architecture" "$@"
fi
exec "$release/scorer" "$@"
