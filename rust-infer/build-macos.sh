#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
asset_dir=${MONLEARNER_WEIGHTS_DIR:-${MONLEARNER_V01_ASSET_DIR:-"$root/../.monlearner"}}
mkdir -p "$root/dist"
export MACOSX_DEPLOYMENT_TARGET=11.0
version=0.3
download_weights=0
metal=0
while [[ $# -gt 0 ]]; do
    case "$1" in
        --v0.[123567])
            version=${1#--v}
            shift
            ;;
        --metal)
            metal=1
            shift
            ;;
        --download-weights)
            download_weights=1
            shift
            ;;
        *)
            printf 'Usage: %s [--v0.1|--v0.2|--v0.3|--v0.5|--v0.6|--v0.7] [--metal] [--download-weights]\n' "$0" >&2
            exit 2
            ;;
    esac
done
binary=monlearner-v$version
build_args=(--locked --release --manifest-path "$root/Cargo.toml" --target aarch64-apple-darwin)
if [[ $version == 0.7 ]]; then
    build_args+=(--features v07)
elif [[ $version == 0.6 ]]; then
    build_args+=(--features v06)
elif [[ $version == 0.5 ]]; then
    build_args+=(--features v05)
elif [[ $version == 0.2 ]]; then
    build_args+=(--features v02)
elif [[ $version == 0.1 ]]; then
    build_args+=(--features legacy)
fi
if [[ $metal -eq 1 ]]; then
    binary=$binary-metal
    export MACOSX_DEPLOYMENT_TARGET=14.0
    build_args+=(--features metal)
fi
# Cargo releases its build lock before staging. Keep each variant's executable
# separate so another build cannot replace it in that interval.
target_dir="$root/target/$binary"
build_args+=(--target-dir "$target_dir")

download() {
    local file=$1 url=$2 expected=$3 path partial
    mkdir -p "$asset_dir"
    path="$asset_dir/$file"
    if [[ -f "$path" ]]; then
        return
    fi
    partial=$(mktemp "$asset_dir/.$file.XXXXXX")
    if ! curl --fail --location --silent --show-error --retry 2 "$url" -o "$partial" ||
        ! printf '%s  %s\n' "$expected" "$partial" | shasum -a 256 -c; then
        rm -f "$partial"
        return 1
    fi
    mv "$partial" "$path"
}

if [[ $download_weights -eq 1 ]]; then
    download dinov3.safetensors \
        https://huggingface.co/timm/vit_base_patch16_dinov3.lvd1689m/resolve/c6a5fb7d12bbd3cf3b0079253141c3332aaed7da/model.safetensors \
        1f9ed8a2378d65e24bb710ba522ac9fa7be4e036d7aefb4384ce022833926332
    if [[ $version == 0.[3567] ]]; then
        download siglip2-large-384.safetensors \
            https://huggingface.co/timm/vit_large_patch16_siglip_384.v2_webli/resolve/62eadefe185d74bd40be43b62d17a135ac417404/model.safetensors \
            5aceb4e0c3cb7d93853cf2ebc58f6c8351ae5694901dd1e0c308b4409dedf42d
    else
        download siglip2-base-224.safetensors \
            https://huggingface.co/timm/vit_base_patch16_siglip_224.v2_webli/resolve/4c3661e5ac879a276ddc5ddc6d3f0ecc78fd5d82/model.safetensors \
            9106b0d8d9d02ea90fc3571fffd1557cf444736f695ee40b1e57c856bc3d9494
    fi
fi

if [[ $binary == *-metal ]]; then
    metal_source=$(cargo metadata --locked --format-version 1 --manifest-path "$root/Cargo.toml" --features metal \
        --filter-platform aarch64-apple-darwin | python3 -c '
import json, sys
from pathlib import Path

packages = json.load(sys.stdin)["packages"]
print(Path(next(package["manifest_path"] for package in packages if package["name"] == "candle-metal-kernels")).parent)
')
    mkdir -p "$root/target"
    metal_workspace=$(mktemp -d "$root/target/.metal-macos14.XXXXXX")
    trap 'rm -rf "$metal_workspace"' EXIT
    cp -R "$metal_source" "$metal_workspace/candle-metal-kernels"
    patch -d "$metal_workspace/candle-metal-kernels" -p1 < "$root/patches/candle-metal-macos14.patch"
    metal_path=$(python3 -c 'import json, sys; print(json.dumps(sys.argv[1]))' "$metal_workspace/candle-metal-kernels")
    build_args+=(--config "paths = [$metal_path]")
fi

cargo build "${build_args[@]}"

temporary=$(mktemp "$root/dist/.$binary.XXXXXX")
trap 'rm -f "$temporary"; if [[ -n ${metal_workspace:-} ]]; then rm -rf "$metal_workspace"; fi' EXIT
cp "$target_dir/aarch64-apple-darwin/release/monlearner-infer" "$temporary"
chmod 755 "$temporary"
codesign --force --sign - "$temporary"
codesign --verify --strict "$temporary"
[[ $(lipo -archs "$temporary") == arm64 ]]
"$temporary" --model-info | python3 -c '
import json, sys

info = json.load(sys.stdin)
if info.get("architecture") != sys.argv[1] or info.get("metal_enabled") is not (sys.argv[2] == "1"):
    sys.exit("Staged scorer has the wrong architecture or Metal feature")
' "$version" "$metal"
mv "$temporary" "$root/dist/$binary"
printf 'Built %s\n' "$root/dist/$binary"
