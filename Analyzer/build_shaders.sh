#!/bin/bash
set -e
DIR="$(cd "$(dirname "$0")/shaders" && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
cp "$DIR"/*.comp "$TMP"/
for f in "$TMP"/*.comp; do
    name="$(basename "$f" .comp)"
    if command -v glslangValidator >/dev/null; then
        (cd "$TMP" && glslangValidator -V --target-env vulkan1.0 "$name.comp" -o "$name.spv")
    elif command -v glslc >/dev/null; then
        (cd "$TMP" && glslc --target-env=vulkan1.0 -fshader-stage=compute "$name.comp" -o "$name.spv")
    else
        echo "no SPIR-V compiler found (glslangValidator / glslc)" >&2
        exit 1
    fi
    cp "$TMP/$name.spv" "$DIR/$name.spv"
done
echo "shaders compiled: $(ls "$DIR"/*.spv | xargs -n1 basename | tr '\n' ' ')"
