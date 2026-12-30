#!/usr/bin/env bash
# Downloads Microsoft's ONNX Runtime for the Steam Frame (linux arm64) and checks it, for a build that can run ONNX
# models (add-on and custom face models):
#
#   tools/get_onnxruntime.sh <dir>      then: cmake ... -DBABBLE_ONNXRUNTIME_DIR=<dir>
set -euo pipefail

version=1.32.0
sha256=81a46251dd90da4122f4b9ceb4433f836fbc79ee1eddffca7c09033af81a1939

dir="${1:?usage: $0 <dir>}"
name="onnxruntime-linux-aarch64-${version}"
tmp="$(mktemp -d)"
trap 'rm -rf "${tmp:?}"' EXIT
curl -fsSL --retry 3 "https://github.com/microsoft/onnxruntime/releases/download/v${version}/${name}.tgz" \
  -o "$tmp/$name.tgz"
echo "$sha256  $tmp/$name.tgz" | sha256sum -c --quiet -
mkdir -p "$dir"
tar -xzf "$tmp/$name.tgz" -C "$dir" --strip-components=1
[[ -e "$dir/lib/libonnxruntime.so" && -e "$dir/include/onnxruntime_c_api.h" ]] \
  || { echo "unexpected contents in $name.tgz" >&2; exit 1; }
echo "ONNX Runtime $version is in $dir"
