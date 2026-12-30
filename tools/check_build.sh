#!/usr/bin/env bash
# Checks a build on linux arm64 the way the headset uses it (CI runs it for every build and release):
#
#   tools/check_build.sh [build dir] [--train]
#
# The unit tests run with the ONNX Runtime of the package, and fail if ONNX models cannot run. Then the packaged
# babble-runtime itself must start and keep running. --train also installs PyTorch with the script of the Train page,
# trains an add-on model on a synthetic session, and runs it beside the built-in model, in the tests and in
# babble-runtime. All of it uses the files of the package.
set -euo pipefail

build=build
train=false
for a in "$@"; do
  case "$a" in
    --train) train=true ;;
    *) build="$a" ;;
  esac
done
package="$(cd "$build/babble" && pwd)"
tests="$(cd "$build/runtime" && pwd)/babble_tests"

work="$(mktemp -d)"
trap 'rm -rf "${work:?}"' EXIT

# Starts the packaged babble-runtime for 12 s with its own home folder and the config $2, and wants the text $3 in
# its log. The libstdc++ of the OS is loaded first, as on the headset, where the graphics driver brings it.
start_runtime() {
  local home="$work/$1" app="$package/bin/linuxarm64/babble-runtime" code=0
  local log="$work/$1.log" own="$work/$1/.local/state/babble-frame-runtime/runtime-standalone.log"
  mkdir -p "$home/.config/babble-frame-runtime" "$home/run"
  chmod 700 "$home/run"
  [[ -d "$work/model" ]] && mkdir -p "$home/.config/babble-frame-runtime/models" \
    && cp "$work/model/personal."* "$home/.config/babble-frame-runtime/models/"
  echo "$2" > "$home/.config/babble-frame-runtime/config.json"
  env -u BABBLE_ONNXRUNTIME -u XDG_CONFIG_HOME -u XDG_STATE_HOME -u XDG_DATA_HOME HOME="$home" \
    XDG_RUNTIME_DIR="$home/run" LD_PRELOAD=libstdc++.so.6 \
    timeout --kill-after=5 12 "$app" --standalone > "$log" 2>&1 || code=$?
  [[ -f "$own" ]] && cat "$own" >> "$log"
  if [[ $code != 124 ]] || grep -q "FATAL" "$log" || ! grep -q "$3" "$log"; then
    cat "$log"
    echo "babble-runtime ($1) ended with $code, crashed, or did not log: $3" >&2
    return 1
  fi
  echo "babble-runtime ($1) runs: $(grep -m1 "$3" "$log")"
}

# The app must export no C++ symbols but its own (see runtime/exports.map).
nm -D --defined-only "$package/bin/linuxarm64/babble-runtime" > "$work/exports"
grep -q ' _ZN6babble' "$work/exports" || { echo "babble-runtime exports no names for backtraces" >&2; exit 1; }
foreign="$(grep ' _Z' "$work/exports" | grep -cvE ' _ZNK?6babble' || true)"
[[ $foreign == 0 ]] || { echo "babble-runtime exports $foreign C++ symbols that are not its own" >&2; exit 1; }
start_runtime plain '{}' "ONNX Runtime .* loaded from $package"
# The model that "Adapt to my face" builds on, with its own last layer in place of an adapted one.
start_runtime adapted "{\"pipelines\": {\"face\": {\"model_source\": \"adapted\", \"adapted_head\": \"$package/resources/runtime/models/face_vit_240.head\"}}}" \
  "adapted face model face_vit_240.head"

export BABBLE_ONNXRUNTIME="$package/bin/linuxarm64/libonnxruntime.so.1"
[[ -s "$BABBLE_ONNXRUNTIME" ]] || { echo "the package has no libonnxruntime.so.1" >&2; exit 1; }
export BABBLE_REQUIRE_ONNX=1
"$tests"

if $train; then
  scripts="$package/resources/runtime/train"
  bash "$scripts/install_pytorch.sh" "$work/pytorch"
  py="$work/pytorch/venv/bin/python"
  "$py" "$scripts/make_synthetic_session.py" "$work/session" --fps 30
  "$py" "$scripts/train_face.py" --addon --session "$work/session" --out "$work/model" --epochs 4
  BABBLE_TEST_ADDON="$work/model" "$tests" --test-case="*trained add-on*"
  start_runtime addon '{"pipelines": {"face": {"addon_model": "personal.onnx"}}}' "add-on model personal.onnx .* gives"
fi
