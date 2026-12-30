#!/usr/bin/env bash
# Checks a build on linux arm64 the way the headset uses it (CI runs it for every build and release):
#
#   tools/check_build.sh [build dir] [--train]
#
# The unit tests run with the ONNX Runtime of the package, and fail if ONNX models cannot run. --train also installs
# PyTorch with the script of the Train page, trains an add-on model on a synthetic session, and runs it in the face
# pipeline beside the built-in model. All of it uses the files of the package.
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

export BABBLE_ONNXRUNTIME="$package/bin/linuxarm64/libonnxruntime.so.1"
[[ -s "$BABBLE_ONNXRUNTIME" ]] || { echo "the package has no libonnxruntime.so.1" >&2; exit 1; }
export BABBLE_REQUIRE_ONNX=1
"$tests"

if $train; then
  work="$(mktemp -d)"
  trap 'rm -rf "${work:?}"' EXIT
  scripts="$package/resources/runtime/train"
  bash "$scripts/install_pytorch.sh" "$work/pytorch"
  py="$work/pytorch/venv/bin/python"
  "$py" "$scripts/make_synthetic_session.py" "$work/session" --fps 30
  "$py" "$scripts/train_face.py" --addon --session "$work/session" --out "$work/model" --epochs 4
  BABBLE_TEST_ADDON="$work/model" "$tests" --test-case="*trained add-on*"
fi
