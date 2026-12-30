#!/usr/bin/env bash
# Installs PyTorch for training add-on models on the headset. The runtime starts it from the Train page:
#
#   install_pytorch.sh <dir>
#
# Everything goes into <dir>, about 1 GB (delete the folder to remove it): uv (a Python package installer), its own
# Python, so that a system update cannot break it, and PyTorch for the CPU. <dir>/venv/bin/python has torch once
# <dir>/ok exists. Prints one line per step; the last line is the reason if it fails.
set -euo pipefail
# The Steam environment points these at its own libraries, which can break curl and Python.
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONHOME PYTHONPATH

uv_version=0.14.0
torch_version=2.16.0
case "$(uname -m)" in
  aarch64) uv_arch=aarch64; uv_sha=8c02faed8eca1fba99194a9ee56c4795ff78d894bb28559cc2898257d7a88fef ;;
  x86_64) uv_arch=x86_64; uv_sha=5ef099434875a9c9178db4c6d058b829f9b0619aaf9258ee38dec848acc216b9 ;;
  *) echo "PyTorch cannot be installed on $(uname -m)"; exit 1 ;;
esac

dir="${1:?usage: $0 <dir>}"
mkdir -p "$dir"
dir="$(cd "$dir" && pwd)"
clean() {
  rm -rf "${dir:?}/ok" "${dir:?}/venv" "${dir:?}/python" "${dir:?}/uv-cache" "${dir:?}/uv-download"
}

child=""
stop() {
  trap - TERM INT
  if [[ -n "$child" ]]; then
    kill "$child" 2>/dev/null || true
    wait "$child" 2>/dev/null || true
  fi
  clean
  exit 143
}
trap stop TERM INT
# Runs a command so that stopping this script stops it too.
run() {
  "$@" >&2 &
  child=$!
  local code=0
  wait "$child" || code=$?
  child=""
  return "$code"
}
fail() {
  clean
  echo "$1"
  exit 1
}

clean
free_kb="$(df -Pk "$dir" | awk 'NR == 2 { print $4 }')"
(( free_kb > 2500000 )) || fail "Not enough free space: PyTorch needs 2.5 GB while it installs"

work="$dir/uv-download"
mkdir -p "$work"
echo "Downloading the installer (1/3)"
name="uv-${uv_arch}-unknown-linux-gnu"
run curl -fsSL --retry 3 "https://github.com/astral-sh/uv/releases/download/${uv_version}/${name}.tar.gz" \
  -o "$work/uv.tar.gz" || fail "The download failed; check the internet connection and try again"
echo "$uv_sha  $work/uv.tar.gz" | sha256sum -c --quiet - >&2 || fail "The installer download is damaged; try again"
tar -xzf "$work/uv.tar.gz" -C "$work" --strip-components=1 || fail "The installer could not be unpacked"

export UV_NO_CONFIG=1 UV_CACHE_DIR="$dir/uv-cache" UV_PYTHON_INSTALL_DIR="$dir/python" UV_NO_PROGRESS=1
export UV_PYTHON_PREFERENCE=only-managed
echo "Downloading Python (2/3)"
run "$work/uv" venv --python 3.12 "$dir/venv" || fail "Python could not be downloaded; try again"
echo "Downloading PyTorch, about 200 MB (3/3)"
run "$work/uv" pip install --python "$dir/venv/bin/python" --only-binary :all: \
  --index-url https://download.pytorch.org/whl/cpu "torch==${torch_version}" \
  || fail "PyTorch could not be downloaded; try again"
run "$dir/venv/bin/python" -c "import torch; torch.zeros(2).sum()" || fail "PyTorch was installed but does not start"
rm -rf "${dir:?}/uv-cache" "${dir:?}/uv-download"
touch "$dir/ok"
echo "PyTorch is installed"
