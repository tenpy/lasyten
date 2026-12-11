#!/usr/bin/env bash
# Sample a workload with py-spy.
#
# Usage (from repo root):
#   benchmark/profiling/run_pyspy.sh --workload tdot_matrix --case u1 \
#       --symmetry-backend abelian --block-backend eigen --dim 64 --duration 8
#
# Override interpreters/tools with LASYTEN_PROFILE_PYTHON and/or PYSPY.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT_DIR="${ROOT}/benchmark/profiling/results"
PYTHON="${LASYTEN_PROFILE_PYTHON:-}"
if [[ -z "${PYTHON}" ]]; then
  if command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
  else
    PYTHON="$(command -v python3)"
  fi
fi
PYSPY="${PYSPY:-}"
if [[ -z "${PYSPY}" ]]; then
  if ! command -v py-spy >/dev/null 2>&1; then
    echo "py-spy not found on PATH; install it or set PYSPY=/path/to/py-spy" >&2
    exit 1
  fi
  PYSPY="$(command -v py-spy)"
fi

mkdir -p "${OUT_DIR}"

stamp="$(date +%Y%m%dT%H%M%S)"
tag="pyspy"
args=("$@")
has_duration=0
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --workload|--case|--symmetry-backend|--block-backend|--dim)
      if ((i + 1 < ${#args[@]})); then
        tag="${tag}_${args[$((i + 1))]}"
      fi
      ;;
    --duration) has_duration=1 ;;
  esac
done
tag="$(echo "${tag}" | tr '/ ' '__' | tr -cd 'A-Za-z0-9._-')"
base="${OUT_DIR}/${stamp}_${tag}"

# py-spy needs a long enough process; default to a wall-clock duration if unset.
extra=()
if [[ "${has_duration}" -eq 0 ]]; then
  extra+=(--duration 10)
fi

echo "py-spy: ${PYSPY}"
echo "python: ${PYTHON}"
echo "output: ${base}.svg"

cd "${ROOT}"
# --native includes C++ frames from _core when symbols are available.
"${PYSPY}" record \
  --native \
  --subprocesses \
  --rate 200 \
  --format flamegraph \
  -o "${base}.svg" \
  -- "${PYTHON}" benchmark/profiling/run_workload.py "$@" "${extra[@]}"

echo "wrote ${base}.svg"
