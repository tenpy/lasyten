#!/usr/bin/env bash
# Record a CPU flamegraph for a profiling workload.
#
# Usage (from repo root):
#   benchmark/profiling/run_perf.sh --workload tdot_matrix --case u1 \
#       --symmetry-backend abelian --block-backend eigen --dim 64 --iterations 3000
#
# Extra args after -- are forwarded to run_workload.py.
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
STACKCOLLAPSE="${STACKCOLLAPSE:-stackcollapse-perf.pl}"
FLAMEGRAPH="${FLAMEGRAPH:-flamegraph.pl}"
FREQ="${PERF_FREQ:-999}"

mkdir -p "${OUT_DIR}"

stamp="$(date +%Y%m%dT%H%M%S)"
# Build a short tag from a few known flags for the filename.
tag="run"
args=("$@")
for ((i = 0; i < ${#args[@]}; i++)); do
  case "${args[$i]}" in
    --workload|--case|--symmetry-backend|--block-backend|--device|--dim)
      if ((i + 1 < ${#args[@]})); then
        tag="${tag}_${args[$((i + 1))]}"
      fi
      ;;
  esac
done
tag="$(echo "${tag}" | tr '/ ' '__' | tr -cd 'A-Za-z0-9._-')"
base="${OUT_DIR}/${stamp}_${tag}"

echo "python: ${PYTHON}"
echo "output: ${base}.{perf.data,folded,svg}"
echo "freq:   ${FREQ}"

cd "${ROOT}"
# DWARF unwind is more reliable than frame pointers alone across MKL.
perf record -g --call-graph dwarf,65528 -F "${FREQ}" -o "${base}.perf.data" -- \
  "${PYTHON}" benchmark/profiling/run_workload.py "$@"

perf script -i "${base}.perf.data" | "${STACKCOLLAPSE}" > "${base}.folded"
"${FLAMEGRAPH}" "${base}.folded" > "${base}.svg"

# Compact top-of-stack summary for FINDINGS notes.
python3 - << PY
from collections import Counter
from pathlib import Path
folded = Path("${base}.folded")
counts = Counter()
total = 0
for line in folded.read_text().splitlines():
    if not line.strip():
        continue
    *stack, n_s = line.rsplit(" ", 1)
    n = int(n_s)
    total += n
    leaf = stack[0].split(";")[-1] if stack else "?"
    counts[leaf] += n
print(f"samples={total}")
print("top leaves:")
for name, n in counts.most_common(25):
    pct = 100.0 * n / total if total else 0.0
    print(f"  {pct:5.1f}%  {name}")
PY

echo "wrote ${base}.svg"
echo "open with: hotspot ${base}.perf.data"
