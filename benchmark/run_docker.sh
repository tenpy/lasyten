#!/usr/bin/env bash
# Run benchmark or profiling commands inside the lasyten-docker ROCm (or CPU) image.
#
# GPU Torch on this host lives in Docker (micromamba envs are CPU-only). Prefer
# the ``rocm`` service so ``--devices cuda:0`` hits the local AMD GPU.
#
# Usage (from repo root or anywhere):
#   benchmark/run_docker.sh rocm -- python -m benchmark.run_benchmarks --devices cpu,cuda:0 ...
#   benchmark/run_docker.sh rocm -- python benchmark/profiling/run_workload.py --device cuda:0 ...
#   benchmark/run_docker.sh rocm --list-devices
#   benchmark/run_docker.sh cpu -- python -m benchmark.run_benchmarks --devices cpu ...
#
# Results under benchmark/results and benchmark/profiling/results are bind-mounted
# so JSON / profiles land on the host.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DOCKER_DIR="${LASYTEN_DOCKER_DIR:-$(cd "${ROOT}/../lasyten-docker" 2>/dev/null && pwd || true)}"
if [[ -z "${DOCKER_DIR}" || ! -f "${DOCKER_DIR}/docker-compose.yml" ]]; then
  echo "lasyten-docker not found next to lasyten (expected ${ROOT}/../lasyten-docker)." >&2
  echo "Set LASYTEN_DOCKER_DIR to the compose directory." >&2
  exit 2
fi

SERVICE="${1:-rocm}"
shift || true

case "${SERVICE}" in
  rocm|cpu) ;;
  -h|--help)
    sed -n '2,16p' "$0"
    exit 0
    ;;
  *)
    echo "Usage: $0 {rocm|cpu} [--] <command...>" >&2
    echo "       $0 rocm --list-devices" >&2
    exit 2
    ;;
esac

if [[ "${1:-}" == "--" ]]; then
  shift
fi

mkdir -p "${ROOT}/benchmark/results" "${ROOT}/benchmark/profiling/results"

# Convenience: bare --list-devices uses the suite helper.
if [[ $# -eq 1 && "$1" == "--list-devices" ]]; then
  set -- python -m benchmark.run_benchmarks --list-devices --devices cpu,cuda:0,mps:0
fi
if [[ $# -eq 0 ]]; then
  echo "No command given. Example:" >&2
  echo "  $0 rocm -- python -m benchmark.run_benchmarks --block-backends torch --devices cpu,cuda:0" >&2
  exit 2
fi

# Drop the pytest entrypoint; run the requested command in /src/lasyten.
# Mount the whole host benchmark/ tree so suite edits apply without rebuilding
# the image, and so results/ (gitignored from the build context) persist on disk.
cd "${DOCKER_DIR}"
exec docker compose run --rm --no-deps \
  --entrypoint '' \
  -v "${ROOT}/benchmark:/src/lasyten/benchmark" \
  "${SERVICE}" \
  "$@"
