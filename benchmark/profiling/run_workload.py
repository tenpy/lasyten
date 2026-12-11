#!/usr/bin/env python3
"""Tight hot-loop driver for perf / py-spy (no JSON timing).

Examples
--------
From the repository root, with a RelWithDebInfo build on ``PATH``::

    python benchmark/profiling/run_workload.py \\
        --workload tdot_matrix --case u1 --symmetry-backend abelian \\
        --block-backend eigen --dim 64 --warmup 5 --iterations 2000
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if __package__ is None:  # pragma: no cover - script entry
    sys.path.insert(0, str(_REPO_ROOT))
    __package__ = 'benchmark.profiling'

from benchmark.common import device_available, sync_device  # noqa: E402
from benchmark.profiling.workloads import WORKLOAD_NAMES, build_workload  # noqa: E402


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description='Run a lasyten profiling hot loop.')
    p.add_argument('--workload', required=True, choices=WORKLOAD_NAMES)
    p.add_argument('--case', required=True, choices=('nosym', 'u1', 'su2'))
    p.add_argument(
        '--symmetry-backend',
        required=True,
        choices=('no_symmetry', 'abelian', 'fusion_tree'),
    )
    p.add_argument(
        '--block-backend',
        default='eigen',
        choices=('numpy', 'torch', 'eigen', 'cpu', 'gpu', 'apple_silicon'),
    )
    p.add_argument(
        '--device',
        default='cpu',
        help='Block-backend device (cpu, cuda:0, mps:0). Use ROCm Docker for GPU Torch.',
    )
    p.add_argument('--dtype', default='float64')
    p.add_argument('--dim', type=int, default=64)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--iterations', type=int, default=1000)
    p.add_argument(
        '--duration',
        type=float,
        default=None,
        help='If set, ignore --iterations and loop for this many seconds after warmup.',
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if not device_available(args.device):
        print(f'device {args.device!r} is unavailable', file=sys.stderr)
        return 1
    wl = build_workload(
        workload=args.workload,
        case=args.case,
        dim=args.dim,
        symmetry_backend=args.symmetry_backend,
        block_backend=args.block_backend,
        device=args.device,
        dtype=args.dtype,
    )
    print(
        f'workload={wl.name} case={args.case} sym={args.symmetry_backend} '
        f'block={args.block_backend} device={args.device} '
        f'dim={args.dim} actual_dim={wl.meta.get("actual_dim")}',
        flush=True,
    )
    print(f'description: {wl.description}', flush=True)

    for _ in range(args.warmup):
        wl.run()
        sync_device(args.device)

    n = 0
    t0 = time.perf_counter()
    if args.duration is not None:
        deadline = t0 + args.duration
        while time.perf_counter() < deadline:
            wl.run()
            sync_device(args.device)
            n += 1
    else:
        for _ in range(args.iterations):
            wl.run()
            sync_device(args.device)
            n += 1
    elapsed = time.perf_counter() - t0
    print(f'done iterations={n} elapsed={elapsed:.3f}s mean={elapsed / max(n, 1):.3e}s', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
