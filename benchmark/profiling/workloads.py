"""Reusable hot-loop setups for perf / py-spy profiling.

Mirrors the benchmark suite ops and adds a multi-leg ``tdot`` that is not a
square-map ``compose``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import lasyten as lasy
from benchmark.cases import (
    CASES,
    case_compatible,
    make_hermitian_map,
    make_matrix_pair,
    make_rank4_tensor,
    make_svd_tensor,
)
from benchmark.common import get_tensor_backend, resolve_dtype


@dataclass(frozen=True)
class Workload:
    """Callable ready to loop under a profiler."""

    name: str
    description: str
    run: Callable[[], object]
    meta: dict


def _check(case: str, symmetry_backend: str) -> None:
    if case not in CASES:
        raise ValueError(f'Unknown case {case!r}; choose from {sorted(CASES)}')
    if not case_compatible(case, symmetry_backend):
        raise ValueError(f'case {case!r} incompatible with {symmetry_backend!r}')


def make_rank3_pair(
    case: str,
    dim: int,
    *,
    symmetry_backend: str,
    block_backend: str,
    device: str,
    dtype,
):
    """Two rank-3 tensors for a single-leg contraction that is not matrix compose.

    ``A`` has legs ``a|b,c`` (1 codomain, 2 domain). ``B`` has ``b|d,e``.
    ``tdot(A, B, 'b', 'b')`` contracts one shared domain/codomain leg and leaves
    a rank-4 result — forces general ``tdot`` / bend paths rather than 1+1 compose.
    """
    _check(case, symmetry_backend)
    from benchmark.cases import make_leg

    leg = make_leg(case, dim)
    actual_dim = int(leg.dim)
    backend = get_tensor_backend(symmetry_backend, block_backend)
    A = lasy.SymmetricTensor.from_random_uniform(
        codomain=[leg],
        domain=[leg, leg],
        backend=backend,
        labels=['a', 'b', 'c'],
        dtype=dtype,
        device=device,
    )
    B = lasy.SymmetricTensor.from_random_uniform(
        codomain=[leg],
        domain=[leg, leg],
        backend=backend,
        labels=['b', 'd', 'e'],
        dtype=dtype,
        device=device,
    )
    return A, B, actual_dim


def build_workload(
    *,
    workload: str,
    case: str,
    dim: int,
    symmetry_backend: str,
    block_backend: str,
    device: str = 'cpu',
    dtype: str = 'float64',
) -> Workload:
    """Build a named profiling workload."""
    _check(case, symmetry_backend)
    ct = resolve_dtype(dtype)
    meta = {
        'workload': workload,
        'case': case,
        'dim': dim,
        'symmetry_backend': symmetry_backend,
        'block_backend': block_backend,
        'device': device,
        'dtype': dtype,
    }

    if workload == 'tdot_matrix':
        A, B, actual_dim = make_matrix_pair(
            case,
            dim,
            symmetry_backend=symmetry_backend,
            block_backend=block_backend,
            device=device,
            dtype=ct,
        )
        meta['actual_dim'] = actual_dim

        def run():
            return lasy.tdot(A, B, 'j', 'i')

        return Workload('tdot_matrix', 'square-map tdot(A,B,j,i)', run, meta)

    if workload == 'tdot_multileg':
        A, B, actual_dim = make_rank3_pair(
            case,
            dim,
            symmetry_backend=symmetry_backend,
            block_backend=block_backend,
            device=device,
            dtype=ct,
        )
        meta['actual_dim'] = actual_dim

        def run():
            return lasy.tdot(A, B, 'b', 'b')

        return Workload('tdot_multileg', 'rank-3 tdot on one shared leg', run, meta)

    if workload == 'combine_legs':
        T, actual_dim = make_rank4_tensor(
            case,
            dim,
            symmetry_backend=symmetry_backend,
            block_backend=block_backend,
            device=device,
            dtype=ct,
        )
        meta['actual_dim'] = actual_dim

        def run():
            return lasy.combine_legs(T, [0, 1], [2, 3])

        return Workload('combine_legs', 'combine_legs(T,[0,1],[2,3])', run, meta)

    if workload == 'split_legs':
        T, actual_dim = make_rank4_tensor(
            case,
            dim,
            symmetry_backend=symmetry_backend,
            block_backend=block_backend,
            device=device,
            dtype=ct,
        )
        combined = lasy.combine_legs(T, [0, 1], [2, 3])
        meta['actual_dim'] = actual_dim

        def run():
            return lasy.split_legs(combined)

        return Workload('split_legs', 'split_legs after one-time combine', run, meta)

    if workload == 'svd':
        T, actual_dim = make_svd_tensor(
            case,
            dim,
            symmetry_backend=symmetry_backend,
            block_backend=block_backend,
            device=device,
            dtype=ct,
        )
        meta['actual_dim'] = actual_dim

        def run():
            return lasy.svd(T)

        return Workload('svd', 'svd on square map', run, meta)

    if workload == 'eigh':
        H, actual_dim = make_hermitian_map(
            case,
            dim,
            symmetry_backend=symmetry_backend,
            block_backend=block_backend,
            device=device,
            dtype=ct,
        )
        meta['actual_dim'] = actual_dim

        def run():
            return lasy.eigh(H)

        return Workload('eigh', 'eigh on Hermitian map', run, meta)

    raise ValueError(
        f'Unknown workload {workload!r}; choose from tdot_matrix, tdot_multileg, combine_legs, split_legs, svd, eigh'
    )


WORKLOAD_NAMES = (
    'tdot_matrix',
    'tdot_multileg',
    'combine_legs',
    'split_legs',
    'svd',
    'eigh',
)
