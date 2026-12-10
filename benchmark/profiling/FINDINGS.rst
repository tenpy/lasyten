Profiling findings (2026-12-09)
===============================

Environment: RelWithDebInfo (``-O2 -g -DNDEBUG -fno-omit-frame-pointer``),
``build/profile``. Baseline profiles used sequential MKL components;
after opt 5 the tree links ``libmkl_rt`` (runtime-threaded). Tools:
``perf`` (DWARF call graphs) + FlameGraph; spot checks with
``py-spy --native``.

Wall-clock context also uses the Release suite in
``benchmark/results/2026-12-09/nanobind.json``.

Priority profiles (dim=64) live under ``benchmark/profiling/results/``
(gitignored). Leaf % below are from ``*.folded`` top-of-stack summaries.


Baseline profiles (before optimizations)
----------------------------------------

``tdot_matrix`` U(1) abelian vs fusion_tree (eigen)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

======= ========== ========================= ==================================
Backend mean/iter  leaf MKL                  leaf alloc / compose
======= ========== ========================= ==================================
abelian ~7.8 µs    ~11% ``dgemm``            ~26% malloc/new/delete; ~2% ``abelian_compose_worker``
fusion  ~4.0 µs    ~19% ``dgemm`` (+ copies) ~17% alloc; more time already in GEMM
======= ========== ========================= ==================================

**Before:** abelian was slower because **bookkeeping and BlockPtr churn**
dominated, not GEMM. Fusion-tree matrix compose is a thin match + ``matrix_dot``.

**After opt 2:** abelian ~4.2 µs vs fusion ~3.9 µs at dim 64 — gap essentially
closed on map×map ``tdot``.

**After opt 3:** abelian ~4.0 µs vs fusion ~3.9 µs; alloc leaves down vs the
post-opt-2 profile (e.g. ``operator new`` ~2.5%→~1.7%, ``malloc`` ~2.1%→~1.1%
on a long ``tdot_matrix`` sample). Multi-leg abelian ``tdot`` remains
~2.0 ms/iter (GEMM/memory bound).

``tdot_multileg`` U(1) abelian vs fusion_tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both ~2.0 ms/iter at dim 64. Leaves are ~23% ``dgemm_kernel`` plus large
``[unknown]`` / ``memset`` / ``memmove`` (block backend / Eigen buffer traffic).
Symmetry-backend leaf share is small (abelian ~1%, FTB ~4%). At this size the
**general multi-leg contraction is GEMM/memory bound**; abelian vs FTB parity
matches that.

``combine_legs`` U(1) fusion_tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Before:** ~43 µs/iter. **~83% leaf in ``lasyten::combine_permutations``**, ~4%
``inverse_permutation``, small amounts in sector fusion
(``calc_sectors_of_spaces``, ``_multiple_fusion_broadcast``). No MKL.

``combine_permutations`` materializes a flat index map of size
``∏ leg.dim`` (here ~60²). That matched the rising combine scaling in the
Release plots and explained why FTB ``combine_legs`` was costly while
``split_legs`` is flat.

**After opt 1:** ~3.8 µs/iter (~11×). ``combine_permutations`` leaf share
**0%**. Remaining time was sector fusion / Python / allocator noise.

**After opt 4:** wall still ~3.6–3.7 µs at dim 64 (already metadata-noise
limited). ``calc_sectors_of_spaces`` / ``_multiple_fusion_broadcast`` leaf
share dropped (~3.0%+~2.6% → ~0.7%+~0.7% on a long sample) by reusing the
post-permute (co)domain sector tables like ``split_legs``.

``split_legs`` U(1) fusion_tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

~1.3 µs/iter. Spread across shared_ptr / string / ``split_legs`` metadata — no
block reshape, no ``combine_permutations``. Confirms the asymmetric
combine/split story from the timing suite.

``tdot_matrix`` nosym + eigen
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

**Before (sequential MKL):** ~11 µs/iter at dim 64; **~79% leaf in MKL GEMM**
(kernel + packing). Healthy dense path; little lasyten overhead at that size.

**After opt 5 (``mkl_rt``):** dim 64 ~9.0 µs (small win — GEMM too small to
amortize threads). Larger maps show the link change: dim 256 ~457 µs →
~118 µs (~3.9×); dim 512 ~3.7 ms → ~0.71 ms (~5.2×). Setting
``MKL_NUM_THREADS=1`` recovers the sequential times, confirming threading.


Optimization track record
-------------------------

1. **Skip trivial ``combine_permutations`` / identity ``basis_perm`` (done)**
   - Change: treat absent **or identity** factor ``basis_perm`` as no custom
     perm in ``LegPipe`` / ``ElementarySpace`` (store ``nullopt``); skip
     ``combine_permutations`` unless a factor perm is non-trivial. Same skip
     in ``AbelianLegPipe::calc_basis_perm`` for the product-perm stage.
   - Root cause: ``from_defining_sectors`` often materializes an identity
     ``basis_perm``, so ``has_custom_basis_perm()`` was true and still paid
     ``O(∏ d_i)``.
   - Re-profile (``combine_legs`` u1 fusion_tree eigen dim 64): ~43 µs →
     ~3.8 µs; ``combine_permutations`` 83% → 0%.
   - Tests: full ``pytest tests/python_tests`` green (13295 passed).

2. **Abelian 1+1 ``compose`` fast path (done)**
   - Change: ``AbelianBackend::compose`` dispatches map×map (1 codomain + 1
     domain each) to ``abelian_compose_maps``: hash-match ``a[:,1]`` with
     ``b[:,0]``, ``matrix_dot``, accumulate duplicate ``(cod,dom)`` keys,
     lexsort via ``AbelianBackendData``. Keep general ``abelian_compose_worker``
     for multi-leg / partial compose.
   - Caveat: abelian ``block_inds`` are ``lexsort(.T)``-sorted (last column
     primary), so ``b[:,0]`` is **not** sorted — do not use
     ``iter_common_sorted_1d`` here (that bug failed QR/SVD isometry checks).
   - Re-profile (``tdot_matrix`` u1 eigen dim 64): abelian ~7.8 µs → ~4.2 µs
     (fusion still ~3.9 µs).
   - Tests: full ``pytest tests/python_tests`` green (13295 passed).

3. **Reduce abelian BlockPtr / allocation churn (done)**
   - Change:
     - Eigen ``to_dtype`` / ``reshape`` / ``permute_axes`` alias the existing
       block when dtype/shape/perm is already a no-op (previously
       ``to_dtype`` always ``cast_copy``'d).
     - Numpy ``to_dtype`` aliases on matching dtype.
     - Map compose avoids cloning ``blocks`` vectors when dtypes already
       match; use a hashed output key instead of ``std::map``.
     - General compose skips ``permute_axes`` when the contraction perm is
       identity (Eigen reshape still aliases matching shapes).
   - Re-profile (``tdot_matrix`` u1 abelian eigen dim 64): ~4.2 µs → ~4.0 µs;
     alloc leaf share reduced; fusion still ~3.9 µs. Multi-leg ~2.0 ms.
   - Tests: full ``pytest tests/python_tests`` green (13295 passed).

4. **TensorProduct / sector rebuild on combine (done)**
   - Change: ``combine_legs`` passes the post-permute
     ``tensor->(co)domain->sector_decomposition`` / ``multiplicities`` into
     ``make_tensor_product`` (same pattern as ``split_legs``). Nesting legs
     into pipes does not change flat factors, so fused sectors match.
   - Re-profile (``combine_legs`` u1 fusion_tree eigen dim 64): wall ~3.6 µs
     (unchanged vs post-opt-1 noise floor); sector-fusion leaf share down
     ~3×.
   - Tests: full ``pytest tests/python_tests`` green (13295 passed).

5. **Eigen / MKL threading via ``libmkl_rt`` (done)**
   - Change: when ``libmkl_rt`` is present and the user did not set
     ``BLA_VENDOR``, CMake sets ``BLA_VENDOR=Intel10_64_dyn`` before
     ``find_package(LAPACK)``. Default FindBLAS prefers sequential component
     MKL after threaded ``Intel10_64lp`` fails its link check on conda
     toolchains (undefined ``__atomic_*``); ``mkl_rt`` is what conda
     ``libblas.so`` usually points at and selects threading at runtime.
     Explicit ``-DBLA_VENDOR=...`` (e.g. OpenBLAS on macOS) still wins.
   - Re-profile (``tdot_matrix`` nosym eigen): dim 64 ~11 µs → ~9.0 µs;
     dim 256 ~457 µs → ~118 µs; dim 512 ~3.7 ms → ~0.71 ms. ``_core``
     ``DT_NEEDED`` is ``libmkl_rt.so.3``; ``MKL_NUM_THREADS=1`` matches the
     old sequential wall times.
   - Tests: full ``pytest tests/python_tests`` green (13295 passed).

6. **Eigen unit-step slice ``get_item`` / ``set_item`` (done)**
   - Change: when the indexer is all unit-step ``AxisSlice``s (the abelian
     combine/split embedding path), skip ``make_index_plan``'s full offset
     table and copy the rectangular region with ``memcpy`` along contiguous
     innermost rows (``copy_unit_step_region``). Int/array indexers and
     non-unit steps still use ``make_index_plan``.
   - Re-profile (RelWithDebInfo A/B, u1 abelian eigen): combine dim 64
     ~3.1 ms → ~2.0 ms (~1.5×); split ~1.35 ms → ~0.61 ms (~2.2×); combine
     dim 128 ~81 ms → ~53 ms (~1.5×). ``make_index_plan`` leaves gone;
     remaining cost is ``memmove`` / fusion bookkeeping.
   - Tests: full ``pytest tests/python_tests`` green (13295 passed).

7. **Eigen contiguous reshape shares buffer (done)**
   - Change: ``EigenBlockBackend::Block`` stores its C-ordered payload in a
     ``shared_ptr<vector<byte>>``. ``with_shape`` (used by ``reshape`` /
     ``add_axis`` / ``squeeze_axes``) shares that buffer instead of
     deep-copying; ``copy_of`` still deep-copies. Root cause of nosym dense
     ``combine_legs`` cost: identity ``permute_axes`` + reshape still copied
     the full ``∏d`` buffer (~128 MiB at dim 64).
   - Re-profile (RelWithDebInfo, nosym no_symmetry eigen ``combine_legs``):
     dim 64 ~23 ms → ~2.5 µs (~9000×), flat through dim 128; matches / beats
     numpy (~4.7 µs). Non-identity ``cstyles`` still pay ``permute_copy``.
   - Tests: full ``pytest tests/python_tests`` green (13295 passed).


What not to chase first
-----------------------

* **FTB ``combine_legs`` / ``split_legs`` / ``permute_legs`` / ``make_pipe``** —
  after opts 1+4, FTB combine is ~2 µs and flat through dim 256; split ~1–2 µs.
  Remaining samples are Python / allocator noise.
* **Micro-optimizing nosym ``tdot`` Eigen wrappers** at dim 64 — time is in MKL.
* **Expecting abelian multi-leg ``tdot`` to beat FTB via “simpler” bookkeeping**
  at moderate dim — both are GEMM/memory bound; optimize abelian matrix compose
  and allocation instead.
* **Changing fusion-tree block layout for matrix ``tdot``** — already competitive;
  focus abelian catch-up.


Suggested next experiments (results 2026-12-10)
-----------------------------------------------

1. **FTB combine front-end after opts 1+4 — closed**
   - RelWithDebInfo walls (u1 eigen): combine ~2.0 µs flat (dim 16–128),
     ~3.6 µs at dim 256; split ~1.2–2.2 µs. Long ``perf`` on FTB combine is
     Python/allocator dominated — no ``permute_legs`` / ``make_pipe`` hotspot.
   - Release suite vs 2026-12-09: FTB ``combine_legs`` ~18–70× faster at
     dim ≥64 (e.g. u1 eigen dim 128: 173 µs → 2.3 µs). Do not prioritize
     further FTB combine metadata work.

2. **Release suite with ``mkl_rt`` — done**
   - Output: ``benchmark/results/2026-12-10/release_mkl_rt.json`` (341
     records; ``CMAKE_BUILD_TYPE=Release`` ``-O3``, ``DT_NEEDED``
     ``libmkl_rt.so.3``). Compared to ``2026-12-09/nanobind.json``.
   - Dense ``tdot`` (nosym) at dim 256: ~5–6× faster on eigen/numpy/torch
     (eigen 510 µs → 87 µs). Dim 64 ~flat / slight win. Sector ``tdot`` less
     moved (small GEMMs).
   - Caveat: a first rebuild left ``CMAKE_BUILD_TYPE`` empty (no ``-O3``) and
     looked ~10–20× slow — always verify build type before trusting Release
     numbers.


What to optimize next
---------------------

1. **Abelian ``combine_legs`` / ``split_legs`` (done — opt 6)**
   - Eigen unit-step slice fast path removed ``make_index_plan`` from the
     hot path (~1.5× combine / ~2.2× split at dim 64 RelWithDebInfo).
   - Remaining cost is bulk ``memmove`` plus ``AbelianLegPipe`` fusion
     bookkeeping; further gains need fewer/larger block copies or cheaper
     ``block_ind_map`` / fusion metadata — not more ``set_item`` micro-opts.

2. **Nosym dense eigen ``combine_legs`` (done — opt 7)**
   - Contiguous reshape now shares the Eigen buffer; dim 64 ~23 ms → ~2.5 µs.
   - Remaining: non-identity ``cstyles`` still call ``permute_copy`` (full
     transpose). Only matters for F-style dense pipes; not the default
     ``combine_legs(T,[0,1],[2,3])`` path.
