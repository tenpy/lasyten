Profiling findings (2026-12-09)
===============================

Environment: RelWithDebInfo (``-O2 -g -DNDEBUG -fno-omit-frame-pointer``),
``build/profile``, sequential MKL. Tools: ``perf`` (DWARF call graphs) +
FlameGraph; spot checks with ``py-spy --native``.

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
closed on map×map ``tdot``. Remaining difference is noise / residual alloc at
this size (see opt 3).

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
**0%**. Remaining time is sector fusion / Python / allocator noise; the hot
loop is short enough that ``perf`` mostly samples process startup unless
iterations are very large.

``split_legs`` U(1) fusion_tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

~1.3 µs/iter. Spread across shared_ptr / string / ``split_legs`` metadata — no
block reshape, no ``combine_permutations``. Confirms the asymmetric
combine/split story from the timing suite.

``tdot_matrix`` nosym + eigen
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

~11 µs/iter. **~79% leaf in MKL GEMM** (kernel + packing). Healthy dense path;
little lasyten overhead to reclaim at this size.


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

3. **Reduce abelian BlockPtr / allocation churn (pending)**
   - Evidence (baseline): malloc/new/delete dominated abelian matrix leaves;
     after opt 2 the map path is already near FTB, so further wins are smaller
     on ``tdot_matrix`` but still help multi-leg / dtype conversion / temps in
     the general worker.
   - Idea: reuse scratch blocks, avoid redundant ``reshape``/``to_dtype``
     copies when shapes/dtypes already match; fewer temporary ``shared_ptr``
     block wrappers.

4. **TensorProduct / sector rebuild on combine (smaller than (1); open)**
   - After opt 1 this is a larger *relative* share of remaining combine time.
   - Idea: cache or reuse sector tables when pipe factors do not change the
     fused charge content (similar to how ``split_legs`` reuses parent
     ``sector_decomposition``).

5. **Eigen / MKL threading (env / link, not algorithm)**
   - Prefer ``libmkl_intel_thread`` / ``mkl_rt`` in CMake when available for
     fair Release comparisons; orthogonal to symmetry overhead.


What not to chase first
-----------------------

* **FTB ``split_legs``** — already ~1 µs metadata.
* **Micro-optimizing nosym ``tdot`` Eigen wrappers** at dim 64 — time is in MKL.
* **Expecting abelian multi-leg ``tdot`` to beat FTB via “simpler” bookkeeping**
  at moderate dim — both are GEMM/memory bound; optimize abelian matrix compose
  and allocation instead.
* **Changing fusion-tree block layout for matrix ``tdot``** — already competitive;
  focus abelian catch-up.


Suggested next experiments
--------------------------

1. Reduce abelian BlockPtr / allocation churn on compose (esp. general worker
   and remaining map-path temps).
2. Optionally re-link with threaded MKL and re-run nosym / large-dim ``tdot``
   for a fair BLAS baseline.
