Profiling findings (2026-12-09)
===============================

Environment: RelWithDebInfo (``-O2 -g -DNDEBUG -fno-omit-frame-pointer``),
``build/profile``, sequential MKL. Tools: ``perf`` (DWARF call graphs) +
FlameGraph; spot checks with ``py-spy --native``.

Wall-clock context also uses the Release suite in
``benchmark/results/2026-12-09/nanobind.json``.

Priority profiles (dim=64, ~8 s each) live under ``benchmark/profiling/results/``
(gitignored). Leaf % below are from ``*.folded`` top-of-stack summaries.


What the profiles show
----------------------

``tdot_matrix`` U(1) abelian vs fusion_tree (eigen)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

======= ========== ========================= ==================================
Backend mean/iter  leaf MKL                  leaf alloc / compose
======= ========== ========================= ==================================
abelian ~7.8 µs    ~11% ``dgemm``            ~26% malloc/new/delete; ~2% ``abelian_compose_worker``
fusion  ~4.0 µs    ~19% ``dgemm`` (+ copies) ~17% alloc; more time already in GEMM
======= ========== ========================= ==================================

Abelian is slower here because **bookkeeping and BlockPtr churn** dominate, not
GEMM. Fusion-tree matrix compose is a thin sorted match + ``matrix_dot``, so a
larger share of the same physical products shows up as MKL.

``tdot_multileg`` U(1) abelian vs fusion_tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Both ~2.0 ms/iter at dim 64. Leaves are ~23% ``dgemm_kernel`` plus large
``[unknown]`` / ``memset`` / ``memmove`` (block backend / Eigen buffer traffic).
Symmetry-backend leaf share is small (abelian ~1%, FTB ~4%). At this size the
**general multi-leg contraction is GEMM/memory bound**; abelian vs FTB parity
matches that.

``combine_legs`` U(1) fusion_tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

~43 µs/iter. **~83% leaf in ``lasyten::combine_permutations``**, ~4%
``inverse_permutation``, small amounts in sector fusion
(``calc_sectors_of_spaces``, ``_multiple_fusion_broadcast``). No MKL.

``combine_permutations`` materializes a flat index map of size
``∏ leg.dim`` (here ~60²). That matches the rising combine scaling in the
Release plots and explains why FTB ``combine_legs`` is costly while
``split_legs`` is flat.

``split_legs`` U(1) fusion_tree
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

~1.3 µs/iter. Spread across shared_ptr / string / ``split_legs`` metadata — no
block reshape, no ``combine_permutations``. Confirms the asymmetric
combine/split story from the timing suite.

``tdot_matrix`` nosym + eigen
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

~11 µs/iter. **~79% leaf in MKL GEMM** (kernel + packing). Healthy dense path;
little lasyten overhead to reclaim at this size.


Ranked optimization opportunities
---------------------------------

1. **FTB / LegPipe ``combine_permutations`` (highest leverage, low risk)**
   - Evidence: 83% of ``combine_legs`` samples; Release combine scales with dim
     while split does not; backend ``combine_legs`` is already a data no-op.
   - Idea: skip building the dense combined basis map when all factor
     ``basis_perm``s are absent or identity; keep ``nullopt`` / lazy pipe
     axis metadata. Only pay ``O(∏ d_i)`` when a custom perm is actually set.
   - Gain: large for combine-heavy MPS/MPO style flows; no change to
     contraction numerics when perms are trivial (the usual case).

2. **Abelian 1+1 ``compose`` fast path (high leverage on matrix ``tdot``)**
   - Evidence: abelian matrix ``tdot`` ~2× slower than FTB at dim 64 in
     profiles (~7.8 µs vs ~4.0 µs); alloc ~26% vs FTB’s thinner path; multi-leg
     ``tdot`` is already GEMM-bound and similar for both backends.
   - Idea: special-case ``AbelianBackend::compose`` when each tensor is a
     single contracted leg (map×map), mirroring FTB’s
     ``iter_common_sorted_1d`` + ``matrix_dot`` without pack/lexsort/group/
     reshape in ``abelian_compose_worker``.
   - Gain: closes much of the abelian-vs-FTB gap on square maps; keep the
     general worker for multi-leg / partial compose (still needed).

3. **Reduce abelian BlockPtr / allocation churn (medium leverage)**
   - Evidence: malloc/new/delete dominate abelian matrix leaves more than
     ``abelian_compose_worker`` itself.
   - Idea: reuse scratch blocks, avoid redundant ``reshape``/``to_dtype``
     copies when shapes/dtypes already match; fewer temporary ``shared_ptr``
     block wrappers in the compose worker.
   - Gain: helps all abelian sizes; complements (2).

4. **TensorProduct / sector rebuild on combine (smaller than (1))**
   - Evidence: small % in ``calc_sectors_of_spaces`` /
     ``_multiple_fusion_broadcast`` next to ``combine_permutations``.
   - Idea: cache or reuse sector tables when pipe factors do not change the
     fused charge content (similar to how ``split_legs`` reuses parent
     ``sector_decomposition``).
   - Gain: secondary after (1).

5. **Eigen / MKL threading (env / link, not algorithm)**
   - Evidence: nosym path is already GEMM-bound; Debug vs Release earlier
     showed sequential ``libmkl_sequential`` vs NumPy/Torch threaded MKL.
   - Idea: prefer ``libmkl_intel_thread`` / ``mkl_rt`` in CMake when available
     for fair Release comparisons; not a substitute for (1)–(3).
   - Gain: large dense / large-block GEMM and LAPACKE; orthogonal to symmetry
     overhead.


What not to chase first
-----------------------

* **FTB ``split_legs``** — already ~1 µs metadata.
* **Micro-optimizing nosym ``tdot`` Eigen wrappers** at dim 64 — time is in MKL.
* **Expecting abelian multi-leg ``tdot`` to beat FTB via “simpler” bookkeeping**
  at moderate dim — both are GEMM/memory bound; optimize abelian matrix compose
  and allocation instead.
* **Changing fusion-tree block layout for matrix ``tdot``** — already competitive;
  focus abelian catch-up and pipe metadata.


Suggested next experiments
--------------------------

1. Prototype skipping ``combine_permutations`` when all factor
   ``has_custom_basis_perm()`` is false; re-profile ``combine_legs``.
2. Prototype abelian map×map compose fast path; compare ``tdot_matrix`` abelian
   vs fusion_tree flamegraphs and Release timings.
3. Optionally re-link with threaded MKL and re-run nosym / large-dim ``tdot``
   for a fair BLAS baseline.
