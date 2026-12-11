LASyTen profiling
================

Harness to sample the same ops as ``benchmark/`` (plus multi-leg ``tdot``) under
``perf`` / FlameGraph and ``py-spy``. Intended for RelWithDebInfo builds with
frame pointers so call stacks through ``_core`` are readable.

GPU workloads use ``--block-backend torch --device cuda:0``. Host micromamba
Torch is CPU-only; run those through ``benchmark/run_docker.sh rocm`` (ROCm
image). ``run_workload.py`` synchronizes CUDA/HIP before each timing sample.
``perf`` / ``py-spy`` still profile the host process (CPU side of the launch);
GPU kernel sampling needs ROCProfiler / similar and is out of scope here.

Profile build
-------------

Use a RelWithDebInfo editable install into a separate build tree (leave Debug
and Release trees untouched if you keep those)::

    cd /path/to/lasyten
    CXXFLAGS="-fno-omit-frame-pointer" \
      python -m pip install \
      --no-build-isolation --no-deps -e . \
      -C cmake.build-type=RelWithDebInfo \
      -C build-dir=build/profile

Point the harness at that interpreter with ``LASYTEN_PROFILE_PYTHON`` if it is
not the ``python`` / ``python3`` on your ``PATH``.

Required tools
--------------

* ``perf`` (Linux)
* FlameGraph scripts on ``PATH``: ``stackcollapse-perf.pl``, ``flamegraph.pl``
  (override with ``STACKCOLLAPSE`` / ``FLAMEGRAPH``)
* Optional: Hotspot (open ``*.perf.data``), ``py-spy`` on ``PATH`` (or set
  ``PYSPY``)

Workloads
---------

================== =============================================================
Name               Loop body
================== =============================================================
``tdot_matrix``    square-map ``tdot(A, B, 'j', 'i')``
``tdot_multileg``  rank-3 ``tdot(A, B, 'b', 'b')`` (not matrix compose)
``combine_legs``   ``combine_legs(T, [0, 1], [2, 3])`` on a rank-4 tensor
``split_legs``     combine once in setup, then ``split_legs``
``svd`` / ``eigh`` same as the timing suite
================== =============================================================

Record profiles
---------------

From the repository root::

    # perf + SVG flamegraph (+ top-leaf summary on stdout)
    benchmark/profiling/run_perf.sh \
      --workload tdot_matrix --case u1 --symmetry-backend abelian \
      --block-backend eigen --dim 64 --iterations 3000

    # py-spy native flamegraph
    benchmark/profiling/run_pyspy.sh \
      --workload tdot_matrix --case u1 --symmetry-backend abelian \
      --block-backend eigen --dim 64 --duration 10

Outputs land in ``benchmark/profiling/results/`` (gitignored): ``*.perf.data``,
``*.folded``, ``*.svg``. Open ``*.perf.data`` in Hotspot for interactive stacks.

Dry-run without sampling::

    python benchmark/profiling/run_workload.py \
      --workload combine_legs --case u1 --symmetry-backend fusion_tree \
      --block-backend eigen --dim 64 --iterations 200

GPU hot loop (ROCm Docker; times include ``torch.cuda.synchronize``)::

    benchmark/run_docker.sh rocm -- python benchmark/profiling/run_workload.py \
      --workload tdot_matrix --case u1 --symmetry-backend abelian \
      --block-backend torch --device cuda:0 --dim 128 --iterations 500

Findings
--------

See ``FINDINGS.rst`` in this directory for ranked optimization opportunities
from recorded profiles (RelWithDebInfo + Release timing context).
