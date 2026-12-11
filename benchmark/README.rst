LASyTen backend benchmarks
========================

Standalone scripts that assume ``lasyten`` is installed and ``import lasyten`` works.
They sweep tensor size across selectable **symmetry backends**, **block backends**,
and **devices**, timing contraction, decompositions, and leg combine/split.

Results are written as JSON for analysis in ``plot_results.ipynb``
(requires Jupyter / matplotlib; not part of lasyten install requirements).


Quick start
-----------

From the repository root::

    python benchmark/run_benchmarks.py \
        --ops tdot,svd,eigh,combine_legs,split_legs \
        --cases nosym,u1,su2 \
        --symmetry-backends no_symmetry,abelian,fusion_tree \
        --block-backends numpy,torch \
        --devices cpu \
        --dims 16,32,64,128,256 \
        --warmup 2 --repeats 5 \
        --numpy-ref \
        --max-ram 5GB \
        --output benchmark/results/run.json

Or as a module::

    python -m benchmark.run_benchmarks --devices cpu --dims 32,64 --numpy-ref

GPU (ROCm / CUDA Torch)
~~~~~~~~~~~~~~~~~~~~~~~

Host micromamba Torch builds are CPU-only. On this machine the local AMD GPU
(``cuda:0`` via ROCm) is available inside the sibling ``lasyten-docker`` ROCm
image. Use the wrapper so results bind-mount back to the host::

    # list devices inside the container
    benchmark/run_docker.sh rocm --list-devices

    # torch CPU vs GPU on the same ROCm stack
    benchmark/run_docker.sh rocm -- python -m benchmark.run_benchmarks \
        --ops tdot,svd,eigh,combine_legs,split_legs \
        --cases nosym,u1,su2 \
        --symmetry-backends no_symmetry,abelian,fusion_tree \
        --block-backends torch \
        --devices cpu,cuda:0 \
        --dims 16,32,64,128,256 \
        --warmup 2 --repeats 5 \
        --max-ram 32GB \
        --output benchmark/results/rocm_torch_cpu_gpu.json

The suite imports Torch *before* applying ``--max-ram`` so ROCm HIP libraries
can mmap. Use a large finite cap (e.g. ``32GB``) on GPU sweeps: ``5GB`` is too
small for Torch itself, while ``none`` can OOM on dense ``combine_legs`` /
``split_legs`` at dim 256 (rank-4 ≈ 32 GiB).

Rebuild the image after source changes (from ``../lasyten-docker``)::

    ./build.sh rocm

``--max-ram`` defaults to ``5GB`` (``5 * 1024**3`` bytes). It caps the process address
space, the same limit as ``ulimit -v``. If a lasyten configuration cannot allocate
within the cap it is skipped. If only the dense ``--numpy-ref`` path fails, the
lasyten timing is kept and that NumPy reference is skipped. Pass ``--max-ram none``
to disable the cap, or a larger value such as ``--max-ram 16GB`` when the machine
can spare it.

Then open ``benchmark/plot_results.ipynb`` and point ``RESULT_PATHS`` at the JSON file.
The notebook has a **CPU vs GPU** section for torch ``cpu`` / ``cuda:0`` pairs.


What is compared
----------------

Cases (deterministic legs, total dimension near ``--dims``):

===== ========== ========================= =======================================================
Case  Symmetry   Allowed symmetry backends Leg construction
===== ========== ========================= =======================================================
nosym NoSymmetry no_symmetry               ``from_trivial_sector(dim)``
u1    U1         abelian, fusion_tree      charges ``-2..2``, equal multiplicities
su2   SUN(N=2)   fusion_tree               GT sectors ``[0,0],[1,0],[2,0]`` (j=0,½,1), equal mults
===== ========== ========================= =======================================================

Comparing ``u1`` + ``abelian`` vs ``u1`` + ``fusion_tree`` isolates symmetry-backend
overhead on the same block structure. ``nosym`` is the dense lasyten baseline.

The ``su2`` case uses ``lasyten.SUN(N=2, ...)`` (not the deprecated ``_SU2``).
It needs the standard SU(N) HDF5 symbol files for N=2 (CG hweight 20, F/R hweight 6),
from ``su_n_data_path`` or the ``external/SUN_symbols`` git submodule.

Operations:

* ``tdot`` — square-map contraction
* ``svd`` / ``eigh`` — decompositions on square maps (``eigh`` uses ``A + A.hc``)
* ``combine_legs`` / ``split_legs`` — rank-4 tensors (two legs per (co)domain)

Dense NumPy reference (``--numpy-ref``):

* Emits extra JSON rows with ``impl="numpy"``, ``symmetry_backend="dense"``,
  ``block_backend="numpy"``, ``device="cpu"``
* Timed once per ``(op, case, dim, dtype)`` (deduped across lasyten backend/device combos)
* Uses ``to_numpy(understood_braiding=True)`` then ``numpy.tensordot`` /
  ``numpy.linalg.svd`` / ``eigh`` / transpose+reshape combine/split

Block backends / aliases (via ``lasyten.get_backend``):

* ``numpy`` / ``cpu`` — NumPy on CPU
* ``eigen`` — Eigen/LAPACK on CPU (pair with ``--devices cpu``)
* ``torch`` — PyTorch (pass ``--devices cpu``, ``cuda:0``, or ``mps:0``)
* ``gpu`` — Torch with default CUDA device (pair with ``--devices cuda:0``)
* ``apple_silicon`` — Torch MPS (pair with ``--devices mps:0``)

Incompatible combinations (e.g. ``numpy`` + ``cuda``, ``su2`` + ``abelian``) are skipped.


CLI flags
---------

============================  ===================================================================
Flag                          Meaning
============================  ===================================================================
``--ops``                     ``tdot``, ``svd``, ``eigh``, ``combine_legs``, ``split_legs``
``--cases``                   ``nosym``, ``u1``, ``su2``
``--symmetry-backends``       ``no_symmetry``, ``abelian``, ``fusion_tree``
``--block-backends``          ``numpy``, ``torch``, ``eigen``, ``cpu``, ``gpu``, ``apple_silicon``
``--devices``                 e.g. ``cpu``, ``cuda:0``, ``mps:0``
``--dims``                    Target leg dimensions (actual dim may differ for charged cases)
``--dtype``                   ``float64`` (default), ``float32``, ``complex64``, ``complex128``
``--warmup`` / ``--repeats``  Timing iterations
``--numpy-ref``               Also time dense NumPy analogues (deduped)
``--max-ram``                 Address-space cap (default ``5GB``). ``0`` or ``none`` disables it.
                              Oversized lasyten configs are skipped; oversized
                              ``--numpy-ref`` densifies are skipped while keeping lasyten.
``--output``                  JSON path (default ``benchmark/results/run.json``)
``--list-devices``            Print availability of requested devices and exit
============================  ===================================================================


Interpreting results
--------------------

JSON layout::

    {
      "metadata": {
        "lasyten_version": "...",
        "lasyten_commit_id": "...",
        "hostname": "...",
        "started_at": "YYYY-MM-DDTHH:MM",
        "environment": { "kind": "micromamba", "name": "dev", "prefix": "..." },
        "compile": { "cmake_build_type": "Debug", "...": "..." },
        "max_ram_bytes": 5368709120,
        "..."
      },
      "results": [ { "op": "tdot", "impl": "lasyten", "...": "..." }, ... ]
    }

``environment.kind`` is ``venv``, ``micromamba``, ``mamba``, or ``conda`` when the
interpreter prefix is one of those, and ``null`` otherwise (for example system
Python). The name is ``CONDA_DEFAULT_ENV`` when that prefix is active, otherwise
the directory under ``envs/``. Conda-family detection uses ``conda-meta`` on
``sys.prefix``, so it still works when that env's Python is invoked by path.
``micromamba`` / ``mamba`` / ``conda`` is chosen from the prefix path, then the
active ``CONDA_EXE`` or ``MAMBA_EXE``, then the latest ``# cmd:`` line in
``conda-meta/history``. ``MAMBA_EXE`` alone does not mark an environment: the
micromamba shell hook sets it even for system Python.

Each result row includes ``impl`` (``lasyten`` or ``numpy``), ``mean`` / ``median`` /
``min`` / ``stdev`` wall times, plus ``actual_dim``, ``num_blocks``, and backend metadata.

* At **small** ``actual_dim``, symmetry-backend bookkeeping often dominates: expect
  ``fusion_tree`` slower than ``abelian``, and both slower than ``nosym``.
* At **large** ``actual_dim``, block GEMM/SVD cost dominates: Torch CUDA/MPS can
  pull ahead of NumPy/CPU when the dense blocks are large enough.
* With ``--numpy-ref``, compare lasyten rows to the matching ``impl=numpy`` baseline
  for the same ``op`` / ``case`` / ``actual_dim``.


Layout
------

* ``common.py`` — timing, device checks, RAM cap, JSON I/O
* ``cases.py`` — deterministic spaces / tensor builders
* ``dense_numpy.py`` — dense export and NumPy combine/split helpers
* ``bench_*.py`` — per-op runners
* ``run_benchmarks.py`` — CLI
* ``plot_results.ipynb`` — plots
* ``results/`` — generated JSON (gitignored)
