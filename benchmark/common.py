"""Shared helpers for lasyten benchmarks: backends, timing, JSON I/O."""

from __future__ import annotations

import json
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import lasyten as lasy

# Known string names accepted by ``lasyten.get_backend``.
SYMMETRY_BACKENDS = ('no_symmetry', 'abelian', 'fusion_tree')
BLOCK_BACKENDS = ('numpy', 'torch', 'eigen', 'cpu', 'gpu', 'apple_silicon')
DTYPE_MAP = {
    'float32': lasy.float32,
    'float64': lasy.float64,
    'complex64': lasy.complex64,
    'complex128': lasy.complex128,
}


@dataclass(frozen=True)
class TimingResult:
    """Statistics from a timed callable."""

    mean: float
    median: float
    min: float
    stdev: float
    repeats: int
    warmup: int


@dataclass
class BenchmarkRecord:
    """One timed benchmark configuration and its timing stats."""

    op: str
    case: str
    symmetry: str
    symmetry_backend: str
    block_backend: str
    device: str
    dim: int
    actual_dim: int
    num_blocks: int | None
    dtype: str
    mean: float
    median: float
    min: float
    stdev: float
    repeats: int
    warmup: int
    impl: str = 'lasyten'
    extra: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if d.get('extra') is None:
            d.pop('extra', None)
        return d


def parse_csv_list(value: str | None) -> list[str]:
    """Split a comma-separated CLI string into stripped non-empty parts."""
    if value is None or value.strip() == '':
        return []
    return [part.strip() for part in value.split(',') if part.strip()]


def parse_int_list(value: str) -> list[int]:
    """Parse a comma-separated list of integers."""
    return [int(x) for x in parse_csv_list(value)]


# Byte sizes are powers of 1024, matching ``ulimit -v`` / ``RLIMIT_AS``.
_RAM_LIMIT_RE = re.compile(r'^(\d+(?:\.\d+)?)([a-z]*)$')
_RAM_LIMIT_UNITS = {
    '': 1,
    'b': 1,
    'k': 1024,
    'kb': 1024,
    'ki': 1024,
    'kib': 1024,
    'm': 1024**2,
    'mb': 1024**2,
    'mi': 1024**2,
    'mib': 1024**2,
    'g': 1024**3,
    'gb': 1024**3,
    'gi': 1024**3,
    'gib': 1024**3,
    't': 1024**4,
    'tb': 1024**4,
    'ti': 1024**4,
    'tib': 1024**4,
}
_RAM_LIMIT_UNLIMITED = frozenset({'0', 'none', 'unlimited', 'inf', 'infinity'})


def parse_ram_limit(value: str) -> int | None:
    """Parse a memory cap into bytes.

    ``0``, ``none``, and ``unlimited`` mean no cap. ``KB`` / ``MB`` / ``GB`` / ``TB``
    (and the short forms ``K`` / ``M`` / ``G`` / ``T``) are powers of 1024.
    """
    text = value.strip().lower().replace(' ', '').replace('_', '')
    if text in _RAM_LIMIT_UNLIMITED:
        return None
    match = _RAM_LIMIT_RE.match(text)
    if match is None:
        raise ValueError(f'Invalid RAM limit {value!r}; expected a size such as 5GB or 512MB, or 0/none for no limit')
    number = float(match.group(1))
    unit = match.group(2)
    if unit not in _RAM_LIMIT_UNITS:
        raise ValueError(f'Invalid RAM limit unit {unit!r} in {value!r}; choose from B, KB, MB, GB, TB')
    nbytes = round(number * _RAM_LIMIT_UNITS[unit])
    if nbytes < 1:
        return None
    return nbytes


def format_ram_limit(num_bytes: int) -> str:
    """Format a byte count with the same 1024-based units as ``parse_ram_limit``."""
    if num_bytes < 0:
        raise ValueError(f'byte count must be >= 0, got {num_bytes}')
    for size, suffix in ((1024**4, 'TB'), (1024**3, 'GB'), (1024**2, 'MB'), (1024, 'KB')):
        if num_bytes < size:
            continue
        whole, rem = divmod(num_bytes, size)
        if rem == 0:
            return f'{whole}{suffix}'
        return f'{num_bytes / size:.2f}{suffix}'
    return f'{num_bytes}B'


def apply_ram_limit(num_bytes: int) -> int:
    """Cap this process's address space at ``num_bytes`` bytes.

    Uses ``resource.RLIMIT_AS`` (the same limit as ``ulimit -v``). Further
    allocations that would pass the cap fail, instead of growing until the OS
    OOM-kills the process. Returns the cap actually installed, which can be
    lower when a hard limit is already set.
    """
    if num_bytes < 1:
        raise ValueError('RAM limit must be a positive number of bytes')
    try:
        import resource
    except ImportError as exc:  # pragma: no cover - non-Unix
        raise RuntimeError('Cannot apply a RAM limit: the resource module is unavailable') from exc
    if not hasattr(resource, 'RLIMIT_AS'):
        raise RuntimeError('Cannot apply a RAM limit: RLIMIT_AS is not supported on this platform')
    _soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY and hard > 0 and num_bytes > hard:
        num_bytes = int(hard)
    try:
        resource.setrlimit(resource.RLIMIT_AS, (num_bytes, num_bytes))
    except (ValueError, OSError) as exc:  # fmt: skip
        raise RuntimeError(f'Cannot apply RAM limit of {num_bytes} bytes: {exc}') from exc
    return num_bytes


def process_address_space_bytes() -> int | None:
    """Current virtual address space in bytes (Linux ``VmSize``), or None if unknown."""
    try:
        text = Path('/proc/self/status').read_text(encoding='utf-8', errors='replace')
    except OSError:
        return None
    for line in text.splitlines():
        if line.startswith('VmSize:'):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                return int(parts[1]) * 1024
    return None


def release_allocator_caches() -> None:
    """Drop unreachable objects and return free heap pages to the OS.

    Large tensor buffers are released when the benchmark function returns.
    ``malloc_trim`` hands leftover glibc arenas back so the address-space cap
    tracks live data across configurations.
    """
    import gc

    gc.collect()
    try:
        import ctypes

        ctypes.CDLL('libc.so.6').malloc_trim(0)
    except (OSError, AttributeError):  # fmt: skip
        pass


def is_memory_limit_error(exc: BaseException) -> bool:
    """Whether ``exc`` is an allocation failure (RAM cap or genuine OOM)."""
    import errno

    if isinstance(exc, MemoryError):
        return True
    if isinstance(exc, OSError) and exc.errno == errno.ENOMEM:
        return True
    message = str(exc).lower()
    return any(
        phrase in message
        for phrase in (
            'not enough memory',
            'out of memory',
            'cannot allocate memory',
            "can't allocate memory",
            'unable to allocate',
        )
    )


def run_numpy_ref(factory: Callable[[], BenchmarkRecord]) -> BenchmarkRecord | None:
    """Build a dense NumPy reference record, or return ``None`` if it OOMs.

    LASyTen timings should already be finished before calling this. A memory
    failure here drops only the NumPy reference, not the lasyten result.
    """
    release_allocator_caches()
    try:
        return factory()
    except Exception as exc:
        if is_memory_limit_error(exc):
            release_allocator_caches()
            return None
        raise


def resolve_dtype(name: str):
    """Map a dtype name string to a lasyten ``Dtype``."""
    key = name.lower()
    if key not in DTYPE_MAP:
        raise ValueError(f'Unknown dtype {name!r}; choose from {sorted(DTYPE_MAP)}')
    return DTYPE_MAP[key]


def normalize_block_backend(name: str) -> str:
    """Canonicalize block-backend aliases used by ``get_backend``."""
    aliases = {
        'cpu': 'numpy',
        'gpu': 'torch',
        'apple_silicon': 'torch',
    }
    return aliases.get(name, name)


def device_compatible(block_backend: str, device: str) -> bool:
    """Return whether ``device`` is usable with the given block backend."""
    bb = normalize_block_backend(block_backend)
    # Aliases imply a default device; still allow explicit override when sensible.
    if block_backend == 'gpu':
        return device.startswith('cuda')
    if block_backend == 'apple_silicon':
        return device.startswith('mps')
    if bb == 'numpy':
        return device in ('cpu', 'cpu:0')
    if bb == 'eigen':
        return device in ('cpu', 'cpu:0')
    if bb == 'torch':
        return device.startswith('cpu') or device.startswith('cuda') or device.startswith('mps')
    return False


def get_tensor_backend(symmetry_backend: str, block_backend: str):
    """Create a tensor backend via ``lasyten.get_backend``."""
    return lasy.get_backend(symmetry_backend, block_backend)


def sync_device(device: str) -> None:
    """Synchronize asynchronous device work before stopping the timer."""
    if not device.startswith('cuda'):
        return
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def device_available(device: str) -> bool:
    """Check whether a device string is currently usable."""
    if device in ('cpu', 'cpu:0'):
        return True
    if device.startswith('cuda'):
        try:
            import torch
        except ImportError:
            return False
        if not torch.cuda.is_available():
            return False
        if ':' in device:
            index = int(device.split(':', 1)[1])
            return index < torch.cuda.device_count()
        return True
    if device.startswith('mps'):
        try:
            import torch
        except ImportError:
            return False
        return bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())
    return False


def time_call(
    fn: Callable[[], Any],
    *,
    warmup: int = 2,
    repeats: int = 5,
    device: str = 'cpu',
) -> TimingResult:
    """Time ``fn`` with warmups and optional device sync."""
    if repeats < 1:
        raise ValueError('repeats must be >= 1')
    for _ in range(max(0, warmup)):
        fn()
        sync_device(device)

    samples: list[float] = []
    for _ in range(repeats):
        sync_device(device)
        t0 = time.perf_counter()
        fn()
        sync_device(device)
        samples.append(time.perf_counter() - t0)

    stdev = statistics.stdev(samples) if len(samples) > 1 else 0.0
    return TimingResult(
        mean=statistics.mean(samples),
        median=statistics.median(samples),
        min=min(samples),
        stdev=stdev,
        repeats=repeats,
        warmup=warmup,
    )


def num_blocks_of(tensor) -> int | None:
    """Best-effort block count from tensor backend data."""
    data = getattr(tensor, 'data', None)
    if data is None:
        return None
    blocks = getattr(data, 'blocks', None)
    if blocks is not None:
        try:
            return len(blocks)
        except TypeError:
            pass
    block_inds = getattr(data, 'block_inds', None)
    if block_inds is not None:
        try:
            return int(len(block_inds))
        except TypeError:
            pass
    # NoSymmetryBackend stores a single dense block as ``data``.
    if hasattr(data, 'shape') and hasattr(data, 'to_numpy'):
        return 1
    return None


def _read_cmake_cache(cache_path: Path) -> dict[str, str]:
    """Parse selected entries from a CMakeCache.txt file."""
    keys = (
        'CMAKE_BUILD_TYPE',
        'CMAKE_CXX_COMPILER',
        'CMAKE_CXX_FLAGS',
        'CMAKE_CXX_FLAGS_DEBUG',
        'CMAKE_CXX_FLAGS_RELEASE',
        'CMAKE_CXX_FLAGS_RELWITHDEBINFO',
        'CMAKE_CXX_FLAGS_MINSIZEREL',
    )
    wanted = set(keys)
    found: dict[str, str] = {}
    try:
        text = cache_path.read_text(encoding='utf-8', errors='replace')
    except OSError:
        return found
    for line in text.splitlines():
        if not line or line.startswith('//') or line.startswith('#'):
            continue
        # KEY:TYPE=VALUE
        if ':' not in line or '=' not in line:
            continue
        key_type, _, value = line.partition('=')
        key = key_type.split(':', 1)[0]
        if key in wanted:
            found[key] = value
    return found


def _guess_cmake_cache_paths() -> list[Path]:
    """Candidate CMakeCache.txt locations for an editable / in-tree build.

    Prefer the newest existing cache so a Release tree under ``build/release``
    wins over an older Debug ``build/CMakeCache.txt`` (and vice versa).
    """
    candidates: list[Path] = []
    # Repo root next to the installed/editable ``lasyten`` package.
    pkg_root = Path(lasy.__file__).resolve().parent.parent
    for root in (pkg_root, Path.cwd()):
        candidates.append(root / 'build' / 'CMakeCache.txt')
        candidates.append(root / 'build' / 'release' / 'CMakeCache.txt')
        candidates.append(root / 'build' / 'profile' / 'CMakeCache.txt')
    # Deduplicate, then newest mtime first among paths that exist.
    seen: set[Path] = set()
    unique: list[Path] = []
    for path in candidates:
        if path in seen:
            continue
        seen.add(path)
        unique.append(path)
    existing = [p for p in unique if p.is_file()]
    existing.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    missing = [p for p in unique if not p.is_file()]
    return existing + missing


def collect_compile_info() -> dict[str, Any]:
    """Best-effort compile / build-type info for reproducibility notes."""
    import os

    info: dict[str, Any] = {
        'python_debug': __debug__,
        'cxxflags_env': os.environ.get('CXXFLAGS') or None,
        'cflags_env': os.environ.get('CFLAGS') or None,
        'cmake_build_type': None,
        'cmake_cxx_compiler': None,
        'cmake_cxx_flags': None,
        'cmake_cxx_flags_for_build_type': None,
        'cmake_cache': None,
    }
    for cache_path in _guess_cmake_cache_paths():
        if not cache_path.is_file():
            continue
        cache = _read_cmake_cache(cache_path)
        if not cache:
            continue
        build_type = cache.get('CMAKE_BUILD_TYPE') or ''
        info['cmake_cache'] = str(cache_path)
        info['cmake_build_type'] = build_type or None
        info['cmake_cxx_compiler'] = cache.get('CMAKE_CXX_COMPILER') or None
        info['cmake_cxx_flags'] = cache.get('CMAKE_CXX_FLAGS') or None
        bt_key = f'CMAKE_CXX_FLAGS_{build_type.upper()}' if build_type else None
        if bt_key and bt_key in cache:
            info['cmake_cxx_flags_for_build_type'] = cache[bt_key] or None
        break
    return info


def _same_path(left: str | Path, right: str | Path) -> bool:
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:
        return Path(left) == Path(right)


def _tool_from_executable(exe: str) -> str | None:
    """Map a conda-family executable path to ``micromamba``, ``mamba``, or ``conda``."""
    name = Path(exe).name.lower()
    if name.endswith('.exe'):
        name = name[:-4]
    if name == 'micromamba':
        return 'micromamba'
    if name == 'mamba':
        return 'mamba'
    if name == 'conda':
        return 'conda'
    return None


def _tool_from_prefix_path(prefix: Path) -> str | None:
    """Infer the env manager from well-known install-root directory names."""
    parts = {part.lower() for part in prefix.parts}
    if 'micromamba' in parts:
        return 'micromamba'
    if parts & {'mambaforge', 'miniforge', 'miniforge3'}:
        return 'mamba'
    if parts & {'anaconda', 'anaconda3', 'miniconda', 'miniconda3'}:
        return 'conda'
    return None


def _tool_from_conda_history(history: Path) -> str | None:
    """Use the latest ``# cmd:`` line in ``conda-meta/history`` that names a known tool."""
    try:
        lines = history.read_text(encoding='utf-8', errors='replace').splitlines()
    except OSError:
        return None
    found: str | None = None
    for line in lines:
        if not line.startswith('# cmd:'):
            continue
        rest = line[len('# cmd:') :].strip()
        if not rest:
            continue
        if rest[0] in {'"', "'"}:
            quote = rest[0]
            end = rest.find(quote, 1)
            token = rest[1:end] if end > 1 else rest.strip(quote)
        else:
            token = rest.split(None, 1)[0]
        tool = _tool_from_executable(token)
        if tool:
            found = tool
    return found


def _active_conda_tool(prefix: Path) -> str | None:
    """Tool that activated this prefix, when ``CONDA_PREFIX`` matches it.

    ``MAMBA_EXE`` is set by the micromamba shell hook even outside an env, so it
    counts only together with a matching ``CONDA_PREFIX``.
    """
    import os

    conda_prefix = os.environ.get('CONDA_PREFIX')
    if not conda_prefix or not _same_path(conda_prefix, prefix):
        return None
    for key in ('CONDA_EXE', 'MAMBA_EXE'):
        exe = os.environ.get(key)
        if not exe:
            continue
        tool = _tool_from_executable(exe)
        if tool:
            return tool
    return None


def _conda_env_name(prefix: Path) -> str:
    import os

    conda_prefix = os.environ.get('CONDA_PREFIX')
    if conda_prefix and _same_path(conda_prefix, prefix):
        name = os.environ.get('CONDA_DEFAULT_ENV')
        if name:
            return name
    if prefix.parent.name == 'envs':
        return prefix.name
    if (prefix / 'condabin').is_dir() or (prefix / 'pkgs').is_dir() or (prefix / 'envs').is_dir():
        return 'base'
    return prefix.name


def collect_environment_info() -> dict[str, Any]:
    """Identify the interpreter's venv or conda-family environment.

    ``kind`` is ``venv``, ``micromamba``, ``mamba``, ``conda``, or ``None`` when
    the interpreter is not inside one of those environments. A conda-family env
    is recognized from ``conda-meta`` on ``sys.prefix`` (so a direct path to that
    env's Python counts). The manager is taken from the prefix path, then from
    the active ``CONDA_EXE`` / ``MAMBA_EXE`` when ``CONDA_PREFIX`` matches, then
    from ``conda-meta/history``.
    """
    import sys

    prefix = Path(sys.prefix).resolve()
    base = Path(sys.base_prefix).resolve()
    info: dict[str, Any] = {
        'kind': None,
        'name': None,
        'prefix': str(prefix),
    }
    if (prefix / 'conda-meta').is_dir():
        info['kind'] = (
            _tool_from_prefix_path(prefix)
            or _active_conda_tool(prefix)
            or _tool_from_conda_history(prefix / 'conda-meta' / 'history')
            or 'conda'
        )
        info['name'] = _conda_env_name(prefix)
        return info
    # Stdlib venv, virtualenv, and uv all write ``pyvenv.cfg``. Conda-family
    # prefixes are handled above and are not labeled as venvs.
    if prefix != base and (prefix / 'pyvenv.cfg').is_file():
        info['kind'] = 'venv'
        info['name'] = prefix.name
    return info


def collect_run_metadata(*, cli_args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Gather host / version / compile metadata at the start of a benchmark run."""
    import platform
    import sys
    from datetime import datetime

    import numpy

    try:
        import torch

        torch_version = getattr(torch, '__version__', None)
    except ImportError:
        torch_version = None

    started = datetime.now().astimezone().strftime('%Y-%m-%dT%H:%M')
    return {
        'lasyten_version': getattr(lasy, '__version__', None),
        'lasyten_commit_id': getattr(lasy, '__commit_id__', None),
        'hostname': platform.node(),
        'started_at': started,
        'python_version': sys.version.replace('\n', ' '),
        'numpy_version': numpy.__version__,
        'torch_version': torch_version,
        'platform': platform.platform(),
        'environment': collect_environment_info(),
        'compile': collect_compile_info(),
        'cli': cli_args,
    }


def save_results(
    path: str | Path,
    records: Sequence[BenchmarkRecord],
    *,
    metadata: dict[str, Any] | None = None,
) -> None:
    """Write benchmark records as JSON with a top-level metadata section."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        'metadata': metadata if metadata is not None else {},
        'results': [r.to_dict() for r in records],
    }
    out.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')


def load_results(path: str | Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Load a results file.

    Supports the current ``{metadata, results}`` object and legacy bare lists.
    Returns ``(metadata, records)``.
    """
    raw = json.loads(Path(path).read_text(encoding='utf-8'))
    if isinstance(raw, list):
        return {}, raw
    if isinstance(raw, dict) and 'results' in raw:
        meta = raw.get('metadata') or {}
        if not isinstance(meta, dict):
            meta = {}
        results = raw['results']
        if not isinstance(results, list):
            raise ValueError(f'Invalid results payload in {path}')
        return meta, results
    raise ValueError(f'Unrecognized benchmark results format in {path}')


def make_record(
    *,
    op: str,
    case: str,
    symmetry: str,
    symmetry_backend: str,
    block_backend: str,
    device: str,
    dim: int,
    actual_dim: int,
    num_blocks: int | None,
    dtype: str,
    timing: TimingResult,
    impl: str = 'lasyten',
    extra: dict[str, Any] | None = None,
) -> BenchmarkRecord:
    """Build a ``BenchmarkRecord`` from timing + metadata."""
    return BenchmarkRecord(
        op=op,
        case=case,
        symmetry=symmetry,
        symmetry_backend=symmetry_backend,
        block_backend=normalize_block_backend(block_backend),
        device=device,
        dim=dim,
        actual_dim=actual_dim,
        num_blocks=num_blocks,
        dtype=dtype,
        mean=timing.mean,
        median=timing.median,
        min=timing.min,
        stdev=timing.stdev,
        repeats=timing.repeats,
        warmup=timing.warmup,
        impl=impl,
        extra=extra,
    )


def make_numpy_record(
    *,
    op: str,
    case: str,
    symmetry: str,
    dim: int,
    actual_dim: int,
    num_blocks: int | None,
    dtype: str,
    timing: TimingResult,
    extra: dict[str, Any] | None = None,
) -> BenchmarkRecord:
    """Build a dense NumPy reference record (always host CPU)."""
    return make_record(
        op=op,
        case=case,
        symmetry=symmetry,
        symmetry_backend='dense',
        block_backend='numpy',
        device='cpu',
        dim=dim,
        actual_dim=actual_dim,
        num_blocks=num_blocks,
        dtype=dtype,
        timing=timing,
        impl='numpy',
        extra=extra,
    )


def config_ok(
    case: str,
    symmetry_backend: str,
    block_backend: str,
    device: str,
    *,
    case_compatible_fn,
) -> bool:
    """Shared filter for runners: case/backend/device compatibility."""
    if not case_compatible_fn(case, symmetry_backend):
        return False
    if not device_compatible(block_backend, device):
        return False
    if not device_available(device):
        return False
    return True
