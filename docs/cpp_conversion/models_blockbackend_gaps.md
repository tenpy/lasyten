# Models via dense `BlockBackend::Block`s

## status

Snapshot verified against `lasyten` commit `ec9f342` (branch `profiling`, 2026-12-10).

No fundamental blocker for the dense-operator path. `BlockBackend` already covers
most of what `src/models/` does with numpy, and `SymmetricTensor::from_dense_block`
/ `Coupling::from_dense_block` already consume blocks.

However, **none of the suggestions below have been implemented yet**: `src/models/`
still builds `py::array` operators and calls numpy directly, and the DOFs still store
3D `py::array` operator tables. This is officially tracked as leftover **#1** and
**#10** in [convert_nanobind.md](convert_nanobind.md)
("models … still Python-gated", `py::` inventory: `models/*.h` still holds 89 `py::`
mentions). Treat this note as the concrete gap list behind those leftovers.

## already enough for the algebra

Still true on `ec9f342`; all of these exist in
`include/lasyten/block_backend/block_backend.h`.

| Need in models | Existing `BlockBackend` API |
| --- | --- |
| zeros / ones / eye | `zeros`, `ones_block`, `eye_matrix` |
| matmul | `matrix_dot` |
| tensordot / outer | `tdot`, `outer` |
| kron | `kron` |
| diag get / set | `get_diagonal`, `block_from_diagonal` |
| conj / transpose | `conj`, `permute_axes` |
| elementwise ± / × | `Block::operator+/-`, `multiply_blocks`, scalar `mul` |
| allclose | `allclose` |
| sqrt / exp / pow | `sqrt`, `exp`, `pow` |

## BlockBackend gaps

Numpy ops used by models that still have no block API (verified on `ec9f342`):

| Gap | Current numpy call sites |
| --- | --- |
| `stack` / concatenate | `degrees_of_freedom.cpp:1020,1541,1542`, `sites.cpp:618 (hstack),683,1441` |
| `arange`, `mod` | `sites.cpp:197,203,314,356,392` |
| `cumsum` | `degrees_of_freedom.cpp:1583` |
| `around` / rounding | `degrees_of_freedom.cpp:1227,1407` |
| `matrix_power` | `degrees_of_freedom.cpp:238,239,1108,1110` |
| `cross` (for `S·(S×S)`) | `couplings.cpp:1144` |
| fancy diagonal indexing like `a[arange(d), arange(d), :]` | `degrees_of_freedom.cpp` (creator/annihilator tables) |
| `isclose` / mask-assign patterns | `degrees_of_freedom.cpp:1233` (fermion sanity checks) |

Many of these can be local helpers (`repeated matrix_dot`, C++ loops for
`arange` / `mod`) rather than new backend methods.

Storing `std::vector<BlockPtr>` of 2D ops instead of stacked 3D arrays avoids
needing `stack` at all. **Not done:** `SpinDOF::spin_vector` is still a 3D
`py::array` (`include/lasyten/models/degrees_of_freedom.h:309`), as are the
occupation/anyon creator & annihilator tables.

## not BlockBackend’s job

Still Python/`py::object` today, but not dense-block work:

- Sector / state-label construction. **Partly done:** C++ `SectorArray`
  (`include/lasyten/symmetries/sector.h`) now exists and is used for site
  `defining` sectors (`sites.cpp:184,190`) and DOF sector remapping
  (`degrees_of_freedom.cpp:1734-1908`). **Still Python:** state-label
  enumeration via `itertools.product` (`sites.cpp:259-277`), plus
  `arange`/`mod`/`asarray` sector-row construction (`sites.cpp:356-408`).
- Flexible `conserve` / species kwargs (`py::object`).
- HDF5 `py::dict` / `cls(**kwargs)`.
- Coupling `freeze` / `space_to_dict` cache keys (`couplings.cpp:339,378`).

## current hotspots (still numpy)

| File | Role |
| --- | --- |
| `src/models/degrees_of_freedom.cpp` (1937 lines) | DOF operators as `py::array`; construction & checks via numpy (`stack`, `matrix_power`, `cumsum`, `around`, `isclose`) |
| `src/models/sites.cpp` (1772 lines) | Site sectors / onsite ops via numpy + `itertools` |
| `src/models/couplings.cpp` (1428 lines) | Coupling factories build dense `py::array` Hamiltonians (`quadratic_coupling_numpy`, `~:1023-1061`), then `from_dense_block` |

Note on `Coupling::from_dense_block`: the public signature is still
`py::object operator_` (`include/lasyten/models/couplings.h:114`), but it
immediately calls `backend->block_backend->as_block(operator_, dtype, device)`
(`couplings.cpp:~502`), so a `BlockPtr` is already accepted — only the typed
signature / binding needs tightening.

## bottom line

Operator construction and couplings can use dense blocks today, and the
prerequisite C++ types (`SectorArray`, `BlockPtr`-based `from_dense_block`) now
exist. The real gaps are still: a few convenience ops (or switching to vectors
of 2D blocks) plus rewriting the non-array site bookkeeping off numpy /
`py::object`. This is leftover #1 / #10 work, not new design work.

## related

- [convert_models.md](convert_models.md) — original Layer 5 models conversion notes
- [convert_BlockBackend.md](convert_BlockBackend.md) — block backend status + #255 follow-ups
- [convert_nanobind.md](convert_nanobind.md) — leftover #1 (`py::` inventory) and #10 (`py::array` boundaries)
