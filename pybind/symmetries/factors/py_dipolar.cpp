#include "../../doc_plus.h"
#include "docstrings/symmetries/factors/dipolar.h"
#include "py_lasyten_nanobind.h"

#include "symmetries/casters.hpp"

#include <lasyten/symmetries/factors/dipolar.h>

#include "tools/hdf5_bind.h"
#include "tools/pickle_bind.h"
#include <optional>
#include <string>

namespace lasyten {

void
bind_dipolar(nb::module_& m)
{
    nb::class_<DipolarAbelianGroup, AbelianGroup>(
      m, "DipolarAbelianGroup", DOC(lasyten, DipolarAbelianGroup))
      .def_ro("N_q", &DipolarAbelianGroup::N_q)
      .def_ro("N_p", &DipolarAbelianGroup::N_p)
      .def_ro("dipole_dim", &DipolarAbelianGroup::dipole_dim);

    nb::class_<DipolarU1, DipolarAbelianGroup> u1(m, "DipolarU1", DOC(lasyten, DipolarU1));
    u1.def(lasyten::ctor_for<DipolarU1, std::optional<std::string>, int, std::optional<int>>(),
           nb::arg("descriptive_name").none() = nb::none(),
           nb::arg("dipole_dim") = 0,
           nb::arg("dipole_mod").none() = nb::none())
      .def_static("from_hdf5",
                  lasyten::hdf5::wrap_from_hdf5<DipolarU1>(),
                  nb::arg("hdf5_loader"),
                  nb::arg("h5gr"),
                  nb::arg("subpath"));

    lasyten::pickle::def_reduce_ctor(u1, [](DipolarU1 const& self) {
        return nb::make_tuple(self.descriptive_name, self.dipole_dim, self.N_p);
    });

    nb::class_<DipolarZN, DipolarAbelianGroup> zn(m, "DipolarZN", DOC(lasyten, DipolarZN));
    zn.def(
        lasyten::ctor_for<DipolarZN, int, std::optional<std::string>, int, std::optional<int>>(),
        nb::arg("N"),
        nb::arg("descriptive_name").none() = nb::none(),
        nb::arg("dipole_dim") = 0,
        nb::arg("dipole_mod").none() = nb::none())
      .def_static("from_hdf5",
                  lasyten::hdf5::wrap_from_hdf5<DipolarZN>(),
                  nb::arg("hdf5_loader"),
                  nb::arg("h5gr"),
                  nb::arg("subpath"));

    lasyten::pickle::def_reduce_ctor(zn, [](DipolarZN const& self) {
        return nb::make_tuple(self.N_q, self.descriptive_name, self.dipole_dim, self.N_p);
    });
}

} // namespace lasyten
