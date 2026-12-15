#include <lasyten/symmetries/factors/dipolar.h>

#include <lasyten/symmetries/factors/zn.h>
#include <lasyten/tools/hdf5.h>

#include <algorithm>
#include <format>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace lasyten {

namespace {

/// Reduce ``x`` modulo ``N`` (if ``N > 0``) and check that it fits into a sector.
int16_t
to_sector_entry(int64 x, int N)
{
    if (N > 0) {
        x %= N;
        if (x < 0) {
            x += N;
        }
    }
    if (x < std::numeric_limits<int16_t>::min() || x > std::numeric_limits<int16_t>::max()) {
        throw std::overflow_error(std::format("dipolar symmetry: {} does not fit into int16", x));
    }
    return static_cast<int16_t>(x);
}

int
load_int(lasyten::hdf5::Loader& loader, std::string const& path)
{
    hid_t id = loader.open(path);
    int res = static_cast<int>(loader.load_int64(id));
    H5Idec_ref(id);
    return res;
}

} // namespace

DipolarAbelianGroup::DipolarAbelianGroup(int N_q_,
                                         int N_p_,
                                         int dipole_dim_,
                                         std::string group_name,
                                         std::optional<std::string> descriptive_name)
  : AbelianGroup(Sector{ 0, 0 },
                 std::move(group_name),
                 N_q_ > 0 && N_p_ > 0 ? static_cast<float64>(N_q_) * N_p_
                                      : std::numeric_limits<float64>::infinity(),
                 std::move(descriptive_name),
                 /*trivial_shift=*/false)
  , N_q(N_q_)
  , N_p(N_p_)
  , dipole_dim(dipole_dim_)
{
    if (N_p < 0 || N_p == 1) {
        throw std::invalid_argument(std::format("invalid dipole_mod={}", N_p));
    }
    if (dipole_dim < 0) {
        throw std::invalid_argument(std::format("invalid dipole_dim={}", dipole_dim));
    }
    if (dipole_dim > 0 && N_p == 0) {
        throw std::invalid_argument("can not conserve a U(1) dipole moment along dipole_dim > 0");
    }
    if (N_q > 0 && (N_p == 0 || N_q % N_p != 0)) {
        throw std::invalid_argument(
          std::format("dipole_mod={} must divide the modulus {} of the charge", N_p, N_q));
    }
}

bool
DipolarAbelianGroup::is_valid_sector(Sector a) const
{
    auto is_valid = [](int16_t x, int N) { return N == 0 || (0 <= x && x < N); };
    return a.len() == 2 && is_valid(a[0], N_q) && is_valid(a[1], N_p);
}

SectorArray
DipolarAbelianGroup::fusion_outcomes(Sector a, Sector b) const
{
    return fusion_outcomes_broadcast(SectorArray::from_sector(a), SectorArray::from_sector(b));
}

SectorArray
DipolarAbelianGroup::fusion_outcomes_broadcast(SectorArray const& a, SectorArray const& b) const
{
    SectorArray out(a.size(), 2);
    for (std::size_t i = 0; i < a.size(); ++i) {
        out[i][0] = to_sector_entry(static_cast<int64>(a[i][0]) + b[i][0], N_q);
        out[i][1] = to_sector_entry(static_cast<int64>(a[i][1]) + b[i][1], N_p);
    }
    return out;
}

SectorArray
DipolarAbelianGroup::_multiple_fusion_broadcast(std::vector<SectorArray> const& sectors) const
{
    // sum up in int64, since partial sums may exceed the int16 range even if the result does not
    SectorArray out(sectors[0].size(), 2);
    for (std::size_t i = 0; i < out.size(); ++i) {
        int64 q = 0;
        int64 p = 0;
        for (auto const& s : sectors) {
            q += s[i][0];
            p += s[i][1];
        }
        out[i][0] = to_sector_entry(q, N_q);
        out[i][1] = to_sector_entry(p, N_p);
    }
    return out;
}

Sector
DipolarAbelianGroup::dual_sector(Sector a) const
{
    return Sector{ to_sector_entry(-static_cast<int64>(a[0]), N_q),
                   to_sector_entry(-static_cast<int64>(a[1]), N_p) };
}

SectorArray
DipolarAbelianGroup::shift_sectors(SectorArray const& sectors, std::vector<int64> const& dx) const
{
    // omitted trailing entries of dx are zero
    auto const dim = static_cast<std::size_t>(dipole_dim);
    int64 const shift = dim < dx.size() ? dx[dim] : 0;
    SectorArray out = sectors;
    for (auto& a : out) {
        a[1] = to_sector_entry(a[1] + shift * a[0], N_p);
    }
    return out;
}

SectorArray
DipolarAbelianGroup::all_sectors() const
{
    if (N_q == 0 || N_p == 0) {
        return AbelianGroup::all_sectors();
    }
    SectorArray out = SectorArray::empty(2);
    for (int p = 0; p < N_p; ++p) {
        for (int q = 0; q < N_q; ++q) {
            out.push_back(Sector{ static_cast<int16_t>(q), static_cast<int16_t>(p) });
        }
    }
    return out;
}

std::string
DipolarAbelianGroup::sector_str(Sector a) const
{
    return BaseSymmetry::sector_str(a);
}

Sector
DipolarAbelianGroup::get_sector(std::string const& s) const
{
    std::string entries = s;
    std::ranges::replace_if(
      entries, [](char c) { return c == '[' || c == ']' || c == ','; }, ' ');
    std::istringstream stream(entries);
    Sector a{ 0, 0 };
    if (!(stream >> a[0] >> a[1]) || !(stream >> std::ws).eof()) {
        throw std::invalid_argument(std::format("get_sector: cannot parse sector from '{}'", s));
    }
    if (!is_valid_sector(a)) {
        throw std::invalid_argument(std::format("get_sector: '{}' is not a valid sector", s));
    }
    return a;
}

bool
DipolarAbelianGroup::_is_equivalent_factor(SymmetryFactor const& other) const
{
    auto const* o = dynamic_cast<DipolarAbelianGroup const*>(&other);
    return o != nullptr && o->N_q == N_q && o->N_p == N_p && o->dipole_dim == dipole_dim;
}

void
DipolarAbelianGroup::save_hdf5(lasyten::hdf5::Saver& saver,
                               HighFive::Group& h5gr,
                               std::string const& subpath) const
{
    SymmetryFactor::save_hdf5(saver, h5gr, subpath);
    saver.save_int64(subpath + "N_q", N_q);
    saver.save_int64(subpath + "N_p", N_p);
    saver.save_int64(subpath + "dipole_dim", dipole_dim);
}

std::string
DipolarAbelianGroup::repr_args() const
{
    std::vector<std::string> args;
    if (N_q > 0) {
        args.push_back(std::to_string(N_q));
    }
    if (descriptive_name.has_value()) {
        args.push_back("\"" + *descriptive_name + "\"");
    }
    if (dipole_dim != 0) {
        args.push_back(std::format("dipole_dim={}", dipole_dim));
    }
    if (N_p != N_q) {
        args.push_back(std::format("dipole_mod={}", N_p));
    }
    std::string out;
    for (auto const& arg : args) {
        out += (out.empty() ? "" : ", ") + arg;
    }
    return out;
}

DipolarU1::DipolarU1(std::optional<std::string> descriptive_name,
                     int dipole_dim,
                     std::optional<int> dipole_mod)
  : DipolarAbelianGroup(0,
                        dipole_mod.value_or(0),
                        dipole_dim,
                        "dU(1)",
                        std::move(descriptive_name))
{
}

std::string
DipolarU1::repr() const
{
    return "DipolarU1Symmetry(" + repr_args() + ")";
}

DipolarU1::Ptr
DipolarU1::from_hdf5(lasyten::hdf5::Loader& loader,
                     HighFive::Group& h5gr,
                     std::string const& subpath)
{
    auto obj = std::make_shared<DipolarU1>(descriptive_name_from_hdf5_attrs(h5gr),
                                           load_int(loader, subpath + "dipole_dim"),
                                           load_int(loader, subpath + "N_p"));
    loader.memorize_load(h5gr.getId(), std::static_pointer_cast<void>(obj));
    return obj;
}

DipolarZN::DipolarZN(int N,
                     std::optional<std::string> descriptive_name,
                     int dipole_dim,
                     std::optional<int> dipole_mod)
  : DipolarAbelianGroup(N,
                        dipole_mod.value_or(N),
                        dipole_dim,
                        "d" + ZN(N).group_name,
                        std::move(descriptive_name))
{
}

std::string
DipolarZN::repr() const
{
    return "DipolarZNSymmetry(" + repr_args() + ")";
}

DipolarZN::Ptr
DipolarZN::from_hdf5(lasyten::hdf5::Loader& loader,
                     HighFive::Group& h5gr,
                     std::string const& subpath)
{
    auto obj = std::make_shared<DipolarZN>(load_int(loader, subpath + "N_q"),
                                           descriptive_name_from_hdf5_attrs(h5gr),
                                           load_int(loader, subpath + "dipole_dim"),
                                           load_int(loader, subpath + "N_p"));
    loader.memorize_load(h5gr.getId(), std::static_pointer_cast<void>(obj));
    return obj;
}

} // namespace lasyten
