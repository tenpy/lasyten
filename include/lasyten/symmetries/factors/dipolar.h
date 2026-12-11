#pragma once

#include "../abelian_group.h"

#include <lasyten/tools/hdf5.h>
#include <optional>
#include <string>
#include <vector>

namespace lasyten {

/// Common base class for abelian symmetries that conserve a charge ``q`` and its dipole moment
/// ``p``.
///
/// Allowed sectors are 1D arrays ``[q, p]``. Translations by ``dx`` map them to
/// ``[q, p + dx[dipole_dim] * q]``.
class DipolarAbelianGroup : public AbelianGroup
{
  public:
    using Ptr = std::shared_ptr<DipolarAbelianGroup>;
    using CPtr = std::shared_ptr<const DipolarAbelianGroup>;

    /// Modulus of ``q``, or ``0`` for U(1).
    int N_q;
    /// Modulus of ``p``, or ``0`` for U(1).
    int N_p;
    /// The lattice direction of the conserved dipole moment.
    int dipole_dim;

    ~DipolarAbelianGroup() override = default;

    bool is_valid_sector(Sector a) const override;
    SectorArray fusion_outcomes(Sector a, Sector b) const override;
    SectorArray fusion_outcomes_broadcast(SectorArray const& a,
                                          SectorArray const& b) const override;
    SectorArray _multiple_fusion_broadcast(std::vector<SectorArray> const& sectors) const override;
    Sector dual_sector(Sector a) const override;
    SectorArray shift_sectors(SectorArray const& sectors,
                              std::vector<int64> const& dx) const override;
    SectorArray all_sectors() const override;
    std::string sector_str(Sector a) const override;
    Sector get_sector(std::string const& s) const override;
    bool _is_equivalent_factor(SymmetryFactor const& other) const override;

    void save_hdf5(lasyten::hdf5::Saver& saver,
                   HighFive::Group& h5gr,
                   std::string const& subpath) const override;

  protected:
    DipolarAbelianGroup(int N_q,
                        int N_p,
                        int dipole_dim,
                        std::string group_name,
                        std::optional<std::string> descriptive_name);

    /// The arguments for `repr`, omitting those with default values.
    std::string repr_args() const;
};

/// U(1) symmetry with dipole conservation.
///
/// The dipole moment is conserved modulo ``dipole_mod``, or exactly if that is not given.
class DipolarU1 : public DipolarAbelianGroup
{
  public:
    using Ptr = std::shared_ptr<DipolarU1>;
    using CPtr = std::shared_ptr<const DipolarU1>;

    explicit DipolarU1(std::optional<std::string> descriptive_name = std::nullopt,
                       int dipole_dim = 0,
                       std::optional<int> dipole_mod = std::nullopt);
    ~DipolarU1() override = default;

    std::string repr() const override;

    static Ptr from_hdf5(lasyten::hdf5::Loader& loader,
                         HighFive::Group& h5gr,
                         std::string const& subpath);
};

/// Z_N symmetry with dipole conservation.
///
/// The dipole moment is conserved modulo ``dipole_mod``, which must divide ``N`` (its default).
class DipolarZN : public DipolarAbelianGroup
{
  public:
    using Ptr = std::shared_ptr<DipolarZN>;
    using CPtr = std::shared_ptr<const DipolarZN>;

    explicit DipolarZN(int N,
                       std::optional<std::string> descriptive_name = std::nullopt,
                       int dipole_dim = 0,
                       std::optional<int> dipole_mod = std::nullopt);
    ~DipolarZN() override = default;

    std::string repr() const override;

    static Ptr from_hdf5(lasyten::hdf5::Loader& loader,
                         HighFive::Group& h5gr,
                         std::string const& subpath);
};

} // namespace lasyten
