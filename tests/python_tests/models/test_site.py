"""A collection of tests for :mod:`lasyten.models.sites`."""
# Copyright (C) TeNPy Developers, Apache license

import itertools as it

import numpy as np
import numpy.testing as npt
import pytest

import lasyten
from lasyten import backends
from lasyten.block_backends.dtypes import Dtype
from lasyten.models import degrees_of_freedom, sites
from lasyten.testing import random_symmetry_sectors

u1_symmetry = lasyten.U1().as_Symmetry()
z3_symmetry = lasyten.ZN(N=3).as_Symmetry()
no_symmetry = lasyten.NoSymmetry().as_Symmetry()


def check_same_operators(sites: list[degrees_of_freedom.Site]):
    """Check that the given sites have equivalent operators.

    If operators with matching names exist, we check if they have the same dense array representation.
    If an operator is missing on some of the sites, that is ok.
    """
    ops = {}
    for site in sites:
        for name, op in site.onsite_operators.items():
            op = op.to_numpy(understood_braiding=True)
            if name in ops:  # only as far as defined before
                npt.assert_equal(op, ops[name])
            else:
                ops[name] = op


def check_operator_availability(site: degrees_of_freedom.Site, expect_onsite_ops: dict[str, bool]):
    """Check if the operators on a site are as expected.

    We check if the operators exist and whether they are `DiagonalTensor`s.
    """
    assert set(site.onsite_operators.keys()) == set(expect_onsite_ops.keys())
    for name, is_diag in expect_onsite_ops.items():
        assert isinstance(site.onsite_operators[name], lasyten.DiagonalTensor) == is_diag


@pytest.mark.parametrize(
    'symmetry_backend, use_sym', [('abelian', True), ('fusion_tree', True), ('abelian', False), ('no_symmetry', False)]
)
def test_site(np_random, block_backend, symmetry_backend, use_sym):
    backend = lasyten.get_backend(block_backend=block_backend, symmetry=symmetry_backend)
    if use_sym:
        sym = u1_symmetry * z3_symmetry
    else:
        sym = no_symmetry
    dim = 8
    some_sectors = random_symmetry_sectors(sym, num=dim, sort=False, np_random=np_random)
    leg = lasyten.ElementarySpace.from_basis(sym, np_random.choice(some_sectors, size=dim, replace=True))
    assert leg.dim == dim
    labels = {f'x{j:d}': i for i, j in enumerate(range(10, 10 + dim))}
    site = degrees_of_freedom.Site(leg, backend=backend, state_labels=labels)
    assert site.state_index('x10') == 0
    assert site.state_index('x17') == 7
    site.test_op('Id')
    with pytest.raises(ValueError, match='unknown operator name'):
        site.test_op('unknown')
    assert set(site.onsite_operators.keys()) == set(('Id',))
    op1 = lasyten.SymmetricTensor.from_random_uniform([leg], [leg], backend=backend, labels=['p', 'p*'])
    site.add_onsite_operator('silly_op', op1)
    assert set(site.onsite_operators.keys()) == {'Id', 'silly_op'}
    assert site.onsite_operators['silly_op'] is op1

    op2 = lasyten.SymmetricTensor.from_random_uniform([leg], [leg], backend=backend, labels=['p', 'p*'])
    site.add_onsite_operator('op2', op2)
    assert site.onsite_operators['op2'] is op2

    site.add_onsite_operator('silly_op_hc', lasyten.dagger(op1))
    site.add_onsite_operator('op2_hc', lasyten.dagger(op2), hc='op2')
    assert site.hc_ops['silly_op'] == 'silly_op_hc'
    assert site.hc_ops['silly_op_hc'] == 'silly_op'
    assert site.hc_ops['op2'] == 'op2_hc'
    assert site.hc_ops['op2_hc'] == 'op2'
    assert site.get_hc_op_name('silly_op op2') == 'op2_hc silly_op_hc'

    op3_dense = np.diag(np.arange(10, 10 + dim))
    site.add_onsite_operator('op3', op3_dense, is_diagonal=True)
    assert isinstance(site.onsite_operators['op3'], lasyten.DiagonalTensor)
    npt.assert_equal(site.onsite_operators['op3'].to_numpy(), op3_dense)
    assert site.get_hc_op_name('op3') == 'op3'
    with pytest.raises(ValueError, match='hermitian conjugate of operator unknown unknown'):
        site.get_hc_op_name('unknown')
    site.test_sanity()

    # test get_op and multiplication of operators
    # the correct order of multiplication is checked using the spin algebra in test_spin_site
    assert lasyten.almost_equal(site.get_op('silly_op'), site.onsite_operators['silly_op'])
    combinations = [['silly_op', 'op2'], ['silly_op', 'op3', 'op2'], []]
    for ops in combinations:
        ops_name = site.multiply_op_names(ops)
        assert lasyten.almost_equal(site.multiply_operators(ops), site.get_op(ops_name))

    site.rename_op('op3', 'op3_renamed')
    assert site.get_hc_op_name('op3_renamed') == 'op3_renamed'
    site.test_sanity()

    ops_before = {
        name: site.onsite_operators[name].to_numpy(understood_braiding=True)
        for name in ['silly_op', 'op2', 'op3_renamed']
    }
    if use_sym:
        # Dropping all symmetry always preserves dense operators.
        leg2 = site.leg.drop_symmetry()
    else:
        leg2 = site.leg
    leg2.test_sanity()
    site.change_leg(leg2)
    for name, expected in ops_before.items():
        npt.assert_equal(site.onsite_operators[name].to_numpy(understood_braiding=True), expected)
    site.test_sanity()


@pytest.mark.parametrize('conserve', ['None', 'Sz'])
@pytest.mark.parametrize('is_diagonal', [True, False])
def test_add_onsite_operator_demotes_real_operators(conserve, is_diagonal):
    site = sites.SpinSite(S=0.5, conserve=conserve)
    # complex dtype, but exactly zero imaginary part
    site.add_onsite_operator('real_op', np.diag([1.0 + 0.0j, 2.0]), is_diagonal=is_diagonal)
    assert site.get_op('real_op').dtype == Dtype.float64
    npt.assert_equal(site.get_op('real_op').to_numpy(), np.diag([1.0, 2.0]))
    # a tiny, but non-zero imaginary part is kept: there is no tolerance
    site.add_onsite_operator('tiny_imag_op', np.diag([1.0 + 1e-300j, 2.0]), is_diagonal=is_diagonal)
    assert site.get_op('tiny_imag_op').dtype == Dtype.complex128
    site.add_onsite_operator('imag_op', 1j * np.diag([1.0, 2.0]), is_diagonal=is_diagonal)
    assert site.get_op('imag_op').dtype == Dtype.complex128
    # SymmetricTensor input keeps its dtype: only dense input is demoted
    complex_tensor = site.get_op('Sz').as_dtype(Dtype.complex128)
    site.add_onsite_operator('Sz_from_complex_tensor', complex_tensor)
    assert site.get_op('Sz_from_complex_tensor').dtype == Dtype.complex128
    site.test_sanity()


def test_spin_site_operators_dtype():
    # The spin vector contains the complex Sy; the real operators are demoted to float64.
    site = sites.SpinSite(S=1, conserve='None')
    for name, op in site.onsite_operators.items():
        assert op.dtype == (Dtype.complex128 if name == 'Sy' else Dtype.float64), name


def test_anyon_site_keeps_complex_dtype(block_backend):
    # Real dtypes are forbidden for symmetries with complex topological data.
    site = sites.FibonacciAnyonSite(backend=backends.get_backend('fusion_tree', block_backend=block_backend))
    site.add_onsite_operator('P_tau_copy', site.get_op('P_tau'))
    assert all(op.dtype == Dtype.complex128 for op in site.onsite_operators.values())


def test_site_rejects_out_of_range_state_label(block_backend):
    backend = lasyten.get_backend(block_backend=block_backend, symmetry='no_symmetry')
    leg = lasyten.ElementarySpace.from_trivial_sector(dim=2)
    with pytest.raises(ValueError, match='state_label'):
        degrees_of_freedom.Site(leg, backend=backend, state_labels={'bad': 5})


@pytest.mark.parametrize('cls', [degrees_of_freedom.Site, degrees_of_freedom.AnyonDOF])
def test_site_and_dof_reject_none_leg(cls):
    # intended: ``None`` for the required leg is a TypeError of the call dispatcher (it used to segfault, tenpy/lasyten#334)
    with pytest.raises(TypeError, match='incompatible function arguments'):
        cls(None)


@pytest.mark.parametrize('spin', [0.5, 1, 1.5, 2, 5])
def test_spin_site(any_backend, spin):
    if isinstance(any_backend, backends.NoSymmetryBackend):
        all_conserve = ['None']
    elif isinstance(any_backend, backends.AbelianBackend):
        all_conserve = ['Sz', 'parity', 'None']
    elif isinstance(any_backend, backends.FusionTreeBackend):
        all_conserve = ['SU(2)', 'Sz', 'parity', 'None']
    else:
        raise ValueError
    site_list = []
    for conserve in all_conserve:
        print('conserve = ', conserve)
        site = sites.SpinSite(spin, conserve, backend=any_backend, use_test_su2=(conserve == 'SU(2)'))
        site.test_sanity()

        sz = site.spin.spin_vector[:, :, 2]
        down = site.state_labels['down']
        up = site.state_labels['up']
        npt.assert_almost_equal(sz[down, down], -1 * spin)
        npt.assert_almost_equal(sz[up, up], spin)

        expect_ops = {'Id': True}
        if conserve in ['Sz', 'parity', 'None']:
            expect_ops.update(Sz=True)
            if site.double_total_spin == 1:
                expect_ops.update(Sigmaz=True)
        if conserve in ['None']:
            expect_ops.update(Sx=False, Sy=False, Sp=False, Sm=False)

            # test onsite multiplication with spin algebra
            # [Sx, Sy] = i*Sz
            assert lasyten.almost_equal(
                site.get_op('Sx Sy') - site.get_op('Sy Sx'), 1j * site.get_op('Sz').as_SymmetricTensor()
            )
            # [Sy, Sz] = i*Sx
            assert lasyten.almost_equal(site.get_op('Sy Sz') - site.get_op('Sz Sy Id'), 1j * site.get_op('Sx'))
            # -i * Sz * [Sx, Sy] = Sz Sz
            assert lasyten.almost_equal(
                -1j * site.get_op('Sz Id Sx Sy') + 1j * site.get_op('Sz Sy Sx'),
                site.get_op('Sz Sz').as_SymmetricTensor(),
            )

            if site.double_total_spin == 1:
                expect_ops.update(Sigmax=False, Sigmay=False)
        check_operator_availability(site, expect_ops)

        if conserve == 'SU(2)':
            with pytest.raises(lasyten.SymmetryError, match='known but unavailable'):
                site.test_op('Sz')
        elif conserve != 'None':
            with pytest.raises(lasyten.SymmetryError, match='known but unavailable'):
                site.test_op('Sx')
        else:
            site.test_op('Sx Sy')
        with pytest.raises(ValueError, match='unknown operator name'):
            site.test_op('not_a_spin_operator')

        site_list.append(site)
    check_same_operators(site_list)


_SUN_SYMBOLS_SUBMODULE_DIR = str(__import__('pathlib').Path(__file__).resolve().parents[3] / 'external' / 'SUN_symbols')


def _su2_sun_data_available():
    """Return True if default N=2 SUN symbol files can be resolved."""
    import os

    from lasyten import symmetries

    for path in (None, _SUN_SYMBOLS_SUBMODULE_DIR):
        files = [symmetries.su_n_data_file_path(2, kind, h, path=path) for kind, h in [('CG', 20), ('F', 6), ('R', 6)]]
        if all(os.path.exists(f) for f in files):
            return True, path
    return False, None


def test_spin_conservation_law_to_symmetry_test_su2():
    sym = degrees_of_freedom.SpinDOF.conservation_law_to_symmetry('SU(2)', use_test_su2=True)
    assert isinstance(sym.factors[0], lasyten._SU2)
    assert sym.sector_ind_len == 1


def test_spin_site_default_su2_uses_sun():
    available, path = _su2_sun_data_available()
    if not available:
        pytest.skip('Need SU(N=2) HDF5 symbol files for default SpinSite SU(2)')

    with lasyten.temporary_options(**({} if path is None else {'su_n_data_path': path})):
        sym = degrees_of_freedom.SpinDOF.conservation_law_to_symmetry('SU(2)')
        assert isinstance(sym.factors[0], lasyten.SUN)
        assert sym.factors[0].N == 2
        assert sym.sector_ind_len == 2

        backend = backends.get_backend('fusion_tree', 'numpy')
        site = sites.SpinSite(0.5, 'SU(2)', backend=backend)
        assert isinstance(site.symmetry.factors[0], lasyten.SUN)
        assert site.symmetry.factors[0].N == 2
        assert not site.use_test_su2
        npt.assert_array_equal(np.asarray(site.leg.defining_sectors), [[1, 0]])
        site.test_sanity()

        site_s1 = sites.SpinSite(1.0, 'SU(2)', backend=backend)
        npt.assert_array_equal(np.asarray(site_s1.leg.defining_sectors), [[2, 0]])


def test_spin_half_fermion_site_default_su2_uses_sun():
    available, path = _su2_sun_data_available()
    if not available:
        pytest.skip('Need SU(N=2) HDF5 symbol files for default SpinHalfFermionSite SU(2)')

    with lasyten.temporary_options(**({} if path is None else {'su_n_data_path': path})):
        backend = backends.get_backend('fusion_tree', 'numpy')
        site = sites.SpinHalfFermionSite('parity', 'SU(2)', backend=backend)
        assert isinstance(site.symmetry.factors[0], lasyten.SUN)
        assert site.symmetry.factors[0].N == 2
        assert not site.use_test_su2
        # empty/full: [0,0,...]; down/up: [1,0,...] (basis order)
        sectors = np.asarray(site.leg.sectors_of_basis)
        assert sectors.shape == (4, 3)  # SUN(N=2) GT + fermion parity
        npt.assert_array_equal(sectors[0, :2], [0, 0])
        npt.assert_array_equal(sectors[1, :2], [1, 0])
        npt.assert_array_equal(sectors[2, :2], [1, 0])
        npt.assert_array_equal(sectors[3, :2], [0, 0])
        site.test_sanity()


@pytest.mark.parametrize('Nmax', [1, 2, 5, 8])
def test_spinless_boson_site(any_backend, np_random, Nmax):
    if isinstance(any_backend, backends.NoSymmetryBackend):
        all_conserve = ['None']
    elif isinstance(any_backend, (backends.AbelianBackend, backends.FusionTreeBackend)):
        all_conserve = ['N', 'parity', 'None']
    else:
        raise ValueError
    filling = np_random.choice([None, np_random.random()])
    site_list = []
    for conserve in all_conserve:
        print('conserve = ', conserve)
        site = sites.SpinlessBosonSite(Nmax, conserve=conserve, backend=any_backend, filling=filling)
        site.test_sanity()

        vac = site.state_labels['vac']
        npt.assert_almost_equal(site.occupation.n_tot[vac, vac], 0)
        for i in range(Nmax):
            state = site.state_labels[str(i)]
            npt.assert_almost_equal(site.occupation.n_tot[state, state], i)

        expect_ops = dict(Id=True, N0=True, N=True, Ntot=True)
        expect_ops.update(N0N0=True, NN=True, NtotNtot=True)
        expect_ops.update(P0=True, P=True, Ptot=True)
        if filling is not None:
            expect_ops.update(dN=True, dNdN=True)
        check_operator_availability(site, expect_ops)

        site_list.append(site)
    check_same_operators(site_list)

    # now do the same tests for two species
    Nmax2 = np_random.choice(5)
    if isinstance(any_backend, backends.NoSymmetryBackend):
        all_conserve = ['None']
    else:
        all_conserve = [
            'N',
            'parity',
            'None',
            ['N', 'N'],
            ['N', 'parity'],
            ['N', 'None'],
            ['parity', 'N'],
            ['parity', 'parity'],
            ['parity', 'None'],
            ['None', 'N'],
            ['None', 'parity'],
            ['None', 'None'],
        ]
    filling = np_random.choice([None, np_random.random()])
    site_list = []
    for conserve in all_conserve:
        site = sites.SpinlessBosonSite([Nmax, Nmax2], conserve=conserve, backend=any_backend, filling=filling)
        site.test_sanity()

        vac = site.state_labels['vac']
        npt.assert_almost_equal(site.occupation.n_tot[vac, vac], 0)
        for i in range(Nmax):
            for j in range(Nmax2):
                state = site.state_labels[f'({i}, {j})']
                npt.assert_almost_equal(site.occupation.number_operators[state, state, 0], i)
                npt.assert_almost_equal(site.occupation.number_operators[state, state, 1], j)

        expect_ops = dict(Id=True, N0=True, N1=True, Ntot=True)
        expect_ops.update(N0N0=True, N1N1=True, NtotNtot=True)
        expect_ops.update(P0=True, P1=True, Ptot=True)
        if filling is not None:
            expect_ops.update(dN=True, dNdN=True)
        check_operator_availability(site, expect_ops)

        site_list.append(site)
    check_same_operators(site_list)


@pytest.mark.parametrize('num_species', [1, 2, 3])
def test_spinless_fermion_site(block_backend, np_random, num_species):
    backend = backends.get_backend('fusion_tree', block_backend=block_backend)
    all_conserve = ['N', 'parity']
    individual_conserve = ['N', 'parity', 'None']
    all_conserve.extend(it.product(individual_conserve, repeat=num_species))
    filling = np_random.choice([None, np_random.random()])
    site_list = []
    for conserve in all_conserve:
        print('conserve = ', conserve)
        site = sites.SpinlessFermionSite(num_species=num_species, conserve=conserve, backend=backend, filling=filling)
        site.test_sanity()

        vac = site.state_labels['vac']
        assert site.state_labels['empty'] == vac
        npt.assert_almost_equal(site.occupation.n_tot[vac, vac], 0)
        if num_species == 1:
            assert site.state_labels['0'] == vac
            state = site.state_labels['1']
            assert site.state_labels['full'] == state
            npt.assert_almost_equal(site.occupation.n_tot[state, state], 1)
        else:
            for occupations in it.product([0, 1], repeat=num_species):
                state = site.state_labels[str(occupations)]
                for k in range(num_species):
                    npt.assert_almost_equal(site.occupation.number_operators[state, state, k], occupations[k])

        expect_ops = {f'N{k}': True for k in range(num_species)}
        expect_ops.update(Id=True, Ntot=True, Ptot=True, NtotNtot=True)
        if num_species == 1:
            expect_ops.update(N=True)
        if filling is not None:
            expect_ops.update(dN=True, dNdN=True)
        check_operator_availability(site, expect_ops)

        site_list.append(site)
    check_same_operators(site_list)

    for backend in [backends.get_backend('no_symmetry'), backends.get_backend('abelian')]:
        with pytest.raises(ValueError):
            _ = sites.SpinlessFermionSite(num_species, all_conserve[0], backend=backend)


def test_spin_half_fermion_site(block_backend, np_random):
    backend = backends.get_backend('fusion_tree', block_backend=block_backend)
    all_conserve_N = ['N', 'parity']
    all_conserve_S = ['SU(2)', 'Sz', 'parity', 'None']
    filling = np_random.choice([None, np_random.random()])
    site_list = []
    for conserve_N, conserve_S in it.product(all_conserve_N, all_conserve_S):
        print(f'{conserve_N=}, {conserve_S=}')
        site = sites.SpinHalfFermionSite(
            conserve_N,
            conserve_S,
            backend=backend,
            filling=filling,
            use_test_su2=(conserve_S == 'SU(2)'),
        )
        site.test_sanity()

        assert site.state_labels['empty'] == site.state_labels['(0, 0)'] == site.state_labels['vac']
        assert site.state_labels['up'] == site.state_labels['(1, 0)']
        assert site.state_labels['down'] == site.state_labels['(0, 1)']
        assert site.state_labels['full'] == site.state_labels['(1, 1)']
        for occupations in it.product([0, 1], repeat=2):
            state = site.state_labels[str(occupations)]
            npt.assert_almost_equal(site.occupation.number_operators[state, state, 0], occupations[0])  # spin up
            npt.assert_almost_equal(site.occupation.number_operators[state, state, 1], occupations[1])  # spin down
            npt.assert_almost_equal(site.spin.spin_vector[state, state, 2], 0.5 * (occupations[0] - occupations[1]))
            npt.assert_almost_equal(
                site.get_op('NupNdown').to_numpy(understood_braiding=True)[state, state],
                occupations[0] * occupations[1],
            )

        expect_ops = dict(Id=True, Ntot=True, Ptot=True, NtotNtot=True, NupNdown=True)
        if conserve_S in ['Sz', 'parity', 'None']:
            expect_ops.update(Nup=True, Ndown=True)
            expect_ops.update(Sz=True, Sigmaz=True)
        if conserve_S in ['None']:
            expect_ops.update(Sx=False, Sy=False, Sp=False, Sm=False, Sigmax=False, Sigmay=False)
        if filling is not None:
            expect_ops.update(dN=True, dNdN=True)
        check_operator_availability(site, expect_ops)

        if conserve_S == 'SU(2)':
            with pytest.raises(lasyten.SymmetryError, match='known but unavailable'):
                site.test_op('Nup')
        elif conserve_S != 'None':
            with pytest.raises(lasyten.SymmetryError, match='known but unavailable'):
                site.test_op('Sx')
        else:
            site.test_op('Sx')
        with pytest.raises(ValueError, match='unknown operator name'):
            site.test_op('not_a_spin_operator')

        site_list.append(site)
    check_same_operators(site_list)

    for backend in [backends.get_backend('no_symmetry'), backends.get_backend('abelian')]:
        with pytest.raises(ValueError):
            _ = sites.SpinHalfFermionSite(all_conserve_N[0], all_conserve_S[0], backend=backend, use_test_su2=True)


@pytest.mark.parametrize('q', [2, 3, 4, 5, 10])
def test_clock_site(any_backend, q):
    if isinstance(any_backend, backends.NoSymmetryBackend):
        all_conserve = ['None']
    elif isinstance(any_backend, (backends.AbelianBackend, backends.FusionTreeBackend)):
        all_conserve = ['Z_q', 'None']
    else:
        raise ValueError

    site_list = []
    for conserve in all_conserve:
        print('conserve = ', conserve)
        site = sites.ClockSite(q=q, conserve=conserve, backend=any_backend)
        site.test_sanity()

        z = site.clock.clock_operators[:, :, 1]
        up = site.state_labels['up']
        npt.assert_almost_equal(z[up, up], 1)
        if q % 2 == 0:
            down = site.state_labels['down']
            npt.assert_almost_equal(z[down, down], -1)
        else:
            assert 'down' not in site.state_labels

        expect_ops = dict(Id=True, Z=True, Zhc=True, Zphc=True)
        if conserve == 'None':
            expect_ops.update(X=False, Xhc=False, Xphc=False)
        check_operator_availability(site, expect_ops)
        if conserve == 'None':
            site.test_op('X')
        else:
            with pytest.raises(lasyten.SymmetryError, match='known but unavailable'):
                site.test_op('X')

        site_list.append(site)
    check_same_operators(site_list)


def test_site_dofs_registry_allows_multiple_spins(block_backend):
    """Named DOF registry can hold multiple SpinDOFs (grouping / valley foreshadowing)."""
    backend = backends.get_backend('no_symmetry', block_backend=block_backend)
    site_a = sites.SpinSite(S=0.5, conserve='None', backend=backend)
    site_b = sites.SpinSite(S=1.0, conserve='None', backend=backend)
    combined = degrees_of_freedom.Site(leg=site_a.leg, backend=backend)
    combined.set_dof('0.spin', site_a.spin)
    combined.set_dof('1.spin', site_b.spin)
    assert '0.spin' in combined.dofs
    assert '1.spin' in combined.dofs
    assert combined.spin is None  # conventional key unused
    assert combined.dofs['0.spin'] is site_a.spin
    assert combined.dofs['1.spin'].spin_vector.shape[-1] == 3


def _factor_names(site):
    return tuple(f.descriptive_name for f in site.symmetry.factors)


def _ops_as_numpy(site):
    return {name: op.to_numpy(understood_braiding=True) for name, op in site.onsite_operators.items()}


def test_set_common_symmetry_duplicate_site_rejected(block_backend):
    backend = backends.get_backend('fusion_tree', block_backend=block_backend)
    spin = sites.SpinSite(0.5, 'Sz', backend=backend)
    with pytest.raises(ValueError, match='same object multiple times'):
        sites.set_common_symmetry([spin, spin])


@pytest.mark.parametrize('mode', ['by_name', 'same'])
def test_set_common_symmetry_by_name(block_backend, mode):
    backend = backends.get_backend('fusion_tree', block_backend=block_backend)
    spin = sites.SpinSite(0.5, 'Sz', backend=backend)
    ferm = sites.SpinHalfFermionSite(conserve_N='N', conserve_S='Sz', backend=backend)
    spin_ops = _ops_as_numpy(spin)
    ferm_ops = _ops_as_numpy(ferm)

    sites.set_common_symmetry([spin, ferm], mode)

    assert spin.symmetry.is_equivalent_to(ferm.symmetry, strict_ordering=True)
    assert _factor_names(spin) == ('2*Sz', 'total_fermion_occupation', 'total_fermion_parity')
    spin.test_sanity()
    ferm.test_sanity()
    for name, op in spin_ops.items():
        npt.assert_equal(spin.onsite_operators[name].to_numpy(understood_braiding=True), op)
    for name, op in ferm_ops.items():
        npt.assert_equal(ferm.onsite_operators[name].to_numpy(understood_braiding=True), op)


def test_set_common_symmetry_independent(block_backend):
    backend = backends.get_backend('abelian', block_backend=block_backend)
    s1 = sites.SpinSite(0.5, 'Sz', backend=backend)
    s2 = sites.SpinSite(1.0, 'Sz', backend=backend)
    s1_ops = _ops_as_numpy(s1)
    s2_ops = _ops_as_numpy(s2)

    sites.set_common_symmetry([s1, s2], 'independent')

    assert s1.symmetry.is_equivalent_to(s2.symmetry, strict_ordering=True)
    # Same descriptive_name '2*Sz' but independent keeps both factors.
    assert len(s1.symmetry.factors) == 2
    assert _factor_names(s1) == ('2*Sz', '2*Sz')
    s1.test_sanity()
    s2.test_sanity()
    for name, op in s1_ops.items():
        npt.assert_equal(s1.onsite_operators[name].to_numpy(understood_braiding=True), op)
    for name, op in s2_ops.items():
        npt.assert_equal(s2.onsite_operators[name].to_numpy(understood_braiding=True), op)


def test_set_common_symmetry_drop(block_backend):
    backend = backends.get_backend('fusion_tree', block_backend=block_backend)
    spin = sites.SpinSite(0.5, 'Sz', backend=backend)
    ferm = sites.SpinlessFermionSite(conserve='N', backend=backend)
    spin_ops = _ops_as_numpy(spin)
    ferm_ops = _ops_as_numpy(ferm)

    sites.set_common_symmetry([spin, ferm], 'drop')

    assert len(spin.symmetry.factors) == 1
    assert isinstance(spin.symmetry.factors[0], lasyten.NoSymmetry)
    assert spin.symmetry.is_equivalent_to(ferm.symmetry)
    spin.test_sanity()
    ferm.test_sanity()
    for name, op in spin_ops.items():
        npt.assert_equal(spin.onsite_operators[name].to_numpy(understood_braiding=True), op)
    for name, op in ferm_ops.items():
        npt.assert_equal(ferm.onsite_operators[name].to_numpy(understood_braiding=True), op)


def test_set_common_symmetry_list_combo(block_backend):
    """Explicit linear combination (v1-style), e.g. total 2*Sz from fermion + spin."""
    backend = backends.get_backend('fusion_tree', block_backend=block_backend)
    ferm = sites.SpinHalfFermionSite(conserve_N='N', conserve_S='Sz', backend=backend)
    spin = sites.SpinSite(0.5, 'Sz', backend=backend)
    ferm_ops = _ops_as_numpy(ferm)
    spin_ops = _ops_as_numpy(spin)

    # SpinHalfFermionSite factors: 2*Sz, total_fermion_occupation, total_fermion_parity
    # SpinSite factors: 2*Sz
    new_symmetry = lasyten.U1('2*Sz').as_Symmetry()
    sites.set_common_symmetry(
        [ferm, spin],
        [[(1, 0, 0), (1, 1, 0)]],  # 2*Sz_f + 2*Sz_spin
        new_symmetry=new_symmetry,
    )

    assert _factor_names(ferm) == ('2*Sz',)
    assert ferm.symmetry.is_equivalent_to(spin.symmetry, strict_ordering=True)
    ferm.test_sanity()
    spin.test_sanity()
    for name, op in ferm_ops.items():
        npt.assert_equal(ferm.onsite_operators[name].to_numpy(understood_braiding=True), op)
    for name, op in spin_ops.items():
        npt.assert_equal(spin.onsite_operators[name].to_numpy(understood_braiding=True), op)


def test_set_common_symmetry_ferm_bos_combo(block_backend):
    backend = backends.get_backend('fusion_tree', block_backend=block_backend)
    ferm = sites.SpinlessFermionSite(conserve='N', backend=backend)
    bos = sites.SpinlessBosonSite(Nmax=2, conserve='N', backend=backend)
    ferm_ops = _ops_as_numpy(ferm)
    bos_ops = _ops_as_numpy(bos)

    # Fermion: U1(N) + FermionParity; Boson: U1(N). Keep N_f + 2 N_b only (drop parity).
    new_symmetry = lasyten.U1('N_f + 2 N_b').as_Symmetry()
    sites.set_common_symmetry(
        [ferm, bos],
        [[(1, 0, 0), (2, 1, 0)]],
        new_symmetry=new_symmetry,
    )

    assert _factor_names(ferm) == ('N_f + 2 N_b',)
    assert ferm.symmetry.is_equivalent_to(bos.symmetry, strict_ordering=True)
    for name, op in ferm_ops.items():
        npt.assert_equal(ferm.onsite_operators[name].to_numpy(understood_braiding=True), op)
    for name, op in bos_ops.items():
        npt.assert_equal(bos.onsite_operators[name].to_numpy(understood_braiding=True), op)
    ferm.test_sanity()
    bos.test_sanity()


@pytest.mark.parametrize('symmetry_combine', ['same', 'drop', 'independent'])
def test_grouped_site_spins(block_backend, symmetry_combine):
    backend = backends.get_backend('abelian', block_backend=block_backend)
    s0 = sites.SpinSite(0.5, 'Sz', backend=backend)
    s1 = sites.SpinSite(0.5, 'Sz', backend=backend)

    g = sites.GroupedSite([s0, s1], symmetry_combine=symmetry_combine)
    g.test_sanity()
    assert g.n_sites == 2
    assert g.labels == ['0', '1']
    assert 'Sz0' in g.onsite_operators
    assert 'Sz1' in g.onsite_operators
    assert '0.spin' in g.dofs
    assert '1.spin' in g.dofs
    assert g.spin is None
    assert g.dofs['0.spin'].spin_vector.shape[0] == g.dim

    # Ops match kroneckerproduct of the (possibly remapped) constituent sites.
    ws = g.sites
    expected0 = g.kroneckerproduct([ws[0].onsite_operators['Sz'], ws[1].onsite_operators['Id']])
    expected1 = g.kroneckerproduct([ws[0].onsite_operators['Id'], ws[1].onsite_operators['Sz']])
    assert lasyten.almost_equal(g.onsite_operators['Sz0'], expected0)
    assert lasyten.almost_equal(g.onsite_operators['Sz1'], expected1)
    assert 'up_0 down_1' in g.state_labels or 'down_0 up_1' in g.state_labels


def test_group_sites_chunking(block_backend):
    backend = backends.get_backend('abelian', block_backend=block_backend)
    chain = [sites.SpinSite(0.5, 'Sz', backend=backend) for _ in range(5)]
    grouped = sites.group_sites(chain, n=2, symmetry_combine='same')
    assert len(grouped) == 3
    assert grouped[0].n_sites == 2
    assert grouped[1].n_sites == 2
    assert grouped[2].n_sites == 1
    for g in grouped:
        g.test_sanity()


def test_grouped_site_dof_coupling(block_backend):
    from lasyten.models import couplings

    backend = backends.get_backend('abelian', block_backend=block_backend)
    s0 = sites.SpinSite(0.5, 'None', backend=backend)
    s1 = sites.SpinSite(0.5, 'None', backend=backend)
    g = sites.GroupedSite([s0, s1], symmetry_combine='same')
    # On-site field on first embedded spin of a single grouped site
    coup = couplings.spin_field_coupling([g], hx=1.0, dof='0.spin')
    coup.test_sanity()
    # Two-site heisenberg between two grouped sites' first spins
    g2 = sites.GroupedSite(
        [sites.SpinSite(0.5, 'None', backend=backend), sites.SpinSite(0.5, 'None', backend=backend)],
        symmetry_combine='same',
    )
    coup2 = couplings.heisenberg_coupling([g, g2], J=1.0, dof=['0.spin', '0.spin'])
    coup2.test_sanity()


def test_grouped_site_after_set_common_symmetry(block_backend):
    backend = backends.get_backend('fusion_tree', block_backend=block_backend)
    ferm = sites.SpinHalfFermionSite(conserve_N='N', conserve_S='Sz', backend=backend)
    spin = sites.SpinSite(0.5, 'Sz', backend=backend)
    sites.set_common_symmetry([ferm, spin], 'by_name')
    g = sites.GroupedSite([ferm, spin], labels=['e', 'i'], symmetry_combine='same')
    g.test_sanity()
    assert g.n_sites == 2
    assert 'e.spin' in g.dofs or 'e.occupation' in g.dofs


def test_grouped_site_same_rejects_mismatched_symmetry(block_backend):
    backend = backends.get_backend('abelian', block_backend=block_backend)
    s0 = sites.SpinSite(0.5, 'Sz', backend=backend)
    s1 = sites.SpinSite(0.5, 'parity', backend=backend)
    with pytest.raises(ValueError, match='equivalent symmetries'):
        sites.GroupedSite([s0, s1], symmetry_combine='same')
