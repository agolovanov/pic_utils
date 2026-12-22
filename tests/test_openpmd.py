import numpy as np
import pint
import pytest
from utils import assert_allclose_units

ureg = pint.get_application_registry()


@pytest.fixture
def cylindrical_diagnostics(monkeypatch):
    from pic_utils.openpmd import OpenPMDWrapper

    diagnostics = OpenPMDWrapper.__new__(OpenPMDWrapper)
    diagnostics.ureg = ureg
    diagnostics.c = ureg('speed_of_light')
    diagnostics.nz = 8

    def read(iteration, record, component, mode, *, grid=False, only_positive_r=False):
        z = (1.5 + np.arange(diagnostics.nz) * 0.2) * ureg.um
        r = np.array([0, 0.5, 1.0]) * ureg.um
        rng = np.random.default_rng(100 * mode + 10 * (record == 'B') + 'rtz'.index(component))
        data = rng.normal(size=(3, diagnostics.nz)) + 1j * rng.normal(size=(3, diagnostics.nz))
        if mode == 0:
            data = data.real
        data = data * ureg('V/m')
        if record == 'B':
            data = (data / diagnostics.c).to('T')
        return (z, r, data) if grid else data

    monkeypatch.setattr(diagnostics, 'read_cylindrical_mode', read)
    monkeypatch.setattr(diagnostics, 'available_cylindrical_modes', lambda record: [0, 1] if record == 'E' else [0])
    return diagnostics


def test_prepared_fields_need_no_further_reads(cylindrical_diagnostics, monkeypatch):
    diagnostics = cylindrical_diagnostics
    prepared = diagnostics.calculate_longitudinal_spectral_fields(42, 0)

    def unavailable(*args, **kwargs):
        pytest.fail('Calculations on prepared fields must not read the source again')

    monkeypatch.setattr(diagnostics, 'read_cylindrical_mode', unavailable)
    energy = prepared.calculate_energy_density()
    power = prepared.calculate_power_density()
    prepared.calculate_directional_energy_density()
    prepared.calculate_energy_density(fields=['Er'])
    assert_allclose_units(prepared.calculate_energy_density(), energy)
    assert_allclose_units(prepared.calculate_power_density(), power)


@pytest.mark.parametrize('mode,nz,padding', [(0, 7, 1), (0, 8, 2), (1, 8, 1), (1, 7, 2)])
def test_spectral_energy_and_power_conserve_real_space_integrals(cylindrical_diagnostics, mode, nz, padding):
    diagnostics = cylindrical_diagnostics
    diagnostics.nz = nz
    # Reconstruct real fields around the azimuth, independently of spectral mode weights.
    theta = np.arange(16) * 2 * np.pi / 16
    fields = {}
    for field in ('Er', 'Et', 'Ez', 'Br', 'Bt', 'Bz'):
        z, _, amplitude = diagnostics.read_cylindrical_mode(42, *field, mode, grid='axes')
        fields[field] = (amplitude[..., None] * np.exp(1j * mode * theta)).real
    eps0, mu0 = ureg('vacuum_permittivity'), ureg('vacuum_permeability')
    energy = sum(
        eps0 / 2 * fields['E' + component] ** 2 + fields['B' + component] ** 2 / (2 * mu0) for component in 'rtz'
    )
    power = (fields['Er'] * fields['Bt'] - fields['Et'] * fields['Br']) / mu0
    dz = z[1] - z[0]
    expected_energy = (energy.mean(axis=-1).sum(axis=-1) * dz).to('J/m^2')
    expected_power = (power.mean(axis=-1).sum(axis=-1) * dz).to('W/m')

    prepared = diagnostics.calculate_longitudinal_spectral_fields(42, mode, padding_factor=padding)
    k, _, spectral_energy = prepared.calculate_energy_density(grid='axes', only_positive_r=True)
    _, _, spectral_power = prepared.calculate_power_density(grid='axes', only_positive_r=True)
    dk = k[1] - k[0]
    assert_allclose_units((spectral_energy.sum(axis=-1) * dk).to('J/m^2'), expected_energy)
    assert_allclose_units((spectral_power.sum(axis=-1) * dk).to('W/m'), expected_power)


@pytest.mark.parametrize('direction', [1, -1])
def test_axial_vacuum_wave_direction_and_energy(cylindrical_diagnostics, monkeypatch, direction):
    diagnostics = cylindrical_diagnostics
    z = np.arange(8) * ureg.um
    r = np.array([0, 1]) * ureg.um
    electric = np.broadcast_to(np.cos(2 * np.pi * np.arange(8) / 8), (2, 8)) * ureg('V/m')

    def read(iteration, record, component, mode, **kwargs):
        data = electric if record == 'E' and component == 'r' else 0 * electric
        if record == 'B':
            data = (direction * electric / diagnostics.c if component == 't' else 0 * electric / diagnostics.c).to('T')
        return z, r, data

    monkeypatch.setattr(diagnostics, 'read_cylindrical_mode', read)
    prepared = diagnostics.calculate_longitudinal_spectral_fields(42, 0)
    k, _, forward, backward = prepared.calculate_directional_energy_density(
        layout='separate', grid='axes', only_positive_r=True
    )
    active, inactive = (forward, backward) if direction == 1 else (backward, forward)
    dk = k[1] - k[0]
    # A unit-amplitude vacuum wave has mean EM energy density eps0/2.
    expected = (ureg('vacuum_permittivity') / 2 * ureg('V/m') ** 2 * 8 * ureg.um).to('J/m^2')
    assert_allclose_units((active.sum(axis=-1) * dk).to('J/m^2'), np.ones(2) * expected)
    assert np.max(abs(inactive / active.max()).to('').magnitude) < 1e-28
    assert_allclose_units(k[np.argmax(active[0].magnitude)], (2 * np.pi / (8 * ureg.um)).to('1/m'))
    signed_k, _, signed = prepared.calculate_directional_energy_density(grid='axes', only_positive_r=True)
    assert direction * signed_k[np.argmax(signed[0].magnitude)] > 0 * ureg('1/m')


def test_partial_preparation_requires_missing_fields(cylindrical_diagnostics):
    diagnostics = cylindrical_diagnostics
    prepared = diagnostics.calculate_longitudinal_spectral_fields(42, 0, fields=['Er'])
    k, _, energy = prepared.calculate_energy_density(fields=['Er'], grid='axes', only_positive_r=True)
    z, _, er = diagnostics.read_cylindrical_mode(42, 'E', 'r', 0, grid='axes')
    expected = (ureg('vacuum_permittivity') / 2 * (er**2).sum(axis=-1) * (z[1] - z[0])).to('J/m^2')
    assert_allclose_units((energy.sum(axis=-1) * (k[1] - k[0])).to('J/m^2'), expected)
    with pytest.raises(ValueError):
        prepared.calculate_energy_density()
    with pytest.raises(ValueError):
        prepared.calculate_power_density()


def test_all_modes_respects_selected_records(cylindrical_diagnostics):
    diagnostics = cylindrical_diagnostics
    # E contains modes 0 and 1; B contains only mode 0.
    all_electric = diagnostics.calculate_mode_spectral_energy_density(42, fields=['Er'])
    individual = [diagnostics.calculate_mode_spectral_energy_density(42, mode, fields=['Er']) for mode in (0, 1)]
    assert_allclose_units(all_electric, sum(individual))
    assert_allclose_units(
        diagnostics.calculate_mode_spectral_power_density(42), diagnostics.calculate_mode_spectral_power_density(42, 0)
    )
