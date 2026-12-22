"""Reusable axial FFTs of one cylindrical openPMD field mode."""

import typing
from types import MappingProxyType

import numpy as _np

from ..spectral import fft
from ..units import conj, real

if typing.TYPE_CHECKING:
    from .wrapper import OpenPMDWrapper

_ALL_FIELDS = ('Er', 'Et', 'Ez', 'Br', 'Bt', 'Bz')
_TRANSVERSE_FIELDS = ('Er', 'Et', 'Br', 'Bt')


def _normalize_fields(fields):
    if isinstance(fields, str) and fields == 'all':
        return _ALL_FIELDS
    if (
        isinstance(fields, str)
        or not isinstance(fields, typing.Sequence)
        or not fields
        or any(not isinstance(field, str) or field not in _ALL_FIELDS for field in fields)
    ):
        raise ValueError(f'Unknown {fields=}; use "all" or a nonempty list of {_ALL_FIELDS}')
    if len(set(fields)) != len(fields):
        raise ValueError(f'Duplicate entries in {fields=}')
    return tuple(fields)


def _normalize_options(density, grid):
    if density not in ('radial', 'angular_average', 'radial_integral'):
        raise ValueError(f'Unknown {density=}; use "radial", "angular_average" or "radial_integral"')
    if grid is True:
        return 'mesh'
    if grid is False or grid in ('mesh', 'axes'):
        return grid
    raise ValueError(f'Unknown {grid=}; use False, True, "mesh" or "axes"')


class LongitudinalSpectralFields:
    """Prepare complex axial FFTs for one iteration and cylindrical mode.

    Parameters
    ----------
    diagnostics : OpenPMDWrapper
        Source used to read the fields during construction only.
    iteration : int
        Iteration number to read.
    mode : int
        Non-negative integer angular mode; ``'all'`` is not supported.
    fields : sequence of str | {'all'}, optional
        Nonempty, unique selection of Er, Et, Ez, Br, Bt, Bz.
        Defaults to ``'all'``, preparing all six components.
    padding_factor : float, optional
        Finite axial zero-padding factor at least 1. Defaults to 1.0.

    Attributes
    ----------
    transforms : mapping of str to pint.Quantity
        Read-only complex arrays with shape (Nr, Nkz), keyed by component.
        Electric transforms have units V; magnetic transforms have units T*m.
    kz : pint.Quantity
        Full signed, shifted FFT axis in radians/m, shape (Nkz,).
    r : pint.Quantity
        Nonnegative radial axis in micrometers, shape (Nr,).
    z_origin : pint.Quantity
        Original first axial coordinate in meters.
    iteration : int
        Prepared iteration number.
    mode : int
        Prepared angular mode number.
    padding_factor : float
        Requested axial zero-padding factor.

    Notes
    -----
    The transform acts along z, including for transverse field components.
    FFTs use z - z_origin and Parseval normalization:
    sum(abs(F)**2)*dkz = sum(abs(f)**2)*dz. No angular mode weight or
    frequency folding is applied to the stored transforms. Calculations
    apply weight 1 for mode zero and 1/2 otherwise, then fold products
    onto nonnegative kz, counting DC and Nyquist once. No real-space
    fields or source wrapper are retained; calculations perform no I/O.
    """

    def __init__(
        self,
        diagnostics: 'OpenPMDWrapper',
        iteration: int,
        mode: int,
        *,
        fields: typing.Sequence[str] | typing.Literal['all'] = 'all',
        padding_factor: float = 1.0,
    ):
        fields = _normalize_fields(fields)
        if not isinstance(mode, int) or isinstance(mode, bool) or mode < 0:
            raise ValueError('mode must be a non-negative integer')
        if not _np.isfinite(padding_factor) or padding_factor < 1:
            raise ValueError('padding_factor must be finite and greater than or equal to 1')
        self.iteration = iteration
        self.mode = mode
        self.padding_factor = padding_factor
        self.ureg = diagnostics.ureg
        self.c = self.ureg('speed_of_light')
        transformed = {}
        for field in fields:
            z, r, data = diagnostics.read_cylindrical_mode(
                iteration, field[0], field[1], mode, grid='axes', only_positive_r=True
            )
            z = z.to('m')
            r = r.to('um')
            if z.ndim != 1 or r.ndim != 1 or data.shape != (len(r), len(z)):
                raise ValueError('Fields must have shape (Nr, Nz) matching their coordinate axes')
            if not transformed:
                if len(z) < 2:
                    raise ValueError('Axial spectra require at least two z samples')
                dz = z[1] - z[0]
                if (
                    not _np.all(_np.isfinite(z.magnitude))
                    or dz.magnitude <= 0
                    or not _np.allclose(_np.diff(z.magnitude), dz.magnitude, rtol=1e-7, atol=0)
                ):
                    raise ValueError('Axial spectra require a uniform, increasing z grid')
                if (
                    not _np.all(_np.isfinite(r.magnitude))
                    or _np.any(r.magnitude < 0)
                    or _np.any(_np.diff(r.magnitude) <= 0)
                ):
                    raise ValueError('Radial coordinates must be finite, nonnegative, and increasing')
                reference_z, reference_r = z, r
            elif (
                z.shape != reference_z.shape
                or r.shape != reference_r.shape
                or not _np.allclose(z.magnitude, reference_z.magnitude, rtol=1e-12, atol=0)
                or not _np.allclose(r.magnitude, reference_r.magnitude, rtol=1e-12, atol=0)
            ):
                raise ValueError('All components must have matching z and r grids')
            kz, amplitude = fft(data, z - z[0], axis=-1, padding_factor=padding_factor)
            amplitude.magnitude.flags.writeable = False
            transformed[field] = amplitude
        self.kz = kz
        self.r = reference_r.copy()
        self.z_origin = reference_z[0].copy()
        self.kz.magnitude.flags.writeable = False
        self.r.magnitude.flags.writeable = False
        self.transforms = MappingProxyType(transformed)

    def calculate_energy_density(
        self,
        *,
        fields: typing.Sequence[str] | typing.Literal['all'] = 'all',
        density: typing.Literal['radial', 'angular_average', 'radial_integral'] = 'angular_average',
        grid: bool | typing.Literal['mesh', 'axes'] = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the mixed axial-wavenumber/radial spectral EM energy density.

        Parameters
        ----------
        fields : sequence of str | {'all'}, optional
            Components whose energies are included, selected from ``'Er'``,
            ``'Et'``, ``'Ez'``, ``'Br'``, ``'Bt'`` and ``'Bz'``. For example,
            ``['Er', 'Et', 'Br', 'Bt']`` gives transverse energy.
            Defaults to ``'all'``, requiring all six components even if only a
            subset was prepared.
        density : {'radial', 'angular_average', 'radial_integral'}, optional
            ``'angular_average'`` returns the azimuthally averaged spectrum
            in ``J/m``. ``'radial'`` includes ``2*pi*abs(r)`` and returns
            energy per ``dkz dr`` in ``J``. ``'radial_integral'`` integrates
            the annular density over positive r and returns ``dU/dkz``
            in ``J*m``.
            Defaults to ``'angular_average'``.
        grid : bool | {'mesh', 'axes'}, optional
            ``False`` returns only the spectrum. ``True`` or ``'mesh'``
            includes coordinate meshes; ``'axes'`` includes 1D axes.
            For ``density='radial_integral'``, any enabled grid returns
            the 1D kz axis.
            Defaults to ``False``.
        only_positive_r : bool, optional
            Return only the non-negative radial half when ``True``.
            Defaults to ``False``, mirroring the result for symmetric plots.
            Ignored for ``density='radial_integral'``, which always
            integrates the physical positive-r half once.

        Returns
        -------
        pint.Quantity | tuple
            Spectrum with shape ``(Nr, Nkz)`` on ``kz >= 0``. With
            ``grid='axes'``, returns ``(kz, r, spectrum)`` with wavenumbers
            in radians/m and radii in micrometers. With ``grid=True`` or
            ``'mesh'``, returns ``(kkz, rr, spectrum)`` coordinate meshes.
            For ``density='radial_integral'``, the spectrum has shape
            ``(Nkz,)`` and any enabled grid returns ``(kz, spectrum)``.

        Raises
        ------
        ValueError
            If options are invalid, fields are empty or duplicated, or required
            field components have not been prepared.

        Notes
        -----
        Negative-wavenumber contributions are folded into positive bins;
        DC and Nyquist are counted once.
        Sum the radial spectrum over positive r with weights ``dkz*dr`` to
        obtain energy in J.
        ``'radial_integral'`` uses trapezoidal radial integration, as in the
        real-space energy and power methods. Integrate the resulting 1D
        density with cell weights ``dkz`` to obtain energy in J.
        Padding gives a finer kz grid without changing the integrated energy
        or adding physical spectral resolution.
        """
        grid = _normalize_options(density, grid)
        fields = _normalize_fields(fields)
        kz, r, spectra = self._calculate_spectra('energy', fields)
        return _format_mode_spectra(kz, r, spectra, density, grid, only_positive_r)

    def calculate_power_density(
        self,
        *,
        density: typing.Literal['radial', 'angular_average', 'radial_integral'] = 'angular_average',
        grid: bool | typing.Literal['mesh', 'axes'] = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the axial Poynting co-spectrum on the ``(r, kz)`` grid.

        Parameters
        ----------
        density : {'radial', 'angular_average', 'radial_integral'}, optional
            ``'angular_average'`` returns the azimuthally averaged
            co-spectrum in ``W``. ``'radial'`` includes ``2*pi*abs(r)``
            and returns ``W*m``. ``'radial_integral'`` integrates the annular
            density over positive r and returns ``W*m^2``.
            Defaults to ``'angular_average'``.
        grid : bool | {'mesh', 'axes'}, optional
            ``False`` returns only the co-spectrum. ``True`` or ``'mesh'``
            includes coordinate meshes; ``'axes'`` includes 1D axes.
            For ``density='radial_integral'``, any enabled grid returns
            the 1D kz axis.
            Defaults to ``False``.
        only_positive_r : bool, optional
            Return only the non-negative radial half when ``True``.
            Defaults to ``False``, mirroring the result for symmetric plots.
            Ignored for ``density='radial_integral'``, which always
            integrates the physical positive-r half once.

        Returns
        -------
        pint.Quantity | tuple
            Co-spectrum with shape ``(Nr, Nkz)`` on ``kz >= 0``. With
            ``grid='axes'``, returns ``(kz, r, spectrum)`` with wavenumbers
            in radians/m and radii in micrometers. With ``grid=True`` or
            ``'mesh'``, returns ``(kkz, rr, spectrum)`` coordinate meshes.
            For ``density='radial_integral'``, the co-spectrum has shape
            ``(Nkz,)`` and any enabled grid returns ``(kz, spectrum)``.

        Raises
        ------
        ValueError
            If options are invalid or any of Er, Et, Br, Bt were not prepared.

        Notes
        -----
        Form ``Re(Er*conj(Bt) - Et*conj(Br))/mu0`` from axial field FFTs.
        Its sign measures axial flow.

        Mode selection, folding onto ``kz >= 0``, radial mirroring, and grid
        returns follow :meth:`calculate_energy_density`.
        ``density='angular_average'`` returns W; ``'radial'`` includes
        ``2*pi*abs(r)`` and returns W*m. Integrating over kz recovers the
        z-integrated real-space Poynting density.
        The radial integral also integrates over the transverse plane.
        Integrating it over kz gives ``integral(P(z) dz)`` in ``W*m``.
        """
        grid = _normalize_options(density, grid)
        kz, r, spectra = self._calculate_spectra('power', _TRANSVERSE_FIELDS)
        return _format_mode_spectra(kz, r, spectra, density, grid, only_positive_r)

    def calculate_directional_energy_density(
        self,
        *,
        layout: typing.Literal['signed', 'separate'] = 'signed',
        density: typing.Literal['radial', 'angular_average', 'radial_integral'] = 'angular_average',
        grid: bool | typing.Literal['mesh', 'axes'] = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the nonnegative axial energy split ``u+`` and ``u-``.

        Parameters
        ----------
        layout : {'signed', 'separate'}, optional
            ``'signed'`` places ``u+`` at positive kz and ``u-`` at negative
            kz, with their sum at zero. ``'separate'`` returns both arrays
            on a shared nonnegative kz axis. Defaults to ``'signed'``.
        density : {'radial', 'angular_average', 'radial_integral'}, optional
            ``'angular_average'`` returns azimuthally averaged spectra in
            ``J/m``. ``'radial'`` includes ``2*pi*abs(r)`` and returns
            energy per ``dkz dr`` in ``J``. ``'radial_integral'`` integrates
            each annular density over positive r and returns ``J*m``.
            Defaults to ``'angular_average'``.
        grid : bool | {'mesh', 'axes'}, optional
            ``False`` returns only spectra. ``True`` or ``'mesh'`` includes
            coordinate meshes; ``'axes'`` includes 1D axes.
            For ``density='radial_integral'``, any enabled grid returns
            the 1D kz axis.
            Defaults to ``False``.
        only_positive_r : bool, optional
            Return only the non-negative radial half when ``True``.
            Defaults to ``False``, mirroring the result for symmetric plots.
            Ignored for ``density='radial_integral'``, which always
            integrates the physical positive-r half once.

        Returns
        -------
        pint.Quantity | tuple
            For ``layout='signed'``, returns one spectrum with shape
            ``(Nr, 2*Nkz-1)``, where ``Nkz`` counts the nonnegative, padded
            FFT bins. For ``'separate'``, returns ``(u_plus, u_minus)``, each
            with shape ``(Nr, Nkz)``.

            With ``grid='axes'``, prepends ``(kz, r)`` to the returned
            spectra, with wavenumbers in radians/m and radii in micrometers.
            With ``grid=True`` or ``'mesh'``, prepends coordinate meshes
            ``(kkz, rr)`` instead.

            For ``density='radial_integral'``, removes the radial dimension,
            giving shape ``(2*Nkz-1,)`` for ``'signed'`` or two arrays of
            shape ``(Nkz,)`` for ``'separate'``. Any enabled grid returns
            ``(kz, spectrum)`` or ``(kz, u_plus, u_minus)``, respectively.

        Raises
        ------
        ValueError
            If options are invalid or any of Er, Et, Br, Bt were not prepared.

        Notes
        -----
        ``u+ + u- = u_perp`` and ``u+ - u- = Sz/c``, using the transverse
        electric and magnetic fields. These are forward/backward energies
        for axial vacuum waves, approximate directional energies for
        paraxial waves, and axial flux imbalance measures for general fields.
        No Fourier-Hankel transform or oblique-wave projection is performed.

        ``layout='signed'`` places the folded ``u+`` at positive kz and
        ``u-`` at negative kz, with their sum at zero. The sign labels the
        energy split, not the original field Fourier harmonic. Even-length
        transforms retain the two split contributions at opposite Nyquist
        endpoints. Summing with ``dkz`` preserves transverse energy.

        Folding, mode selection, and radial mirroring follow
        :meth:`calculate_energy_density`.
        """
        grid = _normalize_options(density, grid)
        if layout not in ('signed', 'separate'):
            raise ValueError(f'Unknown {layout=}; use "signed" or "separate"')
        kz, r, spectra = self._calculate_spectra('directional', _TRANSVERSE_FIELDS)
        if layout == 'signed':
            plus, minus = spectra
            zero = plus[:, :1] + minus[:, :1]
            spectra = (_np.concatenate((minus[:, :0:-1], zero, plus[:, 1:]), axis=-1),)
            kz = _np.concatenate((-kz[:0:-1], kz))
        return _format_mode_spectra(kz, r, spectra, density, grid, only_positive_r)

    def _calculate_spectra(self, quantity, fields):
        missing = set(fields) - self.transforms.keys()
        if missing:
            raise ValueError(f'Required field components were not prepared: {sorted(missing)}')
        eps0 = self.ureg('vacuum_permittivity')
        mu0 = self.ureg('vacuum_permeability')
        if quantity == 'energy':
            energy = 0
            for field in fields:
                amplitude = self.transforms[field]
                factor = eps0 / 2 if field[0] == 'E' else 1 / (2 * mu0)
                energy += factor * abs(amplitude) ** 2
            spectra = (energy.to('J/m'),)
        else:
            er, et = self.transforms['Er'], self.transforms['Et']
            br, bt = self.transforms['Br'], self.transforms['Bt']
            if quantity == 'power':
                spectra = ((real(er * conj(bt) - et * conj(br)) / mu0).to('W'),)
            else:
                # Squared combinations avoid cancellation in a weak split.
                plus = eps0 / 4 * (abs(er + self.c * bt) ** 2 + abs(et - self.c * br) ** 2)
                minus = eps0 / 4 * (abs(er - self.c * bt) ** 2 + abs(et + self.c * br) ** 2)
                spectra = (plus.to('J/m'), minus.to('J/m'))

        # fft() returns shifted frequencies. Pair bins modulo nz, including
        # the even-length Nyquist bin stored at negative k by fftfreq().
        nz = len(self.kz)
        bins = _np.arange(nz // 2 + 1)
        positive = (bins + nz // 2) % nz
        negative = (-bins + nz // 2) % nz
        partner_weight = (positive != negative).astype(float)
        mode_weight = 1.0 if self.mode == 0 else 0.5
        spectra = tuple(
            mode_weight * (spectrum[:, positive] + partner_weight * spectrum[:, negative]) for spectrum in spectra
        )
        kz = abs(self.kz[positive]).to('1/m')
        return kz, self.r, spectra


def _format_mode_spectra(kz, r, spectra, density, grid, only_positive_r):
    if density in ('radial', 'radial_integral'):
        spectra = tuple((2 * _np.pi * r.to('m')[:, None] * spectrum).to_base_units() for spectrum in spectra)
    if density == 'radial_integral':
        spectra = tuple(_np.trapezoid(spectrum, r.to('m'), axis=0).to_base_units() for spectrum in spectra)
        if grid:
            return kz, *spectra
        return spectra[0] if len(spectra) == 1 else spectra
    if not only_positive_r:
        mirror = _np.flatnonzero(r.magnitude > 0)[::-1]
        r = _np.concatenate((-r[mirror], r))
        spectra = tuple(_np.concatenate((spectrum[mirror], spectrum), axis=0) for spectrum in spectra)
    if grid == 'mesh':
        rr, kkz = _np.meshgrid(r, kz, indexing='ij')
        return kkz, rr, *spectra
    if grid == 'axes':
        return kz, r, *spectra
    return spectra[0] if len(spectra) == 1 else spectra
