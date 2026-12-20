import typing

import numpy as _np
import pandas as _pd
import pint as _pint
from openpmd_viewer.addons import LpaDiagnostics as _Lpa

from ..electromagnetism import mode_energy_density, mode_poynting_vector

if typing.TYPE_CHECKING:
    from ..plasma import PlasmaUnits

GridMode = typing.Literal['mesh', 'axes']
GridOption = bool | GridMode


class OpenPMDWrapper:
    def __init__(self, folder, plasma_units: 'PlasmaUnits | None' = None) -> None:
        self.simulation = _Lpa(folder)
        self.ureg = _pint.get_application_registry()
        self.plasma_units = plasma_units

        self.c = self.ureg('speed_of_light')

    def _get_field_units(self, field: str):
        if field == 'E':
            return self.ureg('V/m')
        if field == 'B':
            return self.ureg('tesla')
        if field == 'J':
            return self.ureg('C/m^2/s')
        if field.startswith('rho'):
            return self.ureg('C/m^3')
        return self.ureg.dimensionless

    def _normalize_grid(self, grid: GridOption) -> 'GridMode | typing.Literal[False]':
        if grid is True:
            return 'mesh'
        if grid is False:
            return False
        if grid in ('mesh', 'axes'):
            return grid
        raise ValueError(f'Unknown {grid=}; use False, True, "mesh" or "axes"')

    def _coordinate_to_output_units(self, coordinate, plasma_units):
        coordinate = (coordinate * self.ureg.m).to('um')
        if plasma_units is not None:
            coordinate = plasma_units.convert_to_unitless(coordinate)
        return coordinate

    def read_field(
        self,
        iteration: int,
        field: str,
        component: str | None = None,
        *,
        geometry: typing.Literal['xz', 'yz', 'xy', '3d'] = 'xz',
        grid: GridOption = False,
        mode: int | typing.Literal['all'] = 'all',
        only_positive_r: bool = False,
        slice_relative_position: float | list[float] | None = None,
        plasma_units: 'PlasmaUnits | typing.Literal["auto"] | None' = 'auto',
    ) -> '_np.ndarray | _pint.Quantity | tuple[_np.ndarray | _pint.Quantity, ...]':
        """
        Read an openPMD field component in one of the supported geometries.

        The field is read through openPMD-viewer's ``get_field`` API and then
        converted to pint units, or to the configured plasma units when
        requested.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        field : str
            Field record name, for example ``'E'``, ``'B'``, ``'J'`` or a
            charge-density record such as ``'rho_electrons'``.
        component : str | None, optional
            Field component for vector records, for example ``'x'``, ``'y'``
            or ``'z'``. Use ``None`` for scalar records.
        geometry : {'xz', 'yz', 'xy', '3d'}, optional
            Geometry to return:

            - ``'xz'``: theta-mode plane at ``theta = 0``.
            - ``'yz'``: theta-mode plane at ``theta = pi / 2``.
            - ``'xy'``: Cartesian transverse slice at fixed ``z``.
            - ``'3d'``: full Cartesian reconstruction.

        grid : bool | {'mesh', 'axes'}, optional
            When ``True`` or ``'mesh'``, return coordinate grids together with
            the field. When ``'axes'``, return 1D coordinate axes together with
            the field.
        mode : int | {'all'}, optional
            Azimuthal mode passed to openPMD-viewer. Use ``'all'`` to sum all
            available modes.
        only_positive_r : bool, optional
            For ``'xz'`` and ``'yz'``, keep only the non-negative radial half
            of the plane.
        slice_relative_position : float | list[float] | None, optional
            Relative slice position passed to openPMD-viewer for ``'xy'``
            geometry. Values are in ``[-1, 1]``; ``0`` is the center of the
            simulation box. This argument is only supported for ``'xy'``.
        plasma_units : PlasmaUnits | {'auto'} | None, optional
            Unit conversion policy. ``'auto'`` uses the wrapper's configured
            plasma units, ``None`` keeps pint quantities, and a ``PlasmaUnits``
            instance converts the field and grids to unitless plasma units.

        Returns
        -------
        numpy.ndarray | pint.Quantity | tuple
            If ``grid`` is ``False``, returns the field array.

            If ``grid`` is ``True`` or ``'mesh'``, returns:

            - ``(zz, xx, f)`` for ``'xz'`` and ``'yz'``.
            - ``(xx, yy, f)`` for ``'xy'``.
            - ``(zz, xx, yy, f)`` for ``'3d'``.

            If ``grid`` is ``'axes'``, returns:

            - ``(z, x, f)`` for ``'xz'`` and ``'yz'``.
            - ``(x, y, f)`` for ``'xy'``.
            - ``(z, x, y, f)`` for ``'3d'``.

        Raises
        ------
        ValueError
            If ``geometry`` is unsupported, if ``only_positive_r`` is used
            with ``'xy'`` or ``'3d'``, or if ``slice_relative_position`` is
            provided for a geometry other than ``'xy'``.
        """
        grid = self._normalize_grid(grid)

        if geometry != 'xy' and slice_relative_position is not None:
            raise ValueError(f'Value {slice_relative_position=} is only allowed when geometry="xy"')

        if geometry == 'xz':
            theta = 0.0
            slice_across = None
        elif geometry == 'yz':
            theta = _np.pi / 2
            slice_across = None
        elif geometry == 'xy':
            if only_positive_r:
                raise ValueError(f'Value {only_positive_r=} is not allowed when {geometry=}')
            theta = None
            slice_across = 'z'
        elif geometry == '3d':
            if only_positive_r:
                raise ValueError(f'Value {only_positive_r=} is not allowed when {geometry=}')
            theta = None
            slice_across = None
        else:
            raise ValueError(f'Geometry {geometry} is not available, only xz, yz, xy, 3d')

        if plasma_units == 'auto':
            plasma_units = self.plasma_units

        f, f_info = self.simulation.get_field(
            field,
            component,
            iteration=iteration,
            theta=theta,
            m=mode,
            slice_across=slice_across,
            slice_relative_position=slice_relative_position,
        )

        f = f * self._get_field_units(field)

        if plasma_units is not None:
            f = plasma_units.convert_to_unitless(f)

        if geometry == '3d':
            if grid:
                x = self._coordinate_to_output_units(f_info.x, plasma_units)
                y = self._coordinate_to_output_units(f_info.y, plasma_units)
                z = self._coordinate_to_output_units(f_info.z, plasma_units)
                if grid == 'axes':
                    return z, x, y, f
                else:
                    xx, yy, zz = _np.meshgrid(x, y, z, indexing='ij')
                    return zz, xx, yy, f
            else:
                return f
        elif geometry == 'xy':
            if grid:
                x = self._coordinate_to_output_units(f_info.x, plasma_units)
                y = self._coordinate_to_output_units(f_info.y, plasma_units)
                if grid == 'axes':
                    return x, y, f
                else:
                    xx, yy = _np.meshgrid(x, y, indexing='ij')
                    return xx, yy, f
            else:
                return f
        else:
            r = f_info.r
            if only_positive_r:
                index = len(r) // 2
                f = f[index:, :]
                r = r[index:]
            if grid:
                z = self._coordinate_to_output_units(f_info.z, plasma_units)
                x = self._coordinate_to_output_units(r, plasma_units)
                if grid == 'axes':
                    return z, x, f
                else:
                    xx, zz = _np.meshgrid(x, z, indexing='ij')
                    return zz, xx, f
            else:
                return f

    def read_poynting_vector(
        self,
        iteration,
        component,
        *,
        geometry: typing.Literal['xz', 'yz', 'xy', '3d'] = 'xz',
        grid: GridOption = False,
        mode='all',
        only_positive_r=False,
        slice_relative_position=None,
    ):
        if component != 'z':
            raise NotImplementedError(f'Components other than z are not implemented yet, {component} not available')

        grid = self._normalize_grid(grid)

        kwargs = {
            'geometry': geometry,
            'mode': mode,
            'only_positive_r': only_positive_r,
            'slice_relative_position': slice_relative_position,
        }

        by = self.read_field(iteration, 'B', 'y', grid=False, **kwargs)
        ex = self.read_field(iteration, 'E', 'x', grid=grid, **kwargs)

        if grid:
            if geometry == '3d':
                zz, xx, yy, ex = ex
            else:
                xx, yy, ex = ex

        sz = ex * by
        del ex, by

        bx = self.read_field(iteration, 'B', 'x', grid=False, **kwargs)
        ey = self.read_field(iteration, 'E', 'y', grid=False, **kwargs)
        sz -= bx * ey
        del bx, ey

        mu0 = self.ureg('vacuum_permeability')
        sz = (sz / mu0).to('W/m^2')

        if grid:
            if geometry == '3d':
                return zz, xx, yy, sz
            else:
                return xx, yy, sz
        else:
            return sz

    def read_fluence(
        self,
        iteration,
        *,
        geometry: typing.Literal['x', 'y', 'xy'] = 'xy',
        grid: GridOption = False,
        mode='all',
        only_positive_r=False,
    ):
        """
        Calculate the transverse fluence distribution from the longitudinal Poynting vector.

        The fluence is evaluated from a field snapshot as ``integral(S_z dz) / c``.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        geometry : {'x', 'y', 'xy'}, optional
            Transverse distribution to return. ``'x'`` and ``'y'`` return 1D
            profiles calculated from the corresponding longitudinal plane.
            ``'xy'`` returns a 2D transverse map calculated from the full 3D
            reconstruction.
        grid : bool | {'mesh', 'axes'}, optional
            When ``True`` or ``'mesh'``, return transverse coordinate grids
            together with the fluence distribution. When ``'axes'``, return 1D
            coordinate axes together with the fluence distribution.
        mode : int | {'all'}, optional
            Azimuthal mode passed to openPMD-viewer.
        only_positive_r : bool, optional
            For ``'x'`` and ``'y'``, keep only the non-negative radial half of
            the source longitudinal plane.

        Returns
        -------
        pint.Quantity | tuple
            Fluence in ``J/m^2``. With ``grid=True``, returns ``(x, fluence)``
            for ``'x'``, ``(y, fluence)`` for ``'y'``, and ``(xx, yy, fluence)``
            for ``'xy'``. With ``grid='axes'``, returns ``(x, y, fluence)`` for
            ``'xy'``.
        """
        grid = self._normalize_grid(grid)

        if geometry == 'x':
            source_geometry = 'xz'
        elif geometry == 'y':
            source_geometry = 'yz'
        elif geometry == 'xy':
            if only_positive_r:
                raise ValueError(f'Value {only_positive_r=} is not allowed when {geometry=}')
            source_geometry = '3d'
        else:
            raise ValueError(f'Geometry {geometry} is not available, only x, y, xy')

        data = self.read_poynting_vector(
            iteration,
            'z',
            geometry=source_geometry,
            grid='axes',
            mode=mode,
            only_positive_r=only_positive_r,
        )

        if geometry == 'xy':
            z, x, y, sz = data
            fluence = (_np.trapezoid(sz, z, axis=2) / self.c).to('J/m^2')
            if grid == 'mesh':
                xx, yy = _np.meshgrid(x, y, indexing='ij')
                return xx, yy, fluence
            elif grid == 'axes':
                return x, y, fluence
            else:
                return fluence
        else:
            z, transverse, sz = data
            fluence = (_np.trapezoid(sz, z, axis=1) / self.c).to('J/m^2')
            if grid:
                return transverse, fluence
            else:
                return fluence

    def read_cylindrical_mode(
        self,
        iteration: int,
        field: str,
        component: str | None,
        mode: int,
        *,
        grid: GridOption = False,
        only_positive_r: bool = False,
    ):
        """
        Read the raw complex cylindrical amplitude for one theta mode.

        openPMD-viewer exposes theta-mode fields through reconstructed planes,
        but its theta-mode datasets store real coefficients: ``m=0`` at index
        0 and, for ``m > 0``, cosine/sine coefficients at indices
        ``2*m - 1`` and ``2*m``. This method returns the equivalent complex
        amplitude ``cos + 1j * sin`` on the ``(r, z)`` grid.
        """
        grid = self._normalize_grid(grid)

        if not isinstance(mode, int) or isinstance(mode, bool) or mode < 0:
            raise ValueError(f'Value {mode=} is not allowed, use a non-negative integer mode')

        modes = self.available_cylindrical_modes(field)
        if mode not in modes:
            raise ValueError(f'Mode {mode} is not available. Available modes: {modes}')

        data, z, r = self._read_raw_cylindrical_mode_data(iteration, field, component, mode, only_positive_r)

        data = data * self._get_field_units(field)

        if grid:
            z = (z * self.ureg.m).to('um')
            r = (r * self.ureg.m).to('um')
            if grid == 'axes':
                return z, r, data
            else:
                rr, zz = _np.meshgrid(r, z, indexing='ij')
                return zz, rr, data
        else:
            return data

    def calculate_mode_power_density(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        density: typing.Literal['radial', 'angular_average'] = 'angular_average',
        grid: GridOption = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the angular integral of the longitudinal Poynting flux.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Azimuthal mode. ``'all'`` sums the independent contributions of
            all available modes.
        density : {'radial', 'angular_average'}, optional
            ``'radial'`` returns ``r * integral(S_z dtheta)`` in ``W/m``.
            ``'angular_average'`` returns ``integral(S_z dtheta) / (2*pi)``
            in ``W/m^2``.

            Defaults to ``'angular_average'``.
        grid : bool | {'mesh', 'axes'}, optional
            When ``True`` or ``'mesh'``, return ``(z, r, density)`` coordinate
            grids. When ``'axes'``, return 1D ``z`` and ``r`` axes.
        only_positive_r : bool, optional
            When ``True``, keep only the non-negative radial half of the
            theta-mode plane. By default, return the full signed radial axis.

        Returns
        -------
        pint.Quantity | tuple
            Power density array on the ``(r, z)`` grid.
        """
        grid = self._normalize_grid(grid)

        if density not in ('radial', 'angular_average'):
            raise ValueError(f'Unknown {density=}; use "radial" or "angular_average"')

        if mode == 'all':
            modes = sorted(set(self.available_cylindrical_modes('E')) & set(self.available_cylindrical_modes('B')))
            if len(modes) == 0:
                raise ValueError('No common modes available for E and B fields')
            power_density = self.calculate_mode_power_density(
                iteration, modes[0], density=density, grid=grid, only_positive_r=only_positive_r
            )
            if grid:
                zz, rr, power_density = power_density
            for mode in modes[1:]:
                power_density += self.calculate_mode_power_density(
                    iteration, mode, density=density, grid=False, only_positive_r=only_positive_r
                )

            return (zz, rr, power_density) if grid else power_density

        from ..units import conj, real

        mu0 = self.ureg('vacuum_permeability')

        force_grid = grid or density == 'radial'
        er_grid = 'axes' if force_grid else False

        er = self.read_cylindrical_mode(iteration, 'E', 'r', mode, grid=er_grid, only_positive_r=only_positive_r)
        if force_grid:
            z, r, er = er
        bt = self.read_cylindrical_mode(iteration, 'B', 't', mode, only_positive_r=only_positive_r)

        if mode == 0:
            mode_integral = er * bt
        else:
            mode_integral = er * conj(bt)
        del er, bt

        et = self.read_cylindrical_mode(iteration, 'E', 't', mode, only_positive_r=only_positive_r)
        br = self.read_cylindrical_mode(iteration, 'B', 'r', mode, only_positive_r=only_positive_r)
        if mode == 0:
            mode_integral -= et * br
            mode_integral = real(mode_integral) / mu0
        else:
            mode_integral -= et * conj(br)
            mode_integral = 0.5 * real(mode_integral) / mu0
        del et, br

        mode_integral = mode_integral.to('W/m^2')

        if density == 'angular_average':
            result = mode_integral
        else:
            result = 2 * _np.pi * (r[:, None] * mode_integral).to('W/m')

        if grid == 'mesh':
            rr, zz = _np.meshgrid(r, z, indexing='ij')
            return zz, rr, result
        elif grid == 'axes':
            return z, r, result
        else:
            return result

    def calculate_mode_energy_density(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        method: typing.Literal['field', 'flux'] = 'field',
        density: typing.Literal['radial', 'angular_average'] = 'angular_average',
        grid: GridOption = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the local EM energy density on the cylindrical ``(r, z)`` grid.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Azimuthal mode. ``'all'`` sums the independent contributions of
            all available modes.
        method : {'field', 'flux'}, optional
            ``'field'`` calculates the true EM energy density from
            ``eps0 * E^2 / 2 + B^2 / (2 * mu0)``. ``'flux'`` calculates the
            laser-like estimate ``S_z / c`` from the longitudinal Poynting
            flux.

            Defaults to ``'field'``.
        density : {'radial', 'angular_average'}, optional
            ``'radial'`` returns ``r * integral(u dtheta)`` in ``J/m^2``.
            ``'angular_average'`` returns ``integral(u dtheta) / (2*pi)`` in
            ``J/m^3``.

            Defaults to ``'angular_average'``.
        grid : bool | {'mesh', 'axes'}, optional
            When ``True`` or ``'mesh'``, return ``(z, r, density)`` coordinate
            grids. When ``'axes'``, return 1D ``z`` and ``r`` axes.
        only_positive_r : bool, optional
            When ``True``, keep only the non-negative radial half of the
            theta-mode plane. By default, return the full signed radial axis.

        Returns
        -------
        pint.Quantity | tuple
            Energy density array on the ``(r, z)`` grid.
        """
        grid = self._normalize_grid(grid)

        if method not in ('field', 'flux'):
            raise ValueError(f'Unknown {method=}; use "field" or "flux"')

        if density not in ('radial', 'angular_average'):
            raise ValueError(f'Unknown {density=}; use "radial" or "angular_average"')

        if method == 'flux':
            z, r, power_density = self.calculate_mode_power_density(
                iteration, mode, density=density, grid='axes', only_positive_r=only_positive_r
            )
            units = 'J/m^3' if density == 'angular_average' else 'J/m^2'
            energy_density = (power_density / self.c).to(units)
            if grid == 'mesh':
                rr, zz = _np.meshgrid(r, z, indexing='ij')
                return zz, rr, energy_density
            elif grid == 'axes':
                return z, r, energy_density
            else:
                return energy_density

        if mode == 'all':
            modes = sorted(set(self.available_cylindrical_modes('E')) & set(self.available_cylindrical_modes('B')))
            if len(modes) == 0:
                raise ValueError('No common modes available for E and B fields')
            energy_density = self.calculate_mode_energy_density(
                iteration,
                modes[0],
                method=method,
                density=density,
                grid=grid,
                only_positive_r=only_positive_r,
            )
            if grid:
                zz, rr, energy_density = energy_density
            for mode in modes[1:]:
                energy_density += self.calculate_mode_energy_density(
                    iteration, mode, method=method, density=density, grid=False, only_positive_r=only_positive_r
                )

            return (zz, rr, energy_density) if grid else energy_density

        force_grid = grid or density == 'radial'
        er_grid = 'axes' if force_grid else False

        er = self.read_cylindrical_mode(iteration, 'E', 'r', mode, grid=er_grid, only_positive_r=only_positive_r)
        if force_grid:
            z, r, er = er
        et = self.read_cylindrical_mode(iteration, 'E', 't', mode, only_positive_r=only_positive_r)
        ez = self.read_cylindrical_mode(iteration, 'E', 'z', mode, only_positive_r=only_positive_r)
        br = self.read_cylindrical_mode(iteration, 'B', 'r', mode, only_positive_r=only_positive_r)
        bt = self.read_cylindrical_mode(iteration, 'B', 't', mode, only_positive_r=only_positive_r)
        bz = self.read_cylindrical_mode(iteration, 'B', 'z', mode, only_positive_r=only_positive_r)

        angular_average = mode_energy_density(mode, er, et, ez, br, bt, bz)

        if density == 'angular_average':
            result = angular_average
        else:
            result = 2 * _np.pi * (r[:, None] * angular_average).to('J/m^2')

        if grid == 'mesh':
            rr, zz = _np.meshgrid(r, z, indexing='ij')
            return zz, rr, result
        elif grid == 'axes':
            return z, r, result
        else:
            return result

    def calculate_mode_spectral_energy_density(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        fields: typing.Sequence[str] | typing.Literal['all'] = 'all',
        padding_factor: float = 1.0,
        density: typing.Literal['radial', 'angular_average', 'radial_integral'] = 'angular_average',
        grid: GridOption = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the mixed axial-wavenumber/radial spectral EM energy density.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Complete stored angular mode. ``'all'`` sums the independent
            contributions of all modes available for the selected records.
            Defaults to ``'all'``.
        fields : sequence of str | {'all'}, optional
            Components whose energies are included, selected from ``'Er'``,
            ``'Et'``, ``'Ez'``, ``'Br'``, ``'Bt'`` and ``'Bz'``. For example,
            ``['Er', 'Et', 'Br', 'Bt']`` gives transverse energy.
            Defaults to ``'all'``, including all six components.
        padding_factor : float, optional
            Zero-pad the axial FFT to ``round(padding_factor * Nz)`` samples.
            Must be finite and at least 1. Defaults to 1.0, without padding.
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
            If a selection is invalid, fields are empty or duplicated,
            padding is invalid, no common modes are available, or the axial
            grid has fewer than two samples or is not uniform and increasing.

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
        grid = self._normalize_grid(grid)
        if density not in ('radial', 'angular_average', 'radial_integral'):
            raise ValueError(f'Unknown {density=}; use "radial", "angular_average" or "radial_integral"')
        all_fields = ('Er', 'Et', 'Ez', 'Br', 'Bt', 'Bz')
        if isinstance(fields, str) and fields == 'all':
            fields = all_fields
        elif (
            isinstance(fields, str)
            or not isinstance(fields, typing.Sequence)
            or not fields
            or any(not isinstance(field, str) or field not in all_fields for field in fields)
        ):
            raise ValueError(f'Unknown {fields=}; use "all" or a nonempty list of {all_fields}')
        if len(set(fields)) != len(fields):
            raise ValueError(f'Duplicate entries in {fields=}')

        kz, r, spectra = self._calculate_mode_spectra(
            iteration, mode, 'energy', fields=fields, padding_factor=padding_factor
        )
        return self._format_mode_spectra(kz, r, spectra, density, grid, only_positive_r)

    def calculate_mode_spectral_power_density(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        padding_factor: float = 1.0,
        density: typing.Literal['radial', 'angular_average', 'radial_integral'] = 'angular_average',
        grid: GridOption = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the axial Poynting co-spectrum on the ``(r, kz)`` grid.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Complete stored angular mode. ``'all'`` sums all modes common
            to the electric and magnetic records. Defaults to ``'all'``.
        padding_factor : float, optional
            Zero-pad the axial FFT to ``round(padding_factor * Nz)`` samples.
            Must be finite and at least 1. Defaults to 1.0, without padding.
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

        Notes
        -----
        Form ``Re(Er*conj(Bt) - Et*conj(Br))/mu0`` from axial field FFTs.
        Its sign measures axial flow.

        Mode selection, folding onto ``kz >= 0``, radial mirroring, and grid
        returns follow :meth:`calculate_mode_spectral_energy_density`.
        ``density='angular_average'`` returns W; ``'radial'`` includes
        ``2*pi*abs(r)`` and returns W*m. Integrating over kz recovers the
        z-integrated real-space Poynting density.
        The radial integral also integrates over the transverse plane.
        Integrating it over kz gives ``integral(P(z) dz)`` in ``W*m``.
        """
        grid = self._normalize_grid(grid)
        if density not in ('radial', 'angular_average', 'radial_integral'):
            raise ValueError(f'Unknown {density=}; use "radial", "angular_average" or "radial_integral"')
        kz, r, spectra = self._calculate_mode_spectra(iteration, mode, 'power', padding_factor=padding_factor)
        return self._format_mode_spectra(kz, r, spectra, density, grid, only_positive_r)

    def calculate_mode_directional_spectral_energy_density(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        layout: typing.Literal['signed', 'separate'] = 'signed',
        padding_factor: float = 1.0,
        density: typing.Literal['radial', 'angular_average', 'radial_integral'] = 'angular_average',
        grid: GridOption = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the nonnegative axial energy split ``u+`` and ``u-``.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Complete stored angular mode. ``'all'`` sums all modes common
            to the electric and magnetic records. Defaults to ``'all'``.
        layout : {'signed', 'separate'}, optional
            ``'signed'`` places ``u+`` at positive kz and ``u-`` at negative
            kz, with their sum at zero. ``'separate'`` returns both arrays
            on a shared nonnegative kz axis. Defaults to ``'signed'``.
        padding_factor : float, optional
            Zero-pad the axial FFT to ``round(padding_factor * Nz)`` samples.
            Must be finite and at least 1. Defaults to 1.0, without padding.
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
        :meth:`calculate_mode_spectral_energy_density`.
        """
        grid = self._normalize_grid(grid)
        if density not in ('radial', 'angular_average', 'radial_integral'):
            raise ValueError(f'Unknown {density=}; use "radial", "angular_average" or "radial_integral"')
        if layout not in ('signed', 'separate'):
            raise ValueError(f'Unknown {layout=}; use "signed" or "separate"')
        kz, r, spectra = self._calculate_mode_spectra(iteration, mode, 'directional', padding_factor=padding_factor)
        if layout == 'signed':
            plus, minus = spectra
            zero = plus[:, :1] + minus[:, :1]
            spectra = (_np.concatenate((minus[:, :0:-1], zero, plus[:, 1:]), axis=-1),)
            kz = _np.concatenate((-kz[:0:-1], kz))
        return self._format_mode_spectra(kz, r, spectra, density, grid, only_positive_r)

    def _calculate_mode_spectra(
        self, iteration, mode, quantity, *, fields=('Er', 'Et', 'Br', 'Bt'), padding_factor=1.0
    ):
        """Calculate folded spectra on positive r before output formatting."""
        from ..spectral import fft
        from ..units import conj, real

        if not _np.isfinite(padding_factor) or padding_factor < 1:
            raise ValueError('padding_factor must be finite and greater than or equal to 1')
        records = sorted({field[0] for field in fields})
        if mode == 'all':
            modes = sorted(set.intersection(*(set(self.available_cylindrical_modes(f)) for f in records)))
            if not modes:
                raise ValueError(f'No common modes available for fields {records}')
            kz, r, spectra = self._calculate_mode_spectra(
                iteration, modes[0], quantity, fields=fields, padding_factor=padding_factor
            )
            for current_mode in modes[1:]:
                _, _, contribution = self._calculate_mode_spectra(
                    iteration, current_mode, quantity, fields=fields, padding_factor=padding_factor
                )
                spectra = tuple(total + value for total, value in zip(spectra, contribution))
            return kz, r, spectra

        transformed = {}
        for record, component in fields:
            if not transformed:
                z, r, data = self.read_cylindrical_mode(
                    iteration, record, component, mode, grid='axes', only_positive_r=True
                )
                z = z.to('m')
                if len(z) < 2:
                    raise ValueError('Axial spectra require at least two z samples')
                dz = z[1] - z[0]
                if dz.magnitude <= 0 or not _np.allclose(_np.diff(z.magnitude), dz.magnitude, rtol=1e-7, atol=0):
                    raise ValueError('Axial spectra require a uniform, increasing z grid')
            else:
                data = self.read_cylindrical_mode(iteration, record, component, mode, only_positive_r=True)
            # All products use a common origin, whose phase cancels.
            kz, transformed[record, component] = fft(data, z - z[0], axis=-1, padding_factor=padding_factor)

        eps0 = self.ureg('vacuum_permittivity')
        mu0 = self.ureg('vacuum_permeability')
        if quantity == 'energy':
            energy = 0
            for (record, _), amplitude in transformed.items():
                factor = eps0 / 2 if record == 'E' else 1 / (2 * mu0)
                energy += factor * abs(amplitude) ** 2
            spectra = (energy.to('J/m'),)
        else:
            er, et = transformed['E', 'r'], transformed['E', 't']
            br, bt = transformed['B', 'r'], transformed['B', 't']
            if quantity == 'power':
                spectra = ((real(er * conj(bt) - et * conj(br)) / mu0).to('W'),)
            else:
                # Squared combinations avoid cancellation in a weak split.
                plus = eps0 / 4 * (abs(er + self.c * bt) ** 2 + abs(et - self.c * br) ** 2)
                minus = eps0 / 4 * (abs(er - self.c * bt) ** 2 + abs(et + self.c * br) ** 2)
                spectra = (plus.to('J/m'), minus.to('J/m'))

        # fft() returns shifted frequencies. Pair bins modulo nz, including
        # the even-length Nyquist bin stored at negative k by fftfreq().
        nz = len(kz)
        bins = _np.arange(nz // 2 + 1)
        positive = (bins + nz // 2) % nz
        negative = (-bins + nz // 2) % nz
        partner_weight = (positive != negative).astype(float)
        mode_weight = 1.0 if mode == 0 else 0.5
        spectra = tuple(
            mode_weight * (spectrum[:, positive] + partner_weight * spectrum[:, negative]) for spectrum in spectra
        )
        kz = abs(kz[positive]).to('1/m')
        return kz, r, spectra

    def _format_mode_spectra(self, kz, r, spectra, density, grid, only_positive_r):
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

    def calculate_mode_radial_energy_profile(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        method: typing.Literal['field', 'flux'] = 'field',
        density: typing.Literal['radial', 'angular_average'] = 'angular_average',
        grid: GridOption = False,
        only_positive_r: bool = False,
    ):
        """
        Calculate the radial EM energy profile integrated over ``z``.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Azimuthal mode. ``'all'`` sums the independent contributions of
            all available modes.
        method : {'field', 'flux'}, optional
            ``'field'`` integrates the true EM energy density. ``'flux'`` uses
            the laser-like Poynting estimate ``S_z / c``.

            Defaults to ``'field'``.
        density : {'radial', 'angular_average'}, optional
            ``'radial'`` returns ``integral(r * integral(u dtheta) dz)`` in
            ``J/m``. ``'angular_average'`` returns
            ``integral(integral(u dtheta) / (2*pi) dz)`` in ``J/m^2``.

            Defaults to ``'angular_average'``.
        grid : bool | {'mesh', 'axes'}, optional
            When ``True``, ``'mesh'`` or ``'axes'``, return ``(r, profile)``.
        only_positive_r : bool, optional
            When ``True``, keep only the non-negative radial half of the
            theta-mode plane. By default, return the full signed radial axis.

        Returns
        -------
        pint.Quantity | tuple
            Energy profile on the radial grid.
        """
        grid = self._normalize_grid(grid)

        z, r, energy_density = self.calculate_mode_energy_density(
            iteration, mode, method=method, density=density, grid='axes', only_positive_r=only_positive_r
        )

        units = 'J/m^2' if density == 'angular_average' else 'J/m'
        energy_profile = _np.trapezoid(energy_density, z, axis=1).to(units)

        if grid:
            return r, energy_profile
        else:
            return energy_profile

    def calculate_mode_power(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        grid: GridOption = False,
    ):
        """
        Calculate the total laser power in a cylindrical mode.

        This integrates the positive-r radial power density over radius.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Azimuthal mode. ``'all'`` sums the independent contributions of
            all available modes.
        grid : bool | {'mesh', 'axes'}, optional
            When ``True``, ``'mesh'`` or ``'axes'``, return ``(z, power)``.

        Returns
        -------
        pint.Quantity | tuple
            Power profile in ``W`` on the longitudinal grid.
        """
        grid = self._normalize_grid(grid)

        z, r, power_density = self.calculate_mode_power_density(
            iteration, mode, density='radial', grid='axes', only_positive_r=True
        )
        power = _np.trapezoid(power_density, r, axis=0).to('W')

        if grid:
            return z, power
        else:
            return power

    def calculate_mode_energy(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        method: typing.Literal['field', 'flux'] = 'field',
    ):
        """
        Calculate the total laser energy in a cylindrical mode.

        This integrates the positive-r radial energy density over radius.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Azimuthal mode. ``'all'`` sums the independent contributions of
            all available modes.
        method : {'field', 'flux'}, optional
            ``'field'`` integrates the true EM energy density. ``'flux'`` uses
            the laser-like Poynting estimate ``S_z / c``.

            Defaults to ``'field'``.

        Returns
        -------
        pint.Quantity
            Total energy in ``J``.
        """
        r, energy_profile = self.calculate_mode_radial_energy_profile(
            iteration, mode, method=method, density='radial', grid='axes', only_positive_r=True
        )
        return _np.trapezoid(energy_profile, r).to('J')

    def calculate_mode_energy_and_power(
        self,
        iteration: int,
        mode: int | typing.Literal['all'] = 'all',
        *,
        energy_method: typing.Literal['field', 'flux'] = 'field',
        grid: GridOption = False,
    ):
        """
        Calculate total EM energy and longitudinal power from one set of field reads.

        Unlike separate calls to :meth:`calculate_mode_energy` and
        :meth:`calculate_mode_power`, this method reads the shared transverse
        field components only once.

        Parameters
        ----------
        iteration : int
            Iteration number to read.
        mode : int | {'all'}, optional
            Azimuthal mode. ``'all'`` sums the independent contributions of
            all available modes.
        energy_method : {'field', 'flux'}, optional
            ``'field'`` calculates the true EM energy from the field energy
            density. ``'flux'`` calculates the laser-like estimate from the
            longitudinal Poynting flux.

            Defaults to ``'field'``.
        grid : bool | {'mesh', 'axes'}, optional
            When ``True``, ``'mesh'`` or ``'axes'``, return
            ``(z, energy, power)``.

        Returns
        -------
        tuple
            ``(energy, power)`` by default, where energy is a scalar in ``J``
            and power is a longitudinal profile in ``W``. With ``grid=True``,
            return ``(z, energy, power)``.
        """
        grid = self._normalize_grid(grid)

        if energy_method not in ('field', 'flux'):
            raise ValueError(f'Unknown {energy_method=}; use "field" or "flux"')

        if mode == 'all':
            modes = sorted(set(self.available_cylindrical_modes('E')) & set(self.available_cylindrical_modes('B')))
            if len(modes) == 0:
                raise ValueError('No common modes available for E and B fields')

            z, energy, power = self.calculate_mode_energy_and_power(
                iteration, modes[0], energy_method=energy_method, grid='axes'
            )
            for current_mode in modes[1:]:
                mode_energy, mode_power = self.calculate_mode_energy_and_power(
                    iteration, current_mode, energy_method=energy_method
                )
                energy += mode_energy
                power += mode_power

            return (z, energy, power) if grid else (energy, power)

        z, r, er = self.read_cylindrical_mode(iteration, 'E', 'r', mode, grid='axes', only_positive_r=True)
        et = self.read_cylindrical_mode(iteration, 'E', 't', mode, only_positive_r=True)
        br = self.read_cylindrical_mode(iteration, 'B', 'r', mode, only_positive_r=True)
        bt = self.read_cylindrical_mode(iteration, 'B', 't', mode, only_positive_r=True)

        power_density = mode_poynting_vector(mode, er, et, br, bt)
        if energy_method == 'field':
            ez = self.read_cylindrical_mode(iteration, 'E', 'z', mode, only_positive_r=True)
            bz = self.read_cylindrical_mode(iteration, 'B', 'z', mode, only_positive_r=True)
            energy_density = mode_energy_density(mode, er, et, ez, br, bt, bz)
        else:
            energy_density = (power_density / self.c).to('J/m^3')

        r = r.to('m')
        z = z.to('m')
        radial_energy_density = (2 * _np.pi * r[:, None] * energy_density).to('J/m^2')
        radial_power_density = (2 * _np.pi * r[:, None] * power_density).to('W/m')
        radial_energy_profile = _np.trapezoid(radial_energy_density, z, axis=1)
        energy = _np.trapezoid(radial_energy_profile, r).to('J')
        power = _np.trapezoid(radial_power_density, r, axis=0).to('W')

        return (z.copy(), energy, power) if grid else (energy, power)

    def available_cylindrical_modes(self, field: str) -> list[int]:
        if field not in self.simulation.avail_fields:
            raise ValueError(f'Field {field} is not available')
        metadata = self.simulation.fields_metadata[field]
        if metadata['geometry'] != 'thetaMode':
            raise ValueError(f'Field {field} has geometry {metadata["geometry"]}, not thetaMode')
        return [int(m) for m in metadata['avail_circ_modes'] if m != 'all']

    def _read_raw_cylindrical_mode_data(
        self,
        iteration: int,
        field: str,
        component: str | None,
        mode: int,
        only_positive_r: bool,
    ) -> 'tuple[_np.ndarray, _np.ndarray, _np.ndarray]':
        self.simulation._find_output(None, iteration)
        iteration = self.simulation.iterations[self.simulation._current_i]

        if mode == 0:
            data, info = self.simulation.data_reader.read_field_circ(iteration, field, component, None, None, mode, 0.0)
            data = data.astype(complex)
        else:
            data_cos, info = self.simulation.data_reader.read_field_circ(
                iteration, field, component, None, None, mode, 0.0
            )
            data_sin, _ = self.simulation.data_reader.read_field_circ(
                iteration, field, component, None, None, mode, _np.pi / (2 * mode)
            )
            data = data_cos + 1j * data_sin

        data, r = self._normalize_theta_mode_data(data, info, only_positive_r)
        return data, info.z, r

    def _normalize_theta_mode_data(self, data, info, only_positive_r):
        r_axis = next(axis for axis, label in info.axes.items() if label == 'r')
        if r_axis == 1:
            data = data.T

        if not only_positive_r:
            return data, info.r

        index = len(info.r) // 2
        return data[index:, :], info.r[index:]

    def read_particles(
        self,
        iteration,
        species,
        *,
        parameters=['x', 'y', 'z', 'ux', 'uy', 'uz', 'w'],
        select=None,
        initialize_energy=True,
        sort_by=None,
        max_particle_number=None,
    ):
        from ..bunch import gamma, gamma_to_energy, limit_particle_number

        specie_data_arr = []

        if isinstance(species, str):
            species = [species]

        for i, s in enumerate(species):
            specie_data_list = self.simulation.get_particle(parameters, species=s, iteration=iteration, select=select)
            specie_data = _pd.DataFrame.from_dict(dict(zip(parameters, specie_data_list)))
            specie_data['species_id'] = i
            specie_data_arr.append(specie_data)

        if len(specie_data_arr) > 0:
            data = _pd.concat(specie_data_arr)
        else:
            dataframe_columns = parameters + ['species_id']
            data = _pd.DataFrame(columns=dataframe_columns)

        if initialize_energy:
            data['gamma'] = gamma(data['ux'], data['uy'], data['uz'])
            data['energy'] = gamma_to_energy(data['gamma']).m_as('MeV')

        if max_particle_number is not None:
            data = limit_particle_number(data, max_particle_number)

        if sort_by is not None:
            data.sort_values(sort_by, inplace=True)

        return data

    def iterations(self):
        return self.simulation.iterations

    def times(self, units='s'):
        return (self.simulation.t * self.ureg.second).to(units)

    def species(self):
        species = self.simulation.avail_species
        return species if species is not None else []

    def density_species(self, prefix='rho_'):
        return [field[len(prefix) :] for field in self.simulation.avail_fields if field.startswith(prefix)]

    def get_laser_frequency(self, iteration, polarization='x', method='max'):
        """
        Calculates laser frequency for a specific iteration.
        Uses openpmd_reader LPA diagnostics.
        """
        return self.simulation.get_main_frequency(iteration=iteration, pol=polarization, method=method) / self.ureg.s

    def get_laser_wavelength(self, iteration, polarization='x', method='max'):
        """
        Calculates laser wavelength for a specific iteration.
        Uses openpmd_reader LPA diagnostics.
        """
        return (2 * _np.pi * self.c / self.get_laser_frequency(iteration, polarization, method)).to('um')
