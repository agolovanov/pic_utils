"""Lightweight diagnostics for FBPIC simulations."""

import csv
import operator
import os
import socket
import warnings
from datetime import UTC, datetime
from pathlib import Path

import h5py
import numpy as np
from scipy.constants import c


class MemoryDiagnostic:
    """Write rank-local memory counters and macroparticle counts to CSV.

    Parameters
    ----------
    sim : fbpic.main.Simulation
        Simulation whose ``time``, ``comm.rank``, and ``ptcl`` are sampled.
    species : dict, optional
        Mapping of readable names to species objects. All species in
        ``sim.ptcl`` are counted; unnamed species use ``species_<index>``.
        Configure the diagnostic after adding the simulation's species.
    period : int, optional
        Iteration interval, including iteration zero. Default is 20.
    write_dir : str or pathlib.Path, optional
        Output directory. Initialization overwrites ``memory_rank<rank>.csv``.

    Notes
    -----
    Memory values are in bytes. RSS is the process's resident memory on Linux.
    GPU free/total memory describes the device available to the CUDA context;
    CuPy live/reserved memory covers the default CuPy memory pool.
    Values are sampled at the diagnostic hook and may miss allocation peaks.

    GPU counters are empty for CPU runs or failed GPU queries. Query failures
    issue one warning per diagnostic instance. Each CSV row is flushed on write.
    Simulation time is in seconds in the simulation frame.
    Rank, hostname, process ID, and GPU ID are stored as ``# key: value`` lines
    before the CSV header. With pandas, read the table using ``comment='#'``.
    """

    _GPU_COLUMNS = ('gpu_free_bytes', 'gpu_total_bytes', 'cupy_live_bytes', 'cupy_reserved_bytes')

    def __init__(self, sim, species=None, period=20, write_dir='memory'):
        if isinstance(period, bool):
            raise TypeError('period must be a positive integer')
        self.period = operator.index(period)
        if self.period <= 0:
            raise ValueError('period must be a positive integer')
        self.sim = sim
        self.rank = sim.comm.rank if sim.comm is not None else 0
        self.hostname = socket.gethostname()
        self.pid = os.getpid()
        self._page_size = os.sysconf('SC_PAGE_SIZE')

        names = {id(particles): name for name, particles in (species or {}).items()}
        self._species = []
        used_columns = set()
        for index, particles in enumerate(sim.ptcl):
            name = names.get(id(particles), f'species_{index}')
            column = f'particle_count_{name}'
            if column in used_columns:
                raise ValueError(f'Duplicate species column: {column}')
            used_columns.add(column)
            self._species.append((column, particles))

        self.gpu_id = ''
        self._gpu = None
        self._gpu_warning_issued = False
        if sim.use_cuda:
            try:
                import cupy
                from numba import cuda

                context = cuda.current_context()
                self.gpu_id = context.device.uuid
                self._gpu = (context, cupy.cuda.Device(context.device.id), cupy.get_default_memory_pool())
            except Exception as exc:  # noqa: BLE001 - optional monitoring must tolerate CUDA/import failures
                self._warn_gpu(exc)

        self.columns = [
            'iteration',
            'simulation_time_s',
            'timestamp_utc',
            'cpu_rss_bytes',
            *self._GPU_COLUMNS,
            'particle_count_total',
            *(column for column, _ in self._species),
        ]
        write_dir = Path(write_dir)
        write_dir.mkdir(parents=True, exist_ok=True)
        self.filename = write_dir / f'memory_rank{self.rank}.csv'
        with self.filename.open('w', newline='') as output:
            for key, value in (
                ('rank', self.rank),
                ('hostname', self.hostname),
                ('pid', self.pid),
                ('gpu_id', self.gpu_id),
            ):
                output.write(f'# {key}: {value}\n')
            csv.DictWriter(output, fieldnames=self.columns).writeheader()

    def _warn_gpu(self, exc):
        if not self._gpu_warning_issued:
            self._gpu_warning_issued = True
            warnings.warn(
                f'MemoryDiagnostic rank {self.rank}: GPU memory counters unavailable: {exc}',
                RuntimeWarning,
                stacklevel=2,
            )

    def _gpu_counters(self):
        if self._gpu is None:
            return {}
        context, device, pool = self._gpu
        try:
            free, total = context.get_memory_info()
            with device:
                live = pool.used_bytes()
                reserved = pool.total_bytes()
            return dict(zip(self._GPU_COLUMNS, (free, total, live, reserved)))
        except Exception as exc:  # noqa: BLE001 - GPU monitoring must not interrupt the simulation
            self._warn_gpu(exc)
            return {}

    def write(self, iteration):
        """Sample on the requested iterations and immediately write one row."""
        if iteration % self.period != 0:
            return

        with open('/proc/self/statm') as statm:
            rss = int(statm.read().split()[1]) * self._page_size
        row = {
            'iteration': iteration,
            'simulation_time_s': self.sim.time,
            'timestamp_utc': datetime.now(UTC).isoformat(),
            'cpu_rss_bytes': rss,
            **self._gpu_counters(),
            'particle_count_total': sum(particles.Ntot for particles in self.sim.ptcl),
            **{column: particles.Ntot for column, particles in self._species},
        }
        with self.filename.open('a', newline='') as output:
            csv.DictWriter(output, fieldnames=self.columns).writerow(row)


class BackTransformedOnAxisEzDiagnostic(object):
    """Write lab-frame on-axis Ez from a boosted-frame FBPIC simulation.

    The output is a single HDF5 file with ``Ez.shape == (Nt, Nz)``.  The
    diagnostic samples the same lab-frame slice trajectory as FBPIC's
    ``BackTransformedFieldDiagnostic``, but it stores only ``Ez`` at the first
    radial cell of the m=0 mode.
    """

    def __init__(
        self,
        zmin_lab,
        zmax_lab,
        v_lab,
        dt_snapshots_lab,
        Ntot_snapshots_lab,
        gamma_boost,
        fldobject,
        comm=None,
        write_dir='lab_diags_on_axis',
        period=100,
        filename='on_axis_Ez.h5',
    ):
        """Parameters
        ----------
        zmin_lab, zmax_lab : float
            Left and right edges of the lab-frame diagnostic window at t=0.

        v_lab : float
            Lab-frame velocity of the diagnostic window.

        dt_snapshots_lab : float
            Lab-frame time spacing between output rows.

        Ntot_snapshots_lab : int
            Number of lab-frame output rows.

        gamma_boost : float
            Lorentz factor of the boosted-frame simulation.

        fldobject : fbpic.fields.Fields
            The FBPIC field object, usually ``sim.fld``.

        comm : fbpic BoundaryCommunicator or None
            Usually ``sim.comm``.

        write_dir : str
            Directory in which the single HDF5 file is written.

        period : int
            Boosted-frame iteration interval for flushing buffered values.
            The diagnostic is still sampled every boosted-frame timestep.

        filename : str
            Name of the HDF5 file inside ``write_dir``.
        """
        self.fld = fldobject
        self.comm = comm
        self.rank = comm.rank if comm is not None else 0
        self.period = period

        self.gamma_boost = gamma_boost
        self.inv_gamma_boost = 1.0 / gamma_boost
        self.beta_boost = np.sqrt(1.0 - self.inv_gamma_boost**2)
        self.inv_beta_boost = 1.0 / self.beta_boost

        self.zmin_lab = zmin_lab
        self.zmax_lab = zmax_lab
        self.v_lab = v_lab
        self.dt_snapshots_lab = dt_snapshots_lab
        self.Nt = int(Ntot_snapshots_lab)

        self.dz_lab = c * self.fld.dt * self.inv_beta_boost * self.inv_gamma_boost
        self.Nz = int((zmax_lab - zmin_lab) / self.dz_lab) + 1
        self.inv_dz_lab = 1.0 / self.dz_lab

        self.write_dir = os.path.abspath(write_dir)
        self.filename = os.path.join(self.write_dir, filename)
        self.buffer = []

        if self.rank == 0:
            if not os.path.exists(self.write_dir):
                os.makedirs(self.write_dir)
            self._initialize_file()

    def _initialize_file(self):
        t = np.arange(self.Nt) * self.dt_snapshots_lab
        z = self.zmin_lab + self.v_lab * t[:, np.newaxis] + self.dz_lab * np.arange(self.Nz)[np.newaxis, :]

        with h5py.File(self.filename, 'w') as h5_file:
            dset = h5_file.create_dataset('Ez', shape=(self.Nt, self.Nz), dtype='f8', fillvalue=0.0)
            h5_file.create_dataset('t', data=t)
            h5_file.create_dataset('z', data=z)

            dset.attrs['units'] = 'V/m'
            h5_file['t'].attrs['units'] = 's'
            h5_file['z'].attrs['units'] = 'm'
            h5_file.attrs['description'] = 'Back-transformed lab-frame on-axis Ez'
            h5_file.attrs['zmin_lab'] = self.zmin_lab
            h5_file.attrs['zmax_lab'] = self.zmax_lab
            h5_file.attrs['v_lab'] = self.v_lab
            h5_file.attrs['dt_snapshots_lab'] = self.dt_snapshots_lab
            h5_file.attrs['gamma_boost'] = self.gamma_boost
            h5_file.attrs['dz_lab'] = self.dz_lab

    def write(self, iteration):
        """FBPIC diagnostic hook.

        FBPIC calls this every boosted-frame iteration.  Do not wrap this class
        in another period check, since each boosted-frame iteration can
        contribute a different lab-frame z slice.
        """
        records = self._local_records(iteration)

        if self.comm is not None and self.comm.size > 1:
            gathered_records = self.comm.mpi_comm.gather(records, root=0)
            if self.rank == 0:
                for proc_records in gathered_records:
                    self.buffer.extend(proc_records)
        elif self.rank == 0:
            self.buffer.extend(records)

        if self.rank == 0 and iteration % self.period == 0:
            self.flush()

    def _local_records(self, iteration):
        t_boost = iteration * self.fld.dt

        if self.comm is None:
            zmin_boost = self.fld.interp[0].zmin
            zmax_boost = self.fld.interp[0].zmax
            iz_offset = 0
        else:
            zmin_boost, zmax_boost = self.comm.get_zmin_zmax(
                local=True, with_damp=False, with_guard=False, rank=self.rank
            )
            iz_offset = self.comm.n_guard
            if self.comm.left_proc is None:
                iz_offset += self.comm.nz_damp + self.comm.n_inject

        dz_boost = self.fld.interp[0].dz
        Ez = self.fld.interp[0].Ez
        records = []

        for it_lab in range(self.Nt):
            t_lab = it_lab * self.dt_snapshots_lab
            zmin_snapshot = self.zmin_lab + self.v_lab * t_lab
            zmax_snapshot = self.zmax_lab + self.v_lab * t_lab

            z_boost = (t_lab * self.inv_gamma_boost - t_boost) * c * self.inv_beta_boost
            z_lab = (t_lab - t_boost * self.inv_gamma_boost) * c * self.inv_beta_boost

            if not (zmin_boost < z_boost < zmax_boost):
                continue
            if not (zmin_snapshot < z_lab < zmax_snapshot):
                continue

            iz_lab = int((z_lab - zmin_snapshot) * self.inv_dz_lab)
            if iz_lab < 0 or iz_lab >= self.Nz:
                continue

            z_gridunits = (z_boost - zmin_boost - 0.5 * dz_boost) / dz_boost
            iz_boost = int(z_gridunits)
            Sz = iz_boost + 1 - z_gridunits
            iz_boost += iz_offset

            ez_axis = Sz * Ez[iz_boost, 0] + (1.0 - Sz) * Ez[iz_boost + 1, 0]
            if hasattr(ez_axis, 'get'):
                ez_axis = ez_axis.get()

            records.append((it_lab, iz_lab, float(np.real(ez_axis))))

        return records

    def flush(self):
        """Write buffered samples to disk on rank 0."""
        if self.rank != 0 or len(self.buffer) == 0:
            return

        with h5py.File(self.filename, 'a') as h5_file:
            Ez = h5_file['Ez']
            for it_lab, iz_lab, ez_axis in self.buffer:
                Ez[it_lab, iz_lab] = ez_axis

        self.buffer = []

    def __del__(self):
        try:
            self.flush()
        except Exception:
            pass
