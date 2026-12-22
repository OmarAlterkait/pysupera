"""
Format 4 inputs (dprod format 4): edep-sim step and mctruth files, JAXTPC hits,
step_deposit and corr files.

Format 4 splits what :class:`~.format_jaxtpc.JaxtpcHDF5Reader` reads from the
EDepSim file and the JAXTPC step/hits files, and keeps every link between
particles, steps and hits out of the files a model reads:

  step          Geant4 steps (flat per event), shared by readouts; rows in
                position order, no track id or momentum
  mctruth       particles, primaries, vertices and per-step truth in Geant4
                order (track by track), with ``steps/track_id``, ``steps/p``
                and ``steps/step_row`` (the step-file row of each step)
  step_deposit  per volume the step-file rows inside it (ascending), their
                charge, photons and ``group`` (the simulation's groups,
                1..n_groups per volume)
  hits          per plane the cells of each group, groups numbered per plane
                (block j is the plane's group j)
  corr          per plane ``group``: the volume group of each hits block

The classes here present them the way the reader expects its files, one event
at a time: steps in Geant4 order, step_deposit rows in Geant4 order with their
groups, hits group ids per volume. The labelling code does not know the
difference. This module is the only place that knows the format.
"""

from __future__ import annotations

import os

import numpy as np

FORMAT_VERSION = 4          # JAXTPC config format_version and edep-sim schema format_version


def is_format4(hits_file):
    """Whether a JAXTPC hits file is format 4. Format 3 is refused (it is no
    longer read); older files (no format_version, or below 3) are not format 4
    and go to the seg/inst reader."""
    cfg = hits_file.get('config')
    if cfg is None or 'format_version' not in cfg.attrs:
        return False
    v = int(cfg.attrs['format_version'])
    if v < 3:
        return False
    if v != FORMAT_VERSION:
        raise ValueError(
            f"{hits_file.filename}: JAXTPC format_version {v}; pysupera reads format "
            f"{FORMAT_VERSION} (rewrite format-3 files with JAXTPC production/migrate_f3.py)")
    return True


def entry(i):
    return f'entry_{int(i):06d}'


def volume_groups(g):
    """(step-file rows, group id per row) of one step_deposit volume group."""
    rows = np.cumsum(g['step_index'][()].astype(np.int64))
    group = g['group'][()].astype(np.int32)
    if len(group) != len(rows):
        raise ValueError(f"{g.name}: {len(group)} groups for {len(rows)} rows")
    return rows, group


def corr_path(step_deposit_path):
    """The corr file of a JAXTPC task, beside its step_deposit file:
    ``<task>/step_deposit/X_step_deposit_Y.h5`` -> ``<task>/corr/X_corr_Y.h5``."""
    d, b = os.path.split(step_deposit_path)
    top, role = os.path.split(d)
    if role != 'step_deposit' or '_step_deposit_' not in b:
        raise ValueError(f"{step_deposit_path}: not a JAXTPC step_deposit file path, "
                         f"so its corr file cannot be found")
    return os.path.join(top, 'corr', b.replace('_step_deposit_', '_corr_', 1))


class _PerEvent:
    """Looks like a per-event vlen dataset."""

    def __init__(self, n, read):
        self._n, self._read = n, read

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        return self._read(int(i))


class TruthFile:
    """mctruth + step, read as an EDepSim file: steps in Geant4 order."""

    _STEP_DTYPE = [(c, 'f4') for c in ('x', 'y', 'z', 't', 'theta', 'phi', 'p',
                                       'de', 'dx')] + \
                  [(c, 'i4') for c in ('track_id', 'pdg', 'ancestor_track_id')]

    def __init__(self, truth_path, step_path):
        import h5py
        self._t = h5py.File(truth_path, 'r')
        self._s = h5py.File(step_path, 'r')
        self.filename = self._t.filename
        for f in (self._t, self._s):
            v = f['schema'].attrs.get('format_version') if 'schema' in f else None
            if v is None or int(v) != FORMAT_VERSION:
                raise ValueError(
                    f"{f.filename}: edep-sim format_version {v}; pysupera reads format "
                    f"{FORMAT_VERSION} (rewrite format-3 files with JAXTPC "
                    f"production/migrate_f3.py)")
        a, b = self._t['event/geant4'][()], self._s['event/geant4'][()]
        if not np.array_equal(a, b):
            raise ValueError(f"{truth_path} and {step_path} do not hold the same events")
        self._n = len(a)
        self._cache = (None, None)
        self._rows_cache = (None, None)

    def close(self):
        self._t.close()
        self._s.close()

    def _rows(self, i):
        """(step_row, geant4_row) of event *i*: the step-file row of each
        Geant4 step, and the Geant4 row of each step-file row."""
        if self._rows_cache[0] != i:
            step_row = self._t[entry(i)]['steps']['step_row'][()].astype(np.int64)
            g4 = np.empty_like(step_row)
            g4[step_row] = np.arange(len(step_row))
            self._rows_cache = (i, (step_row, g4))
        return self._rows_cache[1]

    def geant4_rows(self, i):
        """Per step-file row of event *i*, its row in Geant4 order (the order
        :meth:`step_columns` uses)."""
        return self._rows(i)[1]

    def step_columns(self, i):
        """Steps of event *i* as an EDepSim step table, in Geant4 order."""
        if self._cache[0] == i:
            return self._cache[1]
        g = self._s[entry(i)]
        out = np.zeros(int(g['t'].shape[0]), dtype=self._STEP_DTYPE)
        take = self._rows(i)[0]                    # step-file row of each Geant4 step
        if len(take) != len(out):
            raise ValueError(f"{entry(i)}: mctruth steps/step_row has {len(take)} "
                             f"rows, the step file {len(out)}")
        truth = self._t[entry(i)]['steps']
        pos = g['positions'][()][take]
        for k, c in enumerate('xyz'):
            out[c] = pos[:, k]
        for c in ('t', 'theta', 'phi', 'de', 'dx'):
            out[c] = g[c][()][take]
        for c in ('p', 'track_id'):
            out[c] = truth[c][()]
        part = self._t[entry(i)]['particle'][()]
        out['pdg'] = part['pdg'][out['track_id']]
        out['ancestor_track_id'] = part['ancestor_track_id'][out['track_id']]
        self._cache = (i, out)
        return out

    def __getitem__(self, key):
        table = key.split('/')[0]
        if table in ('particle', 'primary', 'vertex'):
            return _PerEvent(self._n, lambda i: self._t[entry(i)][table][()])
        if table == 'pstep':
            return _PerEvent(self._n, lambda i: self.step_columns(i))
        return self._t[key]

    def __contains__(self, key):
        return (key.split('/')[0] in ('particle', 'primary', 'vertex', 'pstep')
                or key in self._t)

    def get(self, key, default=None):
        return self[key] if key in self else default


class _Entry:
    """One event of the hits file: identity attributes, volumes made on demand."""

    def __init__(self, owner, key):
        self._owner, self._key = owner, key
        self.attrs = owner._hits[key].attrs
        self.name = f'/{key}'

    def _group(self):
        return self._owner._materialise(self._key)

    def keys(self):
        return self._group().keys()

    def __iter__(self):
        return iter(self._group())

    def __contains__(self, k):
        return k in self._group()

    def __getitem__(self, k):
        return self._group()[k]

    def get(self, k, default=None):
        return self._group().get(k, default)


class HitsFile:
    """hits + step_deposit + corr (+ step, for the tracks), read as a JAXTPC
    hits file.

    The event being read is laid out in an in-memory HDF5 file with the names
    the reader uses: steps in Geant4 order with their volume groups, and each
    hits block's volume group from corr; coordinates are copied unchanged.
    """

    _PIXEL = (('group_center_py', 'center_py'), ('group_center_pz', 'center_pz'),
              ('group_center_time', 'center_times'), ('offset_py', 'delta_py'),
              ('offset_pz', 'delta_pz'), ('offset_time', 'delta_times'))

    def __init__(self, hits_path, step_deposit_path, truth):
        import h5py
        if not step_deposit_path:
            raise ValueError(f"{hits_path} is format 4 and needs "
                             f"reader.jaxtpc_step_deposit_path")
        self._hits = h5py.File(hits_path, 'r')
        self._pre = h5py.File(step_deposit_path, 'r')
        self._corr = h5py.File(corr_path(step_deposit_path), 'r')
        self._truth = truth
        self.filename = self._hits.filename
        self._mem = None
        self._now = None
        #: entry -> event index in the mctruth/step files; set by the reader
        self.event_of = {}

    def close(self):
        self._hits.close()
        self._pre.close()
        self._corr.close()
        if self._mem is not None:
            self._mem.close()

    def keys(self):
        return self._hits.keys()

    def __contains__(self, k):
        return k in self._hits

    def __getitem__(self, k):
        return _Entry(self, k) if k.startswith('entry_') and '/' not in k else self._hits[k]

    def get(self, k, default=None):
        return self[k] if k in self else default

    def _volume_rows(self, key):
        """Per volume (rows of the event's steps in Geant4 order, ascending;
        group id of those rows; the step_deposit row of each)."""
        i = self.event_of[key]
        n_steps = len(self._truth.step_columns(i))
        g4 = self._truth.geant4_rows(i)
        e = self._pre[key]
        out = []
        for v in range(int(e.attrs['n_volumes'])):
            rows, g = volume_groups(e[f'volume_{v}'])
            if len(rows) and (rows.min() < 0 or rows.max() >= n_steps):
                raise ValueError(f"{key}/volume_{v}: step rows outside the step file")
            rows = g4[rows]
            o = np.argsort(rows, kind='stable')
            out.append((rows[o], g[o], o))
        return out

    def volumes(self, key):
        """Per volume (rows of the event's steps in Geant4 order, ascending;
        group id of those rows)."""
        return [(rows, g) for rows, g, _ in self._volume_rows(key)]

    def deposit_fields(self, key):
        """
        Per volume, ``{'charge', 'in_window', 'drift_shift'}`` of its step
        rows, aligned with :meth:`volumes`: the charge after recombination
        (electrons, before drift), the readout-window bits (bit p: the charge
        reaches plane p inside the window) and the drift shift (N, 3) mm,
        where the simulator's drift put the charge minus where the nominal
        drift would (space charge; 0 without it).  ``drift_shift`` is None in
        a file written before JAXTPC recorded it; with space charge
        (``include_sce``) such a file is refused, since nothing in it says
        where the charge went.
        """
        sce = bool(self._hits['config'].attrs.get('include_sce', False))
        e = self._pre[key]
        out = []
        for v, (_, _, o) in enumerate(self._volume_rows(key)):
            g = e[f'volume_{v}']
            shift = None
            if 'drift_shift' in g:
                shift = g['drift_shift'][()].astype(np.float32)
                if shift.shape != (len(o), 3):
                    raise ValueError(f"{g.name}: drift_shift {shift.shape} for {len(o)} rows")
                shift = shift[o]
            elif sce and len(o):
                raise ValueError(
                    f"{g.name}: simulated with space charge (include_sce) but "
                    f"has no drift_shift, so the label points cannot be put "
                    f"where their charge went")
            out.append({'charge': g['charge'][()].astype(np.float32)[o],
                        'in_window': g['in_window'][()].astype(np.uint8)[o],
                        'drift_shift': shift})
        return out

    def _materialise(self, key):
        import h5py
        if self._now == key:
            return self._mem[key]
        if self._mem is not None:
            self._mem.close()
        self._mem = h5py.File(f'format4-event-{id(self)}', 'w', driver='core', backing_store=False)
        src, pre, corr = self._hits[key], self._pre[key], self._corr[key]
        for a in ('job_id', 'job_event', 'source_index', 'source_event_idx'):
            for other, role in ((pre, 'step_deposit'), (corr, 'corr')):
                if a in src.attrs and src.attrs[a] != other.attrs.get(a):
                    raise ValueError(f"{key} is not the same event in the hits and "
                                     f"{role} files ({a})")
        pixel = self._hits['config'].attrs['readout_type'] in ('pixel', b'pixel')
        ev = self._mem.create_group(key)
        track = self._truth.step_columns(self.event_of[key])['track_id']
        for v, (rows, g) in enumerate(self.volumes(key)):
            name = f'volume_{v}'
            vg = ev.create_group(name)
            vg.attrs['n_actual'] = len(rows)
            # a group is one track.  Ids start at 1: row 0 is unused
            g2t = np.zeros(int(g.max()) + 1 if len(g) else 1, dtype=np.int32)
            g2t[g] = track[rows]
            vg['group_to_track'] = g2t
            vg['deposit_to_group'] = g
            if name not in src:
                continue
            for plane in src[name]:
                p = src[name][plane]
                q = vg.create_group(plane)
                q['group_sizes'] = p['group_sizes'][()]
                m = corr[name][plane]['group'][()].astype(np.int32)
                if len(m) != len(q['group_sizes']):
                    raise ValueError(f"{key}/{name}/{plane}: {len(m)} corr groups "
                                     f"for {len(q['group_sizes'])} hits groups")
                q['group_ids'] = m
                if pixel:
                    for new, old in self._PIXEL:
                        q[old] = p[new][()]
                    q['charge'] = (p['charge'][()] *
                                   float(p['charge'].attrs['scale_factor'])).astype(np.float32)
        self._now = key
        return ev
