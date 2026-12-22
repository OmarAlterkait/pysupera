"""Format 4 inputs (edep-sim step + mctruth, JAXTPC hits, step_deposit and
corr) read through the adapter, and the label layout."""
import os
import types

import h5py
import numpy as np
import pytest

from pysupera.io_v3 import COLUMNS, INTER_COLUMNS, LabelWriter, _DTYPE, _INTER_STR, _width
from pysupera.readers.format4 import (HitsFile, TruthFile, corr_path, is_format4,
                                      volume_groups)

# one event, 8 Geant4 steps of tracks 0, 0, 0, 1, 1, 2, 2, 2
TRACK = np.array([0, 0, 0, 1, 1, 2, 2, 2], 'i4')
POS = np.arange(24, dtype='f4').reshape(8, 3)[::-1].copy()        # reversed in space
STEP_ROW = np.array([7, 6, 5, 4, 3, 2, 1, 0], 'i4')               # Geant4 row -> step row


def _schema(f, role, version=4):
    f.create_group('schema').attrs.update(role=role, format_version=version)


def _truth(d, version=4):
    t, s = str(d / 'mc.h5'), str(d / 'step.h5')
    with h5py.File(t, 'w') as f:
        _schema(f, 'mctruth', version)
        f['event/geant4'] = np.zeros(1)
        e = f.create_group('entry_000000')
        e['particle'] = np.zeros(3, dtype=[('pdg', 'i4'), ('ancestor_track_id', 'i4')])
        e['steps/track_id'] = TRACK
        e['steps/p'] = np.arange(8, dtype='f4')
        e['steps/step_row'] = STEP_ROW
    with h5py.File(s, 'w') as f:
        _schema(f, 'step', version)
        f['event/geant4'] = np.zeros(1)
        e = f.create_group('entry_000000')
        o = np.argsort(STEP_ROW)                     # file row -> Geant4 row
        e['positions'] = POS[o]
        for c in ('t', 'theta', 'phi', 'de', 'dx'):
            e[c] = np.arange(8, dtype='f4')[o]
    return t, s


def test_truth_steps_in_geant4_order(tmp_path):
    tf = TruthFile(*_truth(tmp_path))
    st = tf.step_columns(0)
    assert st['track_id'].tolist() == TRACK.tolist()
    assert np.array_equal(np.c_[st['x'], st['y'], st['z']], POS)
    assert st['p'].tolist() == list(range(8)) and st['de'].tolist() == list(range(8))
    assert tf.geant4_rows(0)[STEP_ROW].tolist() == list(range(8))
    tf.close()


def test_format_3_is_refused(tmp_path):
    with pytest.raises(ValueError, match='format_version 3.*migrate_f3'):
        TruthFile(*_truth(tmp_path, version=3))
    p = str(tmp_path / 'h.h5')
    with h5py.File(p, 'w') as f:
        f.create_group('config').attrs['format_version'] = 3
    with h5py.File(p) as f, pytest.raises(ValueError, match='format_version 3'):
        is_format4(f)
    with h5py.File(p, 'a') as f:
        f['config'].attrs['format_version'] = 4
    with h5py.File(p) as f:
        assert is_format4(f)


def test_volume_groups(tmp_path):
    with h5py.File(str(tmp_path / 'd.h5'), 'w') as f:
        g = f.create_group('entry_000000/volume_0')
        g['step_index'] = np.array([2, 1, 4, 2], 'u4')     # rows 2, 3, 7, 9
        g['group'] = np.array([3, 1, 2, 1], 'u2')
        rows, gid = volume_groups(g)
        assert rows.tolist() == [2, 3, 7, 9] and gid.tolist() == [3, 1, 2, 1]
        del g['group']
        g['group'] = np.array([1, 2], 'u2')
        with pytest.raises(ValueError):
            volume_groups(g)


def test_corr_path():
    assert corr_path('/a/t/step_deposit/sim_wire_step_deposit_jaxtpc_wire_x.h5') == \
        '/a/t/corr/sim_wire_corr_jaxtpc_wire_x.h5'
    with pytest.raises(ValueError):
        corr_path('/a/t/hits/sim_wire_hits_x.h5')


def test_label_layout(tmp_path):
    n = 3
    cols = {c: (np.arange(n * _width(c), dtype=float).reshape(n, _width(c)) if _width(c) > 1
                else np.arange(n).astype(_DTYPE[c])) for c in COLUMNS}
    inter = {c: ([b''] if c in _INTER_STR else np.zeros((1, 3)) if _width(c) > 1 else np.zeros(1))
             for c in INTER_COLUMNS}
    p = str(tmp_path / 'l.h5')
    with LabelWriter(p) as w:
        w.append_event(types.SimpleNamespace(columns=cols, interactions=inter, rows=range(n)))
        w.set_event_ids({'event_id': 1009, 'job_id': 1, 'job_event': 9})
        w.append_hit_labels([])
        # two volumes with 2 and 3 groups, each with its unused slot 0
        w.append_group_owners(np.array([-1, 5, 6, -1, 7, -1, 8]), np.array([0, 1, 0, 0, 0, 0, 1]), [0, 3])
    with h5py.File(p) as f:
        e = f['entry_000000']
        assert int(f['n_events'][()]) == 1 and 'points' not in f and 'hit_labels' not in f
        assert not any('pc_' in c for c in e['particles'])
        assert e['particles/start_pos'].dtype == np.float32
        assert e['volume_0/fragment_id'][()].tolist() == [5, 6]
        assert e['volume_1/fragment_id'][()].tolist() == [7, -1, 8]
        assert e['volume_1/is_le'][()].tolist() == [False, False, True]
        assert e['interactions/reaction'].dtype.kind == 'O' and e['interactions/reaction'][0] == b''
        assert 'track_id' in e['particles'] and 'parent_track_id' in e['particles']
        assert 'geant4_trackid' not in e['particles']
        assert dict(e.attrs) == {'event_id': 1009, 'job_id': 1, 'job_event': 9}


def test_two_hits_files_open_at_once():
    # a run over several inputs keeps every reader open
    import pysupera.readers.format4 as F
    a, b = (F.HitsFile.__new__(F.HitsFile) for _ in range(2))
    for h in (a, b):
        h._now = h._mem = None
        h._hits = h._pre = h._corr = {'entry_000000': types.SimpleNamespace(attrs={})}
        h._hits = dict(h._hits, config=types.SimpleNamespace(attrs={'readout_type': 'wire'}))
        h.volumes = lambda key: []
        h.event_of = {'entry_000000': 0}
        h._truth = types.SimpleNamespace(step_columns=lambda i: {'track_id': np.zeros(0, 'i4')})
    for h in (a, b, a):
        assert 'entry_000000' in h._materialise('entry_000000').name
    a._mem.close()
    b._mem.close()


def test_label_entries_keep_the_input_numbering(tmp_path):
    """An input event left out leaves a gap, as in the JAXTPC files."""
    cols = {c: (np.zeros((1, _width(c))) if _width(c) > 1 else np.zeros(1).astype(_DTYPE[c]))
            for c in COLUMNS}
    inter = {c: ([b''] if c in _INTER_STR else
                 np.zeros((1, _width(c))) if _width(c) > 1 else np.zeros(1))
             for c in INTER_COLUMNS}
    p = str(tmp_path / 'l.h5')
    with LabelWriter(p) as w:
        for entry in (0, 2):
            w.append_event(types.SimpleNamespace(columns=cols, interactions=inter, rows=range(1)),
                           entry=entry)
    with h5py.File(p) as f:
        assert int(f['n_events'][()]) == 2
        assert sorted(k for k in f if k.startswith('entry_')) == ['entry_000000', 'entry_000002']


def test_materialise_maps_plane_local_hits(tmp_path):
    """step_deposit rows in step-file order with explicit groups, hits per
    plane, corr: the reader gets Geant4-ordered rows, groups and volume ids."""
    tf = TruthFile(*_truth(tmp_path))
    os.makedirs(tmp_path / 'step_deposit')
    os.makedirs(tmp_path / 'corr')
    sd = str(tmp_path / 'step_deposit' / 'x_step_deposit_t.h5')
    hp = str(tmp_path / 'hits.h5')
    # steps 0-2 (track 0) and 5-7 (track 2) in volume 0, groups by first file row
    g4 = np.array([0, 1, 2, 5, 6, 7])
    frow = STEP_ROW[g4]                       # 7 6 5 2 1 0
    o = np.argsort(frow)                      # file order: g4 rows 7 6 5 2 1 0
    track_group = {0: 2, 2: 1}                # track 2 appears first in file order
    grp = np.array([track_group[TRACK[r]] for r in g4])[o]
    with h5py.File(sd, 'w') as f:
        f.create_group('config').attrs['format_version'] = 4
        e = f.create_group('entry_000000')
        e.attrs['n_volumes'] = 1
        v = e.create_group('volume_0')
        v['step_index'] = np.diff(frow[o], prepend=0).astype('u4')
        v['group'] = grp.astype('u2')
        v['charge'] = frow[o].astype('f4')                    # each row's own file row
        v['in_window'] = (frow[o] % 2).astype('u1')
        v['drift_shift'] = np.repeat(frow[o].astype('f4')[:, None], 3, 1)
        v.attrs['n_groups'] = 2
    with h5py.File(hp, 'w') as f:
        f.create_group('config').attrs.update(format_version=4, readout_type='wire')
        p = f.create_group('entry_000000/volume_0/U')
        p['group_sizes'] = np.array([3, 1], 'u2')               # plane groups 0, 1
    with h5py.File(corr_path(sd), 'w') as f:
        f['entry_000000/volume_0/U/group'] = np.array([1, 2], 'u2')
    hf = HitsFile(hp, sd, tf)
    hf.event_of = {'entry_000000': 0}
    (rows, g), = hf.volumes('entry_000000')
    assert rows.tolist() == g4.tolist()                      # Geant4 order
    assert g.tolist() == [2, 2, 2, 1, 1, 1]
    dep, = hf.deposit_fields('entry_000000')                 # aligned with volumes()
    assert dep['charge'].tolist() == frow.tolist()
    assert dep['in_window'].tolist() == (frow % 2).tolist()
    assert dep['drift_shift'].tolist() == np.repeat(frow[:, None], 3, 1).tolist()
    vg = hf['entry_000000']['volume_0']
    assert vg['group_to_track'][()].tolist() == [0, 2, 0]    # group 1: track 2, group 2: track 0
    assert vg['U']['group_ids'][()].tolist() == [1, 2]
    hf.close()

    # a file from before drift_shift: none, unless it had space charge
    with h5py.File(sd, 'a') as f:
        del f['entry_000000/volume_0/drift_shift']
    hf = HitsFile(hp, sd, tf)
    hf.event_of = {'entry_000000': 0}
    assert hf.deposit_fields('entry_000000')[0]['drift_shift'] is None
    hf.close()
    with h5py.File(hp, 'a') as f:
        f['config'].attrs['include_sce'] = True
    hf = HitsFile(hp, sd, tf)
    hf.event_of = {'entry_000000': 0}
    with pytest.raises(ValueError, match='drift_shift'):
        hf.deposit_fields('entry_000000')
    hf.close()
    tf.close()


def test_hits_subset_finds_planes_without_group_ids(tmp_path):
    """Format 4 hits number their groups by position: no group_ids."""
    from pysupera.hits_subset import extract
    src, dst = str(tmp_path / 'h.h5'), str(tmp_path / 's.h5')
    with h5py.File(src, 'w') as f:
        f.create_group('config').attrs.update(format_version=4, readout_type='pixel')
        p = f.create_group('entry_000000/volume_0/Pixel')
        p['group_sizes'] = np.array([2, 1], 'u2')
        for c, o in (('py', 10), ('pz', 20), ('time', 30)):
            p[f'group_center_{c}'] = np.array([o, o + 5], 'i2')
            p[f'offset_{c}'] = np.array([0, 1, 0], 'i1')
        p['charge'] = np.array([2, 4, 6], 'i2')
        p['charge'].attrs['scale_factor'] = 0.5
    extract(src, dst, n_events=1, verbose=False)
    with h5py.File(dst) as f:
        p = f['entry_000000/volume_0/Pixel']
        assert p['hit_py'][()].tolist() == [10, 11, 15]
        assert p['hit_tick'][()].tolist() == [30, 31, 35]
        assert p['hit_charge'][()].tolist() == [1, 2, 3]
