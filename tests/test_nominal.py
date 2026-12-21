"""Nominal-frame endpoints (pysupera.nominal, format 4.3): the nominal frame
plus the drift shift JAXTPC applied to the charge of the step each point was
made from; a vertex takes the first step of a primary that starts at it."""
import types

import h5py
import numpy as np
import pytest
import yaml

from pysupera.nominal import (DriftGeometry, NominalGeometryError, STATUS_NONFINITE,
                              STATUS_NO_GEOMETRY, STATUS_NO_STEP, STATUS_OK, STATUS_OUTSIDE,
                              StepDrift, add_nominal_columns, drift_geometry_from_config,
                              nominal_position, vertex_steps)
from pysupera.readers.pixel_hits import resolve_volume_geometry

# the f3_10k detector: two volumes split at x = 0, anodes on the outer faces
RANGES = np.array([[[-2160., 0.], [-2160., 2160.], [-2160., 2160.]],
                   [[0., 2160.], [-2160., 2160.], [-2160., 2160.]]])
DDIR = np.array([-1, 1])
V_CM_US = 0.1599999964237213
V = V_CM_US * 10.0          # mm/us
PITCH = 4.32
DT_US = 0.5
REF_TICK = 405.0 / DT_US


def geom():
    return DriftGeometry(RANGES, DDIR, V)


def still():
    """One step per volume (row = volume), no drift shift (no space charge)."""
    return StepDrift([0, 1], np.zeros((2, 3)))


def own(pts):
    """Each point made from the :func:`still` step of the volume holding it."""
    a = np.asarray(pts, dtype=np.float64).reshape(-1, 4)
    v = geom().volume_of(np.nan_to_num(a[:, :3], nan=1e9))
    return np.where(np.isfinite(a).all(1), v, -1)


def test_formula_x_minus_dir_v_t():
    rng = np.random.default_rng(0)
    n = 2000
    xyz = rng.uniform(-2150, 2150, (n, 3))
    t_ns = rng.uniform(-5e5, 1.3e6, n)
    out, vol, st = nominal_position(np.c_[xyz, t_ns], geom(), still(), own(np.c_[xyz, t_ns]))
    assert (st == STATUS_OK).all()
    exp_vol = (xyz[:, 0] >= 0).astype(int)
    assert np.array_equal(vol, exp_vol)
    d = DDIR[exp_vol]
    exp = xyz.copy()
    exp[:, 0] -= d * V * 1e-3 * t_ns
    np.testing.assert_allclose(out, exp.astype(np.float32), rtol=0, atol=1e-3)
    assert out.dtype == np.float32 and vol.dtype == np.int8 and st.dtype == np.int8


def test_t_zero_is_identity_and_sign():
    out, _, _ = nominal_position([[-100., 1., 2., 0.], [100., 1., 2., 0.]], geom(), still(), [0, 1])
    np.testing.assert_array_equal(out, [[-100., 1., 2.], [100., 1., 2.]])
    # 1000 ns late: the readout puts the point 1.6 mm further from the anode,
    # i.e. toward the cathode at x = 0 in both volumes
    out, _, _ = nominal_position([[-100., 1., 2., 1000.], [100., 1., 2., 1000.]], geom(), still(), [0, 1])
    np.testing.assert_allclose(out[:, 0], [-100. + 1.6, 100. - 1.6], atol=1e-4)


@pytest.mark.parametrize("v", [0, 1])
def test_inverse_of_pixel_hits_to_xyz(v):
    """A point lands in JAXTPC's continuous (py, pz, tick); to_xyz of that
    readout position is the point's nominal position."""
    g = resolve_volume_geometry(RANGES[v], pitch_mm=PITCH, drift_direction=int(DDIR[v]),
                                drift_velocity_mm_us=V, time_step_us=DT_US,
                                reference_tick=REF_TICK, volume_id=v)
    rng = np.random.default_rng(v)
    n = 500
    x = rng.uniform(*RANGES[v, 0], n)
    y = rng.uniform(-2000, 2000, n)
    z = rng.uniform(-2000, 2000, n)
    t_us = rng.uniform(-300, 1300, n)
    # JAXTPC: drift time from the anode plus the deposit time plus the
    # pre-window, in ticks; pixel index from the lower edge, centre at +0.5
    x_anode = g.x_anode_mm
    drift_us = DDIR[v] * (x_anode - x) / V
    tick = REF_TICK + (drift_us + t_us) / DT_US
    py = (y - g.y_min_mm) / PITCH - 0.5
    pz = (z - g.z_min_mm) / PITCH - 0.5
    hx, hy, hz = g.to_xyz(py, pz, tick)
    out, vol, st = nominal_position(np.c_[x, y, z, t_us * 1e3], geom(), still(),
                                    np.full(n, v))
    assert (st == STATUS_OK).all() and (vol == v).all()
    np.testing.assert_allclose(out[:, 0], hx, rtol=0, atol=2e-3)
    np.testing.assert_allclose(out[:, 1], hy, rtol=0, atol=2e-3)
    np.testing.assert_allclose(out[:, 2], hz, rtol=0, atol=2e-3)


def test_outside_nan_and_boundaries():
    pts = np.array([[0., 0., 0., 10.],          # x = 0 belongs to volume 1 ([0, 2160))
                    [-2160., 0., 0., 0.],       # lower face is inside
                    [2160., 0., 0., 0.],        # upper face is not
                    [0., 2500., 0., 0.],        # outside in y
                    [np.nan, 0., 0., 0.],
                    [0., 0., 0., np.inf]])
    out, vol, st = nominal_position(pts, geom(), still(), own(pts))
    assert st.tolist() == [STATUS_OK, STATUS_OK, STATUS_OUTSIDE, STATUS_OUTSIDE,
                           STATUS_NONFINITE, STATUS_NONFINITE]
    assert vol.tolist() == [1, 0, -1, -1, -1, -1]
    assert np.isfinite(out[:2]).all() and np.isnan(out[2:]).all()


def test_no_geometry():
    for g, d in ((None, still()), (geom(), None)):
        out, vol, st = nominal_position(np.zeros((3, 4)), g, d, [1, 1, 1])
        assert (st == STATUS_NO_GEOMETRY).all() and (vol == -1).all() and np.isnan(out).all()
    out, vol, st = nominal_position(np.zeros((0, 4)), geom(), still(), [])
    assert out.shape == (0, 3) and vol.shape == (0,) and st.shape == (0,)


def test_drift_shift_of_the_points_own_step():
    """A point takes the drift shift of the step it was made from, however
    near another step is."""
    d = StepDrift([0, 0, 1], [[1., 2., 3.], [-1., -2., -3.], [7., 8., 9.]])
    pts = np.array([[-1., 0., 0., 0.],
                    [-800., 1., 1., 0.],
                    [100., 0., 0., 1000.]])     # volume 1, 1000 ns: 1.6 mm toward the cathode
    out, vol, st = nominal_position(pts, geom(), d, [1, 0, 2])
    assert (st == STATUS_OK).all() and vol.tolist() == [0, 0, 1]
    np.testing.assert_allclose(out, [[-2., -2., -3.], [-799., 3., 4.], [100. - 1.6 + 7., 8., 9.]],
                               atol=1e-4)


def test_no_own_step_in_the_volume():
    """No step (-1), or a step JAXTPC simulated in another volume: no shift."""
    d = StepDrift([0, 1], [[1., 0., 0.], [2., 0., 0.]])
    pts = [[-5., 0., 0., 0.], [5., 0., 0., 0.], [-5., 0., 0., 0.]]
    out, vol, st = nominal_position(pts, geom(), d, [0, 0, -1])
    assert st.tolist() == [STATUS_OK, STATUS_NO_STEP, STATUS_NO_STEP] and vol.tolist() == [0, 1, 0]
    assert np.isfinite(out[0]).all() and np.isnan(out[1:]).all()


def test_step_row_must_exist():
    with pytest.raises(NominalGeometryError, match="beyond"):
        nominal_position([[-5., 0., 0., 0.]], geom(), still(), [2])


def test_step_drift_needs_a_shift_inside_a_volume():
    StepDrift([-1], [[np.nan] * 3])           # outside: no shift, fine
    with pytest.raises(NominalGeometryError, match="no drift shift"):
        StepDrift([1], [[np.nan] * 3])


def _vertex_event(first, parent, inter):
    """Particle columns (ids are rows) and one interaction at (300, 0, 0) t = 2000."""
    cols = {"id": np.arange(len(parent)), "parent_id": np.asarray(parent),
            "interaction_id": np.asarray(inter), "first_pos": np.asarray(first, dtype=np.float64)}
    vtx = {"x": np.array([300.], np.float32), "y": np.zeros(1, np.float32),
           "z": np.zeros(1, np.float32), "time": np.array([2000.], np.float32)}
    return cols, vtx


def test_vertex_takes_a_primarys_first_step_at_it():
    at = [300., 0., 0., 2000.]
    cols, vtx = _vertex_event([[310., 0., 0., 2001.],    # primary, first seen elsewhere
                               at,                      # a secondary at the vertex: not a primary
                               at, at],                 # two primaries starting there
                              parent=[0, 0, 2, 3], inter=[0, 0, 0, 0])
    assert vertex_steps(cols, vtx, [7, 8, 9, 5]).tolist() == [9]     # tie: smallest row
    cols["first_pos"][3, 3] = 2000. - 5e-5                           # earlier, within the test
    assert vertex_steps(cols, vtx, [7, 8, 9, 5]).tolist() == [5]


def test_vertex_match_is_starts_at():
    """The same np.isclose(atol=1e-4) test that made the primary the vertex's."""
    cols, vtx = _vertex_event([[300., 5e-5, 0., 2000.]], parent=[0], inter=[0])
    assert vertex_steps(cols, vtx, [4]).tolist() == [4]
    cols["first_pos"][0, 1] = 1e-3
    assert vertex_steps(cols, vtx, [4]).tolist() == [-1]
    cols["first_pos"][0, 1] = 0.
    assert vertex_steps(cols, vtx, [-1]).tolist() == [-1]                # no first step


def test_vertex_no_primary_first_point_at_it_is_nan():
    first = np.array([[310., 0., 0., 2001.]])
    cols = {"id": np.arange(1), "parent_id": np.zeros(1, int), "interaction_id": np.zeros(1, int),
            "first_pos": first, "last_pos": np.full((1, 4), np.nan)}
    inter = {"x": np.array([300.], np.float32), "y": np.zeros(1, np.float32),
             "z": np.zeros(1, np.float32), "time": np.array([2000.], np.float32)}
    add_nominal_columns(cols, inter, geom(), still(), {"first_step": [1], "last_step": [-1]})
    assert inter["vertex_status"].tolist() == [STATUS_NO_STEP]
    assert inter["vertex_volume"].tolist() == [1] and np.isnan(inter["vertex_nominal"]).all()
    assert cols["first_status"].tolist() == [STATUS_OK]


def _config(tmp_path, **over):
    det = {"volumes": [
        {"id": v, "geometry": {"ranges": (RANGES[v] / 10).tolist(), "drift_direction": int(DDIR[v])},
         "readout": {"type": "pixel", "pixel_pitch": 0.432}} for v in range(2)]}
    attrs = dict(include_sce=False, velocity_cm_us=V_CM_US, drift_direction=DDIR.astype(np.int32),
                 detector_config_yaml=yaml.safe_dump(det), readout_type="pixel")
    attrs.update(over)
    f = h5py.File(str(tmp_path / "hits.h5"), "w")
    c = f.create_group("config")
    c["volume_ranges"] = RANGES
    for k, v in attrs.items():
        if v is not None:
            c.attrs[k] = v
    return f, c


def test_geometry_from_config(tmp_path):
    f, c = _config(tmp_path)
    g = drift_geometry_from_config(c, pixel_pitch_mm=4.32, pixel_drift_direction=[-1, 1])
    assert np.array_equal(g.drift_direction, DDIR) and np.allclose(g.ranges_mm, RANGES)
    assert g.velocity_mm_us == pytest.approx(1.6, rel=1e-7)
    f.close()


def test_space_charge_needs_nothing_from_config(tmp_path):
    """With space charge the geometry is the same; the drift is in the steps."""
    f, c = _config(tmp_path, include_sce=True)
    assert np.array_equal(drift_geometry_from_config(c).drift_direction, DDIR)
    f.close()


@pytest.mark.parametrize("kw,match", [
    (dict(pixel_pitch_mm=4.0), "pixel_pitch_mm"),
    (dict(pixel_drift_direction=[1, -1]), "pixel_drift_direction"),
    (dict(pixel_drift_direction=1), "pixel_drift_direction"),
    (dict(drift_velocity_mm_us=1.5), "drift_velocity_mm_us"),
])
def test_stated_config_must_agree(tmp_path, kw, match):
    f, c = _config(tmp_path)
    with pytest.raises(NominalGeometryError, match=match):
        drift_geometry_from_config(c, **kw)
    f.close()


def test_file_disagreeing_with_itself_raises(tmp_path):
    f, c = _config(tmp_path, drift_direction=np.array([1, -1], np.int32))
    with pytest.raises(NominalGeometryError, match="drift_direction"):
        drift_geometry_from_config(c)
    f.close()


def test_add_nominal_columns_each_endpoint_own_time():
    first = np.array([[300., 0., 0., 2000.], [np.nan] * 4])
    last = np.array([[-400., 0., 0., 5000.], [600., 0., 0., 0.]])
    cols = {"id": np.arange(2), "parent_id": np.arange(2), "interaction_id": np.array([0, -1]),
            "first_pos": first, "last_pos": last}
    inter = {"x": np.array([300.], np.float32), "y": np.zeros(1, np.float32),
             "z": np.zeros(1, np.float32), "time": np.array([2000.], np.float32)}
    add_nominal_columns(cols, inter, geom(), still(),
                        {"first_step": [1, -1], "last_step": [0, 1]})
    np.testing.assert_allclose(cols["first_pos_nominal"][0], [300. - 3.2, 0, 0], atol=1e-4)
    np.testing.assert_allclose(cols["last_pos_nominal"][0], [-400. + 8.0, 0, 0], atol=1e-4)
    assert cols["first_status"].tolist() == [0, STATUS_NONFINITE]
    assert cols["last_volume"].tolist() == [0, 1]
    np.testing.assert_allclose(inter["vertex_nominal"][0], [300. - 3.2, 0, 0], atol=1e-4)
    assert inter["vertex_volume"].tolist() == [1] and inter["vertex_status"].tolist() == [0]


def _layout_event():
    from tests.test_io_v3 import chain_event
    return chain_event()


@pytest.mark.parametrize("label", [False, True])
def test_writer_reader_round_trip(tmp_path, label):
    from pysupera.io_v3 import EventStoreV3, LabelWriter, open_writer_v3
    from pysupera.layout import build_layout
    parts, fg, ig = _layout_event()
    lay = build_layout(parts, fg, ig, drift_geometry=geom(), step_drift=still())
    # give the instance row an endpoint
    k = int(np.flatnonzero(lay.columns["inst_id"] == lay.columns["id"])[0])
    lay.columns["first_pos"][k] = [-500., 1., 2., 1000.]
    first_step = np.full(len(lay.rows), -1)
    first_step[k] = 0
    add_nominal_columns(lay.columns, lay.interactions, geom(), still(),
                        {"first_step": first_step})
    p = str(tmp_path / "o.h5")
    with (LabelWriter(p) if label else open_writer_v3(p)) as w:
        w.append_event(lay)
    with h5py.File(p) as f:
        assert f["format_version"][()].decode() == "4.3.0"
        g = f["entry_000000/particles"] if label else f["particles"]
        assert g["first_pos_nominal"].shape == (len(lay.rows), 3)
        assert g["first_pos_nominal"].dtype == np.float32 and g["first_status"].dtype == np.int8
        np.testing.assert_allclose(g["first_pos_nominal"][k], [-498.4, 1., 2.], atol=1e-4)
        assert g["first_volume"][k] == 0 and g["first_status"][k] == 0
        others = np.arange(len(lay.rows)) != k
        assert np.isnan(g["last_pos_nominal"][:]).all()
        assert (g["first_status"][:][others] == STATUS_NONFINITE).all()
        gi = f["entry_000000/interactions"] if label else f["inter"]
        assert gi["vertex_nominal"].shape[1:] == (3,)
    if not label:
        v = EventStoreV3(p)[0]
        np.testing.assert_allclose(v["first_pos_nominal"][k], [-498.4, 1., 2.], atol=1e-4)
        assert "vertex_status" in v.interactions


def test_reader_tolerates_4_2_files(tmp_path):
    """A 4.2 file has no nominal columns: the reader leaves them out."""
    from pysupera.io_v3 import EventStoreV3, open_writer_v3, _NOM3, _NOM_INT8, _INTER_NOM3, _INTER_I8
    from pysupera.layout import build_layout
    p = str(tmp_path / "old.h5")
    with open_writer_v3(p) as w:
        w.append_event(build_layout(*_layout_event()))
    with h5py.File(p, "a") as f:
        for c in _NOM3 + _NOM_INT8:
            del f[f"particles/{c}"]
        for c in _INTER_NOM3 + _INTER_I8:
            del f[f"inter/{c}"]
        del f["format_version"]
        f["format_version"] = "4.2.0"
    v = EventStoreV3(p)[0]
    assert "first_pos_nominal" not in v.columns and "first_pos" in v.columns
