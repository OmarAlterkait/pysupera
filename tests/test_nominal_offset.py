"""
The drift offset of the nominal frame (pysupera.nominal), and the format 4
first/last-step rules, on synthetic data and on the doraemon pixel batch.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from pysupera.nominal import (DriftGeometry, NominalGeometryError,
                              OFFSET_MIN_GROUPS, OFFSET_MIN_HITS,
                              measure_drift_offset, nominal_position)


def geom(offset=0.0):
    return DriftGeometry(ranges_mm=np.array([[[-100, 0], [-50, 50], [-50, 50]],
                                             [[0, 100], [-50, 50], [-50, 50]]], float),
                         drift_direction=np.array([-1, 1]), velocity_mm_us=1.6,
                         x_offset_mm=offset)


def test_the_offset_moves_x_toward_each_volumes_anode():
    pts = np.array([[-40.0, 1, 2, 100.0], [40.0, 1, 2, 100.0]])
    base, _, _ = nominal_position(pts, geom(0.0))
    moved, _, st = nominal_position(pts, geom(0.5))
    assert st.tolist() == [0, 0]
    # volume 0 drifts to x_min, volume 1 to x_max: toward the anode is -x, +x
    np.testing.assert_allclose(moved[:, 0] - base[:, 0], [-0.5, 0.5], atol=1e-6)
    np.testing.assert_array_equal(moved[:, 1:], base[:, 1:])


def _synthetic(n_groups, offset, y_bias=0.0, seed=0):
    """Per group, deposits on a short segment and hits around their centroid."""
    rng = np.random.default_rng(seed)
    g = geom()
    vols = []
    for v in (0, 1):
        d = g.drift_direction[v]
        dep_xyz, dep_t, dep_q, dep_g, hx, hq, hg = [], [], [], [], [], [], []
        for k in range(1, n_groups + 1):
            c = np.array([(-50.0 if v == 0 else 50.0), 0.0, 0.0]) + rng.normal(0, 10, 3)
            p = c + rng.normal(0, 1, (5, 3))
            t = rng.uniform(0, 1000, 1).repeat(5)
            q = rng.uniform(1, 2, 5)
            app = p.copy()
            app[:, 0] -= d * 1.6e-3 * t
            centre = (app * q[:, None]).sum(0) / q.sum()
            centre[0] += d * offset
            centre[1] += y_bias
            h = centre + rng.normal(0, 0.5, (OFFSET_MIN_HITS + 5, 3))
            h -= h.mean(0) - centre          # unweighted mean exactly at centre
            dep_xyz.append(p); dep_t.append(t); dep_q.append(q); dep_g.append(np.full(5, k))
            hx.append(h); hq.append(np.ones(len(h))); hg.append(np.full(len(h), k))
        vols.append({"volume": v, "hit_xyz": np.concatenate(hx),
                     "hit_charge": np.concatenate(hq), "hit_group": np.concatenate(hg),
                     "dep_xyz": np.concatenate(dep_xyz), "dep_t_ns": np.concatenate(dep_t),
                     "dep_charge": np.concatenate(dep_q),
                     "dep_in_window": np.ones(5 * n_groups, bool),
                     "dep_group": np.concatenate(dep_g)})
    return vols, g


def test_measure_drift_offset_recovers_a_known_offset():
    vols, g = _synthetic(OFFSET_MIN_GROUPS, 0.457)
    m = measure_drift_offset(vols, g)
    assert m["x_offset_mm"] == pytest.approx(0.457, abs=1e-6)
    assert m["n_groups"] == 2 * OFFSET_MIN_GROUPS
    assert abs(m["y_bias_mm"]) < 1e-9 and abs(m["z_bias_mm"]) < 1e-9


def test_a_group_with_a_step_outside_the_window_is_not_used():
    vols, g = _synthetic(OFFSET_MIN_GROUPS, 0.3)
    for vol in vols:
        vol["dep_in_window"][::5] = False      # one step of every group
    assert measure_drift_offset(vols, g) is None


def test_too_few_groups_leave_the_offset_unmeasured():
    vols, g = _synthetic(OFFSET_MIN_GROUPS // 2 - 1, 0.3)
    assert measure_drift_offset(vols, g) is None


def test_a_transverse_bias_is_refused():
    vols, g = _synthetic(OFFSET_MIN_GROUPS, 0.3, y_bias=0.2)
    with pytest.raises(NominalGeometryError, match="cannot correct"):
        measure_drift_offset(vols, g)


# ---------------------------------------------------------------------------
# On the doraemon pixel batch (format 4), when it is present
# ---------------------------------------------------------------------------

_F4 = Path(os.environ.get("PYSUPERA_F4_DIR",
                          Path(__file__).resolve().parents[2] / "f4_data"))
_F4_TASK = _F4 / "jaxtpc_pixel/j000000/jaxtpc_pixel_j000000-000004"
_F4_FILES = dict(
    mctruth=_F4 / "edepsim/j000000/edepsim_j000000-000000_mctruth.h5",
    step=_F4 / "edepsim/j000000/edepsim_j000000-000000_step.h5",
    hits=_F4_TASK / "hits/sim_pixel_hits_jaxtpc_pixel_j000000-000004.h5",
    sensor=_F4_TASK / "sensor/sim_pixel_sensor_jaxtpc_pixel_j000000-000004.h5",
    step_deposit=_F4_TASK / "step_deposit/"
                            "sim_pixel_step_deposit_jaxtpc_pixel_j000000-000004.h5",
    corr=_F4_TASK / "corr/sim_pixel_corr_jaxtpc_pixel_j000000-000004.h5")
f4 = pytest.mark.skipif(not all(p.exists() for p in _F4_FILES.values()),
                        reason="no doraemon pixel batch (set PYSUPERA_F4_DIR)")


@pytest.fixture(scope="module")
def f4_reader():
    pytest.importorskip("hdf5plugin")
    import pysupera.data as _data
    from pysupera.config import build_reader, load_cfg
    # load_cfg sets the classification voxel size and LE size threshold
    # module-wide (config.py), which would change how later tests classify
    # particles
    saved = _data._DEFAULT_VOXEL_SIZE, _data._DEFAULT_MIN_PC_SIZE
    cfg = load_cfg(["reader=jaxtpc_pixel",
                    f"io.input_path={_F4_FILES['mctruth']}",
                    "io.output_path=unused.h5",
                    f"reader.jaxtpc_seg_path={_F4_FILES['step']}",
                    f"reader.jaxtpc_inst_path={_F4_FILES['hits']}",
                    f"reader.jaxtpc_sensor_path={_F4_FILES['sensor']}",
                    f"reader.jaxtpc_step_deposit_path={_F4_FILES['step_deposit']}"])
    try:
        r = build_reader(cfg)
        try:
            r[0]
            yield r
        finally:
            r.close()
    finally:
        _data._DEFAULT_VOXEL_SIZE, _data._DEFAULT_MIN_PC_SIZE = saved


@f4
def test_f4_the_drift_offset_is_measured_on_the_first_event(f4_reader):
    m = f4_reader.drift_offset
    assert m is not None and m["event"] == "entry_000000"
    # 0.571 tick at 0.8 mm per tick: half a tick of index convention plus the
    # response shape; y and z unbiased
    assert m["x_offset_mm"] == pytest.approx(0.459, abs=0.01)
    assert abs(m["y_bias_mm"]) < 0.01 and abs(m["z_bias_mm"]) < 0.01
    assert f4_reader.drift_geometry.x_offset_mm == m["x_offset_mm"]


@f4
def test_f4_a_counted_step_had_its_own_charge_in_the_window(f4_reader):
    st = f4_reader.last_steps
    counted = np.asarray(st["counted"], bool)
    inst = f4_reader._inst_file
    key = "entry_000000"
    in_window = np.zeros(len(counted), bool)
    for (rows, _g), dep in zip(inst.volumes(key), inst.deposit_fields(key)):
        in_window[rows] = dep["in_window"] != 0
    assert counted.any()
    assert not (counted & ~in_window).any()
    # and some steps of groups with hits were dropped for it
    assert (in_window != counted).any()
