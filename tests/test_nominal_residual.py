"""
Hits against the nominal frame (pysupera.nominal), and the format 3
first/last-step rules, on synthetic data and on the f3_10k pixel batch.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from pysupera.nominal import (DriftGeometry, NominalGeometryError,
                              RESIDUAL_MIN_GROUPS, RESIDUAL_MIN_HITS,
                              measure_drift_residual, nominal_position)


def geom():
    return DriftGeometry(ranges_mm=np.array([[[-100, 0], [-50, 50], [-50, 50]],
                                             [[0, 100], [-50, 50], [-50, 50]]], float),
                         drift_direction=np.array([-1, 1]), velocity_mm_us=1.6)


def test_a_hit_and_its_deposit_meet_at_the_bin_centre():
    """A deposit arriving mid-tick is drawn exactly on its nominal point."""
    from pysupera.readers.pixel_hits import VolumePixelGeometry
    g = geom()
    for v, (d, anode) in enumerate(((-1, -100.0), (1, 100.0))):
        px = VolumePixelGeometry(
            y_min_mm=-50.0, z_min_mm=-50.0, x_min_mm=-100.0 + 100 * v, x_max_mm=100.0 * v,
            drift_direction=d, pitch_mm=4.0, drift_velocity_mm_us=1.6, time_step_us=0.5,
            reference_tick=10.0)
        x, t_us = anode - d * 30.0, 7.0
        arrival = 10.0 + (30.0 / 1.6 + t_us) / 0.5            # continuous tick
        shift = np.floor(arrival) + 0.5 - arrival             # to the centre of its bin
        hit_x = px.to_xyz([0], [0], [np.floor(arrival)])[0][0]
        nom, _, _ = nominal_position([[x, 0, 0, t_us * 1e3]], g)
        assert hit_x == pytest.approx(nom[0, 0] - d * shift * 0.8, abs=1e-4)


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
            h = centre + rng.normal(0, 0.5, (RESIDUAL_MIN_HITS + 5, 3))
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


def test_measure_drift_residual_recovers_a_known_shift():
    vols, g = _synthetic(RESIDUAL_MIN_GROUPS, 0.057)
    m = measure_drift_residual(vols, g)
    assert m["drift_mm"] == pytest.approx(0.057, abs=1e-6)
    assert m["n_groups"] == 2 * RESIDUAL_MIN_GROUPS
    assert abs(m["y_mm"]) < 1e-9 and abs(m["z_mm"]) < 1e-9


def test_a_group_with_a_step_outside_the_window_is_not_used():
    vols, g = _synthetic(RESIDUAL_MIN_GROUPS, 0.1)
    for vol in vols:
        vol["dep_in_window"][::5] = False      # one step of every group
    assert measure_drift_residual(vols, g) is None


def test_too_few_groups_leave_the_residual_unmeasured():
    vols, g = _synthetic(RESIDUAL_MIN_GROUPS // 2 - 1, 0.1)
    assert measure_drift_residual(vols, g) is None


def test_a_transverse_bias_is_refused():
    vols, g = _synthetic(RESIDUAL_MIN_GROUPS, 0.1, y_bias=0.2)
    with pytest.raises(NominalGeometryError, match="disagrees with the deposits"):
        measure_drift_residual(vols, g)


def test_hits_at_the_tick_edge_are_refused():
    vols, g = _synthetic(RESIDUAL_MIN_GROUPS, 0.457)      # half a tick + response
    with pytest.raises(NominalGeometryError, match="tick convention"):
        measure_drift_residual(vols, g)


# ---------------------------------------------------------------------------
# On the f3_10k pixel batch (format 3), when it is present
# ---------------------------------------------------------------------------

_F3 = Path(os.environ.get("PYSUPERA_F3_DIR",
                          Path(__file__).resolve().parents[2] / "sdf_data_07"))
_F3_FILES = dict(
    mctruth=_F3 / "edepsim/edepsim_j000000-000000_mctruth.h5",
    step=_F3 / "edepsim/edepsim_j000000-000000_step.h5",
    hits=_F3 / "jaxtpc_pixel/hits/sim_pixel_hits_jaxtpc_pixel_j000000-000004.h5",
    sensor=_F3 / "jaxtpc_pixel/sensor/sim_pixel_sensor_jaxtpc_pixel_j000000-000004.h5",
    step_deposit=_F3 / "jaxtpc_pixel/step_deposit/"
                       "sim_pixel_step_deposit_jaxtpc_pixel_j000000-000004.h5")
f3 = pytest.mark.skipif(not all(p.exists() for p in _F3_FILES.values()),
                        reason="no f3_10k pixel batch (set PYSUPERA_F3_DIR)")


@pytest.fixture(scope="module")
def f3_reader():
    pytest.importorskip("hdf5plugin")
    import pysupera.data as _data
    from pysupera.config import build_reader, load_cfg
    # load_cfg sets the classification voxel size and LE size threshold
    # module-wide (config.py), which would change how later tests classify
    # particles
    saved = _data._DEFAULT_VOXEL_SIZE, _data._DEFAULT_MIN_PC_SIZE
    cfg = load_cfg(["reader=jaxtpc_pixel",
                    f"io.input_path={_F3_FILES['mctruth']}",
                    "io.output_path=unused.h5",
                    f"reader.jaxtpc_seg_path={_F3_FILES['step']}",
                    f"reader.jaxtpc_inst_path={_F3_FILES['hits']}",
                    f"reader.jaxtpc_sensor_path={_F3_FILES['sensor']}",
                    f"reader.jaxtpc_step_deposit_path={_F3_FILES['step_deposit']}"])
    try:
        r = build_reader(cfg)
        try:
            r[0]
            yield r
        finally:
            r.close()
    finally:
        _data._DEFAULT_VOXEL_SIZE, _data._DEFAULT_MIN_PC_SIZE = saved


@f3
def test_f3_the_hits_lie_on_the_nominal_deposits(f3_reader):
    m = f3_reader.drift_residual
    assert m is not None and m["event"] == "entry_000000"
    # 0.07 tick of pixel response timing; y and z unbiased
    assert m["drift_mm"] == pytest.approx(0.059, abs=0.01)
    assert abs(m["y_mm"]) < 0.01 and abs(m["z_mm"]) < 0.01


@f3
def test_f3_a_counted_step_had_its_own_charge_in_the_window(f3_reader):
    st = f3_reader.last_steps
    counted = np.asarray(st["counted"], bool)
    inst = f3_reader._inst_file
    key = "entry_000000"
    in_window = np.zeros(len(counted), bool)
    for (rows, _g), dep in zip(inst.volumes(key), inst.deposit_fields(key)):
        in_window[rows] = dep["in_window"] != 0
    assert counted.any()
    assert not (counted & ~in_window).any()
    # and some steps of groups with hits were dropped for it
    assert (in_window != counted).any()
