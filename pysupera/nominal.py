"""
pysupera.nominal
================

Positions in the readout's nominal drift frame: where the JAXTPC hits put a
point.

A TPC measures x from the arrival time of the charge, assuming every
interaction happened at Geant4 ``t = 0`` and a uniform drift at the nominal
velocity; y and z are where the charge reaches the anode.  JAXTPC records, per
step, what its drift actually did to the step's charge beyond that nominal
drift: step_deposit ``drift_shift`` (mm), the space-charge change of the drift
time as an x shift and the transverse displacement, exactly 0 without space
charge.  A point ``P = (x, y, z, t)`` is put where the readout put the charge
at it::

    x_nominal = x - drift_direction * drift_velocity * t + shift_x
    y_nominal = y + shift_y,  z_nominal = z + shift_z

with ``shift`` the drift shift of the step nearest to ``P`` in ``P``'s
volume.  The first terms are the frame itself (a point made at time ``t``
arrives ``t`` later than the frame assumes); the shift is the simulator's own,
not a second model of the drift.  For a particle's first or last point the
nearest step is the step the point was taken from (its start or end, half a
step from its charge); for a vertex, the charge nearest to it.  So a keypoint
lands on its own hits, with or without space charge.

``drift_direction`` is JAXTPC's: ``+1`` when electrons drift toward the
volume's ``x_max`` face, ``-1`` toward ``x_min``.  Without space charge this is
the exact inverse of
:meth:`pysupera.readers.pixel_hits.VolumePixelGeometry.to_xyz` with
``hit_x_from='nominal'``.

The volume is the one holding the *true* position, with JAXTPC's rule
(``tools/loader.py``): half-open ``[min, max)`` ranges on every axis.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

#: status codes of :func:`nominal_position`
STATUS_OK = 0
#: the true position is in no volume
STATUS_OUTSIDE = 1
#: the position or time is not finite (no endpoint: a shower's last point,
#: a row with no group)
STATUS_NONFINITE = 2
#: the input has no readout geometry (not a JAXTPC run)
STATUS_NO_GEOMETRY = 3
#: no step in the point's volume, so no charge to take the drift shift from
STATUS_NO_STEP = 4


class NominalGeometryError(ValueError):
    """The readout geometry is missing, inconsistent, or not supported."""


@dataclass(frozen=True)
class DriftGeometry:
    """
    What :func:`nominal_position` needs: per-volume ranges and drift
    direction, and the drift velocity.

    ``ranges_mm`` is ``(V, 3, 2)``; ``drift_direction`` is ``(V,)`` of +-1.
    """

    ranges_mm: np.ndarray
    drift_direction: np.ndarray
    velocity_mm_us: float

    def __post_init__(self):
        r = np.asarray(self.ranges_mm, dtype=np.float64)
        d = np.asarray(self.drift_direction, dtype=np.int64)
        if r.ndim != 3 or r.shape[1:] != (3, 2):
            raise NominalGeometryError(f"ranges_mm must be (V, 3, 2), got {r.shape}")
        if d.shape != (r.shape[0],) or not np.all(np.abs(d) == 1):
            raise NominalGeometryError(
                f"drift_direction must be +-1 per volume, got {d.tolist()} "
                f"for {r.shape[0]} volumes")
        if not (np.isfinite(self.velocity_mm_us) and self.velocity_mm_us > 0):
            raise NominalGeometryError(f"drift velocity {self.velocity_mm_us} mm/us")
        object.__setattr__(self, "ranges_mm", r)
        object.__setattr__(self, "drift_direction", d)
        object.__setattr__(self, "velocity_mm_us", float(self.velocity_mm_us))

    @property
    def n_volumes(self) -> int:
        return len(self.drift_direction)

    def volume_of(self, xyz_mm) -> np.ndarray:
        """Volume holding each true position, -1 for none (int64)."""
        p = np.asarray(xyz_mm, dtype=np.float64).reshape(-1, 3)
        out = np.full(len(p), -1, dtype=np.int64)
        for v in range(self.n_volumes):
            lo, hi = self.ranges_mm[v, :, 0], self.ranges_mm[v, :, 1]
            m = (out < 0) & np.all((p >= lo) & (p < hi), axis=1)
            out[m] = v
        return out


@dataclass
class StepDrift:
    """
    The event's steps as the readout placed them: true positions ``xyz_mm``
    (M, 3), ``volume`` (M,) (-1 outside every volume) and ``shift_mm``
    (M, 3), JAXTPC's step_deposit ``drift_shift`` (NaN outside).
    """

    xyz_mm: np.ndarray
    volume: np.ndarray
    shift_mm: np.ndarray

    def __post_init__(self):
        self.xyz_mm = np.asarray(self.xyz_mm, dtype=np.float64).reshape(-1, 3)
        self.volume = np.asarray(self.volume, dtype=np.int64).reshape(-1)
        self.shift_mm = np.asarray(self.shift_mm, dtype=np.float64).reshape(-1, 3)
        if not len(self.xyz_mm) == len(self.volume) == len(self.shift_mm):
            raise NominalGeometryError(
                f"{len(self.xyz_mm)} step positions, {len(self.volume)} volumes, "
                f"{len(self.shift_mm)} drift shifts")
        if not np.isfinite(self.shift_mm[self.volume >= 0]).all():
            raise NominalGeometryError("a step inside a volume has no drift shift")
        self._trees = {}

    def shift_at(self, xyz_mm, volume):
        """
        Drift shift of the step nearest to each point within its own volume:
        ``(shift (N, 3), found (N,) bool)``; not found (NaN) where the
        volume holds no step.
        """
        from scipy.spatial import cKDTree
        p = np.asarray(xyz_mm, dtype=np.float64).reshape(-1, 3)
        vol = np.asarray(volume, dtype=np.int64).reshape(-1)
        out = np.full((len(p), 3), np.nan)
        found = np.zeros(len(p), dtype=bool)
        for v in np.unique(vol[vol >= 0]):
            rows = np.flatnonzero(self.volume == v)
            if not len(rows):
                continue
            if v not in self._trees:
                self._trees[v] = cKDTree(self.xyz_mm[rows])
            sel = np.flatnonzero(vol == v)
            _, k = self._trees[v].query(p[sel])
            out[sel] = self.shift_mm[rows[k]]
            found[sel] = True
        return out, found


def nominal_position(xyzt, geom: DriftGeometry | None,
                     drift: StepDrift | None):
    """
    ``(x, y, z, t)`` in mm and ns -> the nominal drift frame.

    Parameters
    ----------
    xyzt : array_like, (N, 4)
        True position (mm) and time (ns), as ``first_pos`` / ``last_pos``
        and the interactions' ``x, y, z, time`` are stored.
    geom : DriftGeometry or None
        The readout's volumes, drift directions and velocity.
    drift : StepDrift or None
        The event's steps with JAXTPC's drift shifts.  Either argument None
        (an input with no readout geometry): every row gets
        :data:`STATUS_NO_GEOMETRY`.

    Returns
    -------
    xyz : (N, 3) float32
        Nominal position in mm; NaN where status is not :data:`STATUS_OK`.
    volume : (N,) int8
        Volume of the true position; -1 where there is none.
    status : (N,) int8
    """
    a = np.asarray(xyzt, dtype=np.float64).reshape(-1, 4)
    n = len(a)
    xyz = np.full((n, 3), np.nan, dtype=np.float32)
    volume = np.full(n, -1, dtype=np.int8)
    if geom is None or drift is None:
        return xyz, volume, np.full(n, STATUS_NO_GEOMETRY, dtype=np.int8)
    status = np.full(n, STATUS_NONFINITE, dtype=np.int8)
    fin = np.all(np.isfinite(a), axis=1)
    vol = np.full(n, -1, dtype=np.int64)
    vol[fin] = geom.volume_of(a[fin, :3])
    status[fin & (vol < 0)] = STATUS_OUTSIDE
    inside = np.flatnonzero(fin & (vol >= 0))
    volume[inside] = vol[inside]
    shift, found = drift.shift_at(a[inside, :3], vol[inside])
    status[inside[~found]] = STATUS_NO_STEP
    ok, shift = inside[found], shift[found]
    status[ok] = STATUS_OK
    v_mm_ns = geom.velocity_mm_us * 1e-3
    d = geom.drift_direction[vol[ok]].astype(np.float64)
    out = a[ok, :3] + shift
    out[:, 0] -= d * v_mm_ns * a[ok, 3]
    xyz[ok] = out
    return xyz, volume, status


def _attr(cfg, name):
    v = cfg.attrs.get(name)
    if isinstance(v, bytes):
        v = v.decode()
    return v


def drift_geometry_from_config(cfg, *, pixel_pitch_mm=None,
                               pixel_drift_direction=None,
                               drift_velocity_mm_us=None):
    """
    The :class:`DriftGeometry` a JAXTPC output's ``/config`` group states.

    The file is the source.  Values pysupera's own configuration states as
    well (``pixel_pitch_mm``, ``pixel_drift_direction``,
    ``drift_velocity_mm_us``) must agree with it, or this raises: the
    nominal endpoints and the hits' positions would otherwise come from two
    different detectors.  Also raises when the file's own statements of the
    geometry disagree with each other.  Space charge needs nothing here: what
    it did to each step is in step_deposit (:class:`StepDrift`).
    """
    import yaml

    if "volume_ranges" not in cfg:
        raise NominalGeometryError("JAXTPC config has no volume_ranges")
    ranges = np.asarray(cfg["volume_ranges"][()], dtype=np.float64)
    vel_cm_us = cfg.attrs.get("velocity_cm_us")
    if vel_cm_us is None:
        raise NominalGeometryError("JAXTPC config has no velocity_cm_us")
    vel = float(vel_cm_us) * 10.0

    ddir = cfg.attrs.get("drift_direction")
    det = _attr(cfg, "detector_config_yaml")
    vols = (yaml.safe_load(det) or {}).get("volumes") if det else None
    if vols is not None:
        if len(vols) != len(ranges):
            raise NominalGeometryError(
                f"detector_config_yaml has {len(vols)} volumes, "
                f"volume_ranges {len(ranges)}")
        yd = np.array([int(v["geometry"]["drift_direction"]) for v in vols])
        yr = np.array([v["geometry"]["ranges"] for v in vols], dtype=np.float64) * 10.0
        if not np.allclose(yr, ranges, rtol=0, atol=1e-3):
            raise NominalGeometryError(
                f"detector_config_yaml ranges {yr.tolist()} mm disagree with "
                f"volume_ranges {ranges.tolist()} mm")
        if ddir is not None and not np.array_equal(np.asarray(ddir).ravel(), yd):
            raise NominalGeometryError(
                f"config drift_direction {np.asarray(ddir).tolist()} disagrees "
                f"with detector_config_yaml {yd.tolist()}")
        ddir = yd
    if ddir is None:
        raise NominalGeometryError(
            "JAXTPC config states no drift_direction (neither the attribute "
            "nor detector_config_yaml)")
    ddir = np.asarray(ddir, dtype=np.int64).ravel()

    # Stated by pysupera's config too: must be the same detector.
    if pixel_drift_direction is not None:
        stated = (np.full(len(ddir), int(pixel_drift_direction))
                  if np.isscalar(pixel_drift_direction)
                  else np.asarray(list(pixel_drift_direction), dtype=np.int64))
        if not np.array_equal(stated, ddir):
            raise NominalGeometryError(
                f"reader.pixel_drift_direction {stated.tolist()} disagrees "
                f"with the JAXTPC file's {ddir.tolist()}")
    if drift_velocity_mm_us is not None and not np.isclose(
            float(drift_velocity_mm_us), vel, rtol=1e-6, atol=0):
        raise NominalGeometryError(
            f"reader.drift_velocity_mm_us {drift_velocity_mm_us} disagrees "
            f"with the JAXTPC file's {vel} mm/us")
    if pixel_pitch_mm is not None and vols is not None:
        for v in vols:
            p = (v.get("readout") or {}).get("pixel_pitch")
            if p is not None and not np.isclose(float(p) * 10.0,
                                                float(pixel_pitch_mm),
                                                rtol=1e-6, atol=0):
                raise NominalGeometryError(
                    f"reader.pixel_pitch_mm {pixel_pitch_mm} disagrees with "
                    f"the JAXTPC file's {float(p) * 10.0} mm (volume "
                    f"{v.get('id')})")
    return DriftGeometry(ranges, ddir, vel)


#: particles/ columns this module fills, from first_pos / last_pos
PARTICLE_NOMINAL = (("first_pos", "first_pos_nominal", "first_volume", "first_status"),
                    ("last_pos", "last_pos_nominal", "last_volume", "last_status"))


def add_nominal_columns(columns, interactions, geom, drift):
    """
    Fill the nominal-frame columns of one event's layout, in place.

    ``columns`` gets ``first_pos_nominal`` / ``last_pos_nominal`` (n, 3)
    float32 and ``first|last_volume`` / ``first|last_status`` int8, from the
    ``first_pos`` / ``last_pos`` 4-vectors (each endpoint with its own time).
    ``interactions`` gets ``vertex_nominal``, ``vertex_volume`` and
    ``vertex_status`` from its ``x, y, z, time``.  ``drift`` is the event's
    :class:`StepDrift`.
    """
    for src, pos, vol, st in PARTICLE_NOMINAL:
        columns[pos], columns[vol], columns[st] = nominal_position(columns[src], geom, drift)
    if interactions is not None and "x" in interactions:
        v = np.stack([np.asarray(interactions[c], dtype=np.float64)
                      for c in ("x", "y", "z", "time")], 1) \
            if len(interactions["x"]) else np.zeros((0, 4))
        (interactions["vertex_nominal"], interactions["vertex_volume"],
         interactions["vertex_status"]) = nominal_position(v, geom, drift)
