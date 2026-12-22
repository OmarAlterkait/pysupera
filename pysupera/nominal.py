"""
pysupera.nominal
================

Positions in the readout's nominal drift frame.

A TPC measures x from the arrival time of the charge, assuming every
interaction happened at Geant4 ``t = 0``.  A point at true ``(x, y, z)`` made
at time ``t`` arrives ``t`` later than that assumption says, so the readout
places it ``drift_velocity * t`` further from the anode::

    x_nominal = x - drift_direction * drift_velocity * t + drift_direction * x_offset + shift_x
    y_nominal = y + shift_y,  z_nominal = z + shift_z

``shift`` is what space charge did to the charge of the step the point was
made from: step_deposit ``drift_shift`` (mm), which JAXTPC records per step
from the drift it simulated (the change of the drift time as an x shift, and
the transverse displacement); 0 without space charge.  pysupera has already
decided which step that is:

* ``first_pos`` / ``last_pos`` are the start of a group's earliest counted
  step and the end of its latest (or of a Michel / delta electron's own
  latest): :func:`pysupera.kinematics.instance_kinematics` returns those
  steps' rows with them.
* A vertex is where its primaries start: a primary is the vertex's when it
  starts at the vertex's x, y, z, t
  (:func:`~pysupera.readers.format_edepsim_h5.starts_at`).  So the vertex
  takes the first step of a primary whose ``first_pos`` passes that same test
  (:func:`vertex_steps`).  When none does -- only neutral primaries, or
  charged ones the readout first saw elsewhere -- nothing in the image was
  made at the vertex, and it is NaN with :data:`STATUS_NO_STEP`.

``x_offset`` is where the image actually centres a deposit's charge, relative
to that formula, measured from the data (:func:`measure_drift_offset`).  The
hits' x comes from the tick index, and a tick ``k`` holds the charge arriving
in ``[k, k + 1)``, so a deposit's charge is centred about half a tick before
its arrival in that coordinate, plus a little for the shape of the response:
on the f3_10k pixel campaign 0.457 mm (0.571 tick) toward the anode, the
same in both volumes, with y and z unbiased.  Without it every nominal point
would sit half a tick behind its own hits -- more than the precision a
sub-pixel point model can reach.

``drift_direction`` is JAXTPC's: ``+1`` when electrons drift toward the
volume's ``x_max`` face, ``-1`` toward ``x_min``.  Without ``x_offset`` this
is the exact inverse of
:meth:`pysupera.readers.pixel_hits.VolumePixelGeometry.to_xyz` with
``hit_x_from='nominal'``: a point that arrives at tick ``T`` (continuous) is
put back at ``to_xyz(..., T)``.  With it, a deposit's nominal point lands on
the charge centroid of its own hits as ``to_xyz`` places them (and as
``vis_drift.html`` draws them), whatever the interaction time.

The offset is measured once per input, on its first event with at least
:data:`OFFSET_MIN_GROUPS` usable groups, and recorded with the geometry in
the output's ``nominal_geometry`` attribute.  Until then the reader reports
no geometry, so no row is ever given a point without it (status 3).  The
deposits enter with their drift shift added, so space charge does not leak
into the offset or into the transverse check.

The volume is the one holding the *true* position, with JAXTPC's rule
(``tools/loader.py``): half-open ``[min, max)`` ranges on every axis.

A file simulated with space charge (``include_sce``) that records no
``drift_shift`` is refused rather than labelled wrongly
(:meth:`pysupera.readers.format4.HitsFile.deposit_fields`).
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
#: the point has no step of its own, so no charge says where the readout put
#: it (a vertex at which no primary is first seen)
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
    #: toward the anode, in mm: where the image centres a deposit relative to
    #: x - drift_direction * v * t (see the module docstring); 0 until measured
    x_offset_mm: float = 0.0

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
        if not np.isfinite(self.x_offset_mm):
            raise NominalGeometryError(f"x offset {self.x_offset_mm} mm")
        object.__setattr__(self, "x_offset_mm", float(self.x_offset_mm))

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


def nominal_position(xyzt, geom: DriftGeometry | None, shift=None):
    """
    ``(x, y, z, t)`` in mm and ns -> the nominal drift frame.

    Parameters
    ----------
    xyzt : array_like, (N, 4)
        True position (mm) and time (ns), as ``first_pos`` / ``last_pos``
        and the interactions' ``x, y, z, time`` are stored.
    geom : DriftGeometry or None
        None for an input with no readout geometry: every row gets
        :data:`STATUS_NO_GEOMETRY`.
    shift : array_like, (N, 3), or None
        Per point, the drift shift (mm) of the step it was made from; a NaN
        row has no step and gets :data:`STATUS_NO_STEP`.  None: no space
        charge, no shift.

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
    if geom is None:
        return xyz, volume, np.full(n, STATUS_NO_GEOMETRY, dtype=np.int8)
    status = np.full(n, STATUS_NONFINITE, dtype=np.int8)
    fin = np.all(np.isfinite(a), axis=1)
    vol = np.full(n, -1, dtype=np.int64)
    vol[fin] = geom.volume_of(a[fin, :3])
    status[fin & (vol < 0)] = STATUS_OUTSIDE
    ok = fin & (vol >= 0)
    volume[ok] = vol[ok]
    if shift is not None:
        shift = np.asarray(shift, dtype=np.float64).reshape(-1, 3)
        if len(shift) != n:
            raise NominalGeometryError(f"{n} points, {len(shift)} drift shifts")
        has = np.all(np.isfinite(shift), axis=1)
        status[ok & ~has] = STATUS_NO_STEP
        ok &= has
    status[ok] = STATUS_OK
    v_mm_ns = geom.velocity_mm_us * 1e-3
    d = geom.drift_direction[vol[ok]].astype(np.float64)
    out = a[ok, :3].copy()
    out[:, 0] -= d * v_mm_ns * a[ok, 3]
    out[:, 0] += d * geom.x_offset_mm
    if shift is not None:
        out += shift[ok]
    xyz[ok] = out
    return xyz, volume, status


def vertex_steps(columns, interactions, first_step):
    """
    Per interaction, the step its vertex is placed by: the first step of a
    primary of it whose ``first_pos`` is the vertex, by the test that made it
    the vertex's primary
    (:func:`~pysupera.readers.format_edepsim_h5.starts_at`); -1 for none.
    A tie (primaries starting together) goes to the earliest ``first_pos``
    time, then the smallest row.

    ``columns`` are the event's particle columns with ids already rows
    (``parent_id``, ``interaction_id``, ``first_pos``); ``first_step`` is each
    row's first step (-1 none).
    """
    from .readers.format_edepsim_h5 import starts_at
    out = np.full(len(interactions["x"]), -1, dtype=np.int64)
    first_step = np.asarray(first_step, dtype=np.int64)
    if not len(out) or not len(first_step):
        return out
    iid = np.asarray(columns["interaction_id"])
    fp = np.asarray(columns["first_pos"], dtype=np.float64)
    prim = np.flatnonzero((np.asarray(columns["parent_id"]) == np.arange(len(fp)))
                          & (first_step >= 0) & (iid >= 0))
    for r in prim[np.lexsort((prim, fp[prim, 3]))]:
        k = int(iid[r])
        if out[k] < 0 and starts_at(
                dict(zip("xyzt", fp[r])),
                {c: interactions[n][k] for c, n in zip("xyzt", ("x", "y", "z", "time"))}):
            out[k] = first_step[r]
    return out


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
    geometry disagree with each other.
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


#: particles/ columns this module fills, from first_pos / last_pos and the
#: step each was made from
PARTICLE_NOMINAL = (("first_pos", "first_step", "first_pos_nominal", "first_volume", "first_status"),
                    ("last_pos", "last_step", "last_pos_nominal", "last_volume", "last_status"))


def add_nominal_columns(columns, interactions, geom, steps=None, step_shift=None):
    """
    Fill the nominal-frame columns of one event's layout, in place.

    ``columns`` gets ``first_pos_nominal`` / ``last_pos_nominal`` (n, 3)
    float32 and ``first|last_volume`` / ``first|last_status`` int8, from the
    ``first_pos`` / ``last_pos`` 4-vectors (each endpoint with its own time).
    ``interactions`` gets ``vertex_nominal``, ``vertex_volume`` and
    ``vertex_status`` from its ``x, y, z, time`` and the step of
    :func:`vertex_steps`.

    ``steps`` is ``{"first_step": (n,) int, "last_step": (n,) int}``, the row
    of the step each endpoint was made from (-1 none; None: none at all), and
    ``step_shift`` (M, 3) the drift shift of the event's steps, None without
    space charge.
    """
    n = len(columns["first_pos"])
    steps = {k: np.asarray((steps or {}).get(k, np.full(n, -1)), dtype=np.int64)
             for k in ("first_step", "last_step")}

    def shift_of(step):
        out = np.full((len(step), 3), np.nan)
        out[step >= 0] = 0.0 if step_shift is None else np.asarray(step_shift)[step[step >= 0]]
        return out

    for src, stp, pos, vol, st in PARTICLE_NOMINAL:
        columns[pos], columns[vol], columns[st] = nominal_position(
            columns[src], geom, None if step_shift is None else shift_of(steps[stp]))
    if interactions is not None and "x" in interactions:
        v = np.stack([np.asarray(interactions[c], dtype=np.float64)
                      for c in ("x", "y", "z", "time")], 1) \
            if len(interactions["x"]) else np.zeros((0, 4))
        (interactions["vertex_nominal"], interactions["vertex_volume"],
         interactions["vertex_status"]) = nominal_position(
            v, geom, shift_of(vertex_steps(columns, interactions, steps["first_step"])))


#: Groups a drift-offset measurement needs before it is trusted.
OFFSET_MIN_GROUPS = 200
#: A group must leave at least this many hits to have a usable centroid.
OFFSET_MIN_HITS = 10
#: The measured y / z bias that means the hits and the formula disagree about
#: more than the drift: the geometry, not the offset, would be wrong.
OFFSET_MAX_TRANSVERSE_BIAS_MM = 0.05


def measure_drift_offset(volumes, geom: DriftGeometry):
    """
    Where the image centres a deposit's charge, along the drift, relative to
    ``x - drift_direction * v * t``: the ``x_offset_mm`` of
    :class:`DriftGeometry`.

    Per JAXTPC group, the charge-weighted centroid of its hits is compared
    with the charge-weighted nominal centroid of its deposits.  Only groups
    whose every deposit reached the readout inside the window take part, so
    both centroids describe the same charge, and only groups with at least
    :data:`OFFSET_MIN_HITS` hits.  Diffusion spreads a deposit's charge
    symmetrically, so it does not move the centroid; the offset is the median
    over groups of the hit-minus-deposit difference, signed toward the anode.

    Parameters
    ----------
    volumes : list of dict
        Per volume: ``volume`` (index), ``hit_xyz`` (H, 3) mm and
        ``hit_charge`` (H,) and ``hit_group`` (H,) of its hits, and
        ``dep_xyz`` (N, 3) mm (drift shift included), ``dep_t_ns`` (N,), ``dep_charge`` (N,),
        ``dep_in_window`` (N,) bool and ``dep_group`` (N,) of its deposits.
        Group numbers are the volume's own.
    geom : DriftGeometry
        Its ``x_offset_mm`` is ignored.

    Returns
    -------
    dict or None
        ``x_offset_mm`` (toward the anode), ``n_groups``, ``sd_mm`` (spread of
        the along-drift difference), ``y_bias_mm`` and ``z_bias_mm`` (mean
        transverse differences); None when fewer than
        :data:`OFFSET_MIN_GROUPS` groups qualify.

    Raises
    ------
    NominalGeometryError
        When the transverse bias exceeds
        :data:`OFFSET_MAX_TRANSVERSE_BIAS_MM`: the hits and the formula then
        disagree about the geometry, and no drift offset can fix that.
    """
    v_mm_ns = geom.velocity_mm_us * 1e-3
    along, dy, dz = [], [], []
    for vol in volumes:
        d = float(geom.drift_direction[int(vol["volume"])])
        hg = np.asarray(vol["hit_group"], dtype=np.int64)
        dg = np.asarray(vol["dep_group"], dtype=np.int64)
        if not len(hg) or not len(dg):
            continue
        G = int(max(hg.max(), dg.max())) + 1
        hw = np.clip(np.asarray(vol["hit_charge"], dtype=np.float64), 0, None)
        hxyz = np.asarray(vol["hit_xyz"], dtype=np.float64)
        HW = np.bincount(hg, hw, G)
        NH = np.bincount(hg, minlength=G)
        hc = np.stack([np.bincount(hg, hw * hxyz[:, k], G) for k in range(3)], 1)
        inw = np.asarray(vol["dep_in_window"], dtype=bool)
        dw = np.where(inw, np.asarray(vol["dep_charge"], dtype=np.float64), 0.0)
        dxyz = np.asarray(vol["dep_xyz"], dtype=np.float64).copy()
        dxyz[:, 0] -= d * v_mm_ns * np.asarray(vol["dep_t_ns"], dtype=np.float64)
        DW = np.bincount(dg, dw, G)
        dc = np.stack([np.bincount(dg, dw * dxyz[:, k], G) for k in range(3)], 1)
        all_in = np.bincount(dg, ~inw, G) == 0
        ok = (NH >= OFFSET_MIN_HITS) & (HW > 0) & (DW > 0) & all_in
        diff = hc[ok] / HW[ok, None] - dc[ok] / DW[ok, None]
        along.append(d * diff[:, 0])
        dy.append(diff[:, 1])
        dz.append(diff[:, 2])
    if not along:
        return None
    along, dy, dz = (np.concatenate(a) for a in (along, dy, dz))
    if len(along) < OFFSET_MIN_GROUPS:
        return None
    out = {"x_offset_mm": float(np.median(along)), "n_groups": int(len(along)),
           "sd_mm": float(np.std(along)), "y_bias_mm": float(np.mean(dy)),
           "z_bias_mm": float(np.mean(dz))}
    if max(abs(out["y_bias_mm"]), abs(out["z_bias_mm"])) > OFFSET_MAX_TRANSVERSE_BIAS_MM:
        raise NominalGeometryError(
            f"hit centroids sit ({out['y_bias_mm']:+.3f}, {out['z_bias_mm']:+.3f}) "
            f"mm in (y, z) from their deposits' over {out['n_groups']} groups: the "
            f"pixel geometry disagrees with the deposits, which a drift offset "
            f"cannot correct")
    return out
