"""
pysupera.kinematics
===================

The ``first_*`` / ``last_*`` kinematics of reconstructed instances.

``start_*`` and ``end_*`` describe a Geant4 particle and are read off its
record (:func:`~pysupera.readers.format_edepsim_h5.particle_kinematics`).
``first_*`` and ``last_*`` describe what a model is asked to reconstruct --
an instance, or a fragment, as drawn -- so they are made from the energy
deposits the group actually collected, after the groups exist.  They are
written for instances, and for the fragments that head no instance (4.2);
an instance's head fragment shares the instance's row, and is the whole
instance unless the instance holds other non-LE fragments.  Below,
"instance" stands for either:

* Each Geant4 step goes to the pysupera particle that holds its deposit
  (:func:`step_particles`), so a step follows its deposit through
  defragmentation, absorption and shower merging, as the points do.
* Only *counted* steps are used: with JAXTPC, those the readout saw -- the
  step's group left hits and, in format 4, the step's own charge reached a
  readout plane inside the readout window (``step_deposit/in_window``), so a
  step whose charge arrived after the window closed is not a first or last
  point although its group is in the image
  (:meth:`~pysupera.readers.format_jaxtpc.JaxtpcHDF5Reader._visible_steps`);
  with plain EDepSim, all of them.
* Of an instance's counted steps, only those of a Geant4 particle with at
  least one non-LE member in it are used -- a photon's conversion pair
  counting as non-LE, being the shower's start.  A low-energy blob absorbed
  from an unrelated particle -- a Compton electron that happened to touch a
  muon -- is part of the picture but not of the trajectory, and it can be
  later than everything else.  An instance with no non-LE member, or whose
  non-LE members left no counted step, uses all of its steps.
* ``first`` is the start of the earliest of those steps, ``last`` the end of
  the latest (:func:`~pysupera.readers.format_edepsim_h5.step_ends`).
* A ``kMichel`` or ``kDelta`` group ends where its electron's picture ends:
  ``last`` is the latest step, among those of its head fragment (the
  touching cluster the electron starts), of the electron itself or of a
  charged descendant reached without passing through a photon -- a knock-on
  electron attached to it.  A photon's products are left out even when they
  touch: a bremsstrahlung or annihilation photon's Compton electron that
  lands next to the track deposits a fraction of a nanosecond later, which
  no image resolves, at its own tip, up to 60 mm from where the electron
  stops (measured on 10 of 19 Michels).  If the electron left no counted
  step there, ``last_*`` is NaN.
* A ``kShower`` instance has no well-defined last point: ``last_*`` is NaN.
  When a photon heads it and the first counted step is its pair's,
  ``first_mom`` is the summed creation momentum of the pair -- the
  shower's own momentum.  When the readout missed the pair, the first
  point is on a later product and ``first_mom`` is that step's.
* ``first_mom`` is the momentum of whichever particle made the step,
  with that particle's mass, so its E can be below the row's own mass:
  an LE electron instance whose earliest step is a photon's local deposit.

Instance rows carry their instance's values, other fragment rows their
fragment's; every other row gets NaN.
"""

from __future__ import annotations

import numpy as np

from .readers.format_edepsim_h5 import step_ends
from .utils import InteractionType, PointFeature, SemanticType

#: Columns made here, each (4,) per instance.
INSTANCE_KINEMATICS_FIELDS = ("first_pos", "first_mom", "last_pos", "last_mom")
#: Not columns: the event step row each endpoint was taken from (-1 none),
#: whose drift shift :mod:`pysupera.nominal` gives the endpoint.
INSTANCE_STEP_FIELDS = ("first_step", "last_step")

_LE = SemanticType.kLEScatter
_SHOWER = SemanticType.kShower.value
_CONV = InteractionType.kConversion.value
#: Groups whose last point is their electron's (see the module docstring).
_ELECTRON_END = (SemanticType.kMichel.value, SemanticType.kDelta.value)


def set_creation_times(particles, kinematics):
    """
    Give every particle its Geant4 creation time, ``creation_time`` (ns).

    Read from the reader's ``last_kinematics`` by Geant4 track id, so every
    piece of a split track has its track's.  NaN when the reader provides
    no kinematics or the track is not in them.  ``AbsorbLEScatter`` breaks
    its last ties with it.
    """
    t_of = {}
    if kinematics is not None and "start_pos" in kinematics:
        t_of = dict(zip(np.asarray(kinematics["geant4_trackid"]).tolist(),
                        np.asarray(kinematics["start_pos"])[:, 3].tolist()))
    for p in particles:
        p.creation_time = float(t_of.get(int(getattr(p, "geant4_id", p.id)), np.nan))


def step_particles(n_steps, particles, group=None, group_owner=None):
    """
    Per step, the id of the pysupera particle holding its deposit; -1 if none.

    Parameters
    ----------
    n_steps : int
        Number of steps in the event.
    particles : list of Particle
        The event's particles, after defragmentation and renumbering.
    group, group_owner : ndarray of int or None
        JAXTPC: each step's event-global group, and each group's owning
        particle (:func:`~pysupera.provenance.build_group_owners`).  A step
        then goes where its segment goes in the truth cloud.  Without them
        a step goes to the particle whose voxels hold it: each voxel's
        input ids (``voxmap``), or each point's ``id`` column when nothing
        was voxelized, are step indices.
    """
    out = np.full(n_steps, -1, dtype=np.int64)
    if group is not None:
        # A voxel's input ids name deposits or hits here, not steps.
        if group_owner is None:
            return out
        g = np.asarray(group, dtype=np.int64)
        own = np.asarray(group_owner, dtype=np.int64)
        ok = (g >= 0) & (g < len(own))
        out[ok] = own[g[ok]]
        return out
    for p in particles:
        vm = getattr(p, "voxmap", None)
        if vm is not None and vm[1] is not None:
            ids = np.asarray(vm[1], dtype=np.int64)
        elif len(p.point_cloud) and p.point_cloud.shape[1] > PointFeature.id:
            ids = p.point_cloud[:, PointFeature.id].astype(np.int64)
        else:
            continue
        ids = ids[(ids >= 0) & (ids < n_steps)]
        out[ids] = int(p.id)
    return out


def instance_kinematics(inst_groups, particles, steps, step_owner, step_pid,
                        track_kin, counted=None, head_members=None):
    """
    ``first_*`` / ``last_*`` of every instance in *inst_groups* -- or of
    every fragment, given fragment groups: the rules are the same.

    Parameters
    ----------
    inst_groups : list of Group
        The instances, as :func:`~pysupera.layout.snapshot_groups` took them.
    particles : list of Particle
        The event's particles.
    steps : structured ndarray
        The event's step records.
    step_owner : ndarray of int
        Per step, the row of the reader's particle table that made it.
    step_pid : ndarray of int
        Per step, the pysupera particle holding it (:func:`step_particles`).
    track_kin : dict
        The reader's ``last_kinematics``: ``mass``, ``start_mom`` and
        ``geant4_trackid`` per particle-table row.
    counted : ndarray of bool or None
        Which steps may be used (JAXTPC: the ones the readout saw).  None
        counts all.
    head_members : dict or None
        ``{rep id: member ids}`` of each instance's head fragment, which a
        ``kMichel`` / ``kDelta`` last point is taken from.  None: the group's
        own members (right for fragments, which are their own head).

    Returns
    -------
    dict
        ``{instance rep id: {name: (4,) float64}}`` for every name in
        :data:`INSTANCE_KINEMATICS_FIELDS`, NaN where undefined, and
        ``{name: int}`` for :data:`INSTANCE_STEP_FIELDS`: the row in *steps*
        of the step each endpoint was taken from, -1 where undefined.
    """
    by_id = {int(p.id): p for p in particles}
    g4_of_row = np.asarray(track_kin["geant4_trackid"], dtype=np.int64)
    mass_of_row = np.asarray(track_kin["mass"], dtype=np.float64)
    row_of_g4 = {int(t): k for k, t in enumerate(g4_of_row)}
    nan4 = lambda: np.full(4, np.nan)
    out = {int(g.rep_id): dict({k: nan4() for k in INSTANCE_KINEMATICS_FIELDS},
                               **{k: -1 for k in INSTANCE_STEP_FIELDS})
           for g in inst_groups}
    if not len(steps) or not inst_groups:
        return out

    # Instance of each particle, and which Geant4 particles an instance
    # follows: those with a non-LE member in it.
    max_pid = max(by_id) if by_id else -1
    inst_of_pid = np.full(max_pid + 2, -1, dtype=np.int64)
    span = int(g4_of_row.max()) + 2 if len(g4_of_row) else 1
    allowed, has_track = [], set()
    for g in inst_groups:
        rid = int(g.rep_id)
        # A photon's conversion pair is the shower's start whatever the size
        # of its clouds: a low-energy pair is typed LE, and must not lose
        # the first point to a later product.
        pair = {int(getattr(by_id[m], "geant4_id", m))
                for m in _pair_members(by_id.get(rid), g.member_ids, by_id)}
        for m in g.member_ids:
            m = int(m)
            if 0 <= m <= max_pid:
                inst_of_pid[m] = rid
            p = by_id.get(m)
            if p is None:
                continue
            g4 = int(getattr(p, "geant4_id", m))
            # A delta ray merged into its track is part of the track's
            # picture, not of its trajectory.
            if ((p.sem_type is not _LE
                 and not getattr(p, "buried_in_track", False)) or g4 in pair):
                allowed.append(rid * span + g4 + 1)
                has_track.add(rid)

    pid = np.asarray(step_pid, dtype=np.int64)
    own = np.asarray(step_owner, dtype=np.int64)
    sel = (pid >= 0) & (pid <= max_pid) & (own >= 0) & (own < len(g4_of_row))
    if counted is not None:
        sel &= np.asarray(counted, dtype=bool)
    idx = np.flatnonzero(sel)
    inst = inst_of_pid[pid[idx]]
    keep = inst >= 0
    idx, inst = idx[keep], inst[keep]
    key = inst * span + g4_of_row[own[idx]] + 1
    ok = (~np.isin(inst, np.fromiter(has_track, dtype=np.int64,
                                     count=len(has_track)))
          | np.isin(key, np.asarray(allowed, dtype=np.int64)))
    # An instance whose non-LE particles left no counted step -- the readout
    # missed them -- falls back to all of its counted steps.
    ok |= ~np.isin(inst, np.unique(inst[ok]))
    idx, inst = idx[ok], inst[ok]
    if not len(idx):
        return out

    # Earliest and latest step of each instance, by the recorded time.
    t = np.asarray(steps["t"], dtype=np.float64)[idx]
    order = np.lexsort((t, inst))
    idx, inst = idx[order], inst[order]
    starts = np.flatnonzero(np.r_[True, inst[1:] != inst[:-1]])
    ends = np.r_[starts[1:], len(inst)] - 1
    first, last = idx[starts], idx[ends]
    f_pos, f_mom = step_ends(steps, first, mass_of_row[own[first]], -1.0)
    l_pos, l_mom = step_ends(steps, last, mass_of_row[own[last]], 1.0)

    sem_of = {int(g.rep_id): int(g.sem_type) for g in inst_groups}
    members_of = {int(g.rep_id): g.member_ids for g in inst_groups}
    start_mom = np.asarray(track_kin["start_mom"], dtype=np.float64)
    for k, rid in enumerate(inst[starts]):
        rid = int(rid)
        o = out[rid]
        o["first_pos"], o["first_mom"] = f_pos[k], f_mom[k]
        o["first_step"] = int(first[k])
        if sem_of[rid] != _SHOWER:
            o["last_pos"], o["last_mom"] = l_pos[k], l_mom[k]
            o["last_step"] = int(last[k])
            continue
        rows = _pair_rows(by_id.get(rid), members_of[rid], by_id, row_of_g4)
        # Only when the shower's first counted step is the pair's: a pair
        # the readout did not see leaves the first point on a later
        # product, and the photon's momentum would not belong to it.
        if rows and int(own[first[k]]) in rows:
            o["first_mom"] = start_mom[rows].sum(axis=0)

    # Michel / delta: the electron's own end, not its photons' (docstring).
    for g in inst_groups:
        if int(g.sem_type) not in _ELECTRON_END:
            continue
        rid = int(g.rep_id)
        o = out[rid]
        o["last_pos"], o["last_mom"], o["last_step"] = nan4(), nan4(), -1
        rep = by_id.get(rid)
        row = row_of_g4.get(int(getattr(rep, "geant4_id", rid))) if rep is not None else None
        if row is None or "parent_row" not in track_kin:
            continue
        members = head_members.get(rid, g.member_ids) if head_members else g.member_ids
        line = _charged_line(row, track_kin["parent_row"], track_kin["pdg"])
        s = np.flatnonzero(sel & np.isin(pid, np.fromiter((int(m) for m in members), np.int64)))
        s = s[line[own[s]]]
        if not len(s):
            continue
        # The latest by time.  Step times are float32, which cannot tell
        # apart steps 0.06 ns apart at 10^6 ns (in 704 of 2,217 tracks of one
        # event the latest time is shared), so ties go to the electron's own
        # step -- a knock-on's tied step is not known to be later -- and then
        # to the later record, which within a track is the later step (no
        # consecutive pair of 185,187 goes back in time).
        mine = own[s] == row
        k = s[np.lexsort((s, mine, np.asarray(steps["t"], dtype=np.float64)[s]))[-1]]
        lp, lm = step_ends(steps, np.array([k]), mass_of_row[own[[k]]], 1.0)
        o["last_pos"], o["last_mom"], o["last_step"] = lp[0], lm[0], int(k)
    return out


def _charged_line(row, parent_row, pdg):
    """
    Per particle-table row, whether it is *row* or descends from it with no
    photon on the way (itself included): the electron and its knock-ons, not
    what its bremsstrahlung or annihilation photons produced.
    """
    parent = np.asarray(parent_row, dtype=np.int64)
    photon = np.asarray(pdg) == 22
    n = len(parent)
    ok = np.zeros(n, dtype=bool)
    cur = np.arange(n)
    alive = ~photon
    ok[row] = True
    alive[row] = False
    # Walk every row up its genealogy at once; a row is settled when the walk
    # reaches *row* (in the line), a photon or a root (not).
    for _ in range(n):
        if not alive.any():
            break
        nxt = parent[cur]
        stop = alive & (nxt == cur)                 # a root: own parent
        alive &= ~stop
        cur = np.where(alive, nxt, cur)
        hit = alive & (cur == row)
        ok |= hit
        alive &= ~hit & ~photon[cur]
    return ok


def _pair_members(rep, member_ids, by_id):
    """Ids of the members that are the pair photon *rep* converted into."""
    if rep is None or int(rep.pdg) != 22:
        return []
    return [int(m) for m in member_ids
            if (p := by_id.get(int(m))) is not None
            and int(p.parent_id) == int(rep.id) and abs(int(p.pdg)) == 11
            and int(getattr(p, "_interaction_type", -1)) == _CONV]


def _pair_rows(rep, member_ids, by_id, row_of_g4):
    """Particle-table rows of the pair *rep* converted into; [] if none."""
    rows = []
    for m in _pair_members(rep, member_ids, by_id):
        p = by_id[m]
        r = row_of_g4.get(int(getattr(p, "geant4_id", p.id)))
        if r is not None:
            rows.append(r)
    # A pair split by defragmentation appears more than once; count each
    # Geant4 particle once.
    return sorted(set(rows))
