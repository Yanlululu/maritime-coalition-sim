"""Untrained inertial-slot pursuit. Uses only current measurements and assignment history."""
from __future__ import annotations

import numpy as np

from env.dynamics import (HALF_BEAM, LINEAR_DRAG, MASS, QUADRATIC_DRAG,
                          TAU_MAX, TAU_MIN, body_velocity, earth_velocity, to_action)

# Straight-line, water-relative equilibrium of both thrusters at full power.
_DRAG = LINEAR_DRAG[0]
_TOP = (np.sqrt(_DRAG**2 + 8*QUADRATIC_DRAG[0]*TAU_MAX)-_DRAG)/(2*QUADRATIC_DRAG[0])


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1.e-9)


def _slots(relative, radius):
    """Preserve angular order, cutting the empty arc, and fit a regular polygon once."""
    bearing = np.mod(np.arctan2(relative[:, 1], relative[:, 0]), 2*np.pi)
    order = np.argsort(bearing, kind="stable")
    gaps = np.diff(np.r_[bearing[order], bearing[order[0]] + 2*np.pi])
    order = np.roll(order, -int(np.argmax(gaps))-1)
    angles = np.mod(bearing[order]-bearing[order[0]], 2*np.pi)
    phase = bearing[order[0]] + angles.mean()
    reference = phase + (np.arange(len(order)) - .5*(len(order)-1))*2*np.pi/len(order)
    offsets = np.empty_like(relative, dtype=float)
    offsets[order] = radius*np.column_stack((np.cos(reference), np.sin(reference)))
    return offsets


def _pursuit(error, feed):
    """Velocity along the remaining displacement in the translating slot frame."""
    direction = _unit(error)
    parallel = np.sum(feed*direction, axis=-1)
    cross2 = np.sum(feed*feed, axis=-1)-parallel**2
    room = np.sqrt(np.maximum(0., _TOP**2-cross2))-parallel
    correction = np.minimum(np.maximum(room, 0.), .36*np.linalg.norm(error, axis=-1))
    return feed + correction[:, None]*direction


def _separate(world, command, actual):
    """Continuous ranges and closing speeds, all current hulls and live targets."""
    pos = world.state[:, :2]
    live = world.active_target_ids
    relative = pos[:, None] - np.concatenate((pos, world.target_pos[live]))
    distance = np.linalg.norm(relative, axis=-1)
    normal = _unit(relative)
    tangent = np.stack((-normal[..., 1], normal[..., 0]), axis=-1)
    velocity = .6*command + .4*actual
    others = np.concatenate((velocity, world.target_vel[live]-world.current))
    delta = velocity[:, None]-others
    closing = -np.sum(normal*delta, axis=-1)
    lateral = np.sum(tangent*delta, axis=-1)
    # Start a side-step before entering the safety projection's short horizon.
    safe = world.r_safe + 3.
    margin = distance - safe
    urgency = np.clip(1.-np.maximum(0., margin)/np.maximum(6.*closing, .01), 0., 1.)
    slope = safe/np.sqrt(np.maximum(distance**2-safe**2, safe**2))
    need = np.maximum(0., slope*closing - abs(lateral))
    side = np.tanh(4.*lateral+.65)
    steer = np.minimum(3., 2.2*urgency*need)*side
    brake = np.maximum(0., closing - .55*margin)
    change = brake[..., None]*normal + steer[..., None]*tangent
    # The manoeuvre has not yet happened: reduce surge if the measured
    # approach leaves little room for a turn, including lateral inertia.
    measured = np.concatenate((actual, world.target_vel[live]-world.current))
    approach = np.maximum(0., -np.sum(normal*(actual[:, None]-measured), axis=-1))
    heading = np.column_stack((np.cos(world.state[:, 2]), np.sin(world.state[:, 2])))
    toward = np.clip(-np.sum(normal*heading[:, None], axis=-1)/.4, 0., 1.)
    # One second of response plus stopping distance under conservative
    # deceleration. This is a reactive heuristic, not a safety guarantee.
    reserve = world.r_safe + 2. + approach + approach**2/(2.*2.)
    reduction = np.max(toward*np.clip((reserve-distance)/2., 0., 1.), axis=1)
    return command + change.sum(axis=1), reduction


def _servo(world, desired, reduction, actual):
    """Velocity feedback with sway compensation and bounded differential thrust."""
    yaw, u, v, r = world.state[:, 2:].T
    speed = np.minimum(_TOP, np.linalg.norm(desired, axis=1))
    # Correct course lag by steering against measured velocity error.
    direction = body_velocity(desired + .55*(desired-actual), yaw)
    forward, lateral = _unit(direction).T
    turn = .88*np.tanh(2.*(lateral + .33*(1.-forward)))
    turn *= np.minimum(1., np.linalg.norm(direction, axis=1)/.2)
    surge = speed*np.maximum(forward, 0.)**2*(1.-reduction)
    force = MASS[0]*1.6*(surge-u) - MASS[1]*v*r + (LINEAR_DRAG[0]+QUADRATIC_DRAG[0]*abs(u))*u
    moment = (MASS[2]*2.3*(turn-r) + (MASS[1]-MASS[0])*u*v +
              (LINEAR_DRAG[2]+QUADRATIC_DRAG[2]*abs(r))*r)
    # Reserve differential authority even when the common acceleration saturates.
    diff = np.clip(moment/HALF_BEAM, TAU_MIN-TAU_MAX, TAU_MAX-TAU_MIN)
    force = np.clip(force, 2*TAU_MIN+abs(diff), 2*TAU_MAX-abs(diff))
    return to_action(.5*np.column_stack((force+diff, force-diff)))


class TrackingFeedback:
    """Freeze directions in the earth frame at each actual crew formation."""
    version = "tracking-feedback-dev-v2"

    def __init__(self):
        self._world = None
        self._slots = {}

    def act(self, world):
        if world is not self._world:
            self._slots.clear()
            self._world = world
        actual = earth_velocity(world.state)
        command = np.zeros_like(actual)
        for j in world.active_target_ids:
            ids = np.flatnonzero(world.assignments == j)
            if not len(ids):
                continue
            rel = world.state[ids, :2] - world.target_pos[j]
            key = (j, tuple(ids))
            if key not in self._slots:
                self._slots[key] = _slots(rel, world.radius)
            command[ids] = _pursuit(self._slots[key]-rel, world.target_vel[j]-world.current)
        return _servo(world, *_separate(world, command, actual), actual)
