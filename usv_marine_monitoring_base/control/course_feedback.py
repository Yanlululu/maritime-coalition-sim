"""Feedback for a ring translating with the measured target position.

A new phase is set from the current target course on crew formation. Slots
subsequently translate without forced spin, even if the contact turns fast.
The physical safety filter, hull equations and actuator limits are unchanged.
"""
import numpy as np

from env.dynamics import (HALF_BEAM, MASS, LINEAR_DRAG, QUADRATIC_DRAG,
                          TAU_MIN, TAU_MAX, body_velocity, to_action)
from env.world import COURSE_FRAME

# Water-relative straight-line speed at maximum common thrust. Leave a small
# margin for the current. This is a guide velocity, never a state constraint.
_TOP = (np.sqrt(LINEAR_DRAG[0]**2 + 8*QUADRATIC_DRAG[0]*TAU_MAX)
        - LINEAR_DRAG[0])/(2*QUADRATIC_DRAG[0])
_CRUISE = _TOP - .1


def _left(x):
    return np.stack((-x[..., 1], x[..., 0]), axis=-1)


def _norm(x):
    return np.linalg.norm(x, axis=-1)


def _intercept(world):
    command = np.zeros_like(world.state[:, :2])
    feed = np.zeros_like(command)
    for j, ids in enumerate(world._crews):
        if not len(ids):
            continue
        relative = world.state[ids, :2] - world.target_pos[j]
        velocity = world.target_vel[j]
        slots = world.references(j) - world.target_pos[j]
        error = slots - relative
        distance = _norm(error)
        direction = error / np.maximum(distance[:, None], 1.e-8)
        # Solve |v_target + rate * direction| = cruise, then slow near a slot.
        along = direction @ velocity
        rate = np.sqrt(np.maximum(0., _CRUISE**2 - velocity@velocity + along**2)) - along
        desired = velocity + direction*np.minimum(np.maximum(0., rate), .42*distance)[:, None]

        # Steer around the contact when the direct chord cuts its near field.
        radius = np.maximum(1., _norm(relative))
        normal = relative/radius[:, None]
        tangent = _left(normal)
        side = np.where((slots*tangent).sum(axis=1) > 0, 1., -1.)
        closing = np.maximum(0., -(normal*(desired-velocity)).sum(axis=1))
        miss = radius*np.abs((tangent*direction).sum(axis=1))
        bypass = np.clip((world.radius-1.-miss)/6., 0., 1.)
        bypass *= np.clip((world.radius+20.-radius)/14., 0., 1.)*np.clip(closing/.8, 0., 1.)
        slow = np.maximum(0., closing - (radius-world.r_min)*.65)
        command[ids] = desired + bypass[:, None]*(1.9*tangent*side[:, None]+normal*slow[:, None])
        feed[ids] = world.measured_acceleration[j]*np.clip(2.-distance[:, None]/6., 0., 1.)
    return command, feed


def _traffic(world):
    """Sum anticipatory steering across all hulls and unconfirmed targets."""
    position, velocity = world.state[:, :2], world.boat_velocities()
    active = world.active_target_ids
    relative = position[:, None] - np.concatenate((position, world.target_pos[active]))
    delta = velocity[:, None] - np.concatenate((velocity, world.target_vel[active]))
    distance = np.maximum(1.e-8, _norm(relative))
    normal = relative/distance[..., None]
    tangent = _left(normal)
    closing = -(delta*normal).sum(axis=-1)
    slip = (delta*tangent).sum(axis=-1)
    miss = distance*np.abs(slip)/np.maximum(.01, _norm(delta))
    safe = world.r_safe
    warning = np.clip((safe+4.-miss)/3., 0., 1.)*np.clip(closing/.8, 0., 1.)
    warning *= np.clip((safe+4.+closing*3.2-distance)/6., 0., 1.)
    side = np.where(slip < -.18, -1., 1.)
    danger = np.clip((safe+5.-distance)/4., 0., 1.)**2
    radial = warning*np.maximum(0., closing-(distance-safe-2.)*.5) + danger*(3.+np.maximum(closing, 0.))
    change = 1.9*(warning*side)[..., None]*tangent + radial[..., None]*normal

    # If the hull is still closing despite the steering command, reserve
    # common thrust for braking instead of spending all authority on yaw.
    excess = np.maximum(0., closing-(distance-safe-1.5)*.48)
    np.fill_diagonal(excess, 0.)
    course = np.column_stack((np.cos(world.state[:, 2]), np.sin(world.state[:, 2])))
    brake = (excess*(course[:, None]*normal).sum(axis=-1)).sum(axis=1)
    return change.sum(axis=1), brake, np.minimum(1., 1.6*excess.max(axis=1))


def course_action(world):
    if world.config.get("role_frame") != COURSE_FRAME:
        raise ValueError("Course guidance requires the declared formation frame")
    desired, feed = _intercept(world)
    adjustment, brake, risk = _traffic(world)
    yaw, u, v, r = world.state[:, 2:].T
    local = body_velocity(desired+adjustment-world.current, yaw)
    ax, ay = body_velocity(feed, yaw).T
    x, y = local.T
    speed = _norm(local)
    omega = 1.55*np.arctan2(y, x) - .55*v/np.maximum(.8, speed) + ay/np.maximum(1., speed)
    omega = np.where(speed < .13, 0., np.clip(omega, -.82, .82))
    acceleration = np.clip(1.7*(x-u)+ax, -3.6, 3.)
    drag = (LINEAR_DRAG[0]+QUADRATIC_DRAG[0]*abs(u))*u
    force = MASS[0]*acceleration - MASS[1]*v*r + drag
    moment = (MASS[2]*2.65*(omega-r) + (MASS[1]-MASS[0])*u*v +
              (LINEAR_DRAG[2]+QUADRATIC_DRAG[2]*abs(r))*r)
    differential = np.clip(moment/HALF_BEAM, TAU_MIN-TAU_MAX, TAU_MAX-TAU_MIN)
    force = np.clip(force, 2*TAU_MIN+.76*abs(differential), 2*TAU_MAX-.8*abs(differential))
    braking_force = np.clip(MASS[0]*3.*brake + drag, 2*TAU_MIN, 2*TAU_MAX)
    force += risk*(braking_force-force)
    margin = np.minimum(2*TAU_MAX-force, force-2*TAU_MIN)
    differential = np.clip(differential, -margin, margin)
    return to_action(.5*np.column_stack((force+differential, force-differential)))
