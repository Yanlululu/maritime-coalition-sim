"""Stateless development control using the current geometry and velocities.

For a fixed assignment, reference and set of obstacles, neither a wrap at
+/-pi nor a nearest-object tie switches the active-vessel guidance. The
scheduler, common IDLE rule, safety projection and release events stay discrete.
"""
import numpy as np

from env.dynamics import HALF_BEAM, LINEAR_DRAG, MASS, QUADRATIC_DRAG, body_velocity, to_action


def _left(vector):
    return np.stack((-vector[..., 1], vector[..., 0]), axis=-1)


def _servo(world, ground):
    # Keep the Fossen surge/yaw compensation. Use a regularized signed sine
    # with a small left bias at the antipode instead of a wrapped angle.
    yaw, u, v, r = world.state[:, 2:].T
    local = body_velocity(ground - world.current, yaw)
    speed = np.linalg.norm(local, axis=1)
    forward, side = local.T / np.hypot(speed, .06)
    surge = speed * np.maximum(forward, 0.)**2
    turn = .55*np.tanh(2.45*(side + .35*(speed/np.hypot(speed, .06) - forward)))
    force = (MASS[0]*1.1*(surge-u) - MASS[1]*v*r + (LINEAR_DRAG[0]+QUADRATIC_DRAG[0]*abs(u))*u)
    moment = (MASS[2]*1.4*(turn-r) + (MASS[1]-MASS[0])*u*v +
              (LINEAR_DRAG[2]+QUADRATIC_DRAG[2]*abs(r))*r)
    diff = moment/HALF_BEAM
    return to_action(.5*np.column_stack((force+diff, force-diff)))


def _avoidance(world):
    """Sum compactly supported responses over hulls and unconfirmed targets."""
    pos = world.state[:, :2]
    vel = world.boat_velocities()
    live = world.active_target_ids
    rel = pos[:, None] - np.concatenate((pos, world.target_pos[live]))
    dv = vel[:, None] - np.concatenate((vel, world.target_vel[live]))
    distance = np.linalg.norm(rel, axis=-1)
    normal = rel / np.maximum(distance[..., None], 1e-9)
    closing = np.maximum(0., -np.sum(normal*dv, axis=-1))
    # Identical hands at head-on encounters give opposite lateral velocities.
    # Self terms vanish because the normal of a vessel relative to itself is zero.
    weight = np.clip((3*world.r_safe-distance)/(2*world.r_safe), 0., 1.)**2
    repulsion = (2.8+1.4*closing)[..., None]*normal + .8*closing[..., None]*_left(normal)
    return np.sum(weight[..., None]*repulsion, axis=1)


class ContinuousFeedback:
    """Use the environment's current roles without reassigning them in flight."""
    version = "continuous-feedback-dev-v1"

    def act(self, world):
        desired = _avoidance(world)
        for j in world.active_target_ids:
            ids = np.flatnonzero(world.assignments == j)
            if not len(ids):
                continue
            rel = world.state[ids, :2] - world.target_pos[j]
            distance = np.linalg.norm(rel, axis=1)
            normal = rel/np.maximum(distance[:, None], 1e-9)
            tangent = _left(normal)
            ref = (world.references(j)-world.target_pos[j])/world.radius
            sine = np.sum(ref*tangent, axis=1)
            cosine = np.sum(ref*normal, axis=1)
            radial = 2.1*np.tanh(.2*(world.radius-distance))
            along = 1.8*np.tanh(4.*(sine + .25*(1.-cosine)))
            desired[ids] += world.target_vel[j] + radial[:, None]*normal + along[:, None]*tangent
        cap = float(world.config.get("boids_max_speed", 2.2))
        desired *= np.minimum(1., cap/np.maximum(np.linalg.norm(desired, axis=1), 1e-9))[:, None]
        return _servo(world, desired)
