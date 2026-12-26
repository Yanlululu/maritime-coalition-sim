"""Deterministic, member-level release estimates for scheduling only.

The task clock comes from the efficacy estimator. Extrapolate the observed
target at constant velocity. Assign positions on its reference ring in the
same clockwise order and front convention as World at crew formation. Track
each moving reference with a bounded kinematic approximation over that clock.
This does not query a future target model, run a controller or step World.
The predicted state is neither a collision certificate nor an observed label.
"""
from math import atan2, ceil, cos, exp, hypot, pi, sin, sqrt

from env.dynamics import HALF_BEAM, LINEAR_DRAG, MASS, QUADRATIC_DRAG, TAU_MAX, TAU_MIN


def _steady_rate(force, axis):
    linear, quadratic = float(LINEAR_DRAG[axis]), float(QUADRATIC_DRAG[axis])
    return (sqrt(linear**2 + 4 * quadratic * force) - linear) / (2 * quadratic)


# Separate-axis upper envelopes from the hull parameters, not a full
# coupled force model. A nominal speed may be more conservative.
_SURGE = _steady_rate(2 * TAU_MAX, 0)
_MOMENT = (TAU_MAX - TAU_MIN) * HALF_BEAM
_YAW = _steady_rate(_MOMENT, 2)
_SURGE_ACCEL = 2 * TAU_MAX / float(MASS[0])
_BRAKING = -2 * TAU_MIN / float(MASS[0])
_YAW_ACCEL = _MOMENT / float(MASS[2])
_SWAY_DECAY = float(LINEAR_DRAG[1] / MASS[1])


def _wrap(angle):
    return (angle + pi) % (2 * pi) - pi


def _bounded(value, bound):
    return max(-bound, min(bound, value))


def _project_member(member, target_velocity, slot, role, duration, speed, yaw_rate):
    """Use a planning grid of at most 0.5 s, independent of physical time."""
    x, y = member["position"]
    vx, vy = member.get("velocity", (0., 0.))
    heading = float(member.get("heading", 0.))
    c, s = cos(heading), sin(heading)
    u, v, r = member.get("body_velocity", (vx*c + vy*s, -vx*s + vy*c, 0.))
    # The difference between ground and body-frame observations is the
    # constant current. Do not add it twice on a successor task.
    cx, cy = vx - (u*c - v*s), vy - (u*s + v*c)
    tx, ty = target_velocity
    count = max(1, ceil(duration / 0.5))
    dt = duration / count
    decay = exp(-_SWAY_DECAY * dt)
    for step in range(count):
        # One nominal turn time for closing the position error. The target
        # velocity is feed-forward, the second term tracks the assigned slot.
        wx = tx - cx + yaw_rate * (slot[0] + step * dt * tx - x)
        wy = ty - cy + yaw_rate * (slot[1] + step * dt * ty - y)
        error = _wrap(atan2(wy, wx) - heading) if hypot(wx, wy) > 1e-9 else 0.
        desired_rate = _bounded(error * yaw_rate, yaw_rate)
        desired_speed = min(speed, hypot(wx, wy)) * max(0., cos(error))
        next_r = r + _bounded(desired_rate - r, _YAW_ACCEL * dt)
        next_u = u + max(-_BRAKING * dt, min(_SURGE_ACCEL * dt, desired_speed - u))
        next_v = v * decay
        # Limit water-relative speed while allowing existing overspeed to
        # decay. Do not snap a distant reinforcement onto the reference ring.
        limit = max(speed, hypot(u, v))
        scale = limit / max(limit, hypot(next_u, next_v))
        u, v = next_u * scale, next_v * scale
        heading = _wrap(heading + 0.5 * (r + next_r) * dt)
        r = next_r
        c, s = cos(heading), sin(heading)
        next_vx, next_vy = cx + u*c - v*s, cy + u*s + v*c
        x += 0.5 * (vx + next_vx) * dt
        y += 0.5 * (vy + next_vy) * dt
        vx, vy = next_vx, next_vy
    return dict(position=[x, y], velocity=[vx, vy], heading=heading,
                body_velocity=[u, v, r], role=role,
                reference_position=[slot[0] + tx*duration, slot[1] + ty*duration],
                nominal_speed_limit=speed, nominal_yaw_rate_limit=yaw_rate)


def predict_releases(usvs, target, members, duration, config, *, mean_velocity=None):
    """Return detached release states, invariant to input membership order."""
    tx, ty = target["position"]
    velocity = target.get("velocity", (0., 0.))
    phase = atan2(velocity[1], velocity[0]) if hypot(*velocity) > 1e-8 else target.get("heading", 0.)
    radius = float(target.get("radius", config.get("radius", 16.)))
    bearings = {}
    for uid in sorted(map(int, members)):
        x, y = usvs[uid]["position"]
        bearings[uid] = phase - atan2(y - ty, x - tx)
    order = sorted(bearings, key=lambda uid: bearings[uid] % (2*pi))
    front = order.index(min(bearings, key=lambda uid: abs(_wrap(bearings[uid]))))
    ordered = order[front:] + order[:front]
    # A continuing team retains its actual permutation. New dispatches and
    # reinforcements get new slots at their nominal formation epoch.
    existing = {int(i): role for i, role in target.get("role_by_id", {}).items()}
    if existing and set(existing) == set(order):
        phase = target["reference_heading"]
        ordered = sorted(order, key=existing.get)
    # Only the forecast centre moves with the fitted mean displacement.
    # Slot orientation and membership still come from the dispatch snapshot.
    if mean_velocity is not None:
        from math import isfinite
        if len(mean_velocity) != 2 or not all(isfinite(v) for v in mean_velocity):
            raise ValueError("Require a finite 2-D centre velocity")
        velocity = mean_velocity
    result = {}
    for role, uid in enumerate(ordered):
        angle = phase - 2*pi*role / len(order)
        slot = tx + radius*cos(angle), ty + radius*sin(angle)
        speed = usvs[uid].get("max_speed", config.get("usv_max_speed", config.get("v_max", 3.)))
        rate = usvs[uid].get("max_turn_rate", config.get("matching_yaw_rate", .55))
        if not float(speed) > 0 or not float(rate) > 0:
            raise ValueError("Nominal release requires positive vessel speed and turn limits.")
        result[uid] = _project_member(usvs[uid], velocity, slot, role, duration,
                                      min(_SURGE, float(speed)), min(_YAW, float(rate)))
    return result
