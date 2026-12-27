"""Early twin-thruster avoidance for the course-frame development protocol.

Measured relative motion defines the two sides of a collision cone. A
steering point supplies differential authority during broadside approaches.
The actual swept hull and target checks in World are authoritative. The
local velocity constraints cannot certify safety against future motion.
"""
import numpy as np

from .course_guard import project_box
from .dynamics import HALF_BEAM, MASS, TAU_MIN, TAU_MAX, derivative, earth_velocity, to_thrust
from .safety import SafetyFilter
from .world import COURSE_FRAME, World

VERSION = "course-encounter-cone-v1"


def nearest(raw, lines):
    """Project onto the actuator box and the union of allowed passing sides.

    Each consecutive pair of lines represents one target, with either side
    admissible. The closest point of a planar polygon is the request itself,
    a perpendicular edge projection or a vertex. This holds for every
    component of the intersection. No action grid or trajectory is sampled.
    """
    rows = np.array([r for r, _ in lines], dtype=float)
    rhs = np.array([b for _, b in lines], dtype=float)
    edges = np.vstack((rows, np.eye(2), -np.eye(2)))
    i, j = np.triu_indices(len(edges), 1)
    det = edges[i, 0]*edges[j, 1] - edges[i, 1]*edges[j, 0]
    keep = np.abs(det) > 1.e-10
    i, j, det = i[keep], j[keep], det[keep]

    def solve(slack):
        b = np.r_[rhs-slack, [-1.]*4]
        vertices = np.column_stack((b[i]*edges[j, 1]-b[j]*edges[i, 1],
                                    edges[i, 0]*b[j]-edges[j, 0]*b[i])) / det[:, None]
        scale = (b-edges@raw) / np.maximum(1.e-12, (edges*edges).sum(axis=1))
        closest = raw + edges*scale[:, None]
        points = np.vstack((raw, closest, vertices))
        sides = (points@rows.T >= rhs-slack-1.e-8).reshape(len(points), -1, 2)
        ok = sides.any(axis=2).all(axis=1) & (np.abs(points) <= 1.+1.e-8).all(axis=1)
        if not ok.any():
            return None
        inside = points[ok]
        return inside[np.argmin(((inside-raw)**2).sum(axis=1))].clip(-1., 1.)

    best = solve(0.)
    if best is not None:
        return best, True
    # No common thrust pair works. Bisect the worst acceleration deficit,
    # keeping the actuator bounds hard. Report the unresolved constraint.
    lower = 0.
    upper = max(0., (rhs-rows@raw).reshape(-1, 2).min(axis=1).max())
    best = raw
    for _ in range(10):
        mid = (lower+upper)/2
        out = solve(mid)
        if out is None:
            lower = mid
        else:
            upper, best = mid, out
    return best, False


def _passes(command, lines, tol):
    return all(max(row@command-bound for row, bound in lines[k:k+2]) >= -tol
               for k in range(0, len(lines), 2))


class EncounterGuard(SafetyFilter):
    """Use only measured hull state, current and active target observations."""

    def _constraints(self, world, raw):
        state, n = world.state, world.n_usv
        active = world.active_target_ids
        pos = np.vstack((state[:, :2], world.target_pos[active]))
        vel = np.vstack((earth_velocity(state, world.current), world.target_vel[active]))
        i, j = np.triu_indices(len(pos), 1)
        keep = i < n
        i, j = i[keep], j[keep]
        p, v = pos[i]-pos[j], vel[i]-vel[j]
        d = np.maximum(np.linalg.norm(p, axis=1), 1.e-10)
        normal = p / d[:, None]
        closing = -(normal*v).sum(axis=1)
        safe, h = world.r_safe, self.horizon
        closest = np.clip(d*closing/np.maximum(1.e-10, (v*v).sum(axis=1)), 0., h)
        short = np.linalg.norm(p + closest[:, None]*v, axis=1)
        # Range-rate triggers in metres. Uncontrolled contacts require more
        # room than two cooperative vessels. Only h (at most 0.5 s) is used
        # for the acceleration approximation.
        avoid = (j >= n) & (d < safe+2.+3.*closing)
        avoid |= (j < n) & (d < safe+.55+1.35*closing)
        urgent = short <= safe+.1
        if not (avoid | urgent).any():
            return [], {}
        self.last_predicted_clearance = float(short.min())

        yaw, u, w, r = state[:, 2:].T
        c, s = np.cos(yaw), np.sin(yaw)
        rates = derivative(state, to_thrust(raw), world.current)
        ax, ay = rates[:, 3]-r*w, rates[:, 4]+r*u
        # Rigid-body acceleration in earth coordinates, affine in the two
        # normalized commands. Targets supply velocity only.
        base = np.zeros_like(pos)
        base[:n] = np.column_stack((c*ax-s*ay, s*ax+c*ay))
        gain = (TAU_MAX-TAU_MIN)/(2*MASS[0])*np.column_stack((c, s))
        base[:n] -= gain*raw.sum(axis=1)[:, None]
        moment_gain = HALF_BEAM*(TAU_MAX-TAU_MIN)/(2*MASS[2])
        yaw_bias = rates[:, 5]-moment_gain*(raw[:, 0]-raw[:, 1])
        direct, cones = [], {}
        # Highest priority first. Direct constraints are applied last,
        # from least to most urgent if several share the same hull.
        order = sorted(np.flatnonzero(avoid | urgent), key=lambda k: (not urgent[k], short[k]))
        for k in order:
            a, b = i[k], j[k]
            nr = normal[k]
            if urgent[k] or b < n:
                required = -2*(d[k]-safe-closing[k]*h)/(h*h)
                row = np.zeros_like(raw)
                row[a] = nr@gain[a]
                if b < n:
                    rate = 1.3
                    lateral = ((v[k]@v[k])-closing[k]**2)/d[k]
                    required = max(required, 2*rate*closing[k]-rate**2*(d[k]-safe-.4)-lateral)
                    row[b] = -nr@gain[b]
                direct.append((row.ravel(), required-nr@(base[a]-base[b])))
                continue

            # The two normals support the buffered circle. The steering
            # point lies 2 m along the hull, aft when backing. Its velocity
            # adds ell*r*left and acceleration ell*(r_dot*left-r²*forward).
            # During a near-stationary pivot the point can sweep faster than
            # the centre moves. Never count that rotation as escape speed.
            ell = 2. if u[a] >= -.4 else -2.
            if np.hypot(u[a], w[a]) < abs(ell*r[a]):
                ell = 0.
            forward = np.array([c[a], s[a]])
            left = np.array([-s[a], c[a]])
            tangent = np.array([-nr[1], nr[0]])
            cosine = min(1., (safe+1.25)/d[k])
            sine = np.sqrt(1.-cosine**2)
            for side in (1., -1.):
                direction = cosine*nr + sine*side*tangent
                lateral = ell*(direction@left)
                row = direction@gain[a] + lateral*moment_gain*np.array([1., -1.])
                # Require an outward speed reserve of 0.15 m/s at the
                # steering point. The physical collision circle is unchanged.
                rhs = (.15-direction@v[k])/h - direction@base[a]
                rhs -= lateral*(yaw_bias[a]+r[a]/h) - ell*r[a]**2*(direction@forward)
                cones.setdefault(a, []).append((row, rhs))
        return direct, cones

    def apply(self, world, action):
        raw = np.asarray(action, dtype=float)
        if raw.shape != (world.n_usv, 2) or not np.isfinite(raw).all():
            raise ValueError("Expected finite port and starboard commands")
        raw = np.clip(raw, -1., 1.)
        self.calls += 1
        self.last_mask = np.zeros(world.n_usv, dtype=bool)
        self.last_prediction_horizon = 0.
        self.last_prediction_feasible = self.last_predicted_clearance = None
        direct, cones = self._constraints(world, raw)
        if (all(_passes(raw[a], lines, 1.e-10) for a, lines in cones.items())
                and all(row@raw.ravel() >= bound-1.e-10 for row, bound in direct)):
            return raw
        self.risk_activations += 1
        self.last_prediction_horizon = self.horizon
        corrected = raw.copy()
        for a, lines in cones.items():
            if not _passes(raw[a], lines, 1.e-10):
                corrected[a], _ = nearest(raw[a], lines)
        u = corrected.ravel()
        for _ in range(4):
            for row, bound in reversed(direct):
                if row@u < bound-1.e-10:
                    u = project_box(u, row, bound)
            if all(row@u >= bound-1.e-8 for row, bound in direct):
                break
        result = u.reshape(raw.shape)
        # Recheck after hull-hull projection. The separate cone solutions
        # may no longer hold once the higher-priority layer has intervened.
        self.last_prediction_feasible = (
            all(row@u >= bound-1.e-8 for row, bound in direct)
            and all(_passes(result[a], lines, 1.e-8) for a, lines in cones.items()))
        self.infeasible_predictions += int(not self.last_prediction_feasible)
        self.last_mask = np.any(np.abs(result-raw) > 1.e-10, axis=1)
        self.interventions += int(self.last_mask.sum())
        return result


class EncounterWorld(World):
    """Guarded course-frame development with the usual physical event loop."""

    def __init__(self, scene, config=None):
        super().__init__(scene, config)
        if (scene["split"] not in ("train", "dev") or self.config.get("role_frame") != COURSE_FRAME
                or self.config.get("integrator") != "midpoint" or not self.config["safety_enabled"]):
            raise ValueError("Require guarded midpoint course development")
        self.config["safety_projection"] = VERSION
        self.safety_filter = EncounterGuard(self.config)
