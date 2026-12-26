"""Optional bounded-thrust clearance controller for development.

The frozen reactive filter remains available. This variant first limits
closing speed through a second-order distance inequality. It uses measured
velocity and the present hull derivative, without simulating target motion.
The physical collision radius, action box and integration steps are unchanged.
"""
import numpy as np

from .dynamics import MASS, TAU_MIN, TAU_MAX, derivative, earth_velocity, to_thrust
from .safety import SafetyFilter
from .world import COURSE_FRAME, World

VERSION = "course-clearance-rate-v2"


def project_box(x, row, bound):
    """Project onto one halfspace intersected with the actuator box.

    A clipped ordinary projection can leave positive slack to be recovered
    on the remaining free actuators. Recompute the multiplier after every
    saturation. Return a maximizer of the left side if the set is empty.
    """
    y = x.copy()
    free = np.flatnonzero(row)
    while len(free) and (gap := bound - row @ y) > 1.e-11:
        direction = row[free]
        update = y[free] + gap * direction / (direction @ direction)
        saturated = np.abs(update) >= 1.
        if not saturated.any():
            y[free] = update
            break
        y[free[saturated]] = np.sign(update[saturated])
        free = free[~saturated]
    return y


class CourseGuard(SafetyFilter):
    # Use the existing physical safety radius plus a control margin;
    # never enlarge the contact radius or shorten the measured time.
    reserve = 1.5
    rate = .8

    def _constraints(self, world, raw):
        state = world.state
        n = len(state)
        active = world.active_target_ids
        pos = np.vstack((state[:,:2],world.target_pos[active]))
        vel = np.vstack((earth_velocity(state,world.current),world.target_vel[active]))
        i,j = np.triu_indices(len(pos),1)
        keep = i<n
        i,j = i[keep],j[keep]
        p, v = pos[i]-pos[j],vel[i]-vel[j]
        d = np.maximum(np.linalg.norm(p,axis=1),1.e-10)
        normal = p/d[:,None]
        radial = (normal*v).sum(axis=1)
        radius = world.r_safe+self.reserve
        yaw,u,w,r = state[:,2:].T
        c,s = np.cos(yaw),np.sin(yaw)
        b = derivative(state,to_thrust(raw),world.current)
        ax,ay = b[:,3]-r*w,b[:,4]+r*u
        acceleration = np.zeros_like(pos)
        acceleration[:n] = np.column_stack((c*ax-s*ay,s*ax+c*ay))
        gain = (TAU_MAX-TAU_MIN)/(2*MASS[0])*np.column_stack((c,s))
        # Keep a constraint if even one command in the box could violate
        # it. A distance-only gate can miss acceleration from zero speed.
        forward = np.zeros_like(pos)
        forward[:n] = gain
        ai = (normal*forward[i]).sum(axis=1)
        aj = -(normal*forward[j]).sum(axis=1)
        base = acceleration.copy()
        base[:n] -= gain*raw.sum(axis=1)[:,None]
        free = (normal*(base[i]-base[j])).sum(axis=1)
        lateral = np.maximum(0.,(v*v).sum(axis=1)-radial**2)/d
        required = -2*self.rate*radial-self.rate**2*(d-radius)-lateral
        # Bound normal separation throughout the short interval, not
        # just its endpoint. The largest required constant acceleration
        # is at h or t=2*gap/closing. The guarantee is for this local
        # approximation only. Physical contacts still terminate the run.
        separation = d-world.r_safe
        gap = np.maximum(1.e-9, separation-np.minimum(.1, .5*separation))
        t = np.minimum(self.horizon, 2*gap/np.maximum(1.e-12,-radial))
        required = np.maximum(required, -2*(gap+radial*t)/(t*t))
        bound = required-free
        result = []
        for k in np.flatnonzero(bound > -2*(np.abs(ai)+np.abs(aj))):
            row = np.zeros_like(raw)
            row[i[k]] = ai[k]
            if j[k]<n:
                row[j[k]] = aj[k]
            result.append((row.ravel(),bound[k]))
        return result

    def apply(self,world,action):
        raw = np.asarray(action,dtype=float)
        if raw.shape!=(world.n_usv,2) or not np.isfinite(raw).all():
            raise ValueError("Expected finite port and starboard commands")
        raw=np.clip(raw,-1.,1.)
        self.calls+=1
        self.last_mask=np.zeros(world.n_usv,dtype=bool)
        self.last_prediction_horizon=0.
        self.last_prediction_feasible=self.last_predicted_clearance=None
        constraints=self._constraints(world,raw)
        u=raw.ravel()
        if all(row@u>=bound-1.e-10 for row,bound in constraints):
            return raw
        self.risk_activations+=1
        self.last_prediction_horizon=self.horizon
        # Multiple nearby contacts share actuators. Keep the smallest
        # worst residual if inconsistent halfspaces prevent convergence.
        def error(value):
            return max(bound-row@value for row,bound in constraints)
        best, slack = u, error(u)
        for _ in range(12):
            for row,bound in constraints:
                if row@u < bound-1.e-10:
                    u=project_box(u,row,bound)
            residual=error(u)
            if residual<slack:
                best,slack=u,residual
            if slack<=1.e-8 or len(constraints)==1:
                break
        self.last_prediction_feasible=bool(slack<=1.e-8)
        self.infeasible_predictions+=int(not self.last_prediction_feasible)
        result=best.reshape(raw.shape)
        self.last_mask=np.any(np.abs(result-raw)>1.e-10,axis=1)
        self.interventions+=int(self.last_mask.sum())
        return result


class GuardedWorld(World):
    """Distinct protocol: requires physically new follow-up for calibration."""

    def __init__(self,scene,config=None):
        super().__init__(scene,config)
        if (scene["split"] not in ("train","dev") or self.config.get("role_frame")!=COURSE_FRAME
                or self.config.get("integrator")!="midpoint" or not self.config["safety_enabled"]):
            raise ValueError("Require guarded midpoint course development")
        self.config["safety_projection"]=VERSION
        self.safety_filter=CourseGuard(self.config)
