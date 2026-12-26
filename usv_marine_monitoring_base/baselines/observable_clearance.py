"""Development ablation for other-target encounters; the common guard is untouched."""
from __future__ import annotations
import numpy as np
from control.constants import thrust_to_action
from control.guidance import velocity_to_thrust
from scheduling.execution import ensure_fleet_execution_controller


class ExternalClearance:
    """A distinct controller, never reported under the raw actor's name.

    Apply a continuous lateral yielding response using current relative range
    and closing speed. Only active members facing an unassigned target can
    change. The original policy, common standby servo and 0.5 s safety
    projection keep their original observation and timing contracts.
    """
    version = "external-yield-dev-v1"

    def __init__(self, controller):
        self.base = ensure_fleet_execution_controller(controller)
        self.execution_policy = self.base.execution_policy
        self.overrides = 0

    def act(self, world):
        command = self.base.act(world).copy()
        ids = np.flatnonzero(world.assignments >= 0)
        active = world.active_target_ids
        if not len(ids) or len(active) < 2:
            return command
        rel = world.state[ids, None, :2] - world.target_pos[active]
        distance = np.linalg.norm(rel, axis=-1)
        normal = rel / np.maximum(distance[..., None], 1e-9)
        velocity = world.boat_velocities()
        dv = velocity[ids,None,:] - world.target_vel[active]
        closing = -(dv*normal).sum(axis=-1)
        tangent = np.stack([-normal[...,1],normal[...,0]], axis=-1)
        lateral = (dv*tangent).sum(axis=-1)
        safe = world.r_safe
        # A continuous weight in the 1.5 to 4 safety-radius band. Yield
        # toward the side already opening, clockwise at a head-on tie.
        wt = np.clip((4.*safe-distance)/(2.5*safe),0.,1.)
        wt *= np.clip((closing+.4)/.8,0.,1.)
        wt *= np.clip((safe*1.7 - distance*np.abs(lateral)/np.maximum(np.linalg.norm(dv,axis=-1),.01))
                      /(.7*safe),0.,1.)
        wt[world.assignments[ids,None] == active] = 0.
        if not wt.any():
            return command
        pick = np.argmax(wt,axis=1)
        selected = (np.arange(len(ids)),pick)
        weight = wt[selected][:,None]
        drift = np.where(lateral[selected][:,None] > 0., 1., -1.)
        desired = velocity.copy()
        desired[ids] = (world.target_vel[active[pick]] +
                        2.4*drift*tangent[selected] + .6*normal[selected])
        give_way = thrust_to_action(velocity_to_thrust(world,desired)).clip(-1.,1.)
        command[ids] = (1.-weight)*command[ids] + weight*give_way[ids]
        self.overrides += int((weight > 0).sum())
        return command
