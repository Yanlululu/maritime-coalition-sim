"""Planar water-relative Fossen model with constant earth-frame current.

The ARBoids WAM-V inertia/drag/thruster parameters are retained by default.
The integration and skew-symmetric Coriolis implementation are explicit task
adaptations, not a claim of bitwise equivalence to upstream WAMV.step.
No pose/velocity clipping, no action projection and no planner in this module.
"""
import numpy as np


def wrap(angle):
    return (angle+np.pi) % (2*np.pi)-np.pi


def rotate(body, yaw):
    c,s=np.cos(yaw),np.sin(yaw)
    return np.stack((c*body[...,0]-s*body[...,1], s*body[...,0]+c*body[...,1]),axis=-1)


def ground_velocity(state, current):
    return rotate(state[...,3:5],state[...,2])+current


def to_thrust(action, cfg):
    return cfg.thrust_min+(np.clip(action,-1.,1.)+1.)*.5*(cfg.thrust_max-cfg.thrust_min)


def to_action(thrust, cfg):
    return np.clip(2*(np.asarray(thrust)-cfg.thrust_min)/(cfg.thrust_max-cfg.thrust_min)-1,-1,1)


def derivative(state, thrust, current, cfg):
    u,v,r=state[...,3],state[...,4],state[...,5]
    mass=np.asarray(cfg.mass)
    cnu=np.stack((-mass[1]*v*r, mass[0]*u*r, (mass[1]-mass[0])*u*v),axis=-1)
    tau=np.stack((thrust[...,0]+thrust[...,1],np.zeros_like(u),cfg.half_beam*(thrust[...,0]-thrust[...,1])),axis=-1)
    nu=state[...,3:]
    acceleration=(tau-cnu-(np.asarray(cfg.linear_drag)+np.asarray(cfg.quadratic_drag)*np.abs(nu))*nu)/mass
    return np.concatenate((ground_velocity(state,current),r[...,None],acceleration),axis=-1)


def integrate(state, thrust, current, h, cfg):
    """RK4 with saturated input; collision monitoring sees substep chords."""
    thrust=np.clip(thrust,cfg.thrust_min,cfg.thrust_max)
    k1=derivative(state,thrust,current,cfg)
    k2=derivative(state+.5*h*k1,thrust,current,cfg)
    k3=derivative(state+.5*h*k2,thrust,current,cfg)
    k4=derivative(state+h*k3,thrust,current,cfg)
    result=state+h*(k1+2*k2+2*k3+k4)/6
    result[...,2]=wrap(result[...,2])
    if not np.isfinite(result).all(): raise FloatingPointError('Nonfinite marine dynamics')
    return result
