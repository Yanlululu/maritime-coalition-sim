"""Basic observable ring guidance and shared-policy action execution.

No projected safety action, trajectory search or added predictive avoidance.
Idle stationkeeping is explicit, identical across methods, and is not RL data.
"""
from __future__ import annotations
import numpy as np
from .physics import rotate, to_action, to_thrust, wrap


def limit(x, maximum):
    return x*np.minimum(1.,maximum/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12))


def velocity_servo(world, desired):
    cfg=world.config; p,g=cfg.physics,cfg.guidance
    water=desired-world.current
    body=rotate(water,-world.state[:,2]); speed=np.linalg.norm(body,axis=1)
    error=np.where(speed>.02,np.arctan2(body[:,1],body[:,0]),0.)
    u,v,r=world.state[:,3:].T
    u_ref=speed*np.maximum(0.,np.cos(error))**2
    r_ref=np.clip(g.heading_gain*error,-g.yaw_rate_limit,g.yaw_rate_limit)
    fx=p.mass[0]*g.surge_gain*(u_ref-u)-p.mass[1]*v*r+(p.linear_drag[0]+p.quadratic_drag[0]*abs(u))*u
    moment=p.mass[2]*g.yaw_gain*(r_ref-r)+(p.mass[1]-p.mass[0])*u*v+(p.linear_drag[2]+p.quadratic_drag[2]*abs(r))*r
    return to_action(np.column_stack(((fx+moment/p.half_beam)/2,(fx-moment/p.half_beam)/2)),p)


def boids_actions(world):
    g,t=world.config.guidance,world.config.task
    pos=world.state[:,:2]; velocity=world.velocities(); desired=np.zeros_like(pos)
    delta=pos[:,None,:]-pos[None,:,:]; dist=np.linalg.norm(delta,axis=-1)
    valid=(dist>1e-9)&(dist<g.separation_range)
    strength=np.maximum(0.,1.-dist/g.separation_range)*valid
    separation=np.sum(delta/np.maximum(dist[...,None],1e-9)*strength[...,None],axis=1)*g.separation_gain
    for j in np.flatnonzero(~world.completed):
        ids=world.members(j)
        if not len(ids): continue
        relative=pos[ids]-world.targets[j,:2]
        radius=np.linalg.norm(relative,axis=1)
        normal=relative/np.maximum(radius[:,None],1e-9)
        tangent=np.column_stack((-normal[:,1],normal[:,0]))
        current_angle=np.arctan2(relative[:,1],relative[:,0])
        reference=world.reference_positions(j)-world.targets[j,:2]
        desired_angle=np.arctan2(reference[:,1],reference[:,0])
        # A ring requires radial convergence plus azimuth tracking. Straight-line
        # attraction to the opposite slot would cut through the target center.
        radial=-g.position_gain*(radius-t.reference_radius)[:,None]*normal
        angular=g.position_gain*t.reference_radius*wrap(desired_angle-current_angle)[:,None]*tangent
        desired[ids]=limit(world.target_velocity[j]+radial+angular,g.speed_limit)
        desired[ids]+=g.alignment_gain*(velocity[ids].mean(axis=0)-velocity[ids])
    # Simple distance-based separation is the Boids baseline, not a safety shield.
    desired+=separation
    active=np.flatnonzero(~world.completed)
    if len(active):
        rel=pos[:,None,:]-world.targets[None,active,:2]; d=np.linalg.norm(rel,axis=-1)
        repel=np.maximum(0.,1.-d/(t.target_clearance+4.))
        desired+=g.separation_gain*np.sum(rel/np.maximum(d[...,None],1e-9)*repel[...,None],axis=1)
    return velocity_servo(world,limit(desired,g.speed_limit))


def idle_actions(world):
    desired=np.zeros((world.n,2))
    if world.config.task.idle_mode=='coast':
        return to_action(np.zeros_like(desired),world.config.physics)
    desired=limit(.1*(world.anchors-world.state[:,:2]),world.config.guidance.speed_limit)
    return velocity_servo(world,desired)


def execute_policy(world, agent=None, *, mode='boids', explore=False, rng=None, random_actions=False):
    from .observation import observe
    if mode not in ('boids','sac','residual','fusion'): raise ValueError('Unknown marine controller')
    active=world.assignment>=0
    base=boids_actions(world) if mode!='sac' else None
    observation=observe(world,mode,base)
    if mode=='boids':
        action=base.copy(); joint=np.zeros((world.n,2)); weight=np.zeros(world.n)
    else:
        if agent is None: raise ValueError('A learned controller requires an explicit agent')
        if random_actions:
            if rng is None: raise ValueError('Exploration needs its training RNG')
            joint=rng.uniform(-1,1,(world.n,3 if mode=='fusion' else 2)).astype(np.float32)
            if mode=='fusion': joint[:,2]=(joint[:,2]+1)*.5
        else: joint=agent.choose_action(observation,deterministic=not explore)
        if mode=='sac': weight=np.ones(world.n); action=joint[:,:2].copy()
        elif mode=='residual':
            weight=np.ones(world.n)  # residual coefficient; not a convex mixing fraction
            action=to_action(to_thrust(base,world.config.physics)+to_thrust(joint[:,:2],world.config.physics),world.config.physics)
        else:
            joint=joint.copy()
            if explore and not random_actions:
                joint[:,2]=np.clip(joint[:,2]+rng.uniform(-world.config.learning.lambda_noise,world.config.learning.lambda_noise,world.n),0,1)
            fixed=np.isfinite(world.fixed_lambda)
            joint[fixed,2]=world.fixed_lambda[fixed]
            weight=joint[:,2].copy(); action=(1-weight[:,None])*base+weight[:,None]*joint[:,:2]
    standby=idle_actions(world)
    action[~active]=standby[~active]
    return {'action':np.clip(action,-1,1),'joint':joint,'observation':observation,
            'weight':weight,'idle_override':~active,'boids':base}
