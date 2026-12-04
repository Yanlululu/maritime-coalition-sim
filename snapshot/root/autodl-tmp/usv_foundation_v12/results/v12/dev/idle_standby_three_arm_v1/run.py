"""Execute the immutable, prewritten IDLE protocol on one CPU, dev only."""
from pathlib import Path
from types import MethodType
from datetime import datetime,timezone
import copy,hashlib,json,os,sys,time,traceback
os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1';os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
if hasattr(os,'sched_getaffinity'):os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
project=Path('/root/autodl-tmp/usv_foundation_v12');sys.path.insert(0,str(project))
from env.world import World
from env.geometry import swept_distance_sq
from control.controller import FusionController
from control.guidance import fields,velocity_to_thrust
from control.constants import thrust_to_action
from scheduling import GenericALNS,run_mission
from evaluate_foundation import _frame

root=project/'results/v12/dev/idle_standby_three_arm_v1'
protocol_path=root/'protocol.json';protocol=json.loads(protocol_path.read_text())
if (root/'started.json').exists():raise RuntimeError('Refusing to overwrite a started fixed-protocol experiment')
assert protocol['idle_relative_velocity']['coefficient']==1.
assert protocol['idle_relative_velocity']['denominator_floor_fraction_r_safe']==.25
assert protocol['scheduler_seed']==41 and protocol['alns_iterations']==16
old=project/'results/v12/dev/multi_interface_attempt002'
em=json.loads((old/'evaluation_manifest.json').read_text())
checkpoint=Path(em['definition']['method_checkpoints']['ARBoids']['41']['path'])
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==protocol['checkpoint_sha256']
dev=project/'data/benchmarks_v12/dev';manifest=json.loads((dev/'manifest.json').read_text());assert manifest['split']=='dev'
lookup={s['id']:s for g in manifest['groups'] for s in g['scenes']}
core={str(p.relative_to(project)):hashlib.sha256(p.read_bytes()).hexdigest()
      for folder in ('env','control','scheduling') for p in (project/folder).glob('*.py')}
started=dict(time_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
             source_sha256=core,torch_threads=torch.get_num_threads(),
             cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
             checkpoint_sha256=protocol['checkpoint_sha256'],formal_evaluation=False)
(root/'started.json').write_text(json.dumps(started,indent=2))
actor=FusionController(checkpoint,baseline='ARBoids',device='cpu',seed=41)
actor_state=copy.deepcopy(actor.save_state())

def encode(o):
    if isinstance(o,np.ndarray):return o.tolist()
    if isinstance(o,np.generic):return o.item()
    raise TypeError(type(o).__name__)

class StandbyArm:
    def __init__(self,arm):
        self.arm=arm;self.rows=[];self.idle_steps=0;self.changed_steps=0;self.velocity_triggers=0
        self.idle_ids=set();self.trigger_ids=set();self.calls=0
    def act(self,w):
        details=actor.action_details(w)
        result=details['action'].copy()
        idle=np.flatnonzero(w.assignments<0)
        original=result[idle].copy();extra=np.zeros((len(idle),2))
        if self.arm=='idle_rule':result[idle]=details['boids'][idle]
        elif self.arm=='idle_relative_velocity' and len(idle):
            guidance=fields(w);desired=guidance['desired_velocity'].copy();vel=w.boat_velocities()
            for local,i in enumerate(idle):
                other=np.flatnonzero(np.arange(w.n_usv)!=i)
                obstacle_pos=np.concatenate((w.state[other,:2],w.target_pos[w.active_target_ids]),axis=0)
                obstacle_vel=np.concatenate((vel[other],w.target_vel[w.active_target_ids]),axis=0)
                relative=w.state[i,:2]-obstacle_pos;distance=np.linalg.norm(relative,axis=1)
                normal=relative/np.maximum(distance[:,None],1e-12)
                closing=np.maximum(0.,-np.einsum('ij,ij->i',vel[i]-obstacle_vel,normal))
                speed=w.r_safe*closing/np.maximum(distance-w.r_safe,.25*w.r_safe)
                extra[local]=np.sum(normal*speed[:,None],axis=0)
                desired[i]+=extra[local]
            cap=float(w.config.get('boids_max_speed',2.2))
            norm=np.linalg.norm(desired[idle],axis=1)
            desired[idle]*=np.minimum(1.,cap/np.maximum(norm,1e-12))[:,None]
            result[idle]=thrust_to_action(velocity_to_thrust(w,desired))[idle]
        changed=np.any(abs(result[idle]-original)>1e-8,axis=1)
        trigger=np.linalg.norm(extra,axis=1)>1e-10
        self.idle_steps+=len(idle);self.changed_steps+=int(changed.sum());self.velocity_triggers+=int(trigger.sum())
        self.idle_ids.update(idle.tolist());self.trigger_ids.update(idle[trigger].tolist());self.calls+=1
        if len(idle):
            self.rows.append(dict(time=float(w.time),idle_ids=idle.tolist(),original_actor_blend=original.tolist(),
                                 chosen_pre_safety_action=result[idle].tolist(),original_theta=details['theta'][idle,0].tolist(),
                                 added_velocity=extra.tolist(),changed_mask=changed.tolist(),velocity_trigger_mask=trigger.tolist()))
        return result

def run_case(case,arm):
    scene_id=f"dev-{case['group']}-{case['scene_seed']}";entry=lookup[scene_id]
    scene_path=dev/entry['path'];scene_bytes=scene_path.read_bytes();scene=json.loads(scene_bytes)
    assert scene['split']=='dev' and hashlib.sha256(scene_bytes).hexdigest()==entry['sha256']
    w=World(scene);actor.restore_state(copy.deepcopy(actor_state));controller=StandbyArm(arm)
    scheduler=GenericALNS(seed=41,iterations=16)
    directory=root/scene_id/arm;directory.mkdir(parents=True)
    frames=[_frame(w)];events=[];pair_substeps=[]
    if case==protocol['primary_case']:
        def monitor(self,old_boats,old_targets):
            d=float(np.sqrt(swept_distance_sq(old_boats[8]-old_targets[0],self.state[8,:2]-self.target_pos[0])))
            pair_substeps.append([float(self.time),d,int(self.assignments[8])])
            return World._collision(self,old_boats,old_targets)
        w._collision=MethodType(monitor,w)
    wall=time.monotonic()
    mission=run_mission(w,controller,scheduler,event_callback=events.append,step_callback=lambda *_:frames.append(_frame(w)),raise_on_violation=True)
    wall=time.monotonic()-wall
    arrays={k:np.stack([f[k] for f in frames]) for k in frames[0]}
    arrays.update(r_safe=w.r_safe,r_min=w.r_min,r_max=w.r_max,phi_gap_max=w.phi_gap_max,T_hold=w.T_hold)
    np.savez_compressed(directory/'trajectory.npz',**arrays)
    (directory/'events.jsonl').write_text(''.join(json.dumps(e,default=encode)+'\n' for e in events))
    (directory/'idle_actions.jsonl').write_text(''.join(json.dumps(e)+'\n' for e in controller.rows))
    if pair_substeps:(directory/'usv8_target0_substeps.json').write_text(json.dumps(pair_substeps))
    exact=None
    if arm=='original':
        historical=old/'episodes'/case['group']/'GenericALNS'/'seed-41'/f'{scene_id}.npz'
        with np.load(historical,allow_pickle=False) as previous:
            exact={k:np.array_equal(previous[k],arrays[k]) for k in ('time','state','target_pos','target_vel','target_heading','assignments','hold','gaps','confirmed','raw_action','applied_action')}
        assert all(exact.values()),f'Original branch changed from prior dev evidence: {exact}'
    record=dict(scene_id=scene_id,scene_sha256=entry['sha256'],arm=arm,reason=w.reason,elapsed_s=float(w.time),
                safe_success=w.reason=='safe_success',confirmed=int(w.confirmed.sum()),n_targets=w.n_targets,n_usv=w.n_usv,
                completion_times=[float(x) if np.isfinite(x) else None for x in w.completion_times],
                minimum_global_distance_m=float(w.minimum_separation),last_collision=w.last_collision,
                physics_steps=w.physics_steps,control_calls=controller.calls,constraint_violations=len(mission.constraint_violations),
                idle_vessel_control_steps=controller.idle_steps,changed_idle_action_steps=controller.changed_steps,
                velocity_aware_trigger_steps=controller.velocity_triggers,idle_vessel_ids=sorted(controller.idle_ids),
                velocity_trigger_vessel_ids=sorted(controller.trigger_ids),
                safety_interventions=w.safety_filter.interventions,safety_infeasible_predictions=w.safety_filter.infeasible_predictions,
                reinforcement_count=sum(e['kind']=='task_reinforced' for e in events),
                wait_for_crew_count=sum(e['kind']=='wait_for_crew_started' for e in events),
                wall_seconds=wall,original_matches_historical_npz=exact,
                minimum_usv8_target0_m=min(x[1] for x in pair_substeps) if pair_substeps else None,
                min_usv8_target0_before_28p75_m=min(x[1] for x in pair_substeps if x[0]<=28.75) if pair_substeps else None)
    (directory/'result.json').write_text(json.dumps(record,indent=2,default=encode))
    print('RESULT',json.dumps(record,default=encode),flush=True)
    return record

results=[]
try:
    for arm in protocol['arms']:results.append(run_case(protocol['primary_case'],arm))
    gate=any(r['arm']!='original' and (r['safe_success'] or r['elapsed_s']>28.75) for r in results)
    (root/'primary_mechanism_gate.json').write_text(json.dumps({'passed':gate,'criterion':protocol['conditional_run_criterion']},indent=2))
    print('PRIMARY_MECHANISM_GATE',gate,flush=True)
    if gate:
        for case in protocol['conditional_confirmation_cases_in_order']:
            for arm in protocol['arms']:results.append(run_case(case,arm))
    summary=dict(schema='v12-idle-standby-three-arm-summary-v1',formal_evaluation=False,protocol_sha256=started['protocol_sha256'],
                 main_scene_triggered_confirmation=gate,results=results,
                 core_source_unchanged=all(hashlib.sha256((project/p).read_bytes()).hexdigest()==s for p,s in core.items()))
    (root/'summary.json').write_text(json.dumps(summary,indent=2,default=encode))
    print('FINISHED',str(root),flush=True)
except Exception:
    (root/'error.txt').write_text(traceback.format_exc())
    raise
