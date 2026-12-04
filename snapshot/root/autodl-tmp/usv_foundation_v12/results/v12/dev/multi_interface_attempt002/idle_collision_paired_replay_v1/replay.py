"""One-CPU diagnostic: <=1 s continuations, frozen dev scene and checkpoint.

Only the isolated fallback class differs. No repository source is modified,
no target model is supplied to a controller, and no candidate paths are planned.
"""
from pathlib import Path
import copy,hashlib,json,os,pickle,sys,types
os.environ['OMP_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
if hasattr(os,'sched_getaffinity'):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
project=Path('/root/autodl-tmp/usv_foundation_v12')
sys.path.insert(0,str(project))
from env.world import World
from env.safety import SafetyFilter
from env.geometry import swept_distance_sq
from control.controller import FusionController

root=project/'results/v12/dev/multi_interface_attempt002'
out=root/'idle_collision_paired_replay_v1'
if out.exists():raise RuntimeError(f'Refusing to overwrite existing diagnosis: {out}')
out.mkdir()
source_script=sys.stdin if '__file__' not in globals() else None
recpath=root/'episodes/9_4/GenericALNS/seed-41/dev-9_4-29150000.json'
rec=json.loads(recpath.read_text())
events=[json.loads(s) for s in (root/rec['events']).read_text().splitlines()]
with np.load(root/rec['trajectory'],allow_pickle=False) as data:z={k:data[k] for k in data.files}
dev=project/'data/benchmarks_v12/dev'
manifest=json.loads((dev/'manifest.json').read_text());assert manifest['split']=='dev'
entry=next(s for g in manifest['groups'] for s in g['scenes'] if s['id']==rec['scene_id'])
raw_scene=(dev/entry['path']).read_bytes();assert hashlib.sha256(raw_scene).hexdigest()==rec['scene_sha256']
scene=json.loads(raw_scene);assert scene['split']=='dev'
em=json.loads((root/'evaluation_manifest.json').read_text())
checkpoint=Path(em['definition']['method_checkpoints']['ARBoids']['41']['path'])
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==rec['checkpoint_sha256']
controller=FusionController(checkpoint,baseline='ARBoids',device='cpu',seed=41)
world=World(scene,config=rec['effective_world_config'])
schedule=[e for e in events if e['kind']=='schedule']
done_schedule=set()
snapshots={};prefix_max_error={};prefix_bitidentical=True

def check_frame(w,k):
    errors={};equal=True
    for name in ('state','target_pos','target_vel','target_heading','assignments','hold','gaps','valid_counts',
                 'confirmed','status','status_since','release_time'):
        actual=np.asarray(getattr(w,name));expected=z[name][k]
        equal=equal and np.array_equal(actual,expected)
        if actual.dtype.kind in 'fiu':errors[name]=float(np.max(np.abs(actual-expected)))
    equal=equal and w.time==float(z['time'][k])
    errors['time']=abs(w.time-float(z['time'][k]))
    return equal,errors

for k in range(len(z['time'])):
    exact,errors=check_frame(world,k)
    prefix_bitidentical=prefix_bitidentical and exact
    for name,v in errors.items():prefix_max_error[name]=max(prefix_max_error.get(name,0.),v)
    if not exact:raise AssertionError(f'Prefix does not reproduce frozen NPZ at {world.time}: {errors}')
    if any(abs(world.time-t)<1e-8 for t in (23.,23.2)):
        t=round(world.time,1);snapshots[t]=world.save_state()
        with (out/f'exact_state_{t:.1f}.pkl').open('wb') as f:pickle.dump(snapshots[t],f,protocol=5)
    if world.time>23.2-1e-8:break
    for index,e in enumerate(schedule):
        if index not in done_schedule and abs(e['time']-world.time)<1e-8:
            world.apply_decision(e['decision']);done_schedule.add(index)
    world.step(z['raw_action'][k+1])
assert len(snapshots)==2
print('PREFIX',json.dumps({'bitidentical':prefix_bitidentical,'max_errors':prefix_max_error,'snapshots':sorted(snapshots)}),flush=True)

class RetainRawOnInfeasible(SafetyFilter):
    """One original projection call; infeasible result is discarded, not searched."""
    def apply(self,w,raw):
        before=self.interventions
        projected=super().apply(w,raw)
        self.last_attempted_projected=np.asarray(projected).copy()
        self.last_fallback=self.last_prediction_feasible is False
        if self.last_fallback:
            self.fallback_count=getattr(self,'fallback_count',0)+1
            self.interventions=before
            self.last_mask=np.zeros(w.n_usv,dtype=bool)
            return np.clip(np.asarray(raw,dtype=np.float64),-1.,1.)
        return projected

results=[]
for started in (23.,23.2):
    for variant in ('original','retain_raw_if_infeasible'):
        w=World(scene,config=rec['effective_world_config']);w.restore_state(snapshots[started])
        if variant!='original':
            replacement=RetainRawOnInfeasible(w.config)
            replacement.__dict__.update(copy.deepcopy(w.safety_filter.__dict__))
            replacement.fallback_count=0
            w.safety_filter=replacement
        # Reset only an audit accumulator, identical for both variants.
        w.minimum_separation=float('inf')
        substeps=[]
        def logged_collision(self,old_boats,old_targets):
            minimum=float(np.sqrt(swept_distance_sq(old_boats[8]-old_targets[0],self.state[8,:2]-self.target_pos[0])))
            substeps.append(dict(time=float(self.time),distance_8_0=minimum,
                                 state8=self.state[8].tolist(),target0=self.target_pos[0].tolist()))
            return World._collision(self,old_boats,old_targets)
        w._collision=types.MethodType(logged_collision,w)
        rows=[];max_raw_error=0.;same_states=True;max_state_error=0.;initial_physics=w.physics_steps
        while not w.done and w.time<started+1.-1e-10:
            before=float(w.time);details=controller.action_details(w);raw=details['action']
            k=int(np.argmin(abs(z['time']-before)))
            if variant=='original':
                assert abs(float(z['time'][k])-before)<1e-8
                max_raw_error=max(max_raw_error,float(np.max(abs(raw-z['raw_action'][k+1]))))
                assert np.allclose(raw,z['raw_action'][k+1],atol=1e-7,rtol=0.)
            yaw_before=float(w.state[8,2]);r_before=float(w.state[8,5])
            w.step(raw,max_dt=started+1.-w.time)
            if variant=='original':
                exact,errors=check_frame(w,k+1);same_states=same_states and exact
                max_state_error=max(max_state_error,max(errors.values()))
                assert max(errors.values())<1e-8,errors
            rows.append(dict(time=before,next_time=float(w.time),state8=w.state[8].tolist(),
                             target0=w.target_pos[0].tolist(),raw8=raw[8].tolist(),
                             applied8=w.last_action[8].tolist(),theta8=float(details['theta'][8,0]),
                             boids8=details['boids'][8].tolist(),infeasible=w.safety_filter.last_prediction_feasible is False,
                             retained_raw=bool(getattr(w.safety_filter,'last_fallback',False)),
                             yaw_before_deg=float(np.degrees(yaw_before)),yaw_after_deg=float(np.degrees(w.state[8,2])),
                             yaw_rate_before=r_before,yaw_rate_after=float(w.state[8,5]),
                             yaw_moment_Nm=float(1.25*(w.last_thrust[8,0]-w.last_thrust[8,1]))))
        result=dict(started_at_s=started,variant=variant,ended_at_s=float(w.time),elapsed_s=float(w.time-started),
                    reason=w.reason,collision=w.last_collision,minimum_global_distance_m=float(w.minimum_separation),
                    minimum_usv8_target0_distance_m=min(s['distance_8_0'] for s in substeps),
                    initial_yaw_deg=float(np.degrees(snapshots[started]['payload']['state'][8,2])),
                    final_yaw_deg=float(np.degrees(w.state[8,2])),physics_substeps=w.physics_steps-initial_physics,
                    horizon_s=w.safety_filter.horizon,raw_fallback_calls=sum(s['retained_raw'] for s in rows),
                    original_matches_npz_bitidentically=same_states if variant=='original' else None,
                    original_max_raw_error=max_raw_error if variant=='original' else None,
                    original_max_state_error=max_state_error if variant=='original' else None,
                    control_frames=rows,physical_substeps=substeps)
        results.append(result)
        print('BRANCH',json.dumps({k:v for k,v in result.items() if k not in ('control_frames','physical_substeps')}),flush=True)
        (out/f'{started:.1f}_{variant}.json').write_text(json.dumps(result,indent=2))
receipt=dict(schema='v12-single-dev-idle-collision-paired-replay-v1',formal_evaluation=False,
             cpu_affinity=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
             torch_threads=torch.get_num_threads(),episode_path=str(recpath),checkpoint_sha256=rec['checkpoint_sha256'],
             scene_sha256=rec['scene_sha256'],prefix_bitidentical=prefix_bitidentical,prefix_max_errors=prefix_max_error,
             core_source_sha256={p:hashlib.sha256((project/p).read_bytes()).hexdigest() for p in ('env/world.py','env/safety.py','env/dynamics.py','control/guidance.py','control/features.py','control/controller.py')},
             policy='same frozen deterministic ARBoids actor and closed-loop feedback in both branches',
             changed='only discard infeasible projected action and retain bounded raw action; no new trajectory candidate or longer horizon',
             results=results)
(out/'receipt.json').write_text(json.dumps(receipt,indent=2))
print('OUTPUT',str(out),flush=True)
