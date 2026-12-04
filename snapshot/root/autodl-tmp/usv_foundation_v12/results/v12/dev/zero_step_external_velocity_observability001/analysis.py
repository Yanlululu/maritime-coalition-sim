"""Synthetic instantaneous observation counterexamples; explicitly zero World.step."""
from pathlib import Path
from datetime import datetime,timezone
import copy,hashlib,json,os,sys
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[name]='1'
import numpy as np
PROJECT=Path('/root/autodl-tmp/usv_foundation_v12');sys.path.insert(0,str(PROJECT))
from env.world import World
from scheduling.base import ScheduleDecision
from control.features import observe
from control.guidance import fields
from control.sac import pack_observation
from control.observations import observation_spec

OUT=PROJECT/'results/v12/dev/zero_step_external_velocity_observability001'
if OUT.exists(): raise FileExistsError('Preserve an existing zero-step diagnostic')
source_path=PROJECT/'data/benchmarks_v12/dev/9_4/000.json'
raw=source_path.read_bytes();scene=json.loads(raw)
assert scene['split']=='dev' and scene['id']=='dev-9_4-29150000'
calls={'World.step':0}
class NoStepWorld(World):
    def step(self,*args,**kwargs):
        calls['World.step']+=1
        raise RuntimeError('Physics stepping is forbidden in this instantaneous diagnostic')

world=NoStepWorld(copy.deepcopy(scene))
world.apply_decision(ScheduleDecision(
    new_coalitions=[dict(target_id=0,members=[0,1,2]),dict(target_id=1,members=[3,4,5])],
    pending_order=[2,3],pending_coalitions={2:[0,1,2],3:[3,4,5]}))
crew=np.array([0,1,2]);outside=np.array([3,4,5,6,7,8]);other_targets=np.array([1,2,3])
external_boat=int(outside[np.argmin(np.linalg.norm(world.state[crew,None,:2]-world.state[outside,:2],axis=-1).min(axis=0))])
external_target=int(other_targets[np.argmin(np.linalg.norm(world.state[crew,None,:2]-world.target_pos[other_targets],axis=-1).min(axis=0))])

def normalize(value):
    if isinstance(value,np.ndarray): return {'dtype':value.dtype.str,'shape':list(value.shape),'sha256':hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
    if isinstance(value,np.generic): return normalize(value.item())
    if isinstance(value,np.random.Generator): return {'rng':normalize(value.bit_generator.state)}
    if isinstance(value,dict): return {str(k):normalize(v) for k,v in sorted(value.items(),key=lambda x:str(x[0]))}
    if isinstance(value,(tuple,list)): return [normalize(x) for x in value]
    if hasattr(value,'__dict__'): return {'class':type(value).__qualname__,'attributes':normalize(vars(value))}
    if isinstance(value,float) and not np.isfinite(value): return repr(value)
    return value

def byte_compare(a,b):
    a,b=np.ascontiguousarray(a),np.ascontiguousarray(b)
    equal=a.shape==b.shape and a.dtype==b.dtype and a.tobytes()==b.tobytes()
    return dict(equal_bytes=equal,shape=list(a.shape),dtype=a.dtype.str,
        before_sha256=hashlib.sha256(a.tobytes()).hexdigest(),after_sha256=hashlib.sha256(b.tobytes()).hexdigest(),
        changed_indices=np.argwhere(a!=b).tolist(),max_absolute_delta=float(np.max(np.abs(a.astype(float)-b.astype(float)))) if a.size else 0.)

states={};rows=[]
for kind in ('external_target_velocity','external_boat_velocity'):
    a=copy.deepcopy(world);b=copy.deepcopy(world)
    if kind=='external_target_velocity':
        before=b.target_vel[external_target].copy()
        b.target_vel[external_target]*=.5
        changed=dict(target_id=external_target,old_velocity=before.tolist(),new_velocity=b.target_vel[external_target].tolist(),
            target_heading_unchanged=True,operation='halve current velocity magnitude, preserve direction and all other stored fields')
        expected={'target_vel'}
    else:
        before=b.state[external_boat,3:5].copy()
        b.state[external_boat,3:5]+=np.array([.6,.2])
        changed=dict(vessel_id=external_boat,old_body_uv=before.tolist(),new_body_uv=b.state[external_boat,3:5].tolist(),
            pose_and_yaw_rate_unchanged=True,operation='add (0.6,0.2) m/s to external hull body (u,v) only')
        expected={'state'}
    differing=[k for k in a.__dict__ if normalize(a.__dict__[k])!=normalize(b.__dict__[k])]
    assert set(differing)==expected
    assert a.time==b.time==0 and a.physics_steps==b.physics_steps==0
    assert np.array_equal(a.state[crew],b.state[crew]) and np.array_equal(a.state[:,:3],b.state[:,:3])
    assert np.array_equal(a.target_pos,b.target_pos) and np.array_equal(a.target_heading,b.target_heading)
    modes={}
    for mode in ('fusion','sac'):
        oa,ob=observe(a,mode=mode),observe(b,mode=mode)
        pa,pb=pack_observation(oa),pack_observation(ob)
        members=[]
        for uid in crew:
            comparison={key:byte_compare(oa[key][uid],ob[key][uid]) for key in oa if isinstance(oa[key],np.ndarray)}
            members.append(dict(member_id=int(uid),observation_fields=comparison,
                all_numeric_observation_fields_byte_identical=all(c['equal_bytes'] for c in comparison.values()),
                packed=byte_compare(pa[uid],pb[uid])))
        modes[mode]=dict(spec=observation_spec(mode).metadata(),members=members)
        states[kind+'_'+mode+'_packed_A']=pa;states[kind+'_'+mode+'_packed_B']=pb
    fa,fb=fields(a),fields(b)
    boids=[dict(member_id=int(uid),action=byte_compare(fa['boids'][uid],fb['boids'][uid]),
                desired_velocity=byte_compare(fa['desired_velocity'][uid],fb['desired_velocity'][uid])) for uid in crew]
    for side,w in (('A',a),('B',b)):
        for field in ('state','target_pos','target_vel','target_heading','assignments','current','hold','gaps','valid_counts'):
            states[kind+'_'+side+'_'+field]=np.asarray(getattr(w,field))
    rows.append(dict(pair=kind,change=changed,differing_world_attributes=differing,
        own_crew_state_and_all_positions_byte_unchanged=True,time_A=a.time,time_B=b.time,
        physics_steps_A=a.physics_steps,physics_steps_B=b.physics_steps,
        observations=modes,boids_for_own_members=boids))
assert calls['World.step']==0 and world.time==0 and world.physics_steps==0
nearest_boat=[];nearest_target=[]
for uid in crew:
    distance=np.linalg.norm(world.state[:,:2]-world.state[uid,:2],axis=1);distance[uid]=np.inf
    nearest_boat.append(int(np.argmin(distance)))
    nearest_target.append(int(np.argmin(np.linalg.norm(world.target_pos-world.state[uid,:2],axis=1))))
source_files=['env/world.py','control/features.py','control/guidance.py','control/sac.py','control/observations.py','control/train.py']
result=dict(schema='v12-zero-step-observability-counterexample-v1',created_at_utc=datetime.now(timezone.utc).isoformat(),
    kind='synthetic instantaneous observation counterexample; not an empirical failure-cause experiment or a benchmark',
    dev_scene_id=scene['id'],dev_scene_path=str(source_path),dev_scene_sha256=hashlib.sha256(raw).hexdigest(),
    own_target=0,own_members=crew.tolist(),other_active_coalition=dict(target_id=1,members=[3,4,5]),
    external_selection='closest external entity to any own member by unchanged initial position; velocity-independent selection',
    chosen_external_boat=external_boat,chosen_external_target=external_target,
    nearest_any_boat_per_own_member=nearest_boat,nearest_any_target_per_own_member=nearest_target,
    World_step_calls=calls['World.step'],actor_calls=0,checkpoint_loads=0,physics_steps=0,
    pairs=rows,source_sha256={p:hashlib.sha256((PROJECT/p).read_bytes()).hexdigest() for p in source_files},
    limitations=['No claim that both synthetic velocity assignments are reachable from the fixed scene under the deterministic target law.',
        'No actor/critic evaluation, physical prediction, action execution, rollout, training, or checkpoint loading.',
        'Nearest-entity context only represents the selected nearest identity, not every external obstacle.',
        'Byte-identical fusion inputs show an instantaneous information limitation, not the cause of any measured collision.'])
OUT.mkdir()
(OUT/'analysis.py').write_text(globals()['ANALYSIS_SOURCE'],encoding='utf-8')
if globals().get('PREPARATION_FAILURE_SOURCE'):
    (OUT/'preparation_incomplete_plan_attempt.py').write_text(PREPARATION_FAILURE_SOURCE,encoding='utf-8')
    (OUT/'preparation_failure.json').write_text(json.dumps(dict(
        error='ConstraintViolation: INCOMPLETE_PLAN: The future plan must cover every remaining unstarted target.',
        stage='initial apply_decision before observation comparisons',World_step_calls=0,
        resolution='Only diagnostic harness was given pending_order and complete pending_coalitions; main code unchanged.'),indent=2)+'\n')
(OUT/'result.json').write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
np.savez_compressed(OUT/'synthetic_state_pairs.npz',**states)
manifest=dict(input_scene=dict(path=str(source_path),sha256=hashlib.sha256(raw).hexdigest()),
    source_sha256=result['source_sha256'],files=[dict(path=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(OUT.iterdir()) if p.is_file()],
    World_step_calls=0,actor_calls=0,checkpoint_loads=0,new_rollouts=0)
(OUT/'sha256_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(out=str(OUT),result=result,manifest_sha256=hashlib.sha256((OUT/'sha256_manifest.json').read_bytes()).hexdigest()),allow_nan=False))
