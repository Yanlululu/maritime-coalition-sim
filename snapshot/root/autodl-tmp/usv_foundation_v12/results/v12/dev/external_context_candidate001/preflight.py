"""Zero-physics-step observational contracts and full-network compatibility."""
from pathlib import Path
from datetime import datetime,timezone
import os,json,hashlib,copy,ast
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/external_context_candidate001'
CODE=OUT/'code'
PARENT=ROOT/'results/v12/dev/fusion_actor_lr_stability_diagnostic001/parent/source_final400k.pt'
PARENT_SHA='539907c9186ae826260dd41e8df00ef9a0c285f0800ab7100fd543e96f77eebe'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
change=json.loads((CODE/'CHANGE.json').read_text())
assert set(change['changed'])=={'control/features.py','control/observations.py','control/sac.py'}
assert all(sha(CODE/k)==v for k,v in change['after'].items())
assert sha(PARENT)==PARENT_SHA
protocol={'at_utc':datetime.now(timezone.utc).isoformat(),'schema':'usv-external-context-zero-step-preflight-v1',
    'harness_sha256':sha(__file__),'change_sha256':sha(CODE/'CHANGE.json'),'parent_sha256':PARENT_SHA,
    'World_steps':0,'optimizer_updates':0,'frozen_scenes_modified':False,'training_started':False,
    'checks':['six train initial states: finite and explicit v3/v4/v5/pure contracts',
        'zero-augmented full Actor, both online critics and both target critics: initial action/Q equality',
        'counterfactual external velocities hidden by closer teammates/assigned target: v3/v4 alias, v5 differs',
        'no-external and all-idle candidate selection; confirmed foreign target omitted',
        'external helper reads no target-internal model and makes no forecast'],
    'rtol':1e-5,'atol':2e-6,'not_performance_evidence':True}
write(OUT/'protocol.json',protocol)
import sys;sys.path.insert(0,str(CODE))
import numpy as np,torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
from env.world import World
from control.features import observe,observable_external_kinematics,observable_obstacle_kinematics
from control.observations import LEGACY_FUSION_SCHEMA,NEAREST_FUSION_SCHEMA,FUSION_SCHEMA
from control.sac import LowerPolicy,TwinCritic,pack_observation
parent=torch.load(PARENT,map_location='cpu',weights_only=True)
construct=parent['training']['actor_config']
old_actor=LowerPolicy(**construct);old_actor.load_state_dict(parent['training']['actor']);old_actor.eval()
new_actor=LowerPolicy(**{**construct,'observation_schema':FUSION_SCHEMA})
def grow(state):
    state=copy.deepcopy(state)
    for k,v in list(state.items()):
        if k.endswith('observation.context.weight'):
            assert v.shape[1]==10
            state[k]=torch.cat((v,torch.zeros((v.shape[0],8),dtype=v.dtype)),dim=1)
    return state
new_actor.load_state_dict(grow(parent['training']['actor']));new_actor.eval()
critics=[]
for key in ('critic','target'):
    old=TwinCritic('fusion',LEGACY_FUSION_SCHEMA);old.load_state_dict(parent['training'][key]);old.eval()
    new=TwinCritic('fusion',FUSION_SCHEMA);new.load_state_dict(grow(parent['training'][key]));new.eval()
    critics.append((old,new))
cases=[]
for group in ('3_1','4_1','5_1','6_1','6_3','9_4'):
    path=ROOT/f'data/benchmarks_v12/train/{group}/000.json';w=World(json.loads(path.read_text()))
    observations={key:pack_observation(observe(w,mode='fusion',schema=schema)) for key,schema in
        [('legacy69',LEGACY_FUSION_SCHEMA),('nearest77',NEAREST_FUSION_SCHEMA),('external77',FUSION_SCHEMA)]}
    pure=pack_observation(observe(w,mode='sac'));assert pure.shape==(w.n_usv,67)
    assert all(np.isfinite(x).all() for x in (*observations.values(),pure))
    with torch.inference_mode():
        old_x=torch.from_numpy(observations['legacy69']);new_x=torch.from_numpy(observations['external77'])
        a,_=old_actor(old_x,deterministic=True,with_logprob=False);b,_=new_actor(new_x,deterministic=True,with_logprob=False)
        assert torch.allclose(a,b,rtol=1e-5,atol=2e-6)
        qdiff=[]
        for old,new in critics:
            qa=old(old_x,a);qb=new(new_x,b)
            for x,y in zip(qa,qb):
                assert torch.allclose(x,y,rtol=1e-5,atol=2e-6);qdiff.append(float((x-y).abs().max()))
    ext,ids=observable_external_kinematics(w)
    if w.n_targets==1:
        assert not ext.any() and np.all(ids['boat_ids']==-1) and np.all(ids['target_ids']==-1)
    else:
        assert np.all(ids['boat_ids']>=0) and np.all(ids['target_ids']>=0)
    cases.append({'group':group,'source_sha256':sha(path),'actor_max_abs_difference':float((a-b).abs().max()),
        'critic_and_target_max_abs_differences':qdiff,'pure_input_sha256':hashlib.sha256(pure.tobytes()).hexdigest()})
# A disclosed zero-step counterfactual, separate from all frozen files/outcomes.
scene=json.loads((ROOT/'data/benchmarks_v12/train/9_4/000.json').read_text());w=World(scene)
w.state[:,:]=0
w.state[:,:2]=[[0,0],[0,8],[8,0],[12,12],[22,12],[12,22],[45,45],[55,45],[45,55]]
w.target_pos[:]=[[0,16],[20,0],[80,80],[100,80]]
w.assignments[:]=[0,0,0,1,1,1,-1,-1,-1]
w._crews=[np.flatnonzero(w.assignments==j) for j in range(w.n_targets)]
for j,ids in enumerate(w._crews):
    if len(ids):w._initialize_config(j)
delta=w.state[:,None,:2]-w.state[None,:,:2];d=np.linalg.norm(delta,axis=2);np.fill_diagonal(d,np.inf)
assert d.min()>w.r_safe and np.linalg.norm(w.state[:,None,:2]-w.target_pos[None,:,:],axis=2).min()>w.r_safe
schemas=(LEGACY_FUSION_SCHEMA,NEAREST_FUSION_SCHEMA,FUSION_SCHEMA)
def focal():return {s:pack_observation(observe(w,mode='fusion',schema=s))[0].copy() for s in schemas}
base=focal();_,ids=observable_external_kinematics(w);assert ids['boat_ids'][0]==3 and ids['target_ids'][0]==1
w.state[3,3]=.5;boat=focal();w.state[3,3]=0
v=w.target_vel[1].copy();c,s=np.cos(.6),np.sin(.6)
w.target_vel[1]=[c*v[0]-s*v[1],s*v[0]+c*v[1]];target=focal();w.target_vel[1]=v
for changed in (boat,target):
    assert np.array_equal(base[LEGACY_FUSION_SCHEMA],changed[LEGACY_FUSION_SCHEMA])
    assert np.array_equal(base[NEAREST_FUSION_SCHEMA],changed[NEAREST_FUSION_SCHEMA])
    assert not np.array_equal(base[FUSION_SCHEMA],changed[FUSION_SCHEMA])
w.confirmed[1]=True
_,exited=observable_external_kinematics(w);assert np.all(exited['target_ids']!=1)
tree=ast.parse((CODE/'control/features.py').read_text())
helper=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='observable_external_kinematics')
attributes=sorted({x.attr for x in ast.walk(helper) if isinstance(x,ast.Attribute) and isinstance(x.value,ast.Name) and x.value.id=='world'})
assert set(attributes)<={'state','boat_velocities','assignments','confirmed','n_usv','target_pos','target_vel','radius'}
assert sha(PARENT)==PARENT_SHA and all(sha(CODE/k)==v for k,v in change['after'].items())
write(OUT/'summary.json',{'checks_passed':True,'cases':cases,'counterfactual_legacy_and_nearest_alias':True,
    'counterfactual_external_context_changes':True,'confirmed_foreign_target_excluded':True,'external_helper_world_attributes':attributes,
    'World_steps':0,'optimizer_updates':0,'main_deployed':False,'protocol_sha256':sha(OUT/'protocol.json'),
    'limitation':'Only nearest external hull and target are represented; secondary external threats remain omitted.'})
write(OUT/'ARTIFACTS_SHA256.json',{p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
print(json.dumps({'checks_passed':True,'summary_sha256':sha(OUT/'summary.json'),'World_steps':0,'optimizer_updates':0,'cases':cases}))
