"""Read retained development trajectories only; no World/policy/target model."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,math,os,csv
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
SOURCE=ROOT/'results/v12/dev/context_mission_paired001/legacy69/dev_000000'
OUT=ROOT/'results/v12/dev/reference_motion_diagnostic002'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
    with p.open('x') as f:json.dump(x,f,indent=2,allow_nan=False);f.write('\n')
def stats(x):
    return {'n':len(x),'mean':float(np.mean(x)) if x else None,'median':float(np.median(x)) if x else None}
OUT.mkdir(exist_ok=True)
if {p.name for p in OUT.iterdir()}!={'harness.py'}:raise FileExistsError('Use fresh diagnostic directory with only the staged harness')
manifest=json.loads((SOURCE/'evaluation_manifest.json').read_text())
jobs=[j for j in manifest['jobs'] if j['mode']=='single']
assert len(jobs)==100
protocol={'at_utc':datetime.now(timezone.utc).isoformat(),'schema':'usv-observed-reference-motion-readonly-v1',
    'source':'original fusion73@400k initial paired-study dev trajectories','source_manifest_sha256':sha(SOURCE/'evaluation_manifest.json'),
    'cases':100,'World_steps':0,'optimizer_updates':0,'source_mutations':False,
    'formal_evaluation':False,'causal_claim':False,
    'calculation':'heading finite differences from observed target velocity; reference velocity = observed velocity + radius * observed heading rate * role tangent',
    'reference_limit':'exact steady straight maximum surge from existing drag and thrust bounds, plus current-speed triangle bound; not a general hull reachability proof',
    'interpretation':'rigid reference tracking demand; geometric ring completion does not require exact instantaneous slot tracking',
    'collision_window':'last <=5s before actual collision; endpoints and finite differences are diagnostic samples, not the continuous collision判据',
    'harness_sha256':sha(__file__)}
write(OUT/'protocol.json',protocol)
records=[];source_hashes={}
for job in jobs:
    p=SOURCE/job['record_path'];r=json.loads(p.read_text());q=SOURCE/r['trajectory']
    source_hashes[str(p.relative_to(SOURCE))]=sha(p);source_hashes[str(q.relative_to(SOURCE))]=sha(q)
    z=np.load(q,allow_pickle=False);t=z['time'];dt=np.diff(t);valid_dt=dt>0
    assert valid_dt.all()
    s=job['scene'];m=int(s['n_usv']);spec=s['targets'][0]
    pos=z['target_pos'][:,0];vel=z['target_vel'][:,0]
    heading=np.where(np.linalg.norm(vel,axis=1)>1e-8,np.arctan2(vel[:,1],vel[:,0]),z['target_heading'][:,0])
    heading=np.unwrap(heading);omega=np.diff(heading)/dt
    radius=float(s.get('config',{}).get('radius',16.0))
    phi=heading[:-1,None]-2*np.pi*np.arange(m)[None,:]/m
    tangent=np.stack((-np.sin(phi),np.cos(phi)),axis=-1)
    v_ref=vel[:-1,None,:]+radius*omega[:,None,None]*tangent
    demand=np.linalg.norm(v_ref,axis=-1)
    current=np.asarray(s.get('current',[0.,0.]),dtype=float)
    if current.shape!=(2,):raise ValueError('Unexpected current schema')
    # 2*1000 N = 100u + 150u^2 from unchanged Fossen surge drag.
    steady=(-100+math.sqrt(100**2+4*150*2000))/(2*150)
    upper=steady+float(np.linalg.norm(current))
    dist=np.linalg.norm(z['state'][:,:,:2]-pos[:,None,:],axis=-1)
    resident=(dist>=float(z['r_min']))&(dist<=float(z['r_max']))
    demand_frac=float(np.sum(dt[:,None]*(demand>upper))/(dt.sum()*m))
    boids_frac=float(np.sum(dt[:,None]*(demand>2.2))/(dt.sum()*m))
    row={'scenario_id':s['id'],'n_usv':m,'difficulty':spec['difficulty'],'target_mode':spec['mode'],'reason':r['reason'],
        'elapsed_s':float(t[-1]),'required_slot_speed_exceeds_straight_bound_fraction':demand_frac,
        'required_slot_speed_exceeds_boids_cap_fraction':boids_frac,'required_slot_speed_p95':float(np.quantile(demand,.95)),
        'observed_target_speed_mean':float(np.average(np.linalg.norm(vel[:-1],axis=1),weights=dt)),
        'observed_heading_rate_abs_mean':float(np.average(np.abs(omega),weights=dt)),
        'annular_resident_vessel_time_fraction':float(np.sum(dt[:,None]*resident[:-1])/(dt.sum()*m)),
        'at_least3_valid_time_fraction':float(np.sum(dt*(resident[:-1].sum(axis=1)>=3))/dt.sum()),
        'max_hold_s':float(z['hold'][:,0].max()),'hold_resets':int(z['hold_reset_counts'][-1,0]),
        'safety_intervention_fraction':float(np.mean(np.any(np.abs(z['applied_action'][1:]-z['raw_action'][1:])>1e-8,axis=2))),
        'collision_diagnostics':None}
    c=r.get('terminal_collision')
    if c:
        k=int(c['first']);state=z['state'];yaw=state[:,k,2];u=state[:,k,3];v=state[:,k,4]
        va=np.column_stack((u*np.cos(yaw)-v*np.sin(yaw),u*np.sin(yaw)+v*np.cos(yaw)))+current
        pa=state[:,k,:2]
        if c['reason']=='target_collision':pb=pos;vb=vel
        else:
            l=int(c['second']);yb=state[:,l,2];ub=state[:,l,3];vb0=state[:,l,4]
            pb=state[:,l,:2];vb=np.column_stack((ub*np.cos(yb)-vb0*np.sin(yb),ub*np.sin(yb)+vb0*np.cos(yb)))+current
        delta=pa-pb;distance=np.linalg.norm(delta,axis=1)
        closing=-np.sum(delta*(va-vb),axis=1)/np.maximum(distance,1e-9)
        window=(t>=t[-1]-5)&(t<t[-1]);last_pre=max(0,len(t)-2)
        row['collision_diagnostics']={'recorded_physical_min_distance':c['distance'],
            'preterminal_range':float(distance[last_pre]),'preterminal_closing_speed':float(closing[last_pre]),
            'window_samples':int(window.sum()),'max_positive_closing_speed':float(max(0.,closing[window].max())) if window.any() else None,
            'seconds_sampled_inside8m':float(np.sum(dt*(distance[:-1]<8)*(t[:-1]>=t[-1]-5))),
            'seconds_sampled_closing_before8m':float(np.sum(dt*(distance[:-1]>=8)*(closing[:-1]>0)*(t[:-1]>=t[-1]-5)))}
    records.append(row)
write(OUT/'episodes.json',records)
metrics=('required_slot_speed_exceeds_straight_bound_fraction','required_slot_speed_exceeds_boids_cap_fraction',
    'annular_resident_vessel_time_fraction','at_least3_valid_time_fraction','max_hold_s','hold_resets','safety_intervention_fraction')
summary={'protocol_sha256':sha(OUT/'protocol.json'),'episodes':len(records),'World_steps':0,'optimizer_updates':0,
    'by_size_and_difficulty':{},'by_terminal':{},'not_causal_or_release_evidence':True}
for m in range(3,7):
    for d in ('low','medium','high'):
        rows=[r for r in records if r['n_usv']==m and r['difficulty']==d]
        summary['by_size_and_difficulty'][f'{m}:{d}']={'episodes':len(rows),'safe':sum(r['reason']=='safe_success' for r in rows),
            **{k:stats([r[k] for r in rows]) for k in metrics}}
for reason in sorted(set(r['reason'] for r in records)):
    rows=[r for r in records if r['reason']==reason]
    summary['by_terminal'][reason]={'episodes':len(rows),**{k:stats([r[k] for r in rows]) for k in metrics}}
write(OUT/'summary.json',summary);write(OUT/'SOURCE_SHA256.json',source_hashes)
write(OUT/'ARTIFACTS_SHA256.json',{p.name:sha(p) for p in OUT.iterdir() if p.is_file()})
print(json.dumps({'summary_sha256':sha(OUT/'summary.json'),'episodes':len(records),'by_terminal':summary['by_terminal'],
    'collision_diagnostics':[{'id':r['scenario_id'],**r['collision_diagnostics']} for r in records if r['collision_diagnostics']]}))
