"""Measure role-reference movement in existing dev trajectories; no simulation."""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import hashlib
import json
import os

os.sched_setaffinity(0, {197})
os.nice(10)
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
OUT = ROOT/'results/v12/dev/reference_motion_audit001'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
# Straight, steady, water-relative full-thrust equilibrium from the fixed model.
stable_speed = (-100. + np.sqrt(100.**2 + 4.*150.*2000.)) / (2.*150.)
sources, rows = {}, []
assert not OUT.exists()
for seed in (41, 73, 109):
    directory = ROOT/f'results/v12/main_training_attempt003/fusion_seed_{seed}/multi_dev_000500000'
    manifest_path = directory/'evaluation_manifest.json'
    sources[str(manifest_path)] = sha(manifest_path)
    jobs = json.loads(manifest_path.read_text())['jobs']
    assert len(jobs) == 32
    for job in jobs:
        path = directory/job['record_path']
        record = json.loads(path.read_text())
        trajectory = directory/record['trajectory']
        sources[str(path)], sources[str(trajectory)] = sha(path), sha(trajectory)
        with np.load(trajectory, allow_pickle=False) as z:
            t, p, vel, heading = (z[k] for k in ('time','target_pos','target_vel','target_heading'))
            assignments, confirmed = z['assignments'], z['confirmed']
            current = np.asarray(job['scene']['current'], float)
            radius = float(record['effective_world_config']['radius'])
            dt = np.diff(t)
            assert (dt > 0).all()
            for target, spec in enumerate(job['scene']['targets']):
                angle = np.where(np.linalg.norm(vel[:,target], axis=1)>1.e-8,
                    np.arctan2(vel[:,target,1],vel[:,target,0]),heading[:,target])
                same = np.all((assignments[:-1]==target)==(assignments[1:]==target),axis=1)
                count = np.sum(assignments[:-1]==target,axis=1)
                for m in (3,4,5,6):
                    idx = np.flatnonzero(same & (count==m) & ~confirmed[:-1,target] & ~confirmed[1:,target])
                    if not len(idx):
                        continue
                    phase = angle[:,None] - 2.*np.pi*np.arange(m)/m
                    refs = p[:,target,None,:] + radius*np.stack((np.cos(phase),np.sin(phase)),axis=-1)
                    ref_velocity = np.diff(refs,axis=0)[idx]/dt[idx,None,None] - current
                    speed = np.linalg.norm(ref_velocity,axis=2)
                    any_above, all_above = np.any(speed>stable_speed,axis=1), np.all(speed>stable_speed,axis=1)
                    duration = float(dt[idx].sum())
                    rows.append(dict(seed=seed, scene_id=record['scene_id'], method=record['method'],
                        target_id=target, difficulty=spec['difficulty'], maneuver_mode=spec['mode'], m=m,
                        global_terminal=record['reason'], target_confirmed=bool(confirmed[-1,target]),
                        eligible_intervals=len(idx), eligible_duration_s=duration,
                        any_role_above_steady_speed_s=float(dt[idx][any_above].sum()),
                        all_roles_above_steady_speed_s=float(dt[idx][all_above].sum()),
                        mean_max_role_speed_mps=float(np.average(speed.max(axis=1),weights=dt[idx])),
                        max_role_speed_mps=float(speed.max()),
                        valid_three_duration_s=float(dt[idx][z['valid_counts'][:-1,target][idx]>=3].sum()),
                        positive_hold_duration_s=float(dt[idx][z['hold'][:-1,target][idx]>0].sum())))

groups = defaultdict(list)
for row in rows:
    groups[(row['difficulty'],row['m'])].append(row)
summaries = []
for (difficulty,m), subset in sorted(groups.items()):
    duration = sum(r['eligible_duration_s'] for r in subset)
    summaries.append(dict(difficulty=difficulty,m=m,task_segments=len(subset),
        eligible_duration_s=duration,
        any_role_above_steady_speed_fraction=sum(r['any_role_above_steady_speed_s'] for r in subset)/duration,
        all_roles_above_steady_speed_fraction=sum(r['all_roles_above_steady_speed_s'] for r in subset)/duration,
        mean_max_role_speed_mps=sum(r['mean_max_role_speed_mps']*r['eligible_duration_s'] for r in subset)/duration,
        max_role_speed_mps=max(r['max_role_speed_mps'] for r in subset),
        valid_three_fraction=sum(r['valid_three_duration_s'] for r in subset)/duration))
result = dict(schema='usv-recorded-role-reference-motion-v1',at_utc=datetime.now(timezone.utc).isoformat(),
    main_step=500000,episodes=96,steady_straight_water_speed_mps=float(stable_speed),
    summaries=summaries,records=rows,source_sha256=sources,harness_sha256=sha(__file__),
    World_steps=0,optimizer_updates=0,formal_evaluation=False,
    interpretation='Secant velocities of observable target-heading-aligned reference positions, not a controller forecast. Exact role tracking can demand more speed than straight steady full-thrust motion; actual ring confirmation does not require exact role tracking.',
    limitations='Correlated frames, repeated eight dev scenes across four schedulers and three seeds; duration-weighted description, no independent-sample uncertainty claim. Excludes crew changes and confirmation intervals. Straight equilibrium is a comparison scale, not a rigorous transient reachable-set bound. Does not establish that reference motion caused failure or that the task is infeasible. No dynamics, scenes, controller, safety, reward or deadlines changed.')
OUT.mkdir()
with (OUT/'summary.json').open('x') as f:
    json.dump(result,f,indent=2,allow_nan=False)
    f.write('\n')
print(json.dumps(dict(summary_sha256=sha(OUT/'summary.json'),summaries=summaries)))
