"""Read recorded precollision distances; no policy, target model or World steps."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os
os.sched_setaffinity(0, {193})
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import numpy as np

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
OUT = ROOT/'results/v12/dev/target_nearfield_feedback_audit001'
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
OUT.mkdir(exist_ok=False)
inputs, rows, summaries = {}, [], []
for step in (100000, 400000):
    source = ROOT/f'results/v12/main_training_attempt003/fusion_seed_41/multi_dev_{step:09d}'
    manifest_path = source/'evaluation_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    inputs[str(manifest_path)] = sha(manifest_path)
    step_rows = []
    for job in manifest['jobs']:
        path = source/job['record_path']
        record = json.loads(path.read_text())
        inputs[str(path)] = sha(path)
        if record['reason'] != 'target_collision':
            continue
        trajectory = source/record['trajectory']
        inputs[str(trajectory)] = sha(trajectory)
        collision = record['terminal_collision']
        i, j = collision['first'], collision['second']
        with np.load(trajectory, allow_pickle=False) as z:
            t = z['time']
            pos = z['state'][:, i, :2]
            distance = np.linalg.norm(z['target_pos'][:, j]-pos, axis=1)
            safe = float(z['r_safe'])
            minimum_ring = float(z['r_min'])
            before = np.arange(len(t)-1)
            last10 = before[t[before] >= t[-1]-10]
            nearest_hull = np.linalg.norm(z['state'][:, :, :2]-pos[:, None, :], axis=2)
            nearest_hull[:, i] = np.inf
            nearest_hull = nearest_hull.min(axis=1)
            # Entries and durations below are sampled boundaries, never exact swept crossings.
            entry = {}
            for threshold in (minimum_ring, 10., 8., safe+2.):
                starts = before[(distance[:-1] < threshold) & np.r_[True, distance[:-2] >= threshold]]
                k = int(starts[-1]) if len(starts) else None
                entry[str(threshold)] = None if k is None else dict(
                    time_s=float(t[k]), range_m=float(distance[k]),
                    sampled_entry_to_terminal_s=float(t[-1]-t[k]))
            assigned = int(z['assignments'][-2, i])
            row = dict(step=step, scene_id=record['scene_id'], method=record['method'],
                collision_time_s=float(t[-1]), vessel=i, target=j,
                relationship='assigned' if assigned == j else 'external',
                confirmed_before_collision=bool(z['confirmed'][-2,j]),
                sampled_last_entries=entry, last10s_control_boundaries=len(last10),
                target_inside_rmin_boundaries=int(np.sum(distance[last10] < minimum_ring)),
                target_inside_7m_boundaries=int(np.sum(distance[last10] < safe+2)),
                existing_hull_near_cost_active_boundaries=int(np.sum(nearest_hull[last10] < safe+2)),
                r_safe_m=safe, r_min_m=minimum_ring)
            rows.append(row); step_rows.append(row)
    summaries.append(dict(step=step, episodes=len(manifest['jobs']),
        target_collisions=len(step_rows), assigned=sum(r['relationship']=='assigned' for r in step_rows),
        external=sum(r['relationship']=='external' for r in step_rows),
        collision_boats_with_no_hull_near_cost_last10s=sum(r['existing_hull_near_cost_active_boundaries']==0 for r in step_rows),
        last_sampled_13m_entry_to_terminal_s=[r['sampled_last_entries']['13.0']['sampled_entry_to_terminal_s']
            for r in step_rows if r['sampled_last_entries']['13.0'] is not None]))
result = dict(schema='usv-recorded-nearfield-feedback-audit-v1', at_utc=datetime.now(timezone.utc).isoformat(),
    summaries=summaries, records=rows, sources_sha256=inputs, harness_sha256=sha(__file__),
    world_source_sha256=sha(ROOT/'env/world.py'), World_steps=0, optimizer_updates=0,
    interpretation='Source has hull-pair dense near cost and global terminal collision cost; no dense target-near term. These recorded precollision distances motivate a possible local-credit experiment, not a claim that a reward change improves safety.',
    limitations='One seed, repeated eight dev scenes under four schedulers, correlated control-frame samples. Distances are measured endpoints, not exact threshold crossings or braking feasibility. No training, physics, safety, deadline or gate changes.')
with (OUT/'summary.json').open('x') as f:
    json.dump(result,f,indent=2,allow_nan=False); f.write('\n')
print(json.dumps(dict(summaries=summaries, summary_sha256=sha(OUT/'summary.json'))))
