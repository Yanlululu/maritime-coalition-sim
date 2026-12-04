from pathlib import Path
from collections import defaultdict
import hashlib, json, statistics
from datetime import datetime, timezone
root=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/main_training_attempt003')
all_rows=[];weights=[];source_rows=[]
for seed in (41,73,109):
    point=next(r for r in map(json.loads,(root/f'fusion_seed_{seed}/averaged_validation.jsonl').read_text().splitlines()) if r['step']==300000)
    rows=point['records'];assert len(rows)==100
    source_rows.append(dict(seed=seed,source=f'fusion_seed_{seed}/averaged_validation.jsonl',step=300000,
        source_row_sha256=hashlib.sha256(json.dumps(point,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()))
    weights.append(dict(seed=seed,episode_mean_lambda=statistics.mean(r['fusion_weight_mean'] for r in rows),
        mean_episode_temporal_lambda_SD=statistics.mean(r['fusion_weight_temporal_std_mean'] for r in rows)))
    all_rows.extend(rows)
strata=defaultdict(list)
for row in all_rows:
    strata[(row['n_usv'],row['difficulty'])].append(row)
result=dict(step=300000,formal_evaluation=False,weights=weights,
    strata=[dict(m=k[0],difficulty=k[1],episodes=len(v),safe=sum(r['reason']=='safe_success' for r in v),
        collisions=sum(r['reason'].endswith('collision') for r in v),
        successful_mean_time_s=statistics.mean([r['elapsed_s'] for r in v if r['reason']=='safe_success']) if any(r['reason']=='safe_success' for r in v) else None)
        for k,v in sorted(strata.items())],sources=source_rows,
    at_utc=datetime.now(timezone.utc).isoformat(),harness_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    interpretation='Development only:24 high-tier episodes per size are8shared cases across3trained seeds, not24independent scenarios. No final gate or convergence claim. Time means are success-conditioned and may compare different successful subsets.')
out=root/'common_dev_300000_controller_details.json'
with out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(dict(weights=weights,strata=result['strata'],summary_sha256=hashlib.sha256(out.read_bytes()).hexdigest())))
