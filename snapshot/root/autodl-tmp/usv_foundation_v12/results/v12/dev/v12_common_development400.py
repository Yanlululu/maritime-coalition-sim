from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,statistics
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/main_training_attempt003')
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
digest=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
prior=ROOT/'common_dev_300000_v2.json';records=json.loads(prior.read_text())['records']
item={'step':400000,'policies':{}};controller=[];all_mean=[]
for kind in ('validation','averaged_validation','multi_validation'):
    selected=[];identities=[]
    for seed in (41,73,109):
        path=ROOT/f'fusion_seed_{seed}/{kind}.jsonl'
        matches=[r for r in map(json.loads,path.read_text().splitlines()) if r.get('step')==400000]
        assert len(matches)==1
        row=matches[0]
        if kind!='multi_validation':
            cases=row['records'];assert len(cases)==row['episodes']==100
            safe=sum(r['reason']=='safe_success' for r in cases);collision=sum(r['reason'].endswith('collision') for r in cases)
            assert safe==row['successes'] and collision==row['collisions']
            assert all(r['terminal'] and r['L_agi']==1 for r in cases)
            identities.append(sorted((r['n_usv'],r['scenario_seed'],r['scenario_sha256']) for r in cases))
            selected.append(dict(seed=seed,episodes=100,safe_successes=safe,collisions=collision,timeouts=row['timeouts'],source=str(path),source_row_sha256=digest(row)))
            if kind=='averaged_validation':
                controller.append(dict(seed=seed,episode_mean_lambda=statistics.mean(r['fusion_weight_mean'] for r in cases),
                    mean_episode_temporal_lambda_SD=statistics.mean(r['fusion_weight_temporal_std_mean'] for r in cases)))
                all_mean.extend(cases)
        else:
            assert row['episodes']==sum(row['terminal_counts'].values())==32
            selected.append(dict(seed=seed,**{k:row[k] for k in ('episodes','safe_successes','collisions','confirmed_targets','constraint_violations','reinforcements','terminal_counts')},source=str(path),source_row_sha256=digest(row)))
    if identities:assert identities[0]==identities[1]==identities[2]
    fields=['episodes','safe_successes','collisions']
    if kind=='multi_validation':fields+=['confirmed_targets','constraint_violations','reinforcements']
    totals={k:sum(r[k] for r in selected) for k in fields}
    totals['timeouts']=totals['episodes']-totals['safe_successes']-totals['collisions']
    item['policies'][kind]=dict(totals=totals,seeds=selected)
records.append(item)
high=[]
for m in (3,4,5,6):
    rows=[r for r in all_mean if r['n_usv']==m and r['difficulty']=='high']
    good=[r for r in rows if r['reason']=='safe_success']
    high.append(dict(m=m,episodes=len(rows),safe=len(good),collisions=sum(r['reason'].endswith('collision') for r in rows),
        successful_mean_time_s=statistics.mean(r['elapsed_s'] for r in good) if good else None))
document=dict(schema='usv-common-development-milestones-v1',at_utc=datetime.now(timezone.utc).isoformat(),
    protocol_sha256=sha(ROOT/'protocol.json'),preceding_summary_sha256=sha(prior),harness_sha256=sha(__file__),
    records=records,controller_details_400k=dict(weights=controller,high_difficulty=high),
    formal_single_episodes=0,formal_multi_episodes=0,convergence_claim=False,
    interpretation='Same registered development populations at common training steps; retain later deterioration. High-tier24episodes/size are8shared cases across3seeds, not24independent scenes. No formal evaluation or acceptance substitution.')
out=ROOT/'common_dev_400000.json'
with out.open('x') as f:json.dump(document,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(dict(totals={k:v['totals'] for k,v in item['policies'].items()},controller_details=document['controller_details_400k'],summary_sha256=sha(out))))
