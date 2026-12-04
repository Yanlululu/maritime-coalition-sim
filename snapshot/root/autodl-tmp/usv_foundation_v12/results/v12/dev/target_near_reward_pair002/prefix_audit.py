"""Check the paired physical prefix collected before the first RL update."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os
os.sched_setaffinity(0,{192})
os.environ.update(OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
import numpy as np
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/dev/target_near_reward_pair002')
OUT=ROOT/'prefix_causal_audit001'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(ROOT/'protocol.json')=='77346f0c250beabe39199339ae0d0b6407d4699ac5ec6a7c4490c7a3216971ed'
arms=('original_reward','target_near_cost')
for arm in arms:
    data=(ROOT/arm/'training.jsonl').read_bytes()
    lines=data.splitlines() if data.endswith(b'\n') else data.splitlines()[:-1]
    progress=[r for r in map(json.loads,lines) if r.get('event')=='progress']
    assert progress[-1]['local_step']>=5000,'Wait for two complete pre-update raw chunks'
assert json.loads((ROOT/arms[0]/'initial_identity.json').read_text())==json.loads((ROOT/arms[1]/'initial_identity.json').read_text())
results=[]
for chunk in (0,1):
    paths=[ROOT/arm/'raw'/f'{chunk:04d}.npz' for arm in arms]
    files=[sha(path) for path in paths]
    with np.load(paths[0]) as a,np.load(paths[1]) as b:
        assert set(a.files)==set(b.files)
        assert len(a['world_terminal'])==len(b['world_terminal'])==2000
        for key in a.files:
            if key!='rewards':assert np.array_equal(a[key],b[key]),(chunk,key)
        difference=a['rewards'].astype(np.float64)-b['rewards'].astype(np.float64)
        assert np.isfinite(difference).all() and difference.min()>=-5e-6 and difference.max()<=.400005
        results.append(dict(chunk=chunk,World_transitions=2000,vessel_rows=len(difference),
            changed_reward_vessel_rows=int(np.sum(difference>5e-6)),
            mean_reward_penalty=float(difference.mean()),max_reward_penalty=float(difference.max()),
            identical_fields=sorted(set(a.files)-{'rewards'}),
            files={arm:dict(path=str(path),sha256=digest) for arm,path,digest in zip(arms,paths,files)}))
        assert files==[sha(path) for path in paths]
assert sum(r['changed_reward_vessel_rows'] for r in results)>0
OUT.mkdir(exist_ok=False)
summary=dict(at_utc=datetime.now(timezone.utc).isoformat(),protocol_sha256=sha(ROOT/'protocol.json'),
    harness_sha256=sha(__file__),chunks=results,physical_prefix_World_transitions=4000,
    new_World_steps=0,new_optimizer_updates=0,passed=True,
    interpretation='The first4000 collected transitions precede the first fresh-Replay RL update. All saved states, successors, actions, assignments, scene/episode identities and terminal flags are bit-identical; only the bounded specified reward differs. Later trained behavior is allowed to diverge. This is not performance evidence.')
with (OUT/'summary.json').open('x') as f:json.dump(summary,f,indent=2,allow_nan=False);f.write('\n')
print(json.dumps(dict(passed=True,changed_reward_vessel_rows=sum(r['changed_reward_vessel_rows'] for r in results),
    physical_prefix_World_transitions=4000,summary_sha256=sha(OUT/'summary.json'))))
