import json,torch
from pathlib import Path
from marine.world import World
from marine.lower import LowerPolicy
torch.set_num_threads(1)
torch.manual_seed(17)
actor=LowerPolicy(.1,-1/3)
results=[]
for mode in ['initial_sac']:
 for n in [3,4,5,6]:
  for seed in range(12001,12005):
   w=World(n,1,seed,horizon=120,agility=1)
   while not w.done:
    o=w.observation()
    w.step(o['boids'] if mode=='boids' else actor.act(o))
   row=dict(mode=mode,n=n,seed=seed,reason=w.reason,t=w.time,gap=w.gaps[0],valid=int(w.valid_counts[0]),min_dist=w.min_usv_distance)
   results.append(row)
   print(json.dumps(row),flush=True)
Path('results').mkdir(exist_ok=True)
Path('results/controller_development_safe_clearance.json').write_text(json.dumps(results,indent=2))
