
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,sys,time,hashlib
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
sys.path.insert(0,sys.argv[1])
from control.sac import read_checkpoint
from control.controller import FusionController
from control.train import _factory
jobs=json.load(sys.stdin)
version=sys.argv[2];out=Path(sys.argv[3])
records=[]
for job in jobs:
    checkpoint=Path(job['checkpoint'])
    config=read_checkpoint(checkpoint)['config'];config['device']='cpu'
    world=_factory(config,np.random.default_rng(0),job['index'],job['step'],validation=True)['world']
    controller=FusionController(checkpoint=checkpoint if job['method']=='ARBoids' else None,
                                baseline=job['method'],device='cpu')
    times=[];trajectory=[];start=time.perf_counter()
    apply=world.safety_filter.apply
    def timed_apply(w,a):
        started=time.perf_counter();result=apply(w,a);times.append(time.perf_counter()-started);return result
    world.safety_filter.apply=timed_apply
    while not world.done:
        details=controller.action_details(world)
        trajectory.append((world.time,world.state.copy(),world.target_pos.copy(),details['action'].copy()))
        world.step(details['action'])
    saf=world.safety_filter
    record={'version':version,'method':job['method'],'checkpoint_step':job['step'],'validation_index':job['index'],
      'scene_seed':world.scene['seed'],'n_usv':world.n_usv,'difficulty':world.scene['design']['difficulty'],
      'target_mode':world.target_specs[0]['mode'],'terminal_reason':world.reason,'elapsed_s':float(world.time),
      'wall_s':time.perf_counter()-start,'hold_resets':world.hold_resets.tolist(),
      'safety_interventions':saf.interventions,'rejections':saf.rejections,'calls':saf.calls,
      'prediction_calls':getattr(saf,'prediction_calls',None),'predicted_candidates':getattr(saf,'predicted_candidates',None),
      'infeasible_predictions':getattr(saf,'infeasible_predictions',None),
      'mean_filter_ms':1000*float(np.mean(times)),'max_filter_ms':1000*float(np.max(times)),
      'minimum_separation_m':float(world.minimum_separation),
      'reference':job.get('reference'),
      'safety_source_sha256':hashlib.sha256((Path(sys.argv[1])/'env/safety.py').read_bytes()).hexdigest(),
      'scenario_source_sha256':hashlib.sha256((Path(sys.argv[1])/'env/scenarios.py').read_bytes()).hexdigest()}
    name=f"{version}_{job['method']}_{job['step']}_{world.scene['seed']}"
    (out/(name+'.json')).write_text(json.dumps(record,allow_nan=False,indent=2))
    np.savez_compressed(out/(name+'.npz'),time=np.array([x[0] for x in trajectory]),state=np.array([x[1] for x in trajectory]),
                        target_pos=np.array([x[2] for x in trajectory]),raw_action=np.array([x[3] for x in trajectory]))
    records.append(record);print(json.dumps(record),flush=True)
(out/(version+'_summary.json')).write_text(json.dumps(records,allow_nan=False,indent=2))
