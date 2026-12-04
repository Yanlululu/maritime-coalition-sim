"""Describe measured update/insertion units; no causal or convergence claim."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
OUT=ROOT/'results/v12/dev/replay_ratio_readonly001';OUT.mkdir(exist_ok=True)
if any(OUT.iterdir()):raise FileExistsError('Only an empty output from the pre-output failed attempt may be retried')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=[]
for p in sorted((ROOT/'results/v12/main_training_attempt002').glob('*/summary.json')):
    x=json.loads(p.read_text());cp=p.parent/'config.json';c=json.loads(cp.read_text())
    n=x.get('replay_vessel_insertions',x['vessel_transitions']);u=x['SAC_updates']
    rows.append({'run':p.parent.name,'summary_sha256':sha(p),'config_sha256':sha(cp),
        'World_steps':x['step'],'RL_updates':u,'batch_size':c['batch_size'],'replay_insertions':n,
        'updates_per_replay_row':u/n,'sampled_rows_per_inserted_row':c['batch_size']*u/n,
        'BC_collection_rows_in_denominator':x.get('bc_env_steps',0)>0,'replay_capacity':c['capacity'],
        'update_every_World_steps':c['update_every'],'updates_per_event':c['updates_per_step']})
assert len(rows)==6
summary={'schema':'usv-replay-update-unit-audit-v1','at_utc':datetime.now(timezone.utc).isoformat(),
    'harness_sha256':sha(__file__),'World_steps_executed':0,'optimizer_updates_executed':0,'rows':rows,
    'interpretation':'The implemented ratio is explicit per physical World step, while Replay inserts one row per vessel. This is not itself a code bug. Greater update reuse is a hypothesis, not an established cause or automatic change.',
    'uniform_replay_limit':'sampled_rows/insertions is an aggregate mean budget, not a measured per-transition visit count or an independent-sample count',
    'primary_reference_context':[
        {'url':'https://raw.githubusercontent.com/google-deepmind/acme/master/acme/agents/jax/sac/config.py',
         'observed_config_values':{'n_step':1,'batch_size':256,'samples_per_insert':256,'max_replay_size':1000000},
         'limitation':'Official defaults do not prescribe optimal shared multi-vessel settings; no performance transfer claim.'},
        {'url':'https://spinningup.openai.com/en/latest/algorithms/sac.html',
         'observation':'The standard algorithm inserts one environment transition per replay record; the project inserts multiple vessel records per global step.'}],
    'main_training_changed':False,'new_experiment_launched':False,
    'execution_retry':'The first audit attempt failed before writing results because sha() expected Path but received __file__ as str; corrected here.'}
(OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
print(json.dumps({'rows':rows,'summary_sha256':sha(OUT/'summary.json'),'updates_executed':0,'new_experiment_launched':False}))
