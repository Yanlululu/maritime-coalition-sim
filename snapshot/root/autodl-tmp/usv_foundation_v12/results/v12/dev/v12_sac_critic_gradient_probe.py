"""Fixed64-batch read-only diagnostic; no optimizer, rollout, or model selection."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,sys,time

ROOT=Path('/root/autodl-tmp/usv_foundation_v12')
RUN=ROOT/'results/v12/main_training_attempt002/sac_seed_41'
OUT=ROOT/'results/v12/dev/sac600k_critic_gradient_diagnostic001'
SEED=171203

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def write(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False);f.write('\n')

def main():
    OUT.mkdir(exist_ok=False)
    import psutil
    cgroup=Path('/sys/fs/cgroup')
    usage=lambda:int(dict(x.split() for x in (cgroup/'cpu.stat').read_text().splitlines())['usage_usec'])
    u,t=usage(),time.monotonic();busy=psutil.cpu_percent(interval=3,percpu=True);used=(usage()-u)/1e6/(time.monotonic()-t)
    affinity=os.sched_getaffinity(0);exclude={193,195,199,201,202,206}
    cpu=min((i for i in affinity if i>=192 and i not in exclude),key=lambda i:busy[i])
    ram=min(psutil.virtual_memory().available,int((cgroup/'memory.max').read_text())-int((cgroup/'memory.current').read_text()))
    resource={'used_cores':used,'probe_cores':1,'cpu':cpu,'host_busy_percent':busy[cpu],'RAM_headroom':ram}
    resource['admitted']=used+1<=18 and ram>=4*2**30 and busy[cpu]<=50
    write(OUT/'resource.json',resource)
    if not resource['admitted']:raise RuntimeError('No available diagnostic CPU/RAM budget')
    os.sched_setaffinity(0,{cpu})
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
    config=json.loads((RUN/'config.json').read_text())
    for rel,expected in config['training_source_sha256'].items():
        if sha(ROOT/rel)!=expected:raise ValueError('Main core changed')
    checkpoint=RUN/'lower.pt';checkpoint_sha=sha(checkpoint)
    protocol={'schema':'pure-sac-readonly-critic-gradient-v1','at_utc':datetime.now(timezone.utc).isoformat(),
        'checkpoint':str(checkpoint),'checkpoint_sha256':checkpoint_sha,'expected_step':600000,
        'analysis_random_seed':SEED,'batches':64,'vessel_rows_per_batch':256,'sampling':'uniform current retained Replay; with replacement',
        'optimizer_updates':0,'World_steps':0,'harness_sha256':sha(__file__),
        'hypothesis_screen':{'batch_gradient_clipping_fraction_min':.8,'terminal_squared_error_share_min':.8,'terminal_row_fraction_max':.02},
        'interpretation':'A screen for proposing a later stability experiment, never causal proof or release acceptance'}
    write(OUT/'protocol.json',protocol)
    sys.path.insert(0,str(ROOT))
    import numpy as np
    import torch
    from control.sac import SharedSAC,read_checkpoint
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    state=read_checkpoint(checkpoint)
    if state['step']!=600000 or state['imitation_updates'] or state['imitation_env_steps']:raise ValueError('Not the final pure main checkpoint')
    sac=SharedSAC(config);sac.restore(state['training'])
    rng=np.random.default_rng(SEED);torch.manual_seed(SEED)
    arrays=state['replay'];size=arrays['size']
    before={group:{k:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in getattr(sac,group).state_dict().items()}
            for group in ('actor','critic','target')}
    categories={name:{'rows':0,'squared_error_sum':0.0,'abs_error_sum':0.0} for name in ('all','terminal','nonterminal','large_negative_terminal','positive_terminal','current_valid3','current_hold')}
    rows=[];all_norms=[]
    for batch in range(64):
        indices=rng.integers(0,size,size=256)
        obs,joint,reward,nxt,terminal=[arrays[k][indices] for k in ('state','action','reward','successor','terminal')]
        with torch.no_grad():
            nj,decision_logp,_=sac.actor.sample_components(nxt)
            nq1,nq2=sac.target(nxt,nj)
            target=reward+sac.gamma*(1-terminal)*(torch.minimum(nq1,nq2)-sac.log_alpha.exp()*decision_logp)
        q1,q2=sac.critic(obs,joint);errors=(q1-target).square()+(q2-target).square();loss=errors.mean()
        sac.critic.zero_grad(set_to_none=True);loss.backward()
        norms={name:float(p.grad.detach().double().square().sum().sqrt()) for name,p in sac.critic.named_parameters()}
        norm=float(np.sqrt(sum(v*v for v in norms.values())));all_norms.append(norm)
        masks={'all':torch.ones(256,dtype=torch.bool),'terminal':terminal[:,0]>.5,'nonterminal':terminal[:,0]<.5,
            'large_negative_terminal':(terminal[:,0]>.5)&(reward[:,0]<-30),
            'positive_terminal':(terminal[:,0]>.5)&(reward[:,0]>0),'current_valid3':obs[:,11]>=.5,'current_hold':obs[:,12]>0}
        squared=errors.detach()[:,0];absolute=((q1-target).abs()+(q2-target).abs()).detach()[:,0]
        for name,mask in masks.items():
            categories[name]['rows']+=int(mask.sum());categories[name]['squared_error_sum']+=float(squared[mask].double().sum())
            categories[name]['abs_error_sum']+=float(absolute[mask].double().sum())
        rows.append({'batch':batch,'indices':indices.tolist(),'critic_loss':float(loss.detach()),'global_gradient_norm':norm,
            'clip_limit':sac.grad_clip,'would_clip':norm>sac.grad_clip,'clip_multiplier':min(1.0,sac.grad_clip/(norm+1e-6)),
            'parameter_gradient_norms':norms,'terminal_rows':int(masks['terminal'].sum()),
            'q_mean':float((.5*(q1+q2)).detach().mean()),'target_mean':float(target.mean()),
            'target_min':float(target.min()),'target_max':float(target.max())})
    after={group:{k:hashlib.sha256(v.detach().numpy().tobytes()).hexdigest() for k,v in getattr(sac,group).state_dict().items()}
            for group in ('actor','critic','target')}
    if before!=after or sha(checkpoint)!=checkpoint_sha:raise ValueError('Read-only model/checkpoint identity violated')
    total=categories['all']['squared_error_sum']
    for category in categories.values():
        category['row_fraction']=category['rows']/categories['all']['rows']
        category['squared_error_share']=category['squared_error_sum']/total if total else None
    screen={'at_least80pct_clipped':np.mean([r['would_clip'] for r in rows])>=.8,
        'at_least80pct_terminal_MSE':categories['terminal']['squared_error_share']>=.8,
        'at_most2pct_terminal_rows':categories['terminal']['row_fraction']<=.02}
    result={'complete':True,'actual_checkpoint_step':state['step'],'actual_updates':sac.updates,'BC_updates':0,
        'analysis_only':True,'World_steps':0,'optimizer_updates':0,'weights_unchanged':before==after,
        'gradient_clipping_fraction':float(np.mean([r['would_clip'] for r in rows])),
        'gradient_norm_quantiles':dict(zip(('min','p25','median','p75','max'),map(float,np.quantile(all_norms,[0,.25,.5,.75,1])))),
        'categories':categories,'hypothesis_conditions':{k:bool(v) for k,v in screen.items()},'hypothesis_screen_met':bool(all(screen.values())),
        'limitations':['Replay vessel rows are correlated and sampled with replacement, not independent task samples.',
            'The target uses one current stochastic next action per row, matching SAC; it is not a true long-horizon return.',
            'Negative/positive terminal categories use stored rewards, not absent physical terminal-reason labels.',
            'Gradient buffers were computed, but no optimizer step or deployed policy mutation occurred.'],
        'protocol_sha256':sha(OUT/'protocol.json')}
    write(OUT/'batches.json',rows);write(OUT/'summary.json',result)
    (OUT/'analysis.py').write_bytes(Path(__file__).read_bytes())
    write(OUT/'ARTIFACTS_SHA256.json',{p.name:sha(p) for p in sorted(OUT.iterdir()) if p.is_file()})
    print(json.dumps(result,allow_nan=False))

if __name__=='__main__':main()
