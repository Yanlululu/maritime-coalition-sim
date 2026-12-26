"""Byte-level upstream acquisition audit and isolated, bounded native smoke runs.

Native smoke is not a paper-result reproduction. Upstream files are never edited.
Only a narrow NumPy scalar allowlist is admitted by torch's weights-only loader.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from data.records import atomic_json, file_sha256
from .evidence import new_run

PINS={'ARBoids':'67bfd8577c94b1e3a52deca4e77006eba1739c82',
      'HeteroMRTA':'db51e29535e34bcaa8cb75f70be3fd28b0027988'}

AR_SMOKE=r'''
import json,sys,torch,numpy as np
from types import SimpleNamespace
sys.path.insert(0,sys.argv[1]+'/train')
from policy.SAC import SAC
from policy.networks import ActorAdap
torch.set_num_threads(1);torch.manual_seed(81);np.random.seed(81)
cfg=SimpleNamespace(rl=SimpleNamespace(batch_size=16,GAMMA=.99,TAU=.005,learning_rate=.0003,hidden_dim=512))
agent=SAC(cfg,6,8,3,adaptive=True,device=torch.device('cpu'))
state=torch.randn(16,18)
action,logp=agent.actor(state)
assert action.shape==(16,3) and logp.shape==(16,1)
assert torch.isfinite(action).all() and torch.isfinite(logp).all()
assert torch.all((action[:,2]>=0)&(action[:,2]<=1))
first=agent.actor(state,True)[0];second=agent.actor(state,True)[0]
assert torch.equal(first,second)
class Buffer:
 def sample(self,batch_size,device):
  return state.to(device),action.detach().to(device),torch.zeros(16,1,device=device),state.to(device)+.01,torch.zeros(16,1,device=device)
before={k:v.clone() for k,v in agent.actor.state_dict().items()}
agent.learn(Buffer())
assert all(torch.isfinite(p).all() for p in agent.actor.parameters())
changed=sum(not torch.equal(before[k],v) for k,v in agent.actor.state_dict().items())
assert changed>0
print(json.dumps({'native_actor':'policy.networks.ActorAdap','observation_dim':18,'actor_parameters':sum(p.numel() for p in agent.actor.parameters()),'one_native_sac_update':True,'changed_tensors':changed,'adapter':'deterministic conditional on sampled decision','adapter_log_probability':False,'pretrained_weights_present':False,'paper_result_reproduced':False}))
'''
HETERO_SMOKE=r'''
import json,sys,torch,numpy as np,hashlib
from pathlib import Path
sys.path.insert(0,sys.argv[1])
from attention import AttentionNet
torch.set_num_threads(1);torch.manual_seed(81)
p=Path(sys.argv[1])/'model/save/checkpoint.pth'
assert hashlib.sha256(p.read_bytes()).hexdigest()=='7cb4ab4fdaea750e52132e65481024b1c123252221a70b0336f839abfe7ccf5a'
allowed={'numpy.dtype','numpy.core.multiarray.scalar'}
found=set(torch.serialization.get_unsafe_globals_in_checkpoint(p))
assert found<=allowed, found
scalar=np._core.multiarray.scalar if hasattr(np,'_core') else np.core.multiarray.scalar
with torch.serialization.safe_globals([np.dtype,(scalar,'numpy.core.multiarray.scalar'),type(np.dtype(np.float64)),type(np.dtype(np.float32))]):
 ckpt=torch.load(p,map_location='cpu',weights_only=True)
net=AttentionNet(11,15,128).eval()
net.load_state_dict(ckpt['best_model'],strict=True)
tasks=torch.rand(2,9,15);agents=torch.rand(2,15,11);mask=torch.zeros(2,9,dtype=torch.bool);mask[:,-1]=True
with torch.no_grad():
 p1,l1=net(tasks,agents,mask,torch.zeros(2,1,1,dtype=torch.int64))
 p2,l2=net(tasks,agents,mask,torch.zeros(2,1,1,dtype=torch.int64))
assert p1.shape==(2,9) and torch.isfinite(p1).all() and torch.isfinite(l1).all()
assert torch.allclose(p1.sum(-1),torch.ones(2)) and torch.all(p1[:,-1]==0)
assert torch.equal(p1,p2)
print(json.dumps({'native_network':'attention.AttentionNet','native_checkpoint_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'native_pretrained_best_model_loaded':True,'training_episode_in_checkpoint':int(ckpt['episode']),'parameter_count':sum(p.numel() for p in net.parameters()),'forward_finite_repeatable_and_masked':True,'task_adaptation_performance_tested':False,'paper_result_reproduced':False}))
'''

def verify_tree(root,manifest):
    if manifest['commit']!=PINS[manifest['name']]:
        raise ValueError('Unexpected upstream commit')
    if manifest['gitlinks'] or manifest['lfs_pointers']:
        raise ValueError('Unresolved nested or LFS content')
    count=total=0
    for row in manifest['files']:
        path=root/row['path']
        raw=os.fsencode(os.readlink(path)) if row['mode']=='120000' else path.read_bytes()
        git=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
        if len(raw)!=row['bytes'] or hashlib.sha256(raw).hexdigest()!=row['sha256'] or git!=row['git_blob_sha1']:
            raise ValueError('Changed upstream file: '+str(path))
        count+=1;total+=len(raw)
    return {'commit':manifest['commit'],'tree':manifest['tree'],'verified_files':count,'verified_bytes':total,'unresolved_dependencies':[]}


def audit(source_root,output):
    source_root=Path(source_root);output=Path(output)
    new_run(output,{'scope':'pinned source-byte audit and native module smoke; not full paper reproduction','pins':PINS})
    results={}
    for name,code in [('ARBoids',AR_SMOKE),('HeteroMRTA',HETERO_SMOKE)]:
        manifest=json.loads((source_root/f'{name}-manifest.json').read_text())
        item=verify_tree(source_root/name,manifest)
        proc=subprocess.run([sys.executable,'-c',code,str((source_root/name).resolve())],text=True,capture_output=True,timeout=60,
                            env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1'})
        (output/f'{name}.log').write_text(proc.stdout+'\n'+proc.stderr)
        item.update(exit_code=proc.returncode,log_sha256=file_sha256(output/f'{name}.log'))
        if proc.returncode==0:
            item['native_smoke']=json.loads(proc.stdout.splitlines()[-1])
        else:
            item['native_smoke']={'passed':False,'error':proc.stderr[-4000:]}
        results[name]=item
    # Existing vendored reference is checked against exact upstream bytes.
    base=Path(__file__).resolve().parents[1]/'baselines/attention_upstream'
    provenance=json.loads((base/'provenance.json').read_text())
    vendored={}
    for name,item in provenance['sources']['HeteroMRTA']['files'].items():
        expected=item['sha256']
        paths=[source_root/'HeteroMRTA'/name,base/'heteromrta'/name]
        # Directory name in the retained repository is explicit, not inferred if absent.
        if not paths[1].is_file():
            paths[1]=base/'HeteroMRTA'/name
        vendored[name]={'original':file_sha256(paths[0]),'vendored':file_sha256(paths[1]),'expected':expected}
        if any(v!=expected for v in vendored[name].values()):
            raise ValueError('Vendored HeteroMRTA source mismatch')
    report={'schema':'thesis-upstream-audit-v1','sources':results,'vendored_HeteroMRTA':vendored,
            'complete_acquisition':True,'native_smoke_passed':all(r['exit_code']==0 for r in results.values()),
            'full_paper_reproduction':False}
    atomic_json(output/'audit.json',report)
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--sources',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=audit(a.sources,a.out);print(json.dumps(r))
    if not r['native_smoke_passed']:raise SystemExit(1)

if __name__=='__main__':main()
