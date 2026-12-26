"""Candidate-conditioned execution-cost learning from complete physical groups.

Inputs contain observations and proposed pi/lambda only. Ground-truth futures
remain offline labels. Train/dev groups are source-seed disjoint. The estimator
is bound to one lower controller, execution profile, physical code and horizon.
Cost error, within-state ranking and true selection regret are reported together.
"""
from __future__ import annotations
import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from data.records import atomic_json, canonical_json, file_sha256
from .configurations import configuration_features, ranking_metrics, verify_group
from .evidence import new_run, source_receipt

MODEL_FORMAT = 'thesis-configuration-cost-v2'
FEATURE_SCHEMA = 'thesis-config-observation-v2'
EXECUTION_PARAMETERS = ('dt_sim','dt_control','dt_config','radius','r_min','r_max','r_safe',
    'phi_gap_max','T_hold','safety_prediction_horizon','safety_projection_margin','L_agi')


def pack_features(features, device='cpu'):
    """Pad entity sets; only the task token is positional, all sets are unordered."""
    if not features:
        raise ValueError('At least one candidate feature record is required')
    counts=[]
    for item in features:
        if item.get('schema') != FEATURE_SCHEMA:
            raise ValueError('Unknown feature semantics')
        m=len(item['member_tokens']); e=len(item['external_tokens']); t=len(item['external_target_tokens'])
        if not 3<=m<=6 or e>9 or t>11:
            raise ValueError('Unsupported fleet/entity size')
        for key,width,count in [('member_tokens',14,m),('external_tokens',14,e),('external_target_tokens',8,t)]:
            array=np.asarray(item[key],dtype=np.float32).reshape(count,width)
            if not np.isfinite(array).all():raise ValueError('Nonfinite observed features')
        if np.asarray(item['task_token']).shape!=(9,):raise ValueError('Expected nine physical task features')
        counts.append((m,e,t))
    batch=len(features); limits=np.max(counts,axis=0)
    result={}; masks=[]
    for j,(name,width) in enumerate([('member_tokens',14),('external_tokens',14),('external_target_tokens',8)]):
        values=np.zeros((batch,int(limits[j]),width),np.float32)
        mask=np.ones((batch,int(limits[j])),bool)
        for i,item in enumerate(features):
            count=counts[i][j]
            values[i,:count]=np.asarray(item[name],np.float32).reshape(count,width)
            mask[i,:count]=False
        result[name]=torch.as_tensor(values,device=device)
        masks.append(torch.as_tensor(mask,device=device))
    task=np.asarray([list(f['task_token'])+[m/6.,e/9.,t/11.] for f,(m,e,t) in zip(features,counts)],np.float32)
    if not np.isfinite(task).all():raise ValueError('Nonfinite task context')
    result['task_token']=torch.as_tensor(task,device=device)
    result['padding_mask']=torch.cat((torch.zeros((batch,1),dtype=torch.bool,device=device),*masks),dim=1)
    return result


class CostNetwork(nn.Module):
    def __init__(self, architecture='transformer', width=64, heads=4, layers=2):
        super().__init__()
        if architecture not in ('transformer','pooled_mlp') or width<8 or width%heads or layers<1:
            raise ValueError('Invalid model architecture')
        self.settings=dict(architecture=architecture,width=width,heads=heads,layers=layers)
        self.member=nn.Linear(14,width);self.external=nn.Linear(14,width)
        self.target=nn.Linear(8,width);self.task=nn.Linear(12,width)
        self.kind=nn.Parameter(torch.zeros(4,width))
        self.input_norm=nn.LayerNorm(width)
        if architecture=='transformer':
            layer=nn.TransformerEncoderLayer(width,heads,dim_feedforward=2*width,
                dropout=0.,activation='gelu',batch_first=True,norm_first=True)
            self.encoder=nn.TransformerEncoder(layer,layers,enable_nested_tensor=False)
        else:
            self.encoder=nn.Sequential(nn.Linear(width,2*width),nn.GELU(),nn.Linear(2*width,width))
        self.head=nn.Sequential(nn.Linear(2*width,width),nn.GELU(),nn.Linear(width,2))
        # Independent initialization of cloned encoder layers (no identical stack).
        for module in self.modules():
            if isinstance(module,nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:nn.init.zeros_(module.bias)
            elif isinstance(module,nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                if module.in_proj_bias is not None:nn.init.zeros_(module.in_proj_bias)
        nn.init.normal_(self.kind,std=.02)

    def forward(self, batch):
        tokens=torch.cat((self.task(batch['task_token'])[:,None]+self.kind[0],
            self.member(batch['member_tokens'])+self.kind[1],
            self.external(batch['external_tokens'])+self.kind[2],
            self.target(batch['external_target_tokens'])+self.kind[3]),dim=1)
        tokens=self.input_norm(tokens);mask=batch['padding_mask']
        encoded=(self.encoder(tokens,src_key_padding_mask=mask) if self.settings['architecture']=='transformer'
                 else self.encoder(tokens))
        valid=(~mask).unsqueeze(-1)
        pooled=(encoded*valid).sum(1)/valid.sum(1)
        output=self.head(torch.cat((encoded[:,0],pooled),dim=-1))
        return output[:,0],output[:,1]


def _physics_digest(files):
    relevant = {'scheduling/execution.py', 'thesis/controllers.py',
                'thesis/protocol.py', 'thesis/profiles.py'}
    subset={k:v for k,v in files.items() if k.startswith(('env/','control/')) or k in relevant}
    return hashlib.sha256(canonical_json(subset)).hexdigest()


def execution_settings(config):
    # Deadlines differ across source scenes and are explicit task features. All
    # remaining settings are fixed: a rule/safety override must invalidate a
    # trained surrogate even when someone leaves the profile name unchanged.
    return {k:v for k,v in config.items() if k not in
            {'horizon','batch_deadline','batch_start_time'}}



def load_collection(path, split):
    path=Path(path);outer=json.loads((path/'manifest.json').read_text())
    report=json.loads((path/'collection.json').read_text())
    if not report['complete'] or report['execution_errors']:
        raise ValueError('A complete accounted collection is required; partial data are not silently accepted')
    unsigned={k:v for k,v in outer.items() if k!='fingerprint'}
    if hashlib.sha256(canonical_json(unsigned)).hexdigest()!=outer['fingerprint']:
        raise ValueError('Collection manifest has changed')
    declared=outer['definition']['jobs']
    expected={job['id']:job for job in declared}
    actual=[item['id'] for item in report['states']]
    if (len(expected)!=len(declared) or len(actual)!=len(set(actual)) or set(actual)!=set(expected)
            or report['declared_attempts']!=len(declared) or report['attempts_accounted']!=len(declared)):
        raise ValueError('Collection does not account for every declared sampling attempt')
    rows=[];contracts=[];sources=set()
    for item in report['states']:
        directory=path/f"state-{item['id']:05d}"
        job=expected[item['id']]
        if not item['available']:
            unavailable=json.loads((directory/'unavailable.json').read_text())
            original_job={k:v for k,v in job.items() if k not in ('job_identity','source_sha256','resume')}
            if unavailable.get('job_identity')!=hashlib.sha256(canonical_json(original_job)).hexdigest():
                raise ValueError('Unavailable source attempt was replaced or lost')
            continue
        group=verify_group(directory)
        manifest=json.loads((directory/'manifest.json').read_text())
        definition=manifest['definition']
        if (definition['scene']!=job['scene'] or definition['checkpoint_sha256']!=job['checkpoint_sha256']
                or definition['horizon_s']!=job['horizon']):
            raise ValueError('A state group contradicts the declared source/controller/horizon')
        actual_result=json.loads((directory/'result.json').read_text())
        if actual_result!=item['result']:
            raise ValueError('Collection summary does not match its state-group receipt')
        if definition['split']!=split or not definition['research_eligible']:
            raise ValueError('Only the declared research train/dev split may be loaded')
        scene=definition['scene'];sources.add(int(scene['seed']))
        executed=definition['executed_config']
        contract={'feature_schema':FEATURE_SCHEMA,'horizon_s':definition['horizon_s'],
            'lower_checkpoint_sha256':definition['checkpoint_sha256'],
            'control_profile_sha256':executed.get('control_profile_sha256'),
            'task_protocol':executed.get('task_protocol'),
            'safety_guard_version':executed.get('safety_guard_version'),
            'physics_control_sha256':_physics_digest(manifest['files']),
            'feature_code_sha256':manifest['files']['thesis/configurations.py'],
            'execution_parameters':execution_settings(executed),
            'objective_scope':definition['objective_scope']}
        contracts.append(canonical_json(contract))
        rows.extend(group)
    if (len(rows)!=report['labels'] or len(contracts)!=report['labeled_states']
            or sum(not item['available'] for item in report['states'])!=report['unavailable_states']):
        raise ValueError('Collection row/state counts contradict their verified artifacts')
    if not rows or len(set(contracts))!=1:
        raise ValueError('The collection must contain one consistent physical/controller/horizon contract')
    if any(r['J']<0 or not math.isfinite(r['J']) for r in rows):
        raise ValueError('Execution costs must be finite and nonnegative')
    keys=[(r['state_id'],r['candidate_id']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate candidate labels')
    return rows,json.loads(contracts[0]),sources


def _predict(model,features,mean,scale,batch_size=256):
    values=[];risks=[]
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(features),batch_size):
            prediction,collision=model(pack_features(features[start:start+batch_size]))
            log_value=prediction.cpu().numpy()*scale+mean
            values.extend(np.maximum(0.,np.expm1(np.clip(log_value,-30.,25.))).tolist())
            risks.extend(collision.sigmoid().cpu().tolist())
    return np.asarray(values),np.asarray(risks)


def evaluate(model,rows,mean,scale):
    estimates,risk=_predict(model,[r['features'] for r in rows],mean,scale)
    groups=defaultdict(list)
    for i,row in enumerate(rows):groups[row['state_id']].append(i)
    reports=[]
    for state,ids in groups.items():
        record=ranking_metrics([rows[i] for i in ids],estimates[ids])
        record.update(state_id=state,group_key=rows[ids[0]]['group_key'],candidates=len(ids))
        reports.append(record)
    truth=np.asarray([r['J'] for r in rows]);bad=np.asarray([not r['collision_free_future'] for r in rows])
    regrets=np.asarray([r['selection_regret'] for r in reports])
    valid_accuracy=[r['pairwise_accuracy'] for r in reports if r['pairwise_accuracy'] is not None]
    return {'states':len(reports),'labels':len(rows),'rmse':float(np.sqrt(np.mean((truth-estimates)**2))),
        'log_cost_rmse':float(np.sqrt(np.mean((np.log1p(truth)-np.log1p(estimates))**2))),
        'mean_regret':float(regrets.mean()),'median_regret':float(np.median(regrets)),
        'p90_regret':float(np.quantile(regrets,.9)),
        'mean_state_pair_accuracy':float(np.mean(valid_accuracy)) if valid_accuracy else None,
        'selected_collision_free_fraction':float(np.mean([r['selected_collision_free_future'] for r in reports])),
        'auxiliary_collision_brier':float(np.mean((risk-bad)**2)),
        'collision_head_is_not_a_safety_certificate':True,'per_state':reports}


def train_cost(train_root,dev_root,out,*,architecture='transformer',epochs=40,seed=41,width=64):
    if epochs<1:raise ValueError('A positive training budget is required')
    train_rows,contract,train_sources=load_collection(train_root,'train')
    dev_rows,dev_contract,dev_sources=load_collection(dev_root,'dev')
    if contract!=dev_contract:raise ValueError('Train/dev controller, horizon or physics differ')
    if train_sources & dev_sources:raise ValueError('Source-scene leakage between train/dev')
    if len(train_sources)<2 or len(dev_sources)<2:raise ValueError('Multiple independent source states required')
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed)
    out=Path(out)
    manifest=new_run(out,{'experiment':'candidate-conditioned-cost-learning-v1','architecture':architecture,
        'epochs':epochs,'seed':seed,'contract':contract,'train_collection_sha256':file_sha256(Path(train_root)/'collection.json'),
        'dev_collection_sha256':file_sha256(Path(dev_root)/'collection.json'),
        'train_source_seeds':sorted(train_sources),'dev_source_seeds':sorted(dev_sources),
        'selection':'dev mean within-state regret, then log-cost RMSE; never eval',
        'loss':'normalized log1p cost Huber + 0.25 within-state pairwise + 0.1 collision BCE',
        'sampling':'uniform state groups, up to 32 sampled candidates per group; no outcome filtering',
        'formal_evaluation':False})
    model=CostNetwork(architecture,width);optimizer=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=1e-4)
    target=np.log1p([r['J'] for r in train_rows]);mean=float(np.mean(target));scale=max(float(np.std(target)),1e-3)
    groups=defaultdict(list)
    for i,row in enumerate(train_rows):groups[row['state_id']].append(i)
    group_rows=list(groups.values());best=None;history=[]
    steps_per_epoch=max(1,math.ceil(len(train_rows)/128))
    def checkpoint(epoch,inference):
        return {'format':MODEL_FORMAT,'model_settings':model.settings,'model':model.state_dict(),
            'mean_log_cost':mean,'std_log_cost':scale,'contract':contract,
            'epoch':epoch,'inference_only':inference,'optimizer':None if inference else optimizer.state_dict(),
            'run_fingerprint':manifest['fingerprint'],'torch_rng':None if inference else torch.get_rng_state(),
            'numpy_rng_json':None if inference else json.dumps(rng.bit_generator.state)}
    for epoch in range(1,epochs+1):
        model.train();losses=[]
        for _ in range(steps_per_epoch):
            ids=[];labels=[]
            for group_id in rng.choice(len(group_rows),min(4,len(group_rows)),replace=False):
                selected=rng.choice(group_rows[int(group_id)],min(32,len(group_rows[int(group_id)])),replace=False)
                ids.extend(selected.tolist());labels.extend([int(group_id)]*len(selected))
            z,collision=model(pack_features([train_rows[i]['features'] for i in ids]))
            truth=torch.as_tensor((target[ids]-mean)/scale,dtype=torch.float32)
            bad=torch.as_tensor([not train_rows[i]['collision_free_future'] for i in ids],dtype=torch.float32)
            g=torch.as_tensor(labels);same=(g[:,None]==g[None,:])
            signs=torch.sign(truth[:,None]-truth[None,:])
            pair=same & (signs!=0) & torch.triu(torch.ones_like(same),diagonal=1)
            rank=(F.softplus(-signs[pair]*(z[:,None]-z[None,:])[pair]).mean() if pair.any() else z.sum()*0.)
            loss=F.smooth_l1_loss(z,truth)+.25*rank+.1*F.binary_cross_entropy_with_logits(collision,bad)
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True);optimizer.step()
            losses.append(float(loss.detach()))
        validation=evaluate(model,dev_rows,mean,scale)
        score=(validation['mean_regret'],validation['log_cost_rmse'])
        improved=best is None or score<best
        if improved:
            best=score;torch.save(checkpoint(epoch,True),out/'best.pt')
            atomic_json(out/'best_validation.json',validation)
        summary={k:v for k,v in validation.items() if k!='per_state'}
        history.append({'epoch':epoch,'training_loss':float(np.mean(losses)),'selected':improved,**summary})
        atomic_json(out/'history.json',history)
        print(json.dumps(history[-1]),flush=True)
    torch.save(checkpoint(epochs,False),out/'last.pt')
    result={'training_status':'declared_budget_executed','selected_checkpoint_sha256':file_sha256(out/'best.pt'),
        'last_checkpoint_sha256':file_sha256(out/'last.pt'),'train_states':len(group_rows),'train_labels':len(train_rows),
        'dev_states':len({r['state_id'] for r in dev_rows}),'dev_labels':len(dev_rows),'contract':contract,
        'best_validation':json.loads((out/'best_validation.json').read_text()),'formal_evaluation':False,
        'generalization_to_formal_eval_not_measured':True}
    atomic_json(out/'training.json',result)
    return result


class CostSurrogate:
    """Inference model with explicit lower-policy/execution compatibility checks."""
    def __init__(self, checkpoint):
        self.path=Path(checkpoint);saved=torch.load(self.path,map_location='cpu',weights_only=True)
        if saved.get('format')!=MODEL_FORMAT:raise ValueError('Unknown cost-model format')
        self.contract=dict(saved['contract']);self.mean=float(saved['mean_log_cost']);self.scale=float(saved['std_log_cost'])
        if not math.isfinite(self.mean) or not math.isfinite(self.scale) or self.scale<=0:raise ValueError('Invalid cost scaling')
        with torch.random.fork_rng(devices=[]):self.model=CostNetwork(**saved['model_settings'])
        self.model.load_state_dict(saved['model']);self.model.eval()
        self.digest=file_sha256(self.path)
        runtime=source_receipt()['files']
        self.runtime_physics_digest=_physics_digest(runtime)
        if runtime['thesis/configurations.py'] != self.contract['feature_code_sha256']:
            raise ValueError('Feature extraction code differs from the label-generation contract')
        if self.runtime_physics_digest!=self.contract['physics_control_sha256']:
            raise ValueError('Physical/control code differs from that used for cost labels')

    def validate_context(self,world,lower_checkpoint_sha256):
        for key in ('control_profile_sha256','task_protocol','safety_guard_version'):
            if world.config.get(key)!=self.contract[key]:raise ValueError(f'Cost inference context mismatch: {key}')
        if execution_settings(world.config) != self.contract['execution_parameters']:
            raise ValueError('Geometry, integrator or guard parameters differ from the label-generation contract')
        if lower_checkpoint_sha256!=self.contract['lower_checkpoint_sha256']:
            raise ValueError('Cost estimates are for a different lower policy')

    def predict(self,world,candidates,*,target_id=0):
        features=[configuration_features(world,c,target_id) for c in candidates]
        values,_=_predict(self.model,features,self.mean,self.scale)
        return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train',type=Path,required=True);p.add_argument('--dev',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--architecture',choices=['transformer','pooled_mlp'],default='transformer')
    p.add_argument('--epochs',type=int,default=40);p.add_argument('--seed',type=int,default=41);p.add_argument('--width',type=int,default=64)
    a=p.parse_args();train_cost(a.train,a.dev,a.out,architecture=a.architecture,epochs=a.epochs,seed=a.seed,width=a.width)

if __name__=='__main__':main()
