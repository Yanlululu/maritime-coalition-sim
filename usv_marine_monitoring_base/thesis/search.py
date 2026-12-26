"""Bounded mixed pi/lambda search and observation-only execution screening.

Search comparison uses a learned cost, never simulator future labels. The
separate offline evaluator is explicitly an oracle diagnostic. Shared covariance
is estimated from within-matching residuals in one coalition size; role alignment
and a boat-index ablation are separate modes. No claim of performance superiority
is implied by implementing these mechanisms.
"""
from __future__ import annotations
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass
import itertools
import math
from time import perf_counter
import numpy as np
from control.matching import top_k_matchings
from control.rollout import RolloutCost
from data.records import file_sha256
from scheduling.execution import ensure_fleet_execution_controller
from .configurations import Candidate


def to_roles(values, pi):
    p=np.asarray(pi)
    if p.ndim!=1 or p.dtype.kind not in 'iu' or sorted(p.tolist())!=list(range(len(p))):
        raise ValueError('A complete integer member-to-role permutation is required')
    if np.asarray(values).shape[-1]!=len(p):raise ValueError('Parameter dimensions differ from the matching')
    return np.asarray(values)[...,np.argsort(p)]


def to_members(values, pi):
    p=np.asarray(pi)
    to_roles(values,pi)  # common validity check
    return np.asarray(values)[...,p]


def regularize_covariance(matrix, minimum_std):
    matrix=.5*(np.asarray(matrix,float)+np.asarray(matrix,float).T)
    if matrix.ndim!=2 or matrix.shape[0]!=matrix.shape[1] or not np.isfinite(matrix).all():
        raise ValueError('A finite square covariance is required')
    eigenvalue,eigenvector=np.linalg.eigh(matrix)
    return (eigenvector*np.maximum(eigenvalue,minimum_std**2))@eigenvector.T


@dataclass(frozen=True)
class SearchSettings:
    population: int = 48
    iterations: int = 4
    top_k: int = 6
    elite_fraction: float = .25
    smoothing: float = .65
    initial_std: float = .25
    minimum_std: float = .04
    mode: str = 'correlated_roles'

    def __post_init__(self):
        if self.mode not in ('independent','correlated_roles','correlated_members'):
            raise ValueError('Unknown covariance mode')
        if min(self.population,self.iterations,self.top_k)<1 or self.top_k<2 or self.population<3*self.top_k+2:
            raise ValueError('The population must accommodate deterministic seeds and all matchings')
        if not 0<self.elite_fraction<=1 or not 0<self.smoothing<=1:
            raise ValueError('Invalid CEM fractions')
        if not 0<self.minimum_std<=self.initial_std<=.5:
            raise ValueError('Invalid bounded-parameter dispersion')


class MixedCEM:
    def __init__(self, settings=None, seed=41):
        self.settings=settings or SearchSettings()
        self.rng=np.random.default_rng(seed)
        self.warm={}

    def save_state(self):
        return {'rng':deepcopy(self.rng.bit_generator.state),'warm':deepcopy(self.warm)}

    def restore_state(self,state):
        self.rng.bit_generator.state=deepcopy(state['rng']);self.warm=deepcopy(state['warm'])

    def search(self,world,evaluator,*,target_id=0,current_lambdas=None):
        start=perf_counter();settings=self.settings
        members=tuple(int(i) for i in world._crews[target_id]);m=len(members)
        if not 3<=m<=6 or world.confirmed[target_id]:raise ValueError('Search requires an active 3..6 member task')
        current_pi=tuple(world.coalition_configs[target_id]['pi'])
        current_lambdas=world.coalition_configs[target_id].get('lambdas') if current_lambdas is None else current_lambdas
        if current_lambdas is None:current_lambdas=[.5]*m
        incumbent=Candidate(current_pi,tuple(current_lambdas))
        permutations=(list(itertools.permutations(range(m))) if m==3 else
            [tuple(r['pi']) for r in top_k_matchings(world,target_id,k=settings.top_k)])
        k=len(permutations)
        if settings.population < 3*k+2:
            raise ValueError('Population cannot hold the actual matching seeds and incumbents')
        key=(int(target_id),members,settings.mode)
        previous=self.warm.get(key,{})
        centers=np.asarray([previous.get('centers',{}).get(pi,incumbent.lambdas) for pi in permutations],float)
        covariance=np.asarray(previous.get('covariance',np.eye(m)*settings.initial_std**2),float)
        variances=np.asarray([previous.get('variances',{}).get(pi,np.full(m,settings.initial_std**2)) for pi in permutations],float)
        probability=np.asarray([previous.get('probabilities',{}).get(pi,1/k) for pi in permutations],float)
        probability/=probability.sum()
        archive={};history=[];best=incumbent;clipped=0;prediction_batches=0
        def evaluate(candidates):
            nonlocal prediction_batches
            fresh={c.identity:c for c in candidates if c.identity not in archive}
            if fresh:
                items=list(fresh.values());values=np.asarray(evaluator.predict(world,items,target_id=target_id),float)
                if values.shape!=(len(items),) or not np.isfinite(values).all():
                    raise ValueError('The evaluator must return one finite cost per complete configuration')
                archive.update({c.identity:(c,float(value)) for c,value in zip(items,values)})
                prediction_batches+=1
            return np.asarray([archive[c.identity][1] for c in candidates])
        for iteration in range(settings.iterations):
            candidates=[];which=[]
            if iteration==0:
                for j,pi in enumerate(permutations):
                    for value in (0.,.5,1.):
                        candidates.append(Candidate(pi,tuple([value]*m)));which.append(j)
            for candidate in (incumbent,best):
                if candidate.identity not in {c.identity for c in candidates}:
                    candidates.append(candidate);which.append(permutations.index(candidate.pi))
            while len(candidates)<settings.population:
                j=int(self.rng.choice(k,p=probability));pi=permutations[j]
                if settings.mode=='independent':
                    sample=centers[j]+self.rng.normal(size=m)*np.sqrt(variances[j])
                else:
                    noise=self.rng.multivariate_normal(np.zeros(m),covariance)
                    sample=centers[j]+(to_members(noise,pi) if settings.mode=='correlated_roles' else noise)
                clipped+=int(np.any((sample<0)|(sample>1)))
                # Mathematical [0,1] search bounds, not a trained Adapter band.
                sample=np.clip(sample,0.,1.)
                candidates.append(Candidate(pi,tuple(sample)));which.append(j)
            values=evaluate(candidates)
            order=sorted(range(len(candidates)),key=lambda i:(values[i],candidates[i].identity))
            elite=order[:max(2,math.ceil(settings.elite_fraction*len(candidates)))]
            best=candidates[order[0]]
            assigned=np.asarray(which);samples=np.asarray([c.lambdas for c in candidates])
            empirical=centers.copy();residuals=[];counts=np.zeros(k)
            for j,pi in enumerate(permutations):
                indices=[i for i in elite if assigned[i]==j]
                if not indices:continue
                counts[j]=len(indices);empirical[j]=samples[indices].mean(0)
                differences=samples[indices]-empirical[j]
                residuals.extend(to_roles(differences,pi) if settings.mode=='correlated_roles' else differences)
                variance=np.mean(differences**2,axis=0)
                variances[j]=(1-settings.smoothing)*variances[j]+settings.smoothing*variance
            centers=(1-settings.smoothing)*centers+settings.smoothing*empirical
            variances=np.maximum(variances,settings.minimum_std**2)
            if settings.mode!='independent':
                matrix=np.asarray(residuals)
                estimated=matrix.T@matrix/max(1,len(matrix))
                covariance=regularize_covariance((1-settings.smoothing)*covariance+settings.smoothing*estimated,settings.minimum_std)
            updated=counts/counts.sum()
            probability=(1-settings.smoothing)*probability+settings.smoothing*updated
            probability=np.maximum(probability,.02/k);probability/=probability.sum()
            history.append({'iteration':iteration,'best_predicted_cost':float(values[order[0]]),
                'matching_probabilities':probability.tolist(),'centers_member_order':centers.tolist(),
                'shared_covariance':covariance.tolist() if settings.mode!='independent' else None})
        ranked=sorted(archive.values(),key=lambda item:(item[1],item[0].identity))
        self.warm[key]={'centers':{pi:centers[j].copy() for j,pi in enumerate(permutations)},
            'variances':{pi:variances[j].copy() for j,pi in enumerate(permutations)},
            'probabilities':{pi:float(probability[j]) for j,pi in enumerate(permutations)},'covariance':covariance.copy()}
        return {'candidate':ranked[0][0],'ranked':ranked,'predicted_cost':ranked[0][1],
            'unique_candidates':len(archive),'prediction_batches':prediction_batches,'iterations':history,
            'bounded_samples_clipped':clipped,'wall_seconds':perf_counter()-start,'mode':settings.mode,
            'permutations':permutations,'shared_covariance':covariance.copy()}


class OfflineRolloutEvaluator:
    """True-physics oracle for offline search validation, never deployment claims."""
    def __init__(self,controller,horizon=20.):
        self.controller=ensure_fleet_execution_controller(controller);self.horizon=float(horizon)
    def predict(self,world,candidates,*,target_id=0):
        state=world.save_state();scorer=RolloutCost(world,self.controller)
        return np.asarray([scorer.rollout_cost(state,c.pi,c.lambdas,self.horizon,target_id=target_id)['J'] for c in candidates])


def observable_screen(world,controller,candidate,*,target_id=0,horizon=None):
    """Integrate only an observed-CV surrogate over the next configuration period.

    All target-internal specifications are overwritten, including hidden modes,
    agility and cruise headings. The caller's physical state, time and controller
    are restored. Passing means only collision-free under this approximation;
    the real World and common short safety guard remain authoritative.
    """
    if horizon is None:horizon=world.dt_config
    if not math.isfinite(horizon) or not 0<horizon<=world.dt_config:
        raise ValueError('Screening covers at most one configuration period')
    proxy=world.clone();proxy.config['L_agi']=1.
    for j in range(proxy.n_targets):
        velocity=proxy.target_vel[j];speed=float(np.linalg.norm(velocity))
        heading=float(np.arctan2(velocity[1],velocity[0])) if speed>1e-8 else float(proxy.target_heading[j])
        proxy.target_heading[j]=heading;proxy.initial_target_heading[j]=heading
        proxy.target_specs[j]={'id':j,'mode':'linear','difficulty':'observable_proxy',
            'agility':1.,'max_speed':speed,'max_turn_rate':0.,'cruise_heading':heading,
            'cruise_speed':speed,'response_time':1.,'acceleration_max':1.,
            'deadline':float(world.config['batch_deadline'])}
    proxy._cached_obs=None
    executor=ensure_fleet_execution_controller(controller)
    value=RolloutCost(proxy,executor).rollout_cost(proxy.save_state(),candidate.pi,candidate.lambdas,horizon,target_id)
    return {'collision_free_under_observed_CV':value['feasible'],'elapsed_s':value['elapsed'],
        'physics_steps':value['physics_steps'],'reason':value['reason'],
        'target_motion_assumption':'observed_constant_velocity','hidden_target_model_used':False,
        'nonlinear_future_safety_guarantee':False}


class OptimizingController:
    """One-second configuration updates around a fixed trained feedback policy."""
    baseline='ConfiguredFusion'
    def __init__(self,controller,evaluator,settings=None,seed=41,screen_count=3):
        if screen_count<1:raise ValueError('At least one candidate must be screened')
        self.controller=ensure_fleet_execution_controller(controller)
        self.execution_policy=self.controller.execution_policy
        self.checkpoint=self.controller.checkpoint
        self.lower_digest=file_sha256(self.checkpoint)
        self.evaluator=evaluator;self.searcher=MixedCEM(settings,seed)
        self.screen_count=int(screen_count);self.next_update={};self.frozen=set();self.freeze_all=False
        self.last_search={};self.search_count=0

    def __getattr__(self,name):
        if name.startswith('__'):raise AttributeError(name)
        return getattr(object.__getattribute__(self,'controller'),name)

    def action_details(self,world):
        self.evaluator.validate_context(world,self.lower_digest)
        # Current autonomous weights provide a real, non-oracle incumbent.
        with self.controller.frozen_configuration():
            initial=self.controller.action_details(world)
        for tid,members in enumerate(world._crews):
            if not len(members) or world.confirmed[tid] or self.freeze_all or tid in self.frozen:continue
            key=(tid,tuple(int(i) for i in members))
            if world.time<self.next_update.get(key,-float('inf'))-1e-9:continue
            current=world.coalition_configs[tid].get('lambdas')
            if current is None:current=np.asarray(initial['theta'])[members,0].tolist()
            configuration_wall_start=perf_counter()
            result=self.searcher.search(world,self.evaluator,target_id=tid,current_lambdas=current)
            checked=[];selected=None
            for candidate,predicted in result['ranked'][:self.screen_count]:
                check=observable_screen(world,self.controller,candidate,target_id=tid)
                checked.append({'candidate':candidate.to_dict(),'predicted_cost':predicted,**check})
                if check['collision_free_under_observed_CV']:
                    selected=candidate;break
            if selected is not None:
                world.set_coalition_config(selected.pi,selected.lambdas,target_id=tid)
            self.last_search[tid]={'time':float(world.time),'members':list(key[1]),
                'mode':result['mode'],'candidates':result['unique_candidates'],
                'wall_seconds':perf_counter()-configuration_wall_start,'search_only_wall_seconds':result['wall_seconds'],
                'prediction_batches':result['prediction_batches'],
                'screened':checked,'accepted':selected.to_dict() if selected else None,
                'fallback':'retain_current_configuration' if selected is None else None}
            self.next_update[key]=float(world.time)+world.dt_config;self.search_count+=1
        with self.controller.frozen_configuration():
            details=self.controller.action_details(world)
        details['configuration_search']=deepcopy(self.last_search)
        return details

    def act(self,world):return self.action_details(world)['action']
    def save_state(self):
        return {'controller':deepcopy(self.controller.save_state()),'searcher':self.searcher.save_state(),
            'next_update':deepcopy(self.next_update),'frozen':set(self.frozen),'freeze_all':self.freeze_all,
            'last_search':deepcopy(self.last_search),'search_count':self.search_count}
    def restore_state(self,state):
        self.controller.restore_state(state['controller']);self.searcher.restore_state(state['searcher'])
        self.next_update=deepcopy(state['next_update']);self.frozen=set(state['frozen']);self.freeze_all=state['freeze_all']
        self.last_search=deepcopy(state['last_search']);self.search_count=state['search_count']
    @contextmanager
    def frozen_configuration(self,target_id=None):
        previous=(self.freeze_all,set(self.frozen))
        if target_id is None:self.freeze_all=True
        else:self.frozen.add(int(target_id))
        try:
            with self.controller.frozen_configuration(target_id=target_id):yield self
        finally:self.freeze_all,self.frozen=previous
