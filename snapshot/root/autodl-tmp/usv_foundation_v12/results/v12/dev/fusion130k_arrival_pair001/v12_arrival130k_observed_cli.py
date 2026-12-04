"""Execute the unchanged evaluator CLI with read-only Python call-event telemetry.

The profiler does not replace or mutate World/controller methods. It reads
initial roles, actual set_coalition_config calls, actor-visible role maps, and
terminal physical counters. No alternative matching or action is computed.
"""
from pathlib import Path
import copy
import hashlib
import json
import os
import runpy
import sys

for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
if hasattr(os,'sched_getaffinity'):
    os.sched_setaffinity(0,{min(os.sched_getaffinity(0))})
project=Path('/root/autodl-tmp/usv_foundation_v12')
sys.path.insert(0,str(project))
from env.world import World
from control.controller import FusionController

args=sys.argv[1:]
out=Path(args[args.index('--out')+1])
ledger=(out/'actual_role_events.jsonl').open('w')
codes={World.__init__.__code__:'world_init',World.set_coalition_config.__code__:'set_config',
       World.step.__code__:'physical_step',FusionController.action_details.__code__:'action_details'}
episodes={}
pending={}

def emit(row):
    ledger.write(json.dumps(row,separators=(',',':'))+'\n')
    ledger.flush()

def identity(world):
    return str(world.scene['id'])

def roles(world):
    return {str(j):world.role_mapping(j) for j,ids in enumerate(world._crews) if len(ids) and not world.confirmed[j]}

def profile(frame,event,arg):
    kind=codes.get(frame.f_code)
    if kind is None or event not in ('call','return'):
        return
    if kind=='action_details':
        if event!='return':
            return
        world=frame.f_locals['world'];sid=identity(world);item=episodes[sid]
        mapping=arg['role_maps'];item['actor_visible_role_observations']+=1
        for j,value in mapping.items():
            members=[int(i) for i in world._crews[int(j)]]
            pi=[int(p) for p in value['pi']]
            expected=world.role_mapping(int(j))
            assert value['member_ids']==members and sorted(pi)==list(range(len(members)))
            assert value['pi']==expected['pi']
            assert value['role_to_member_id']==expected['role_to_member_id']
            assert value['role_to_member_index']==expected['role_to_member_index']
            assert value['lambdas_role']==[value['lambdas_member'][k] for k in value['role_to_member_index']]
            key=str(j)
            if pi!=item['last_actor_visible_pi'][key]:
                item['actor_visible_role_change_count']+=1
                emit(dict(kind='actor_visible_role_change',scene_id=sid,time_s=float(world.time),
                          target_id=int(j),before_pi=item['last_actor_visible_pi'][key],after_pi=pi,
                          member_ids=members,role_frame=value['role_frame']))
                item['last_actor_visible_pi'][key]=pi.copy()
        return
    world=frame.f_locals.get('self')
    if kind=='world_init':
        if event=='return':
            sid=identity(world);initial=roles(world)
            episodes[sid]=dict(n_usv=int(world.n_usv),initial_roles=copy.deepcopy(initial),
                configuration_write_count=0,changed_configuration_count=0,changed_configuration_after_t0_count=0,
                reassigned_member_count=0,actor_visible_role_observations=0,actor_visible_role_change_count=0,
                last_actor_visible_pi={j:value['pi'].copy() for j,value in initial.items()})
            emit(dict(kind='world_initialized',scene_id=sid,time_s=float(world.time),roles=initial))
        return
    if kind=='set_config':
        j=int(frame.f_locals.get('target_id',0));key=id(frame)
        if event=='call':
            pending[key]=copy.deepcopy(world.role_mapping(j))
        else:
            before=pending.pop(key);after=world.role_mapping(j);sid=identity(world);item=episodes[sid]
            changed=before['pi']!=after['pi']
            item['configuration_write_count']+=1
            item['changed_configuration_count']+=int(changed)
            item['changed_configuration_after_t0_count']+=int(changed and world.time>1e-10)
            item['reassigned_member_count']+=sum(a!=b for a,b in zip(before['pi'],after['pi']))
            emit(dict(kind='actual_configuration_write',scene_id=sid,time_s=float(world.time),target_id=j,
                      before=before,after=after,pi_changed=changed,assignments=world.assignments.tolist()))
        return
    if event=='return' and world.done:
        sid=identity(world)
        terminal=dict(reason=world.reason,time_s=float(world.time),hold=world.hold.tolist(),
            hold_resets=world.hold_resets.tolist(),confirmed=world.confirmed.tolist(),
            valid_counts=world.valid_counts.tolist(),gaps=world.gaps.tolist(),
            physics_steps=int(world.physics_steps),control_steps=int(world.control_steps),
            completion_times=[float(x) if x==x else None for x in world.completion_times],
            final_roles=roles(world))
        episodes[sid]['physical_terminal']=terminal
        emit(dict(kind='physical_terminal',scene_id=sid,**terminal))

try:
    sys.argv=[str(project/'evaluate_foundation.py'),*args]
    sys.setprofile(profile)
    runpy.run_path(str(project/'evaluate_foundation.py'),run_name='__main__')
finally:
    sys.setprofile(None)
    ledger.close()
    receipt=dict(schema='v12-read-only-role-observer-v1',
        mechanism='Python call/return profiling only; original evaluator CLI and original core functions are executed unchanged.',
        observer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        role_map_checks='bijection; current config identity; inverse member IDs; role-aligned lambda values',
        episodes=episodes)
    (out/'role_observer_receipt.json').write_text(json.dumps(receipt,indent=2))
