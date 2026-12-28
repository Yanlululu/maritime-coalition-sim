"""Replay executed controls and real dispatches; never replay predicted task times."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
from .config import MarineConfig
from .world import MarineWorld


def replay_episode(directory, *, atol=1e-9):
    """Check a saved physical execution without loading any learned weights.

    Requested control intervals, rather than observed elapsed intervals, are
    replayed so that numerical event localization uses the original trial step.
    Historical traces without this field cannot establish exact re-execution.
    """
    directory=Path(directory)
    if not np.isfinite(atol) or atol<0:
        raise ValueError('Replay tolerance must be finite and nonnegative')
    config=MarineConfig.from_dict(json.loads((directory/'config.json').read_text()))
    scene=json.loads((directory/'scene.json').read_text())
    events=[json.loads(line) for line in (directory/'events.jsonl').read_text().splitlines() if line.strip()]
    expected_summary=json.loads((directory/'summary.json').read_text())
    with np.load(directory/'trajectory.npz',allow_pickle=False) as data:
        required={'time','state','targets','assignment','hold','completed','actions','requested_duration','interval_start','reward'}
        if not required.issubset(data.files):
            raise ValueError('Trace is not an exact-replay trace: missing requested interval/state fields')
        arrays={name:data[name] for name in required}
    count=len(arrays['time'])
    if count<2 or any(len(values)!=count for values in arrays.values()):
        raise ValueError('Trace must contain an initial state and aligned control frames')
    world=MarineWorld(config,scene)
    cursor=0
    def check_events():
        nonlocal cursor
        for actual in world.events[cursor:]:
            if cursor>=len(events) or actual!=events[cursor]:
                raise AssertionError(f'Physical event differs at event {cursor}')
            cursor+=1
    check_events()
    maximum=0.
    def check_frame(index):
        nonlocal maximum
        for name,actual in (('time',world.time),('state',world.state),('targets',world.targets),
                            ('assignment',world.assignment),('hold',world.hold),('completed',world.completed)):
            expected=arrays[name][index]
            if np.shape(actual)!=np.shape(expected) or not np.allclose(actual,expected,atol=atol,rtol=0.):
                raise AssertionError(f'Physical replay differs in {name}, frame {index}')
            error=float(np.max(np.abs(np.asarray(actual,dtype=float)-np.asarray(expected,dtype=float)),initial=0.))
            maximum=max(maximum,error)
    check_frame(0)
    for index in range(1,count):
        if world.done: raise AssertionError('Trace contains controls after physical termination')
        while cursor<len(events) and events[cursor]['kind'] in ('dispatch','reinforcement'):
            event=events[cursor]
            if abs(event['time']-world.time)>atol: break
            world.assign({int(event['target']):event['members']})
            check_events()
        if abs(float(arrays['interval_start'][index])-world.time)>atol:
            raise AssertionError('Trace has a gap or overlap in physical time')
        reward,_,_=world.step(arrays['actions'][index],max_dt=float(arrays['requested_duration'][index]))
        if not np.allclose(reward,arrays['reward'][index],atol=atol,rtol=0.):
            raise AssertionError(f'Reward differs in frame {index}')
        check_events(); check_frame(index)
    if cursor!=len(events) or not world.done:
        raise AssertionError('Unconsumed events or incomplete physical episode')
    actual=world.summary()
    if actual!=expected_summary:
        raise AssertionError('Replayed terminal summary differs')
    return {'schema':'marine-replay-v1','scene':scene['id'],'frames':count,'events':cursor,
            'reason':world.reason,'maximum_numeric_error':maximum,'exact_state_arrays':maximum==0.,
            'policy_weights_needed':False,'passed':True}
