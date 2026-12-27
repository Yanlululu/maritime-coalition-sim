"""At the first real release, compare immediate dispatch with named future crews.

A diagnostic for the single remaining unstarted task. Fix all candidates now,
before observing any other release. Each physical branch holds the chosen crew
fixed and suppresses later interventions. Existing teams still act and can fail.
"""
from __future__ import annotations

import argparse
from collections import Counter
from math import dist
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from control.trained_course import TrainedCourseController
from data.records import atomic_json, decode_snapshot, file_sha256, snapshot_hash
from env.world import COURSE_FRAME, World
from scheduling.base import ScheduleDecision
from scheduling.baselines import dispatch_ready_plan
from scheduling.conditional_estimator import load_estimator
from scheduling.dispatch_baseline import MotionProxy
from scheduling.execution import ensure_fleet_execution_controller
from scheduling.model_core import decode_plan, state_maps
from scheduling.thesis_selection import Entry, RoundArchive
from scripts.check_crew_regret import restore, verified
from scripts.collect_course_handoffs import _branch, _save
from scripts.collect_thesis_events import follow_candidate
from scripts.evaluate_crew_choices import design


def alternatives(state, tid):
    boats, targets = state_maps(state)
    idle = sorted(i for i,b in boats.items() if b["status"]=="IDLE")
    pending = [j for j,t in targets.items() if not t["confirmed"] and not t["members"]]
    if len(idle)!=3 or pending != [tid] or len(boats)<6:
        raise ValueError("Expected one unstarted task and exactly one released triple")
    busy = sorted(set(boats)-set(idle),key=lambda i:(dist(boats[i]["position"],targets[tid]["position"]),i))
    return [sorted(idle+busy[:k]) for k in range(4)]


def rank(state,tid,options,model):
    archive = RoundArchive(state["config"]["epsilon_p"])
    forecasts = []
    for crew in options:
        proposal = ScheduleDecision(pending_order=[tid],pending_coalitions={tid:crew})
        result = decode_plan(state,proposal,model)
        forecasts.append(dict(members=crew,dispatch=result.timings[tid].dispatch_time,
                              completion=result.timings[tid].completion_time, invalid=result.invalid_reasons,
                              objective=result.objective.as_tuple() if result.valid_for_selection else None))
        if result.valid_for_selection:
            ready = dispatch_ready_plan(state,proposal,result)
            if bool(ready.new_coalitions) != (len(crew)==3):
                raise AssertionError("Dispatch must wait for every named member")
            archive.consider(Entry(result.objective,len(crew),tuple(crew)))
    return dict(forecasts=forecasts,selected=archive.select().plan if archive.evaluated else None)


def execute(world, controller, tid, crew):
    start = world.time
    while not world.done and any(world.assignments[i]>=0 for i in crew):
        world.step(controller.act(world))
    dispatch = confirmation = None
    if not world.done:
        dispatch = world.time
        if (any(world.status[i]!="IDLE" for i in crew)
                or max(world.release_time[i] for i in crew)!=dispatch):
            raise AssertionError("Dispatch must use the latest actual release")
        result = follow_candidate(world,controller,tid,"fixed",crew)
        confirmation = result["completion_s"]
    while not world.done:
        world.step(controller.act(world))
    return dict(members=crew,start=start,dispatch=dispatch,confirmation=confirmation,
                reason=world.reason,elapsed=world.time,collision=world.last_collision,
                wait_s=None if dispatch is None else dispatch-start,
                conditional_s=None if confirmation is None else confirmation-dispatch,
                confirmed=sum(map(bool,world.confirmed)),terminal=snapshot_hash(_save(world,controller)))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--collection-sha256",required=True)
    p.add_argument("--actor",required=True,type=Path)
    p.add_argument("--model",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    index=verified(a.source/"collection.json",a.collection_sha256)
    plan=verified(a.source/"plan.json",index["plan_sha256"])
    digest=file_sha256(a.actor)
    if (plan["checkpoint_sha256"]!=digest or plan["formal_evaluation"]
            or plan["sources"] != [r for r,_ in design()] or plan["projection"]!="reactive"):
        raise ValueError("Expected the matched development sources")
    actor=ensure_fleet_execution_controller(TrainedCourseController(a.actor))
    model=load_estimator(a.model,controller_hash=digest,controller=actor.version,actor_weight=actor.weight)
    a.out.mkdir(parents=True,exist_ok=False)
    atomic_json(a.out/"plan.json",dict(input=a.collection_sha256,actor=digest,fit=model.digest,
        code=file_sha256(__file__),rule="current idle triple plus nearest zero to three busy members",
        selection_epoch="first physical release", formal_evaluation=False))
    rows=[]
    for spec in plan["sources"]:
        file=f'{spec["seed"]}.json'
        rec=verified(a.source/"sources"/file,index["source_files"][file])
        if any(rec[k]!=v for k,v in spec.items()) or rec["source_group"] in model.source_groups:
            raise ValueError("Changed or overlapping source")
        event=rec["events"][0]
        if not event["rows"]:
            rows.append(dict(seed=spec["seed"], unavailable=event["reason"]))
            continue
        state,_=restore(rec,event,actor)
        tid=event["target_id"]
        options=alternatives(state,tid)
        policies={k:rank(state,tid,options,m) for k,m in (("motion",MotionProxy()),("conditional",model))}
        snap=decode_snapshot(event["snapshot"])
        base=World(snap["world"]["payload"]["scene"],config=dict(role_frame=COURSE_FRAME,integrator="midpoint"))
        trials=[execute(_branch(base,actor,snap),actor,tid,crew) for crew in options]
        if trials[0]["confirmation"]!=event["rows"][0]["completion_s"]:
            raise AssertionError("Immediate dispatch replay changed")
        data=dict(seed=spec["seed"],state_id=event["state_id"],tid=tid,policies=policies,trials=trials)
        rows.append(data)
        atomic_json(a.out/file,data)
    eligible=[r for r in rows if "trials" in r]
    totals={str(size):Counter(r["trials"][size-3]["reason"] for r in eligible) for size in range(3,7)}
    for key in ("motion","conditional"):
        totals[key]=Counter(r["trials"][n-3]["reason"] if (n:=r["policies"][key]["selected"]) else "abstained"
                            for r in eligible)
    atomic_json(a.out/"summary.json",dict(eligible=len(eligible),totals=totals,rows=rows))


if __name__=="__main__":
    main()
