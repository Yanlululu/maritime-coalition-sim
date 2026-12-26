"""Choose a three-member assignment and fusion vector with physical screening.

The ranker sees current observations only. Run the guarded dynamics before
accepting a candidate. Refuse to install on a changed world or if none passed.
This is a finite diagnostic baseline for a single landmark, not a policy
calibrated for repeated use by a mission scheduler.
"""
from argparse import ArgumentParser
from copy import deepcopy
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

from control.matching import hungarian_assignment
from control.rollout import RolloutCost
from control.trained_course import TrainedCourseController
from data.records import atomic_json, file_sha256, snapshot_hash
from scheduling import ensure_fleet_execution_controller
from scripts.enumerate_thesis_configs import GRID,HORIZON,REFERENCE
from scripts.fit_course_ranking import SETTINGS,load,observe,predict,require,restore


def screen(scores, reference, measure):
    """Physics can veto even the top ranked configuration."""
    trials=[]
    require(len(scores)==len(GRID) and reference in GRID,"Invalid selection domain")
    for i in sorted(range(len(GRID)),key=lambda i:(scores[i],GRID[i]!=reference,GRID[i])):
        pi,weights=GRID[i]
        x=measure(list(pi),list(weights))
        trial=dict(pi=list(pi),lambdas=list(weights),predicted=float(scores[i]),
                   **{k:x[k] for k in ("feasible","penalty","J","reason","elapsed")})
        trials.append(trial)
        if x["feasible"] and x["penalty"]==0.:
            return trials,trial
    return trials,None


class ScreenedSelector:
    def __init__(self,actor,model):
        self._checked=None
        self.model=load(model)
        self.model_sha=file_sha256(model)
        require(self.model["actor_sha256"]==file_sha256(actor),"Mismatched controller")
        self.controller=ensure_fleet_execution_controller(TrainedCourseController(actor))

    def choose(self,world,tid):
        self._checked=None
        require(not world.done and world.scene["split"] in ("train","dev")
                and all(world.config.get(k)==v for k,v in SETTINGS.items())
                and world.config.get("safety_projection","reactive")=="reactive",
                "Incompatible development state")
        before=world.save_state()
        state_id=snapshot_hash(before)
        policy=deepcopy(self.controller.save_state())
        values=predict(self.model,observe(world,tid),GRID)
        anchor=(tuple(hungarian_assignment(world,tid)),REFERENCE)
        engine=RolloutCost(world,self.controller)

        def measure(pi,weights):
            result=engine.rollout_cost(before,pi,weights,HORIZON,tid)
            require(snapshot_hash(world.save_state())==state_id and self.controller.save_state()==policy,
                    "Selection changed physical state")
            return result

        trials,chosen=screen(values,anchor,measure)
        decision=dict(snapshot=state_id,model_sha256=self.model_sha,target_id=tid,selected=chosen,
                    trials=trials,controller_sha256=self.model["actor_sha256"])

        if chosen:
            self._checked=snapshot_hash(decision)
        return decision

    def install(self,world,decision):
        chosen=decision["selected"]
        require(chosen is not None and decision["model_sha256"]==self.model_sha
                and decision["controller_sha256"]==self.model["actor_sha256"]
                and snapshot_hash(world.save_state())==decision["snapshot"]
                and self._checked==snapshot_hash(decision),
                "No supported candidate for this state")
        self._checked=None
        world.set_coalition_config(chosen["pi"],chosen["lambdas"],target_id=decision["target_id"])


def main():
    p=ArgumentParser(description=__doc__)
    for name in ("actor","model","grid","out"):
        p.add_argument("--"+name,type=Path,required=True)
    a=p.parse_args()
    require(not a.out.exists(),"Use a new output path")
    chooser=ScreenedSelector(a.actor,a.model)
    require(load(a.grid/"plan.json")["checkpoint_sha256"]==chooser.model["actor_sha256"],
            "Grid used another controller")
    rows=[]
    for rec in load(a.grid/"records.json"):
        row=dict(key=rec["key"],available=rec["available"])
        if rec["available"]:
            w=restore(a.grid/"snapshots"/(rec["key"]+".json"),rec,"dev")
            decision=chooser.choose(w,rec["target_id"])
            if decision["selected"]:
                chooser.install(w,decision)
            row.update(decision)
        rows.append(row)
    # All choices and re-integrations are finished before loading any
    # previously measured future. These files are used for audit only.
    for r in rows:
        if not r["available"]:
            continue
        saved=load(a.grid/"futures"/(r["key"]+".json"))
        require(saved["state_hash"]==r["snapshot"],"Wrong reference state")
        for check in r["trials"]:
            old=next(t for t in saved["candidates"] if t["pi"]==check["pi"] and
                     t["lambdas"]==check["lambdas"])
            require(all(check[k]==old[k] for k in ("J","reason","elapsed","feasible","penalty")),
                    "Physical screening and saved trajectory disagree")
    atomic_json(a.out,dict(horizon_s=HORIZON,rows=rows,script_sha256=file_sha256(__file__),
                           attempts=len(rows),selected=sum(bool(r.get("selected")) for r in rows)))


if __name__=="__main__":
    main()
