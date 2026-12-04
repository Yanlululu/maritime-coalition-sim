"""Summarize archived task/wait/reinforcement readouts; no simulation."""
from pathlib import Path
from collections import Counter
import hashlib,json
ROOT=Path('/root/autodl-tmp/usv_foundation_v12/results/v12/dev/multi_fusion73_400k_mechanism001')
ANALYSIS=ROOT/'mechanism_analysis001'
def read(name): return json.loads((ANALYSIS/name).read_text())
tasks=read('tasks_400k.json');waits=read('waits_400k.json');reinforcements=read('reinforcements_400k.json')
reasons=Counter();input_files=[]
for p in sorted((ROOT/'episodes').rglob('*.json')):
    r=json.loads(p.read_text());ep=ROOT/r['events'];raw=ep.read_bytes()
    input_files.append(dict(path=str(ep.relative_to(ROOT)),sha256=hashlib.sha256(raw).hexdigest()))
    for line in raw.splitlines():
        e=json.loads(line)
        if e['kind']=='wait_for_crew_finished' and e.get('actual_wait') is True: reasons[e.get('reason','unspecified')]+=1
arrivals=[a for r in reinforcements for a in r['arrivals']]
digest=dict(wait_reason_counts=dict(reasons),wait_outcomes=dict(Counter(w['outcome'] for w in waits)),
    sum_target_wait_seconds=sum(w['duration_s'] for w in waits),waits_with_idle3=sum(w['idle_count_after_dispatch']>=3 for w in waits),
    waits_with_idle3_and_busy_selected_crew=sum(w['idle_count_after_dispatch']>=3 and bool(w['busy_members_after_same_time_dispatch']) for w in waits),
    reinforcement_dispatches=len(reinforcements),reinforcement_members=len(arrivals),
    reinforcement_members_recorded_effective=sum(a['first_recorded_effective_time_s'] is not None for a in arrivals),
    reinforcements=reinforcements,
    unstarted_in_timeout=[t for t in tasks if t['unstarted'] and t['episode_reason']=='timeout'],
    expired_unconfirmed=[t for t in tasks if t['deadline_expired_unconfirmed']],
    saved_coverage_without_confirmation=[t for t in tasks if t['recorded_phase']=='saved_coverage_without_confirmation'],
    three_valid_but_no_saved_angular_coverage=[t for t in tasks if t['recorded_phase']=='three_valid_but_no_saved_angular_coverage'],
    highest_visible_reset_tasks=sorted([t for t in tasks if t['visible_hold_resets']],key=lambda t:(-t['visible_hold_resets'],t['scene_id'],t['method'],t['target_id']))[:5],
    input_event_files=input_files,no_new_simulation=True)
out=ANALYSIS/'readout_digest001'
if out.exists(): raise FileExistsError(out)
out.mkdir()
(out/'analysis.py').write_text(globals()['ANALYSIS_SOURCE'])
(out/'digest.json').write_text(json.dumps(digest,ensure_ascii=False,indent=2)+'\n')
manifest=[dict(path=p.name,bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(out.iterdir()) if p.is_file()]
(out/'sha256_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps(dict(out=str(out),digest=digest,manifest_sha256=hashlib.sha256((out/'sha256_manifest.json').read_bytes()).hexdigest())))
