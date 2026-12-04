"""Four fixed homologous dev scenes through the unmodified evaluator CLI."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import sys
import time

project = Path('/root/autodl-tmp/usv_foundation_v12')
training = project/'results/v12/main_training_attempt002/fusion_seed_73'
out = project/'results/v12/dev/fusion130k_four_size_diagnostic001'
if out.exists():
    raise RuntimeError(f'Refusing to overwrite evidence: {out}')
out.mkdir()
source_lines = (training/'validation.jsonl').read_bytes().splitlines(keepends=True)
matches = [(s, json.loads(s)) for s in source_lines if json.loads(s).get('step') == 130000]
assert len(matches) == 1
line, point = matches[0]
index, original = next((i, r) for i, r in enumerate(point['records'])
                      if r['n_usv'] == 3 and r['difficulty'] == 'high' and r['reason'] == 'timeout')
seed = original['scenario_seed']
sys.path.insert(0, str(project))
from env.scenarios import benchmark_scenes
dev = project/'data/benchmarks_v12/dev'
scenes = {scene['n_usv']: (entry, scene)
          for entry, scene in benchmark_scenes(dev, ['3_1', '4_1', '5_1', '6_1'])
          if scene['seed'] == seed}
assert set(scenes) == {3, 4, 5, 6}
selected = []
for m in (3, 4, 5, 6):
    entry, scene = scenes[m]
    assert scene['split'] == 'dev' and scene['design']['difficulty'] == 'high'
    originals = [dict(original_index=i, record=r) for i, r in enumerate(point['records'])
                 if r['n_usv'] == m and r['scenario_seed'] == seed]
    selected.append(dict(m=m, scene_id=scene['id'], entry=entry, originals=originals))
checkpoint = training/'checkpoints/validation_000130000.pt'
checkpoint_sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
runtime = '/root/autodl-tmp/usv_marine_monitoring/usv_marine_monitoring_base/.venv/bin/python'
command = [runtime, '-u', str(project/'evaluate_foundation.py'), 'single',
           '--dataset', str(dev), '--out', str(out),
           '--checkpoint', f'ARBoids:73={checkpoint}', '--trained-seeds', '73',
           '--scene-seeds', str(seed), '--groups', '3_1', '4_1', '5_1', '6_1',
           '--methods', 'ARBoids', '--workers', '1', '--device', 'cpu', '--allow-partial']
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
if hasattr(os, 'sched_getaffinity'):
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
baseline_scene = scenes[3][1]
identity_fields = ('target_pos', 'target_velocity', 'target_heading', 'targets', 'current', 'config')
protocol = dict(
    schema='v12-fusion130k-four-size-diagnostic-v1', split='dev', partial=True,
    formal_evaluation=False, main_acceptance_eligible=False, overall_performance_claim=False,
    checkpoint_origin='attempt002 fusion seed73 exact validation_000130000.pt; diagnostic, not a selected release policy',
    checkpoint_sha256=checkpoint_sha, validation_step=130000, validation_records=len(point['records']),
    selection_rule='First record in original order with n_usv=3, difficulty=high and reason=timeout; reuse its seed in all four sizes without replacement.',
    selected_original_index=index, selected_scene_seed=seed, selected=selected,
    validation_source=str(training/'validation.jsonl'), validation_line_sha256=hashlib.sha256(line).hexdigest(),
    homologous_inputs={str(m): {k: scenes[m][1].get(k) == baseline_scene.get(k) for k in identity_fields}
                       for m in (3, 4, 5, 6)},
    metric_protocol=dict(
        quantiles=[.05, .5, .95, 1.0],
        clock='Recorded real control timestamps; interval-duration weighted left-state statistics. No interpolation or additional physical rollout.',
        effective='Current distance within frozen r_min..r_max; report >=3 and all-members effective separately.',
        gaps='Maximum angular gap among currently effective members; also gap among all assigned members, reported separately.',
        hold='Physical hold array and original validation hold_resets; endpoint-observed reset count is separately labeled because CLI NPZ omits the exact reset counter.',
        roles='Fixed initial coalition pi from the real World initializer, unchanged under ARBoids; position and wrapped angular errors relative to observed target-motion-front-clockwise roles.',
        heading='atan2 of observed target velocity with recorded heading fallback; backward/current interval wrapped differences divided by actual dt.',
        tangent='radius*abs(observed reference-heading difference/dt), geometric demand only, never used by the controller or safety.',
        no_model='No target advance/prediction function or future model is used in analysis.'),
    command=command, cwd=str(project), cpu_affinity=sorted(os.sched_getaffinity(0)),
    started_utc=datetime.now(timezone.utc).isoformat(),
    source_sha256={p: hashlib.sha256((project/p).read_bytes()).hexdigest() for p in
                  ('evaluate_foundation.py','env/world.py','env/dynamics.py','env/safety.py',
                   'env/geometry.py','control/controller.py','control/guidance.py',
                   'control/matching.py','control/sac.py','scheduling/execution.py')})
(out/'validation_130000.source.json').write_bytes(line)
(out/'diagnostic_protocol.json').write_text(json.dumps(protocol, indent=2))
print('PROTOCOL', json.dumps(dict(seed=seed, index=index, checkpoint_sha256=checkpoint_sha,
                               identity=protocol['homologous_inputs'])), flush=True)
started = time.monotonic()
with (out/'evaluate_cli.log').open('w') as log:
    result = subprocess.run(command, cwd=project, stdout=log, stderr=subprocess.STDOUT, check=False)
receipt = dict(returncode=result.returncode, wall_seconds=time.monotonic()-started,
               ended_utc=datetime.now(timezone.utc).isoformat())
(out/'cli_exit.json').write_text(json.dumps(receipt, indent=2))
print('EXIT', json.dumps(receipt), flush=True)
if result.returncode:
    print((out/'evaluate_cli.log').read_text()[-5000:])
    raise SystemExit(result.returncode)
