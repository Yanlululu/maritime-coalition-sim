"""Public scene/freezing/sensitivity API; no policy or outcome dependence."""
from pathlib import Path
import hashlib
import itertools
from env.scenarios import (generate_scene, validate_scene, freeze_benchmarks,
                           benchmark_scenes, canonical_bytes, load_scene,
                           FINAL_HOLDOUT_SEED_START, FINAL_HOLDOUT_SEED_STOP)


def generate_sensitivity_scenes(root, ratios=((6, 3), (9, 4), (12, 4), (9, 5)),
                                agility_factors=(1.,), urgency_factors=(1.,),
                                count=100, seed_start=27_000_000, split='dev'):
    """Freeze a predeclared factorial grid; urgency>1 shortens natural deadlines.

    This is a distinct sensitivity library, never a revision of frozen eval.
    Scaling is specified before any rollout and recorded in every scene.
    """
    root = Path(root)
    rows = []
    for k, ((n, m), agility, urgency) in enumerate(itertools.product(ratios, agility_factors, urgency_factors)):
        if not .1 <= agility <= 3 or not .1 <= urgency <= 3:
            raise ValueError('Positive sensitivity factors must lie in [.1,3]')
        for index in range(count):
            scene = generate_scene(n, m, seed_start+k*1000+index, split=split,
                                   difficulty=('low','medium','high')[index%3])
            for target in scene['targets']:
                target['agility'] *= float(agility)
                target['deadline'] /= float(urgency)
            scene['target_velocity'] = [[component*agility for component in v]
                                        for v in scene['target_velocity']]
            scene['config']['horizon'] = max(t['deadline'] for t in scene['targets'])
            scene['design']['sensitivity'] = dict(agility_factor=agility, urgency_factor=urgency)
            validate_scene(scene)
            name = f'{n}_{m}/a{agility:g}_u{urgency:g}/{index:03d}.json'
            raw = canonical_bytes(scene)
            path = root/name
            if path.exists() and path.read_bytes() != raw:
                raise FileExistsError('Refusing to modify a frozen sensitivity case')
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(raw)
            rows.append(dict(path=name, sha256=hashlib.sha256(raw).hexdigest(),
                             n_usv=n, n_targets=m, agility=agility, urgency=urgency))
    manifest = dict(schema='usv-sensitivity-v1', split=split, seed_start=seed_start,
                    selection='predeclared factorial; no outcome filtering', scenes=rows)
    raw = canonical_bytes(manifest)
    path = root/'sensitivity_manifest.json'
    if path.exists() and path.read_bytes() != raw:
        raise FileExistsError('Refusing changed sensitivity manifest')
    path.write_bytes(raw)
    return manifest


def final_holdout_configuration():
    """Metadata only. v1.2 cannot generate or read this reserved seed space."""
    return dict(schema='usv-sealed-holdout-config-v1', generation_allowed=False,
                seed_reservation=[FINAL_HOLDOUT_SEED_START, FINAL_HOLDOUT_SEED_STOP],
                groups=[[3,1],[4,1],[5,1],[6,1],[6,3],[9,4]], count_per_group=100,
                physics='same frozen v1.2 generator', purpose='future independent confirmation')
