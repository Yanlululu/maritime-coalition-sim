"""Training-only sampling curriculum over existing frozen source scenes.

No scene mutation, policy outcome, expert action, or learned difficulty model.
Validation selection is not routed through this module.
"""
def stage_for_step(step):
    if int(step) != step or step < 0: raise ValueError('Nonnegative physical-step count required')
    return min(3, int(step)//40000)


def eligible(scene, stage):
    if scene['split'] != 'train' or scene['n_targets'] != 1:
        raise ValueError('Curriculum may select only frozen single-target train scenes')
    tier, geometry = scene['design']['difficulty'], scene['design']['geometry']
    if stage == 0: return scene['n_usv'] in (5,6) and tier == 'low' and geometry == 'nonuniform'
    if stage == 1: return tier == 'low' and geometry == 'nonuniform'
    if stage == 2: return tier in ('low','medium')
    if stage == 3: return True
    raise ValueError('Unknown fixed curriculum stage')


def pool_indices(rows, step):
    stage=stage_for_step(step)
    ids=tuple(i for i,(_,scene) in enumerate(rows) if eligible(scene,stage))
    if not ids:raise ValueError('Frozen train library has no eligible scenes for this stage')
    return stage,ids


def choose_index(rows, rng, step):
    stage,ids=pool_indices(rows,step)
    index=ids[int(rng.integers(len(ids)))]
    return index, {'scene_curriculum_stage':stage,'scene_curriculum_pool_size':len(ids),
        'scene_sampling_probability':1.0/len(ids),'scene_curriculum':'frozen-geometry-selection-v1'}
