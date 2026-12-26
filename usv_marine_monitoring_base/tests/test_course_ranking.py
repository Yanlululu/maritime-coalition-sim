"""Contract checks for the three-member physics-cost ranking baseline."""
from collections import Counter
from itertools import permutations

import numpy as np
import pytest

from control.rollout import _components
from data.collecting import save_snapshot
from data.records import file_sha256, snapshot_hash
from env.scenarios import generate_scene
from env.world import World
from scripts import fit_course_ranking as ranking


def test_declared_subgrid_is_balanced_for_every_reference_matching():
    for i, reference in enumerate(ranking.MATCHINGS):
        configs = ranking.candidate_set(reference, ranking.SEEDS[i])
        assert configs[0] == (reference, ranking.REFERENCE)
        assert len(set(configs)) == 18 and set(configs) < set(ranking.GRID)
        assert Counter(p for p, _ in configs) == {p: 3 for p in ranking.MATCHINGS}
        assert Counter(w for _, w in configs) == {w: 2 for w in ranking.VECTORS}


def test_geometry_depends_on_assignment_not_member_order_or_outcomes(tmp_path):
    scene = generate_scene(3, 1, 28_502_100, split="train")
    world = World(scene, ranking.SETTINGS)
    path = tmp_path/"snapshot.json"
    state = world.save_state()
    save_snapshot(path, scene, state, world.global_state())
    record = dict(scene=scene["id"], snapshot_sha256=file_sha256(path), state_hash=snapshot_hash(state))
    restored = ranking.restore(path, record, "train")
    with pytest.raises(ValueError, match="contract"):
        ranking.restore(path, record, "dev")
    obs = ranking.observe(restored, 0)
    p, w = [2, 0, 1], [.2, .5, .8]
    x, base = ranking.features(obs, p, w)
    world.set_coalition_config(p, w)
    current = _components(world, 0)
    expected = 1.25*(current["approach"]+2*current["coverage"]+current["hold"]+10*current["safety"])
    assert base == pytest.approx(expected)
    for perm in permutations(range(3)):
        reorder = dict(obs)
        for key in ("xy", "heading", "velocity"):
            reorder[key] = obs[key][list(perm)]
        y, anchor = ranking.features(reorder, [p[i] for i in perm], [w[i] for i in perm])
        np.testing.assert_array_equal(y, x)
        assert base == anchor
    rotated, _ = ranking.features(obs, [0, 1, 2], w)
    assert not np.allclose(x, rotated)
    for key in ("seed", "last_raw_action", "target_confirmed", "J"):
        with pytest.raises(ValueError, match="channel"):
            ranking.features(dict(obs, **{key: 1.}), p, w)


def test_ridge_retains_penalties_and_scores_constant_sets_without_fake_rank():
    w = World(generate_scene(3, 1, 28_502_101, split="train"), ranking.SETTINGS)
    obs = ranking.observe(w, 0)
    grid = ranking.GRID[:3]
    examples, outcomes = [], []
    for (p, weights), cost in zip(grid, [6., 5., 1008.], strict=True):
        x, baseline = ranking.features(obs, p, weights)
        penalty = 1000. if cost >= 1000. else 0.
        examples.append(dict(x=x, J=cost, seed=1, base=baseline, penalty=penalty))
        outcomes.append(dict(pi=p, lambdas=weights, J=cost, penalty=penalty,
                             reason="collision" if penalty else "running", feasible=not penalty))
    model = ranking.ridge(examples)
    predicted = ranking.predict(model, obs, grid)
    assert model["penalized"] == 1 and np.isfinite(predicted).all()
    reference = grid[1]
    reversed_rank = ranking.score_grid(grid, [2., 3., 1.], outcomes[::-1], reference)
    assert reversed_rank["spearman"] == -1. and reversed_rank["selected"]["regret"] == 1003.
    assert reversed_rank["selected"]["penalty"] == 1000. and reversed_rank["reference"]["regret"] == 0.
    tied = ranking.score_grid(grid, np.ones(3), outcomes, reference)
    assert tied["spearman"] is None and tied["selected"] == tied["reference"]
    flat = ranking.score_grid(grid, predicted, [dict(r, J=3.) for r in outcomes], reference)
    assert flat["spearman"] is None and flat["flat_true"] and flat["selected"]["regret"] == 0.
    with pytest.raises(ValueError, match="Incomplete"):
        ranking.score_grid(grid, predicted, outcomes[:2], reference)
