"""Eleven high-signal contracts for genuine SAC, observations and role maps."""
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from control import guidance
from control.controller import FusionController
from control.features import observe, observable_external_kinematics
from control.matching import coalition_role_map, top_k_matchings, two_opt_neighbors
from control.observations import PURE_SAC_SCHEMA, FUSION_SCHEMA, LEGACY_FUSION_SCHEMA, NEAREST_FUSION_SCHEMA
from control.sac import (CHECKPOINT_FORMAT, LowerPolicy, SharedSAC, actions_from_joint,
                         load_actor, pack_observation, read_checkpoint)
from control.train import (DEFAULTS, _episode_record, _factory, record_policy_weights,
                           core_source_hashes, train, validate_resume_origin, validate_training_contract)
from env.scenarios import generate_scene
from env.world import World


torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


def world(n=3, targets=1):
    scene = generate_scene(n, targets, 24_020_011, split="dev")
    if targets == 2:
        scene["initial_assignments"] = [0, 0, 0, 1, 1, 1]
    return World(scene)


def config(mode="sac"):
    return {**DEFAULTS, "policy_mode": mode, "experiment_role": "pilot",
            "device": "cpu", "workers": 1, "worlds": 1, "threads": 1}


def minibatch(actor, packed):
    state = torch.as_tensor(np.tile(packed, (4, 1)), dtype=torch.float32)
    with torch.no_grad():
        action, _ = actor(state)
    return state, action, torch.zeros((len(state), 1)), state.clone(), torch.zeros((len(state), 1))


def test_pure_sac_observation_and_controller_never_call_boids(monkeypatch):
    w = world()
    before = pack_observation(observe(w, mode="sac"))
    monkeypatch.setattr(guidance, "fields", lambda *a, **k: (_ for _ in ()).throw(AssertionError("Boids called by SAC")))
    w.set_coalition_config([2, 0, 1], [.01, .99, .5])
    w.config.update(boids_phase_gain=1234., boids_separation_gain=4321.)
    observation = observe(w, mode="pure")
    assert "boids" not in observation and "context" in observation
    assert before.shape == (3, 67)
    np.testing.assert_array_equal(before, pack_observation(observation))
    actor = LowerPolicy(policy_mode="sac")
    details = FusionController(actor=actor, training=True, baseline="SAC").action_details(w)
    assert details["boids"] is None
    np.testing.assert_array_equal(details["action"], details["decision"])
    assert np.all(details["theta"] == 1)


def test_exited_target_is_absent_from_both_control_observations():
    w = world(6, 2)
    w.confirmed[1] = True
    w.assignments[3:] = -1
    w._crews[1] = np.array([], dtype=int)
    pure = pack_observation(observe(w, mode="sac"))
    fusion = pack_observation(observe(w))
    w.target_pos[1] = w.state[0, :2]
    w.target_vel[1] = [100., -100.]
    np.testing.assert_array_equal(pure, pack_observation(observe(w, mode="sac")))
    np.testing.assert_array_equal(fusion, pack_observation(observe(w)))


def test_pure_sac_rejects_bc_and_updates_full_physical_network():
    with pytest.raises(ValueError, match="Pure SAC"):
        SharedSAC({**config(), "imitation_updates": 1})
    with pytest.raises(ValueError, match="Pure SAC"):
        validate_training_contract({**config(), "bc_updates": 1})
    learner = SharedSAC(config())
    state = pack_observation(observe(world(), mode="sac"))
    assert learner.actor.observation.context.in_features == 8
    assert learner.actor.hidden1.out_features == learner.actor.hidden2.out_features == 512
    assert learner.critic.q1.joint_action.in_features == 2
    assert learner.critic.q1 is not learner.critic.q2
    old = learner.actor.mean.weight.detach().clone()
    metrics = learner.update(minibatch(learner.actor, state))
    assert metrics["decision_gradient_norm"] > 0 and not torch.equal(old, learner.actor.mean.weight)
    assert metrics["adapter_gradient_norm"] == 0 and metrics["adapter_alpha"] == 0
    assert np.isfinite(list(metrics.values())).all()


def test_external_context_excludes_own_entities_and_exited_targets():
    single = world()
    context, identifiers = observable_external_kinematics(single)
    assert not context.any()
    assert np.all(identifiers['boat_ids'] == -1) and np.all(identifiers['target_ids'] == -1)
    w = world(6, 2)
    w.state[:] = 0.
    w.state[:, :2] = [[0, 0], [0, 8], [8, 0], [12, 12], [22, 12], [12, 22]]
    w.target_pos[:] = [[0, 16], [20, 0]]
    for j in range(2): w._initialize_config(j)
    schemas = (LEGACY_FUSION_SCHEMA, NEAREST_FUSION_SCHEMA, FUSION_SCHEMA)
    def focal(): return {s: pack_observation(observe(w, schema=s))[0].copy() for s in schemas}
    before = focal()
    assert [len(before[s]) for s in schemas] == [69, 77, 77]
    _, identifiers = observable_external_kinematics(w)
    assert identifiers['boat_ids'][0] == 3 and identifiers['target_ids'][0] == 1
    w.state[3, 3] = .5
    changed = focal()
    np.testing.assert_array_equal(before[LEGACY_FUSION_SCHEMA], changed[LEGACY_FUSION_SCHEMA])
    np.testing.assert_array_equal(before[NEAREST_FUSION_SCHEMA], changed[NEAREST_FUSION_SCHEMA])
    assert not np.array_equal(before[FUSION_SCHEMA], changed[FUSION_SCHEMA])
    w.confirmed[1] = True
    _, identifiers = observable_external_kinematics(w)
    assert np.all(identifiers['target_ids'] != 1)
    scene = generate_scene(6, 2, 24_020_011, split='dev')
    scene['initial_assignments'] = [-1] * 6
    _, idle = observable_external_kinematics(World(scene))
    assert np.all(idle['boat_ids'] >= 0) and np.all(idle['target_ids'] >= 0)


def test_fusion_conditional_adapter_learns_without_golden_interval_clamp():
    learner = SharedSAC(config("fusion"))
    packed = pack_observation(observe(world()))
    metrics = learner.update(minibatch(learner.actor, packed))
    assert metrics["adapter_gradient_norm"] > 0 and metrics["decision_gradient_norm"] > 0
    assert metrics["policy_theta_std"] > 0 and metrics["adapter_alpha"] > 0
    assert learner.actor.observation.context.in_features == 18
    with torch.no_grad():
        learner.actor.adapter.weight.zero_()
        learner.actor.adapter.bias.fill_(4.)
    above = learner.actor.behavior(packed, explore=False)[:, 2]
    with torch.no_grad():
        learner.actor.adapter.bias.fill_(-4.)
    below = learner.actor.behavior(packed, explore=False)[:, 2]
    assert np.all(above > .85) and np.all(below < .15)
    z = torch.tensor([-3., 0., 2.], dtype=torch.float64)
    torch.testing.assert_close(LowerPolicy._tanh_log_jacobian(z), torch.log1p(-torch.tanh(z)**2))


def test_role_frame_inverse_weights_and_previous_two_opt_candidates():
    w = world(5)
    w.target_vel[0] = [0., 2.]
    slots = w.reference_slots(0) - w.target_pos[0]
    expected_angles = np.pi / 2 - 2 * np.pi * np.arange(5) / 5
    np.testing.assert_allclose(slots, w.radius*np.column_stack((np.cos(expected_angles), np.sin(expected_angles))), atol=1e-12)
    pi = [3, 0, 4, 1, 2]
    values = np.arange(5) / 5
    w.set_coalition_config(pi, values)
    result = coalition_role_map(w)
    assert result["role_to_member_index"] == [1, 3, 4, 0, 2]
    assert result["role_to_member_id"] == [1, 3, 4, 0, 2]
    np.testing.assert_array_equal(result["lambdas_role"], values[[1, 3, 4, 0, 2]])
    candidates = top_k_matchings(w, k=4, previous=pi)
    assert len({tuple(item["pi"]) for item in candidates}) == 4
    assert tuple(pi) in {tuple(item["pi"]) for item in candidates}
    assert set(two_opt_neighbors(pi)) & {tuple(item["pi"]) for item in candidates}
    for item in candidates:
        assert sorted(item["role_to_member_id"]) == list(range(5))


def test_scoped_configuration_freezes_only_main_target():
    w = world(6, 2)
    ctl = FusionController(actor=LowerPolicy(), baseline="ArrivalCost+Fusion", training=True)
    initial = copy.deepcopy(w.coalition_configs[0])
    with ctl.frozen_configuration(target_id=0):
        ctl.action_details(w)
        assert w.coalition_configs[0] == initial
        assert w.coalition_configs[1]["arrival_updated_at"] == w.time
        with ctl.frozen_configuration(target_id=1):
            assert ctl.save_state()["frozen_targets"] == [0, 1]
        assert ctl.save_state()["frozen_targets"] == [0]
    assert ctl.save_state()["frozen_targets"] == []


def test_episode_lambda_std_distinguishes_temporal_from_between_vessel_variation():
    w = world()
    slot = {"world": w, "seed": 1, "episode_id": 0, "mode": "linear", "L_agi": 1.,
            "difficulty": "low", "return": 0., "steps": 2}
    record_policy_weights(slot, [.2, .5, .8])
    record_policy_weights(slot, [.2, .5, .8])
    fixed = _episode_record(slot, 2)
    assert fixed["fusion_weight_std"] > .2
    assert fixed["fusion_weight_temporal_std_mean"] < 1e-7
    record_policy_weights(slot, [.8, .2, .5])
    varying = _episode_record(slot, 3)
    assert varying["fusion_weight_temporal_std_mean"] > .1
    assert varying["fusion_weight_sample_count"] == 9


def test_frozen_library_factory_never_regenerates_or_changes_source(monkeypatch):
    import env.scenarios
    cfg = {**config(), "experiment_role": "main", "train_library": str(ROOT/'data/benchmarks_v12/train'),
           "dev_library": str(ROOT/'data/benchmarks_v12/dev')}
    validate_training_contract(cfg)
    monkeypatch.setattr(env.scenarios, "generate_scene", lambda *a, **k: (_ for _ in ()).throw(AssertionError("regenerated frozen scene")))
    slot = _factory(cfg, np.random.default_rng(8), 0, 0)
    source_path = ROOT/'data/benchmarks_v12/train'/slot['scenario_path']
    source = source_path.read_bytes()
    slot['world'].state[0, 0] += 10
    assert source_path.read_bytes() == source
    assert slot['world'].horizon == json.loads(source)['config']['horizon']
    first = _factory(cfg, np.random.default_rng(1), 0, 0, validation=True)
    repeat = _factory(cfg, np.random.default_rng(999), 0, 999999, validation=True)
    assert first['scenario_sha256'] == repeat['scenario_sha256']
    np.testing.assert_array_equal(first['world'].state, repeat['world'].state)
    assert first['L_agi'] == repeat['L_agi'] == 1.


def test_small_real_sac_training_records_zero_bc_and_versioned_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(guidance, "fields", lambda *a, **k: (_ for _ in ()).throw(AssertionError("pure SAC consulted teacher")))
    cfg = {**config(), "experiment_role": "main", "train_library": str(ROOT/'data/benchmarks_v12/train'),
           "dev_library": str(ROOT/'data/benchmarks_v12/dev'), "steps": 4, "curriculum_steps": 4,
           "batch_size": 8, "capacity": 32, "warmup": 0, "update_every": 1,
           "validation_episodes": 1, "validation_every": 0, "checkpoint_every": 0,
           "log_every": 1, "save_replay": True}
    result = train(cfg, tmp_path)
    assert result['SAC_updates'] > 0 and result['bc_updates'] == result['bc_env_steps'] == 0
    events = [json.loads(line) for line in (tmp_path/'train.jsonl').read_text().splitlines()]
    initial = next(item for item in events if item['event'] == 'initial_validation')
    assert initial['initialization_phase'] == 'random_initialization' and initial['SAC_updates'] == 0
    assert not any(item['event'].startswith('imitation') or item['event'] == 'rule_imitation' for item in events)
    assert [e['event'] for e in events].index('initial_validation') < [e['event'] for e in events].index('rl_phase_start')
    saved = read_checkpoint(tmp_path/'lower.pt')
    assert saved['format'] == CHECKPOINT_FORMAT and saved['observation_contract']['schema'] == PURE_SAC_SCHEMA
    actor = load_actor(tmp_path/'lower.pt')
    assert actor.policy_mode == 'sac' and actor.observation_dim == 67
    # Resume is a new documented segment, never a rewrite of original evidence.
    original_config = (tmp_path/'config.json').read_bytes()
    origin = copy.deepcopy(saved['run_origin'])
    assert origin['core_source_sha256'] == core_source_hashes()
    resumed = train({'steps': 6}, tmp_path, tmp_path/'lower.pt')
    continued = read_checkpoint(tmp_path/'lower.pt')
    assert resumed['step'] == 6 and continued['run_origin'] == origin
    assert (tmp_path/'config.json').read_bytes() == original_config
    assert len(continued['resume_chain']) == 1 and continued['resume_chain'][0]['parent_step'] == 4
    assert (tmp_path/'resume_config_0001.json').is_file()
    log_before = (tmp_path/'train.jsonl').read_bytes()
    with pytest.raises(ValueError, match='identity mismatch'):
        train({'steps': 8, 'seed': 999}, tmp_path, tmp_path/'lower.pt')
    assert (tmp_path/'train.jsonl').read_bytes() == log_before
    assert (tmp_path/'config.json').read_bytes() == original_config
    for key, value in (('policy_mode', 'fusion'), ('experiment_role', 'pilot')):
        with pytest.raises(ValueError, match='identity mismatch'):
            validate_resume_origin(continued, {**continued['config'], key: value})
    changed_source = {**core_source_hashes(), 'env/world.py': 'different-source'}
    with pytest.raises(ValueError, match='source SHA'):
        validate_resume_origin(continued, continued['config'], changed_source)
    changed_library = copy.deepcopy(continued['config'])
    changed_library['library_evidence']['train']['manifest_sha256'] = 'different-library'
    with pytest.raises(ValueError, match='manifest SHA'):
        validate_resume_origin(continued, changed_library)
    with pytest.raises(ValueError, match='scientific training configuration'):
        validate_resume_origin(continued, {**continued['config'], 'gamma': .123})
    with pytest.raises(ValueError, match='immutable run_origin'):
        validate_resume_origin({k: v for k, v in continued.items() if k != 'run_origin'}, continued['config'])
    # Orchestration performs its own read-only identity preflight before even
    # a completed run can be skipped or a resume request can be appended.
    from scripts import train_foundation as orchestration
    evidence_dir = tmp_path/'orchestration'
    evidence_dir.mkdir()
    request = evidence_dir/'requested_config.json'
    request.write_text(json.dumps(cfg), encoding='utf8')
    sources = orchestration.source_hashes()
    provenance = {'mode': 'sac', 'seed': cfg['seed'], 'run_role': 'main',
                  'source_sha256': sources, 'library_digests': orchestration.library_digests(cfg),
                  'requested_config_sha256': hashlib.sha256(request.read_bytes()).hexdigest()}
    provenance_path = evidence_dir/'provenance.json'
    provenance_path.write_text(json.dumps(provenance), encoding='utf8')
    original_files = request.read_bytes(), provenance_path.read_bytes()
    assert orchestration.verify_existing_run(evidence_dir, {**cfg, 'steps': 8}, sources) == provenance
    with pytest.raises(ValueError, match='source SHA'):
        orchestration.verify_existing_run(evidence_dir, cfg, {**sources, 'control/sac.py': 'changed'})
    with pytest.raises(ValueError, match='identity mismatch'):
        orchestration.verify_existing_run(evidence_dir, {**cfg, 'seed': 999}, sources)
    assert (request.read_bytes(), provenance_path.read_bytes()) == original_files


def test_legacy_and_cross_role_checkpoint_contracts_are_rejected(tmp_path):
    legacy = tmp_path/'old.pt'
    torch.save({'format': 'marine-foundation-sac-v2'}, legacy)
    with pytest.raises(ValueError, match='archived'):
        read_checkpoint(legacy)
    with pytest.raises(ValueError, match='schema'):
        LowerPolicy(policy_mode='fusion', observation_schema=PURE_SAC_SCHEMA)
    with pytest.raises(ValueError, match='requires --train-library'):
        validate_training_contract({**config(), 'experiment_role':'main'})
