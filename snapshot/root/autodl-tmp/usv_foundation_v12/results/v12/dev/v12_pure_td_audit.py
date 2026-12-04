"""Read-only Bellman-error stratification of immutable pure-SAC checkpoints."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, importlib.util, json, os, sys

ROOT = Path('/root/autodl-tmp/usv_foundation_v12')
OUT = ROOT / 'results/v12/dev/pure_td_audit001'
PAIR = ROOT / 'results/v12/dev/uniform_reuse_pair001'
OUT.mkdir(exist_ok=False)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
os.sched_setaffinity(0, {203})
os.environ.update(OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
spec = importlib.util.spec_from_file_location('audit_support', PAIR / 'support.py')
support = importlib.util.module_from_spec(spec)
spec.loader.exec_module(support)
support.OUT = OUT
with (OUT / 'resource_checks.jsonl').open('x') as log:
    admission = support.guard(log, 'before_read_only_inference', [203])
sys.path.insert(0, str(PAIR / 'code'))
import numpy as np
import torch
from control.sac import SharedSAC
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
records, sources = [], {}
for seed in (41, 73, 109):
    path = ROOT / f'results/v12/main_training_attempt002/sac_seed_{seed}/lower.pt'
    sources[str(path)] = sha(path)
    ckpt = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    assert ckpt['step'] == 600000 and ckpt['imitation_updates'] == 0
    settings = ckpt['config']
    for rel, digest in settings['training_source_sha256'].items():
        assert sha(PAIR / 'code' / rel) == digest, rel
    learner = SharedSAC(settings)
    learner.restore(ckpt['training'])
    assert learner.policy_mode == 'sac'
    replay = ckpt['replay']
    size = replay['size']
    terminal = np.asarray(replay['terminal'])[:size].reshape(-1).astype(bool)
    rng = np.random.default_rng(12604)
    ids = np.unique(np.r_[rng.choice(size, min(size, 8192), replace=False), np.flatnonzero(terminal)])
    state, actions, rewards, successors, terminals = [np.asarray(replay[k])[ids].astype(np.float32)
        for k in ('state', 'action', 'reward', 'successor', 'terminal')]
    predictions, estimates, disagreements = [], [], []
    torch.manual_seed(12604)
    with torch.inference_mode():
        for first in range(0, len(ids), 256):
            s, a, r, ns, done = [torch.as_tensor(x[first:first+256]) for x in
                                (state, actions, rewards, successors, terminals)]
            q1, q2 = learner.critic(s, a)
            predictions.append(torch.minimum(q1, q2).numpy().reshape(-1))
            disagreements.append((q1-q2).abs().numpy().reshape(-1))
            future = []
            for _ in range(4):
                na, logp, _ = learner.actor.sample_components(ns)
                nq1, nq2 = learner.target(ns, na)
                future.append(torch.minimum(nq1, nq2)-learner.log_alpha.exp()*logp)
            target = r + learner.gamma*(1-done)*torch.stack(future).mean(0)
            estimates.append(target.numpy().reshape(-1))
    predicted, target, disagreement = map(np.concatenate, (predictions, estimates, disagreements))
    terminal = terminals.reshape(-1).astype(bool)
    reward = rewards.reshape(-1)
    assert all(np.isfinite(x).all() for x in (predicted, target, disagreement))
    radial = 16*state[:, 9]
    masks = {'nonterminal': ~terminal,
             'terminal_collision_reward': terminal & (reward < -30),
             'terminal_timeout_reward': terminal & (reward >= -30) & (reward < 0),
             'terminal_positive_reward': terminal & (reward >= 0),
             'nonterminal_member_in_annulus': ~terminal & (radial >= 13) & (radial <= 19),
             'nonterminal_positive_team_hold': ~terminal & (state[:, 12] > 0)}
    strata = []
    for name, mask in masks.items():
        if not np.any(mask):
            strata.append({'stratum': name, 'n': 0})
            continue
        error = predicted[mask]-target[mask]
        strata.append({'stratum': name, 'n': int(mask.sum()),
            'Q_mean': float(predicted[mask].mean()), 'reward_mean': float(reward[mask].mean()),
            'Bellman_target_mean': float(target[mask].mean()), 'signed_TD_error_mean': float(error.mean()),
            'TD_RMSE': float(np.sqrt(np.mean(error**2))),
            'absolute_TD_error_median': float(np.median(np.abs(error))),
            'twin_Q_disagreement_mean': float(disagreement[mask].mean())})
    with (OUT / f'rows_seed_{seed}.npz').open('xb') as f:
        np.savez_compressed(f, replay_index=ids, prediction=predicted, target=target,
                            reward=reward, terminal=terminal, disagreement=disagreement,
                            range_m=radial, normalized_hold=state[:, 12])
    records.append({'seed': seed, 'step': 600000, 'RL_updates': learner.updates,
                    'sampled_rows': len(ids), 'all_terminal_rows_included': int(terminal.sum()),
                    'alpha': float(learner.log_alpha.exp().item()), 'strata': strata})
    assert sources[str(path)] == sha(path)
    del learner, ckpt, replay
result = {'schema': 'usv-read-only-pure-td-audit-v1',
    'at_utc': datetime.now(timezone.utc).isoformat(), 'harness_sha256': sha(__file__),
    'source_files': sources, 'admission': admission, 'records': records,
    'World_steps': 0, 'optimizer_updates': 0, 'Boids_calls': 0,
    'sampling': '8192 uniform Replay vessel rows union all terminal rows, separately per seed. Terminal strata are deliberately oversampled; no pooled population estimate.',
    'target': 'Original soft one-step Bellman target using four fresh successor-action samples; terminal targets equal actual reward exactly.',
    'limitations': 'Correlated replay rows are not independent missions. A self-bootstrapped residual is not an unbiased Monte Carlo value error. Reward-based terminal strata are descriptive, not new episode labels. This audit changes no learner, reward, environment or registration.'}
(OUT / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
print(json.dumps({'records': records, 'summary_sha256': sha(OUT/'summary.json')}))
