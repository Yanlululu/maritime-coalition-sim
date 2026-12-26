"""Explicit diagnostic variants; no implicit replacement of learned weights."""
import math
from control.controller import FusionController


class FixedFusionController(FusionController):
    """Same loaded Decision network with declared constant mixing.

    NOT the autonomous Adapter baseline. Counterfactual frozen configurations
    take precedence over this diagnostic default.
    """
    def __init__(self, checkpoint, value, *, baseline='ARBoids'):
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError('Fixed fusion must be in [0,1]')
        if baseline not in ('ARBoids', 'ArrivalCost+Fusion'):
            raise ValueError('Fixed mixing is fusion-only')
        super().__init__(checkpoint, baseline=baseline)
        self.fixed_value = float(value)

    def action_details(self, world):
        for tid, members in enumerate(world._crews):
            if (not len(members) or world.confirmed[tid] or self._frozen_configuration
                    or tid in self._frozen_targets):
                continue
            values = [self.fixed_value] * len(members)
            config = world.coalition_configs[tid]
            if config.get('lambdas') != values:
                world.set_coalition_config(config['pi'], values, target_id=tid)
        return super().action_details(world)


class HungarianBoidsController(FusionController):
    """Rule endpoint with periodic independent ETA matching; no learned actions.

    This is an additional transparent diagnostic/reference, not a relabeled SAC
    or the proposed joint optimizer. Target motion can rotate the role frame;
    rematching avoids requiring one vessel to chase the same rotating role forever.
    """
    def __init__(self):
        super().__init__(baseline='Boids')

    def _arrival_matching(self, world):
        from control.matching import arrival_cost_matrix, hungarian_assignment
        import numpy as np
        if self._frozen_configuration:
            return
        for tid, members in enumerate(world._crews):
            if not len(members) or world.confirmed[tid] or tid in self._frozen_targets:
                continue
            config = world.coalition_configs[tid]
            last = float(config.get('arrival_updated_at', -float('inf')))
            if world.time < last + world.dt_config - 1e-9:
                continue
            pi = hungarian_assignment(world, tid)
            costs = arrival_cost_matrix(world, tid)
            old = float(costs[np.arange(len(members)), config['pi']].sum())
            new = float(costs[np.arange(len(members)), pi].sum())
            if new + float(world.config.get('matching_hysteresis', .05)) < old:
                world.set_coalition_config(pi, config.get('lambdas'), target_id=tid)
            world.coalition_configs[tid]['arrival_updated_at'] = float(world.time)


class ProfiledFusionController(FusionController):
    """Load a task-trained policy only under its declared execution profile."""
    def __init__(self, checkpoint, *, baseline='ARBoids', device='cpu'):
        from control.sac import read_checkpoint
        from .profiles import profile_digest, PROFILES
        from .protocol import PROTOCOL
        saved = read_checkpoint(checkpoint)
        config = saved['config']
        profile = config.get('control_profile')
        if (config.get('task_protocol') != PROTOCOL or profile not in PROFILES
                or config.get('control_profile_sha256') != profile_digest(profile)):
            raise ValueError('Policy is not trained under a declared thesis execution profile')
        self.expected_profile = profile
        self.expected_profile_sha256 = profile_digest(profile)
        self.expected_parameters = dict(PROFILES[profile])
        if int(saved.get('counters',{}).get('actor_updates',saved.get('counters',{}).get('rl_updates',0))) <= 0:
            raise ValueError('Task deployment requires actual RL updates, not initialization or BC alone')
        if 'export' in saved:
            from .checkpoints import physical_control_digest
            from .evidence import source_receipt
            if saved['export']['physics_control_sha256'] != physical_control_digest(source_receipt()['files']):
                raise ValueError('The actor execution code differs from its training/export origin')
        else:
            # Full learner checkpoints need their original companion manifest.
            # A matching profile name alone cannot certify execution semantics.
            import json
            import hashlib
            from pathlib import Path
            from data.records import canonical_json
            from .checkpoints import physical_control_digest
            from .evidence import source_receipt
            origin=json.loads((Path(checkpoint).parent/'manifest.json').read_text())
            unsigned={k:v for k,v in origin.items() if k!='fingerprint'}
            if (hashlib.sha256(canonical_json(unsigned)).hexdigest()!=origin['fingerprint']
                    or origin['fingerprint']!=saved['provenance']['run_fingerprint']):
                raise ValueError('Full learner checkpoint lost its verified training origin')
            if physical_control_digest(origin['files'])!=physical_control_digest(source_receipt()['files']):
                raise ValueError('Full checkpoint physics/control bytes differ from its training source')
        self.training_phase = saved.get('task_training_phase')
        self.training_counters = dict(saved.get('counters', {}))
        super().__init__(checkpoint, baseline=baseline, device=device)

    def action_details(self, world):
        from .protocol import PROTOCOL
        if (world.config.get('task_protocol') != PROTOCOL
                or world.config.get('safety_guard_version') != 'intermediate-projection-v2'
                or world.config.get('control_profile') != self.expected_profile
                or world.config.get('control_profile_sha256') != self.expected_profile_sha256
                or any(world.config.get(key) != value for key,value in self.expected_parameters.items())):
            raise ValueError('Execution settings differ from the policy training profile')
        return super().action_details(world)


class ProfiledFixedFusionController(FixedFusionController, ProfiledFusionController):
    """Fixed-lambda diagnostic with the same task checkpoint checks as deployment."""
