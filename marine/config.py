"""Explicit experimental settings. Defaults are a starting protocol, not a thesis claim."""
from __future__ import annotations
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import math
import yaml


@dataclass
class Physics:
    mass: list[float] = field(default_factory=lambda: [380., 400., 1430.])
    linear_drag: list[float] = field(default_factory=lambda: [100., 100., 980.])
    quadratic_drag: list[float] = field(default_factory=lambda: [150., 150., 950.])
    half_beam: float = 1.25
    thrust_min: float = -500.
    thrust_max: float = 1000.
    integration_dt: float = .05
    control_dt: float = .2


@dataclass
class Task:
    min_members: int = 3
    max_members: int = 6
    inner_radius: float = 13.
    reference_radius: float = 16.
    outer_radius: float = 19.
    max_gap_degrees: float = 160.
    hold_seconds: float = 8.
    safe_distance: float = 5.
    target_clearance: float = 4.
    deadline: float = 240.
    scheduling_period: float = 10.
    # Non-rotating world roles are the initial baseline, not a velocity-frame optimizer.
    reference_frame: str = 'world'
    idle_mode: str = 'stationkeeping'


@dataclass
class Scenario:
    max_vessels: int = 12
    max_targets: int = 5
    sizes: list[list[int]] = field(default_factory=lambda: [[3, 1], [4, 1], [5, 1], [6, 1], [6, 2], [6, 3], [9, 4]])
    target_speed: list[float] = field(default_factory=lambda: [.3, 1.3])
    target_turn: list[float] = field(default_factory=lambda: [0., .12])
    approach_distance: list[float] = field(default_factory=lambda: [24., 45.])
    modes: list[str] = field(default_factory=lambda: ['linear', 'circle', 'sine'])
    current_speed: float = .05
    train_seed: int = 410001
    dev_seed: int = 510001
    test_seed: int = 610001


@dataclass
class Guidance:
    position_gain: float = .18
    separation_gain: float = 1.2
    alignment_gain: float = .1
    separation_range: float = 10.
    speed_limit: float = 2.5
    surge_gain: float = 1.1
    yaw_gain: float = 1.4
    heading_gain: float = 1.35
    yaw_rate_limit: float = .55


@dataclass
class Learning:
    hidden_dim: int = 512
    batch_size: int = 4096
    learning_rate: float = 1e-4
    gamma: float = .99
    tau: float = .005
    warm_steps: int = 50000
    total_steps: int = 1000000
    replay_capacity: int = 1000000
    evaluate_every: int = 10000
    checkpoint_every: int = 10000
    evaluation_scenes: int = 12
    curriculum_steps: int = 300000
    target_entropy: float = -2.  # two stochastic actuator coordinates, deterministic Adapter
    initial_alpha: float = 1.
    lambda_noise: float = .1


@dataclass
class Allocation:
    embedding_dim: int = 128
    learning_rate: float = 1e-5
    pomo: int = 10
    groups_per_update: int = 4
    micro_batch: int = 64
    groups: int = 2000
    gradient_clip: float = 100.
    reward_completion: float = 10.
    reward_time: float = 1.
    reward_collision: float = 10.


@dataclass
class MarineConfig:
    physics: Physics = field(default_factory=Physics)
    task: Task = field(default_factory=Task)
    scenario: Scenario = field(default_factory=Scenario)
    guidance: Guidance = field(default_factory=Guidance)
    learning: Learning = field(default_factory=Learning)
    allocation: Allocation = field(default_factory=Allocation)
    schema: str = 'marine-baseline-v2'

    def to_dict(self):
        return asdict(self)

    def execution_contract(self):
        """Values that define the physical task and action/observation meaning.

        Training budgets and scene sampling are intentionally not execution
        semantics. Changing those must not invalidate the same trained policy.
        Different physics or task thresholds still require an explicit new
        experiment rather than silently reinterpreting a checkpoint.
        """
        data=self.to_dict()
        return {k:data[k] for k in ('schema','physics','task','guidance')} | {
            'observation_capacity': {'max_vessels':self.scenario.max_vessels,
                                     'max_targets':self.scenario.max_targets}}

    def control_contract(self):
        return {'execution':self.execution_contract(),'hidden_dim':self.learning.hidden_dim}

    def allocation_contract(self):
        return {'execution':self.execution_contract(),'embedding_dim':self.allocation.embedding_dim}

    @classmethod
    def from_dict(cls, data):
        known = {f.name for f in fields(cls)}
        if not isinstance(data, dict) or set(data)-known:
            raise ValueError('Unknown marine configuration section')
        sections = dict(physics=Physics, task=Task, scenario=Scenario, guidance=Guidance,
                        learning=Learning, allocation=Allocation)
        cfg = cls(**{k: sections[k](**v) if k in sections else v for k, v in data.items()})
        cfg.validate()
        return cfg

    @classmethod
    def load(cls, path):
        return cls.from_dict(yaml.safe_load(Path(path).read_text(encoding='utf-8')))

    def validate(self):
        if self.schema != 'marine-baseline-v2':
            raise ValueError('Unsupported task/observation schema')
        def finite(value):
            if isinstance(value, dict): return all(finite(v) for v in value.values())
            if isinstance(value, list): return all(finite(v) for v in value)
            return math.isfinite(value) if isinstance(value, (int, float)) else True
        if not finite(self.to_dict()): raise ValueError('Configuration contains nonfinite values')
        p, t, s, g, l, a = self.physics, self.task, self.scenario, self.guidance, self.learning, self.allocation
        integers = {
            'task': ('min_members','max_members'),
            'scenario': ('max_vessels','max_targets','train_seed','dev_seed','test_seed'),
            'learning': ('hidden_dim','batch_size','warm_steps','total_steps','replay_capacity',
                         'evaluate_every','checkpoint_every','evaluation_scenes','curriculum_steps'),
            'allocation': ('embedding_dim','pomo','groups_per_update','micro_batch','groups')}
        for section, names in integers.items():
            obj=getattr(self,section)
            for name in names:
                if type(getattr(obj,name)) is not int or getattr(obj,name)<0:
                    raise ValueError(f'{section}.{name} must be a nonnegative integer')
        for section in ('physics','task','guidance','learning','allocation'):
            for name,value in asdict(getattr(self,section)).items():
                if isinstance(value,str):
                    if name not in ('reference_frame','idle_mode'):
                        raise ValueError(f'{section}.{name} must be numeric')
                elif isinstance(value,list):
                    if any(type(v) not in (int,float) for v in value):
                        raise ValueError(f'{section}.{name} requires a numeric list')
                elif type(value) not in (int,float):
                    raise ValueError(f'{section}.{name} must be numeric')
        if any(not isinstance(size,list) or len(size)!=2 or any(type(v) is not int for v in size) for size in s.sizes):
            raise ValueError('Scenario sizes must be integer [vessels, targets] pairs')
        for name in ('target_speed','target_turn','approach_distance'):
            interval=getattr(s,name)
            if not isinstance(interval,list) or len(interval)!=2 or any(type(v) not in (int,float) for v in interval):
                raise ValueError(f'scenario.{name} requires two numeric bounds')
        if type(s.current_speed) not in (int,float):
            raise ValueError('scenario.current_speed must be numeric')
        if len(p.mass)!=3 or min(p.mass)<=0 or any(len(v)!=3 or min(v)<0 for v in (p.linear_drag,p.quadratic_drag)):
            raise ValueError('Positive inertia and nonnegative three-dimensional damping required')
        if not (p.thrust_min < 0 < p.thrust_max and p.half_beam > 0 and 0 < p.integration_dt <= p.control_dt):
            raise ValueError('Invalid actuator/time settings')
        if not (3 <= t.min_members <= t.max_members <= s.max_vessels and s.max_targets >= 1):
            raise ValueError('Invalid coalition bounds')
        if not (0 < t.safe_distance < t.inner_radius < t.reference_radius < t.outer_radius):
            raise ValueError('Invalid ring/safety geometry')
        if not (0 < t.target_clearance < t.inner_radius and 0 < t.max_gap_degrees < 180):
            raise ValueError('Invalid coverage or target clearance')
        if not (0 < t.hold_seconds < t.deadline and 0 < t.scheduling_period <= t.deadline):
            raise ValueError('Invalid task time settings')
        if t.reference_frame not in ('world', 'velocity') or t.idle_mode not in ('coast', 'stationkeeping'):
            raise ValueError('Unknown reference or idle mode')
        if not s.sizes or any(len(x)!=2 or not t.min_members<=x[0]<=s.max_vessels or not 1<=x[1]<=s.max_targets for x in s.sizes):
            raise ValueError('Invalid fleet/target scenario size')
        if any(len(x)!=2 or not 0<=x[0]<=x[1] for x in (s.target_speed,s.target_turn,s.approach_distance)):
            raise ValueError('Invalid scenario intervals')
        if not set(s.modes) <= {'linear','circle','sine'} or not s.modes or s.current_speed < 0:
            raise ValueError('Invalid target modes or current')
        if len({s.train_seed,s.dev_seed,s.test_seed})!=3: raise ValueError('Different split seed roots required')
        if any(v<=0 for k,v in asdict(g).items() if k not in ('separation_gain','alignment_gain')) or min(g.separation_gain,g.alignment_gain)<0:
            raise ValueError('Servo gains/limits must be positive; optional Boids gains may be zero')
        if not (l.hidden_dim >= 16 and l.hidden_dim%4==0 and l.batch_size>0 and l.replay_capacity>=l.batch_size):
            raise ValueError('Invalid network/batch/replay configuration')
        if not (0<=l.warm_steps<l.total_steps and 0<=l.curriculum_steps<=l.total_steps):
            raise ValueError('Invalid training or curriculum budget')
        if not (0<l.gamma<=1 and 0<l.tau<=1 and l.learning_rate>0 and l.initial_alpha>0 and 0<=l.lambda_noise<=1):
            raise ValueError('Invalid learning settings')
        if min(l.evaluate_every,l.checkpoint_every,l.evaluation_scenes)<1: raise ValueError('Invalid recording intervals')
        if a.embedding_dim<8 or a.embedding_dim%8 or min(a.pomo,a.groups_per_update,a.micro_batch,a.groups)<1 or a.pomo<2:
            raise ValueError('Invalid allocation network/training settings')
        if min(a.learning_rate,a.gradient_clip,a.reward_completion,a.reward_time,a.reward_collision)<=0:
            raise ValueError('Invalid allocation objective')
