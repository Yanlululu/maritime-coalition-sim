"""Offline full-network integration receipts; explicitly no policy performance.

SADCHER source must be supplied from an external research cache. No automatic
download, training, hidden checkpoint or heuristic substitution is performed.
"""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from types import ModuleType

from .attention_baselines import HeteroMRTAWrapper, SADCHERWrapper, TorchAttentionBackend
from .model_core import check_hard_constraints


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_upstream_smoke_backend(family, *, sadcher_source_root=None, seed=0):
    """Instantiate the hash-checked original network at author-published widths."""
    import torch
    bundled = Path(__file__).resolve().parents[1] / "baselines" / "attention_upstream"
    source = json.loads((bundled / "provenance.json").read_text(encoding="utf-8"))["sources"][family]
    if family == "SADCHER":
        if sadcher_source_root is None:
            raise ValueError("SADCHER requires its explicit external pinned source-root; see baselines/attention_upstream/README.md.")
        root = Path(sadcher_source_root).resolve()
    else:
        root = bundled / family
    for relative, info in source["files"].items():
        path = root / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
            raise ValueError(f"Missing or mismatched pinned {family} source: {relative}")
    # Source import isolation preserves any host module named parameters.
    if family == "SADCHER":
        package_name = "_foundation_sadcher_" + source["source_revision"][:8]
        package = ModuleType(package_name)
        package.__path__ = [str(root / "models")]
        sys.modules[package_name] = package
        native = _module(package_name + ".scheduler_network", root / "models" / "scheduler_network.py")
    else:
        saved_parameters = sys.modules.get("parameters")
        try:
            _module("parameters", root / "parameters.py")
            native = _module("_foundation_heteromrta_" + source["source_revision"][:8], root / "attention.py")
        finally:
            if saved_parameters is None:
                sys.modules.pop("parameters", None)
            else:
                sys.modules["parameters"] = saved_parameters
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if family == "SADCHER":
            # Pinned author schedulers/sadcher.py, SchedulerNetwork constructor.
            model = native.SchedulerNetwork(9, 8, 256, 512, 4, 2, 8, 1, dropout=0.0, use_idle=True)
        else:
            # Pinned author parameters.py TrainParams.EMBEDDING_DIM == 128.
            model = native.AttentionNet(9, 8, 128)
    return TorchAttentionBackend(model, family=family, allow_untrained_smoke=True,
                                 provenance={**source, "training_steps": 0, "initialization_seed": seed,
                                             "execution": "original_upstream_full_network_forward",
                                             "width_configuration": source["published_configuration"],
                                             "input_adaptation": "USV9robot/8task; author skill feature semantics and native input dimensions are not reused",
                                             "parameter_count": sum(p.numel() for p in model.parameters())})


def smoke_attention_wrappers(*, sadcher_source_root, world_factory=None, controller=None,
                            steps=2, seed=12012):
    """Return JSON-safe receipts from both actual upstream models and World.

    Caller may supply a no-argument world factory and controller. The default
    smoke uses a distinct generated fixture and zero thrust, not eval scenes.
    Physical steps and constraint checks are observed; no success claim follows.
    """
    import numpy as np
    import torch
    from env.scenarios import generate_scene
    from env.world import World
    from .engine import run_mission
    if not 1 <= int(steps) <= 20:
        raise ValueError("Wrapper smoke must remain a small 1..20 control-step integration check.")
    if world_factory is None:
        world_factory = lambda: World(generate_scene(6, 3, seed))
    if controller is None:
        class BrakingController:
            def act(self, world):
                return np.full((world.n_usv, 2), -1.0 / 3.0)
        controller = BrakingController()
    receipts = []
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        for family, wrapper in (("HeteroMRTA", HeteroMRTAWrapper), ("SADCHER", SADCHERWrapper)):
            backend = load_upstream_smoke_backend(family, sadcher_source_root=sadcher_source_root, seed=seed)
            scheduler, world = wrapper(backend), world_factory()
            state = world.global_state()
            before = deepcopy(state)
            decision = scheduler.schedule(state)
            issues = check_hard_constraints(state, decision, require_complete_plan=True)
            if issues or state != before or world.time != state["time"]:
                raise AssertionError("Attention smoke violated constraints or changed the physical snapshot.")
            start_steps = int(world.physics_steps)
            result = run_mission(world, controller, scheduler, max_steps=int(steps))
            if result.constraint_violations or world.physics_steps <= start_steps:
                raise AssertionError("Attention smoke must execute real physics without constraint violations.")
            receipts.append({"family": family, "backend": deepcopy(backend.provenance),
                             "full_network_forward_executed": True, "training_status": "untrained_smoke",
                             "shared_validator": "PASS", "constraint_projection": decision.metadata["projection"],
                             "hard_constraint_violations": 0, "planning_state_unchanged": state == before,
                             "action_mask": decision.metadata["action_mask"],
                             "physical_steps": int(world.physics_steps - start_steps), "control_steps": result.steps,
                             "physical_elapsed_s": result.makespan, "terminal_reason": result.reason,
                             "weights_initialization": "seeded_random_explicit_smoke", "performance_evaluated": False,
                             "decision": decision.to_dict()})
    finally:
        torch.set_num_threads(threads)
    return {"schema": "usv-attention-wrapper-smoke-v12", "passed": True, "purpose": "interfaces_and_constraints_only",
            "trained_policy_claim": False, "receipts": receipts}
