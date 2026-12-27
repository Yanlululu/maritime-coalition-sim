"""Load an exported/current/native-author HeteroMRTA policy without a learner."""
from __future__ import annotations
from pathlib import Path
import torch
from core.training import independent_randomness
from .source import LOCK, load_native
from .training import SCHEMA, implementation, native_config


def load_policy(path, *, device='cpu', weights_key='model', author_checkpoint=False):
    if weights_key not in ('model','best_model'):
        raise ValueError('Choose model or best_model explicitly')
    # The published author artifact also contains optimizer tensors and NumPy
    # values. Read only checkpoints from a source you trust.
    state = torch.load(Path(path),map_location='cpu',weights_only=False)
    if not isinstance(state,dict):raise ValueError('Expected a checkpoint dictionary')
    metadata={'source':str(path),'weights_key':weights_key,'author_checkpoint':author_checkpoint}
    if author_checkpoint:
        if 'schema' in state or weights_key not in state:
            raise ValueError('Expected the original author checkpoint format')
        weights=state[weights_key]
        metadata.update(episode=state.get('episode'),training_on_thesis_task=False)
    elif state.get('schema') == SCHEMA:
        if state.get('upstream')!=LOCK or state.get('implementation')!=implementation():
            raise ValueError('Full checkpoint source differs')
        if state['config']['native'] != native_config():raise ValueError('Native settings differ')
        weights=state['learner']['network' if weights_key=='model' else 'baseline']
        metadata.update(groups=state['groups'],optimizer_updates=state['learner']['updates'])
    elif state.get('schema')=='native-heteromrta-actor-v1':
        if state.get('upstream')!=LOCK or state.get('native_config')!=native_config():
            raise ValueError('Actor source or native configuration differs')
        weights=state[weights_key]
        metadata.update(groups=state['groups'],optimizer_updates=state['updates'])
    else:
        raise ValueError('Use a native full/exported checkpoint; author weights require --author-checkpoint')
    p,Network,_,_=load_native()
    with independent_randomness(0):
        model=Network(p.TrainParams.AGENT_INPUT_DIM,p.TrainParams.TASK_INPUT_DIM,p.TrainParams.EMBEDDING_DIM).to(device)
    model.load_state_dict(weights,strict=True)
    if not all(torch.isfinite(x).all() for x in model.state_dict().values()):
        raise ValueError('Nonfinite policy weights')
    model.eval()
    return model,metadata
