"""Marine cooperation baseline, separate from the unchanged upstream tasks."""
from .config import MarineConfig
from .world import MarineWorld, generate_scene

__all__ = ['MarineConfig', 'MarineWorld', 'generate_scene']
