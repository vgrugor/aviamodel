"""3D-модель: тіла деталей, колізії, порядок збирання, експорт glTF/STL."""

import warnings

from .bodies import Body, build_bodies
from .collisions import Collision, find_collisions
from .steps import assign_steps, step_titles

# trimesh рахує центр мас і для порожніх результатів перетину (об'єм 0) — шум у виводі
warnings.filterwarnings("ignore", category=RuntimeWarning, module="trimesh")

__all__ = ["Body", "Collision", "assign_steps", "build_bodies", "find_collisions", "step_titles"]
