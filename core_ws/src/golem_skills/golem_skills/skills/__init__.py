"""
Collect the per-skill mixin classes SkillsNode inherits from.

Each module defines one mixin whose `_exec_<name>` method runs on the
SkillsNode instance, so it calls SkillsBase's clients and primitives through
`self`.
"""

from .navigate import NavigateSkill
from .grasp import GraspSkill
from .place import PlaceSkill
from .frontier_explore import FrontierExploreSkill
from .step import StepSkill
from .locate import LocateSkill
from .find_object import FindObject
from .point_object import PointObject
from .apply_wrench import ApplyWrenchSkill
from .tuck_arms import TuckArmsSkill

__all__ = [
    'NavigateSkill', 'GraspSkill', 'PlaceSkill',
    'FrontierExploreSkill', 'StepSkill', 'LocateSkill', 'FindObject',
    'PointObject', 'ApplyWrenchSkill', 'TuckArmsSkill',
]
