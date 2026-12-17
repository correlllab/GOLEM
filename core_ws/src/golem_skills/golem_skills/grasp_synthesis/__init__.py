"""
Turn a segmented object cloud into ordered grasp candidates for the grasp skills.

Each synthesis module corresponds to its own skill under skills/:

  heuristic.py  -> /skill/heuristic_grasp  (skills/heuristic_grasp.py)
  top_down.py   -> /skill/top_down_grasp   (skills/top_down_grasp.py)
  centroid.py   -> /skill/centroid_grasp   (skills/centroid_grasp.py)
  antipodal.py  -> /skill/antipodal_grasp  (skills/antipodal_grasp.py)
  graspgenx.py  -> /skill/graspgenx_grasp  (skills/graspgenx_grasp.py)

Every module takes the same SynthesisInput and returns Candidates in the same
gripper-base convention (common.py), and GraspSkill._execute_grasp() drives
every skill's output the same way.
"""

from . import antipodal, centroid, graspgenx, heuristic, top_down
from .common import Candidates, SynthesisInput

__all__ = [
    'Candidates', 'SynthesisInput',
    'antipodal', 'centroid', 'graspgenx', 'heuristic', 'top_down',
]
