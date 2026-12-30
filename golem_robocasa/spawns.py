"""Look up where a robot starts in a scene (spawns.yaml)."""
import math
from pathlib import Path

import numpy as np
import yaml

SPAWNS = Path(__file__).with_name('spawns.yaml')


def spawn_pose(env, robot):
    """Return the pelvis' start in env as ((x, y) m, wxyz quaternion), both in the world frame.

    robot is 'h12' or 'g1'. A RoboCasa kitchen is looked up by its layout, any other env by its
    class name. Raises KeyError for a scene without a start.
    """
    spawns = yaml.safe_load(SPAWNS.read_text())
    layout = getattr(env, 'layout_id', None)
    scene = type(env).__name__
    try:
        x, y, yaw = spawns['scenes'][scene][robot] if layout is None else spawns['kitchens'][int(layout)]
    except KeyError:
        raise KeyError(f"no start position for {scene}, layout {layout}, {robot} in {SPAWNS.name}") from None
    half = math.radians(yaw) / 2.0
    return (float(x), float(y)), np.array([math.cos(half), 0.0, 0.0, math.sin(half)])
