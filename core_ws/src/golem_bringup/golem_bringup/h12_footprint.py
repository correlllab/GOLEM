"""Read the H1-2's Nav2 footprint for the nodes that must plan with the same outline."""

import os

from ament_index_python.packages import get_package_share_directory
import yaml

__all__ = ['h12_footprint']


def h12_footprint() -> str:
    """Return the H1-2's Nav2 footprint, the global costmap's in golem_slam's config/h12."""
    path = os.path.join(get_package_share_directory('golem_slam'), 'config', 'h12', 'nav2.yaml')
    with open(path) as f:
        config = yaml.safe_load(f)
    return config['global_costmap']['global_costmap']['ros__parameters']['footprint']
