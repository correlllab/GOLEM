"""Pass the choice of a saved map from a bringup to golem_slam's navigation."""

from golem_slam.navigation_launch import load_map_argument
from launch.substitutions import LaunchConfiguration

__all__ = ['load_map_argument', 'load_map_value']


def load_map_value():
    """Return load_map_argument's value, for the include of what starts the navigation."""
    return {'load_map': LaunchConfiguration('load_map')}
