"""Start golem_slam's navigation with the real H1-2, on one of its two computers."""

from golem_bringup.include import include
from golem_bringup.maps import load_map_value
from golem_safety import running_stack
from launch import LaunchContext
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction
from launch.conditions import evaluate_condition_expression, IfCondition
from launch.substitutions import LaunchConfiguration

__all__ = ['navigation', 'one_navigation_only', 'refuse_a_second_navigation',
           'use_slam_argument']

# published by a running navigation alone: FAST-LIO's odometry and slam_toolbox's map
TOPICS = ('/Odometry', '/map')


def use_slam_argument(default: str) -> DeclareLaunchArgument:
    """Return the declaration of use_slam, whether this launch file starts the navigation."""
    return DeclareLaunchArgument(
        'use_slam', default_value=default,
        description="true: run golem_slam's navigation (FAST-LIO, the maps, slam_toolbox and "
                    'Nav2) on this computer. On the real robot h12_desktop runs it by default '
                    'and the onboard launch does not. SAFETY: never both')


def navigation(launch_arguments: dict) -> IncludeLaunchDescription:
    """
    Include golem_slam's navigation for the H1-2, behind use_slam, on the place load_map names.

    launch_arguments are navigation.launch.py's others, use_sim_time among them. The caller
    declares use_slam and load_map.
    """
    return include('golem_slam', 'navigation.launch.py',
                   {'robot': 'h12', **load_map_value(), **launch_arguments},
                   condition=IfCondition(LaunchConfiguration('use_slam')))


def refuse_a_second_navigation(context: LaunchContext) -> None:
    """
    Raise RuntimeError, which ends the launch, if use_slam is true and a navigation runs already.

    SAFETY: two of them publish the same frames and maps, and two Nav2s command the legs on one
    topic. It looks once: two launches within running_stack.LOOK_SECONDS do not see each other.
    A load_map without use_slam is refused too: the map would silently not be loaded.
    """
    if not evaluate_condition_expression(context, [LaunchConfiguration('use_slam')]):
        place = context.launch_configurations.get('load_map', '')
        if place:
            raise RuntimeError(
                f'golem_bringup: not starting: load_map:={place} is for the launch that runs '
                'the navigation, and use_slam is false here. On the real robot give it to '
                'h12_desktop.launch.py')
        return
    found = running_stack.other_writers(topics=TOPICS)
    if found:
        what = '; '.join(f'{topic} by {names}' for topic, names in found.items())
        raise RuntimeError(
            f'golem_bringup: not starting: a navigation runs already ({what}). Two would both '
            'command the legs. Start this one with use_slam:=false, or stop the other first. '
            'After a crash its topics disappear within half a minute.')


def one_navigation_only() -> OpaqueFunction:
    """Return the action that refuses a second navigation: put it before every node."""
    return OpaqueFunction(function=refuse_a_second_navigation)
