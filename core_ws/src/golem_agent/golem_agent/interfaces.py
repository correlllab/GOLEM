"""
Name every data source, action and service the agent uses, per robot.

SAFETY: these tables are all the agent can reach. They leave out joint and velocity commands
(/lowcmd, /safety/*_in, /cmd_vel*), which belong to the controllers, and what only an operator
may do: confirm the legs' engagement, release the elastic band, confirm or clear the workspace
polygon. Of the simulator only the task's name and instruction are listed, which the agent
reads as it would an operator's words: no success, reward or ground truth.
"""

from dataclasses import dataclass

from custom_ros_messages.action import (
    GraspFrameTarget, SkillApplyWrench, SkillFrontierExplore, SkillGrasp, SkillLocate,
    SkillNavigate, SkillPlace, SkillRetrieveMemory, SkillStep, SkillTuckArms)
from custom_ros_messages.msg import DetectionBundle
from custom_ros_messages.srv import (
    MarkMemoryStale, PointObject, SamSegment, SavePlace, SetHandPose)
from geometry_msgs.msg import PoseStamped
from magpie_msgs.action import DeliGrasp
from magpie_msgs.msg import GripperState
from magpie_msgs.srv import SetGripperForce, SetGripperPosition
from nav2_msgs.action import ComputePathToPose, NavigateThroughPoses, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import Bool, Float32MultiArray, String
from std_srvs.srv import Trigger

ROBOTS = ('h12', 'g1')
# the goals that drive Nav2 directly; the skills check the workspace themselves
NAV2_GOALS = ('navigate_to_pose', 'navigate_through_poses')
ARMS = ('left', 'right')
# camera -> its colour topic under /realsense/<camera>/. The hands' D405s publish a
# rectified colour image, the head's D435 a raw one.
COLOR_TOPICS = {
    'head': 'color/image_raw/compressed',
    'left_hand': 'color/image_rect_raw/compressed',
    'right_hand': 'color/image_rect_raw/compressed',
}


# the TF frames worth naming to an agent, on both robots, and what each is
FRAMES = {
    'left_grasp_frame': 'the left hand, where it pinches',
    'right_grasp_frame': 'the right hand, where it pinches',
    'pelvis': "the robot's hip: x forward, y left, z up",
    'base_footprint': 'the robot on the floor: x forward, y left, z up',
    'map': 'the map, on the floor where mapping began: z up',
}


@dataclass(frozen=True)
class Stream:
    """Describe a topic to keep the newest message of."""

    kind: type
    topic: str
    latched: bool = False    # transient local: a late subscriber gets the last message
    steady: bool = True      # published all the time while its node runs: silence is a fault


@dataclass(frozen=True)
class Endpoint:
    """Describe an action or service; `moves` is whether it can move the robot."""

    kind: type
    name: str
    moves: bool


def cameras(robot):
    """Return the robot's camera names; the G1 has no hand cameras."""
    return tuple(COLOR_TOPICS) if robot == 'h12' else ('head',)


def streams(robot):
    """Return {name: Stream} of the robot's data sources."""
    # /lowstate stays out: unpacking 500 messages a second takes about half a processor core, on
    # the computer that runs the robot's controllers. AgentNode.joints has the joints
    found = {
        # FAST-LIO: camera_init -> body, the lidar's IMU, which is upside down on the H1-2.
        # AgentNode.robot_pose() gives the level base instead
        'odometry': Stream(Odometry, '/Odometry'),
        # the measured pinch frames in the pelvis frame
        'left_hand_pose': Stream(PoseStamped, '/left_grasp_frame_pose'),
        'right_hand_pose': Stream(PoseStamped, '/right_grasp_frame_pose'),
        'heartbeat': Stream(Bool, '/safety/heartbeat'),
        # walls and obstacles: slam_toolbox's map, octomap's projection that Nav2 plans on,
        # and that with the keepout and inflation applied
        'map': Stream(OccupancyGrid, '/map', latched=True, steady=False),
        'obstacle_map': Stream(OccupancyGrid, '/projected_map', latched=True, steady=False),
        'costmap': Stream(OccupancyGrid, '/global_costmap/costmap', latched=True, steady=False),
        'plan': Stream(Path, '/plan', steady=False),
        # golem_slam.workspace.WorkspaceState as JSON
        'workspace': Stream(String, '/workspace/state'),
        # the map cells object memory has seen
        'observed': Stream(OccupancyGrid, '/object_memory/observed', latched=True, steady=False),
        # golem_control's lifecycle state, and the policy that drives the robot, or idle
        'control_state': Stream(String, '/control/state', latched=True, steady=False),
        'control_policy': Stream(String, '/control/active_policy', latched=True, steady=False),
        # the RoboCasa sim's scene task; the real robot has none
        'robocasa_task_name': Stream(String, '/robocasa/task_name', latched=True, steady=False),
        'robocasa_task_goal': Stream(String, '/robocasa/task_goal', latched=True, steady=False),
    }
    for camera in cameras(robot):
        base = f'/realsense/{camera}'
        color = f'{base}/{COLOR_TOPICS[camera]}'
        found[f'{camera}_color'] = Stream(CompressedImage, color)
        # 16UC1 mm on the colour grid, so camera_info is the intrinsics of both images
        found[f'{camera}_depth'] = Stream(
            CompressedImage, f'{base}/aligned_depth_to_color/image_raw/compressedDepth')
        found[f'{camera}_camera_info'] = Stream(CameraInfo, f'{base}/color/camera_info')
        found[f'{camera}_detections'] = Stream(DetectionBundle, f'{color}/detections',
                                               steady=False)
    if robot == 'h12':
        found['estop_triggered'] = Stream(Bool, '/estop/triggered')
        found['estop_plugged_in'] = Stream(Bool, '/estop/plugged_in')
        for arm in ARMS:
            found[f'{arm}_gripper'] = Stream(GripperState, f'/{arm}/gripper/state')
    else:
        for arm in ARMS:
            found[f'{arm}_hand_pressure'] = Stream(Float32MultiArray, f'/{arm}/hand/pressure')
    return found


def actions(robot):
    """Return {name: Endpoint} of the robot's actions; a skill goes by golem_skills' name."""
    skills = {
        'navigate': SkillNavigate, 'grasp': SkillGrasp, 'place': SkillPlace,
        'frontier_explore': SkillFrontierExplore, 'step': SkillStep, 'locate': SkillLocate,
        'apply_wrench': SkillApplyWrench, 'tuck_arms': SkillTuckArms,
    }
    found = {name: Endpoint(kind, f'/skill/{name}', True) for name, kind in skills.items()}
    found.update({
        'retrieve_memory': Endpoint(SkillRetrieveMemory, '/skill/retrieve_memory', False),
        'grasp_frame_target': Endpoint(GraspFrameTarget, '/grasp_frame_target', True),
        'navigate_to_pose': Endpoint(NavigateToPose, '/navigate_to_pose', True),
        'navigate_through_poses': Endpoint(NavigateThroughPoses, '/navigate_through_poses', True),
        # plans only
        'compute_path_to_pose': Endpoint(ComputePathToPose, '/compute_path_to_pose', False),
    })
    if robot == 'h12':
        for arm in ARMS:
            found[f'{arm}_deligrasp'] = Endpoint(DeliGrasp, f'/{arm}/gripper/deligrasp', True)
    return found


def services(robot):
    """Return {name: Endpoint} of the robot's services."""
    found = {
        'sam_segment': Endpoint(SamSegment, '/sam_segment', False),
        'mark_memory_stale': Endpoint(MarkMemoryStale, '/object_memory/mark_stale', False),
        'reset_memory': Endpoint(Trigger, '/golem_skills/reset_memory', False),
        # tells the skills which object a name means, by a box in a camera picture
        'point_object': Endpoint(PointObject, '/golem_skills/point_object', False),
        'save_place': Endpoint(SavePlace, '/places/save', False),
        'list_places': Endpoint(Trigger, '/places/list', False),
    }
    for arm in ARMS:
        if robot == 'h12':
            hand, kinds = 'gripper', {
                'open': Trigger, 'close': Trigger, 'set_position': SetGripperPosition,
                'set_force': SetGripperForce}
        else:
            hand, kinds = 'hand', {
                'open': Trigger, 'close': Trigger, 'set_pose': SetHandPose, 'release': Trigger}
        for name, kind in kinds.items():
            found[f'{arm}_{hand}_{name}'] = Endpoint(kind, f'/{arm}/{hand}/{name}', True)
    return found
