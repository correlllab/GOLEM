"""
Simulate the H1-2 for the hand calibration's node: a swaying robot's topics and an arm server.

World is a ground truth without any code of the collector: the feet stand, the pelvis sways and
turns over them, and every camera and mount frame is turned about several axes, so a transform
that is transposed, inverted, swapped or taken at the wrong time gives a wrong pose.

SAFETY: importing this sets the ROS domain to 61, localhost only. It is never 0.
"""

import math
import os
import threading
import time

os.environ['ROS_DOMAIN_ID'] = '61'
os.environ['ROS_LOCALHOST_ONLY'] = '1'

from builtin_interfaces.msg import Time as TimeMsg  # noqa: E402
import cv2  # noqa: E402
from custom_ros_messages.action import GraspFrameTarget  # noqa: E402
from geometry_msgs.msg import TransformStamped  # noqa: E402
from golem_sys_id.hand_calibration import collector  # noqa: E402
from golem_sys_id.hand_calibration.settings import load_settings  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.action import ActionServer, CancelResponse, GoalResponse  # noqa: E402
from rclpy.callback_groups import ReentrantCallbackGroup  # noqa: E402
from rclpy.executors import MultiThreadedExecutor  # noqa: E402
from rclpy.qos import (  # noqa: E402
    DurabilityPolicy, qos_profile_sensor_data, QoSProfile, ReliabilityPolicy)
from rclpy.time import Time  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from sensor_msgs.msg import CameraInfo, CompressedImage, JointState  # noqa: E402
from std_msgs.msg import Bool, String  # noqa: E402
from test_calibration_board import CAMERAS, render  # noqa: E402
from tf2_msgs.msg import TFMessage  # noqa: E402
from unitree_hg.msg import LowState  # noqa: E402

DOMAIN = 61
CONFIG = os.path.join(os.path.dirname(__file__), '..', 'config', 'h12', 'hand_calibration.yaml')
Result = GraspFrameTarget.Result
CAMERA = '/realsense/left_hand/color'
OPTICAL = 'left_hand_optical'
# the knee moves all the time, and is no joint of an arm
JOINTS = ['torso_joint', 'left_shoulder_pitch_joint', 'left_elbow_joint', 'left_wrist_yaw_joint',
          'left_knee_joint']


def pose(turn, xyz):
    """Return the 4x4 pose at `xyz` (m) turned by the rotation vector `turn` (rad)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(turn).as_matrix()
    T[:3, 3] = xyz
    return T


T_WRIST_MOUNT = pose((0.1, 0.2, -0.3), (0.05, 0.01, 0.0))
T_MOUNT_OPTICAL = pose((1.0, -0.4, 0.7), (0.0, 0.01, 0.02))
T_FEET = pose((0.0, 0.0, 0.1), (0.02, -0.2, 0.0))
T_PELVIS_LIDAR = pose((0.0, 0.0, 0.0), (0.0, 0.0, 0.7))


class World:
    """Hold where everything is; a test may change it."""

    def __init__(self):
        """Stand still at the origin."""
        self.hand_x = 0.4
        self.T_odom_foot = pose((0.0, 0.0, 0.7), (1.0, 2.0, 0.05))

    @staticmethod
    def foot_pelvis(t):
        """Return the pelvis in the left foot's frame at `t` s, swaying."""
        return pose((0.03 * math.sin(3 * t), 0.04 * math.cos(2 * t), 0.02 * math.sin(t)),
                    (0.01 * math.sin(2 * t), -0.1 + 0.012 * math.cos(3 * t), 0.95))

    def pelvis_wrist(self):
        """Return the wrist in the pelvis frame."""
        return pose((0.3, -0.5, 0.9), (self.hand_x - 0.15, 0.2, 0.1))

    def pelvis_mount(self):
        """Return the camera's mount in the pelvis frame."""
        return self.pelvis_wrist() @ T_WRIST_MOUNT

    def pelvis_optical(self):
        """Return the camera's optical frame in the pelvis frame."""
        return self.pelvis_mount() @ T_MOUNT_OPTICAL

    @staticmethod
    def knee(t):
        """Return the knee's angle (rad) at `t` s: always moving, 0.5 rad/s."""
        return 0.5 * math.fmod(t, 1000.0)


def edge(parent, child, T, stamp):
    """Return the TransformStamped of a 4x4 pose."""
    message = TransformStamped()
    message.header.frame_id, message.child_frame_id = parent, child
    message.header.stamp = stamp
    vector, turn = message.transform.translation, message.transform.rotation
    vector.x, vector.y, vector.z = (float(v) for v in T[:3, 3])
    turn.x, turn.y, turn.z, turn.w = (
        float(v) for v in Rotation.from_matrix(T[:3, :3]).as_quat())
    return message


class FakeRobot:
    """Publish a standing robot's topics and serve its arm goals, on a thread of its own."""

    def __init__(self, camera=True, color='image_rect_raw/compressed', foot=True, state=True,
                 odometry=False, T_foot_board=None, image_offset_s=0.0):
        """
        Start publishing.

        `camera`, `foot`, `state`, `odometry`: publish the hand camera's images, the feet's TF,
        /lowstate and the odometry's TF. `T_foot_board`: a board to render in the images, fixed
        to the left foot's frame; without it they are not even images. `image_offset_s`: s the
        camera's clock is ahead of the robot's.
        """
        self.context = rclpy.context.Context()
        rclpy.init(context=self.context, domain_id=DOMAIN)
        self.node = rclpy.create_node('fake_robot', context=self.context)
        self.world = World()
        self.beat, self.beating, self.moving, self.tf_on = True, True, False, True
        # the state's messages, their tick, and /joint_states, which outlives a frozen state
        self.state, self.ticking, self.joints_on = state, True, True
        self.odometry = odometry
        self.angle, self.tick = 0.0, 0
        # what the next goal does: an (outcome, message), 'hang' until canceled, or
        # 'deaf', which refuses to be canceled
        self.behaviour = (Result.REACHED, 'ok')
        # s before a goal is answered
        self.answer_after = 0.0
        self.goals, self.canceled, self.ended = [], threading.Event(), threading.Event()
        self.errors = (0.1, 0.1)
        self.release = threading.Event()
        self.foot, self.T_foot_board = foot, T_foot_board
        self.image_offset_s = image_offset_s
        node, group = self.node, ReentrantCallbackGroup()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.policy = node.create_publisher(String, '/control/active_policy', latched)
        self.heartbeat = node.create_publisher(Bool, '/safety/heartbeat', 10)
        self.lowstate = node.create_publisher(LowState, '/lowstate', QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE)) if state else None
        self.joints = node.create_publisher(JointState, '/joint_states', 50)
        self.tf = node.create_publisher(TFMessage, '/tf', 50)
        # two publishers of /tf_static, as on the robot
        self.statics = [node.create_publisher(TFMessage, '/tf_static', latched) for _ in 'ab']
        self.statics[0].publish(TFMessage(transforms=[
            edge('left_wrist', 'lg_mount', T_WRIST_MOUNT, TimeMsg())]))
        self.statics[1].publish(TFMessage(transforms=[
            edge('lg_mount', OPTICAL, T_MOUNT_OPTICAL, TimeMsg())]))
        self.info = node.create_publisher(CameraInfo, f'{CAMERA}/camera_info',
                                          qos_profile_sensor_data)
        self.images = node.create_publisher(
            CompressedImage, f'{CAMERA}/{color}', qos_profile_sensor_data) if camera else None
        self.server = ActionServer(
            node, GraspFrameTarget, '/grasp_frame_target', self._execute, callback_group=group,
            goal_callback=self._goal, cancel_callback=self._cancel)
        node.create_timer(0.05, self._tick, callback_group=group)
        if self.images:
            node.create_timer(0.05 if T_foot_board is None else 0.25, self._image,
                              callback_group=group)
        self.executor = MultiThreadedExecutor(6, context=self.context)
        self.executor.add_node(node)
        self.closing = False
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()

    def _spin(self):
        """Run the callbacks until close()."""
        while not self.closing:
            self.executor.spin_once()

    def now(self):
        """Return (the stamp of now, the same in s)."""
        now = self.node.get_clock().now()
        return now.to_msg(), now.nanoseconds * 1e-9

    def _tick(self):
        """Publish one sample of everything but the images, all at one stamp."""
        if self.beating:
            self.heartbeat.publish(Bool(data=self.beat))
        if self.state:
            self.tick += self.ticking
            self.lowstate.publish(LowState(tick=self.tick))
        stamp, t = self.now()
        if self.moving:
            self.angle += 0.01
        joints = JointState(name=JOINTS,
                            position=[0.0, self.angle, 0.2, 0.3, self.world.knee(t)])
        joints.header.stamp = stamp
        if self.joints_on:
            self.joints.publish(joints)
        T_pelvis_foot = np.linalg.inv(self.world.foot_pelvis(t))
        edges = [edge('pelvis', 'left_wrist', self.world.pelvis_wrist(), stamp),
                 edge('pelvis', 'livox_link', T_PELVIS_LIDAR, stamp)]
        edges += [edge('pelvis', f'{side}_{part}', pose((0, 0, 0), (
                      self.world.hand_x - back, y, 0.1)), stamp)
                  for side, y in (('left', 0.2), ('right', -0.2))
                  for part, back in (('grasp', 0.0), ('shoulder_yaw_link', 0.6),
                                     ('elbow_link', 0.4), ('wrist_roll_link', 0.3),
                                     ('wrist_yaw_link', 0.2))]
        if self.foot:
            edges += [edge('pelvis', 'left_ankle_roll_link', T_pelvis_foot, stamp),
                      edge('pelvis', 'right_ankle_roll_link', T_pelvis_foot @ T_FEET, stamp)]
        if self.odometry:
            edges.append(edge('odom', 'pelvis',
                              self.world.T_odom_foot @ self.world.foot_pelvis(t), stamp))
        if self.tf_on:
            self.tf.publish(TFMessage(transforms=edges))
        K, D, (width, height) = CAMERAS['left']
        self.info.publish(CameraInfo(width=width, height=height, distortion_model='plumb_bob',
                                     d=list(D), k=list(K.ravel())))

    def _image(self):
        """Publish an image, of the board as the camera sees it at the image's stamp."""
        stamp, t = self.now()
        image = CompressedImage(format='rgb8; jpeg compressed bgr8', data=b'\xff\xd8jpeg')
        image.header.stamp, image.header.frame_id = stamp, OPTICAL
        if self.image_offset_s:
            image.header.stamp = Time(
                nanoseconds=int((t + self.image_offset_s) * 1e9)).to_msg()
        if self.T_foot_board is not None:
            pixels = render(self.cam_board(t), CAMERAS['left'], seed=int(t * 10) % 999)
            image.data = cv2.imencode('.jpg', pixels, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes()
        self.images.publish(image)

    def cam_board(self, t):
        """Return the board in the camera's optical frame at `t` s."""
        return np.linalg.inv(
            self.world.foot_pelvis(t) @ self.world.pelvis_optical()) @ self.T_foot_board

    def _goal(self, request):
        """Accept a goal, late when a test says so."""
        time.sleep(self.answer_after)
        return GoalResponse.ACCEPT

    def _cancel(self, handle):
        """Accept a cancel unless deaf."""
        if self.behaviour == 'deaf':
            return CancelResponse.REJECT
        self.canceled.set()
        return CancelResponse.ACCEPT

    def _execute(self, handle):
        """Do what `behaviour` says with a goal."""
        self.goals.append(handle.request)
        try:
            feedback = GraspFrameTarget.Feedback()
            while self.behaviour in ('hang', 'deaf') and not self.release.is_set():
                feedback.left_error_m, feedback.left_error_rad = self.errors
                handle.publish_feedback(feedback)
                if handle.is_cancel_requested:
                    handle.canceled()
                    return Result(outcome=Result.CANCELED, message='canceled')
                time.sleep(0.02)
            handle.succeed()
            outcome, message = self.behaviour if isinstance(self.behaviour, tuple) else (0, '')
            return Result(outcome=outcome, message=message)
        finally:
            self.ended.set()

    def close(self):
        """Stop."""
        self.release.set()
        # out of the executor's wait before shutdown() destroys what that uses
        self.closing = True
        self.executor.create_task(lambda: None)
        self.thread.join(timeout=2.0)
        self.executor.shutdown(timeout_sec=2.0)
        self.node.destroy_node()
        rclpy.shutdown(context=self.context)


class Rig:
    """Hold a FakeRobot and the collector's Robot connected to it."""

    def __init__(self, monkeypatch, real_robot=False, **changes):
        """Start both; `real_robot` is the collector's, `changes` are FakeRobot's."""
        monkeypatch.setattr(collector, 'START_WAIT_S', 3.0)
        monkeypatch.setattr(collector, 'CANCEL_WAIT_S', 0.5)
        monkeypatch.setattr(collector, 'WARN_EVERY_S', 0.5)
        monkeypatch.setattr(collector, 'END_WAIT_S', 2.0)
        monkeypatch.setattr(collector, 'reach_profile', lambda robot: type('Profile', (), {
            'pinch_frames': {'left': 'left_grasp', 'right': 'right_grasp'}}))
        self.fake = FakeRobot(**changes)
        rclpy.init(domain_id=DOMAIN, signal_handler_options=collector.SignalHandlerOptions.NO)
        self.interrupted, self.said = threading.Event(), []
        self.robot = collector.Robot(load_settings(CONFIG), ('left',), self.interrupted,
                                     self.said.append, real_robot)
        self._open = True

    def warnings(self):
        """Return what was said that asks for the estop."""
        return [text for text in self.said if 'estop' in text.lower()]

    def later(self, seconds, call):
        """Run `call()` in `seconds`."""
        timer = threading.Timer(seconds, call)
        timer.daemon = True
        timer.start()

    def goes(self, watch=None, timeout_s=5.0, target=None):
        """Send the left hand somewhere and return the Moved."""
        target = pose((0, 0, 0), (0.45, 0.2, 0.1)) if target is None else target
        return self.robot.move({'left': target}, timeout_s, watch)

    def leave(self):
        """Stop the collector's side, as its program does when it ends."""
        if self._open:
            self._open = False
            self.robot.close()
            rclpy.try_shutdown()

    def close(self):
        """Stop both."""
        self.leave()
        self.fake.close()
