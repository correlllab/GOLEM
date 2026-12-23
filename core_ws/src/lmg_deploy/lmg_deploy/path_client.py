"""Ask golem_ompl's arm_planner_server for a joint path of the torso and both arms: PathClient."""

import threading
import time

import numpy as np
import rclpy
from custom_ros_messages.srv import PlanArmTrajectory
from rclpy.context import Context
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import JointState

from lmg_deploy.controller import UPPER_START
from lmg_deploy.goal_planner import GoalRefused, Motion, search_ended

PLAN_SERVICE = "/plan_arm_trajectory"
WAYPOINT_S = 1.0 / 30.0      # s of robot time between a path's waypoints, which the controller interpolates
FRAME_SPEED_MPS = 0.5        # m/s of the faster grasp frame along the path
SEARCH_S = 1.0               # s of steady time for the planner's search
ANSWER_S = 5.0               # s of steady time for the whole answer, the path's shortening and timing included


class PathClient:
    """Call the planner server from the solver process, on a ROS context and thread of its own."""

    def __init__(self, joint_names: list[str], controller):
        """joint_names: the policy's order; controller: for its joint ranges and limits."""
        self._joint_names = list(joint_names)
        self._upper_names = self._joint_names[UPPER_START:]
        context = Context()
        rclpy.init(args=[], context=context, signal_handler_options=SignalHandlerOptions.NO)
        node = Node("marl_deploy_paths", context=context, use_global_arguments=False, start_parameter_services=False)
        self._client = node.create_client(PlanArmTrajectory, PLAN_SERVICE)
        limits = controller.kin.joint_limits
        self._lower, self._upper = limits[:, 0].copy(), limits[:, 1].copy()
        self._lower[UPPER_START:], self._upper[UPPER_START:] = controller.ik_lower, controller.ik_upper
        self._max_acceleration = float(controller.arm_ik["trajectory_max_acc"])
        self._max_velocity = float(controller.arm_ik["trajectory_max_vel"])
        executor = SingleThreadedExecutor(context=context)
        executor.add_node(node)
        # it ends with the process
        threading.Thread(target=executor.spin, name="arm_paths", daemon=True).start()

    def request(self, start: np.ndarray, goal: np.ndarray, measured: np.ndarray) -> Motion:
        """Return the path from start to goal (rad, the torso and both arms) at the measured joints (27,).

        GoalRefused when the server is not there, does not answer in time or finds no path.
        """
        if not self._client.service_is_ready():
            raise GoalRefused(f"golem_ompl's planner is not running ({PLAN_SERVICE}); start it, or send the goal with "
                              "plan false for a straight motion", retry=True)
        request = PlanArmTrajectory.Request()
        request.measured = _joint_state(self._joint_names, measured)
        # a joint sent on its limit may read past it by a rounding error
        low, high = self._lower[UPPER_START:], self._upper[UPPER_START:]
        request.start = _joint_state(self._upper_names, np.clip(start, low, high))
        request.goal_joints = _joint_state(self._upper_names, np.clip(goal, low, high))
        request.position_lower, request.position_upper = self._lower.tolist(), self._upper.tolist()
        request.dt, request.frame_speed = WAYPOINT_S, FRAME_SPEED_MPS
        request.max_acceleration, request.plan_timeout = self._max_acceleration, SEARCH_S
        answered = threading.Event()
        future = self._client.call_async(request)
        future.add_done_callback(lambda _: answered.set())
        deadline = time.monotonic() + ANSWER_S
        while not answered.wait(0.05):
            if search_ended():
                self._client.remove_pending_request(future)
                raise GoalRefused("its search was ended", retry=True)
            if time.monotonic() > deadline:
                self._client.remove_pending_request(future)
                raise GoalRefused(f"golem_ompl's planner did not answer within {ANSWER_S:.0f} s", retry=True)
        response = future.result()
        if response.outcome != PlanArmTrajectory.Response.PLANNED:
            raise GoalRefused(f"no clear path: {response.message}")
        path = np.array([point.positions for point in response.trajectory.points], dtype=np.float64)
        order = [list(response.trajectory.joint_names).index(name) for name in self._upper_names]
        path = path[:, order]
        # slowed as a whole where a joint would outrun the trajectory that follows it
        fastest = float(np.abs(np.diff(path, axis=0)).max()) / WAYPOINT_S if len(path) > 1 else 0.0
        return Motion(path, WAYPOINT_S * max(1.0, fastest / (0.8 * self._max_velocity)))


def _joint_state(names: list[str], positions: np.ndarray) -> JointState:
    """Return the joints' positions (rad) as a JointState."""
    state = JointState()
    state.name = list(names)
    state.position = [float(value) for value in positions]
    return state


def connect(controller):
    """Return the request() of a new PathClient for the solver's controller (goal_planner.Solver's connect)."""
    return PathClient(controller.cfg["joint_names"], controller).request
