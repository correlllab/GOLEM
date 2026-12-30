"""
Predict whether golem_control's arm guard would stop a move, before it is sent.

The arm server refuses a goal whose end touches the robot's own body, but it stops a move that
only closes on the body too fast on the way, and a stopped arm ends the run. BodyMoves runs the
whole-body controller itself, with its goal search and its trajectory limits, on arms that follow
their targets exactly, and has the guard's own rule judge every control tick, with RESERVE_M more
room than the guard keeps.

Poses are 4x4 matrices in the pelvis frame, lengths metres, angles radians.
"""

from dataclasses import dataclass
import os
from typing import Optional

from ament_index_python.packages import get_package_share_directory
from golem_control.controllers.arm_guard import BRAKE_MPS2, MARGIN_M, REACT_S
from golem_control.controllers.whole_body import (
    load_whole_body_config, policy_key, WholeBodyController, WholeBodyState)
from golem_safety.arm_guard import ArmGuard, spheres_path
import numpy as np
from scipy.spatial.transform import Rotation

# SAFETY: m of room beyond the guard's. In six recorded simulator runs the moves predicted to
# have less than 45 mm came at most 14 mm nearer to a stop. Unmeasured on the real H1-2
RESERVE_M = 0.025
ARM_INDEX = {'left': 0, 'right': 1}
# rad/s: slower arms have arrived; s a goal's motion may take
AT_REST = 0.01
SETTLE_S = 5.0
LEVEL = np.array([1.0, 0.0, 0.0, 0.0])
NO_OFFSET = {'roll_deg': 0.0, 'pitch_deg': 0.0, 'yaw_deg': 0.0, 'rotate_gyro': False}


@dataclass(frozen=True)
class BodyCheck:
    """Say whether the arm guard would let the moves pass."""

    # why not, or None when it would
    why: Optional[str]
    # the least distance between watched links on the way, m, and which
    distance_m: float
    nearest: str
    # the joints at the end, rad, in the order of the names asked with
    positions: tuple


class _Still:
    """Stand in for a policy's network: the legs hold and the arms get no correction."""

    def __init__(self, count):
        """Return `count` zeros on every call."""
        self._out = np.zeros(count)

    def reset(self):
        """Keep nothing."""

    def __call__(self, obs):
        """Return the zeros."""
        return self._out


def shipped_config(robot):
    """Return the config of the whole-body policy that golem_control starts by default."""
    share = get_package_share_directory('golem_control')
    return load_whole_body_config(os.path.join(share, 'policies', f'lmg_{robot}'), robot)


def shipped_policy(robot):
    """Return what /control/active_policy says while shipped_config()'s policy runs."""
    return policy_key(shipped_config(robot).get('source'))


class BodyMoves:
    """Play arm goals on the whole-body controller without a robot."""

    def __init__(self, robot):
        """Build `robot`'s controller and its guard with the reserve."""
        cfg = shipped_config(robot)
        self._control = WholeBodyController(
            cfg, imu_calibration=NO_OFFSET, legs_runtime=_Still(int(cfg['legs']['num_actions'])),
            arms_runtime=_Still(int(cfg['arms']['num_actions'])))
        profile = self._control.profile
        self.joints = list(profile.body_joints)
        self._guard = ArmGuard(profile.urdf_path, self.joints, MARGIN_M + RESERVE_M, REACT_S,
                               BRAKE_MPS2, spheres_path(profile.robot))

    def _body_q(self, names, positions):
        """Return every body joint's angle; ValueError when a name is missing."""
        measured = dict(zip(names, positions))
        missing = [joint for joint in self.joints if joint not in measured]
        if missing:
            # SAFETY: a joint taken for 0 would put a leg or the torso where it is not
            raise ValueError(f'no measured angle of {", ".join(missing)}')
        return np.array([measured[joint] for joint in self.joints], dtype=float)

    def check(self, names, positions, goals):
        """
        Return the BodyCheck of `goals`, each sent once the one before it has ended.

        `names`, `positions`: every measured body joint. `goals`: {arm: the grasp frame's pose}.
        SAFETY: a pair of links that starts within the reserve may part, but not close.
        """
        control, slots = self._control, self._control.upper_slots
        q, dq = self._body_q(names, positions), np.zeros(len(self.joints))
        closest = [np.inf, '']

        def state():
            """Return the predicted state, the pelvis level."""
            return WholeBodyState(q=q.copy(), dq=dq.copy(), quat=LEVEL, gyro=np.zeros(3))

        def result(why):
            """Return the BodyCheck at the joints reached."""
            ends = dict(zip(self.joints, q))
            return BodyCheck(why, float(closest[0]), closest[1], tuple(
                float(ends.get(name, value)) for name, value in zip(names, positions)))

        control.reset(state())
        control.hold_joints(q)
        for number, goal in enumerate(goals, 1):
            where = f'on move {number} of {len(goals)}'
            control.request_grasp_goal({ARM_INDEX[arm]: self._grasp(T)
                                        for arm, T in goal.items()})
            for tick in range(round(SETTLE_S / control.dt)):
                control.step(state())
                fault = control.take_arm_fault()
                if fault:
                    return result(f'{fault}, {where}')
                q, dq = q.copy(), np.zeros(len(q))
                q[slots], dq[slots] = control.arm_pipeline.ik_q, control.arm_pipeline.traj_v
                distances = self._guard.distances(q)
                pair = int(np.argmin(distances))
                if distances[pair] < closest[0]:
                    closest[:] = distances[pair], ' to '.join(self._guard.links(pair))
                breach = self._guard.check(q, dq)
                if breach is not None:
                    return result(f'the arm guard could stop it: {breach}, {where}')
                if tick and np.abs(dq).max() < AT_REST:
                    break
            else:
                return result(f'the arms do not come to rest {where}')
        return result(None)

    @staticmethod
    def _grasp(T):
        """Return a 4x4 pose as the controller takes it: m, and wxyz."""
        x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
        return np.array(T[:3, 3], dtype=float), np.array([w, x, y, z])
