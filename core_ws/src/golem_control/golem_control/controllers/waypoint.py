"""
Hold the command of a policy whose legs walk to a pose instead of following a velocity.

The legs of such a policy see the way left to a goal and close it themselves; its arms and its gait
clock see the velocity that closes it. The arithmetic is the training's (WaypointCommand in the
loco-manipulation game). No ROS here.
"""

import numpy as np

__all__ = ['KEYS', 'WaypointCommand', 'check_waypoint', 'way_left']

# the keys of an export's `waypoint` block
KEYS = (
    'cap',             # m: a goal farther away is shown this far, on the line to it
    'speed_gain',      # 1/s: reference velocity per m left
    'turn_gain',       # 1/s: reference turn rate per rad left
    'max_speed',       # m/s, in any direction
    'max_turn_rate',   # rad/s
    'arrive_pos',      # m: arrived within this and arrive_yaw
    'arrive_yaw',      # rad
    'restart_pos',     # m: walks again past this or restart_yaw
    'restart_yaw',     # rad
)


def check_waypoint(block: dict) -> None:
    """Raise ValueError unless block holds exactly KEYS, each a positive number that fits."""
    if not isinstance(block, dict) or set(block) != set(KEYS):
        raise ValueError(f'waypoint must hold exactly {", ".join(KEYS)}, not {block!r}')
    for key in KEYS:
        value = block[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
            0.0 < value < np.inf
        ):
            raise ValueError(f'waypoint: {key} is {value!r}, not a positive number')
    for kind in ('pos', 'yaw'):
        if block[f'arrive_{kind}'] > block[f'restart_{kind}']:
            raise ValueError(f'waypoint: arrive_{kind} is larger than restart_{kind}')
    for most, gain, shown in (('max_speed', 'speed_gain', block['cap']),
                              ('max_turn_rate', 'turn_gain', np.pi)):
        if block[most] / block[gain] > shown:
            raise ValueError(f'waypoint: {most} / {gain} is over the {shown:.3g} that is shown')


def _at_most(xy: np.ndarray, length: float) -> np.ndarray:
    """Return xy, shortened to length if it is longer."""
    norm = float(np.linalg.norm(xy))
    return xy * (length / norm) if norm > length else xy


def way_left(goal: np.ndarray, pose: np.ndarray) -> np.ndarray:
    """
    Return the way from pose to goal: x, y (m) in pose's heading frame and the turn (rad).

    goal, pose: (x, y, yaw) in one fixed frame, both yaws unwrapped; the turn is in [-pi, pi].
    """
    (dx, dy, turn), (cos, sin) = goal - pose, (np.cos(pose[2]), np.sin(pose[2]))
    return np.array([cos * dx + sin * dy, cos * dy - sin * dx, np.clip(turn, -np.pi, np.pi)])


class WaypointCommand:
    """
    Keep what the actors see of the command: the way left and the velocity that closes it.

    left: x, y (m) in the heading frame and the turn (rad), for the legs. reference: m/s, m/s and
    rad/s, for the arms. arrived: whether the robot stands, by order or at its goal.
    """

    def __init__(self, block: dict, zero_cmd_eps: float, filter_share: float):
        """
        Take an export's waypoint block; start standing.

        zero_cmd_eps: a velocity whose norm is under this is standing. filter_share: the share of
        the way to the reference that the gait's velocity makes in one step.
        """
        self.cfg = {key: float(block[key]) for key in KEYS}
        self.zero_cmd_eps, self.filter_share = float(zero_cmd_eps), float(filter_share)
        self._gains = np.array([self.cfg['speed_gain']] * 2 + [self.cfg['turn_gain']])
        self.stand()

    def stand(self) -> None:
        """
        Show no way left, wherever the robot drifts, until the next order.

        SAFETY: a place held in the odometry's frame would walk a standing robot after every jump
        and drift of it.
        """
        self._set(np.zeros(3), np.zeros(3), arrived=True)
        self._forget_goal()

    def drive(self, velocity: np.ndarray) -> None:
        """Walk at velocity (m/s, m/s, rad/s): the goal stays as far ahead as asks for it."""
        if float(np.linalg.norm(velocity)) < self.zero_cmd_eps:
            self.stand()
            return
        velocity = self._held(np.asarray(velocity, dtype=np.float64))
        self._set(velocity / self._gains, velocity, arrived=False)
        self._forget_goal()

    def go_to(self, goal: np.ndarray, pose: np.ndarray) -> None:
        """
        Walk from the measured pose to goal, as way_left takes them; call it every step.

        A new goal is walked to however near it is; one reached, only past the restart limits.
        """
        cfg, left = self.cfg, way_left(goal, pose)
        if self._goal is not None and not np.array_equal(goal, self._goal):
            self._reached = False
        self._goal = np.array(goal)
        distance, turn = float(np.linalg.norm(left[:2])), abs(float(left[2]))
        near = 'restart' if self._reached else 'arrive'
        self._reached = distance < cfg[f'{near}_pos'] and turn < cfg[f'{near}_yaw']
        left = np.append(_at_most(left[:2], cfg['cap']), left[2])
        self._set(left, np.zeros(3) if self._reached else self._closing(left), self._reached)

    def resume(self, arrived: bool) -> None:
        """Make the next go_to go on from arrived, whatever its goal."""
        self.arrived = self._reached = bool(arrived)
        self._goal = None

    def _set(self, left: np.ndarray, reference: np.ndarray, arrived: bool) -> None:
        """Store what the actors see."""
        self.left, self.reference, self.arrived = left, reference, arrived

    def _forget_goal(self) -> None:
        """Make the next goal a new one."""
        self._goal, self._reached = None, False

    def _held(self, velocity: np.ndarray) -> np.ndarray:
        """Return velocity within max_speed and max_turn_rate."""
        most = self.cfg['max_turn_rate']
        return np.append(_at_most(velocity[:2], self.cfg['max_speed']),
                         np.clip(velocity[2], -most, most))

    def _closing(self, left: np.ndarray) -> np.ndarray:
        """Return the velocity that closes left; with little left a turn that keeps the gait on."""
        velocity = self._held(left * self._gains)
        least = 2.0 * self.zero_cmd_eps
        if float(np.linalg.norm(velocity)) < least:
            velocity[2] = -least if left[2] < 0.0 else least
        return velocity

    def low_passed(self, slow: np.ndarray) -> np.ndarray:
        """Return slow one step closer to the reference, never over it in speed or turn rate."""
        slow = slow + self.filter_share * (self.reference - slow)
        most = abs(float(self.reference[2]))
        return np.append(_at_most(slow[:2], float(np.linalg.norm(self.reference[:2]))),
                         np.clip(slow[2], -most, most))
