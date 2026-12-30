"""
Draw random grasp-frame goals from a robot's own kinematics: RandomArmGoals.

A goal is the grasp frame's pose at random arm joint angles, so the arm can reach it with
the torso at 0. Only the robot model of golem_ros2_models is used, no controller or policy.
"""
import numpy as np

ARMS = ('left', 'right')
ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
              'wrist_roll', 'wrist_pitch', 'wrist_yaw')
LIMIT_MARGIN = 0.1  # rad kept from each joint limit, more than golem_safety's own margin
TRIES = 1000        # joint draws before draw() gives up


class RandomArmGoals:
    """Draw goals whose arm joints are uniform within their limits and free of collision."""

    def __init__(self, robot):
        """
        Load robot's self-collision model, which holds its grasp frames too.

        Raises ValueError for an unknown robot or one whose model has no grasp frames.
        """
        import pinocchio as pin
        from golem_ros2_models import paths
        self._pin = pin
        urdf, srdf = paths.collision_paths(robot)
        self._model, self._geometry, _ = pin.buildModelsFromUrdf(
            filename=urdf, package_dirs=paths.model_dir(robot))
        self._frames = {}
        for arm in ARMS:
            name = f'{arm}_grasp_frame'
            if not self._model.existFrame(name):
                raise ValueError(f'the {robot} model has no {name}')
            self._frames[arm] = self._model.getFrameId(name)
        self._joints = {
            arm: np.array([self._model.joints[self._model.getJointId(f'{arm}_{j}_joint')].idx_q
                           for j in ARM_JOINTS]) for arm in ARMS}
        self._geometry.addAllCollisionPairs()
        pin.removeCollisionPairs(self._model, self._geometry, srdf)
        self._data = self._model.createData()
        self._geometry_data = pin.GeometryData(self._geometry)

    def draw(self, arms, bounds, rng):
        """
        Return {arm: 4x4 grasp-frame pose, pelvis frame} for arms, or None after TRIES draws.

        bounds: ((x, y, z) lowest, (x, y, z) highest) in m, which every goal lies within.
        rng: a numpy Generator. The body and an arm not drawn are at 0 rad for the collision
        check, wherever the robot has them. The way to the goal is not checked.
        """
        lower, upper = bounds
        for _ in range(TRIES):
            q = self._pin.neutral(self._model)
            for arm in arms:
                i = self._joints[arm]
                q[i] = rng.uniform(self._model.lowerPositionLimit[i] + LIMIT_MARGIN,
                                   self._model.upperPositionLimit[i] - LIMIT_MARGIN)
            self._pin.framesForwardKinematics(self._model, self._data, q)
            goal = {arm: self._data.oMf[self._frames[arm]].homogeneous.copy() for arm in arms}
            if (all(np.all((pose[:3, 3] >= lower) & (pose[:3, 3] <= upper))
                    for pose in goal.values())
                    and not self._pin.computeCollisions(
                        self._model, self._data, self._geometry, self._geometry_data, q, True)):
                return goal
        return None
