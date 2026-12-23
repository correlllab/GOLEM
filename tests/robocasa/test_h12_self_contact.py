"""Check the H1-2's collision shapes: every link has one, and no start posture brings two together.

Both MJCFs are read, the hand-written source with its grippers and the robot.xml generated from
it. The postures are the sim's own: the spawn, the limp upper body and the controller's start-up
arm moves. Needs MuJoCo, NumPy and h12_robot's imports: run it with
tests/robocasa/run_in_container.sh.
"""
import os
import unittest

import mujoco

import robosuite_common
from sim_names import LEG_JOINT_RENAME, ROS_MOTOR_ORDER
from spawn_scene import import_h12_robot

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'CL_Assets')
MJCFS = {
    'robosuite': os.path.join(ASSETS, 'robosuite_assets', 'robots', 'h1_2', 'robot.xml'),
    'mujoco': os.path.join(ASSETS, 'mujoco_assets', 'h1_2_magpie.xml'),
}
# m the pelvis stands above every fixed geom, so that only the robot can touch itself
LIFT = 3.0


def _body(model, geom):
    """Return the name of a geom's body."""
    return model.body(model.geom_bodyid[geom]).name


def _joint_of(model, motor):
    """Return the id of a sim_names.ROS_MOTOR_ORDER joint; robot.xml renames the legs'."""
    names = {motor, LEG_JOINT_RENAME.get(motor, motor)}
    ids = [j for j in range(model.njnt) if model.joint(j).name in names]
    if len(ids) != 1:
        raise AssertionError(f'{len(ids)} joints are named {motor}')
    return ids[0]


def _link(model, geom, links):
    """Return the motor-driven link a geom moves with: a gripper part's is its wrist."""
    body = model.geom_bodyid[geom]
    while body and model.body(body).name not in links:
        body = model.body_parentid[body]
    return model.body(body).name


def _links(model):
    """Return the names of the pelvis and every motor-driven link."""
    return {model.body(model.jnt_bodyid[_joint_of(model, m)]).name
            for m in ROS_MOTOR_ORDER} | {'pelvis'}


class SelfContactTests(unittest.TestCase):
    """Check both MJCFs' shapes against the robot's own start postures."""

    def _models(self):
        """Yield (name, model, qpos indices of the 27 motors)."""
        for name, path in MJCFS.items():
            model = mujoco.MjModel.from_xml_path(path)
            qpos = model.jnt_qposadr[[_joint_of(model, m) for m in ROS_MOTOR_ORDER]]
            yield name, model, qpos

    def test_every_moving_link_collides(self):
        """Arms, legs, torso and pelvis have a colliding shape: none passes through furniture."""
        for name, model, _ in self._models():
            solid = {_body(model, g) for g in range(model.ngeom) if model.geom_contype[g]}
            with self.subTest(mjcf=name):
                self.assertEqual(_links(model) - solid, set())

    def test_no_start_posture_touches_itself(self):
        """The spawn, the limp poses and the start-up arm moves are free of self-contact."""
        h12_robot = import_h12_robot()
        for name, model, motors in self._models():
            spawn = h12_robot._initial_motor_qpos()
            poses = [(motors, spawn)]
            poses += h12_robot._limp_upper_body_poses(model, motors, spawn)
            poses += robosuite_common.startup_arm_poses(
                motors, spawn, h12_robot.STARTUP_ARM_STAGES, h12_robot._ARMS[0])
            data, links = mujoco.MjData(model), _links(model)
            touching = set()
            for index, values in poses:
                mujoco.mj_resetData(model, data)
                data.qpos[2] = LIFT
                data.qpos[index] = values
                mujoco.mj_forward(model, data)
                # the bars of a gripper's linkage overlap in every pose
                touching |= {tuple(sorted((_body(model, c.geom1), _body(model, c.geom2))))
                             for c in data.contact if c.dist < 0
                             and _link(model, c.geom1, links) != _link(model, c.geom2, links)}
            with self.subTest(mjcf=name):
                self.assertEqual(touching, set())


if __name__ == '__main__':
    unittest.main()
