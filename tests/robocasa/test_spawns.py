"""Check the start positions (spawns.yaml): every scene has one, and both robots stand there with room.

The scenes are built as the sims build them, so run it with tests/robocasa/run_in_container.sh.
"""
import contextlib
import io
import types
import unittest

import mujoco
import numpy as np
import yaml

import spawns
from spawn_room import robot_env_gap, start_gap
from spawn_scene import SCENE, free_qadr, import_h12_robot, load

LAYOUTS = range(1, 61)   # RoboCasa's kitchens
KITCHEN_ROOM = 0.20      # m the H1-2 keeps free in a kitchen, the arms' start-up moves included
G1_LAYOUTS = (4, 7, 17)  # the kitchens with the least room
# m each robot keeps free in the other scenes; the battery cell's modules are within the H1-2's reach
SCENE_ROOM = {('h12', 'Battery'): 0.015}
SCENE_ROOM_DEFAULT = 0.05
# SCENE with a second robot geom behind the hand, in the same body.
TWO_GEOMS = SCENE.replace(
    '<geom name="robot0_hand"',
    '<geom name="robot0_back" type="box" pos="-0.1 0 0" size="0.1 0.1 0.1"/><geom name="robot0_hand"')


def _robot(name):
    """Return the sim's robot object and the qpos indices its resolver gives the body motors."""
    if name == 'h12':
        return import_h12_robot().H12Robot(), lambda resolver: resolver.motor_qpos
    from g1.g1_robot import G1Robot
    return G1Robot(), lambda resolver: resolver.body.qpos


def _spawned(name, task, layout=None, style=None):
    """Spawn the robot in a scene as golem_sim does; return (env, model, data, pelvis body, body motors' qpos indices)."""
    robot, motors = _robot(name)
    with contextlib.redirect_stdout(io.StringIO()):
        env = robot.make_env(task, layout, style, 0)
        env.reset()
        resolver = robot.make_resolver(env)
        robot.spawn(env, resolver)
    return env, env.sim.model._model, env.sim.data._data, robot.odom_body(env, resolver), motors(resolver)


class FileTests(unittest.TestCase):
    """Check spawns.yaml and its lookup."""

    def test_every_scene_has_a_start(self):
        """Every RoboCasa layout has a start, and every other task has one for each robot."""
        table = yaml.safe_load(spawns.SPAWNS.read_text())
        self.assertEqual(sorted(table['kitchens']), list(LAYOUTS))
        robot = _robot('h12')[0]
        self.assertEqual(sorted(table['scenes']), sorted(robot.own_tasks))
        for scene, starts in table['scenes'].items():
            self.assertEqual(sorted(starts), ['g1', 'h12'], scene)

    def test_a_scene_without_a_start_is_refused(self):
        """A layout or a scene the file does not hold raises, instead of starting somewhere."""
        with self.assertRaisesRegex(KeyError, 'layout 61'):
            spawns.spawn_pose(types.SimpleNamespace(layout_id=61), 'h12')
        with self.assertRaisesRegex(KeyError, 'SimpleNamespace'):
            spawns.spawn_pose(types.SimpleNamespace(), 'h12')


class GapTests(unittest.TestCase):
    """Check spawn_room.robot_env_gap, which the room at a start is measured with."""

    def _gap(self, m, d):
        """Return the gap, capped at 0.2 m, after mj_forward."""
        mujoco.mj_forward(m, d)
        return robot_env_gap(m, d, 0.2)

    def test_ignores_floor_and_caps_at_margin(self):
        """The floor does not count toward the gap, which is capped at the margin."""
        m, d = load()
        d.qpos[free_qadr(m)] = -2.0          # far from the counter
        d.qpos[free_qadr(m) + 2] = 0.12      # hand box 2 cm above the floor plane
        self.assertAlmostEqual(self._gap(m, d), 0.2, places=9)

    def test_sees_near_pairs_inside_multi_geom_bodies(self):
        """The gap sees a pair MuJoCo's midphase culls in a multi-geom body, and restores the flags."""
        m, d = load(TWO_GEOMS)
        d.qpos[free_qadr(m)] = -0.22          # hand front 2 cm from the counter face
        self.assertAlmostEqual(self._gap(m, d), 0.02, places=6)
        self.assertFalse(m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_MIDPHASE, 'model flags restored')

    def test_negative_when_overlapping(self):
        """The gap is negative while the robot overlaps the counter."""
        m, d = load()
        self.assertLess(self._gap(m, d), 0.0)


class StartTests(unittest.TestCase):
    """Check where the robots stand once spawned."""

    def _check(self, name, task, room, layout=None, style=None):
        """Assert that the robot stands exactly at the file's start with room (m) in every start posture."""
        env, model, data, pelvis, motors = _spawned(name, task, layout, style)
        (x, y), quat = spawns.spawn_pose(env, name)
        np.testing.assert_allclose(data.xpos[pelvis][:2], (x, y), atol=1e-9)
        self.assertAlmostEqual(abs(float(data.xquat[pelvis] @ quat)), 1.0, places=9)
        if layout is not None:
            floors = [g for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX
                      and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or '').startswith('floor')]
            self.assertTrue(any(np.all(np.abs(data.geom_xmat[g].reshape(3, 3).T @ (data.xpos[pelvis] - data.geom_xpos[g]))[:2]
                                       <= model.geom_size[g][:2]) for g in floors), 'outside the kitchen')
        gap = start_gap(name, model, data, motors, 1.0)
        print(f'  {name} {task} {layout or ""}: {gap:.3f} m free', flush=True)
        self.assertGreaterEqual(gap, room - 1e-6)

    def test_h12_has_room_in_every_kitchen(self):
        """The H1-2 stands at each kitchen's start, inside the room, KITCHEN_ROOM clear, in a style of its own per layout."""
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                self._check('h12', 'TurnOnSinkFaucet', KITCHEN_ROOM, layout, style=layout)

    def test_the_task_does_not_move_the_start(self):
        """A task at another fixture starts the H1-2 at the same place."""
        self._check('h12', 'OpenFridge', KITCHEN_ROOM, 1, style=1)

    def test_g1_has_room_in_the_tightest_kitchens(self):
        """The smaller G1 stands at the same starts, KITCHEN_ROOM clear."""
        for layout in G1_LAYOUTS:
            with self.subTest(layout=layout):
                self._check('g1', 'TurnOnSinkFaucet', KITCHEN_ROOM, layout, style=1)

    def test_both_robots_have_room_in_the_other_scenes(self):
        """Each robot stands at its own start in every scene without a kitchen."""
        for scene, starts in yaml.safe_load(spawns.SPAWNS.read_text())['scenes'].items():
            for name in starts:
                with self.subTest(scene=scene, robot=name):
                    self._check(name, scene, SCENE_ROOM.get((name, scene), SCENE_ROOM_DEFAULT))


if __name__ == '__main__':
    unittest.main()
