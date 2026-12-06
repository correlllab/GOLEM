"""Check the Blocks task (golem_robocasa/blocks_env.py) for both robots.

The env builds, holds the floor, the robot, the table and the six blocks, each block a
different colour and drawn by the cameras; each robot spawns facing the table and clear of it,
as golem_sim spawns it (its robot module's spawn()); and the blocks come to rest on the table
where they started. The robot is frozen at its spawn pose while the blocks settle: the test
steps only the blocks' joints.

Needs RoboCasa and MuJoCo, so it runs in the robocasa container:
ROS_DOMAIN_ID=187 tests/robocasa/run_in_container.sh -p test_blocks_env.py
"""
import functools
import unittest

import mujoco
import numpy as np

import blocks_env
from spawn_scene import import_h12_robot

STEPS = 500  # physics steps the blocks settle for: 1 s
# m: how far a block may be from its start (x, y) and from resting on the table once settled.
SETTLE_TOL = 0.002
# m/s: the fastest a settled block may move.
SETTLE_SPEED = 0.01
# m: the farthest the pelvis may stand from the near row of blocks (measured: the H1-2 0.39,
# the G1 0.47, which is out of its reach), so a spawn pushed further back fails.
MAX_NEAR_ROW_DISTANCE = 0.50
# Geom groups the sims' cameras and viewer draw (h12_sensors.py, viewer_sync.py).
DRAWN_GROUPS = {1, 2}
# Bodies robosuite's Arena adds to every scene: mocap end-effector targets for its GUI.
ARENA_MOCAP_BODIES = {"left_eef_target", "right_eef_target"}
ROBOT_PREFIXES = ("robot0_", "gripper0_")
TABLE_GEOMS = {"table_top"} | {f"table_leg_{i}" for i in range(4)}
BLOCK_NAMES = tuple(name for name, _, _, _ in blocks_env.BLOCKS)


@functools.lru_cache(maxsize=None)
def _h12():
    """Spawn the H1-2 in the Blocks task as its runner does, once per process.

    Returns (env, model, data, pelvis body).
    """
    import h1_2_robosuite
    from sim_names import NameResolver
    h12_robot = import_h12_robot()
    env = h1_2_robosuite.make_kitchen_env("Blocks")
    env.reset()
    model, data = env.sim.model._model, env.sim.data._data
    resolver = NameResolver(model)
    h12_robot.spawn(env, resolver)
    return env, model, data, resolver.body_id("pelvis")


@functools.lru_cache(maxsize=None)
def _g1():
    """Spawn the G1 in the Blocks task as its runner does, once per process.

    Returns (env, model, data, pelvis body).
    """
    from g1 import g1_robot, g1_robosuite
    from g1.sim_names import NameResolver
    env = g1_robosuite.make_kitchen_env("Blocks")
    env.reset()
    model, data = env.sim.model._model, env.sim.data._data
    resolver = NameResolver(model, robot_prefix=env.robots[0].robot_model.naming_prefix)
    g1_robot.spawn(env, resolver)
    return env, model, data, resolver.base_body


def _body_name(model, geom):
    """Return the name of the body that owns geom."""
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[geom])


def _settle_blocks(model, data, steps):
    """Step the physics `steps` times with the robot frozen at its pose, so only the blocks move."""
    block_dofs = np.concatenate([
        np.arange(adr, adr + 6) for adr in (
            model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")]
            for name in BLOCK_NAMES)])
    robot_dofs = np.setdiff1d(np.arange(model.nv), block_dofs)
    qpos = data.qpos.copy()
    block_qpos = np.concatenate([
        np.arange(adr, adr + 7) for adr in (
            model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")]
            for name in BLOCK_NAMES)])
    robot_qpos = np.setdiff1d(np.arange(model.nq), block_qpos)
    for _ in range(steps):
        data.ctrl[:] = 0.0
        mujoco.mj_step(model, data)
        data.qpos[robot_qpos] = qpos[robot_qpos]
        data.qvel[robot_dofs] = 0.0
    mujoco.mj_forward(model, data)


class _BlocksChecks:
    """Check the Blocks task for the robot that `build` spawns."""
    build = None

    def setUp(self):
        """Take the spawned robot from `build` (shared by every test of the class)."""
        self.env, self.model, self.data, self.pelvis = type(self).build()

    def test_scene_is_the_floor_the_robot_the_table_and_the_blocks(self):
        """The scene holds only the floor, the robot, the table's five geoms and one geom per block."""
        model = self.model
        others = {}
        for geom in range(model.ngeom):
            body = _body_name(model, geom)
            if not body.startswith(ROBOT_PREFIXES):
                others.setdefault(body, set()).add(
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom))
        self.assertEqual(set(others), {"world"} | ARENA_MOCAP_BODIES | set(BLOCK_NAMES))
        self.assertEqual(others["world"], {"floor"} | TABLE_GEOMS)
        for name in BLOCK_NAMES:
            self.assertEqual(others[name], {name})

    def test_blocks_are_drawn_coloured_free_cubes(self):
        """Each block is a colliding cube of the configured size, mass and colour, on a free joint, in a drawn group."""
        model = self.model
        colours = set()
        for name, rgba, _, _ in blocks_env.BLOCKS:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            body = model.geom_bodyid[geom]
            self.assertEqual(model.geom_type[geom], mujoco.mjtGeom.mjGEOM_BOX)
            np.testing.assert_allclose(model.geom_size[geom], [blocks_env.BLOCK_SIDE / 2.0] * 3)
            np.testing.assert_allclose(model.geom_rgba[geom], rgba, atol=1e-6)
            self.assertIn(int(model.geom_group[geom]), DRAWN_GROUPS)
            self.assertNotEqual((model.geom_contype[geom], model.geom_conaffinity[geom]), (0, 0))
            self.assertAlmostEqual(float(model.body_mass[body]), blocks_env.BLOCK_MASS)
            self.assertEqual(model.jnt_type[model.body_jntadr[body]], mujoco.mjtJoint.mjJNT_FREE)
            colours.add(tuple(rgba))
        self.assertEqual(len(colours), len(blocks_env.BLOCKS))
        for name in TABLE_GEOMS:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.assertIn(int(model.geom_group[geom]), DRAWN_GROUPS)
            self.assertEqual(model.geom_bodyid[geom], 0)

    def test_signals_are_stubbed(self):
        """The task reports no success, zero reward and a non-empty language goal."""
        self.env.update_state()
        self.assertIs(self.env._check_success(), False)
        self.assertEqual(self.env.reward(), 0.0)
        self.assertTrue(self.env.get_ep_meta()["lang"])

    def test_spawn_faces_the_table_clear_of_it_and_near_the_blocks(self):
        """The robot spawns facing +x, short of the table, touching nothing but the floor, the near row within MAX_NEAR_ROW_DISTANCE."""
        # This runs before the settle test steps the shared sim: unittest sorts tests by name.
        import robosuite_common
        model, data = self.model, self.data
        pos = data.xpos[self.pelvis]
        w, x, y, z = data.xquat[self.pelvis]
        yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        self.assertAlmostEqual(float(yaw), 0.0, places=6)
        self.assertLess(pos[0], blocks_env.TABLE_NEAR_X)
        self.assertEqual(robosuite_common.robot_env_contacts(model, data), [])
        near_x = min(p[0] for p in blocks_env.block_positions().values())
        print(f"\n  {type(self).__name__}: pelvis at x {pos[0]:+.3f} m, y {pos[1]:+.3f} m, "
              f"z {pos[2]:.3f} m; the near row {near_x - pos[0]:.3f} m ahead, the table top "
              f"{blocks_env.TABLE_HEIGHT - pos[2]:+.3f} m from the pelvis")
        self.assertLess(near_x - pos[0], MAX_NEAR_ROW_DISTANCE)
        self.assertLess(abs(pos[1]), 0.05)

    def test_the_blocks_rest_on_the_table(self):
        """After 1 s the blocks lie still on the table at their start (x, y), upright."""
        model, data = self.model, self.data
        _settle_blocks(model, data, STEPS)
        rest_z = blocks_env.TABLE_HEIGHT + blocks_env.BLOCK_SIDE / 2.0
        for name, start in blocks_env.block_positions().items():
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            np.testing.assert_allclose(data.xpos[body][:2], start[:2], atol=SETTLE_TOL, err_msg=name)
            self.assertAlmostEqual(float(data.xpos[body][2]), rest_z, delta=SETTLE_TOL, msg=name)
            self.assertAlmostEqual(abs(float(data.xquat[body][0])), 1.0, places=4, msg=name)
            self.assertLess(float(np.linalg.norm(data.cvel[body])), SETTLE_SPEED, name)


class H12BlocksTests(_BlocksChecks, unittest.TestCase):
    """Check the Blocks task with the H1-2."""

    build = staticmethod(_h12)


class G1BlocksTests(_BlocksChecks, unittest.TestCase):
    """Check the Blocks task with the G1."""

    build = staticmethod(_g1)


if __name__ == "__main__":
    unittest.main()
