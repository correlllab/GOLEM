"""Check the Blocks tasks (golem_robocasa/blocks_env.py) for both robots, at every table height.

For each task name (blocks_env.TASKS, one table height each) the env builds, holds the floor, the room's four walls, the robot, the table and the six blocks, each block a
different colour and drawn by the cameras; each robot spawns facing the table and clear of it,
as golem_sim spawns it (its robot module's spawn()), inside walls that leave room to back off
and step around; the room is not symmetric about the robot; and the blocks come to rest on the table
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
# m: the farthest the pelvis may stand from the near row of blocks at any height: the H1-2's
# arm reach at the 0.85 m table, about 0.55 m ahead of the pelvis (not checked by this test), so
# a spawn pushed further back fails. Measured: 0.39-0.55 m for both robots, more for a taller
# table (it meets the body further from the pelvis), with the spawn search's 0.04 m steps.
MAX_NEAR_ROW_DISTANCE = 0.55
# m: float rounding allowed at MAX_NEAR_ROW_DISTANCE.
DISTANCE_TOL = 1e-6
# Geom groups the sims' cameras and viewer draw (h12_sensors.py, viewer_sync.py).
DRAWN_GROUPS = {1, 2}
# Bodies robosuite's Arena adds to every scene: mocap end-effector targets for its GUI.
ARENA_MOCAP_BODIES = {"left_eef_target", "right_eef_target"}
ROBOT_PREFIXES = ("robot0_", "gripper0_")
TABLE_GEOMS = {"table_top"} | {f"table_leg_{i}" for i in range(4)}
WALL_GEOMS = set(blocks_env.room_walls())
# m: the least floor the walls must leave behind the origin (GOLEM_SPAWN_BACKOFF's 2 m and a
# step), to each side of the robot and beyond the table's far edge.
MIN_BACK_CLEARANCE = 2.5
MIN_SIDE_CLEARANCE = 2.0
MIN_FRONT_CLEARANCE = 2.0
# m: the farthest a wall may stand from the origin, so the 3 m navigation scan sees it.
MAX_WALL_DISTANCE = 3.0
MIN_WALL_HEIGHT = 2.2
BLOCK_NAMES = tuple(name for name, _, _, _ in blocks_env.BLOCKS)


@functools.lru_cache(maxsize=None)
def _h12(task):
    """Spawn the H1-2 in the given Blocks task as its runner does, once per task and process.

    Returns (env, model, data, pelvis body).
    """
    import h1_2_robosuite
    from sim_names import NameResolver
    h12_robot = import_h12_robot()
    env = h1_2_robosuite.make_kitchen_env(task)
    env.reset()
    model, data = env.sim.model._model, env.sim.data._data
    resolver = NameResolver(model)
    h12_robot.spawn(env, resolver)
    return env, model, data, resolver.body_id("pelvis")


@functools.lru_cache(maxsize=None)
def _g1(task):
    """Spawn the G1 in the given Blocks task as its runner does, once per task and process.

    Returns (env, model, data, pelvis body).
    """
    from g1 import g1_robot, g1_robosuite
    from g1.sim_names import NameResolver
    env = g1_robosuite.make_kitchen_env(task)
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
    """Check the Blocks task `task` for the robot that `build` spawns."""
    build = None
    task = None

    def setUp(self):
        """Take the spawned robot from `build` (shared by every test of the class)."""
        self.env, self.model, self.data, self.pelvis = type(self).build(self.task)
        self.height = blocks_env.TABLE_HEIGHTS[self.task]

    def test_the_table_top_is_at_the_task_height(self):
        """The table top's upper face is at the task's height, and its legs reach from the floor to the slab."""
        model, data = self.model, self.data
        self.assertEqual(type(self.env).__name__, self.task)
        top = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
        self.assertAlmostEqual(float(data.geom_xpos[top][2] + model.geom_size[top][2]), self.height, places=9)
        slab_bottom = self.height - blocks_env.TABLE_THICKNESS
        for i in range(4):
            leg = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"table_leg_{i}")
            z, hz = float(data.geom_xpos[leg][2]), float(model.geom_size[leg][2])
            self.assertAlmostEqual(z - hz, 0.0, places=9)
            self.assertAlmostEqual(z + hz, slab_bottom, places=9)

    def test_scene_is_the_floor_the_walls_the_robot_the_table_and_the_blocks(self):
        """The scene holds only the floor, the four walls, the robot, the table's five geoms and one geom per block."""
        model = self.model
        others = {}
        for geom in range(model.ngeom):
            body = _body_name(model, geom)
            if not body.startswith(ROBOT_PREFIXES):
                others.setdefault(body, set()).add(
                    mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom))
        self.assertEqual(set(others), {"world"} | ARENA_MOCAP_BODIES | set(BLOCK_NAMES))
        self.assertEqual(others["world"], {"floor"} | WALL_GEOMS | TABLE_GEOMS)
        self.assertEqual(len(WALL_GEOMS), 4)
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

    def _wall_extents(self):
        """Return {wall name: (min corner, max corner)} (m, world) of each wall box as compiled."""
        model, data = self.model, self.data
        out = {}
        for name in WALL_GEOMS:
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            np.testing.assert_allclose(data.geom_xmat[geom], np.eye(3).ravel(), atol=1e-9)
            pos, half = data.geom_xpos[geom], model.geom_size[geom]
            out[name] = (pos - half, pos + half)
        return out

    def test_walls_are_opaque_drawn_colliding_boxes(self):
        """Each wall is a fixed, opaque, colliding box in a drawn group, at least MIN_WALL_HEIGHT high."""
        model = self.model
        for name, (lo, hi) in self._wall_extents().items():
            geom = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
            self.assertEqual(model.geom_type[geom], mujoco.mjtGeom.mjGEOM_BOX, name)
            self.assertEqual(model.geom_bodyid[geom], 0, name)
            self.assertIn(int(model.geom_group[geom]), DRAWN_GROUPS, name)
            self.assertEqual(float(model.geom_rgba[geom][3]), 1.0, name)
            self.assertNotEqual((model.geom_contype[geom], model.geom_conaffinity[geom]), (0, 0), name)
            self.assertLessEqual(float(lo[2]), 0.0, name)
            self.assertGreaterEqual(float(hi[2]), MIN_WALL_HEIGHT, name)

    def test_walls_enclose_the_spawn_and_the_table_with_room_to_move(self):
        """The walls close the room around the robot and the table, with the stated floor on every side, within scan range."""
        walls = self._wall_extents()
        lo = {k.removeprefix(blocks_env.ROOM_WALL_PREFIX): v[0] for k, v in walls.items()}
        hi = {k.removeprefix(blocks_env.ROOM_WALL_PREFIX): v[1] for k, v in walls.items()}
        back, front = float(hi["back"][0]), float(lo["front"][0])
        right, left = float(hi["right"][1]), float(lo["left"][1])
        pos = self.data.xpos[self.pelvis]
        table_far_x = blocks_env.TABLE_NEAR_X + blocks_env.TABLE_SIZE[0]
        self.assertGreaterEqual(-back, MIN_BACK_CLEARANCE)
        self.assertGreaterEqual(front - table_far_x, MIN_FRONT_CLEARANCE)
        self.assertGreaterEqual(min(left - pos[1], pos[1] - right), MIN_SIDE_CLEARANCE)
        for d in (-back, front - table_far_x, -right, left):
            self.assertLessEqual(d, MAX_WALL_DISTANCE)
        # Closed (to 1 nm, float rounding): the side walls span the end walls' full width, and the end walls the room's.
        for side in ("right", "left"):
            self.assertLessEqual(float(lo[side][0]), float(lo["back"][0]) + 1e-9)
            self.assertGreaterEqual(float(hi[side][0]), float(hi["front"][0]) - 1e-9)
        for end in ("back", "front"):
            self.assertLessEqual(float(lo[end][1]), right + 1e-9)
            self.assertGreaterEqual(float(hi[end][1]), left - 1e-9)

    def test_the_room_is_not_symmetric_about_the_robot(self):
        """The left and right walls, and the front and back walls, stand at different distances from the origin."""
        walls = self._wall_extents()
        p = blocks_env.ROOM_WALL_PREFIX
        back, front = -float(walls[p + "back"][1][0]), float(walls[p + "front"][0][0])
        right, left = -float(walls[p + "right"][1][1]), float(walls[p + "left"][0][1])
        self.assertGreater(abs(left - right), 0.2)
        self.assertGreater(abs(front - back), 0.2)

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
        near_x = min(p[0] for p in blocks_env.block_positions(self.height).values())
        print(f"\n  {type(self).__name__}: pelvis at x {pos[0]:+.3f} m, y {pos[1]:+.3f} m, "
              f"z {pos[2]:.3f} m; the table edge {blocks_env.TABLE_NEAR_X - pos[0]:.3f} m and the near row "
              f"{near_x - pos[0]:.3f} m ahead, the table top {self.height - pos[2]:+.3f} m from the pelvis")
        self.assertLessEqual(near_x - pos[0], MAX_NEAR_ROW_DISTANCE + DISTANCE_TOL)
        self.assertLess(abs(pos[1]), 0.05)

    def test_the_blocks_rest_on_the_table(self):
        """After 1 s the blocks lie still on the table at their start (x, y), upright."""
        model, data = self.model, self.data
        _settle_blocks(model, data, STEPS)
        rest_z = self.height + blocks_env.BLOCK_SIDE / 2.0
        for name, start in blocks_env.block_positions(self.height).items():
            body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            np.testing.assert_allclose(data.xpos[body][:2], start[:2], atol=SETTLE_TOL, err_msg=name)
            self.assertAlmostEqual(float(data.xpos[body][2]), rest_z, delta=SETTLE_TOL, msg=name)
            self.assertAlmostEqual(abs(float(data.xquat[body][0])), 1.0, places=4, msg=name)
            self.assertLess(float(np.linalg.norm(data.cvel[body])), SETTLE_SPEED, name)


class BlocksTasksTests(unittest.TestCase):
    """Check the module's task table."""

    def test_every_task_is_a_registered_env_at_its_height(self):
        """Each TASKS name is a robosuite env class whose table height is the name's TABLE_HEIGHTS entry, Blocks at 0.85 m."""
        from robosuite.environments.base import REGISTERED_ENVS
        self.assertEqual(blocks_env.TASKS[0], "Blocks")
        self.assertEqual(blocks_env.TABLE_HEIGHTS["Blocks"], 0.85)
        self.assertEqual(set(blocks_env.TASKS), set(blocks_env.TABLE_HEIGHTS))
        for name in blocks_env.TASKS:
            cls = REGISTERED_ENVS[name]
            self.assertIs(cls, getattr(blocks_env, name))
            self.assertTrue(issubclass(cls, blocks_env.Blocks))
            self.assertEqual(cls.table_height, blocks_env.TABLE_HEIGHTS[name])


def _define_checks():
    """Define one test class per robot and task name, named <Robot><Task>Tests."""
    for robot, build in (("H12", _h12), ("G1", _g1)):
        for task in blocks_env.TASKS:
            name = f"{robot}{task}Tests"
            globals()[name] = type(name, (_BlocksChecks, unittest.TestCase), {
                "__doc__": f"Check the {task} task with the {robot}.",
                "build": staticmethod(build), "task": task})


_define_checks()


if __name__ == "__main__":
    unittest.main()
