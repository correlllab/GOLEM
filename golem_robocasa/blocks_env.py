"""Register the Blocks task: the robot at a table with six coloured blocks on it.

``golem_sim.py --task Blocks`` runs it, with or without ``--g1``. It is a
robosuite env, not a RoboCasa kitchen, around the robot the runner registers
(``H1_2`` or ``G1Dex3``), so every robot0_/gripper0_ name the bridges resolve
is the kitchen tasks'. The arena is the Blank task's (blank_env.BlankArena: a
floor and a light) inside four plain walls, with a fixed table in front of the
robot and BLOCKS on it,
each a cube on a free joint, at the same poses every run. ``Blocks`` puts the
table top at 0.85 m; ``Blocks75``, ``Blocks80`` and ``Blocks90`` are the same
scene with the top at the height in cm their names give (TABLE_HEIGHTS). The
table's near edge and the block layout are the same at every height; whether a
robot's arms reach the blocks depends on where it stands, which the spawn
search sets (it backs the robot off until it clears the table).

Importing this module registers one env class per name with robosuite
(EnvMeta, which keys them by class name), so ``robosuite.make("Blocks",
robots=...)`` and the other names resolve. The task has no scripted
success: the RoboCasa task-signal surface the runners read (update_state /
_check_success / reward / get_ep_meta) is stubbed (blank_env.FixedTask).
"""
import xml.etree.ElementTree as ET

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv

from blank_env import BlankArena, FixedTask

# m, the table top's height for each --task name this module provides: the first is the
# default Blocks task, the others keep further heights at hand for comparing them. Adding a
# height is one entry; the name is the env class's name.
TABLE_HEIGHTS = {
    "Blocks": 0.85,
    "Blocks75": 0.75,
    "Blocks80": 0.80,
    "Blocks90": 0.90,
}
TASKS = tuple(TABLE_HEIGHTS)

# Pelvis spawn (m, world) and orientation (euler rad): at the origin, facing +x
# and the table. Each runner's spawn placement fits the floor clearance and
# backs the robot off along -x until it clears the table.
ROBOT_BASE_POS = (0.0, 0.0, 1.0)
ROBOT_BASE_ORI = (0.0, 0.0, 0.0)

# m, the H1-2's spawn clearance for this task when GOLEM_SPAWN_MARGIN is unset
# (the G1 sim uses its own, also 0.05). The kitchen default of 0.20 would stand
# the robot too far back to reach the blocks.
SPAWN_MARGIN = 0.05

# The table (m, world): its top is a slab TABLE_SIZE (x, y) by TABLE_THICKNESS
# whose upper face is at the task's height (TABLE_HEIGHT for Blocks) and whose near edge is at TABLE_NEAR_X;
# it stands on four square legs of side TABLE_LEG, inset TABLE_LEG_INSET from
# the slab's edges.
# The near edge is closer than the spawn clearance allows, so the spawn search
# backs each robot off to the nearest pose that clears the table; where that is
# depends on the height, since the table meets a different part of the body.
TABLE_NEAR_X = 0.20
TABLE_SIZE = (0.80, 1.20)
TABLE_HEIGHT = TABLE_HEIGHTS["Blocks"]
TABLE_THICKNESS = 0.04
TABLE_LEG = 0.05
TABLE_LEG_INSET = 0.05
TABLE_RGBA = (0.72, 0.56, 0.38, 1.0)

# Each block is a cube of side BLOCK_SIDE (m) and mass BLOCK_MASS (kg).
BLOCK_SIDE = 0.05
BLOCK_MASS = 0.10
# m, the gap under each block at the start, so none starts in contact.
BLOCK_DROP = 0.001
# sliding, torsional, rolling
BLOCK_FRICTION = (1.0, 0.005, 0.0001)
# (name, rgba, x from the table's near edge (m), world y (m)): two rows of
# three, 0.10 m apart in x and 0.20 m in y.
BLOCKS = (
    ("block_red", (0.85, 0.10, 0.10, 1.0), 0.07, 0.20),
    ("block_green", (0.10, 0.65, 0.20, 1.0), 0.07, 0.00),
    ("block_blue", (0.10, 0.25, 0.85, 1.0), 0.07, -0.20),
    ("block_yellow", (0.95, 0.85, 0.10, 1.0), 0.17, 0.20),
    ("block_orange", (0.95, 0.50, 0.05, 1.0), 0.17, 0.00),
    ("block_purple", (0.55, 0.15, 0.70, 1.0), 0.17, -0.20),
)

# The room's walls (m, world): the inner faces at x = ROOM_BACK_X and ROOM_FRONT_X and
# y = ROOM_RIGHT_Y and ROOM_LEFT_Y, each wall ROOM_WALL_THICKNESS thick and ROOM_WALL_HEIGHT
# high. They give the head MID-360 surfaces within the navigation scan's 3 m range in every
# direction, so FAST-LIO and SLAM lock on as in the kitchens. The floor behind the origin
# leaves room for GOLEM_SPAWN_BACKOFF (up to about 2 m) and a step back, and each side and
# beyond the table (far edge x = 1.00) leaves about 2 m to step and turn. The distances
# differ left/right and front/back, so no rotation of the room maps it onto itself and a
# scan matcher cannot confuse orientations.
ROOM_BACK_X = -2.70
ROOM_FRONT_X = 3.20
ROOM_RIGHT_Y = -2.10
ROOM_LEFT_Y = 2.40
ROOM_WALL_THICKNESS = 0.10
ROOM_WALL_HEIGHT = 2.50
# Opaque (the lidar's caster skips alpha-0 geoms), a pale grey-blue unlike the floor, the
# table and the blocks.
ROOM_WALL_RGBA = (0.80, 0.83, 0.88, 1.0)
# Not "wall_": BlankArena removes geoms with that prefix (EmptyArena's visual walls).
ROOM_WALL_PREFIX = "room_wall_"

# Geom group of the walls, the table and the blocks: the sims' viewer and cameras draw
# groups 1 and 2 and hide group 0, and robosuite recolours group-0 geoms. The
# geoms still collide; group only sets visibility.
_GROUP = "2"


def _fmt(values):
    """Return values as an MJCF attribute string."""
    return " ".join(f"{v:.9g}" for v in values)


def room_walls():
    """Return {wall geom name: (centre, half-size)} (m, world) for the room's four walls."""
    t, h = ROOM_WALL_THICKNESS, ROOM_WALL_HEIGHT
    cx = (ROOM_BACK_X + ROOM_FRONT_X) / 2.0
    cy = (ROOM_RIGHT_Y + ROOM_LEFT_Y) / 2.0
    # The x walls run past the y walls' outer faces, so the corners are closed.
    half_x = (ROOM_FRONT_X - ROOM_BACK_X) / 2.0 + t
    half_y = (ROOM_LEFT_Y - ROOM_RIGHT_Y) / 2.0
    return {
        f"{ROOM_WALL_PREFIX}back": ((ROOM_BACK_X - t / 2.0, cy, h / 2.0), (t / 2.0, half_y, h / 2.0)),
        f"{ROOM_WALL_PREFIX}front": ((ROOM_FRONT_X + t / 2.0, cy, h / 2.0), (t / 2.0, half_y, h / 2.0)),
        f"{ROOM_WALL_PREFIX}right": ((cx, ROOM_RIGHT_Y - t / 2.0, h / 2.0), (half_x, t / 2.0, h / 2.0)),
        f"{ROOM_WALL_PREFIX}left": ((cx, ROOM_LEFT_Y + t / 2.0, h / 2.0), (half_x, t / 2.0, h / 2.0)),
    }


def block_positions(table_height=TABLE_HEIGHT):
    """Return {block name: its start position (m, world)}, BLOCK_DROP above a table top at table_height (m)."""
    z = table_height + BLOCK_SIDE / 2.0 + BLOCK_DROP
    return {name: (TABLE_NEAR_X + dx, y, z) for name, _, dx, y in BLOCKS}


class BlocksArena(BlankArena):
    """Build the Blank arena with the room's walls, the table and the blocks.

    They are added after Arena.__init__, so robosuite's collision-geom
    recolouring leaves their colours alone.
    """

    def __init__(self, table_height=TABLE_HEIGHT):
        """Load the Blank arena, then add the walls, the table with its top at table_height (m) and BLOCKS."""
        super().__init__()
        self.table_height = table_height
        self._add_walls()
        self._add_table()
        positions = block_positions(table_height)
        for name, rgba, _, _ in BLOCKS:
            self._add_block(name, rgba, positions[name])

    def _add_walls(self):
        """Add the room's four walls to the world as fixed geoms."""
        for name, (pos, half) in room_walls().items():
            ET.SubElement(self.worldbody, "geom", {
                "name": name, "type": "box", "pos": _fmt(pos), "size": _fmt(half),
                "rgba": _fmt(ROOM_WALL_RGBA), "group": _GROUP})

    def _add_table(self):
        """Add the table's slab and four legs to the world as fixed geoms."""
        sx, sy = TABLE_SIZE
        cx = TABLE_NEAR_X + sx / 2.0
        boxes = {"table_top": ((cx, 0.0, self.table_height - TABLE_THICKNESS / 2.0),
                               (sx / 2.0, sy / 2.0, TABLE_THICKNESS / 2.0))}
        leg_height = self.table_height - TABLE_THICKNESS
        dx = sx / 2.0 - TABLE_LEG_INSET - TABLE_LEG / 2.0
        dy = sy / 2.0 - TABLE_LEG_INSET - TABLE_LEG / 2.0
        for i, (kx, ky) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
            boxes[f"table_leg_{i}"] = ((cx + kx * dx, ky * dy, leg_height / 2.0),
                                       (TABLE_LEG / 2.0, TABLE_LEG / 2.0, leg_height / 2.0))
        for name, (pos, half) in boxes.items():
            ET.SubElement(self.worldbody, "geom", {
                "name": name, "type": "box", "pos": _fmt(pos), "size": _fmt(half),
                "rgba": _fmt(TABLE_RGBA), "group": _GROUP})

    def _add_block(self, name, rgba, pos):
        """Add one cube on a free joint at pos (m, world), coloured rgba."""
        body = ET.SubElement(self.worldbody, "body", {"name": name, "pos": _fmt(pos)})
        # Explicit, since robosuite compiles the scene with inertiagrouprange
        # "0 0" (mass from group-0 geoms only). A solid cube: I = m s^2 / 6.
        inertia = BLOCK_MASS * BLOCK_SIDE ** 2 / 6.0
        ET.SubElement(body, "inertial", {
            "pos": "0 0 0", "mass": f"{BLOCK_MASS:.9g}", "diaginertia": _fmt([inertia] * 3)})
        ET.SubElement(body, "freejoint", {"name": f"{name}_joint"})
        ET.SubElement(body, "geom", {
            "name": name, "type": "box", "size": _fmt([BLOCK_SIDE / 2.0] * 3),
            "rgba": _fmt(rgba), "group": _GROUP, "condim": "4",
            "friction": _fmt(BLOCK_FRICTION)})


class Blocks(FixedTask, ManipulationEnv):
    """Stand the robot in a walled room at a table, its top at table_height (m), with six coloured blocks on it."""

    ROBOT_BASE_POS = ROBOT_BASE_POS
    ROBOT_BASE_ORI = ROBOT_BASE_ORI
    GOAL = "blocks world: manipulate the coloured blocks on the table"
    spawn_margin = SPAWN_MARGIN
    table_height = TABLE_HEIGHTS["Blocks"]

    def make_arena(self):
        """Return a BlocksArena with the class's table height."""
        return BlocksArena(self.table_height)


def _register_heights():
    """Define (and so register with robosuite) one Blocks subclass per further TABLE_HEIGHTS name."""
    for name, height in TABLE_HEIGHTS.items():
        if name != Blocks.__name__:
            # type(Blocks) is robosuite's EnvMeta, which registers the class under its name.
            globals()[name] = type(Blocks)(name, (Blocks,), {
                "__doc__": f"Run the Blocks task with the table top at {height:.2f} m.",
                "table_height": height,
            })


_register_heights()
