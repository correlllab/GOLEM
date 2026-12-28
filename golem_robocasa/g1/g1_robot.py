"""Define the G1 for golem_sim.sim_loop: its spawn, band, sensors and Dex3-1 hands' DDS interface."""
import contextlib
import threading

import numpy as np

from . import g1_robosuite  # registers G1Dex3 and its gripper
import battery_env  # registers the Battery env
import blank_env  # registers the Blank env
import blocks_env  # registers the Blocks env
from mujoco_env import BandLowering, ElasticBand, FallLogger
from spawns import spawn_pose
from .g1_sensors import G1Sensors, SensorConfig
from .sim_names import BODY_JOINTS, NameResolver
from .unitree_interface import SimInterface

# The fall logger's test: the pelvis tilted more than 60 deg from upright (as
# golem_control's policies/homie/mujoco_deploy_g1.py tests it), or down on
# the floor.
FALL_UPRIGHTNESS = 0.5   # pelvis z-axis . world up
FALL_PELVIS_HEIGHT = 0.2  # m

# The elastic band holds the robot while no motor drives it, until /elastic_band/toggle or
# SPACE in the viewer releases it. By default it plays the training env's hoist
# (mujoco_env.BandLowering), as on the H1-2: a rope on a hook BAND_HOOK above the torso's origin,
# above the shoulders, lifts the robot BAND_LIFT over BAND_LIFT_DURATION, then lowers it in two
# stages. The waist is limp until the arm controller holds it, and a lower body standing under a
# limp waist folds once the feet carry more than its own share (~53 %): with the feet at 56 % the
# waist pitched to -0.17 rad and upper_control_node's start found the wrists inside the hips. So
# BAND_LOWER_DELAY after every leg motor is held the anchor comes down BAND_LOWER_DROP over
# BAND_LOWER_DURATION, onto the feet with the rope still carrying ~75 % (waist -0.04 rad, as
# hanging), and once the waist is held too, BAND_WAIST_DROP more over BAND_WAIST_DURATION, so the
# feet carry ~75 % before the release (in the closed-loop test 2.6 s before it). Measured in RoboCasa (the Blank task and the layout 9 /
# style 9 / seed 42 kitchen): hanging limp, the feet 6-9 cm clear of the floor and the pelvis
# within 11 deg of upright for 40 s, through the arms' start-up move too (hooked at the waist it
# swung to 25-36 deg). It is twice as stiff as the H1-2's: at 1e4 N/m the limp G1 (34.4 kg) on its
# feet rocks fore and aft, the pelvis tilting 16-19 deg for 20 s and more, and the physics can go
# unstable; at 2e4 N/m it settles within 4 s (measured with the fixed anchor in three kitchens).
BAND_BODY = "torso_link"
BAND_STIFFNESS = 2e4     # N/m
BAND_DAMPING = 2e3       # N*s/m
BAND_HOOK = (0.0, 0.0, 0.33)   # m, torso_link's frame: above the shoulders
BAND_LIFT = 0.14               # m
BAND_LIFT_DURATION = 1.0       # s of sim time
BAND_LOWER_DELAY = 1.0         # s of sim time
BAND_LOWER_DURATION = 2.5      # s of sim time
BAND_LOWER_DROP = 0.13         # m
BAND_WAIST_DURATION = 0.5      # s of sim time
BAND_WAIST_DROP = 0.01         # m
# golem_sim.py --no_band_lowering: the anchor fixed 1 cm above the torso's spawn, pulling its
# origin, the feet on the floor.
BAND_FIXED_DZ = 0.01     # m
# The leg motors' slots in sim_names.BODY_JOINTS, and the legs' and the waist's (yaw, roll, pitch).
LEG_SLOTS = range(12)
LEG_WAIST_SLOTS = range(15)
# m: the spawn puts the lowest collision geom this far above the floor.
SPAWN_CLEARANCE = 0.001
# s, Python's GIL switch interval while the sim runs (default 5 ms). The physics
# loop sleeps between steps to keep its pace and needs the GIL back to wake;
# at 5 ms the sensor threads' Python work (the head camera's messages) stalled
# rt/lowstate 5-9 ms, where the real G1 sends it every 2 ms. At 0.5 ms the sim
# with both sensors had no gap over 5 ms in 51 s of sim time.
GIL_SWITCH_S = 0.0005


def spawn(env, resolver):
    """Put the robot at rest in g1_robosuite.STANCE, hands open, at the scene's start position (spawns.yaml).

    Call after env.reset(), whose zero-action settling folds the limp robot
    (and whose initialization noise perturbs every joint). Its lowest collision geom ends
    SPAWN_CLEARANCE above the floor. Zeroes every velocity in the scene.
    """
    data = env.sim.data._data
    data.qpos[resolver.body.qpos] = [g1_robosuite.STANCE.get(n, 0.0) for n in BODY_JOINTS]
    for hand in resolver.hands.values():
        data.qpos[hand.qpos] = 0.0
    data.qvel[:] = 0.0
    (x, y), quat = spawn_pose(env, "g1")
    g1_robosuite.place_robot_clear(env, (x, y, g1_robosuite.POS_OFFSET[2]), quat, clearance=SPAWN_CLEARANCE)
    print(f"[g1_robot] spawn at ({x:.3f}, {y:.3f}) m")


def make_band(data, resolver, lowering=True):
    """Return (band, torso body id): the band on the torso, anchored from where it is now.

    Call it at the spawn. With lowering, a rope on BAND_HOOK anchored at the
    hook, for band_lowering to move; without, the fixed anchor BAND_FIXED_DZ
    above the torso's origin.
    """
    body = resolver.body_id(BAND_BODY)
    if body < 0:
        raise KeyError(f"no body {resolver.robot_prefix}{BAND_BODY} for the elastic band")
    if not lowering:
        anchor = data.xpos[body] + (0.0, 0.0, BAND_FIXED_DZ)
        return ElasticBand(anchor, length=0, stiffness=BAND_STIFFNESS, damping=BAND_DAMPING), body
    band = ElasticBand(np.zeros(3), length=0, stiffness=BAND_STIFFNESS, damping=BAND_DAMPING, rope=True,
                       hook=BAND_HOOK)
    band.point = band.hook_point(data, body).copy()
    return band, body


def band_lowering(band):
    """Return the mujoco_env.BandLowering that hangs the robot from make_band's rope and lowers it."""
    return BandLowering(band, BAND_LIFT, BAND_LIFT_DURATION,
                        ((LEG_SLOTS, BAND_LOWER_DROP, BAND_LOWER_DELAY, BAND_LOWER_DURATION),
                         (LEG_WAIST_SLOTS, BAND_WAIST_DROP, 0.0, BAND_WAIST_DURATION)))


class G1Robot:
    """The G1 with its Dex3-1 hands, in Unitree's debug mode, as golem_sim.SimRobot."""

    name = "g1"
    label = "the G1"
    own_tasks = battery_env.TASKS + blank_env.TASKS + blocks_env.TASKS
    no_kitchen = blank_env.TASKS + blocks_env.TASKS
    gil_switch_s = GIL_SWITCH_S

    def __init__(self):
        """Read the sensor knobs, so a bad one fails before the slow env build."""
        self.sensors = SensorConfig.from_env()

    def make_env(self, task, layout, style, seed):
        """Return the G1's robosuite env for task, not yet reset."""
        return g1_robosuite.make_kitchen_env(task, layout_ids=layout, style_ids=style, seed=seed)

    def make_resolver(self, env):
        """Return the G1's sim_names.NameResolver."""
        return NameResolver(env.sim.model._model, robot_prefix=env.robots[0].robot_model.naming_prefix)

    def spawn(self, env, resolver):
        """Spawn the G1 (spawn above)."""
        spawn(env, resolver)

    def make_band(self, data, resolver, lowering=True):
        """Return (band, torso body id): make_band above, hanging the robot or, lowering False, the fixed anchor."""
        return make_band(data, resolver, lowering)

    def band_lowering(self, band):
        """Return the BandLowering of make_band's hanging band (band_lowering above)."""
        return band_lowering(band)

    def odom_body(self, env, resolver):
        """Return the pelvis."""
        return resolver.base_body

    def make_interface(self, model, data, resolver):
        """Return the G1's Unitree DDS interface: rt/lowstate, rt/lowcmd and rt/dex3/{left,right}/*."""
        return SimInterface(model, data, resolver)

    def make_lock(self, viewer):
        """Return (the viewer's lock or a null context, None).

        The physics loop is the only writer of MjData: the sensor threads work on copies of
        the state tick() takes, and the ROS and DDS callbacks only latch values the loop
        reads, so the sensors take no lock. The one other reader is the viewer's sync thread,
        which copies the state under the physics lock (a null context headless, where nothing
        else reads).
        """
        return (threading.Lock() if viewer else contextlib.nullcontext()), None

    def make_sensors(self, node, env, model, data, lock):
        """Return the G1's sensor suite: the MID-360 and the head D435, as SensorConfig switches them."""
        print(f"[g1_robot] sensors: {self.sensors.describe()}")
        return G1Sensors(node, model, data, prefix=env.robots[0].robot_model.naming_prefix,
                         config=self.sensors)

    def start_extras(self, env, model, data, lock):
        """Start nothing: the G1's hands are on its DDS interface, and it has no estop box."""
        return [], ()

    def tick_extras(self, sim_t):
        """Publish nothing."""

    def stop_extras(self):
        """Stop nothing."""

    def make_fall_logger(self, resolver, band_body):
        """Return the logger of the band's release and the first time the pelvis tips or drops."""
        return FallLogger(resolver.base_body, "pelvis", upright_min=FALL_UPRIGHTNESS,
                          height_min=FALL_PELVIS_HEIGHT)

    def describe(self, model, resolver):
        """Return how many body and hand motors the resolver mapped."""
        return (f"resolver mapped {len(resolver.body.names)} body "
                f"+ {sum(len(h.names) for h in resolver.hands.values())} hand motors")

    def surface(self):
        """Return the G1 sim's topics, with the sensors that are on."""
        return ("rt/lowstate, rt/lowcmd, rt/dex3/{left,right}/{cmd,state}, /clock"
                + (", /livox/lidar, /livox/imu" if self.sensors.lidar else "")
                + (", /realsense/head/*" if self.sensors.camera else ""))
