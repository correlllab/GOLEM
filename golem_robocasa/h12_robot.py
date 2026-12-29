"""Define the H1-2 for golem_sim.sim_loop: its spawn, band, sensors, grippers and estop box."""
import os
import threading

import mujoco
import numpy as np

import h1_2_robosuite  # registers H1_2 and the MAGPIE grippers
import mid360
import realsense_profile
import robosuite_common
import sim_common
import battery_env  # registers the Battery env
import blank_env  # registers the Blank env
import blocks_env  # registers the Blocks env
from h12_sensors import H12Sensors
from magpie_hand_bridge import MagpieHandBridge
from mujoco_env import BandLowering, ElasticBand, FallLogger
from estop_server import start_estop_server
from sim_names import NameResolver
from spawns import spawn_pose
from unitree_interface import SimInterface

NUM_MOTORS = 27
# The spawn pose (rad) in sim_names.ROS_MOTOR_ORDER: bent-knee legs, then the
# torso and both arms at 0.
INIT_LEG_POS = np.array([
    0.0, -0.16, 0.0, 0.36, -0.2, 0.0,
    0.0, -0.16, 0.0, 0.36, -0.2, 0.0,
], dtype=float)
INIT_ARM_POS = np.array([
    0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
], dtype=float)


def _initial_motor_qpos():
    """Return the 27-motor spawn pose (rad), without reading any controller config."""
    qpos = np.concatenate([INIT_LEG_POS, INIT_ARM_POS])
    if qpos.shape != (NUM_MOTORS,):
        raise ValueError(f"initial motor pose must contain {NUM_MOTORS} entries")
    return qpos


def spawn(env, resolver):
    """Put the robot at rest at the scene's start position (spawns.yaml), its lowest geom 2 cm above the floor.

    Call after env.reset(), whose zero-action settling folds the limp robot. Zeroes every
    velocity in the scene.
    """
    data = env.sim.data._data
    data.qpos[resolver.motor_qpos] = _initial_motor_qpos()
    data.qvel[:] = 0.0
    (x, y), quat = spawn_pose(env, "h12")
    robosuite_common.place_robot_clear(env, (x, y, h1_2_robosuite.POS_OFFSET[2]), quat, clearance=0.02)
    print(f"[h12_robot] spawn at ({x:.3f}, {y:.3f}) m")


# The elastic band on the torso holds the robot until SPACE or /elastic_band/toggle releases
# it. By default it plays the training env's hoist (mujoco_env.BandLowering): a rope on a hook
# BAND_HOOK above the torso's origin, where the hoist hooks the real robot, that lifts the
# robot BAND_LIFT over BAND_LIFT_DURATION and, BAND_LOWER_DELAY after every leg motor is held,
# lowers it BAND_LOWER_DROP over BAND_LOWER_DURATION onto its feet. Measured in RoboCasa (the
# Blank task and the layout 9 / style 9 / seed 42 kitchen, at BAND_LIFT 0.12 m): hanging limp, the feet
# 6.3-7.2 cm clear of the floor (21.6 cm at 0.27 m, the Blank task) and the torso within 3.3 deg of upright for 40 s, through the arms' start-up
# moves too (hooked at the waist the robot pitched over to ~85 deg); lowered with the legs held
# in the ALMI, lmg or WALK/FAME pre-pose, the feet carry 96-100 % of the weight, the rope slack
# by 5.7, 9.6 and 13.7 cm. Stiffness 1e4 N/m holds the robot near upright through the ~20 s the
# leg policy waits under the band for the arms' start-up (at 1e3 the waist-hooked band let it
# pitch forward ~60 deg). Damping 2e3 N*s/m settles a sideways shove well within a second.
BAND_BODY = "torso_link"
BAND_STIFFNESS = 1e4     # N/m
BAND_DAMPING = 2e3       # N*s/m
BAND_HOOK = (0.0, 0.0, 0.55)   # m, torso_link's frame: above the shoulders, as in training
BAND_LIFT = 0.27               # m
BAND_LIFT_DURATION = 1.0       # s of sim time
BAND_LOWER_DELAY = 1.0         # s of sim time
BAND_LOWER_DURATION = 3.75     # s of sim time: 0.12 m/s
BAND_LOWER_DROP = 0.45         # m: the anchor ends 0.18 m below the hook's spawn height
# golem_sim.py --no_band_lowering: the anchor fixed 4 cm below the torso's spawn, pulling its
# origin, the feet carrying part of the weight (13 % limp, 27 % in ALMI's pre-pose).
BAND_FIXED_DZ = -0.04    # m
# The leg motors' slots in sim_names.ROS_MOTOR_ORDER.
LEG_SLOTS = range(12)


def make_band(data, resolver, lowering=True):
    """Return (band, torso body id): the band on the torso, anchored from where it is now.

    Call it at the spawn. With lowering, a rope on BAND_HOOK anchored at the
    hook, for band_lowering to move; without, the fixed anchor BAND_FIXED_DZ
    from the torso's origin. Raises KeyError when the model has no torso_link.
    """
    body = resolver.body_id(BAND_BODY)
    if body < 0:
        raise KeyError(f"no body {BAND_BODY} for the elastic band")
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
                        ((LEG_SLOTS, BAND_LOWER_DROP, BAND_LOWER_DELAY, BAND_LOWER_DURATION),))


class H12Robot:
    """The H1-2 with its Magpie grippers, as golem_sim.SimRobot."""

    name = "h12"
    label = "the H1-2"
    own_tasks = battery_env.TASKS + blank_env.TASKS + blocks_env.TASKS
    no_kitchen = blank_env.TASKS + blocks_env.TASKS
    gil_switch_s = None

    def __init__(self):
        """Start with no extras running."""
        self._hands = ()
        self._estop = None

    def make_env(self, task, layout, style, seed):
        """Return the H1-2's robosuite env for task, not yet reset."""
        return h1_2_robosuite.make_kitchen_env(task, layout_ids=layout, style_ids=style, seed=seed)

    def make_resolver(self, env):
        """Return the H1-2's sim_names.NameResolver."""
        return NameResolver(env.sim.model._model)

    def spawn(self, env, resolver):
        """Spawn the H1-2 (spawn above)."""
        spawn(env, resolver)

    def make_band(self, data, resolver, lowering=True):
        """Return (band, torso body id): make_band above, hanging the robot or, lowering False, the fixed anchor."""
        return make_band(data, resolver, lowering)

    def band_lowering(self, band):
        """Return the BandLowering of make_band's hanging band (band_lowering above)."""
        return band_lowering(band)

    def odom_body(self, env, resolver):
        """Return the body of the pelvis free joint."""
        model = env.sim.model._model
        pfx = env.robots[0].robot_model.naming_prefix
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{pfx}{robosuite_common.FREE_JOINT_NAME}")
        return int(model.jnt_bodyid[joint])

    def make_interface(self, model, data, resolver):
        """Return the H1-2's Unitree DDS interface; the gripper actuators are the hand bridges'.

        By default it has the real robot's drive behaviour (h12_drive.py): the hip rolls' series
        elasticity (their 20 Hz resonance), the motors' command delay and the drivers' velocity
        low-pass. GOLEM_H12_DRIVE_MODEL=0 gives the ideal motors of before (rigid joints, PD on the
        true state, no delay or filter).
        """
        if sim_common.env_flag("GOLEM_H12_DRIVE_MODEL", True):
            import h12_drive
            return h12_drive.make_interface(model, data, resolver)
        return SimInterface(model, data, resolver=resolver)

    def make_lock(self, viewer):
        """Return one lock for both: every MjData access off the loop's thread (sensors, grippers, viewer) holds it."""
        lock = threading.Lock()
        return lock, lock

    def make_sensors(self, node, env, model, data, lock):
        """Return the H1-2's sensor suite: the three RealSense cameras and the MID-360.

        The cameras publish what the real RealSense drivers do (realsense_profile.yaml).
        Rendering is the heaviest per-step CPU cost: GOLEM_CAMERAS=0 drops every camera.
        GOLEM_CAMERA_SCALE renders the head camera at that fraction of its real 1280x720 (same
        projection, scaled camera_info). The hand cameras keep their gripper-MJCF fovy at
        GOLEM_HAND_CAMERA_RES=<W>x<H> (default 256x256; the D405's colour stream is 640x480).
        GOLEM_CAMERA_DEPTH=0 drops depth/image_rect_raw and GOLEM_CAMERA_POINTCLOUD=0 drops the
        head's depth/color/points; with both off the depth render is skipped.
        """
        pfx = env.robots[0].robot_model.naming_prefix
        cameras_on = sim_common.env_flag('GOLEM_CAMERAS', True)
        camera_scale = float(os.environ.get('GOLEM_CAMERA_SCALE', '').strip() or 0.5)
        profile = realsense_profile.load_profile()
        camera_names = [
            ("head",       f"{pfx}{h1_2_robosuite.HEAD_CAMERA}"),
            ("left_hand",  "gripper0_left_hand_cam"),
            ("right_hand", "gripper0_right_hand_cam"),
        ] if cameras_on else []
        hand_res = tuple(int(v) for v in
                         (os.environ.get('GOLEM_HAND_CAMERA_RES', '').strip() or '256x256').lower().split('x'))
        cameras = realsense_profile.camera_specs(model, camera_names, profile, camera_scale, hand_res)
        # GOLEM_LIDAR_POINTS: points per 10 Hz frame, default the real sensor's 20,000.
        lidar_points = mid360.points_from_env()
        print(f"[h12_robot] MID-360 lidar: {lidar_points} points a frame")
        depth_on = sim_common.env_flag('GOLEM_CAMERA_DEPTH', True)
        cloud_on = sim_common.env_flag('GOLEM_CAMERA_POINTCLOUD', True)
        print(f"[h12_robot] RGBD cameras {'ON' if cameras_on else 'OFF (GOLEM_CAMERAS=0)'}"
              + (f": head {cameras[0].color.width}x{cameras[0].color.height} "
                 f"(GOLEM_CAMERA_SCALE={camera_scale:g}), hands {hand_res[0]}x{hand_res[1]}, "
                 f"depth stream {'on' if depth_on else 'off'}, "
                 f"point cloud {'on' if cloud_on else 'off'}" if cameras else ""))
        return H12Sensors(
            node, model, data,
            cameras=cameras,
            camera_tf=realsense_profile.tf_edges(profile, [ns for ns, _ in camera_names]),
            camera_tf_rate_hz=float(profile["tf_rate_hz"]),
            depth_stream=depth_on,
            pointcloud=cloud_on,
            # The real MID-360's IMU rate. FAST-LIO propagates the pose with the IMU between
            # scans, and at 100 Hz the gait's accelerations alias into drift.
            imu_rate_hz=200.0,
            lidar_body=f"{pfx}livox_link",
            lidar_exclude_body=f"{pfx}torso_link",
            imu_quat_sensor=f"{pfx}livox_imu_quat",
            imu_gyro_sensor=f"{pfx}livox_imu_gyro",
            imu_acc_sensor=f"{pfx}livox_imu_acc",
            # Drop the robot's own limbs from the scan: their returns map an obstacle under
            # the robot and Nav2 refuses the start. GOLEM_LIDAR_SELF_FILTER=0 keeps them.
            lidar_self_prefixes=(
                (pfx, "gripper0_") if sim_common.env_flag("GOLEM_LIDAR_SELF_FILTER", True) else ()
            ),
            lidar_points=lidar_points,
            sim_lock=lock,
        )

    def start_extras(self, env, model, data, lock):
        """Start the Magpie gripper bridges and the estop box; return (the gripper nodes, the estop's key callback).

        SAFETY: the estop box is the one golem_bringup's estop_node reads (estop_server);
        golem_safety latches on its ENTER toggle, and on its silence once the sim stops.
        """
        self._hands = (
            MagpieHandBridge(model, data, side="right", sim_lock=lock, name_prefix="gripper0_right_"),
            MagpieHandBridge(model, data, side="left", sim_lock=lock, name_prefix="gripper0_left_"),
        )
        self._estop = start_estop_server("golem_sim")
        return list(self._hands), (self._estop.key_callback,)

    def tick_extras(self, sim_t):
        """Publish the grippers' state at its rate of sim time."""
        for hand in self._hands:
            hand.tick(sim_t)

    def stop_extras(self):
        """End the grippers' DeliGrasp settles, which wait on the sim clock, and close the estop box."""
        for hand in self._hands:
            hand.stop()
        if self._estop is not None:
            self._estop.shutdown()

    def make_fall_logger(self, resolver, band_body):
        """Return the logger of the band's release and the first time the torso tips or drops."""
        return FallLogger(band_body, "torso", upright_min=0.5, height_min=0.5)

    def describe(self, model, resolver):
        """Return how many motors the resolver mapped."""
        return f"resolver mapped {len(resolver.motor_ctrl)} motors"

    def surface(self):
        """Return the H1-2 sim's topics."""
        return ("rt/lowstate+rt/lowcmd, /clock, RGBD /realsense/{head,left_hand,right_hand}, "
                "livox lidar+imu, /{left,right}/gripper/*")
