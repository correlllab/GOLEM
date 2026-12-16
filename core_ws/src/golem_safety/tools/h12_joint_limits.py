"""
Hold the H1-2's joint table, the source of robots/h12.yaml (tools/generate_robot_data.py).

The body joints in slot order: position in rad, velocity in rad/s, torque in N*m. The
positions are the hard stops measured on the robot, read from CL_Assets'
robots/h1_2/joint_limits.yaml (the single source, which also writes them into the H1-2's
URDFs and MJCFs); the velocity and torque limits are Unitree's, as in the URDFs.
"""
from pathlib import Path

import yaml

MOTOR_COUNT = 27

# the repo's CL_Assets submodule: tools/ -> golem_safety -> src -> core_ws -> repo root
H12_JOINT_LIMITS = (Path(__file__).resolve().parents[4]
                    / 'CL_Assets' / 'robots' / 'h1_2' / 'joint_limits.yaml')

JOINT_NAMES = [
    'left_hip_yaw_joint',
    'left_hip_pitch_joint',
    'left_hip_roll_joint',
    'left_knee_joint',
    'left_ankle_pitch_joint',
    'left_ankle_roll_joint',
    'right_hip_yaw_joint',
    'right_hip_pitch_joint',
    'right_hip_roll_joint',
    'right_knee_joint',
    'right_ankle_pitch_joint',
    'right_ankle_roll_joint',
    'torso_joint',
    'left_shoulder_pitch_joint',
    'left_shoulder_roll_joint',
    'left_shoulder_yaw_joint',
    'left_elbow_joint',
    'left_wrist_roll_joint',
    'left_wrist_pitch_joint',
    'left_wrist_yaw_joint',
    'right_shoulder_pitch_joint',
    'right_shoulder_roll_joint',
    'right_shoulder_yaw_joint',
    'right_elbow_joint',
    'right_wrist_roll_joint',
    'right_wrist_pitch_joint',
    'right_wrist_yaw_joint',
]

def _measured_stops():
    """Return the measured stops of CL_Assets/robots/h1_2/joint_limits.yaml in slot order."""
    with open(H12_JOINT_LIMITS) as handle:
        joints = yaml.safe_load(handle)['joints']
    if list(joints) != JOINT_NAMES:
        raise ValueError(f'{H12_JOINT_LIMITS}: joints differ from JOINT_NAMES')
    return [{'low': float(j['lower']['stop']), 'high': float(j['upper']['stop'])}
            for j in joints.values()]


URDF_POSITION_LIMITS = _measured_stops()

URDF_VELOCITY_LIMITS = [
    23.0, # left_hip_yaw_joint
    23.0, # left_hip_pitch_joint
    23.0, # left_hip_roll_joint
    14.0, # left_knee_joint
    9.0,  # left_ankle_pitch_joint
    9.0,  # left_ankle_roll_joint
    23.0, # right_hip_yaw_joint
    23.0, # right_hip_pitch_joint
    23.0, # right_hip_roll_joint
    14.0, # right_knee_joint
    9.0,  # right_ankle_pitch_joint
    9.0,  # right_ankle_roll_joint
    23.0, # torso_joint
    9.0,  # left_shoulder_pitch_joint
    9.0,  # left_shoulder_roll_joint
    20.0, # left_shoulder_yaw_joint
    20.0, # left_elbow_joint
    31.4, # left_wrist_roll_joint
    31.4, # left_wrist_pitch_joint
    31.4, # left_wrist_yaw_joint
    9.0,  # right_shoulder_pitch_joint
    9.0,  # right_shoulder_roll_joint
    20.0, # right_shoulder_yaw_joint
    20.0, # right_elbow_joint
    31.4, # right_wrist_roll_joint
    31.4, # right_wrist_pitch_joint
    31.4, # right_wrist_yaw_joint
]

URDF_TORQUE_LIMITS = [
    200.0, # left_hip_yaw_joint
    200.0, # left_hip_pitch_joint
    200.0, # left_hip_roll_joint
    300.0, # left_knee_joint
    60.0,  # left_ankle_pitch_joint
    40.0,  # left_ankle_roll_joint
    200.0, # right_hip_yaw_joint
    200.0, # right_hip_pitch_joint
    200.0, # right_hip_roll_joint
    300.0, # right_knee_joint
    60.0,  # right_ankle_pitch_joint
    40.0,  # right_ankle_roll_joint
    200.0, # torso_joint
    40.0,  # left_shoulder_pitch_joint
    40.0,  # left_shoulder_roll_joint
    18.0,  # left_shoulder_yaw_joint
    18.0,  # left_elbow_joint
    19.0,  # left_wrist_roll_joint
    19.0,  # left_wrist_pitch_joint
    19.0,  # left_wrist_yaw_joint
    40.0,  # right_shoulder_pitch_joint
    40.0,  # right_shoulder_roll_joint
    18.0,  # right_shoulder_yaw_joint
    18.0,  # right_elbow_joint
    19.0,  # right_wrist_roll_joint
    19.0,  # right_wrist_pitch_joint
    19.0,  # right_wrist_yaw_joint
]

assert len(JOINT_NAMES) == MOTOR_COUNT
assert len(URDF_POSITION_LIMITS) == MOTOR_COUNT
assert len(URDF_VELOCITY_LIMITS) == MOTOR_COUNT
assert len(URDF_TORQUE_LIMITS) == MOTOR_COUNT
