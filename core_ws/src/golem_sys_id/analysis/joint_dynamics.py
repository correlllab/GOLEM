"""
Write h1_2_joint_dynamics.yaml: best-estimate armature, damping and frictionloss per body joint.

    python3 joint_dynamics.py <friction_fit.json> <out.yaml>

friction_fit.json is friction.py's --out (each joint's coast-down A and B with 5-95%
intervals, and its URDF distal-link inertia). Per joint, with I = links + armature:

- armature (kg*m^2): 0.01 on every joint (wrist roll measured, the rest the best-supported
  published value; the conflicts are in the file), 0.02 on the ankles (two linkage motors);
- damping (N*m*s/rad): max(B, 0) * I, the 5-95% range from B's interval over the inertia
  range; never the MuJoCo models' 10;
- frictionloss (N*m): A * I where the coasts identify friction (wrists, hip yaw, ankles);
  elsewhere gravity acts during the coasts and it is unidentified: 0.2 (the models' current
  value and Unitree's G1), with A * I_high as a loose upper bound.

Each value carries its source and a confidence; the file's header holds the published
values and the rules.
"""

import json
import sys

import sysid_common as common
import yaml

ARMATURE = 0.01
ARMATURE_RANGE = [0.005, 0.1]
ANKLE_ARMATURE = 0.02
ANKLE_ARMATURE_RANGE = [0.01, 0.05]
WRIST_ARMATURE_RANGE = [0.005, 0.015]
FRICTION_UNIDENTIFIED = 0.2
# Powered-fit lower bounds on the wrists' total inertia (wrists.py ident, both torque sources).
WRIST_I_LOWER = {
    'left_wrist_roll_joint': 0.0086, 'left_wrist_pitch_joint': 0.0048,
    'left_wrist_yaw_joint': 0.0073, 'right_wrist_roll_joint': 0.0104,
    'right_wrist_pitch_joint': 0.0062, 'right_wrist_yaw_joint': 0.0052,
}
GRAVITY_FREE = ('hip_yaw',)          # with the robot hanging, the coast feels no gravity
# Gravity's torque changes along these joints' coasts, leaking into B as well as A.
GRAVITY_LOADED = ('hip_pitch', 'hip_roll', 'knee', 'shoulder_pitch', 'shoulder_roll', 'elbow')
MIRROR = {'left_shoulder_roll_joint': 'right_shoulder_roll_joint'}   # too few coasts

HEADER = {
    'robot': 'h1_2',
    'date': '2026-12-15',
    'units': 'armature kg*m^2, damping N*m*s/rad, frictionloss N*m, about each joint axis',
    'method': (
        'Motors-off coast-downs of the 2026-12-15 zero-torque runs (joint_limits_test, '
        'joint_limits_test_2; golem_sys_id analysis/friction.py): deceleration = A + B * speed, '
        'A = Coulomb / I, B = viscous / I, 5-95% from bootstrap over whole coasts. I = URDF '
        'distal links (analysis/link_inertia.py) + armature. Wrist inertia: powered fit on the '
        'coop150k walks (analysis/wrists.py ident; roll identified, pitch and yaw lower bounds). '
        'Report: golem_sys_id reports/2026-12-15_joint_limits_and_walking.md sections 6.4, 7.'),
    'published_armature': {
        'unitree_mujoco_h1_2': 'none set (MuJoCo default 0) in h1_2_handless.xml',
        'unitree_mujoco_h1': '0.1 every joint (and damping 1)',
        'unitree_mujoco_g1': '0.01 every joint (damping 0.05, frictionloss 0.2; wrists 0.1)',
        'isaaclab_h1_cfg': 'none set (0)',
        'isaaclab_g1_cfg': '0.01 (0.03 on the ankles in its locomanipulation config)',
        'unitree_rl_lab': ("third-party description of Unitree's actuator model: rotor "
                           '0.489e-4 kg*m^2 through 4.5 x 3.18 gears, armature ~0.0102; the '
                           'joint it describes is not stated'),
        'lmg_isaac_training': ('0.01 every joint (IdealPDActuatorCfg), no friction, no passive '
                               'damping'),
        'cl_isaaclab_sim': '0 (armature not set on the body actuators)',
        'golem_mjcf_now': ('0.1 every joint, with damping 10 and frictionloss 0.2 '
                           '(h1_2_magpie.xml class h1_2, robosuite robot.xml)'),
        'choice': ("0.01: measured on wrist roll (0.006-0.011), the training plant, Unitree's "
                   "G1 and the unitree_rl_lab figure agree; Unitree's H1 MJCF (0.1) and the "
                   'unset official H1-2 MJCF (0) conflict. The big leg motors (M107) are not '
                   'measured: low confidence there until the hung step tests.'),
    },
    'ankles': (
        'The ankles are driven by two motors through a linkage; the URDF holds only the foot '
        "(0.0051 pitch, 0.0008 roll), not the motors' inertia reflected through the linkage. "
        'armature 0.02 (two ~0.01 motors, about 1:1) is a recommendation, range 0.01-0.05; '
        'damping and friction scale with it.'),
    'hip_roll_drive': (
        "golem_robocasa/h12_drive.py's series drive (J 0.08, k 2000, c 10) was fitted with the "
        'hip-roll link at the MJCF default damping 10; with that damping at ~0-1 the 20 Hz mode '
        'is less damped, so the drive must be refitted (c at least) before this table is used '
        'on the hip rolls.'),
}


def r(x: float, digits: int = 4) -> float:
    """Return x rounded, as a plain float."""
    return float(round(float(x), digits))


def joint_entry(name: str, fit: dict) -> dict:
    """Return one joint's armature, damping and frictionloss with ranges, sources, confidences."""
    link = fit['I_link']
    a, (a5, a95) = fit['A'], fit['A_5_95']
    b, (b5, b95) = fit['B'], fit['B_5_95']
    if 'wrist' in name:
        arm, arm_range = ARMATURE, WRIST_ARMATURE_RANGE
        arm_src = 'measured (wrist roll)' if 'roll' in name else 'measured on wrist roll, applied'
        arm_conf = 'medium' if 'roll' in name else 'low-medium'
        i_lo = WRIST_I_LOWER[name]
        i_hi = link + arm_range[1]
    elif 'ankle' in name:
        arm, arm_range = ANKLE_ARMATURE, ANKLE_ARMATURE_RANGE
        arm_src, arm_conf = 'recommended (linkage motors not modelled)', 'low'
        i_lo, i_hi = link + arm_range[0], link + arm_range[1]
    else:
        arm, arm_range = ARMATURE, ARMATURE_RANGE
        arm_src = 'published (training plant, Unitree G1, unitree_rl_lab); conflicts in header'
        arm_conf = 'low'
        i_lo, i_hi = link + arm_range[0], link + arm_range[1]
    inertia = link + arm
    damping = {
        'value': r(max(b, 0.0) * inertia),
        'range_5_95': [r(max(b5, 0.0) * i_lo), r(max(b95, 0.0) * i_hi)],
        'source': 'measured (coasts)' if b5 > 0 else 'bounded (coasts; B interval spans 0)',
        'confidence': 'medium' if 'wrist' in name else 'low-medium',
    }
    if any(g in name for g in GRAVITY_LOADED):
        damping['source'] = 'bounded (coasts; gravity acts, so B may be inflated)'
        damping['confidence'] = 'low'
    identified = 'wrist' in name or 'ankle' in name or any(g in name for g in GRAVITY_FREE)
    if identified:
        friction = {
            'value': r(a * inertia),
            'range_5_95': [r(a5 * i_lo), r(a95 * i_hi)],
            'source': 'measured (coasts)',
            'confidence': ('medium' if 'wrist' in name else
                           'low' if 'ankle' in name else 'low-medium'),
        }
    else:
        friction = {
            'value': FRICTION_UNIDENTIFIED,
            'range_5_95': [0.0, r(max(a95, 0.0) * i_hi)],
            'source': ("unidentified: gravity acts during the coasts; 0.2 = the models' "
                       "current value and Unitree's G1; the upper end is A * I, which gravity "
                       'inflates'),
            'confidence': 'unidentified',
        }
    return {
        'I_link_urdf': r(link),
        'armature': {'value': arm, 'range_5_95': arm_range, 'source': arm_src,
                     'confidence': arm_conf},
        'damping': damping,
        'frictionloss': friction,
        'coast_fit': {'coasts': fit['coasts'], 'A': r(a, 2), 'A_5_95': [r(a5, 2), r(a95, 2)],
                      'B': r(b, 2), 'B_5_95': [r(b5, 2), r(b95, 2)]},
    }


def main():
    """Write the YAML from friction.py's fits."""
    with open(sys.argv[1]) as stream:
        fits = json.load(stream)
    names = [j['name'] for j in common.joints()]
    joints = {}
    for name in names:
        source = MIRROR.get(name, name)
        entry = joint_entry(name, fits[source])
        if source != name:
            entry['note'] = f'too few coasts; values from {source} (mirror)'
            entry['I_link_urdf'] = r(fits[source]['I_link'])
        joints[name] = entry
    for side in ('left', 'right'):
        joints[f'{side}_hip_yaw_joint']['frictionloss']['note'] = (
            'left 0.99 (27 coasts) against right 0.30 (39): not mirrored; a hand may have braked '
            'some left coasts. Re-measure (plan item c).')
    if 'torso_joint' in joints:
        joints['torso_joint']['note'] = (
            'the coasts turn the hanging upper body against the legs, so the inertia used '
            '(URDF upper body) is uncertain; damping low confidence')
    with open(sys.argv[2], 'w') as stream:
        yaml.safe_dump(dict(HEADER, joints=joints), stream, sort_keys=False, width=110)
    print('wrote', sys.argv[2])


if __name__ == '__main__':
    main()
