# Interpreting H1-2 joint and walking recordings

Use the [bag index](../bags/README.md) to identify the controller, motor mode
and support conditions. Follow the [analysis guide](../analysis/README.md)
to extract recordings and run the scripts below.

## Joint stops

Run `limits.py` to compare repeated pushes with the profile and URDF.
Check sampling gaps, motor mode and time at each extreme. For ankles use
`ankle_limits` on both sides, compare matched pitch bins and mirror roll.
Record the app offsets. Sparse bins and a single push cannot establish a stop.
Keep physical stops, estop thresholds and target clipping separate.
Review any generated table before proposing changes to the robot profile.

## Walking

Run `walking.py overview` to identify steady command windows and interruptions.
Use `tracking`, `legs` and `gait` to compare commanded and measured velocity,
leg asymmetry and gyro yaw. The H1-2 MID-360 is upside down. The analysis
applies a 180° rotation about x to raw FAST-LIO odometry. Do not apply it twice.
Separate drift at rest from tracking error while moving and check time alignment.

## 6.4 Wrist inertia and damping

`wrists.py ident` uses powered motion. Check excitation on each axis and
compare with distal-link inertia at the test pose. Treat weakly excited axes
as bounds. Use a dedicated step recording for an independent fit.

## 7. Joint dynamics

**The mode-0 coast fits in `h1_2_joint_dynamics.yaml` include motor braking.**
Do not use them for passive damping or friction. Use the mode-1 recordings
and [powered excitation analysis](2026-12-17_sim_to_real.md). Preserve the
original mode, pose, units and uncertainty with each estimate.
