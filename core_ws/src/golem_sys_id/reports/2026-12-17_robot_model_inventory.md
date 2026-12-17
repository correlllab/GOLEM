# Comparing H1-2 models

Record the GOLEM revision, `git submodule status CL_Assets`, robot variant,
hand payload and simulator before comparing numbers. Check each training or
evaluation checkout separately. Use the files actually loaded by the run.

| Check | Source and comparison |
|---|---|
| Geometry and inertia | Start with [installed model paths](../../golem_ros2_models/README.md). Compare the URDF, MJCF and Isaac USD for joint axes, sensor masses, grippers, gravity compensation and payload. Compute inertia at the measured pose. |
| Limits | Read [the safety profile](../../golem_safety/robots/h12.yaml), then its run config. Compare mechanical stops, effort and velocity, estop offsets, target clipping and policy insets separately. |
| Motor dynamics | Inspect the MJCF and `golem_robocasa/h12_drive.py`. Record armature, friction, damping, hip-roll compliance, delay, velocity filtering and the implicit damping setting. |
| Contact | Match geometry, friction, solver, time step and support conditions. Check overrides in the scene and training environment. |
| Sensors | Confirm IMU frame and calibration, encoder offsets, timestamp units and motor slot mapping. Trace the active policy’s config before applying any correction. |

Check for generated copies and stale installs after changing a model. Keep
candidate parameters separate from deployed values. Use the
[comparison procedure](2026-12-17_sim_to_real.md) before recommending a change.
