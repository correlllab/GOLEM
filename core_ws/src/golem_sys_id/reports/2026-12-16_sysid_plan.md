# H1-2 system identification checklist

Use the [package instructions](../README.md) for launch names, arguments and
limits. The [bag index](../bags/README.md) records the settings of previous
runs. Treat those settings as provenance only. Check the installed launch
arguments with `ros2 launch golem_sys_id <file> --show-args`.

## Before commanding a motor

- Coordinate with the hardware operator. Rehearse the corresponding
  `*_sim.launch.py` on a dedicated nonzero domain first. Domain 0 is reserved
  for hardware. Use a separate shell for each environment.
- Check `ros2 pkg executables golem_sys_id` for `set_zero_torque`,
  `wrist_step` and `joint_excite`. Verify the selected build and robot.
- Stop other bringups and Unitree control. Check `ros2 node list` and
  `ros2 topic info /lowcmd --verbose`. Each launch starts its own safety
  writer. Run one at a time and verify shutdown before starting another.
- For hanging tests, support the robot on the gantry with feet at least 15 cm
  clear and nobody in the swing path. Let twisting settle. Check the z gyro
  magnitude is below 0.01 rad/s. Record the ankle offsets from the app.
- Check battery above 50%, at least 10 GB of free recording space and enough
  space for the intended session. Assign a second person to the hardware
  estop. Verify the estop latches during the supported zero-torque check,
  then stop and restart the launch before proceeding.

**Stop on unexpected motion, an unexpected starting angle, noise, a stumble
or a safety latch.** Press the estop, stop the launch and record the bag name
and symptoms. Investigate any refusal or latch before retrying.

## Select a measurement

| Measurement | Procedure |
|---|---|
| Static IMU and hand-moved stops | Use the zero-torque launch with mode 1 and enable recording. Mode 0 brakes the motors. Keep the pose and support conditions with the bag. |
| Wrist dynamics | Use the wrist step launch for one wrist axis. Check the full excursion against the joint limits before starting. |
| Joint response | Use the excitation launch for one supported joint. Check `joint_excite.GROUPS`, the center offset and excursion margin. Steps measure response, chirps measure frequency response and paired sweeps help separate gravity from friction. |
| Standing or walking | Use a separately reviewed controller procedure. Stop the identification launch first. Hanging tests cannot validate stance, engagement or walking. |

## Close the recording

Verify the recorder and safety node have exited. Check `metadata.yaml` and
`ros2 bag info <bag>`. For an interrupted recording, preserve a copy before
using `ros2 bag reindex <bag>`. Record launch arguments, mode, held joints,
app offsets, support, interruptions and missing channels. Keep database files
in Git LFS. Follow the [offline analysis guide](../analysis/README.md).
