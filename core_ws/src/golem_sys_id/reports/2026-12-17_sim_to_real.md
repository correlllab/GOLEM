# Validating H1-2 simulation against recorded hardware

Use the [model checklist](2026-12-17_robot_model_inventory.md) and the
[recording index](../bags/README.md). The `0216_*` data cover 82 recordings.
The [candidate dynamics table](proposed_cl_assets_h1_2_dynamics.yaml) records
estimates. Verify the active model separately before using any value.

## Reproduce the measurements

1. Fetch the bag files with Git LFS. From `core_ws/src/golem_sys_id`, run
   the [analysis pipeline and validation tests](../analysis/README.md).
2. Check input hashes, missing samples, selected phases and the commanded
   slots. Exclude arm-hold ramps and interrupted returns from excitation fits.
3. Review the generated figures alongside `results_0216.yaml`. Keep confidence
   intervals, units, support state, gains and joint names with each result.

## Interpret the fits

- **Stops and friction.** Use mode 1 for free motion. Discard mode-0 brake
  coasts as passive friction estimates. Match the ankle pitch angle and mirror
  roll before comparing sides. Check both ankle torque slots because the
  linkage couples them. A slot’s `tau_est` alone cannot establish an effort limit.
- **Dynamics.** Account for gantry recoil, actual arm pose and gripper mass.
  Compare step and sweep fits. Model the hip-roll series drive separately.
  Separate velocity filtering from command delay before adjusting either.
- **IMU.** Pair opposite headings on the same floor to cancel slope.
  The `0216_imucal_{A1,B1,A2,B2}` reference gives roll +1.29° and pitch
  −1.53° (5th–95th percentiles +1.22° to +1.30° and −1.56° to −1.47°).
  Check which controller applies the correction. Avoid applying it twice.
- **Engagement.** Both `0216_paper15dof_engage` runs ended on the operator’s
  estop. The recorded target jumps reached 0.57 and 0.75 rad within 30 ms.
  Inspect the transition from pre-pose to policy commands before any retry.
  Neither recording validates walking.

Keep changes to safety limits, controller calibration and simulator parameters
separately reviewable. Validate a proposed change in simulation before any
coordinated hardware session.
