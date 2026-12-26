# Block stacking in RoboCasa

Use this H1-2 suite to check grasp, placement and stepping with 5 cm cubes.
It scores three-block towers. **The harness supplies masks from simulator
ground truth.** A pass validates motion under those conditions. Check
perception separately with the model servers.

## Run

From the repository root, list sequences and run the host tests with NumPy.

```bash
python3 tests/blocks/stack_harness.py --list
python3 -m unittest discover -s tests/blocks
```

Build the RoboCasa and ROS images as in [setup](../../docs/SETUP.md). Use a
nonzero DDS domain. Choose a command below. The wrapper enables
`GOLEM_SIM_EXPERIMENT=1` only in the test sim. Keep `GOLEM_SIM_ODOM=0`
so navigation uses FAST-LIO.

```bash
tests/blocks/test_blocks_stack.sh --sequences left_only --runs 1
tests/blocks/test_blocks_stack.sh --group handover --visual-servo
tests/blocks/test_blocks_stack.sh --group all
GOLEM_TEST_VIDEO=1 tests/blocks/test_blocks_stack.sh --sequences right_only --runs 1
```

The default group runs three times per sequence with a fresh bringup per
run. The first build populates `container_cache/blocks_tests`. Keep the
printed output directory. An explicit `OUT` must be empty.

## Choose a test condition

| Goal | Option |
|---|---|
| Change table height | `--task Blocks75`, `Blocks80` or `Blocks90`. Default `Blocks` is 0.85 m. Check `stance_by_task` in [sequences.json](sequences.json). |
| Isolate a stance issue | Override `--stance-band MIN,MAX` in metres or `--stance-tol Y,YAW` in metres and radians. `--no-stance` skips positioning. |
| Choose the stance from the task | `--stand carry` walks to the one stand and arm [golem_skills](../../core_ws/src/golem_skills/golem_skills/stand.py) names for a grasp and its place, and never turns at the table. The default `turns` holds the sequence's one stance and turns there. The two are different tasks: compare runs of one setting only. |
| Walk to a target | `--walk-target on` lets the whole-body policy's node walk each step to its target (`lmg_deploy`'s `walk_target_topic`) instead of holding one velocity. It needs `--arm-stack lmg --step-profile gait`. |
| Check hand-camera corrections | Use `--visual-servo`. The harness supplies masks for head and hand cameras. |
| Adjust deadlines | `--grasp-timeout` defaults to 300 seconds of robot time. `--step-timeout` defaults to 120 for other skills. |
| Debug repeated attempts | `--in-bringup` shares a stack. Resetting objects and memory leaves the previous robot pose in place. |
| Inspect the running stack | `--keep` holds it after the harness. `--no-harness` starts it for manual calls. Use the printed shell command, then create the `stop` file in the printed output directory. |

See [the wrapper header](test_blocks_stack.sh) for controller, stepping,
recording and troubleshooting options. Keep the same task, seed, stance
settings and controller when comparing runs.

## Diagnose a run

1. Start with `blocks/report.md` and `blocks/summary.json`. A scored suite
   requires at least 80% of runs to pass. Inspect the failing sequence’s
   run JSON under `blocks/runs/` in its run directory. With `lmg_deploy` the
   report also counts the control steps the leg policy lost. Treat a run that
   lost more than a few in one second with care: the computer may have been
   too busy.
2. Check reset, stance and camera visibility before changing the grasp.
   The opening backoff lets the map see the edge while both hands are empty.
   A failed locate is recorded and the sequence can continue.
3. Inspect `reach_retries` for requested steps and actual motion. A sequence
   step allows up to four reach retries. A placement retry requires the
   block to remain held. Check stance and balance before repeating a refusal.
4. Compare release with rest. Check horizontal offset, release gap, target
   movement and final tilt. Compare measured pelvis displacement with FAST-LIO
   drift to separate base motion from localization error.

[The harness](stack_harness.py) assigns the first failure in step order.
Use `classify_run` for the exact precedence. A fall stops subsequent runs.

A run passes when, 3 s of sim time after the last step, each tower block's centre is
within half a side horizontally of the block below, within 1 cm of the stacked height,
tilted under 10° and still over the last second.
