# tests/blocks — block-stacking development suite (H1-2, RoboCasa Blocks task)

Runs `golem_skills`' `/skill/grasp` and `/skill/place` through stacking sequences that
build 3-block towers of 5 cm cubes on the Blocks task's table, with the H1-2 standing
on its ALMI leg policy, and scores every run from the simulator's ground truth. It is
a development harness: its reports (pass rates, failure classes, measurements) drive
the work on the skills' motion.

## Ground truth, and why it is acceptable here

Perception comes from stand-ins (`standin_perception.py`) that serve `gemini_query` and
`sam_segment` from the cubes' true poses, for the head camera and both hand cameras (the
request image's frame picks the camera; the hand cameras serve the grasp's visual servo), so skill motion can be developed without
Gemini and SAM noise. Both they and the harness read `/sim/ground_truth` and call
`/sim/reset_objects`, the sim's experiment surface, which exists only with the opt-in
`GOLEM_SIM_EXPERIMENT=1` (off by default; CLAUDE.md §8). The suite turns it on for its
own sim only. Nothing in the robot stack reads it: `golem_skills` is unchanged and calls
the same services it calls on the real models, building its object clouds from the
real aligned depth under the stand-in mask; the bringup's navigation runs on FAST-LIO
(`GOLEM_SIM_ODOM=0`, refused otherwise). Nothing in `core_ws` imports this directory and
no package installs it. A result here says the skills move well given perfect masks;
it says nothing about perception.

## Running

```bash
tests/blocks/test_blocks_stack.sh                          # every sequence, 3 runs each
tests/blocks/test_blocks_stack.sh --sequences left_only --runs 1
tests/blocks/test_blocks_stack.sh --group handover          # the sequences that step between grasps
tests/blocks/test_blocks_stack.sh --no-stance              # skip the stance phase
tests/blocks/test_blocks_stack.sh --visual-servo           # every grasp with the hand-camera servo
tests/blocks/test_blocks_stack.sh --keep                   # leave the stack up afterwards
tests/blocks/test_blocks_stack.sh --no-harness             # the stack only, to call skills by hand
GOLEM_TEST_VIDEO=1 tests/blocks/test_blocks_stack.sh --sequences right_only --runs 1   # OUT/stack.mp4
python3 tests/blocks/stack_harness.py --list               # the sequences (host)
python3 -m unittest discover -s tests/blocks -p 'test_projection.py'   # host, numpy only
```

The script is built on `tests/sim/common.sh` (suite `blocks`, its own build in
`container_cache/blocks_tests`, DDS domain 198 by default) and its header has the
arguments, environment and exit codes. It starts the sim headless with
`golem_sim.py --h12 --task Blocks` (`blocks_sim.py`), then in the sim's network
namespace `h12_sim.launch.py use_rviz:=false use_vision:=false` (no model servers and
no `golem_skills` of the bringup's), confirms the leg policy and waits for the band's
release, then starts the stand-ins, `golem_skills` (robot `h12`, sim time, no service
wait, the H1-2's Nav2 footprint) and the harness. With `--keep` it prints the
`docker exec` line for the ros container and stays up until `touch OUT/stop`. It exits
0 when at least 80 % of the runs pass. With `GOLEM_TEST_VIDEO=1` the run is not headless:
the MuJoCo viewer and RViz open on the host's display and the host records both into
`OUT/stack.mp4`, side by side (tests/sim/common.sh), one file per invocation, so film one
sequence and one run. A video run paces the sim at `GOLEM_SIM_RATE` (default 0.5, steady
where an unpaced sim sags under the rendering) and also writes `OUT/stack_2x.mp4`, sped up
to robot speed; the script prints the sim's real-time factor at the end.

## Reach steps

When a grasp or place fails with a message asking for a step (`step dx=+0.03 dy=+0.00`, m,
robot frame), the harness, as the caller, sends that `/skill/step` (scaled up along its
direction to at least 6 cm: a shorter one is inside the step skill's tolerance and does
not move the robot; a retry whose step moved the pelvis less than half the request is
logged "did not move") and retries the skill,
at most four times per sequence step (a far target's hint may take two or three steps; a
place only while its hand still holds the block by ground truth; never after a step that was
REFUSED or did not move the robot, which would repeat the same refusal). A reach step that
lands under half its length, not refused, halted or UNSTEADY, is sent once more for what is
left of it (by ground truth), counted in the retry's `sends`. The run record counts `reach_steps`, the
call keeps `reach_retries` (each vector, the attempt it followed, the step's outcome, the
stance before and after), and the report counts runs by the reach steps they needed. A
failure after the last retry keeps its class.

## Files

| File | What it is |
|---|---|
| `projection.py` | cube projection (exact per-pixel ray/box visibility), name mapping, prompt parsing, Gemini reply format; numpy only |
| `test_harness.py` | host unit tests of the harness's stance maths, classification, records and sequences |
| `test_projection.py` | host unit tests of `projection.py`, the Gemini round trip against `golem_skills`' own `gemini_boxes` |
| `standin_perception.py` | the `gemini_query` / `sam_segment` stand-ins, with a start-up self-check of the frame convention and opt-in noise knobs (`jitter_px`, `mask_grow_px`, `latency_s`) |
| `stack_harness.py` | runs and scores the sequences (`run`), lists them (`list`), engages the legs (`engage`) |
| `sequences.json` | the default sequences, each with its expected tower, bottom to top |
| `blocks_sim.py` | the sim role: `golem_sim.py --h12 --task Blocks`, stopped by `OUT/stop` |
| `test_blocks_stack.sh` | the host entry point |

## Table heights

`--task NAME` picks the sim's Blocks task: `Blocks` (the default, table top at 0.85 m) or
`Blocks75`, `Blocks80`, `Blocks90` (golem_robocasa/blocks_env.py TABLE_HEIGHTS). Nothing in
the suite assumes a height: after each reset the harness measures the table top from the
resting blocks (recorded as `table_top` in each run and in the report header) and judges
"left the table" and the tower from it. The stance band depends on the height
(sequences.json `stance_by_task`: 0.23-0.34 m from the edge, aim 0.28 m, at 0.85 m;
0.17-0.27 m at 0.75 m); a task without a band is refused.

## The stance phase

The robot shuffles while the leg policy engages, and the sim keeps the robot where the
last run left it (only the objects reset). So each run's reset first brings it back to a
known start: back to 0.45 m from the edge and squared, as part of the reset rather than
the stance budget; a robot then more than 0.25 m from the table's centre line fails the
run as `stance` at once.

Then, before a sequence's first step and before any step that carries its own `stance`,
the harness reads the true pelvis pose, computes its stance (distance back to the
table's near edge at world x = 0.20, y, yaw) and steps the robot with `/skill/step` into
the sequence's stance band: `edge_min`..`edge_max`, `y` +- `y_tol` (0.08 m), `yaw` +-
`yaw_tol` (0.10 rad). Here the test side plays a caller with perfect knowledge of the
robot's pose: the stance phase and the restance measure the edge distance, y and yaw from
ground truth, as test scaffolding standing in for a caller's own measurement; the skills
never see it, and `/skill/step` itself only sees its odometry and map.

A stance inside all three tolerances gets no step. Otherwise the fewest corrections, in
the cheapest order for the legs' margin: one yaw squaring, only for a yaw beyond 0.17 rad
(the step skill's small turns near the table make a small yaw worse) (backing straight off to 0.40 m
first when nearer than 0.30 m: a turn there swings the table's corner into the pelvis);
one move forward or back to the aim point, and one more if that ended outside the band (a move shorter than the step skill makes,
its `step_lin_tol` 4 cm plus 1 cm, aims at the band's far side instead); then a side-step
only while the lateral error is beyond tolerance, at most two, none after one that
STALLED or was UNSTEADY. Once per bringup, and again when a forward step says the map has
not seen the edge, it first steps back 0.4 m so the navigation map sees the table's edge.
At most six goals; REACHED, BLOCKED, STALLED and OVERSHOT alike, the result judged by
ground truth. A stance not reached fails the run as `stance` before any grasp, unless it
is marginal (still run, flagged `stance_marginal`): the edge distance within the band's
marginal range (at 0.85 m: 0.23-0.40 m, the upper edge soft because the skills answer a
too-far target with a step hint the reach retry follows), y within its tolerance plus 2 cm, and yaw within 0.17 rad, a yaw beyond the
band's 0.10 rad also recorded as `stance_marginal_yaw` (rad). A `step` in a sequence counts as done when it ends
within 4 cm and 0.08 rad of its target by ground truth, whatever outcome the skill
reported (both are recorded). The record also holds, at the first stance, each camera's
view of the blocks (`camera_views`: blocks fully in the image, each centre pixel), and per
run the corrections it took (`corrections`: side-steps, turns, back and edge moves).

Before every grasp and place (not before locates) the harness records the stance (and
`stance_drift` when the yaw is beyond 0.17 rad or the lateral offset beyond 0.12 m) and,
only when the edge distance is out of the band, restores that alone with one move forward
or back (two if the first ends outside the band): no turn or side-step, whose back-off can
strand the robot where the step skill will not approach. Then it goes on whatever the
result. A restance counts as reached when the edge distance is in the band, whatever
the yaw and y. Each is a `restance` in the run record (before and after,
steps); a held block lost during one is `lost_in_carry`. A skill that ends "the stance is
marginal" (its 'step to re-place the feet' is not chained) ends the run as
`stance_marginal`.
Sequences carry a `group`: the default run set is the five no-step sequences; `handover`
moves a block from the left column to the right through the middle with a side-step.

## Between runs

Each run is a fresh bringup by default (`--runs N` makes N bringups per sequence, each of
one run, summarised into `OUT/blocks`; the first builds core_ws and the others reuse it):
a run inside one bringup starts from the pose the last left, which no reset restores.
`--in-bringup` keeps all runs in one bringup, for debugging; then:

Each run starts with a reset, recorded in the run's `reset`: both grippers opened and
waited for open; `/sim/reset_objects` and the blocks at rest at their start poses; the
skills node's `/golem_skills/reset_memory` (its object memory and hold state survive the
sim's reset), with a warning when the node does not serve it, in which case restart the
bringup between runs; the arms go to `prep` with the first skill call.

## Goal timeouts

Each skill goal carries a timeout in robot time: 300 s for a grasp (`--grasp-timeout`; a far
grasp retried after a reach step needs it), 120 s for locate, place and step
(`--step-timeout`). The harness gives up on a goal with no result after three times that
in wall time plus 60 s.

## Which arm

The default sequences name no arm. The harness, as the caller, names it for a grasp of a
block standing in the middle column whose place target stands in a side column at that
moment (from ground truth: blocks already placed count where they now stand): that side's
arm, since the other cannot reach across the body to the place. Otherwise the skill
chooses. The hand-over sequences keep their explicit arms.

## Arm-side stance

With `--arm-side-stance on` (the default; recorded in each run), before every grasp and
place the harness, as the caller, takes the target's lateral position in the pelvis frame
(the block to grasp; for a place, the target block) and the working arm (the grasp's, else
the block's side; for a place, the holding hand). A target less than 0.10 m to that arm's
side gets side-steps of at most 0.15 m (`--side-step-max`) toward 0.14 m to that side, up to
two per skill call, each re-measured, stopping once the target is 0.10 m to the arm's side
(a step reporting the legs marginal, or UNSTEADY, ends that call's side-steps only); a side-step that leaves
the edge distance under 0.26 m is followed by one step back to 0.33 m. No step goal both
turns and translates: such a goal is sent as a turn, then the translation. None once a skill or step reported the
legs' stance marginal. Any base move (restance or arm-side) that went more than twice its
request, or left the stance outside the band with the yaw more than 0.17 rad off the intended
heading (the band's yaw turned by the arm-side turns asked for so far in the run), marks the run
`base_wandered`: no further base move is sent in it (the skills are still called). A far-row target is then approached to at most 0.30 m from the edge with one
forward move (`--far-row-place-aim M` aims a far-row place target's move at M instead,
e.g. 0.23 m, the band's near limit). `--yaw-cap RAD` cuts each arm-side turn so the yaw ends
within RAD of the band's, and drops one left under 0.18 rad (default 0: no cap).
`--base-row near` swaps a shuffled tower's base for a near-row block; it changes the task
(the tower stands nearer), so it is a diagnostic only. `--look-guard on` starts golem_skills with
`place_look_guard` (place's verification looks no wider than the hand and stopped between
looks once the legs' margin falls under 0.21 rad; default off). `--step-profile lmg` starts
golem_skills with `step_profile: lmg` (`/skill/step` drives held commands, a translation then a
turn, for lmg_deploy's Skills policy; default almi). Under `--arm-stack lmg` golem_skills runs
with `step_nav_cmd_vel_topic: /nav_cmd_vel`, so the step skill sees lmg_sim's Nav2 output. `--coarse-stance on` widens the stance band
to at least 8 cm / 0.15 rad (the step skill's tolerance too) and walks one turn and one forward or
back move, with no side-step, restance or reach step, so the grasp's reach check decides from
there (default off). `--extra-time on` gives golem_skills more time: every arm goal at least
15 s (`arm_goal_min_timeout`), the step skill's still wait 12 s, its stall windows doubled
(`step_stall_sec` 8 s, `step_lmg_stall_sec` 12 s) and up to 6 corrections (default off). `--stance-retries N` lets a stance
phase start its corrections over, up to N times, after a forward move that ends `BLOCKED` or `STALLED`
out of the band, or out of the band yawed past `MARGINAL_YAW`, so marking the base wandered (not after one that walked
over twice its request): it backs off, squares the yaw and walks in again (default 0). A retry waits up to 6 s of sim time for steady legs (the least leg margin on `/joint_states`, against golem_safety's limits, at least 0.16 rad for 1 s), else walks 0.12 m straight back once (the step skill's recovery walk for a marginal stance) and waits again; legs still marginal end the stance phase there (`retry_skipped` in the record). `--lmg-hold-max M` sets golem_skills' `step_lmg_hold_max` (default 0, off). `--lmg-heading-gain K` sets golem_skills' `step_lmg_heading_gain`: under `--step-profile lmg` a translation hold turns toward the target's yaw on the odometry yaw and keeps its direction in odom (default 0, off). `--lmg-pose-gain K` sets golem_skills' `step_lmg_pose_gain`: with `--lmg-heading-gain` set, the translation hold steers toward the target's position in odom instead (default 0, off). `--lmg-creep-tol M` sets golem_skills' `step_lmg_creep_tol`: the translation tolerance of an approach's creep hold, so `--coarse-stance`'s 0.08 m tolerance does not skip the last few cm (default 0, `step_lin_tol`). `--settle-before-prep on` sets golem_skills' `step_settle_before_prep`: a step whose arms start away from `prep` first waits on zero commands for steady legs (default off). `--stance-tol Y,YAW` replaces every stance's y and yaw tolerances (m, rad), e.g. to get past the stance phase to the skill under test (default: sequences.json's). `--reach-margin-from-clip on` sets golem_skills' `reach_margin_from_clip`: grasp and place rank candidates by joint margin from lmg_deploy's installed target clip (default off). `--contact-guard observe|on` sets golem_skills' `contact_guard`, with `--contact-guard-depth R` and `--contact-guard-sec S` its `contact_guard_depth` and `contact_guard_proximity_sec`: during servo, descent and climb moves an arm joint that far past its target clip for that long is logged, or under `on` stops the move and backs the hand off 2 cm (default off, 0, 0.05). `--visual-servoing on` sets golem_skills' `visual_servoing`: every grasp servoes on its hand camera, with a jaw-yaw term, and every place servoes its descent on the free hand's camera (default off). `--reoriented-releases on` sets golem_skills' `place_reoriented_releases` (default off). `--bag` also records
`/lowstate`, so a fall shows the legs and the IMU, `/lowcmd`, what golem_safety writes to every motor, and `/cmd_vel` and `/nav_cmd_vel`, the walk
commands. Each move is an `arm_side_step` in the run record (target y or edge distance
before and after, the step's outcome and true displacement), counted per run.

## "Step back that far first"

A forward `/skill/step` (a far-row move-in or a reach step) that comes back REFUSED because
the map has not seen the table's edge ("… step back that far first") is answered once per
run: one backward step to 0.60 m from the edge, then one forward step to the distance the
refused move wanted. It counts against no budget and is recorded as `edge_seen_backoff`
(the edge distance before, at the far point and after, both outcomes); a backward step that
is refused, halted or UNSTEADY ends it there. The harness spends that one back-off at the
run's opening stance, with both hands empty, unless the stance phase already stepped back:
then the map holds the edge before any grasp or place, and /skill/step allows their forward
moves. It never backs off while a hand holds a block: walking back leaves the held block's
returns in the OctoMap ahead of the robot, and the walk back in stops on them (`BLOCKED`, "an
obstacle 0.08 m ahead"). A far-row move made through the back-off does not count as a base
that wandered.

## Locating first

Each sequence's `locate` list names the blocks it uses. Before the first grasp, hands
free, the harness calls `/skill/locate` on each, which fills the skills node's object
memory (head camera, then the hand cameras), and records which camera found each block and
how far the returned position (pelvis frame) is from the block's true centre; the report
splits the locates and their errors by camera. A failed
locate does not stop the sequence; the grasp or place after it says what failed.

## The report

`OUT/blocks/runs/<sequence>-<n>.json` holds one run: each step's skill result, wall and
sim durations, what found a grasp's or place's target (`found_by`: a hand camera, the
head camera or the fresh memory, from the skill's message), the reach hint's direction
when a target was out of reach, whether the visual servo was on, which blocks lay fully inside the head
camera's image at the run's start (`head_view`), the measurements below, the final tower check per level and the tower
blocks' heights over time (10 Hz). `OUT/blocks/summary.json` and `report.md` hold the
pass rate per sequence, a "Head camera sees: ..." line per layout, each run's stance
lines (edge distance, y, yaw before -> after, steps, seconds) with the stance statistics, the failure classes with counts and the medians of:

- the grasped block's position and tilt in the arm's pinch frame (`<arm>_grasp_frame`)
  right after the grasp returns, and how often the block left the table;
- `release`, sampled at the open: the last ground-truth sample at or before the gripper's
  aperture starts to grow on `/<arm>/gripper/state` (else the held block starting to
  fall): `dxy`, the held block's horizontal offset from the target's centre; `gap`, its
  bottom minus the target's top (the set-down height); `target_moved`, how far the target
  had moved since the place began;
  `offset_world` and `offset_target`: the held block's centre minus the target's, in the
  world frame and in the target block's own frame;
- `rest`, sampled at the place's end (the block has landed and the hand retreated):
  `dxy` and `dz` (bottom minus the target's top, about 0 when it rests on it) and the
  block's tilt, and the same offset vectors; the final tower's levels record each block's
  offset from the block below and from the base (`from_below`, `from_base`);
- the true pelvis displacement and yaw change over each skill call;
- the localisation error: FAST-LIO's pelvis (`camera_init -> pelvis`) minus the true
  pelvis, each relative to the run's start.

## Failure classes

A failed run gets the first of these found in step order (`classify_run`), from ground
truth trajectories first and the skill's result message second:

| Class | Meaning |
|---|---|
| `stance_marginal` | a skill reported the legs' margin too small to go on ("the stance is marginal") |
| `stance` | the stance was not reached (or a `step` in the sequence fell short of its target); no skill step ran after it |
| `robot_fell` | the true pelvis dropped below 0.77 m or tilted over 15° (the remaining runs stop) |
| `halt` | the skill halted on the heartbeat or an estop |
| `timeout` | a skill hit its timeout, or the harness's wall guard cancelled it |
| `detect` | the skill could not find the object or the target |
| `out_of_reach` | the skill found no reachable grasp or release pose |
| `empty_grip` | the grasp returned, but the block never left the table |
| `lost_in_carry` | the block left the table, then fell before the gripper opened |
| `tower_knocked` | a block already in the tower moved more than 1 cm |
| `off_target_release` | released more than half a side off the target's centre |
| `toppled_after_release` | every step succeeded and released on target, but the tower did not stand at the end |
| `skill_error` | anything else the skill reported as a failure |

A run passes when, 3 s of sim time after the last step, each tower block's centre is
within half a side horizontally of the block below, within 1 cm of the stacked height,
tilted under 10° and still over the last second.
