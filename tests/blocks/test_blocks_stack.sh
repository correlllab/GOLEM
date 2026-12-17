#!/bin/bash
# Block-stacking development suite for the H1-2, run from the host: /skill/grasp and
# /skill/place stack 5 cm cubes into 3-block towers in the RoboCasa Blocks task, with
# perception from ground-truth stand-ins, scored from the sim's ground truth.
#
#   tests/blocks/test_blocks_stack.sh [--sequences a,b] [--runs N] [--step-timeout S] [--task NAME] [--stance-band MIN,MAX] [--group G] [--visual-servo] [--no-stance] [--keep] [--no-harness]
#
# Arguments:
#   --sequences a,b   sequences of tests/blocks/sequences.json to run (default all)
#   --runs N          runs of each sequence (default 3), each in a fresh bringup of its own
#                     (OUT/<sequence>-<n>, summarised into OUT/blocks); the first builds
#                     core_ws, the others reuse it
#   --in-bringup      run every run in one bringup instead (debugging: a run then starts from
#                     the pose the last one left)
#   --grasp-timeout S s of robot time per grasp goal (default 300)
#   --side-step-max M the longest arm-side step, m (default 0.15)
#   --arm-side-stance on|off  before a grasp or place, side-step so the target stands on the
#                     working arm's side and bring a far-row target within 0.30 m (default on)
#   --step-timeout S  s of robot time per skill goal (default 120)
#   --task NAME       the sim's Blocks task (default Blocks, the 0.85 m table; Blocks75, ...:
#                     golem_robocasa/blocks_env.py TABLE_HEIGHTS); the harness picks the stance
#                     band for it (sequences.json stance_by_task)
#   --stance-band MIN,MAX  override the task's stance band (m from the table's edge), e.g. to
#                     test a skill from one stance
#   --group G         without --sequences, run group G of sequences.json (default "default"; "all")
#   --opening-backoff on|off  at the first stance, with both hands empty, step back until the map
#                     sees the table edge, then walk in (default on)
#   --look-guard on|off  golem_skills' place_look_guard: place's verification looks go no
#                     wider than the hand after the climb, and stop once the legs' margin
#                     falls under its look gate (default off)
#   --walk-retry on|off  retry a grasp once that stopped because the robot walked since it
#                     saw the object, detecting it anew from there (stack_harness.py; default off)
#   --turn-stop on|off  golem_skills' step_yaw_stop_lead: on stops /skill/step's turns on the
#                     measured yaw (0 s lead), off keeps the skill's default lead (default off)
#   --yaw-cap RAD     arm-side turns keep the yaw within RAD of the band's (default 0: no cap)
#   --far-row-place-aim M  a far-row place target's stance aims M from the edge (default: the
#                     harness's FAR_ROW_AIM, 0.28 m)
#   --base-row any|near  near swaps a shuffled tower's base for a near-row block: a diagnostic
#                     that changes the task (default any)
#   --no-stance       skip the harness's stance phase (no /skill/step before the sequences)
#   --visual-servo    ask every grasp for the hand-camera visual servo (stack_harness.py)
#   --keep            leave the sim and the stack up after the harness, until OUT/stop
#                     exists; prints how to exec into the ros container
#   --no-harness      start everything but the harness (implies --keep)
#   --bag             record a rosbag2 per run in OUT/<run>/bag: the /grasp_frame_target feedback
#                     and status, /{left,right}_grasp_frame_pose, /joint_states, /lowstate and
#                     the sim's /sim/ground_truth (default off)
#
# Builds core_ws (into container_cache/blocks_tests) and starts, with tests/sim/common.sh:
#   1. the sim, headless: tests/blocks/blocks_sim.py runs golem_sim.py --h12 --task NAME
#      with GOLEM_SIM_EXPERIMENT=1 (the opt-in /sim/ground_truth and /sim/reset_objects,
#      read only by this suite's test-side programs) and GOLEM_SIM_ODOM=0;
#   2. in the sim's network namespace, the ros container runs
#      'ros2 launch golem_bringup h12_sim.launch.py use_rviz:=false use_vision:=false'
#      (use_rviz:=true with GOLEM_TEST_VIDEO=1)
#      (use_vision:=false: no gemini, sam or graspgen server and no golem_skills of the
#      bringup's; this suite starts its own), the band release with the leg policy's
#      /lowerbody/confirm_engage (stack_harness.py engage), standin_perception.py
#      (gemini_query and sam_segment from ground truth), golem_skills on sim time
#      (robot h12, wait_for_services false, the H1-2's Nav2 footprint, grasp_method
#      heuristic: the sequences ask for top_down) and stack_harness.py run.
# The harness writes OUT/blocks/{runs/*.json,summary.json,report.md}; the node logs are
# OUT/{launch,standin,skills,engage}.log, the sim's OUT/sim.log.
#
# The containers have no network of their own (tests/sim/common.sh), so no DDS leaves
# the host. ROS_DOMAIN_ID must not be 0.
#
# Env:
#   GOLEM_SIM_ODOM  must be unset: the stack runs on FAST-LIO, never the sim's odometry
#   CORE_WS, OUT, SIM_IMAGE, ROS_IMAGE   as tests/sim/test_sim_stack.sh (OUT default
#                   tests/results/blocks-stack-<time>-<pid>)
#   ROS_DOMAIN_ID   default 198
#   GOLEM_CAMERAS, GOLEM_CAMERA_SCALE, GOLEM_SIM_RATE   passed to the sim as the shell
#                   has them, docker/.env's never
#   BLOCKS_ONE_BRINGUP, BLOCKS_SKIP_BUILD   set by this script for its own one-run bringups
#                   (1: this invocation is one of them; 1: reuse the first one's build)
#   GOLEM_TEST_VIDEO 1: record the whole invocation (tests/sim/common.sh): the sim opens its
#                   MuJoCo viewer and the bringup RViz on the host's X display (DISPLAY), and
#                   the host records both windows with ffmpeg's x11grab into OUT/stack.mp4,
#                   side by side (needs xauth, xwininfo and ffmpeg with x11grab). One file
#                   per invocation: select one sequence and one run to film a single tower.
#                   The sim runs at GOLEM_SIM_RATE (default 0.5 for a video run: the windows
#                   cost rendering time), and OUT/stack_2x.mp4 is the recording sped up by
#                   1/GOLEM_SIM_RATE, at robot speed. Check the real-time factor printed at
#                   the end holds at that rate. A video that fails is reported and does not
#                   fail the run.
#
# Exit: 0 when at least 80% of the runs pass (or --no-harness/--keep without a harness
#   failure to report); 1 when fewer pass or a container or wait fails; 2 for bad
#   arguments, a set GOLEM_SIM_ODOM, a bad domain or a non-empty OUT; 3 when the core_ws
#   build fails.
set -eo pipefail

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# The arguments.
SEQUENCES=all RUNS=3 STEP_TIMEOUT=120 GRASP_TIMEOUT=300 KEEP=0 HARNESS=1 SERVO= GROUP=default NOSTANCE= TASK=Blocks BAND= ARM_STACK=upper_ik SEED= BAG=0
IN_BRINGUP=0 ARM_SIDE=on OPENING=on LOOK_GUARD=off WALK_RETRY=off TURN_STOP=off SIDE_MAX=0.15 YAW_CAP=0 FAR_AIM= BASE_ROW=any
usage() { echo "usage: $0 [--sequences a,b] [--runs N] [--step-timeout S] [--task NAME] [--stance-band MIN,MAX] [--group G] [--visual-servo] [--no-stance] [--grasp-timeout S] [--arm-side-stance on|off] [--opening-backoff on|off] [--look-guard on|off] [--walk-retry on|off] [--turn-stop on|off] [--yaw-cap RAD] [--far-row-place-aim M] [--base-row any|near] [--side-step-max M] [--in-bringup] [--keep] [--no-harness]" >&2; exit 2; }
while [ $# -gt 0 ]; do
    case "$1" in
        --sequences) SEQUENCES=${2:?}; shift 2 ;;
        --runs) RUNS=${2:?}; shift 2 ;;
        --step-timeout) STEP_TIMEOUT=${2:?}; shift 2 ;;
        --grasp-timeout) GRASP_TIMEOUT=${2:?}; shift 2 ;;
        --in-bringup) IN_BRINGUP=1; shift ;;
        --arm-side-stance) ARM_SIDE=${2:?}; shift 2 ;;
        --opening-backoff) OPENING=${2:?}; shift 2 ;;
        --look-guard) LOOK_GUARD=${2:?}; shift 2 ;;
        --walk-retry) WALK_RETRY=${2:?}; shift 2 ;;
        --turn-stop) TURN_STOP=${2:?}; shift 2 ;;
        --yaw-cap) YAW_CAP=${2:?}; shift 2 ;;
        --far-row-place-aim) FAR_AIM=${2:?}; shift 2 ;;
        --base-row) BASE_ROW=${2:?}; shift 2 ;;
        --side-step-max) SIDE_MAX=${2:?}; shift 2 ;;
        --visual-servo) SERVO=--visual-servo; shift ;;
        --arm-stack) ARM_STACK=${2:?}; shift 2 ;;
        --shuffle-seed) SEED=${2:?}; shift 2 ;;
        --bag) BAG=1; shift ;;
        --group) GROUP=${2:?}; shift 2 ;;
        --task) TASK=${2:?}; shift 2 ;;
        --stance-band) BAND=${2:?}; shift 2 ;;
        --no-stance) NOSTANCE=--no-stance; shift ;;
        --keep) KEEP=1; shift ;;
        --no-harness) HARNESS=0 KEEP=1; shift ;;
        *) usage ;;
    esac
done
[[ "$RUNS" =~ ^[1-9][0-9]*$ ]] || usage
[[ "$STEP_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || usage
[[ "$GRASP_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || usage
[[ "$ARM_SIDE" =~ ^(on|off)$ ]] || usage
[[ "$OPENING" =~ ^(on|off)$ ]] || usage
[[ "$LOOK_GUARD" =~ ^(on|off)$ ]] || usage
[[ "$WALK_RETRY" =~ ^(on|off)$ ]] || usage
[[ "$TURN_STOP" =~ ^(on|off)$ ]] || usage
[[ "$YAW_CAP" =~ ^[0-9]*\.?[0-9]+$ ]] || usage
[ -z "$FAR_AIM" ] || [[ "$FAR_AIM" =~ ^0?\.[0-9]+$ ]] || usage
[[ "$BASE_ROW" =~ ^(any|near)$ ]] || usage
[[ "$SIDE_MAX" =~ ^0?\.[0-9]+$ ]] || usage
[[ "$TASK" =~ ^[A-Za-z0-9_]+$ ]] || usage
[[ "$SEQUENCES" =~ ^[A-Za-z0-9_,]+$ ]] || usage
[[ "$GROUP" =~ ^[A-Za-z0-9_]+$ ]] || usage
[ -z "$BAND" ] || [[ "$BAND" =~ ^0?\.[0-9]+,0?\.[0-9]+$ ]] || usage

# One run per bringup (the default): every run of every selected sequence is a fresh bringup of
# its own, this script again with --runs 1 into OUT/<sequence>-<n>; the first builds core_ws,
# the others reuse the build. Then the runs are summarised into OUT/blocks. A run inside one
# bringup inherits the last run's pose, which the reset cannot restore (--in-bringup keeps that
# mode, for debugging).
if [ "$IN_BRINGUP" != 1 ] && [ "${BLOCKS_ONE_BRINGUP:-0}" != 1 ] && [ "$HARNESS" = 1 ] && [ "$KEEP" = 0 ]; then
    OUT=${OUT:-$(cd -- "$HERE/../.." && pwd)/tests/results/blocks-stack-$(date +%Y%m%dT%H%M%S)-$$}
    mkdir -p "$OUT"
    [ -z "$(ls -A "$OUT")" ] || { echo "[test_blocks_stack] $OUT is not empty; use a new OUT" >&2; exit 2; }
    names=$(python3 "$HERE/stack_harness.py" names --sequences "$SEQUENCES" --group "$GROUP" --task "$TASK" \
        ${BAND:+--stance-band "$BAND"}) || exit 2
    skip_build=0
    for i in $(seq 1 "$RUNS"); do
        for seq in $names; do
            echo "[test_blocks_stack] bringup: $seq, run $i of $RUNS"
            BLOCKS_ONE_BRINGUP=1 BLOCKS_SKIP_BUILD=$skip_build OUT="$OUT/$seq-$i" "$0" --sequences "$seq" --runs 1 \
                --task "$TASK" --step-timeout "$STEP_TIMEOUT" --grasp-timeout "$GRASP_TIMEOUT" --arm-side-stance "$ARM_SIDE" --opening-backoff "$OPENING" --look-guard "$LOOK_GUARD" --walk-retry "$WALK_RETRY" --turn-stop "$TURN_STOP" --yaw-cap "$YAW_CAP" ${FAR_AIM:+--far-row-place-aim "$FAR_AIM"} --base-row "$BASE_ROW" --side-step-max "$SIDE_MAX" \
                ${BAND:+--stance-band "$BAND"} $SERVO $NOSTANCE --arm-stack "$ARM_STACK" --shuffle-seed "${SEED:-$((1000 + i))}" $([ "$BAG" = 1 ] && echo --bag) > "$OUT/$seq-$i.log" 2>&1 || true
            if [ ! -s "$OUT/$seq-$i/blocks/runs/$seq-0.json" ]; then
                echo "[test_blocks_stack] No verdict for $seq-$i. See $OUT/$seq-$i.log" >&2
                exit 2
            fi
            skip_build=1
        done
    done
    python3 "$HERE/stack_harness.py" gather --out "$OUT" --task "$TASK" ${SERVO:+--visual-servo} \
        ${NOSTANCE:+--no-stance}
    exit $?
fi
if [ -n "${GOLEM_SIM_ODOM:-}" ]; then
    echo 'Unset GOLEM_SIM_ODOM: the stack runs on FAST-LIO odometry, never the sim'"'"'s ground truth.' >&2
    exit 2
fi

# The sim's knobs: odometry off, the experiment surface on (it follows common.sh's
# GOLEM_SIM_EXPERIMENT=0 on the docker command line, so it wins; blocks_sim.py refuses
# to start otherwise), the shell's camera and rate knobs.
SIM_ENV=(-e GOLEM_SIM_ODOM=0 -e GOLEM_SIM_EXPERIMENT=1 -e "BLOCKS_TASK=$TASK")
source "$HERE/../sim/common.sh"
# The video (GOLEM_TEST_VIDEO=1): set before sim_test_setup, which points the containers at the
# host's display; RViz is one of the two recorded windows, so the bringup starts it. The viewer
# and the recording cannot keep the sim at real time, so a video run paces the sim at a steady
# GOLEM_SIM_RATE (default 0.5) instead of letting it sag; the stack runs on sim time.
SIM_TEST_VIDEO=${GOLEM_TEST_VIDEO:-0}
if [ "$SIM_TEST_VIDEO" = 1 ]; then
    export GOLEM_SIM_RATE=${GOLEM_SIM_RATE:-0.5}
    [[ "$GOLEM_SIM_RATE" =~ ^0?\.[0-9]+$|^1(\.0*)?$ ]] ||
        { echo "[test_blocks_stack] a video run needs a GOLEM_SIM_RATE between 0 and 1, not '$GOLEM_SIM_RATE'" >&2; exit 2; }
fi
sim_test_shell_knobs GOLEM_CAMERAS GOLEM_CAMERA_SCALE GOLEM_SIM_RATE

RVIZ=false
[ "$SIM_TEST_VIDEO" != 1 ] || RVIZ=true

# The run's settings, compose overlay and build lock (suite 'blocks'), then tests/blocks
# mounted read-only into both containers, which common.sh's overlay does not mount.
sim_test_setup h12 blocks test_blocks_stack stack h12 198
cat > "$OUT/blocks_compose.yml" <<EOF
# tests/blocks in both containers (tests/blocks/test_blocks_stack.sh).
services:
  robocasa:
    volumes:
      - {type: bind, source: "$HERE", target: /home/code/tests/blocks, read_only: true}
  ros:
    volumes:
      - {type: bind, source: "$HERE", target: /home/code/tests/blocks, read_only: true}
EOF
COMPOSE+=(-f "$OUT/blocks_compose.yml")
sim_test_log_load
echo "[test_blocks_stack] h12 on DDS domain $ROS_DOMAIN_ID, output in $OUT"

# Build, then the sim, up before the bringup.
# The build: skipped by a later one-run bringup, which reuses the first one's workspace.
[ "${BLOCKS_SKIP_BUILD:-0}" = 1 ] || sim_test_build_ros
sim_test_video_start
sim_test_start_sim blocks_sim.py "${SIM_ENV[@]}"
echo "[test_blocks_stack] sim up ($TASK); starting the stack"

# Wall-time budget of the ros container: start-up plus each run's steps at most
# 3x their robot-time timeout (the harness's wall guard), or a day with --keep.
NSEQ=5
[ "$SEQUENCES" = all ] || NSEQ=$(tr ',' '\n' <<< "$SEQUENCES" | grep -c .)
BUDGET=$((1200 + RUNS * NSEQ * (4 * (3 * STEP_TIMEOUT + 60) + 120)))
[ "$KEEP" = 0 ] || BUDGET=86400
# --arm-stack: upper_ik is the H1-2 sim bringup (ALMI legs, golem_upper_ik arms); lmg is
# lmg_deploy's policy on all 27 joints (lmg_sim, its own confirm service), golem_skills
# started by this script for both
case "$ARM_STACK" in
    upper_ik) LAUNCH_ARGS="h12_sim.launch.py use_rviz:=$RVIZ use_vision:=false" CONFIRM=/lowerbody/confirm_engage ;;
    lmg) LAUNCH_ARGS="lmg_sim.launch.py start_position_verified:=true use_rviz:=false use_skills:=false" CONFIRM=/marl_deploy_node/confirm_engage ;;
    *) echo "[test_blocks_stack] --arm-stack must be upper_ik or lmg" >&2; exit 2 ;;
esac
HARNESS_CMD=true
if [ "$HARNESS" = 1 ]; then
    HARNESS_CMD="python3 -u /home/code/tests/blocks/stack_harness.py run --out /out/blocks \
        --sequences $SEQUENCES --runs $RUNS --step-timeout $STEP_TIMEOUT --grasp-timeout $GRASP_TIMEOUT --arm-side-stance $ARM_SIDE --opening-backoff $OPENING --walk-retry $WALK_RETRY --yaw-cap $YAW_CAP ${FAR_AIM:+--far-row-place-aim $FAR_AIM} --base-row $BASE_ROW --side-step-max $SIDE_MAX --group $GROUP --task $TASK ${BAND:+--stance-band $BAND} $SERVO $NOSTANCE ${SEED:+--shuffle-seed $SEED}"
fi
if [ "$KEEP" = 1 ]; then
    echo "[test_blocks_stack] --keep: once the stack is up, call skills from: docker exec -it $ROS bash"
    echo "[test_blocks_stack]   (then: source /opt/ros/humble/setup.bash && source /home/code/core_ws/install/setup.bash)"
    echo "[test_blocks_stack] end the run with: touch $OUT/stop"
fi

# The stack, the engage, the stand-ins, golem_skills, then the harness; then everything
# stops, the sim first (it reads /out/stop) with the robot standing, then the bringup.
sim_test_run_ros "$BUDGET" "ros2 launch golem_bringup $LAUNCH_ARGS \
        > /out/launch.log 2>&1 &
    LAUNCH=\$!
    # The legs: confirm the policy and wait for the band's release.
    python3 -u /home/code/tests/blocks/stack_harness.py engage --out /out --confirm-service $CONFIRM 2>&1 | tee /out/engage.log
    [ \${PIPESTATUS[0]} = 0 ] || { touch /out/stop; kill -INT \$LAUNCH; wait \$LAUNCH; exit 1; }
    # torso_joint from /joint_states for the whole run (both arm stacks)
    python3 -u /home/code/tests/blocks/torso_log.py /out/torso.csv > /out/torso_log.log 2>&1 &
    TORSO=\$!
    # --bag: the arm goals' feedback (each arm's error from its target) and status, the measured
    # grasp frames, the joints, /lowstate (the IMU and every motor) and the sim's ground truth
    # (OUT/bag, rosbag2); the goals go by the
    # action's send_goal service, which rosbag2 on Humble cannot record
    BAG_PID=
    if [ $BAG = 1 ]; then
        ros2 bag record -o /out/bag --include-hidden-topics /grasp_frame_target/_action/feedback \
            /grasp_frame_target/_action/status /left_grasp_frame_pose /right_grasp_frame_pose \
            /sim/ground_truth /joint_states /lowstate > /out/bag.log 2>&1 &
        BAG_PID=\$!
    fi
    # The perception stand-ins, on ground truth, saving an overlay per answer in /out/standin.
    python3 -u /home/code/tests/blocks/standin_perception.py --ros-args -p overlay_dir:=/out/standin \
        > /out/standin.log 2>&1 &
    STANDIN=\$!
    # golem_skills as the bringup would start it, with the H1-2's Nav2 footprint.
    python3 - > /out/skills_params.yaml <<'PY'
import os, yaml
from ament_index_python.packages import get_package_share_directory
nav2 = os.path.join(get_package_share_directory('golem_slam'), 'config', 'h12', 'nav2.yaml')
fp = yaml.safe_load(open(nav2))['global_costmap']['global_costmap']['ros__parameters']['footprint']
print(yaml.safe_dump({'golem_skills': {'ros__parameters': {
    'use_sim_time': True, 'robot': 'h12', 'wait_for_services': False,
    'grasp_method': 'heuristic', 'record_runs': True, 'footprint': fp,
    'place_look_guard': $([ "$LOOK_GUARD" = on ] && echo True || echo False),
    **({'step_yaw_stop_lead': 0.0} if '$TURN_STOP' == 'on' else {})}}}))
PY
    ros2 run golem_skills skills --ros-args -r __node:=golem_skills --params-file /out/skills_params.yaml \
        > /out/skills.log 2>&1 &
    SKILLS=\$!
    $HARNESS_CMD
    rc=\$?
    if [ $KEEP = 1 ]; then
        echo '[test_blocks_stack] stack up; waiting for /out/stop'
        while [ ! -e /out/stop ]; do sleep 2; done
    fi
    touch /out/stop
    sleep 5
    kill -INT \$SKILLS \$STANDIN \$TORSO \$BAG_PID 2>/dev/null
    kill -INT \$LAUNCH
    wait \$LAUNCH
    exit \$rc"

# Stop the video and the sim, print the sim's real-time factors, then pass or fail on the
# harness's exit.
sim_test_video_stop
sim_test_stop_sim
# The video at robot speed: OUT/stack.mp4 sped up by 1/GOLEM_SIM_RATE into OUT/stack_2x.mp4
# (named for the default rate 0.5), once the sim is down, so the encode takes no CPU from it.
if [ "$SIM_TEST_VIDEO" = 1 ] && [ -s "$OUT/stack.mp4" ]; then
    ffmpeg -hide_banner -loglevel warning -nostdin -y -i "$OUT/stack.mp4" -an \
        -filter:v "setpts=${GOLEM_SIM_RATE}*PTS" -c:v libx264 -crf 23 -pix_fmt yuv420p "$OUT/stack_2x.mp4" \
        >> "$OUT/video.log" 2>&1 && echo "[test_blocks_stack] video at robot speed: $OUT/stack_2x.mp4"
fi
[ -f "$OUT/blocks/report.md" ] && cat "$OUT/blocks/report.md"
echo "[test_blocks_stack] sim real-time factor (sim.log, count of 30 s windows):"
grep -o 'real-time factor [0-9.]*' "$OUT/sim.log" | sort | uniq -c || echo "  none logged"
[ "$DRIVE_RC" = 0 ] && exit 0
exit 1
