#!/bin/bash
# Closed-loop test of either robot's whole stack in the RoboCasa sim, run from
# the host: the robot stands unsupported, Nav2 walks it to a goal 1.5 m ahead
# while /grasp_frame_target moves its arms, and SLAM stays healthy throughout.
#
#   tests/sim/test_sim_stack.sh --h12
#   tests/sim/test_sim_stack.sh --g1
#   GOLEM_TEST_VIDEO=1 tests/sim/test_sim_stack.sh --h12    # and OUT/stack.mp4
#
# Builds core_ws and starts the robot's sim (golem_sim.py --h12 or --g1)
# headless, with its sensors on, in the layout 9 / style 9 / seed 42 kitchen,
# the spawn backed 2.0 m into open floor. In its network namespace a ros
# container then runs the robot's sim bringup with navigation
# ('ros2 launch golem_bringup h12_sim.launch.py agent:=none'
# or 'g1_sim.launch.py use_rviz:=false') and the test's steps
# (test_sim_stack.py drive): wait for the elastic band's release and Nav2, send
# one NavigateToPose goal, move the arms out and back 'home' while the
# robot walks, record. Then it stops the sim first (OUT/stop), with the robot
# standing, and the bringup once the sim has saved its recording: stopping the
# bringup first would stop rt/lowcmd, and the sim, with every motor off after
# GOLEM_CMD_TIMEOUT, would drop the robot while it still runs. Finally it
# checks the run against the sim's recording (test_sim_stack.py report; see it
# for what is checked). Exits 0 only if every check passes. The cameras render
# on the GPU (EGL).
#
# The containers have no network of their own (tests/sim/common.sh), so no DDS
# leaves the host, and nothing talks to the robot. ROS_DOMAIN_ID must not be 0.
#
# Env:
#   GOLEM_SIM_ODOM must be unset: the test runs on FAST-LIO's odometry, never the
#               sim's ground truth.
#   CORE_WS     a core_ws to build in place and use (default the repo's, built
#               into container_cache/sim_tests; see tests/sim/common.sh)
#   OUT         output directory, new or empty (default
#               tests/results/sim-stack-<robot>-<time>-<pid>)
#   SIM_IMAGE   default golem_sim_robocasa:latest
#   ROS_IMAGE   default golem_ros:latest
#   ROS_DOMAIN_ID   default 199
#   GOLEM_TEST_RECORD_EVERY  physics steps per recorded sample (default 10, 50 Hz)
#   GOLEM_CAMERAS, GOLEM_CAMERA_SCALE, and for the G1 GOLEM_LIDAR_POINTS,
#   GOLEM_LIDAR_HZ, GOLEM_CAMERA_HZ   passed to the sim as the shell has them,
#               docker/.env's never
#   GOLEM_TEST_VIDEO 1: run with the sim's MuJoCo viewer and the bringup's RViz open on the
#               host's X display and record them side by side into OUT/stack.mp4 (needs
#               DISPLAY, xauth, xwininfo and ffmpeg with x11grab on the host; tests/sim/common.sh);
#               the windows add rendering load beside the run; default 0. A video that fails
#               is reported and does not fail the test
#   GOLEM_SIM_RATE   passed to the sim as the shell has it, docker/.env's never: the target
#               real-time factor (unset is 1, real time; or 2, max, ...); the checks are gates only at 1,
#               and the summary records the rate the sim logged
#
# Exit: 0 when every check passes; 1 when a check, the test's steps or a container fails;
#   2 for bad arguments, a set GOLEM_SIM_ODOM, a bad domain or a non-empty OUT; 3 when the
#   core_ws build fails.
set -eo pipefail

# The robot, and the refusal of the sim's ground-truth odometry.

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
case "${1:-}" in
    --h12) ROBOT=h12 ;;
    --g1) ROBOT=g1 ;;
    *) echo "usage: $0 --h12|--g1" >&2; exit 2 ;;
esac
if [ $# -ne 1 ]; then
    echo "usage: $0 --h12|--g1" >&2
    exit 2
fi
if [ -n "${GOLEM_SIM_ODOM:-}" ]; then
    echo 'Unset GOLEM_SIM_ODOM: the test runs on FAST-LIO odometry, never the sim'"'"'s ground truth.' >&2
    exit 2
fi

# The sim's knobs: odometry off, the spawn backed into open floor, the shell's sensor knobs.
SIM_ENV=(-e GOLEM_SIM_ODOM=0 -e GOLEM_SPAWN_BACKOFF=2.0)
source "$HERE/common.sh"
if [ -n "${GOLEM_TEST_RECORD_EVERY:-}" ]; then
    SIM_ENV+=(-e "GOLEM_TEST_RECORD_EVERY=$GOLEM_TEST_RECORD_EVERY")
fi
if [ "$ROBOT" = g1 ]; then
    # The lidar stays on: navigation needs it.
    SIM_ENV+=(-e GOLEM_LIDAR=)
    sim_test_shell_knobs GOLEM_LIDAR_POINTS GOLEM_LIDAR_HZ GOLEM_CAMERAS GOLEM_CAMERA_HZ GOLEM_CAMERA_SCALE \
        GOLEM_SIM_RATE
    BRINGUP="g1_sim.launch.py use_rviz:=false"
else
    sim_test_shell_knobs GOLEM_CAMERAS GOLEM_CAMERA_SCALE GOLEM_SIM_RATE
    BRINGUP="h12_sim.launch.py agent:=none"
fi

# RViz only for the video: the G1's bringup starts it, the H1-2's desktop launch does.
SIM_TEST_VIDEO=${GOLEM_TEST_VIDEO:-0}
RVIZ=:
if [ "$SIM_TEST_VIDEO" = 1 ]; then
    if [ "$ROBOT" = g1 ]; then
        BRINGUP=${BRINGUP/use_rviz:=false/use_rviz:=true}
    else
        RVIZ="ros2 launch golem_bringup h12_desktop.launch.py use_model_servers:=false use_skills:=false"
    fi
fi

# Containers, build, then the sim, up before the bringup.
sim_test_setup "$ROBOT" sim test_sim_stack "stack-$ROBOT" stack 199
sim_test_log_load

echo "[test_sim_stack] $ROBOT on DDS domain $ROS_DOMAIN_ID, output in $OUT"
sim_test_build_ros
sim_test_video_start
sim_test_start_sim test_sim_stack.py "${SIM_ENV[@]}"
grep "\[test_sim_stack\]" "$OUT/sim.log" || true
echo "[test_sim_stack] sim up; starting $BRINGUP"

# The bringup in the background and the test's steps beside it, at most 900 s.

sim_test_run_ros 900 "ros2 launch golem_bringup $BRINGUP > /out/launch.log 2>&1 &
    LAUNCH=\$!
    $RVIZ > /out/rviz.log 2>&1 &
    RVIZ=\$!
    python3 -u /home/code/tests/sim/test_sim_stack.py drive --out /out
    rc=\$?
    # The sim first, with the robot standing: it looks for /out/stop every 500
    # physics steps, then saves sim.npz and, last, contacts.json; then the bringup.
    touch /out/stop
    for _ in \$(seq 1 60); do [ -e /out/contacts.json ] && break; sleep 1; done
    kill -INT \$RVIZ 2>/dev/null
    kill -INT \$LAUNCH
    wait \$LAUNCH
    exit \$rc"

# Stop the video, the sim, then check the run against its recording.
sim_test_video_stop
sim_test_stop_sim
sim_test_report test_sim_stack.py
