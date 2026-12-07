"""Run the H1-2 RoboCasa sim in the Blocks task for test_blocks_stack.sh (the robocasa container).

    python3 blocks_sim.py sim --out /out -- [--headless] [--layout N --style N --seed N]

tests/sim/common.sh's sim_test_start_sim starts this role with the kitchen's arguments;
the Blocks task takes neither --layout nor --style, so they are dropped and the rest
(--headless, --seed) are passed to golem_sim.py --h12 --task $BLOCKS_TASK (default Blocks;
golem_robocasa/blocks_env.py's TASKS name the table heights). The sim must run
with GOLEM_SIM_EXPERIMENT=1 (the opt-in ground-truth surface the test-side stand-in
perception and harness read) and GOLEM_SIM_ODOM=0; anything else exits 2 before the sim
starts. The sim stops (as on Ctrl-C) once <out>/stop appears. A run without --headless (a
video run) opens the viewer on VIDEO_VIEW_CAM's three-quarter view of the robot and table.
"""
import argparse
import os
import runpy
import signal
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SIM = os.path.join(os.path.dirname(os.path.dirname(HERE)), "golem_robocasa")
DROPPED = ("--layout", "--style")  # kitchen-only arguments, each with one value

# The MuJoCo viewer's opening camera for a video run (no --headless: tests/sim/common.sh
# opens the viewer only for GOLEM_TEST_VIDEO=1), set as sim_common's VIEW_CAM_* before
# golem_sim.py runs. viewer_sync frames the free camera once, when the viewer opens: lookat
# = the robot's root body (pelvis) + VIEW_CAM_LOOKAT_DZ, azimuth = the robot's yaw +
# VIEW_CAM_AZIMUTH (MuJoCo's azimuth is the direction the camera looks, from +x toward +y),
# so the view does not follow the robot afterwards. A three-quarter view from the robot's
# front-left, a little above head height: looking along azimuth 225 deg (toward -x, -y)
# from 1.8 m at -25 deg, the camera stands about 1.15 m ahead of and 1.15 m left of the
# pelvis and 0.6 m above the table top (world about (1.0, 1.2, 1.5) for a pelvis at
# x = -0.15), inside the room (walls at x = 3.2 and y = 2.4: blocks_env ROOM_*). From there
# the robot's front, both arms and all six blocks (0.4-0.55 m ahead of the pelvis) are in
# frame, and the right-column towers (world y = -0.20) are seen past the robot's front,
# not behind its right arm. Assumed, not yet checked by eye.
VIDEO_VIEW_CAM = {
    "VIEW_CAM_DISTANCE": 1.8,    # m from the lookat point
    "VIEW_CAM_AZIMUTH": 225.0,   # deg, added to the robot's yaw: looking back-right from front-left
    "VIEW_CAM_ELEVATION": -25.0,  # deg, looking down
    "VIEW_CAM_LOOKAT_DZ": -0.15,  # m below the pelvis: about the table top and the blocks
}


def sim_args(args, task="Blocks"):
    """Return golem_sim.py's arguments: --h12 --task `task` and `args` less the kitchen-only ones."""
    out, skip = ["--h12", "--task", task], False
    for a in args:
        if skip:
            skip = False
        elif a in DROPPED:
            skip = True
        else:
            out.append(a)
    return out


def watch_stop(path):
    """Send this process SIGINT once `path` exists (checked every 0.5 s of wall time)."""
    while not os.path.exists(path):
        time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGINT)


def main():
    """Check the knobs, then run golem_sim.py as __main__ until stopped."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("role", choices=["sim"])
    parser.add_argument("--out", required=True)
    a, rest = parser.parse_known_args()
    if os.environ.get("GOLEM_SIM_EXPERIMENT", "") != "1":
        print("[blocks_sim] GOLEM_SIM_EXPERIMENT must be 1 for this suite", flush=True)
        sys.exit(2)
    if os.environ.get("GOLEM_SIM_ODOM", "0") not in ("", "0"):
        print("[blocks_sim] GOLEM_SIM_ODOM must be 0: the stack runs on FAST-LIO", flush=True)
        sys.exit(2)
    rest = [r for r in rest if r != "--"]
    threading.Thread(target=watch_stop, args=(os.path.join(a.out, "stop"),), daemon=True).start()
    sys.path.insert(0, SIM)
    if "--headless" not in rest:
        # A video run: the viewer opens, framed on the table (golem_sim.py imports this module).
        import sim_common
        for name, value in VIDEO_VIEW_CAM.items():
            setattr(sim_common, name, value)
    script = os.path.join(SIM, "golem_sim.py")
    sys.argv = [script] + sim_args(rest, os.environ.get("BLOCKS_TASK", "").strip() or "Blocks")
    print(f"[blocks_sim] {' '.join(sys.argv)}", flush=True)
    try:
        runpy.run_path(script, run_name="__main__")
    except KeyboardInterrupt:
        print("[blocks_sim] sim stopped", flush=True)


if __name__ == "__main__":
    main()
