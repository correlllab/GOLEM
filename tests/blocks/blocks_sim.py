"""Run the H1-2 RoboCasa sim in the Blocks task for test_blocks_stack.sh (the robocasa container).

    python3 blocks_sim.py sim --out /out -- [--headless] [--layout N --style N --seed N]

tests/sim/common.sh's sim_test_start_sim starts this role with the kitchen's arguments;
the Blocks task takes neither --layout nor --style, so they are dropped and the rest
(--headless, --seed) are passed to golem_sim.py --h12 --task $BLOCKS_TASK (default Blocks;
golem_robocasa/blocks_env.py's TASKS name the table heights). The sim must run
with GOLEM_SIM_EXPERIMENT=1 (the opt-in ground-truth surface the test-side stand-in
perception and harness read) and GOLEM_SIM_ODOM=0; anything else exits 2 before the sim
starts. The sim stops (as on Ctrl-C) once <out>/stop appears.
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
    script = os.path.join(SIM, "golem_sim.py")
    sys.argv = [script] + sim_args(rest, os.environ.get("BLOCKS_TASK", "").strip() or "Blocks")
    print(f"[blocks_sim] {' '.join(sys.argv)}", flush=True)
    try:
        runpy.run_path(script, run_name="__main__")
    except KeyboardInterrupt:
        print("[blocks_sim] sim stopped", flush=True)


if __name__ == "__main__":
    main()
