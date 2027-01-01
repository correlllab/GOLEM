"""Test the G1's frontier exploration in the sim, closed loop: the roles that run in the containers.

golem_skills' frontier explorer walks the G1 through Nav2 from the spawn until it reports the
RoboCasa kitchen explored, or its time runs out. test_sim_explore.sh runs the roles and has the
usage. Built on test_sim_nav.py.

  sim     test_sim_nav.py's sim role as it is: golem_sim.py --g1, recording the robot's
          state (<out>/sim.npz) and any robot-environment contact (<out>/contacts.json),
          and at the spawn the kitchen's occupancy from the sim's own geometry
          (<out>/scene.npz), among it the floor the robot can reach: the cells of a 5 cm
          grid, 10 x 10 m around the spawn, connected to the spawn through cells at
          least PATH_CLEARANCE (0.35 m) from anything the robot can touch. The nav
          test's goal (<out>/goal.json) is not used.
  drive   in the ros container, beside 'ros2 launch golem_bringup g1_sim.launch.py
          use_nav:=true use_skills:=true': waits until the walking node walks, the
          sim's elastic band is released, Nav2 is active and /skill/frontier_explore is
          served, stands STAND_S, confirms a workspace polygon round the robot as the
          operator does (the explorer refuses to walk without one), sends one SkillFrontierExplore goal (timeout
          EXPLORE_TIMEOUT_S, the explorer's defaults otherwise) and waits for its result;
          records as the nav test's drive does (<out>/drive.npz, map.npz) and the
          explorer's feedback and result (<out>/events.json).
  report  anywhere with numpy and scipy: checks the run, prints the numbers and writes
          <out>/report.json; exit 1 on a failure.

Pass if: over the whole recording the pelvis stays above MIN_PELVIS_Z and tilts at
most MAX_TILT_DEG, and the sim's fall logger logs no fall (never fell); no robot geom
penetrates anything but the floor (touches nothing); golem_safety latches no estop
before the drive's end; every /cmd_vel is inside the speed caps and the velocity
smoother is its only publisher; at least MIN_COVERAGE of the reachable floor
(scene.npz) is free in the final /map (placed in the world through map -> pelvis
against the sim's pelvis, as the nav test does); and every occupied cell of the final
/map is within MAP_TOL of something the sim has in the scan's band (no phantom cells).
The stack has to come up (the walking node's policy started and the band released
before the goal), and the sim has to publish no /odom.
When the explorer reports the map explored, its result's goals_reached has to be
above 0 and match its log: the goals Nav2 reached plus those
seen on the way (frontier_explore counts both). Otherwise its outcome (done or out of
time), its goals and their failures are reported, not checked, and so are the nav
test's other checks (the scan path, the scan's phantoms, the localisation), whose
limits are for one goal 2-8 m from the spawn.

The explorer's time and every check of the motion are in sim time; the waits for the
stack are on wall time with limits.
"""
import argparse
import json
import math
import os
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_sim_nav as nav  # noqa: E402  (the sim role, the drive's recorder, the report's checks)

# s of sim time: the explorer's budget, its goal's timeout. It is four times the longest of 15
# explorations that finished (20.7-29.8 s), the timing the budget is set from; the failing runs
# of README.md's open issue never finish and end at this budget.
EXPLORE_TIMEOUT_S = 120
RESULT_GRACE_S = 30.0  # s of sim time past it to wait for the result (a Nav2 goal is canceled at the end)
STAND_S = nav.STAND_S  # s of sim time standing before the goal, Nav2 up
SETTLE_S = nav.SETTLE_S  # s of sim time after the result
# Pass limit: the share of the reachable floor free in the final /map. A finished exploration
# ends at 100 % (6166 cells, 15.4 m^2); leaving the corridor behind the counter peninsula (11 %
# of the floor) unseen gives about 89 %. This fails a skipped corridor and leaves room for a few
# unseen cells.
MIN_COVERAGE = 0.95
MAP_OCCUPIED = nav.MAP_OCCUPIED
# The explorer's log lines (golem_skills/skills/frontier_explore.py).
GOAL_SENT = re.compile(r"\[(?:frontier_explore|golem_skills)\]: goal (\d+): \(([-\d.]+), ([-\d.]+)\) yaw ([-\d.]+) deg, "
                       r"(\d+) frontier cells, ([\d.]+) m from the robot")
GOAL_END = re.compile(r"\[(?:frontier_explore|golem_skills)\]: goal (\d+): (reached|failed|seen on the way)(?: \(([^)]*)\))? "
                      r"after ([\d.]+) s")


def save_grid(path, msg):
    """Save a nav_msgs/OccupancyGrid in the layout of the nav test's map.npz."""
    o = msg.info.origin
    q = o.orientation
    np.savez(path, data=np.array(msg.data, np.int8).reshape(msg.info.height, msg.info.width),
             res=msg.info.resolution, frame_id=msg.header.frame_id,
             origin=[o.position.x, o.position.y, nav._yaw_xyzw(q.x, q.y, q.z, q.w)],
             stamp=msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)


class Driver(nav.Driver):
    """Drive the explore test: the nav test's recordings, one exploration and its feedback."""

    def __init__(self, out):
        """Record as the nav test's drive does, plus the global costmap."""
        super().__init__(out)
        from nav_msgs.msg import OccupancyGrid
        from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
        self.explore_feedback = []  # sim t, phase, frontiers_remaining, at each change
        # The global costmap, which the explorer walks on.
        self.costmap = None
        self.node.create_subscription(OccupancyGrid, "/global_costmap/costmap",
                                      lambda msg: setattr(self, "costmap", msg), QoSProfile(
                                          depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                          durability=DurabilityPolicy.TRANSIENT_LOCAL))

    def wait_explorer(self, timeout=60.0):
        """Wait for /skill/frontier_explore to be served; return whether it was within `timeout` s."""
        from custom_ros_messages.action import SkillFrontierExplore
        from rclpy.action import ActionClient
        self.explorer = ActionClient(self.node, SkillFrontierExplore, "/skill/frontier_explore")
        end = time.time() + timeout
        while time.time() < end:
            if self.explorer.server_is_ready():
                self.mark("explorer_up")
                return True
            for _ in range(20):
                self.spin()
        self.mark("explorer_timeout")
        return False

    def _on_explore_feedback(self, msg):
        """Record the explorer's feedback when its phase or frontier count changes."""
        f = msg.feedback
        row = [self.clock, f.phase, f.frontiers_remaining]
        if not self.explore_feedback or self.explore_feedback[-1][1:] != row[1:]:
            self.explore_feedback.append(row)

    def explore(self):
        """Run one exploration to its result; return True if it ended with a result.

        After EXPLORE_TIMEOUT_S + RESULT_GRACE_S of sim time, or on a scan-path stall, the goal
        is canceled.
        """
        from action_msgs.msg import GoalStatus
        from custom_ros_messages.action import SkillFrontierExplore
        goal = SkillFrontierExplore.Goal()
        goal.timeout.sec = EXPLORE_TIMEOUT_S
        self.mark("explore_sent", timeout_s=EXPLORE_TIMEOUT_S, map_pelvis=nav._tf_parts(self.lookup("map", "pelvis")),
                  map_odom=nav._tf_parts(self.lookup("map", "odom")))
        handle = self.wait_future(self.explorer.send_goal_async(
            goal, feedback_callback=self._on_explore_feedback), 10.0)
        if handle is None or not handle.accepted:
            self.mark("explore_result", accepted=False, status=None, success=False)
            return False
        result = handle.get_result_async()
        start = self.clock
        give_up = time.time() + 4 * (EXPLORE_TIMEOUT_S + RESULT_GRACE_S)
        while not result.done():
            if (self.clock - start > EXPLORE_TIMEOUT_S + RESULT_GRACE_S or time.time() > give_up
                    or self._stall_dumped):
                self.mark("explore_timeout" if not self._stall_dumped else "explore_abandoned_on_stall",
                          sim_seconds=self.clock - start)
                self.wait_future(handle.cancel_goal_async(), 10.0)
                self.wait_future(result, 10.0)
                break
            self.spin()
        response = result.result() if result.done() else None
        r = response.result if response is not None else None
        # The /map and the costmap the explorer last saw.
        for name, msg in (("map_done.npz", self.map), ("costmap_done.npz", self.costmap)):
            if msg is not None:
                save_grid(os.path.join(self.out, name), msg)
        self.mark("explore_result", accepted=True, status=response.status if response else None,
                  success=bool(r and r.success), message=r.message if r else None,
                  goals_reached=r.goals_reached if r else None, sim_seconds=self.clock - start,
                  feedback=self.explore_feedback, map_pelvis=nav._tf_parts(self.lookup("map", "pelvis")))
        return response is not None and response.status in (GoalStatus.STATUS_SUCCEEDED,
                                                             GoalStatus.STATUS_ABORTED)


def run_drive(out):
    """Run the drive role; return 0 when the exploration ended with a result."""
    d = Driver(out)
    ok = False
    try:
        d.mark("drive_start")
        if d.wait_walking() and d.wait_band_released() and d.wait_nav() and d.wait_explorer():
            d.spin_for(STAND_S)
            ok = d.confirm_workspace() and d.explore()
            d.spin_for(SETTLE_S)
        return 0 if ok else 1
    finally:
        try:
            d.finish()  # what was recorded, whatever happened
        finally:
            d.close()


def explorer_goals(launch_log):
    """Return the explorer's goals from launch.log.

    Each is {n, x, y (map frame, m), yaw_deg, cells, distance, outcome, why, seconds}.
    """
    goals = {}
    try:
        with open(launch_log, errors="replace") as f:
            for line in f:
                m = GOAL_SENT.search(line)
                if m:
                    n = int(m.group(1))
                    goals[n] = {"n": n, "x": float(m.group(2)), "y": float(m.group(3)),
                                "yaw_deg": float(m.group(4)), "cells": int(m.group(5)),
                                "distance": float(m.group(6)), "outcome": None}
                m = GOAL_END.search(line)
                if m and int(m.group(1)) in goals:
                    goals[int(m.group(1))].update(outcome=m.group(2), why=m.group(3),
                                                  seconds=float(m.group(4)))
    except OSError:
        pass
    return [goals[n] for n in sorted(goals)]


class Report(nav.Report):
    """Check an explore run: the nav test's whole-run checks plus the exploration's own."""

    def record_only(self, method, *args):
        """Run one of the nav test's checks for its numbers, keeping its verdict as a note, not a check.

        The note goes into report.json's "notes" and is printed.
        """
        def note(name, ok, text):
            """Record and print a check's verdict as a note."""
            self.notes.append({"check": name, "within_nav_limit": bool(ok), "detail": text})
            print(f"NOTE {name} ({'within' if ok else 'outside'} the nav test's limit): {text}")
        self.check = note
        try:
            method(*args)
        finally:
            del self.check

    def nav_test(self):
        """Check the exploration, in place of the nav test's goal."""
        self.notes = []
        s, ev, g = self.s, self.events, self.goal
        self.numbers["spawn"] = {"pelvis": g["spawn"], "yaw_deg": math.degrees(g["spawn_yaw"]),
                                 "clearance": g["spawn_clearance"]}
        print(f"     spawn ({g['spawn'][0]:.3f}, {g['spawn'][1]:.3f}), yaw {math.degrees(g['spawn_yaw']):.1f} deg, "
              f"{g['spawn_clearance']:.2f} m of room")
        odom_pubs = self.info.get("odom_publishers")
        self.check("no sim /odom", odom_pubs == [],
                   f"/odom publishers {odom_pubs} (expected none: FAST_LIO is the odometry)")
        release = self.release()
        if release is None:
            self.check("stack up", False, "the sim's elastic band was never released: see sim.log and launch.log")
            return
        r = release[0]
        for name in ("walking", "band_released", "nav_active", "explorer_up", "workspace_ready", "explore_sent"):
            if name not in ev:
                self.check("stack up", False, f"no '{name}' mark: see drive.log and launch.log")
                return
        first = ev["drive_start"]["wall"]
        self.check("stack up", True,
                   f"band released at sim t {release[1]:.2f} s; the drive saw the walking node walk at sim t "
                   f"{ev['walking']['sim']:.1f} s, Nav2 active at {ev['nav_active']['sim']:.1f} s and the explorer "
                   f"at {ev['explorer_up']['sim']:.1f} s ({ev['explorer_up']['wall'] - first:.0f} s wall after it "
                   f"started)")
        self.explorer_outcome()
        sent = ev["explore_sent"]
        last = max(ev.values(), key=lambda e: e["wall"])["name"]
        i_end = self.at("explore_result") if "explore_result" in ev else self.at(last)
        a = self.at("explore_sent")
        self.phases([("under the band", 0, r), ("standing, walking node", r, a), ("exploring", a, i_end + 1),
                     ("after the result", i_end + 1, len(s["t"]))])
        self.cmd_vel()
        world_map = self.world_from(sent["map_pelvis"])
        self.map_check(world_map)
        self.coverage(world_map)
        t0, t1 = sent["sim"], s["t"][i_end]
        self.record_only(self.scan_path, t0, t1)
        self.record_only(self.scan_phantoms)
        self.record_only(self.drift, t0, t1)

    def explorer_outcome(self):
        """Record what the explorer did (its result, its goals from launch.log, the time); check goals_reached when done."""
        ev, s = self.events, self.s
        result = ev.get("explore_result", {})
        goals = explorer_goals(os.path.join(self.out, "launch.log"))
        failed = [g for g in goals if g["outcome"] == "failed"]
        seen = [g for g in goals if g["outcome"] == "seen on the way"]
        by_nav2 = [g for g in goals if g["outcome"] == "reached"]
        wall = result["wall"] - ev["explore_sent"]["wall"] if result else math.nan
        sim_s = result.get("sim_seconds", math.nan)
        if "explore_result" in ev and "explore_sent" in ev:
            a, b = self.at("explore_sent"), self.at("explore_result")
            if b > a:
                self.numbers["real_time_factor_exploring"] = float((s["t"][b] - s["t"][a]) /
                                                                   (s["wall"][b] - s["wall"][a]))
        status = result.get("status")
        outcome = {4: "done", 6: "aborted", 5: "canceled"}.get(status, f"no result (status {status})")
        self.numbers["explorer"] = {"outcome": outcome, "status": status, "message": result.get("message"),
                                    "goals_reached": result.get("goals_reached"), "goals": goals,
                                    "goals_sent": len(goals), "goals_failed": len(failed),
                                    "goals_reached_by_nav2": len(by_nav2),
                                    "goals_seen_on_the_way": len(seen), "sim_s": sim_s,
                                    "wall_s": wall, "feedback": result.get("feedback")}
        print(f"     explorer: {outcome} ({result.get('message')!r}) after {sim_s:.1f} s of sim time ({wall:.1f} s "
              f"wall; real-time factor {self.numbers.get('real_time_factor_exploring', math.nan):.2f}), "
              f"{len(goals)} goals sent, {result.get('goals_reached')} reached ({len(by_nav2)} by Nav2, {len(seen)} "
              f"seen on the way), {len(failed)} failed")
        for g in goals:
            print(f"       goal {g['n']}: ({g['x']:.2f}, {g['y']:.2f}) in map, {g['cells']} frontier cells, "
                  f"{g['distance']:.2f} m away: {g['outcome']}"
                  + (f" ({g['why']})" if g.get("why") else "")
                  + (f" after {g['seconds']:.1f} s" if g.get("seconds") is not None else ""))
        # A finished exploration reached its goals: by Nav2, or seen on the way.
        reached = result.get("goals_reached")
        if outcome == "done":
            self.check("goals reached", reached is not None and reached > 0 and reached == len(by_nav2) + len(seen),
                       f"the result's goals_reached {reached} (must be > 0); launch.log: {len(by_nav2)} reached by "
                       f"Nav2 + {len(seen)} seen on the way = {len(by_nav2) + len(seen)}, of {len(goals)} sent")
        else:
            print(f"     goals reached: not checked, the explorer did not finish ({outcome})")

    def coverage(self, world_map):
        """Check the share of the reachable floor (scene.npz) that the final /map has free."""
        path = os.path.join(self.out, "map.npz")
        if not os.path.exists(path):
            self.check("coverage", False, "no /map")
            return
        m = np.load(path)
        scene = np.load(os.path.join(self.out, "scene.npz"))
        reachable, origin, gres = scene["reachable"], scene["origin"], float(scene["res"])
        rows, cols = np.nonzero(reachable)
        world = np.stack([origin[0] + (cols + 0.5) * gres, origin[1] + (rows + 0.5) * gres, np.ones(len(rows))])
        local = np.linalg.inv(world_map @ nav.se2(*m["origin"])) @ world
        res, data = float(m["res"]), m["data"]
        ix, iy = np.floor(local[0] / res).astype(int), np.floor(local[1] / res).astype(int)
        inside = (ix >= 0) & (iy >= 0) & (ix < data.shape[1]) & (iy < data.shape[0])
        value = np.full(len(rows), -1)
        value[inside] = data[iy[inside], ix[inside]]
        free = (value >= 0) & (value < MAP_OCCUPIED)
        share = float(free.mean()) if len(rows) else 0.0
        # The grid must hold all of the reachable floor, or the share is of a part of it.
        edge = int(reachable[[0, -1], :].sum() + reachable[:, [0, -1]].sum())
        unknown = ~free & (value < 0)
        self.numbers["coverage"] = {"reachable_cells": int(len(rows)), "reachable_m2": len(rows) * gres * gres,
                                    "free": int(free.sum()), "share": share, "unknown": int(unknown.sum()),
                                    "occupied": int((value >= MAP_OCCUPIED).sum()), "reachable_on_grid_edge": edge}
        self.check("coverage", share >= MIN_COVERAGE and edge == 0,
                   f"{free.sum()} of the {len(rows)} cells of reachable floor ({len(rows) * gres * gres:.1f} m^2) are "
                   f"free in the final /map: {share:.1%} (limit {MIN_COVERAGE:.0%}); {unknown.sum()} unknown, "
                   f"{(value >= MAP_OCCUPIED).sum()} occupied" + (f"; {edge} reachable cells on the edge of the sim's "
                                                                  "grid: it does not hold all of the floor" if edge
                                                                  else ""))

    def run(self, out):
        """Run the nav report, then add the notes to report.json; return its exit status."""
        code = super().run(out)
        with open(os.path.join(out, "report.json")) as f:
            report = json.load(f)
        report["notes"] = getattr(self, "notes", [])
        with open(os.path.join(out, "report.json"), "w") as f:
            json.dump(report, f, indent=1)
        return code


def main():
    """Run the role the command line names; return its exit status."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("role", choices=("sim", "drive", "report"))
    parser.add_argument("--out", required=True, help="the shared output directory")
    parser.epilog = "sim: the G1 sim's arguments (golem_sim.py --g1) follow a --"
    argv = sys.argv[1:]
    sim_args = argv[argv.index("--") + 1:] if "--" in argv else []
    args = parser.parse_args(argv[:len(argv) - len(sim_args) - ("--" in argv)])
    if args.role == "sim":
        nav.run_sim(args.out, sim_args)
        return 0
    if args.role == "drive":
        return run_drive(args.out)
    return Report(args.out).run(args.out)


if __name__ == "__main__":
    sys.exit(main())
