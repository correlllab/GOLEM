"""Check that a skill walks back to an object the robot saw earlier and no longer sees (ros container).

    python3 memory_pick.py --out /out/blocks [--object "yellow block"] [--grasp]

test_blocks_stack.sh --memory-pick runs it instead of stack_harness.py, with embedding_server
and golem_object_memory running beside the stack. Perception is standin_perception.py's, so a
detection means the object is in the head image; the retrieval is the real one (SigLIP over
the sim's head-camera frames). The steps:

  seen     the robot stands before the table until the memory has captured it there;
  bounds   the operator's part: a polygon around the floor is clicked and confirmed, without
           which golem_skills does not walk to search;
  leave    Nav2 walks it into the open floor, facing away, and the skills' own short-term
           memory is reset, so only golem_object_memory knows where the object was;
  scores   the object's and an absent object's retrieval scores are recorded, with the pose
           and rank of each frame, to choose golem_skills' memory_min_score;
  control  with memory_navigate off a grasp must fail and leave the base where it is;
  navigate /skill/navigate must end with the object inside the head image, by ground truth;
  grasp    with --grasp, from the open floor again, /skill/grasp with memory_navigate on must
           walk back; whether it then lifts the object is recorded beside it.

Writes OUT/memory_pick.json. Exit 0 when control and navigate (and the grasp's walk) pass.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import projection as P  # noqa: E402
import stack_harness as SH  # noqa: E402

# m, m, rad in the map frame relative to the first pose: back into the open floor, facing away
AWAY = (-1.2, 0.0, math.pi)
# s of sim time the robot stands before the table: several capture intervals of the memory
SEEN_S = 12.0
# m, relative to the first pose as AWAY: the workspace's corners. The planner keeps the robot's
# centre 1.13 m inside, so the front ones lie past the table's near edge.
WORKSPACE = ((1.9, 2.5), (-3.5, 2.5), (-3.5, -2.5), (1.9, -2.5))
# m the base may sway while a skill that must not walk runs
STAY_M = 0.25


def compose(pose, d):
    """Return the planar pose reached by moving d (dx, dy, dyaw) in `pose`'s frame."""
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    return x + c * d[0] - s * d[1], y + s * d[0] + c * d[1], math.remainder(yaw + d[2], 2 * math.pi)


class Scenario:
    """Drive the scenario's steps on a Harness and keep their record."""

    def __init__(self, out, obj):
        """Create the clients the harness has not."""
        from nav2_msgs.action import NavigateToPose
        from rcl_interfaces.srv import SetParameters
        from rclpy.action import ActionClient
        from custom_ros_messages.action import SkillNavigate, SkillRetrieveMemory
        from geometry_msgs.msg import PointStamped
        from std_msgs.msg import String
        from std_srvs.srv import Trigger
        self.h = SH.Harness(out, 240, grasp_timeout=400)
        self.obj, self.body = obj, SH.target_body(obj)
        self.nav = ActionClient(self.h.node, NavigateToPose, "/navigate_to_pose")
        self.navigate = ActionClient(self.h.node, SkillNavigate, "/skill/navigate")
        self.retrieve = ActionClient(self.h.node, SkillRetrieveMemory, "/skill/retrieve_memory")
        self.params = self.h.node.create_client(SetParameters, "/golem_skills/set_parameters")
        self.clicks = self.h.node.create_publisher(PointStamped, "/clicked_point", 10)
        self.confirm = self.h.node.create_client(Trigger, "/workspace/confirm")
        self.workspace = None
        self.h.node.create_subscription(String, "/workspace/state", self.on_workspace, 1)
        self.rec = {"object": obj, "steps": {}}

    def on_workspace(self, msg):
        """Keep the workspace node's last state."""
        self.workspace = json.loads(msg.data)

    def bound(self, home):
        """Click WORKSPACE's corners around `home` (map), confirm them and wait until they are in force."""
        from geometry_msgs.msg import PointStamped
        h = self.h
        h.wait_until(lambda: self.clicks.get_subscription_count() > 0, 30.0)
        for dx, dy in WORKSPACE:
            msg = PointStamped()
            msg.header.frame_id = "map"
            msg.point.x, msg.point.y, _ = compose(home, (dx, dy, 0.0))
            self.clicks.publish(msg)
            h.wait_sim(0.5)
        r = h.call(self.confirm)
        ready = bool(r and r.success) and h.wait_until(lambda: bool(self.workspace and self.workspace["ready"]), 30.0)
        return self.note("bounds", ready, message=None if r is None else r.message, state=self.workspace)

    def goal(self, client, goal, sim_s):
        """Send a goal and wait for it: the result response, or None."""
        h = self.h
        if not client.wait_for_server(timeout_sec=30.0):
            return None
        sent = client.send_goal_async(goal)
        h.wait_until(sent.done, 10.0)
        handle = sent.result() if sent.done() else None
        if handle is None or not handle.accepted:
            return None
        result = handle.get_result_async()
        if not h.wait_until(result.done, sim_s):
            handle.cancel_goal_async()
            h.wait_sim(2.0)
            return None
        return result.result()

    def set_memory_navigate(self, on):
        """Set golem_skills' memory_navigate; return whether it took."""
        from rcl_interfaces.srv import SetParameters
        from rclpy.parameter import Parameter
        req = SetParameters.Request(parameters=[Parameter("memory_navigate", value=on).to_parameter_msg()])
        future = self.params.call_async(req)
        self.h.wait_until(future.done, 10.0)
        return future.done() and future.result().results[0].successful

    def map_pose(self):
        """Return the pelvis (x, y, yaw) in map, or None."""
        T = self.h.lookup("map", "pelvis")
        return None if T is None else (float(T[0, 3]), float(T[1, 3]), P.yaw(T))

    def in_view(self):
        """Return whether the object lies fully in the head image, by ground truth."""
        view = self.h.camera_view("head")
        return view is not None and self.body in view["sees"]

    def truth(self):
        """Return the ground-truth pelvis (x, y, yaw), world."""
        T = self.h.latest()[1]
        return float(T[0, 3]), float(T[1, 3]), P.yaw(T)

    def leave(self, home):
        """Walk to AWAY from `home` (map) and forget what the skills themselves saw; return a record."""
        from nav2_msgs.action import NavigateToPose
        x, y, yaw = compose(home, AWAY)
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = x, y
        g.pose.pose.orientation.z, g.pose.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        r = self.goal(self.nav, g, 120.0)
        self.h.wait_sim(3.0)
        reset = self.h.call(self.h.memory_cli)
        return {"nav_status": None if r is None else r.status, "pose": self.truth(),
                "in_view": self.in_view(), "memory_reset": bool(reset and reset.success)}

    def scores(self, query):
        """Return the ranked (score, pose, image) of every frame for `query`."""
        from custom_ros_messages.action import SkillRetrieveMemory
        r = self.goal(self.retrieve, SkillRetrieveMemory.Goal(query=query, top_k=200), 30.0)
        if r is None:
            return None
        return [{"score": s, "pose": [p.x, p.y, p.theta], "image": os.path.basename(i)}
                for s, p, i in zip(r.result.scores, r.result.robot_poses, r.result.image_paths)]

    def note(self, name, ok, **data):
        """Record and print one step."""
        self.rec["steps"][name] = {"ok": ok, "t": self.h.t, "standing": self.h.standing(), **data}
        shown = {k: v for k, v in data.items() if k != "frames"}
        print(f"[memory_pick] {name}: {'ok' if ok else 'FAIL'} {json.dumps(shown, default=str)}", flush=True)
        return ok

    def run(self, grasp):
        """Run the steps in order; return whether the checks passed."""
        from custom_ros_messages.action import SkillNavigate
        h = self.h
        if not h.wait_until(lambda: bool(h.gt) and h.standin_ready, SH.STANDIN_WAIT_S):
            return self.note("ready", False)
        h.wait_until(lambda: self.map_pose() is not None, 60.0)
        h.wait_sim(SEEN_S)
        home = self.map_pose()
        frames = self.scores(self.obj)
        if not self.note("seen", bool(frames) and self.in_view(), map_pose=home, truth=self.truth(),
                         stored=len(frames or [])):
            return False
        if not self.bound(home):
            return False
        away = self.leave(home)
        if not self.note("leave", away["nav_status"] == 4 and not away["in_view"], **away):
            return False
        h.wait_sim(6.0)
        for q in (self.obj, "a table with coloured blocks", "refrigerator"):
            f = self.scores(q)
            self.note(f"scores {q}", bool(f), best=(f or [None])[0], worst=(f or [None])[-1], frames=f)
        ok = self.set_memory_navigate(False)
        p0 = self.truth()
        done, why, _, _ = h.send({"skill": "grasp", "target_object": self.obj, "top_down": True})
        moved = math.dist(p0[:2], self.truth()[:2])
        passed = self.note("control", ok and not done and moved < STAY_M, message=why, moved_m=moved)
        goal = SkillNavigate.Goal(target_object=self.obj)
        goal.timeout.sec = 240
        r = self.goal(self.navigate, goal, 260.0)
        passed &= self.note("navigate", r is not None and r.result.success and self.in_view(),
                            message=None if r is None else r.result.message, truth=self.truth(),
                            home_truth=self.rec["steps"]["seen"]["truth"], in_view=self.in_view())
        if grasp and passed:
            away = self.leave(home)
            passed &= self.note("leave again", away["nav_status"] == 4 and not away["in_view"], **away)
            self.set_memory_navigate(True)
            p0, z0 = self.truth(), h.latest()[2][self.body][2, 3]
            done, why, _, _ = h.send({"skill": "grasp", "target_object": self.obj, "top_down": True})
            walked = math.dist(p0[:2], self.truth()[:2])
            seen = self.in_view()
            passed &= self.note("walk back", walked > 0.5 and (done or seen), walked_m=walked, in_view=seen,
                                truth=self.truth())
            passed &= self.note("grasp", bool(done), grasped=done, message=why,
                                lifted_m=float(h.latest()[2][self.body][2, 3] - z0))
        return passed


def main():
    """Parse the arguments, run the scenario and write its record."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--object", default="yellow block")
    ap.add_argument("--grasp", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    s = Scenario(args.out, args.object)
    passed = False
    try:
        passed = bool(s.run(args.grasp))
    finally:
        s.rec["passed"] = passed
        with open(os.path.join(args.out, "memory_pick.json"), "w") as f:
            json.dump(s.rec, f, indent=1, default=str)
        s.h.close()
    print(f"[memory_pick] {'PASS' if passed else 'FAIL'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
