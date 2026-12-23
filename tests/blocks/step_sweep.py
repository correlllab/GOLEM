#!/usr/bin/env python3
"""
Measure how the engaged policy answers /cmd_vel holds, from the sim's ground truth.

Every command is held, then zeros for --rest s. Long holds give the speed reached, the drift off
the commanded axis and the coast after the stop; short ones (SHORT_S) the whole displacement a
step-skill correction of that length makes. Run by test_blocks_stack.sh --step-sweep in the Blank
scene; writes sweep.json (one record per hold) and trace.npz (t s, x m, y m, yaw rad, z m).
Each hold also records the least margin (rad) of each ankle roll to golem_safety's estop.
--stops N instead compares ways to end a walk (STOPS).
--turns N runs only TURN_S turns at +-TURN_RATE instead, N each way, to count near misses.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import rclpy
import yaml
from custom_ros_messages.action import GraspFrameTarget
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState
from rclpy.action import ActionClient
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String

LONG_S = 3.5
SHORT_S = (0.5, 1.0, 2.0)
# m: a pelvis under this has fallen; the sweep stops, since every later hold is void
FALLEN_Z = 0.8
# s of wall time without a new ground truth after which the sweep fails
SILENT_S = 20.0
# rad/s and s of a --turns hold
TURN_RATE, TURN_S = 0.3, 2.0
ANKLES = ('left_ankle_roll_joint', 'right_ankle_roll_joint')


def ankle_limits():
    """Return {ankle roll: (low, high) rad} where the sim bringup's safety config latches the estop."""
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory('golem_safety')
    with open(f'{share}/robots/h12.yaml') as f:
        joints = {j['name']: j for j in yaml.safe_load(f)['joints']}
    with open(f'{share}/config/h12/relax_safety_split.yaml') as f:
        offset = next(v['estop'] for v in yaml.safe_load(f).values()
                      if isinstance(v, dict) and 'estop' in v)['position_offset']
    return {n: (joints[n]['position'][0] + offset[joints[n]['slot']],
                joints[n]['position'][1] - offset[joints[n]['slot']]) for n in ANKLES}
LONG = [(0, 0, 0)] + [(s * v, 0, 0) for v in (.22, .35, .5) for s in (1, -1)] \
    + [(0, s * v, 0) for v in (.2, .35) for s in (1, -1)] \
    + [(0, 0, s * w) for w in (.3, .5, .8) for s in (1, -1)]
SHORT = [(.22, 0, 0), (-.22, 0, 0), (0, .2, 0), (0, -.2, 0), (0, 0, .3), (0, 0, -.3)]


# ways --stops ends a walk: zeros at once, a 1.5 s ramp, or 3 s of heading hold on the spot
STOPS = ('zero', 'ramp', 'steer')


class Sweep:
    """Publish holds and read the pelvis from /sim/ground_truth."""

    def __init__(self):
        """Create the node, its publisher and its subscription."""
        self.n = rclpy.create_node('step_sweep')
        self.gt, self.limits = [], ankle_limits()
        # (sim t of the last truth, margin rad per ANKLES)
        self.margins = []
        self.n.create_subscription(JointState, '/joint_states', self._on_joints, qos_profile_sensor_data)
        self.n.create_subscription(String, '/sim/ground_truth', self._on_gt, 10)
        self.pub = self.n.create_publisher(Twist, '/cmd_vel', 10)

    def _on_gt(self, msg):
        """Append (t, x, y, yaw, z) of the pelvis."""
        d = json.loads(msg.data)
        x, y, z, w, a, b, c = d['pelvis']
        self.gt.append((float(d['t']), x, y, math.atan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c)), z))

    def _on_joints(self, msg):
        """Append each ankle roll's margin to its estop."""
        if self.gt and all(n in msg.name for n in ANKLES):
            q = [msg.position[msg.name.index(n)] for n in ANKLES]
            self.margins.append((self.gt[-1][0], *(min(x - self.limits[n][0], self.limits[n][1] - x)
                                                   for n, x in zip(ANKLES, q))))

    def hold(self, v, sec):
        """Publish `v` for `sec` of sim time; return its (start, end), or raise on a silent sim."""
        seen, last = time.monotonic(), len(self.gt)

        def alive():
            """Raise RuntimeError once no ground truth has come for SILENT_S."""
            nonlocal seen, last
            if len(self.gt) != last:
                seen, last = time.monotonic(), len(self.gt)
            elif time.monotonic() - seen > SILENT_S:
                raise RuntimeError(f'no /sim/ground_truth for {SILENT_S:.0f} s')
        while not self.gt:
            alive()
            rclpy.spin_once(self.n, timeout_sec=.1)
        t0, nxt = self.gt[-1][0], 0.0
        while self.gt[-1][0] < t0 + sec:
            alive()
            if time.monotonic() > nxt:
                m = Twist()
                m.linear.x, m.linear.y, m.angular.z = map(float, v)
                self.pub.publish(m)
                nxt = time.monotonic() + .05
            rclpy.spin_once(self.n, timeout_sec=.02)
        return t0, self.gt[-1][0]

    def steer(self, vx, yaw, sec, ramp=False):
        """Walk at `vx` (m/s), ramped down to 0 with `ramp`, holding the heading `yaw` for `sec`."""
        t0 = self.gt[-1][0]
        while (dt := self.gt[-1][0] - t0) < sec:
            err = math.remainder(yaw - self.gt[-1][3], 2 * math.pi)
            self.hold((vx * (1 - dt / sec) if ramp else vx, 0, max(-.3, min(.3, err))), .05)

    def stop_trial(self, how, vx):
        """Walk 2.5 s on a held heading, stop as `how` (STOPS) says; return the record."""
        yaw = self.gt[-1][3]
        a = self.gt[-1][0]
        self.steer(vx, yaw, 2.5)
        b = self.gt[-1][0]
        if how == 'ramp':
            self.steer(vx, yaw, 1.5, ramp=True)
        elif how == 'steer':
            self.steer(0.0, yaw, 3.0)
        end = self.hold((0, 0, 0), 5.0)[1]
        return dict(how=how, vx=vx, coast=self.moved(b, end).tolist(), total=self.moved(a, end).tolist(),
                    zmin=min(g[4] for g in self.gt if g[0] >= a))

    def moved(self, a, b):
        """Return the pelvis's (dx, dy, dyaw) from time a to b, in its frame at a."""
        g = np.array(self.gt)
        cols = (g[:, 1], g[:, 2], np.unwrap(g[:, 3]))
        A, B = (np.array([np.interp(t, g[:, 0], c) for c in cols]) for t in (a, b))
        c, s = math.cos(A[2]), math.sin(A[2])
        d = B - A
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1], d[2]])

    def prep(self):
        """Move the arms to golem_skills' H1-2 'prep' posture; return whether they got there."""
        from golem_skills.robots import H12
        ac = ActionClient(self.n, GraspFrameTarget, '/grasp_frame_target')
        if not ac.wait_for_server(timeout_sec=20.0):
            return False
        goal = GraspFrameTarget.Goal()
        for arm, p in H12.prep_posture.items():
            ps = getattr(goal, arm)
            ps.header.frame_id = 'pelvis'
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = p[:3]
            q = ps.pose.orientation
            q.x, q.y, q.z, q.w = p[3:]
        goal.timeout.sec = 30
        sent = ac.send_goal_async(goal)
        rclpy.spin_until_future_complete(self.n, sent, timeout_sec=20.0)
        if sent.result() is None or not sent.result().accepted:
            return False
        res = sent.result().get_result_async()
        rclpy.spin_until_future_complete(self.n, res, timeout_sec=90.0)
        return res.result() is not None and res.result().status == 4

    def measure(self, v, sec, rest):
        """Run one hold and its `rest` s of zeros; return the record."""
        a, b = self.hold(v, sec)
        c, d = self.hold((0, 0, 0), rest)
        tail = min(sec, 1.5)
        rec = dict(cmd=list(v), sec=sec, t=[a, b, d], steady=(self.moved(b - tail, b) / tail).tolist(),
                   end_vel=(self.moved(b - .4, b) / .4).tolist(), hold=self.moved(a, b).tolist(),
                   coast=self.moved(b, d).tolist(), total=self.moved(a, d).tolist(),
                   zmin=min(g[4] for g in self.gt if g[0] >= a))
        near = [m[1:] for m in self.margins if m[0] >= a]
        rec['ankle_margin'] = [min(c) for c in zip(*near)] or None
        if any(v):
            i = int(np.argmax(np.abs(v)))
            rec['lag'] = rec['coast'][i] / rec['end_vel'][i] if abs(rec['end_vel'][i]) > .02 else None
        return rec


def main():
    """Parse the arguments, run the passes, write the records."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--arms', choices=('rest', 'prep'), default='rest')
    ap.add_argument('--passes', type=int, default=2)
    ap.add_argument('--turns', type=int, default=0)
    ap.add_argument('--stops', type=int, default=0, help='instead, N walks each way per way of STOPS')
    ap.add_argument('--rest', type=float, default=2.5, help='s of zeros after each hold')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rclpy.init()
    s = Sweep()
    s.hold((0, 0, 0), 3.0)
    if args.arms == 'prep' and not s.prep():
        print('[step_sweep] FAIL: the arms did not reach prep', flush=True)
        return 1
    s.hold((0, 0, 0), 3.0)
    recs, fell = [], False
    for k in range(args.stops):
        for how in STOPS:
            for vx in (.22, -.22):
                recs.append(s.stop_trial(how, vx))
                print('[step_sweep] ' + json.dumps(recs[-1]), flush=True)
                fell = recs[-1]['zmin'] < FALLEN_Z
                if fell:
                    break
            if fell:
                break
        if fell:
            break
    if args.stops:
        json.dump(recs, open(os.path.join(args.out, 'stops.json'), 'w'))
        return int(fell)
    plan = [(v, LONG_S) for v in LONG] + [(v, t) for t in SHORT_S for v in SHORT]
    if args.turns:
        plan, args.passes = [((0, 0, s * TURN_RATE), TURN_S) for s in (1, -1)], args.turns
    for k, (v, sec) in [(k, h) for k in range(args.passes) for h in plan]:
        recs.append(dict(s.measure(v, sec, args.rest), arms=args.arms, rep=k))
        print('[step_sweep] ' + json.dumps({a: (np.round(b, 3).tolist() if isinstance(b, list) else b)
                                            for a, b in recs[-1].items()}), flush=True)
        fell = recs[-1]['zmin'] < FALLEN_Z
        if fell:
            break
    json.dump(recs, open(os.path.join(args.out, 'sweep.json'), 'w'))
    np.savez_compressed(os.path.join(args.out, 'trace.npz'), gt=np.array(s.gt), margins=np.array(s.margins))
    print('[step_sweep] ' + (f'FAIL: the robot fell in hold {len(recs)}, {recs[-1]["cmd"]} for '
                             f'{recs[-1]["sec"]} s' if fell else f'done: {len(recs)} holds'), flush=True)
    return int(fell)


if __name__ == '__main__':
    raise SystemExit(main())
