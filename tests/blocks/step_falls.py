#!/usr/bin/env python3
"""
Drive fixed /skill/step moves and count falls, leg margins and lost policy commands.

`drive` runs in the ros container (test_blocks_stack.sh with STEP_FALLS=1), after the band's
release: it stands, walks MOVES in order, and stops at the first e-stop or fall. It writes
falls.json (one record per move and the run's end) and falls.npz (command times, leg joints and
the policy node's CPU). `summary DIR` tabulates the runs in DIR's
<condition>-<n>/ folders (each one's OUT), on the host.
The robot's state is judged from the sim's ground truth and /joint_states; no skill reads it.
"""
import argparse
import glob
import json
import math
import os
import re
import time

import numpy as np

# m, m, rad in base_footprint: back off the table, up to it, back, aside both ways, turn both ways
MOVES = [('back', -0.4, 0.0, 0.0), ('edge', 0.6, 0.0, 0.0), ('back', -0.6, 0.0, 0.0),
         ('left', 0.0, 0.15, 0.0), ('right', 0.0, -0.15, 0.0),
         ('turn_left', 0.0, 0.0, 0.4), ('turn_right', 0.0, 0.0, -0.4)]
# s of sim time to stand before the first move and after the last
STAND_S = 5.0
# s of robot time a goal gives a move, its correction walks included
MOVE_S = 35
# s of wall time one move may take, and the skills node's start
MOVE_WALL_S, SERVER_WALL_S = 180.0, 120.0
# m: a pelvis under this has fallen
FALLEN_Z = 0.8
LEGS = [f'{s}_{j}_joint' for s in ('left', 'right')
        for j in ('hip_yaw', 'hip_pitch', 'hip_roll', 'knee', 'ankle_pitch', 'ankle_roll')]
# the policy's rate, and the s before an e-stop whose commands are counted apart
CONTROL_HZ, LAST_S = 100.0, 3.0


def estop_limits():
    """Return {leg joint: (low, high) rad} where the sim bringup's safety config latches the estop."""
    import yaml
    from ament_index_python.packages import get_package_share_directory
    share = get_package_share_directory('golem_safety')
    with open(f'{share}/robots/h12.yaml') as f:
        joints = {j['name']: j for j in yaml.safe_load(f)['joints']}
    with open(f'{share}/config/h12/relax_safety_split.yaml') as f:
        offset = next(v['estop'] for v in yaml.safe_load(f).values()
                      if isinstance(v, dict) and 'estop' in v)['position_offset']
    return {n: (joints[n]['position'][0] + offset[joints[n]['slot']],
                joints[n]['position'][1] - offset[joints[n]['slot']]) for n in LEGS}


def node_cpu(name):
    """Return the CPU seconds used so far by the processes whose command line holds `name`."""
    ticks = 0
    for stat in glob.glob('/proc/[0-9]*/stat'):
        try:
            with open(os.path.dirname(stat) + '/cmdline', 'rb') as f:
                if name.encode() not in f.read():
                    continue
            with open(stat) as f:
                fields = f.read().rsplit(')', 1)[1].split()
            ticks += int(fields[11]) + int(fields[12])
        except (OSError, IndexError):
            continue
    return ticks / os.sysconf('SC_CLK_TCK')


class Driver:
    """Send the moves and record what the robot does."""

    def __init__(self):
        """Start the node (sim time), its subscriptions and the step skill's client."""
        import rclpy
        from custom_ros_messages.action import SkillStep
        from rclpy.action import ActionClient
        from rclpy.parameter import Parameter
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from unitree_hg.msg import LowCmd
        rclpy.init()
        self.rclpy, self.Step = rclpy, SkillStep
        self.n = rclpy.create_node('step_falls', parameter_overrides=[
            Parameter('use_sim_time', value=True)])
        self.limits = estop_limits()
        # (wall s) per policy command; (wall s, 12 rad); (wall s, CPU s of the policy node)
        self.cmds, self.joints, self.cpu = [], [], []
        self.t, self.z = None, None
        # Humble's rclpy hands callbacks no send time, so the commands are taken from the
        # subscription itself, on a node nothing spins
        self.tap = rclpy.create_node('step_falls_tap')
        self.LowCmd = LowCmd
        self.cmd_sub = self.tap.create_subscription(LowCmd, '/safety/lowcmd_lower_in', lambda _: None, 500)
        self.n.create_subscription(JointState, '/joint_states', self._on_joints, qos_profile_sensor_data)
        self.n.create_subscription(String, '/sim/ground_truth', self._on_gt, 10)
        self.step = ActionClient(self.n, SkillStep, '/skill/step')
        self.cpu_at = 0.0

    def take_cmds(self):
        """Keep when the policy node sent each command waiting (DDS source time, s)."""
        with self.cmd_sub.handle:
            while (got := self.cmd_sub.handle.take_message(self.LowCmd, True)) is not None:
                self.cmds.append(got[1]['source_timestamp'] * 1e-9)

    def _on_joints(self, msg):
        """Keep the leg joints (rad)."""
        q = dict(zip(msg.name, msg.position))
        if all(n in q for n in LEGS):
            self.joints.append((time.time(), *(q[n] for n in LEGS)))

    def _on_gt(self, msg):
        """Keep the sim time (s) and the pelvis height (m)."""
        d = json.loads(msg.data)
        self.t, self.z = float(d['t']), float(d['pelvis'][2])

    def spin(self, sec=0.02):
        """Handle one callback, and read the policy node's CPU once a second."""
        self.rclpy.spin_once(self.n, timeout_sec=sec)
        self.take_cmds()
        if time.time() - self.cpu_at > 1.0:
            self.cpu_at = time.time()
            self.cpu.append((self.cpu_at, node_cpu('marl_deploy_node')))

    def fallen(self):
        """Return whether the pelvis is down."""
        return self.z is not None and self.z < FALLEN_Z

    def stand(self, sec):
        """Wait `sec` of sim time (or until a fall)."""
        end = time.time() + 5.0 * sec + 20.0
        while self.t is None and time.time() < end:
            self.spin()
        t0 = self.t
        while t0 is not None and self.t < t0 + sec and not self.fallen() and time.time() < end:
            self.spin()

    def wait(self, future, wall):
        """Spin until `future` is done, the robot falls or `wall` s pass; return its result or None."""
        end = time.time() + wall
        while not future.done() and not self.fallen() and time.time() < end:
            self.spin()
        return future.result() if future.done() else None

    def move(self, name, dx, dy, dyaw):
        """Send one step goal; return its record."""
        goal = self.Step.Goal()
        goal.dx, goal.dy, goal.dyaw = float(dx), float(dy), float(dyaw)
        goal.timeout.sec = MOVE_S
        rec = {'move': name, 'goal': [dx, dy, dyaw], 'start': time.time(), 'outcome': None, 'message': ''}
        handle = self.wait(self.step.send_goal_async(goal), 20.0)
        if handle is not None and handle.accepted:
            res = self.wait(handle.get_result_async(), MOVE_WALL_S)
            if res is not None:
                r = res.result
                rec.update(outcome=int(r.outcome), message=r.message,
                           moved=[float(r.moved_dx), float(r.moved_dy), float(r.moved_dyaw)])
        rec['end'] = time.time()
        return rec

    def ready(self):
        """Wait for the step skill; return whether it is served."""
        end = time.time() + SERVER_WALL_S
        while not self.step.server_is_ready() and not self.fallen() and time.time() < end:
            self.spin()
        return self.step.server_is_ready()


def drive(out):
    """Run the moves and write the records; return 0 if the robot stayed up, else 1."""
    os.makedirs(out, exist_ok=True)
    d = Driver()
    start, recs, why = time.time(), [], 'done'
    halted = d.Step.Result.HALTED
    if not d.ready():
        why = 'fell' if d.fallen() else 'no /skill/step'
    else:
        d.stand(STAND_S)
        for m in MOVES:
            if d.fallen():
                break
            recs.append(d.move(*m))
            print('[step_falls] ' + json.dumps(recs[-1]), flush=True)
            if recs[-1]['outcome'] in (None, halted):
                why = 'halted' if recs[-1]['outcome'] == halted else 'no result'
                break
        if why == 'done':
            d.stand(STAND_S)
        # an e-stopped robot is still going down when its goal returns
        elif not d.fallen():
            d.stand(3.0)
        if d.fallen():
            why = 'fell'
    with open(os.path.join(out, 'falls.json'), 'w') as f:
        json.dump({'why': why, 'start': start, 'end': time.time(), 'moves': recs, 'limits': d.limits}, f, indent=1)
    np.savez_compressed(os.path.join(out, 'falls.npz'), cmds=np.array(d.cmds), joints=np.array(d.joints),
                        cpu=np.array(d.cpu), names=LEGS)
    print(f'[step_falls] {why}: {len(recs)} of {len(MOVES)} moves', flush=True)
    return int(why != 'done')


def lost_share(cmds, start, end):
    """Return the share of the CONTROL_HZ commands due in [start, end] (s) that were not sent."""
    due = (end - start) * CONTROL_HZ
    sent = int(np.count_nonzero((cmds >= start) & (cmds < end)))
    return max(0.0, 1.0 - sent / due) if due > 0 else math.nan


def run_row(folder):
    """Return one run's figures, or None if it left no records."""
    try:
        with open(os.path.join(folder, 'blocks', 'falls.json')) as f:
            r = json.load(f)
        z = np.load(os.path.join(folder, 'blocks', 'falls.npz'))
        with open(os.path.join(folder, 'launch.log'), errors='ignore') as f:
            log = f.read()
    except OSError:
        return None
    # the safety node's own stamp: 'estop diagnostic', with the reason in the event after it
    stop = re.search(r'\[ERROR\] \[([\d.]+)\] \[safety_node\]: estop diagnostic', log)
    why = re.search(r'"estop_command_written", "reason": "([^"]*)"', log)
    t_stop = float(stop.group(1)) if stop else None
    end = min(t_stop or r['end'], r['end'])
    cmds, q = z['cmds'], z['joints']
    row = {'why': r['why'], 'moves': len(r['moves']), 'estop': why.group(1) if why else ('yes' if stop else ''),
           'lost': lost_share(cmds, r['start'], end), 'lost_last': math.nan, 'during': '', 'margins': {}}
    if t_stop is not None:
        row['lost_last'] = lost_share(cmds, max(r['start'], t_stop - LAST_S), t_stop)
        m = next((m for m in r['moves'] if m['start'] <= t_stop <= m['end'] + 1.0), None)
        row['during'] = f"{m['move']} +{t_stop - m['start']:.1f}s" if m else 'standing'
    if len(q):
        # up to 0.3 s before the e-stop, so the fall itself counts less
        q = q[q[:, 0] < (t_stop - 0.3 if t_stop else end)]
    for i, n in enumerate(str(n) for n in z['names']):
        if len(q):
            lo, hi = r['limits'][n]
            key = re.sub('left_|right_|_joint', '', n)
            m = float(np.min(np.minimum(q[:, i + 1] - lo, hi - q[:, i + 1])))
            row['margins'][key] = min(row['margins'].get(key, math.inf), m)
    c = z['cpu']
    c = c[c[:, 0] <= end] if len(c) else c
    row['cpu'] = float((c[-1, 1] - c[0, 1]) / (c[-1, 0] - c[0, 0])) if len(c) > 1 else math.nan
    return row


def summary(folder):
    """Print one line per run and one per cell of `folder` (runs are <cell>-<n>)."""
    cells = {}
    for d in sorted(glob.glob(os.path.join(folder, '*-[0-9]*/')), key=lambda d: (d.rsplit('-', 1)[0], len(d), d)):
        name = os.path.basename(d.rstrip('/'))
        row = run_row(d)
        cells.setdefault(name.rsplit('-', 1)[0], []).append(row)
        if row is None:
            print(f'{name:22s} no records')
            continue
        m = row['margins']
        print(f"{name:22s} {row['why']:14s} moves {row['moves']} "
              f"lost {100 * row['lost']:5.1f}% cpu {100 * row['cpu']:4.0f}% "
              + ' '.join(f"{k} {m[k]:+.3f}" for k in ('ankle_roll', 'hip_yaw', 'hip_roll') if k in m)
              + (f"  ESTOP {row['estop']} ({row['during']}; last {LAST_S:.0f} s lost {100 * row['lost_last']:.0f}%)"
                 if row['estop'] else ''))
    print('\n| Cell | Runs | E-stops or falls | Lost commands, median (max) | Policy node CPU | '
          'Least ankle roll margin | Least hip yaw | Least hip roll |\n|---|---|---|---|---|---|---|---|')
    for cell, rows in cells.items():
        ok = [r for r in rows if r is not None and r['why'] != 'no /skill/step']
        if not ok:
            print(f'| {cell} | 0 | | | | | | |')
            continue
        lost, cpu = [100 * r['lost'] for r in ok], [100 * r['cpu'] for r in ok]
        least = [min((r['margins'][k] for r in ok if k in r['margins']), default=math.nan)
                 for k in ('ankle_roll', 'hip_yaw', 'hip_roll')]
        print(f"| {cell} | {len(ok)} | {sum(bool(r['estop']) or r['why'] == 'fell' for r in ok)} | "
              f"{np.nanmedian(lost):.1f}% ({np.nanmax(lost):.1f}%) | {np.nanmedian(cpu):.0f}% | "
              + ' | '.join(f'{v:.3f}' for v in least) + ' |')


def main():
    """Parse the command and run it."""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('drive').add_argument('--out', required=True)
    sub.add_parser('summary').add_argument('folder')
    args = ap.parse_args()
    return drive(args.out) if args.cmd == 'drive' else summary(args.folder)


if __name__ == '__main__':
    raise SystemExit(main())
