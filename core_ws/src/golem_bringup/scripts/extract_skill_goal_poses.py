#!/usr/bin/env python3
"""
Write config/h12/skill_goal_poses.csv, GraspFrameTargetGUI's Sample pose table, from skill_goals.

Usage: ``python3 extract_skill_goal_poses.py <skill_goals.npz> <out.csv>``.

skill_goals.npz holds one row per /grasp_frame_target goal golem_skills sent in the H1-2 RoboCasa
sim (Blocks, 0.85 m table; the deploy gate's golem cell and LMG's skill evals read the same file,
LMG ``logs/notes/align_tmp_2026-12/skill_goals.npz``). Only the goals the skills counted reached
are kept. Per arm: the commanded grasp-frame position (m, pelvis frame) and the measured
grasp-frame orientation when the goal ended (x, y, z, w; the goals' own orientations were not
recorded; a reached goal ended within final_ang_err of it). An arm not in the goal is empty.
"""
import csv
import sys

import numpy as np

ARMS = ('left', 'right')


def main(src, out):
    """Write the reached goals of src to out; return the row count."""
    d = np.load(src, allow_pickle=True)
    keep = np.flatnonzero(d['reached'])
    header = ['run', 'goal_idx', 'phase'] + [
        f'{arm}_{k}' for arm in ARMS for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')]
    with open(out, 'w', newline='') as f:
        f.write('# GraspFrameTargetGUI Sample pose: the reached /grasp_frame_target goals of the '
                'H1-2 sim skills, from scripts/extract_skill_goal_poses.py (see its docstring).\n')
        f.write('# Positions m, orientations quaternions, pelvis frame; '
                'an empty arm is not in the goal and holds where it is.\n')
        w = csv.writer(f)
        w.writerow(header)
        for i in keep:
            row = [str(d['run'][i]), int(d['goal_idx'][i]), str(d['phase'][i])]
            for a in range(len(ARMS)):
                p, q = d['pos_pelvis'][i, a], d['quat_pelvis'][i, a]  # q: w, x, y, z
                if np.isfinite(p).all() and np.isfinite(q).all():
                    q = q / np.linalg.norm(q)
                    row += [f'{v:.4f}' for v in (*p, q[1], q[2], q[3], q[0])]
                else:
                    row += [''] * 7
            w.writerow(row)
    return len(keep)


if __name__ == '__main__':
    print(main(*sys.argv[1:3]), 'goals')
