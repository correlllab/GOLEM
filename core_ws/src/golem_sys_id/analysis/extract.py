"""
Convert rosbag2 bags to npz: /lowstate, /lowcmd and optional extra topics.

Run in the ros container (it needs rosbag2_py and unitree_hg):

    python3 extract.py <out_dir> '<topic,topic,...>' <bag> [<bag> ...]

Per bag, <out_dir>/<bag name>.npz holds:
- ls_*: /lowstate's t (bag ns), tick, and per body slot (27) q, dq, tau (tau_est), mode, temp;
  the IMU's quat, gyro, acc, rpy;
- lc_*: /lowcmd's t and per body slot q, dq, tau, kp, kd, mode;
- per extra topic <name> (slashes become __): <name>__t, and __v (Twist: vx, vy, wz),
  __p and __tw (Odometry or a pose: x y z qx qy qz qw; linear and angular twist),
  __d (a data field) or __s (rosout: '<node>: <msg>').
"""

import os
import sys

import numpy as np
from rclpy.serialization import deserialize_message
import rosbag2_py
from rosidl_runtime_py.utilities import get_message

BODY = 27


def read(bag: str, extra: list) -> dict:
    """Return bag's /lowstate, /lowcmd and extra topics as arrays."""
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'),
                rosbag2_py.ConverterOptions('cdr', 'cdr'))
    types = {t.name: t.type for t in reader.get_all_topics_and_types()}
    topics = [t for t in ['/lowstate', '/lowcmd'] + extra if t in types]
    reader.set_filter(rosbag2_py.StorageFilter(topics=topics))
    classes = {t: get_message(types[t]) for t in topics}
    state = {k: [] for k in ['t', 'tick', 'q', 'dq', 'tau', 'mode', 'temp',
                             'quat', 'gyro', 'acc', 'rpy']}
    command = {k: [] for k in ['t', 'q', 'dq', 'tau', 'kp', 'kd', 'mode']}
    other = {t: [] for t in extra}
    while reader.has_next():
        topic, data, stamp = reader.read_next()
        msg = deserialize_message(data, classes[topic])
        if topic == '/lowstate':
            motors = msg.motor_state[:BODY]
            state['t'].append(stamp)
            state['tick'].append(msg.tick)
            state['q'].append([m.q for m in motors])
            state['dq'].append([m.dq for m in motors])
            state['tau'].append([m.tau_est for m in motors])
            state['mode'].append([m.mode for m in motors])
            state['temp'].append([m.temperature[0] for m in motors])
            imu = msg.imu_state
            state['quat'].append(list(imu.quaternion))
            state['gyro'].append(list(imu.gyroscope))
            state['acc'].append(list(imu.accelerometer))
            state['rpy'].append(list(imu.rpy))
        elif topic == '/lowcmd':
            command['t'].append(stamp)
            for key in ['q', 'dq', 'tau', 'kp', 'kd', 'mode']:
                command[key].append([getattr(m, key) for m in msg.motor_cmd[:BODY]])
        else:
            other[topic].append((stamp, msg))
    arrays = {'ls_' + k: np.array(v) for k, v in state.items()}
    arrays.update({'lc_' + k: np.array(v) for k, v in command.items()})
    for topic, items in other.items():
        arrays.update(extra_arrays(topic, items))
    return arrays


def extra_arrays(topic: str, items: list) -> dict:
    """Return one extra topic's (bag ns, message) list as arrays, by message shape."""
    name = topic.strip('/').replace('/', '__')
    out = {name + '__t': np.array([t for t, _ in items])}
    if not items:
        return out
    first = items[0][1]
    if hasattr(first, 'linear'):
        out[name + '__v'] = np.array([[m.linear.x, m.linear.y, m.angular.z] for _, m in items])
    elif hasattr(first, 'pose'):
        poses = [m.pose.pose if hasattr(m.pose, 'pose') else m.pose for _, m in items]
        out[name + '__p'] = np.array([[p.position.x, p.position.y, p.position.z,
                                       p.orientation.x, p.orientation.y, p.orientation.z,
                                       p.orientation.w] for p in poses])
        if hasattr(first, 'twist'):
            twists = [m.twist.twist for _, m in items]
            out[name + '__tw'] = np.array([[w.linear.x, w.linear.y, w.linear.z,
                                            w.angular.x, w.angular.y, w.angular.z]
                                           for w in twists])
    elif hasattr(first, 'data'):
        out[name + '__d'] = np.array([m.data for _, m in items])
    elif hasattr(first, 'msg'):
        out[name + '__s'] = np.array([f'{m.name}: {m.msg}' for _, m in items])
    return out


def main():
    """Convert each bag on the command line."""
    out_dir = sys.argv[1]
    extra = sys.argv[2].split(',') if sys.argv[2] else []
    os.makedirs(out_dir, exist_ok=True)
    for bag in sys.argv[3:]:
        out = os.path.join(out_dir, os.path.basename(bag.rstrip('/')) + '.npz')
        arrays = read(bag, extra)
        np.savez_compressed(out, **arrays)
        print(out, arrays['ls_q'].shape, arrays['lc_q'].shape)


if __name__ == '__main__':
    main()
