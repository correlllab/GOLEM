"""
Look at the ROS topics around the agent: names, publishers, rates and messages.

Everything here reads. A Listener subscribes for one call and is gone after it; nothing in this
file publishes, and no tool may.

SAFETY: a listener takes messages on the tool's thread, never on the agent's executor, which
watches the heartbeat. It asks for best effort, so that a slow read can never hold back a
publisher that waits for its readers, such as the one of /lowcmd.
"""

import array
import difflib
import threading
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import (DurabilityPolicy, HistoryPolicy, qos_check_compatible, QoSCompatibility,
                       QoSProfile, ReliabilityPolicy)
from rclpy.serialization import deserialize_message
from rosidl_runtime_py import message_to_ordereddict
from rosidl_runtime_py.utilities import get_message

from .goals import Refused

# messages one listener may fall behind by: 0.2 s of a 500 Hz topic
QUEUE = 100
# elements of an array and characters of a string that `read` gives
ARRAY_MAX = 32
TEXT_MAX = 2000
# characters of a whole message that `read` gives; a longer one needs a field
MESSAGE_MAX = 8000
# what only a simulator knows: the scene's truth, the task's success and reward, the true base
# pose. The robot must do without it, so its messages are not read out
SIM_TRUTH = ('/sim/', '/robocasa/', '/odom/')
# one listener at a time, so that calls cannot pile up on a computer that also controls the robot
_listening = threading.Lock()


def full_name(topic):
    """Return a topic's name with its leading slash; Refused for an empty one."""
    name = '/' + topic.strip().strip('/')
    if name == '/':
        raise Refused('name a topic; list_topics has them')
    return name


def list_topics(node, contains=''):
    """Return {topic: 'type, N publishers, M subscribers'} of those with `contains` in them."""
    word = contains.strip().lower()
    return {name: f'{", ".join(kinds)}, {node.count_publishers(name)} publishers, '
                  f'{node.count_subscribers(name)} subscribers'
            for name, kinds in sorted(node.get_topic_names_and_types())
            # ROS hides a name with an underscore: an action's own topics
            if '/_' not in name and word in f'{name} {" ".join(kinds)}'.lower()}


def _end(info):
    """Return what one TopicEndpointInfo says: the node and its QoS."""
    # a program without ROS, such as the robot's own, has no node name
    named = not info.node_name.startswith('_')
    space = info.node_namespace.rstrip('/')
    return {'node': f'{space}/{info.node_name}' if named else 'not a ROS node',
            'reliability': info.qos_profile.reliability.name.lower(),
            'durability': info.qos_profile.durability.name.lower()}


def _publishers(node, name):
    """Return the TopicEndpointInfos of a topic's publishers; Refused when it has none."""
    found = node.get_publishers_info_by_topic(name)
    if found:
        return found
    known = [topic for topic, _ in node.get_topic_names_and_types()]
    if name in known:
        raise Refused(f'nobody publishes {name}')
    near = difflib.get_close_matches(name, known, 3)
    raise Refused(f'no topic {name}' + (f'; there is {", ".join(near)}' if near else ''))


def describe(node, topic):
    """Return a topic's type, its publishers and subscribers, and which of them cannot match."""
    name = full_name(topic)
    subscribers = node.get_subscriptions_info_by_topic(name)
    publishers = [] if subscribers and not node.count_publishers(name) else _publishers(node, name)
    problems = []
    for source in publishers:
        for reader in subscribers:
            verdict, reason = qos_check_compatible(source.qos_profile, reader.qos_profile)
            if verdict == QoSCompatibility.ERROR:
                problems.append(f'{_end(reader)["node"]} gets nothing from '
                                f'{_end(source)["node"]}: {reason.strip()}')
    return {'topic': name,
            'type': sorted({end.topic_type for end in publishers + subscribers}),
            'publishers': [_end(end) for end in publishers],
            'subscribers': [_end(end) for end in subscribers],
            'qos_problems': problems}


class _Listener:
    """Subscribe to one topic for the length of a `with`, on the calling thread."""

    def __init__(self, node, topic, latched=False):
        """
        Prepare to hear `topic` beside `node`; Refused when nobody publishes it.

        latched: ask for the message a publisher keeps for late readers, if every one keeps it.
        """
        self.name = full_name(topic)
        self._context = node.context
        ends = _publishers(node, self.name)
        kinds = {end.topic_type for end in ends}
        if len(kinds) > 1:
            raise Refused(f'{self.name} has publishers of different types: {sorted(kinds)}')
        try:
            self.kind = get_message(kinds.pop())
        except (AttributeError, ModuleNotFoundError, ValueError) as error:
            raise Refused(f'the type of {self.name} is not built here: {error}') from error
        kept = latched and all(
            end.qos_profile.durability == DurabilityPolicy.TRANSIENT_LOCAL
            and end.qos_profile.reliability == ReliabilityPolicy.RELIABLE for end in ends)
        self._qos = QoSProfile(
            history=HistoryPolicy.KEEP_LAST, depth=1 if latched else QUEUE,
            reliability=ReliabilityPolicy.RELIABLE if kept else ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL if kept else DurabilityPolicy.VOLATILE)
        self.times, self.sizes, self.newest = [], [], None

    def __enter__(self):
        """Subscribe; Refused while another call listens."""
        if not _listening.acquire(blocking=False):
            raise Refused('another call is listening to a topic: wait for its answer')
        self._node = None
        try:
            # without the process's arguments, which rename every node to the agent's name
            self._node = rclpy.create_node(
                'agent_listener', context=self._context, use_global_arguments=False,
                enable_rosout=False, start_parameter_services=False)
            # raw: only the message that is read out is unpacked
            self._node.create_subscription(self.kind, self.name, self._keep, self._qos, raw=True)
            self._executor = SingleThreadedExecutor(context=self._context)
            self._executor.add_node(self._node)
        except BaseException:
            self._close()
            raise
        return self

    def __exit__(self, *_):
        """Unsubscribe."""
        self._executor.shutdown()
        self._close()

    def _close(self):
        """Remove the node and let the next call listen."""
        try:
            if self._node is not None:
                self._node.destroy_node()
        finally:
            _listening.release()

    def _keep(self, data):
        """Note one serialized message."""
        self.times.append(time.monotonic())
        self.sizes.append(len(data))
        self.newest = data

    def hear(self, seconds, count=None):
        """Take messages for `seconds` of wall time, or until `count` have come."""
        end = time.monotonic() + seconds
        try:
            while (left := end - time.monotonic()) > 0.0 and (
                    count is None or len(self.times) < count):
                self._executor.spin_once(timeout_sec=left)
        except ExternalShutdownException as error:
            raise Refused('the agent node is stopping') from error

    def message(self):
        """Return the newest message."""
        return deserialize_message(self.newest, self.kind)


def rate(node, topic, seconds):
    """Return how often and how evenly `topic` arrives here over `seconds` of wall time."""
    with _Listener(node, topic) as listener:
        # the first message starts the measurement: finding the publisher takes a moment
        listener.hear(seconds, count=1)
        if listener.times:
            listener.hear(seconds)
    end = time.monotonic()
    times = listener.times
    answer = {'topic': listener.name, 'messages': len(times)}
    if len(times) < 2:
        answer['hz'] = None
        answer['note'] = f'too few messages in {seconds:g} s to give a rate'
        if not times:
            return answer
    else:
        gaps = np.diff(times)
        span = times[-1] - times[0]
        answer.update(
            hz=round((len(times) - 1) / span, 2),
            gap_ms={'median': round(float(np.median(gaps)) * 1e3, 1),
                    # the silence at the end counts: a publisher may have stopped
                    'longest': round(max(float(gaps.max()), end - times[-1]) * 1e3, 1)},
            kbyte_per_s=round(sum(listener.sizes[1:]) / span / 1e3, 1))
    header = getattr(listener.message(), 'header', None)
    if hasattr(header, 'stamp'):
        age = node.since(header.stamp)
        answer['newest_stamp_age_s'] = None if age is None else round(age, 3)
    return answer


def _part(message, field):
    """Return the part of `message` that `field` names, as in pose.position or motor_state.3.q."""
    part = message
    for word in filter(None, field.strip().split('.')):
        if hasattr(part, 'get_fields_and_field_types'):
            names = list(part.get_fields_and_field_types())
            if word not in names:
                raise Refused(f'no field {word!r} there; it has {", ".join(names)}')
            part = getattr(part, word)
        elif isinstance(part, (list, tuple, array.array, np.ndarray)):
            if not word.isdigit() or int(word) >= len(part):
                raise Refused(f'{word!r} is no index of an array of {len(part)}')
            part = part[int(word)]
        else:
            raise Refused(f'nothing is below {part!r:.80}: leave out {word!r}')
    return part


def _plain(part):
    """Return a message or a part of one as JSON types, its long arrays and texts cut."""
    if hasattr(part, 'get_fields_and_field_types'):
        return message_to_ordereddict(part, truncate_length=ARRAY_MAX)
    if isinstance(part, str):
        return part if len(part) <= TEXT_MAX else part[:TEXT_MAX] + '...'
    if isinstance(part, (bytes, list, tuple, array.array, np.ndarray)):
        cut = [_plain(item) for item in part[:ARRAY_MAX]]
        return cut if len(part) <= ARRAY_MAX else cut + [f'... {len(part)} in all']
    return part.item() if isinstance(part, np.generic) else part


def read(node, topic, field, seconds):
    """Return one message of `topic`, or its `field`; wait up to `seconds` for it."""
    name = full_name(topic)
    if f'{name}/'.startswith(SIM_TRUTH):
        raise Refused(f'{name} says what only the simulator knows; the real robot has no such '
                      'topic, so work without it')
    with _Listener(node, name, latched=True) as listener:
        listener.hear(seconds, count=1)
    if listener.newest is None:
        raise Refused(f'nothing came from {name} in {seconds:g} s')
    message = listener.message()
    answer = _plain(_part(message, field))
    if len(str(answer)) > MESSAGE_MAX:
        part = _part(message, field)
        below = (', '.join(part.get_fields_and_field_types())
                 if hasattr(part, 'get_fields_and_field_types') else f'0 to {len(part) - 1}')
        raise Refused(f'too long to read out whole: name a field below it ({below})')
    return {'topic': name, 'field': field.strip(), 'message': answer}
