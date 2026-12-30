"""
Tell which controller walks the robot and which step settings fit it.

Both locomotion controllers in golem_control (`whole_body_control_node` and `lower_control_node`)
publish their lifecycle state on `/control/state` and active policy on `/control/active_policy`
(latched). A latched message outlives its publisher in the subscriber, so it counts only while
somebody publishes the topic, and is forgotten when the last publisher goes: a controller started
again says nothing yet.
"""

import threading
from typing import NamedTuple, Optional

from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos_event import SubscriptionEventCallbacks
from std_msgs.msg import String

from .step_gaits import RUNNING_POLICY

POLICY_TOPIC = '/control/active_policy'         # '<run>/<agent>', leg policy name, '' or IDLE
STATE_TOPIC = '/control/state'                  # controller lifecycle state
IDLE = 'idle'
WHOLE_BODY_NODE = 'whole_body_control_node'
LOWER_NODE = 'lower_control_node'
# SAFETY: the only states in which a controller walks on /cmd_vel or /nav_cmd_vel. A command sent
# before the engage would walk the robot as the operator confirms.
WHOLE_BODY_STATES = ('engaged',)
LEG_STATES = ('running',)
WALKING_STATES = WHOLE_BODY_STATES + LEG_STATES


class Stack(NamedTuple):
    """Hold what the active locomotion controller says; None where no publisher is."""

    policy: Optional[str] = None     # active policy name, '' unnamed, or IDLE
    state: Optional[str] = None      # controller lifecycle state
    kind: Optional[str] = None       # 'whole_body', 'lower', 'conflict', or None

    @property
    def whole_body(self):
        """Return whether the whole-body policy's node runs, engaged or not."""
        if self.kind == 'whole_body':
            return True
        if self.kind == 'lower':
            return False
        return self.state in WHOLE_BODY_STATES or (
            self.policy is not None and '/' in self.policy
        )

    @property
    def heard(self):
        """Return whether a controller has said both its state and policy."""
        return None not in (self.policy, self.state)

    @property
    def walking(self):
        """Return whether the active locomotion controller is walking."""
        return self.kind != 'conflict' and self.state in WALKING_STATES


def refusal(stack):
    """Return why nothing would walk the robot safely on /cmd_vel now, or None."""
    if stack.kind == 'conflict':
        return 'multiple locomotion controllers are active on /control/state: stop one'
    if stack.walking:
        return None
    if stack.state is not None or stack.policy is not None or stack.kind is not None:
        return (f'the controller is not walking (its state is '
                f'{stack.state or "not heard"!r})')
    return ('no controller heard: it is not started, or the robot runs only sensors '
            '(h12_real_slam)')


def choose(stack, gait, load):
    """
    Return (policy key or '', {step_* parameter: value}, why /skill/step cannot use them).

    `gait` is the step_gait parameter: '' for the defaults (the ALMI legs'), RUNNING_POLICY for the
    measured settings of whichever whole-body policy runs, or a policy key for that policy's
    alone. `load(key)` returns a policy's settings and raises ValueError or OSError without
    any. The split leg controller always gets the defaults.
    """
    if not gait or not stack.whole_body:
        return '', {}, None
    if not stack.policy or stack.policy == IDLE:
        return '', {}, ('the whole-body policy does not say which one it is, so no measured '
                        'step settings can be chosen for it')
    if gait not in (RUNNING_POLICY, stack.policy):
        return '', {}, f'step_gait is {gait!r}, but the robot runs {stack.policy!r}'
    try:
        return stack.policy, load(stack.policy), None
    except (OSError, ValueError) as error:
        return '', {}, str(error)


class Onboard:
    """Follow the controller's latched /control/* topics; callable from any thread."""

    def __init__(self, node, on_change):
        """Subscribe on `node`; `on_change()` is called after each message."""
        self._node, self._lock, self._last = node, threading.Lock(), {}
        # SAFETY: one message at a time. In a reentrant group an older state could be stored
        # over a newer fault, and a controller says each state only once.
        group = MutuallyExclusiveCallbackGroup()
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)

        def keep(topic):
            """Return the callback that keeps a topic's last message."""
            def callback(msg):
                """Keep the message and report the change."""
                with self._lock:
                    self._last[topic] = msg.data
                on_change()
            return callback

        def forget(topic):
            """Return the callback that drops a topic's message with its last publisher."""
            def callback(event):
                """Drop the message when no publisher is left, and report the change."""
                if event.alive_count > 0:
                    return
                with self._lock:
                    self._last.pop(topic, None)
                on_change()
            return callback
        self._subs = [node.create_subscription(String, topic, keep(topic), latched,
                                               callback_group=group,
                                               event_callbacks=SubscriptionEventCallbacks(
                                                   liveliness=forget(topic)))
                      for topic in (POLICY_TOPIC, STATE_TOPIC)]

    def stack(self):
        """Return the Stack of now."""
        with self._lock:
            last = dict(self._last)
        state_pubs = self._node.get_publishers_info_by_topic(STATE_TOPIC)
        policy_pubs = self._node.count_publishers(POLICY_TOPIC)
        if len(state_pubs) > 1 or policy_pubs > 1:
            return Stack(
                last.get(POLICY_TOPIC) if policy_pubs else None,
                last.get(STATE_TOPIC) if state_pubs else None,
                'conflict',
            )
        state = last.get(STATE_TOPIC) if state_pubs else None
        policy = last.get(POLICY_TOPIC) if policy_pubs else None
        names = {info.node_name for info in state_pubs}
        if WHOLE_BODY_NODE in names:
            kind = 'whole_body'
        elif LOWER_NODE in names:
            kind = 'lower'
        else:
            kind = None
        return Stack(policy, state, kind)
