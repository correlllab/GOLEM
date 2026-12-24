"""
Tell which controller walks the robot and which step settings fit it.

The whole-body policy's node (lmg_deploy) names its policy and its state, the leg controller
(golem_lowerbody_rl) the policy that drives the legs. A latched message outlives its publisher
in the subscriber, so it counts only while somebody publishes the topic, and is forgotten when
the last publisher goes: a controller started again says nothing yet.
"""

import threading
from typing import NamedTuple, Optional

from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rclpy.qos_event import SubscriptionEventCallbacks
from std_msgs.msg import String

from .step_gaits import RUNNING_POLICY

POLICY_TOPIC = '/marl_deploy_node/policy'       # '<run>/<agent>', or '' unnamed
STATE_TOPIC = '/marl_deploy_node/state'
LEGS_TOPIC = '/lowerbody/active_policy'         # the policy's name while it runs, or IDLE
IDLE = 'idle'
# SAFETY: the only states in which the whole-body policy walks on /cmd_vel. A command sent
# before the engage would walk the robot as the operator confirms.
WALKING_STATES = ('nav', 'arm_goal')


class Stack(NamedTuple):
    """Hold what the controllers say; None where no publisher is."""

    policy: Optional[str] = None    # the whole-body policy's name
    state: Optional[str] = None     # its node's state
    legs: Optional[str] = None      # the leg controller's policy, or IDLE

    @property
    def whole_body(self):
        """Return whether the whole-body policy's node runs, engaged or not."""
        return self.policy is not None or self.state is not None

    @property
    def heard(self):
        """Return whether a controller has said all it says."""
        return self.legs is not None or None not in (self.policy, self.state)

    @property
    def legs_walk(self):
        """Return whether the leg controller drives the legs."""
        return self.legs not in (None, IDLE)


def refusal(stack):
    """Return why nothing would walk the robot safely on /cmd_vel now, or None."""
    walks = stack.state in WALKING_STATES
    if walks and stack.legs_walk:
        return 'the whole-body policy and the leg controller are both active: stop one'
    if walks or stack.legs_walk:
        return None
    if stack.whole_body:
        return ('the whole-body policy is not walking (its state is '
                f'{stack.state or "not heard"!r})')
    if stack.legs is not None:
        return 'the leg controller is idle: it is not engaged, or it stopped'
    return ('no controller heard: it is not started, or the robot runs only sensors '
            '(h12_real_slam)')


def choose(stack, gait, load):
    """
    Return (policy key or '', {step_* parameter: value}, why /skill/step cannot use them).

    `gait` is the step_gait parameter: '' for the defaults (the ALMI legs'), RUNNING_POLICY for the
    measured settings of whichever whole-body policy runs, or a policy key for that policy's
    alone. `load(key)` returns a policy's settings and raises ValueError or OSError without
    any. The leg controller always gets the defaults.
    """
    if not gait or not stack.whole_body or stack.legs_walk:
        return '', {}, None
    if not stack.policy:
        return '', {}, ('the whole-body policy does not say which one it is, so no measured '
                        'step settings can be chosen for it')
    if gait not in (RUNNING_POLICY, stack.policy):
        return '', {}, f'step_gait is {gait!r}, but the robot runs {stack.policy!r}'
    try:
        return stack.policy, load(stack.policy), None
    except (OSError, ValueError) as error:
        return '', {}, str(error)


class Onboard:
    """Follow the controllers' latched topics; callable from any thread."""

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
                      for topic in (POLICY_TOPIC, STATE_TOPIC, LEGS_TOPIC)]

    def stack(self):
        """Return the Stack of now."""
        with self._lock:
            last = dict(self._last)
        return Stack(*(last.get(topic) if self._node.count_publishers(topic) else None
                       for topic in (POLICY_TOPIC, STATE_TOPIC, LEGS_TOPIC)))
