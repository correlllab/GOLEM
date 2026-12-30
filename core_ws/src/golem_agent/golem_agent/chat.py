"""
Let an operator talk to the terminal agent over ROS: text in, its answers and tool calls out.

    ros2 topic pub --once /agent/prompt std_msgs/msg/String "{data: 'what do you see?'}"
    ros2 topic echo /agent/log --qos-durability transient_local

One prompt is one turn: scripts/golem_cli.sh starts the agent, which goes on with the
conversation of the turns before. The agent reaches the robot through the MCP server of the
agent node (node.py) alone, on this computer.

- sub /agent/prompt (std_msgs/String): what the operator says. SAFETY: one that comes during a
  turn is refused and logged, not kept, so that a repeated message is not carried out later.
- pub /agent/log (std_msgs/String, the last LOG_KEPT latched): JSON {"kind", "text"}; kind is
  prompt, text (the agent's words), tool, result, warning, error or note. An entry with pictures
  has also "pictures", their ids
- pub /agent/picture (sensor_msgs/CompressedImage, the last PICTURES_KEPT latched): every picture
  a tool returned to the agent, unchanged; header.frame_id is its id, not a frame
- pub /agent/state (std_msgs/String, latched): idle, working or stopping
- pub /agent/model (std_msgs/String, latched): the model that runs, as the agent names it, and
  its effort; the model is not known before the first prompt
- srv /agent/stop (std_srvs/Trigger): end the turn, then cancel the motion the agent started and
  wait until it has ended. SAFETY: not an emergency stop: a skill takes seconds to end.

ROS parameters: agent (claude), mcp_port (the agent node's).
"""

import base64
import json
import os
from pathlib import Path
import signal
import subprocess
import threading
import time
import uuid

from ament_index_python.packages import get_package_prefix
import rclpy
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from std_srvs.srv import Trigger

# the agents whose output parse() reads
AGENTS = ('claude',)
# what golem_cli.sh puts before a warning; its other lines are errors
WARNING = 'golem_cli.sh: warning: '
# how hard the agent thinks before it acts (claude's --effort). Set here, as the agent does not
# report the one it would choose itself
EFFORT = 'medium'
# lines a late subscriber still gets
LOG_KEPT = 200
# characters of a tool's result that are logged; the agent gets all of them
RESULT_SHOWN = 600
# the same for a result with a picture, which says the rest
CAPTION_SHOWN = 160
# pictures a late subscriber still gets; few, as each can have some 100 kB
PICTURES_KEPT = 10
# bytes of a picture that is still sent on; a larger one is only named
PICTURE_MAX = 2_000_000
# s the agent may take to end after SIGTERM before it is killed
KILL_AFTER_SEC = 3.0
# s of wall time /agent/stop waits for the motion to end; a skill can need 10 s
STOP_SEC = 15.0
# s between looks at the motion, and the looks in a row that must find none. SAFETY: more than
# one, as a tool call that was on its way when the turn ended can still start a motion
STOP_LOOK_SEC = 0.3
STOP_LOOKS = 3


def _picture(part):
    """Return (format, bytes) of a tool result's image part, or None if it cannot be sent on."""
    source = part.get('source')
    if part.get('type') != 'image' or not isinstance(source, dict):
        return None
    kind, _, form = str(source.get('media_type')).partition('/')
    try:
        data = base64.b64decode(source.get('data') or '', validate=True)
    except (TypeError, ValueError):
        return None
    return (form, data) if kind == 'image' and form and 0 < len(data) <= PICTURE_MAX else None


def _shown(content, tool=''):
    """
    Return (short text, [(format, bytes)]) of a tool result's content.

    With a picture the text is one line that begins with the tool's name.
    """
    if isinstance(content, str):
        content = [{'type': 'text', 'text': content}]
    texts, pictures = [], []
    for part in content or []:
        picture = _picture(part)
        if picture:
            pictures.append(picture)
        else:
            texts.append(part.get('text', '') if part.get('type') == 'text'
                         else f"[{part.get('type', 'unknown')}]")
    text, limit = '\n'.join(texts), RESULT_SHOWN
    if pictures:
        text, limit = ' '.join(f'{tool or "picture"}: {text}'.split()), CAPTION_SHOWN
    return (text if len(text) <= limit else text[:limit] + ' ...'), pictures


def parse(line, calls=None):
    """
    Return (conversation id or None, [(kind, text)]) of one line of claude's stream-json.

    A result with pictures is (kind, text, [(format, bytes)]). calls: the turn's tool calls, id ->
    name, which this keeps so that a later line's result can name its tool.

    A line that is not JSON is a warning of the script (WARNING), or else an error message of the
    agent or the script. The id comes with the agent's own events, so a turn that never reached
    the model does not change it. The kind model names the model that runs or answered; it is no
    entry of the log.
    """
    calls = {} if calls is None else calls
    try:
        event = json.loads(line)
    except ValueError:
        event = None
    if not isinstance(event, dict):
        text = line.strip()
        if text.startswith(WARNING):
            return None, [('warning', text[len(WARNING):])]
        return None, [('error', text)] if text else []
    kind, out = event.get('type'), []
    message = event.get('message') if kind == 'assistant' else event
    model = message.get('model') if isinstance(message, dict) else None
    # an error that the agent words itself comes from the model '<synthetic>'
    if kind in ('system', 'assistant') and model and not model.startswith('<'):
        out.append(('model', model))
    if kind in ('assistant', 'user'):
        content = event.get('message', {}).get('content')
        for part in content if isinstance(content, list) else []:
            if part.get('type') == 'text' and kind == 'assistant':
                out.append(('text', part['text']))
            elif part.get('type') == 'tool_use':
                name = calls[part.get('id')] = part['name'].rpartition('__')[2]
                arguments = ', '.join(f'{k}={v}' for k, v in part.get('input', {}).items())
                out.append(('tool', f'{name}({arguments})'))
            elif part.get('type') == 'tool_result':
                text, pictures = _shown(part.get('content'), calls.get(part.get('tool_use_id')))
                entry = ('error' if part.get('is_error') else 'result', text)
                out.append((*entry, pictures) if pictures else entry)
    elif kind == 'result' and event.get('is_error'):
        errors = event.get('errors') or [event.get('result') or event.get('subtype', 'failed')]
        out.append(('error', '; '.join(str(error) for error in errors)))
    return event.get('session_id') if kind == 'assistant' else None, out


class Chat(Node):
    """Run one turn of the agent at a time (the module docstring)."""

    def __init__(self, **kwargs):
        """Offer the topics and the stop; kwargs go to rclpy's Node. ValueError: unknown agent."""
        super().__init__('agent_chat', **kwargs)
        self.agent = self.declare_parameter('agent', 'claude').value
        if self.agent not in AGENTS:
            raise ValueError(f'agent {self.agent!r} is not supported yet; known: {list(AGENTS)}')
        self._port = self.declare_parameter('mcp_port', 8765).value
        self._script = Path(get_package_prefix('golem_agent'), 'lib', 'golem_agent',
                            'golem_cli.sh')
        self._lock = threading.Lock()
        self._process = None       # the running agent
        self._turn = None          # the thread that reads it
        self._stopping = False
        self._session = None       # the conversation's id, None before the first answer
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        kept = QoSProfile(depth=LOG_KEPT, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self._log = self.create_publisher(String, '/agent/log', kept)
        self._pictures = self.create_publisher(
            CompressedImage, '/agent/picture',
            QoSProfile(depth=PICTURES_KEPT, durability=DurabilityPolicy.TRANSIENT_LOCAL))
        self._state = self.create_publisher(String, '/agent/state', latched)
        self._model = self.create_publisher(String, '/agent/model', latched)
        self.create_subscription(String, '/agent/prompt', self._on_prompt, 10)
        # groups of their own: the stop waits, and the answers it waits for must come through
        self._cancel = self.create_client(Trigger, '/agent/cancel_motion',
                                          callback_group=MutuallyExclusiveCallbackGroup())
        self.create_service(Trigger, '/agent/stop', self._on_stop,
                            callback_group=MutuallyExclusiveCallbackGroup())
        self._state.publish(String(data='idle'))
        self._model.publish(String(data=f'model known after a prompt, {EFFORT} effort'))
        self.say('note', f'{self.agent} is ready')

    def say(self, kind, text, pictures=()):
        """Publish one entry of the log with its pictures, (format, bytes), and print its text."""
        entry = {'kind': kind, 'text': text}
        for form, data in pictures:
            message = CompressedImage(format=form, data=data)
            message.header.stamp = self.get_clock().now().to_msg()
            # unique, as RViz outlives this node
            message.header.frame_id = uuid.uuid4().hex
            entry.setdefault('pictures', []).append(message.header.frame_id)
            self._pictures.publish(message)
        self._log.publish(String(data=json.dumps(entry)))
        self.get_logger().info(f'{kind}: {text}')

    def command(self):
        """Return the command line of one turn; the prompt goes to its standard input."""
        # --unattended: nobody is there to answer a question, on the real robot either.
        # SAFETY: the operator's checks are the estop, /agent/stop and the agent node's own
        command = ['bash', str(self._script), self.agent, '--unattended',
                   '-p', '--output-format', 'stream-json', '--verbose', '--effort', EFFORT]
        return command + (['--resume', self._session] if self._session else [])

    def _on_prompt(self, message):
        """Start a turn with the operator's text, unless one runs."""
        text = message.data.strip()
        if not text:
            return
        with self._lock:
            if self._stopping or self._turn is not None:
                refused = True
            else:
                refused = False
                self._turn = threading.Thread(target=self._run, args=(text,), daemon=True)
        if refused:
            self.say('error', f'not sent, the agent is still working; stop it or wait: {text}')
            return
        self.say('prompt', text)
        self._state.publish(String(data='working'))
        self._turn.start()

    def _run(self, text):
        """Run one turn to its end on a thread of its own."""
        try:
            with self._lock:
                if self._stopping:
                    return
                # a session of its own, so that the whole group can be ended
                process = self._process = subprocess.Popen(
                    self.command(), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT, text=True, errors='replace',
                    start_new_session=True,
                    env={**os.environ, 'GOLEM_MCP_PORT': str(self._port)})
            try:
                process.stdin.write(text)
                process.stdin.close()
            except BrokenPipeError:
                pass    # it ended at once; its output says why
            calls = {}
            for line in process.stdout:
                session, entries = parse(line, calls)
                self._session = session or self._session
                for entry in entries:
                    if entry[0] == 'model':
                        self._model.publish(String(data=f'{entry[1]}, {EFFORT} effort'))
                    else:
                        self.say(*entry)
            code = process.wait()
            if code and not self._stopping:
                self.say('error', f'{self.agent} ended with status {code}')
        except Exception as error:
            self.say('error', f'the turn failed: {error}')
        finally:
            with self._lock:
                self._process = self._turn = None
                stopping = self._stopping
            if not stopping:
                self._state.publish(String(data='idle'))

    def end_turn(self):
        """End the running turn, if any, and return once the agent is gone."""
        with self._lock:
            process, turn = self._process, self._turn
        if process is not None:
            for number, seconds in ((signal.SIGTERM, KILL_AFTER_SEC), (signal.SIGKILL, None)):
                try:
                    os.killpg(process.pid, number)
                    process.wait(seconds)
                    break
                except ProcessLookupError:
                    break
                except subprocess.TimeoutExpired:
                    continue
        if turn is not None and turn.ident is not None:
            turn.join(KILL_AFTER_SEC)

    def _cancel_motion(self):
        """Cancel the agent's motion; return why it may still run, or None once it has ended."""
        end, quiet, last = time.monotonic() + STOP_SEC, 0, 'the agent node does not answer'
        while time.monotonic() < end:
            if self._cancel.service_is_ready():
                answered = threading.Event()
                future = self._cancel.call_async(Trigger.Request())
                future.add_done_callback(lambda _: answered.set())
                if answered.wait(1.0) and future.result() is not None:
                    last = future.result().message
                    quiet = quiet + 1 if future.result().success else 0
                    if quiet >= STOP_LOOKS:
                        return None
            time.sleep(STOP_LOOK_SEC)
        return last

    def _on_stop(self, _request, response):
        """End the turn first, so that the agent starts nothing new, then cancel its motion."""
        with self._lock:
            self._stopping = True
        self._state.publish(String(data='stopping'))
        try:
            self.end_turn()
            reason = self._cancel_motion()
        finally:
            with self._lock:
                self._stopping = False
            self._state.publish(String(data='idle'))
        response.success = reason is None
        response.message = ('the agent has stopped and nothing it started is moving'
                            if reason is None else
                            f'the agent has stopped, but the robot may still move: {reason}')
        self.say('note' if response.success else 'error', response.message)
        return response


def main(args=None):
    """Run the chat until SIGINT or SIGTERM, then end the turn; the agent node ends its motion."""
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    stop = threading.Event()
    for number in (signal.SIGINT, signal.SIGTERM):
        signal.signal(number, lambda *_: stop.set())
    try:
        node = Chat()
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.1)
        node.end_turn()
    except ExternalShutdownException:
        pass
    finally:
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
