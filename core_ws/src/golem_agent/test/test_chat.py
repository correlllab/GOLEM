"""Test the chat node with a stand-in for golem_cli.sh and the agent node."""

import base64
import json
import threading
import time

from golem_agent import chat
import pytest
import rclpy
from rclpy.executors import MultiThreadedExecutor
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from sensor_msgs.msg import CompressedImage
from std_msgs.msg import String
from std_srvs.srv import Trigger

# answers with its prompt and arguments; the prompt 'long' runs until it is ended
STAND_IN = """#!/bin/bash
text=$(cat)
echo '{"type":"system","subtype":"init","model":"claude-x"}'
say() { printf '{"type":"assistant","session_id":"s1","message":{"content":[%s]}}\\n' "$1"; }
say "{\\"type\\":\\"text\\",\\"text\\":\\"$text|$*\\"}"
[ "$text" != long ] || sleep 60
[ "$text" != look ] || {
say '{"type":"tool_use","id":"t1","name":"mcp__golem__look","input":{"camera":"head"}}'
echo '{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"t1","content":[
{"type":"text","text":"head camera, 0.1 s old"},{"type":"image","source":{"type":"base64",
"media_type":"image/jpeg","data":"/9j/AAEC"}}]}]}}' | tr -d '\\n'; echo; }
[ "$text" != fail ] || { echo 'not logged in'; exit 1; }
"""


def _until(done, timeout=10.0):
    """Wait up to `timeout` s for done(); return it."""
    end = time.monotonic() + timeout
    while not done() and time.monotonic() < end:
        time.sleep(0.01)
    return done()


@pytest.fixture
def talk(tmp_path):
    """Yield (chat node, operator node, log entries, states, motion looks still to answer busy)."""
    rclpy.init()
    script = tmp_path / 'cli.sh'
    script.write_text(STAND_IN)
    node, operator = chat.Chat(), rclpy.create_node('operator')
    node._script = script
    log, states, busy = [], [], []
    latched = QoSProfile(depth=200, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    operator.create_subscription(
        String, '/agent/log', lambda m: log.append(tuple(json.loads(m.data).values())), latched)
    operator.create_subscription(
        String, '/agent/state', lambda m: states.append(m.data), latched)

    def cancel(_request, response):
        """Answer as the agent node: busy while looks are left."""
        response.success = not busy
        response.message = busy.pop() if busy else 'nothing'
        return response

    operator.create_service(Trigger, '/agent/cancel_motion', cancel)
    executor = MultiThreadedExecutor(num_threads=6)
    executor.add_node(node)
    executor.add_node(operator)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()
    prompts = operator.create_publisher(String, '/agent/prompt', 10)
    operator.say = lambda text: prompts.publish(String(data=text))
    try:
        assert _until(lambda: prompts.get_subscription_count() == 1 and states == ['idle'])
        yield node, operator, log, states, busy
    finally:
        node.end_turn()
        executor.shutdown()
        thread.join(5.0)
        node.destroy_node()
        operator.destroy_node()
        rclpy.try_shutdown()


def _texts(log, kind):
    """Return the texts of the log's entries of one kind."""
    return [text for found, text in log if found == kind]


def test_a_prompt_is_a_turn_of_one_conversation(talk):
    """The text goes to the agent as it is, and the next turn resumes the conversation."""
    _, operator, log, states, _ = talk
    operator.say('--help $(id)')
    assert _until(lambda: states[-1] == 'idle' and len(_texts(log, 'text')) == 1)
    first = _texts(log, 'text')[0]
    assert first.startswith('--help $(id)|claude --unattended -p') and '--resume' not in first
    operator.say('again')
    assert _until(lambda: len(_texts(log, 'text')) == 2)
    assert _texts(log, 'text')[1].endswith('--resume s1')


def test_says_the_model_and_the_effort_it_runs(talk):
    """The effort shown is the one passed to the agent; the model is the one the agent reports."""
    _, operator, log, _, _ = talk
    models = []
    latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    operator.create_subscription(
        String, '/agent/model', lambda m: models.append(m.data), latched)
    assert _until(lambda: models == [f'model known after a prompt, {chat.EFFORT} effort'])
    operator.say('hello')
    assert _until(lambda: _texts(log, 'text') and len(models) == 2)
    assert models[1] == f'claude-x, {chat.EFFORT} effort'
    assert f'--effort {chat.EFFORT}' in _texts(log, 'text')[0]
    assert not _texts(log, 'model')


def test_a_failed_turn_says_why(talk):
    """What the agent prints without JSON and its exit status reach the operator."""
    _, operator, log, states, _ = talk
    operator.say('fail')
    assert _until(lambda: len(_texts(log, 'error')) == 2 and states[-1] == 'idle')
    assert _texts(log, 'error') == ['not logged in', 'claude ended with status 1']


def test_stop_ends_the_turn_before_the_motion(talk):
    """
    A prompt during a turn is refused; a stop kills the agent, then waits for the motion's end.

    SAFETY: the agent must be gone before the cancel, or it could start the next motion.
    """
    node, operator, log, states, busy = talk
    operator.say('long')
    assert _until(lambda: _texts(log, 'text'))
    process = node._process
    operator.say('more')
    assert _until(lambda: any('not sent' in text for text in _texts(log, 'error')))
    busy.extend(['step is being canceled'] * 2)
    client = operator.create_client(Trigger, '/agent/stop')
    assert client.wait_for_service(5.0)
    future = client.call_async(Trigger.Request())
    assert _until(future.done)
    assert future.result().success and not busy
    assert process.poll() is not None
    assert _until(lambda: states[-1] == 'idle') and 'stopping' in states
    operator.say('next')
    assert _until(lambda: len(_texts(log, 'text')) == 2)


def test_a_motion_that_does_not_end_is_said(talk, monkeypatch):
    """SAFETY: a stop that cannot confirm the motion's end says the robot may still move."""
    _, operator, _, _, busy = talk
    monkeypatch.setattr(chat, 'STOP_SEC', 1.0)
    busy.extend(['grasp is being canceled'] * 50)
    client = operator.create_client(Trigger, '/agent/stop')
    assert client.wait_for_service(5.0)
    future = client.call_async(Trigger.Request())
    assert _until(future.done)
    assert not future.result().success and 'grasp is being canceled' in future.result().message


def test_parses_claudes_events():
    """Tool calls and results become short lines; a picture is named and an error is an error."""
    def line(kind, *content):
        """Return one stream-json line."""
        return json.dumps({'type': kind, 'session_id': 's', 'message': {'content': content}})

    assert chat.parse(line('assistant', {'type': 'tool_use', 'name': 'mcp__golem__step',
                                         'input': {'forward_m': 0.2}})) == \
        ('s', [('tool', 'step(forward_m=0.2)')])
    assert chat.parse(line('user', {'type': 'tool_result', 'content': [
        {'type': 'text', 'text': 'head'}, {'type': 'image'}]})) == \
        (None, [('result', 'head\n[image]')])
    assert chat.parse(line('user', {'type': 'tool_result', 'is_error': True,
                                    'content': 'no'})) == (None, [('error', 'no')])
    assert chat.parse('{"type":"result","is_error":true,"session_id":"x","errors":["gone"]}') == \
        (None, [('error', 'gone')])
    assert chat.parse('{"type":"system","subtype":"init","model":"claude-x"}') == \
        (None, [('model', 'claude-x')])
    for model, entries in (('claude-y', [('model', 'claude-y')]), ('<synthetic>', [])):
        assert chat.parse(json.dumps({'type': 'assistant', 'session_id': 's', 'message': {
            'model': model, 'content': []}})) == ('s', entries)
    assert chat.parse(f'{chat.WARNING}DOMAIN 0\n') == (None, [('warning', 'DOMAIN 0')])
    assert chat.parse('golem_cli.sh: no node\n') == \
        (None, [('error', 'golem_cli.sh: no node')])
    assert chat.parse('{"type":"system"}\n') == (None, []) == chat.parse('\n')


def test_a_picture_goes_out_beside_its_entry(talk):
    """The picture has a topic of its own; the log has one line and the picture's id."""
    _, operator, _, states, _ = talk
    pictures, entries = [], []
    latched = QoSProfile(depth=10, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    operator.create_subscription(CompressedImage, '/agent/picture', pictures.append, latched)
    operator.create_subscription(
        String, '/agent/log', lambda m: entries.append(json.loads(m.data)), latched)
    operator.say('look')
    assert _until(lambda: pictures and any('pictures' in entry for entry in entries))
    entry = next(entry for entry in entries if 'pictures' in entry)
    assert entry == {'kind': 'result', 'text': 'look: head camera, 0.1 s old',
                     'pictures': [pictures[0].header.frame_id]}
    assert pictures[0].format == 'jpeg'
    assert bytes(pictures[0].data) == base64.b64decode('/9j/AAEC')
    assert _until(lambda: states[-1] == 'idle')


def test_any_tools_pictures_shrink_its_result_to_a_line():
    """Several pictures and a long text fit too; one that cannot be read or is huge is named."""
    def result(*parts, tool='t1'):
        """Return the entries of one result with these image data and texts."""
        content = [{'type': 'text', 'text': part} if isinstance(part, str) else
                   {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png',
                                                'data': part[0]}} for part in parts]
        return chat.parse(json.dumps({'type': 'user', 'message': {'content': [
            {'type': 'tool_result', 'tool_use_id': tool, 'content': content}]}}),
            {'t1': 'grasp'})[1]

    good = base64.b64encode(b'png').decode()
    assert result('{"a":\n 1}', [good], [good]) == \
        [('result', 'grasp: {"a": 1}', [('png', b'png')] * 2)]
    text = result('x' * 500, [good])[0][1]
    assert len(text) < 200 and text.endswith(' ...')
    assert result([good], tool='t2') == [('result', 'picture:', [('png', b'png')])]
    huge = base64.b64encode(bytes(chat.PICTURE_MAX + 1)).decode()
    for bad in ('%%%', '', None, 5, huge):
        assert result('seen', [bad]) == [('result', 'seen\n[image]')]


def test_refuses_an_agent_it_cannot_read():
    """An agent other than Claude is refused with a clear message."""
    rclpy.init()
    try:
        with pytest.raises(ValueError, match='not supported yet'):
            chat.Chat(parameter_overrides=[Parameter('agent', value='codex')])
    finally:
        rclpy.try_shutdown()
