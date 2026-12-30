"""Test the MCP server with a real MCP client, over a stub Toolbox and over a fake AgentNode."""

import asyncio
import json
import math
from types import SimpleNamespace
import urllib.error
import urllib.request

from builtin_interfaces.msg import Time
from geometry_msgs.msg import PoseStamped, TransformStamped
from golem_agent import tools as tools_module
from golem_agent.interfaces import actions, services
from golem_agent.mcp_server import McpServer
from golem_agent.toolnames import MOTION_TOOLS, TOOLS
from golem_agent.tools import Toolbox
from mcp import ClientSession
from mcp.client.streamable_http import streamablehttp_client
import pytest
from sensor_msgs.msg import CameraInfo, CompressedImage
from std_msgs.msg import String


class _Call:
    """Stand in for a GoalCall."""

    def __init__(self, name):
        """Start as running."""
        self.name, self.ended, self.canceled = name, False, False
        self.feedback = self.result = None
        self.succeeded, self.error = False, ''

    def done(self):
        """Return whether the test has ended it."""
        return self.ended

    def wait(self, _timeout=None):
        """Return done() at once."""
        return self.ended

    def cancel(self):
        """Note the cancel."""
        self.canceled = True


def _image(frame, late, data):
    """Return an image of `frame`, `late` s after second 5."""
    message = CompressedImage(data=data)
    message.header.frame_id = frame
    message.header.stamp = Time(sec=5, nanosec=int(late * 1e9))
    return message


class _Agent:
    """Stand in for an H1-2 AgentNode that records the goals sent."""

    robot = 'h12'
    context = SimpleNamespace(get_domain_id=lambda: 95)

    def __init__(self):
        """Hold a hand pose and a picture."""
        self.action_table, self.service_table = actions('h12'), services('h12')
        hand = PoseStamped()
        hand.pose.position.x, hand.pose.orientation.w = 0.3, 1.0
        self.latest = {'left_hand_pose': hand, 'right_hand_pose': None, 'workspace': None,
                       'robocasa_task_name': None, 'robocasa_task_goal': None,
                       'head_color': _image('color_frame', 0.0, b'jpeg'),
                       'head_depth': _image('depth_frame', 0.03, b'png'),
                       'head_camera_info': CameraInfo(width=640, height=360)}
        self.ages = {}
        self.sent = []
        self.located = True            # whether TF knows where the robot was
        self.asked = []                # the service requests
        self.found = True              # what point_object answers

    def age(self, name):
        """Return the age the test set, else fresh."""
        return self.ages.get(name, 0.1)

    def robot_pose(self):
        """Return no pose."""

    def pose_at(self, frame, stamp):
        """Return a pose that names the TF frame and the time it was asked for."""
        if not self.located:
            return None
        pose = PoseStamped()
        pose.header.frame_id, pose.header.stamp = frame, stamp
        return pose

    def call(self, name, request):
        """Answer a service at once."""
        self.asked.append((name, request))
        response = self.service_table[name].kind.Response(success=self.found, message='so it is')
        response.position.point.x, response.size.z = 1.5, 0.25
        return SimpleNamespace(add_done_callback=lambda done: done(None),
                               result=lambda: response)

    def halt_reason(self):
        """Return that motion is allowed."""

    def silent_streams(self):
        """Return no silent stream."""
        return []

    def available(self):
        """Return one server that is down."""
        return {'step': True, 'sam_segment': False}

    def send_goal(self, name, goal):
        """Record the goal."""
        self.sent.append((name, goal))
        return _Call(name)

    def get_logger(self):
        """Return a logger that takes everything."""
        return SimpleNamespace(error=lambda *_, **__: None)


@pytest.fixture
def served(tmp_path):
    """Yield (agent, toolbox, server) with the server up on a free port."""
    agent = _Agent()
    toolbox = Toolbox(agent, 30.0, tmp_path / 'logs/feedback.md')
    server = McpServer(toolbox, 0, 95)
    yield agent, toolbox, server
    server.stop()


def _talk(server, *calls):
    """Return (the initialize result, the tools, the results of `calls`) of one MCP session."""
    async def session():
        """Run the session."""
        async with streamablehttp_client(server.url) as (read, write, _):
            async with ClientSession(read, write) as client:
                hello = await client.initialize()
                tools = (await client.list_tools()).tools
                return hello, tools, [await client.call_tool(*call) for call in calls]

    return asyncio.run(asyncio.wait_for(session(), 20.0))


def test_lists_every_tool(served):
    """A client sees each tool with its description, its motions marked, and the instructions."""
    hello, tools, _ = _talk(served[2])
    assert 'wait_goal' in hello.instructions
    assert 'Never publish to /lowcmd' in hello.instructions
    assert [tool.name for tool in tools] == list(TOOLS)
    assert all(tool.description for tool in tools)
    assert {t.name for t in tools if not t.annotations.readOnlyHint} == set(MOTION_TOOLS)


def test_starts_and_follows_a_motion(served):
    """A step gets its units right and its number; wait_goal reports running, then the end."""
    agent, toolbox, server = served
    step, wait = _talk(server, ('step', {'left_m': 0.2, 'turn_left_deg': 90.0}),
                       ('wait_goal', {'goal_id': 1, 'seconds': 0.0}))[2]
    (name, goal), = agent.sent
    assert name == 'step' and goal.dy == pytest.approx(0.2)
    assert goal.dyaw == pytest.approx(1.5708, abs=1e-3)
    assert json.loads(step.content[0].text)['goal_id'] == 1
    assert json.loads(wait.content[0].text)['status'] == 'running'
    call = toolbox._goals[1]
    call.ended, call.error = True, 'the server rejected the goal'
    ended = json.loads(_talk(server, ('wait_goal', {'goal_id': 1}))[2][0].content[0].text)
    assert ended == {'goal_id': 1, 'goal': 'step', 'status': 'failed',
                     'error': 'the server rejected the goal'}


def test_a_walk_says_where_it_ended_and_what_is_missing(served):
    """The end of go_to gives the base's pose and the way left in the base's own frame."""
    agent, toolbox, server = served
    _talk(server, ('go_to', {'x': 2.0, 'y': 1.0, 'heading_deg': -175.0}))
    toolbox._goals[1].ended = toolbox._goals[1].succeeded = True
    stopped = TransformStamped()
    stopped.transform.translation.x, stopped.transform.translation.y = 2.0, 0.6
    stopped.transform.rotation.z = stopped.transform.rotation.w = math.sqrt(0.5)
    agent.robot_pose = lambda: stopped
    ended = json.loads(_talk(server, ('wait_goal', {'goal_id': 1}))[2][0].content[0].text)
    assert ended['pose_map'] == {'x': 2.0, 'y': 0.6, 'heading_deg': 90.0}
    assert ended['still_missing'] == {'forward_m': 0.4, 'left_m': 0.0, 'turn_left_deg': 95.0}


def test_says_why_a_walk_was_stopped(served):
    """A walk the workspace node stopped ends with its reason, which Nav2's result lacks."""
    agent, toolbox, server = served
    _talk(server, ('go_to', {'x': 1.0, 'y': 0.0, 'heading_deg': 0.0}))
    toolbox._goals[1].ended, agent.drive_stopped = True, 'an arm is over something'
    ended = json.loads(_talk(server, ('wait_goal', {'goal_id': 1}))[2][0].content[0].text)
    assert ended['status'] == 'failed' and ended['error'] == 'an arm is over something'


def test_leaves_the_arm_to_the_skill(served):
    """No choice of the schema is empty, and arm 'auto' reaches the skill as its empty string."""
    tools = _talk(served[2], ('grasp', {'target_object': 'mug'}),
                  ('grasp', {'target_object': 'mug', 'arm': 'left'}))[1]
    for tool in tools:
        for field in tool.inputSchema['properties'].values():
            assert '' not in field.get('enum', [])
    assert [goal.arm for _, goal in served[0].sent] == ['', 'left']
    assert all(goal.timeout.sec == 300 for _, goal in served[0].sent)


def test_places_what_the_hand_holds(served):
    """By default place sets down; a drop height reaches the skill, a wild one is refused."""
    down, drop, wild = _talk(
        served[2], ('place', {'place_target': 'blue block'}),
        ('place', {'place_target': 'bowl', 'drop_height_m': 0.1}),
        ('place', {'place_target': 'bowl', 'drop_height_m': 2.0}))[2]
    assert not down.isError and not drop.isError and wild.isError
    assert [name for name, _ in served[0].sent] == ['place', 'place']
    assert [goal.height for _, goal in served[0].sent] == pytest.approx([0.0, 0.1])


def test_pushes_with_a_wrench_in_a_named_frame(served):
    """The frame, the wrench and the hold time reach the skill; without a frame it is an error."""
    push, bare = _talk(
        served[2], ('apply_wrench', {'arm': 'right', 'frame': 'pelvis', 'force_n': [10, 0, -5],
                                     'hold_sec': 1.5}),
        ('apply_wrench', {'arm': 'right', 'force_n': [10, 0, 0]}))[2]
    assert not push.isError and bare.isError
    (name, goal), = served[0].sent
    assert (name, goal.arm, goal.wrench.header.frame_id) == ('apply_wrench', 'right', 'pelvis')
    force = goal.wrench.wrench.force
    assert (force.x, force.y, force.z) == (10.0, 0.0, -5.0)
    assert goal.hold_time.sec == 1 and goal.hold_time.nanosec == 500000000
    assert goal.max_way == pytest.approx(0.05)


def test_moves_a_hand_from_where_it_is(served):
    """move_hand adds to the measured pose and leaves the other hand without a target."""
    agent = served[0]
    _talk(served[2], ('move_hand', {'arm': 'left', 'up_m': 0.05}))
    (name, goal), = agent.sent
    assert name == 'grasp_frame_target' and goal.right.header.frame_id == ''
    assert (goal.left.pose.position.x, goal.left.pose.position.z) == (0.3, 0.05)
    assert goal.timeout.sec > 0


def test_tells_the_robocasa_task(served):
    """The tool gives the sim's task name and instruction, and refuses where no sim says any."""
    latest = served[0].latest
    missing, = _talk(served[2], ('get_robocasa_task', {}))[2]
    assert missing.isError and 'no RoboCasa task' in missing.content[0].text
    latest['robocasa_task_name'] = String(data='OpenFridge')
    latest['robocasa_task_goal'] = String(data='Open the fridge.')
    told, = _talk(served[2], ('get_robocasa_task', {}))[2]
    assert json.loads(told.content[0].text) == {'name': 'OpenFridge',
                                                'instruction': 'Open the fridge.'}


def test_keeps_feedback_in_a_file(served, tmp_path):
    """Each remark is appended with the robot and the domain; an empty or huge one is refused."""
    first, second, empty, huge = _talk(
        served[2], ('give_feedback', {'text': 'look was dark'}),
        ('give_feedback', {'text': 'no tool opens a door'}), ('give_feedback', {'text': ' '}),
        ('give_feedback', {'text': 'x' * 5000}))[2]
    assert not first.isError and not second.isError and empty.isError and huge.isError
    written = (tmp_path / 'logs/feedback.md').read_text()
    assert written.index('look was dark') < written.index('no tool opens a door')
    assert written.count('h12, domain 95, policy unknown') == 2 and 'xxx' not in written


def test_answers_a_refusal_as_an_error(served):
    """A motion without a distance, a bad argument and an old picture are errors that say why."""
    agent = served[0]
    agent.ages['head_color'] = 9.0
    answers = _talk(served[2], ('step', {}), ('move_hand', {'arm': 'middle', 'up_m': 0.1}),
                    ('move_hand', {'arm': 'right', 'up_m': 0.1}), ('look', {}),
                    ('wait_goal', {'goal_id': 7}))[2]
    assert all(answer.isError for answer in answers)
    for answer, word in zip(answers, ('no distance', 'left', 'no measured pose', 'stopped',
                                      'no goal 7')):
        assert word in answer.content[0].text
    assert agent.sent == []


def test_shows_pictures_and_state(served):
    """The tool look returns an image; get_state is JSON and names what is down."""
    look, state = _talk(served[2], ('look', {}), ('get_state', {}))[2]
    assert [part.type for part in look.content] == ['text', 'image']
    assert look.content[1].mimeType == 'image/jpeg'
    state = json.loads(state.content[0].text)
    assert state['unavailable'] == ['sam_segment'] and state['may_move'] == 'yes'
    assert state['hands']['left']['position'] == [0.3, 0.0, 0.0]


def test_points_at_an_object_in_a_picture_it_was_shown(served):
    """The request holds that picture, its depth and the poses then, not what came since."""
    agent, toolbox, server = served
    look, = _talk(server, ('look', {}))[2]
    assert 'frame_id 1, 640 x 360 pixels' in look.content[0].text
    agent.latest['head_color'] = _image('color_frame', 2.0, b'newer')
    agent.latest['head_depth'] = _image('depth_frame', 2.0, b'newer')
    toolbox.look()
    told, = _talk(server, ('point_at', {'frame_id': 1, 'name': 'left mug',
                                        'box': [10, 20, 30.5, 40]}))[2]
    (name, request), = agent.asked
    assert name == 'point_object' and request.name == 'left mug' and request.camera == 'head'
    assert bytes(request.image.data) == b'jpeg' and bytes(request.depth.data) == b'png'
    assert request.camera_info.width == 640 and not request.surface
    assert list(request.box) == [10.0, 20.0, 30.5, 40.0]
    # the depth names the head camera's optical frame; both poses are at the picture's stamp
    assert [(p.header.frame_id, p.header.stamp.sec, p.header.stamp.nanosec)
            for p in (request.camera_pose, request.pelvis_pose)] == [
                ('depth_frame', 5, 0), ('pelvis', 5, 0)]
    assert json.loads(told.content[0].text) == {
        'message': 'so it is', 'position': [1.5, 0.0, 0.0], 'size': [0.0, 0.0, 0.25]}
    assert agent.sent == []


def test_points_at_nothing_it_cannot_place(served, monkeypatch):
    """No such picture, no box, no depth, no pose or the skills' own no: an error that says why."""
    agent, toolbox, server = served
    monkeypatch.setattr(tools_module, 'FRAME_WAIT_SEC', 0.0)
    toolbox.look()
    agent.latest['head_depth'] = _image('depth_frame', 0.2, b'png')
    toolbox.look()
    agent.latest['head_depth'] = _image('depth_frame', 0.0, b'png')
    agent.located = False
    toolbox.look()
    agent.found = False
    box = {'name': 'mug', 'box': [1, 2, 3, 4]}
    answers = _talk(server, ('point_at', {'frame_id': 9, **box}),
                    ('point_at', {'frame_id': 1, 'name': 'mug', 'box': [1, 2, 3]}),
                    ('point_at', {'frame_id': 2, **box}), ('point_at', {'frame_id': 3, **box}),
                    ('point_at', {'frame_id': 1, **box}))[2]
    for answer, word in zip(answers, ('no picture 9', 'x1, y1', 'look again', 'look again',
                                      'so it is')):
        assert answer.isError and word in answer.content[0].text
    assert len(agent.asked) == 1
    for _ in range(tools_module.FRAMES_KEPT):
        toolbox.look()
    with pytest.raises(tools_module.Refused, match='no picture 1'):
        toolbox.point_at(1, **box)


def test_places_on_a_free_spot(served):
    """The spot is pointed at as a surface, and place reads it by its name."""
    agent, _, server = served
    spot, place = _talk(
        server, ('look', {}),
        ('point_at', {'frame_id': 1, 'name': 'free corner', 'box': [1, 2, 3, 4],
                      'surface': True}),
        ('place', {'place_target': 'free corner', 'on_surface': True}))[2][1:]
    assert agent.asked[0][1].surface and 'size' not in json.loads(spot.content[0].text)
    assert not place.isError and agent.sent[0][1].use_pointing


def test_lease_cancels_a_motion_nobody_follows():
    """Without a tool call for the lease the motion is canceled; a running tool holds it."""
    toolbox = Toolbox(_Agent(), 10.0, None)
    with toolbox.in_use():
        toolbox.step(forward_m=0.1)
        toolbox._last_call -= 60.0
        toolbox.watch_lease()
        assert not toolbox._motion.canceled
    toolbox.watch_lease()
    assert not toolbox._motion.canceled
    toolbox._last_call -= 60.0
    toolbox.watch_lease()
    assert toolbox._motion.canceled
    with pytest.raises(ValueError):
        Toolbox(_Agent(), 0.0, None)


def test_refuses_web_pages_and_a_taken_port(served):
    """A foreign Origin or Host is refused, and so is a second server on the port."""
    server = served[2]
    for header in ({'Origin': 'http://evil.example'}, {'Host': 'evil.example'}):
        request = urllib.request.Request(
            server.url, b'{"jsonrpc":"2.0","id":1,"method":"ping"}',
            {'Content-Type': 'application/json',
             'Accept': 'application/json, text/event-stream', **header})
        with pytest.raises(urllib.error.HTTPError) as refused:
            urllib.request.urlopen(request, timeout=5.0)
        assert refused.value.code in (403, 421)
    with pytest.raises(OSError, match='cannot use port'):
        McpServer(served[1], server.port)
