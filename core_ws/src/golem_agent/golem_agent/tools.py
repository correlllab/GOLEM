"""
Turn AgentNode into the tools a language model calls (mcp_server.py serves them).

A method listed in toolnames.py is a tool: its docstring and its arguments are what the model
reads. A motion returns its goal's number at once, as it can take minutes, and wait_goal follows
it.

SAFETY: a tool sends nothing AgentNode would refuse. A motion that a tool started is also
canceled once no tool has been called for `lease` s: whoever started it is gone.
"""

from collections import OrderedDict
import contextlib
from dataclasses import dataclass
import math
import threading
import time
from typing import Literal

from builtin_interfaces.msg import Time
from custom_ros_messages.srv import PointObject
from geometry_msgs.msg import PoseStamped, WrenchStamped
from golem_slam.workspace import WorkspaceState
from rclpy.duration import Duration
from rosidl_runtime_py import message_to_ordereddict

from . import topics
from .annotate import AXIS_M, draw, find_mark, pose_matrix
from .goals import Refused
from .interfaces import FRAMES, NAV2_GOALS

Arm = Literal['left', 'right']
# auto: the skill takes the closer one, or for place the one that holds; no empty string, which
# Gemini refuses in a list of choices
AutoArm = Literal['left', 'right', 'auto']
Camera = Literal['head', 'left_hand', 'right_hand']
Frame = Literal['left_grasp_frame', 'right_grasp_frame', 'pelvis', 'base_footprint', 'map']

# s of wall time: the longest wait_goal holds its answer, below every terminal agent's own
# timeout of a tool call
WAIT_MAX_SEC = 20.0
# s of wall time a camera frame may be old
FRAME_MAX_AGE_SEC = 2.0
# s: the widest gap between a picture's stamp and its depth's, as in golem_skills
DEPTH_MAX_SKEW_SEC = 0.05
# s of wall time look waits for a picture's depth and for where the robot stood then
FRAME_WAIT_SEC = 1.0
# pictures point_at can still be asked about
FRAMES_KEPT = 8
# s of wall time /Odometry may be silent before a remembered place is no longer converted
ODOMETRY_MAX_AGE_SEC = 1.0
# s of wall time a hand's service may take
HAND_CALL_SEC = 15.0
# s one hand move may take
HAND_MOVE_SEC = 15.0
# s: what a push may take besides holding the force, and the longest it may hold it
PUSH_SEC = 60.0
PUSH_HOLD_MAX_SEC = 30.0
# m: the highest a tool lets place drop an object from
DROP_MAX_M = 0.3
# characters one give_feedback entry may have, and bytes at which the file takes no more
FEEDBACK_MAX_CHARS = 4000
FEEDBACK_FILE_MAX = 1_000_000
# s of wall time a topic may be listened to
LISTEN_MAX_SEC = 10.0
# ended goals wait_goal can still be asked for
GOALS_KEPT = 50


@dataclass
class Shown:
    """Hold a picture `look` returned, with what turns its pixels into places."""

    camera: str
    color: object
    info: object
    # None each when it did not come in time: then nothing can be pointed at in the picture
    depth: object = None
    camera_pose: object = None
    pelvis_pose: object = None


def stamp_sec(message):
    """Return the header stamp of `message` in s."""
    return message.header.stamp.sec + message.header.stamp.nanosec * 1e-9


def yaw_deg(rotation):
    """Return the heading (deg, counter-clockwise from +x) of a level Quaternion."""
    return math.degrees(2.0 * math.atan2(rotation.z, rotation.w))


def _key(name):
    """Return an object's name as it is compared: lower-case, single-spaced."""
    return ' '.join(name.lower().split())


def _matrix(stamped):
    """Return a PoseStamped's 4x4 pose in its frame."""
    return pose_matrix(stamped.pose.position, stamped.pose.orientation)


def _rounded(vector):
    """Return a vector as a list of three decimals."""
    return [round(float(v), 3) + 0.0 for v in vector]


def pose_2d(transform):
    """Return a level Transform as the tools give a pose: x, y (m) and heading_deg."""
    return {'x': round(transform.translation.x, 3), 'y': round(transform.translation.y, 3),
            'heading_deg': round(yaw_deg(transform.rotation), 1)}


class Toolbox:
    """Hold the tools and the goals they started; tools are callable from any thread."""

    def __init__(self, agent, lease, feedback_file):
        """
        Serve AgentNode `agent`; give_feedback appends to the Path feedback_file.

        lease (s) is the module docstring's, ValueError if not > 0.
        """
        if not lease > 0.0:
            raise ValueError('mcp_lease_sec must be positive')
        self._agent = agent
        self._lease = lease
        self._feedback_file = feedback_file
        self._lock = threading.Lock()
        self._goals = OrderedDict()    # number -> GoalCall
        self._frames = OrderedDict()   # number -> Shown
        self._last_frame = 0
        self._located = {}             # number of a locate goal -> the object's name
        self._walks = {}               # number of a go_to -> its (x, y, heading_deg) on the map
        self._last_number = 0
        self._motion = None            # the last motion a tool started
        self._calls = 0                # tools running now
        self._last_call = time.monotonic()

    @contextlib.contextmanager
    def in_use(self):
        """Hold the lease while a tool runs, and start it again after."""
        with self._lock:
            self._calls += 1
        try:
            yield
        finally:
            with self._lock:
                self._calls -= 1
                self._last_call = time.monotonic()

    def watch_lease(self):
        """Cancel the motion a tool started when nobody has called one for the lease."""
        with self._lock:
            motion = self._motion
            idle = 0.0 if self._calls else time.monotonic() - self._last_call
        if motion is not None and not motion.done() and idle > self._lease:
            self._agent.get_logger().error(
                f'canceling {motion.name}: no tool call for {idle:.0f} s',
                throttle_duration_sec=5.0)
            motion.cancel()

    def _start(self, name, moves=True, timeout=None, **fields):
        """Send a goal of action `name` with `fields` and return what wait_goal takes."""
        if fields.get('arm') == 'auto':
            fields['arm'] = ''
        goal = self._agent.action_table[name].kind.Goal(**fields)
        if timeout is not None:
            if not 0.0 < timeout < 1e5:
                raise Refused('the time limit must be positive')
            goal.timeout.sec = math.ceil(timeout)
        call = self._agent.send_goal(name, goal)
        with self._lock:
            if name in ('grasp', 'place', 'apply_wrench'):
                # it may move the object: where a locate saw it holds no longer. A place names
                # its target, not what the hand sets down, and a push names nothing: both end
                # them all
                gone = _key(fields['target_object']) if name == 'grasp' else None
                self._located = {number: known for number, known in self._located.items()
                                 if gone is not None and known != gone}
            self._last_number += 1
            number = self._last_number
            self._goals[number] = call
            while len(self._goals) > GOALS_KEPT:
                old = self._goals.popitem(last=False)[0]
                self._located.pop(old, None)
                self._walks.pop(old, None)
            if moves:
                self._motion = call
        return {'goal_id': number, 'status': 'started', 'next': 'call wait_goal until it ended'}

    # --- reading ----------------------------------------------------------------------------

    def get_state(self) -> dict:
        """
        Return the robot's state: pose, hands, whether it may move, and what is missing.

        pose_map is the base on the map: x, y in m, heading in deg counter-clockwise from +x.
        Hands are in m in the pelvis frame: x forward, y left, z up. Tools under `unavailable`
        have no server now.
        """
        agent = self._agent
        with self._lock:
            running = {number: call.name for number, call in self._goals.items()
                       if not call.done()}
        pose = agent.robot_pose()
        policy = agent.latest.get('control_policy')
        state = {
            'robot': agent.robot,
            'may_move': agent.halt_reason() or 'yes',
            'control_policy': policy.data if policy is not None else 'unknown',
            'running_goals': running,
            'pose_map': None if pose is None else pose_2d(pose.transform),
            'walking_area': self._walking_area(),
            'hands': {},
            'frames': FRAMES,
            'silent_sensors': agent.silent_streams(),
            'unavailable': [name for name, up in agent.available().items() if not up],
        }
        for arm in ('left', 'right'):
            hand = {}
            measured = agent.latest[f'{arm}_hand_pose']
            if measured is not None:
                p = measured.pose.position
                hand['position'] = [round(v, 3) for v in (p.x, p.y, p.z)]
            gripper = agent.latest.get(f'{arm}_gripper')
            if gripper is not None:
                hand.update(opening_mm=round(gripper.position, 1), force_n=round(gripper.force, 1),
                            contact=gripper.contact_detected)
            state['hands'][arm] = hand
        return state

    def _walking_area(self):
        """Return what the workspace node says of the polygon Nav2 may walk in."""
        latest = self._agent.latest['workspace']
        if latest is None:
            return 'unknown: navigation is not running'
        state = WorkspaceState.from_json(latest.data)
        if not state.ready:
            return f'not ready: {state.reason}'
        return {'corners_map': [[round(v, 2) for v in corner]
                                for corner in state.workspace.polygon.tolist()]}

    def look(self, camera: Camera = 'head', annotated: list[str] | str | None = None) -> list:
        """
        Return what a camera sees now, as an image. The G1 has only the head camera.

        The text gives the picture's frame_id and size in pixels, for point_at.

        `annotated`: a frame's name or a list of names, from get_state's frames, or an object
        locate found and gave a direction. Each that lies in the picture is drawn as its three
        axes, x red, y green, z blue, with its name.
        """
        name = f'{camera}_color'
        if name not in self._agent.latest:
            raise Refused(f'this robot has no {camera} camera')
        silent = self._agent.age(name)
        if silent > FRAME_MAX_AGE_SEC:
            raise Refused(f'no picture from the {camera} camera' if silent == math.inf else
                          f'the {camera} camera stopped {silent:.0f} s ago')
        picture = self._agent.latest[name]
        # since it was taken, not since it arrived: a late picture shows where the robot was
        age = self._agent.since(picture.header.stamp)
        shown = self._keep_places(camera, picture)
        with self._lock:
            self._last_frame += 1
            number = self._last_frame
            self._frames[number] = shown
            while len(self._frames) > FRAMES_KEPT:
                self._frames.popitem(last=False)
        text = f'{camera} camera, ' + (
            'taken at an unknown time' if age is None else f'taken {age:.1f} s ago')
        text += f', frame_id {number}'
        if shown.info is not None:
            text += f', {shown.info.width} x {shown.info.height} pixels'
        names = [annotated] if isinstance(annotated, str) else annotated or []
        if not names:
            return [text, bytes(picture.data)]
        drawn, note = self._annotate(camera, picture, list(dict.fromkeys(names)))
        return [f'{text}. {note}', drawn]

    def _keep_places(self, camera, color):
        """
        Return the Shown of picture `color`: with its depth and where camera and pelvis were.

        The poses are those at the picture's stamp: the robot sways and may walk before the
        model has answered. Waits up to FRAME_WAIT_SEC for what has not come yet.
        """
        agent = self._agent
        shown = Shown(camera, color, agent.latest[f'{camera}_camera_info'])
        end = time.monotonic() + FRAME_WAIT_SEC
        while True:
            depth = agent.latest[f'{camera}_depth']
            if (shown.depth is None and depth is not None
                    and abs(stamp_sec(depth) - stamp_sec(color)) <= DEPTH_MAX_SKEW_SEC):
                shown.depth = depth
                # the head's depth names its optical frame, a hand's picture does
                optical = (depth if camera == 'head' else color).header.frame_id
            if shown.depth is not None and shown.camera_pose is None:
                shown.camera_pose = agent.pose_at(optical, color.header.stamp)
            if shown.pelvis_pose is None:
                shown.pelvis_pose = agent.pose_at('pelvis', color.header.stamp)
            if None not in (shown.camera_pose, shown.pelvis_pose) or time.monotonic() > end:
                return shown
            time.sleep(0.02)

    def point_at(self, frame_id: int, name: str, box: list[float],
                 surface: bool = False) -> dict:
        """
        Tell the skills which object a name means: a box drawn around it in a picture of look.

        box is [x1, y1, x2, y2] in pixels of that picture, from its top left corner, close
        around the whole object; one that the picture's edge cuts is refused. grasp, place and
        locate then take the object at that place when they are given the same name; choose
        names that differ, as 'left mug'. Moves nothing. Returns where the object is
        (odometry frame, m) and its size: check that they make sense. With surface true the box
        marks a free spot, for place with on_surface.
        """
        with self._lock:
            shown = self._frames.get(frame_id)
        if shown is None:
            raise Refused(f'no picture {frame_id} any more: look again')
        if len(box) != 4:
            raise Refused('box must be [x1, y1, x2, y2]')
        if None in (shown.info, shown.depth, shown.camera_pose, shown.pelvis_pose):
            raise Refused('the depth of that picture, or where the robot stood, did not come: '
                          'look again')
        response = self._ask('point_object', PointObject.Request(
            name=name, camera=shown.camera, image=shown.color, depth=shown.depth,
            camera_info=shown.info, camera_pose=shown.camera_pose,
            pelvis_pose=shown.pelvis_pose, box=[float(v) for v in box], surface=surface),
            WAIT_MAX_SEC)
        if not response.success:
            raise Refused(response.message)
        p, size = response.position.point, response.size
        answer = {'message': response.message, 'position': [round(v, 3) for v in (p.x, p.y, p.z)]}
        if not surface:
            answer['size'] = [round(v, 3) for v in (size.x, size.y, size.z)]
        return answer

    def _annotate(self, camera, picture, names):
        """Return (`picture` with the frames `names` drawn, as jpeg bytes, what was drawn)."""
        info = self._agent.latest[f'{camera}_camera_info']
        if info is None:
            raise Refused(f'no camera_info from the {camera} camera: nothing can be drawn')
        marks, missing = [], []
        for name in names:
            try:
                # at the picture's own time, as the robot moves
                pose = self._named_pose(name, picture.header.frame_id, picture.header.stamp)
            except Refused as error:
                missing.append(f'{name}: {error}')
                continue
            mark, why = find_mark(name, pose, info)
            if mark is None:
                missing.append(f'{name}: {why}')
            else:
                marks.append(mark)
        note = 'No frame drawn.'
        if marks:
            seen = '; '.join(f'{m.name} at pixel ({m.origin[0]:.0f}, {m.origin[1]:.0f}), '
                             f'{m.ahead_m:.2f} m ahead of the camera' for m in marks)
            note = (f'Drawn, axes {AXIS_M * 100:.0f} cm long, x red, y green, z blue: {seen}. '
                    'A frame is drawn even where something hides it.')
        if missing:
            note += f' Not drawn: {"; ".join(missing)}. Usable names: {", ".join(FRAMES)}.'
        try:
            return draw(bytes(picture.data), marks), note
        except ValueError as error:
            raise Refused(str(error)) from error

    def _sighting(self, name):
        """Return the result of the newest locate that found the object `name`, or Refused."""
        key = _key(name)
        with self._lock:
            calls = [self._goals[n] for n, known in self._located.items() if known == key]
        for call in reversed(calls):
            if call.succeeded and call.result is not None and call.result.anchored.header.frame_id:
                return call.result
        raise Refused(f'locate has not found {name!r}; call it first')

    def _named_pose(self, name, reference, stamp):
        """Return the 4x4 pose in `reference` at `stamp` of a TF frame or a located object."""
        if name in FRAMES:
            return self._agent.frame_pose(name, reference, stamp)
        seen = self._sighting(name)
        if not seen.pose.header.frame_id:
            raise Refused('locate found no direction of its surface')
        return self._from_anchor(seen, reference, stamp) @ _matrix(seen.pose)

    def _from_anchor(self, seen, reference, stamp):
        """Return the 4x4 pose in `reference` of the frame the sighting `seen` is kept in."""
        silent = self._agent.age('odometry')
        if silent > ODOMETRY_MAX_AGE_SEC:
            raise Refused('the robot does not know where it is: no odometry' + (
                '' if silent == math.inf else f' for {silent:.0f} s'))
        return self._agent.frame_pose(seen.anchored.header.frame_id, reference, stamp)

    def get_object_pose(self, target_object: str, frame: Frame) -> dict:
        """
        Return where an object that locate found is in `frame`, now, and which way it faces.

        position is in m. x_axis points straight out of the object's surface, z_axis as near up
        as that allows; both are unit vectors in `frame`: minus x_axis pushes on the object,
        x_axis pulls it. The direction has not been measured on real camera depth: check it in
        a picture first (look with annotated). A grasp frame turns with the hand: its numbers
        hold only for the hand's pose now, so ask again after a move. It is where the object
        was seen, seen_ago_sec ago. A grasp of it, any place and any push end that: locate it
        again.
        """
        seen = self._sighting(target_object)
        anchor = self._from_anchor(seen, frame, Time())
        point = seen.anchored.point
        at = anchor[:3, :3] @ (point.x, point.y, point.z) + anchor[:3, 3]
        ago = self._agent.since(seen.anchored.header.stamp)
        answer = {'frame': frame, 'position': _rounded(at),
                  'seen_ago_sec': None if ago is None else round(ago, 1)}
        if not seen.pose.header.frame_id:
            answer['direction'] = 'none: ' + seen.message
            return answer
        axes = anchor[:3, :3] @ _matrix(seen.pose)[:3, :3]
        for i, axis in enumerate('xyz'):
            answer[f'{axis}_axis'] = _rounded(axes[:, i])
        answer['x_axis_unsure_deg'] = round(math.degrees(seen.surface_error), 1)
        return answer

    def wait_goal(self, goal_id: int, seconds: float = WAIT_MAX_SEC) -> dict:
        """
        Wait up to `seconds` (at most 20) for a goal to end; return its progress or its result.

        While the status is `running`, call it again: a motion nobody follows is canceled.
        """
        with self._lock:
            call = self._goals.get(goal_id)
        if call is None:
            raise Refused(f'no goal {goal_id}')
        if not call.wait(min(max(0.0, seconds), WAIT_MAX_SEC)):
            feedback = call.feedback
            return {'goal_id': goal_id, 'goal': call.name, 'status': 'running',
                    'progress': None if feedback is None else message_to_ordereddict(feedback)}
        answer = {'goal_id': goal_id, 'goal': call.name,
                  'status': 'succeeded' if call.succeeded else 'failed'}
        if call.error:
            answer['error'] = call.error
        elif not call.succeeded and call.name in NAV2_GOALS and self._agent.drive_stopped:
            answer['error'] = self._agent.drive_stopped
        if call.result is not None:
            answer['result'] = message_to_ordereddict(call.result)
        if goal_id in self._walks:
            answer.update(self._short_of(self._walks[goal_id]))
        return answer

    def _short_of(self, target):
        """Return where the base is now and what it still lacks to target (x, y, heading)."""
        pose = self._agent.robot_pose()
        if pose is None:
            return {'pose_map': None}
        now = pose_2d(pose.transform)
        dx, dy, heading = target[0] - now['x'], target[1] - now['y'], math.radians(
            now['heading_deg'])
        turn = (target[2] - now['heading_deg'] + 180.0) % 360.0 - 180.0
        return {'pose_map': now, 'still_missing': {
            'forward_m': round(math.cos(heading) * dx + math.sin(heading) * dy, 2),
            'left_m': round(math.cos(heading) * dy - math.sin(heading) * dx, 2),
            'turn_left_deg': round(turn, 1)}}

    def cancel(self) -> dict:
        """Cancel the running motion, whoever started it. Not an emergency stop."""
        motion = self._agent.cancel_motion()
        if motion is None:
            return {'status': 'nothing was moving'}
        ended = motion.wait(5.0)
        return {'goal': motion.name,
                'status': 'stopped' if ended else 'cancel sent, the goal has not ended yet'}

    def recall(self, query: str, count: int = 3) -> dict:
        """Search the pictures the robot has taken for `query`; return where it stood (goal)."""
        return self._start('retrieve_memory', moves=False, query=query, top_k=count)

    def get_robocasa_task(self) -> dict:
        """
        Return the simulated kitchen's task: its name, and its instruction in words.

        Carry it out only when the user asks for it. It does not say where things are or whether
        the task is done: look. The real robot has no such task.
        """
        latest = self._agent.latest
        name, goal = latest['robocasa_task_name'], latest['robocasa_task_goal']
        if name is None or goal is None:
            raise Refused('no RoboCasa task: this is the real robot, or the simulator is not up')
        return {'name': name.data, 'instruction': goal.data}

    def list_topics(self, contains: str = '') -> dict:
        """
        List the ROS topics with their types and how many publish and read each.

        `contains` keeps those with that text in the name or the type, such as camera or Imu: there
        are many, so give it. You can look at topics but not publish to them.
        """
        return topics.list_topics(self._agent, contains)

    def topic_info(self, topic: str) -> dict:
        """
        Return who publishes and who reads a topic, its type and each one's QoS.

        qos_problems names readers that get nothing because their QoS does not fit the publisher's.
        """
        return topics.describe(self._agent, topic)

    def topic_hz(self, topic: str, seconds: float = 3.0) -> dict:
        """
        Measure how often a topic's messages arrive here, for up to `seconds` (at most 10).

        gap_ms is the time between two messages: a longest far above the median is a stall.
        newest_stamp_age_s is how old the newest message's own time stamp was. On a busy computer
        messages can be lost on the way, large ones first, so the publisher may be faster.
        """
        return topics.rate(self._agent, topic, self._listen_time(seconds))

    def topic_echo(self, topic: str, field: str = '', seconds: float = 3.0) -> dict:
        """
        Return one message of a topic; wait for it up to `seconds` (at most 10).

        `field` gives only a part of it, such as pose.position or motor_state.3.q. Long arrays are
        cut. Use look for pictures, and get_state for the robot's pose and hands.
        """
        return topics.read(self._agent, topic, field, self._listen_time(seconds))

    @staticmethod
    def _listen_time(seconds):
        """Return `seconds` when a topic may be listened to for so long, else raise Refused."""
        if not 0.0 < seconds <= LISTEN_MAX_SEC:
            raise Refused(f'seconds must be above 0 and at most {LISTEN_MAX_SEC:.0f}')
        return seconds

    def give_feedback(self, text: str) -> dict:
        """
        Write a remark on the robot's software to a file its developers read later.

        For a tool that misled you, failed for no clear reason or is missing: say what you tried,
        what you expected and what happened, one problem per call. Nobody reads it now, so tell
        the user what matters to them yourself.
        """
        text = text.strip()
        if not text or len(text) > FEEDBACK_MAX_CHARS:
            raise Refused(f'the feedback must have 1 to {FEEDBACK_MAX_CHARS} characters')
        agent, path = self._agent, self._feedback_file
        policy = agent.latest.get('control_policy')
        entry = (f"## {time.strftime('%Y-%m-%d %H:%M:%S')}, {agent.robot}, "
                 f'domain {agent.context.get_domain_id()}, '
                 f"policy {policy.data if policy is not None else 'unknown'}\n\n{text}\n\n")
        try:
            with self._lock:
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.exists() and path.stat().st_size > FEEDBACK_FILE_MAX:
                    raise Refused(f'{path} is full: its reader must empty it')
                with path.open('a', encoding='utf-8') as file:
                    file.write(entry)
        except OSError as error:
            raise Refused(f'cannot write the feedback: {error}') from error
        return {'status': 'written', 'file': str(path)}

    # --- moving -----------------------------------------------------------------------------

    def step(self, forward_m: float = 0.0, left_m: float = 0.0,
             turn_left_deg: float = 0.0) -> dict:
        """
        Walk a short way from here: at most 0.5 m and 57 deg. Negative is back, right, clockwise.

        Stops short of mapped obstacles. The result says how far the base really moved. The arms
        stay as they are: before you step up to a table with things on it, raise the hands well
        above them with move_hand, or the step is refused.
        """
        if not (forward_m or left_m or turn_left_deg):
            raise Refused('no distance given: set forward_m, left_m or turn_left_deg')
        return self._start('step', dx=float(forward_m), dy=float(left_m),
                           dyaw=math.radians(turn_left_deg))

    def go_to(self, x: float, y: float, heading_deg: float) -> dict:
        """
        Walk to a pose on the map, round obstacles. See pose_map in get_state.

        The arms stay as they are, also with something in a hand. If a hand is over a table or
        shelf, step back or call tuck_arms first: the walk does not start there. When a way is too
        narrow with the arms as they are, tuck_arms helps too. Nav2 ends near the pose: the
        result's still_missing is what step would have to add.
        """
        target = PoseStamped()
        target.header.frame_id = 'map'
        target.pose.position.x, target.pose.position.y = float(x), float(y)
        half = math.radians(heading_deg) / 2.0
        target.pose.orientation.z, target.pose.orientation.w = math.sin(half), math.cos(half)
        started = self._start('navigate_to_pose', pose=target)
        with self._lock:
            self._walks[started['goal_id']] = (float(x), float(y), float(heading_deg))
        return started

    def navigate(self, target_object: str, time_limit_sec: float = 600.0) -> dict:
        """Find an object, exploring if need be, and walk until it is in view."""
        return self._start('navigate', timeout=time_limit_sec, target_object=target_object)

    def explore(self, time_limit_sec: float = 300.0) -> dict:
        """Walk to unknown parts of the map until it is complete."""
        return self._start('frontier_explore', timeout=time_limit_sec)

    def locate(self, target_object: str, arm: AutoArm = 'auto',
               time_limit_sec: float = 120.0) -> dict:
        """
        Find an object without walking; the arms may move to aim the hand cameras.

        get_object_pose then tells where it is from a hand, and which way its surface faces.
        """
        started = self._start('locate', timeout=time_limit_sec, target_object=target_object,
                              arm=arm)
        with self._lock:
            self._located[started['goal_id']] = _key(target_object)
        return started

    def grasp(self, target_object: str, arm: AutoArm = 'auto', from_above: bool = False,
              time_limit_sec: float = 300.0) -> dict:
        """
        Pick up an object and lift it. The hand holds it until place or set_hand opens it.

        Name the part to hold when it matters: 'screwdriver handle'.
        """
        return self._start('grasp', timeout=time_limit_sec, target_object=target_object, arm=arm,
                           top_down=from_above)

    def place(self, place_target: str, arm: AutoArm = 'auto', drop_height_m: float = 0.0,
              on_surface: bool = False, time_limit_sec: float = 180.0) -> dict:
        """
        Set the held object down on something, such as 'blue block'. Grasp it first.

        With on_surface, place_target is a free spot named with point_at (surface true) in the
        last 3 minutes, from where the robot still stands.

        A drop_height_m above 0 opens the hand that far above the target instead, as for 'bowl'.
        The object can be released although the goal failed: read the message, then look.
        """
        if not 0.0 <= drop_height_m <= DROP_MAX_M:
            raise Refused(f'drop_height_m must be from 0 to {DROP_MAX_M}')
        return self._start('place', timeout=time_limit_sec, place_target=place_target, arm=arm,
                           height=float(drop_height_m), use_pointing=on_surface)

    def move_hand(self, arm: Arm, forward_m: float = 0.0, left_m: float = 0.0,
                  up_m: float = 0.0) -> dict:
        """
        Move one hand at most 0.10 m in a straight line from where it is, keeping its angle.

        It does not avoid obstacles: look first. Prefer grasp and place.
        """
        if not (forward_m or left_m or up_m):
            raise Refused('no distance given: set forward_m, left_m or up_m')
        measured = self._agent.latest[f'{arm}_hand_pose']
        if measured is None:
            raise Refused(f'no measured pose of the {arm} hand')
        target = PoseStamped()
        target.header.frame_id = 'pelvis'
        start = measured.pose.position
        target.pose.position.x = start.x + forward_m
        target.pose.position.y = start.y + left_m
        target.pose.position.z = start.z + up_m
        target.pose.orientation = measured.pose.orientation
        return self._start('grasp_frame_target', timeout=HAND_MOVE_SEC, **{arm: target})

    def apply_wrench(self, arm: Arm, frame: str, force_n: tuple[float, float, float] = (0, 0, 0),
                     torque_nm: tuple[float, float, float] = (0, 0, 0), hold_sec: float = 0.0,
                     max_way_m: float = 0.05) -> dict:
        """
        Push, pull or turn with one hand until a force or torque is reached, then let go.

        Bring the hand to the thing first, or grasp it: the hand moves at most max_way_m and the
        feet stay. force_n and torque_nm are (x, y, z) along the axes of the TF frame `frame`, what
        the hand does to the thing, at most 20 N and 2 N*m; they act between the fingers whatever
        the frame. Frames: pelvis (x forward, y left, z up), left_grasp_frame and
        right_grasp_frame (they turn with the hand), map. Start with 5 to 10 N: the robot can tip,
        and sooner when it pulls. The force is felt through the arm's motors, so another touch of
        the hand or arm counts as part of it, and can end the push early. Do not rely on the
        number: in the simulator the hand really reached 60 to 75 % of the asked force, and 6 to
        12 N stayed on it after letting go. Read outcome and message in the result.
        """
        wrench = WrenchStamped()
        wrench.header.frame_id = frame
        for part, values in ((wrench.wrench.force, force_n), (wrench.wrench.torque, torque_nm)):
            part.x, part.y, part.z = (float(value) for value in values)
        if not 0.0 <= hold_sec <= PUSH_HOLD_MAX_SEC:
            raise Refused(f'hold_sec must be from 0 to {PUSH_HOLD_MAX_SEC:.0f}')
        return self._start('apply_wrench', timeout=PUSH_SEC + hold_sec, arm=arm, wrench=wrench,
                           max_way=float(max_way_m),
                           hold_time=Duration(seconds=float(hold_sec)).to_msg())

    def tuck_arms(self, time_limit_sec: float = 90.0) -> dict:
        """
        Draw both arms in close to the body, so that the robot gets through a narrow way.

        Call it before the robot enters a narrow place, not in it: there the arms may have no room
        to come in all the way, so step back out first. Call it too when a walk is refused because
        an arm is over something, but not before every walk: the arms stay in until you move them.
        It finds a free way for the arms, or says what stopped them. A hand that holds something
        stays closed; if that does not fit before the chest, only the empty arm is drawn in. The
        result says how wide the robot is now and was before.
        """
        return self._start('tuck_arms', timeout=time_limit_sec)

    def set_hand(self, arm: Arm, action: Literal['open', 'close']) -> dict:
        """Open or close a hand where it is. Opening drops what it holds."""
        hand = 'gripper' if self._agent.robot == 'h12' else 'hand'
        name = f'{arm}_{hand}_{action}'
        return message_to_ordereddict(self._ask(
            name, self._agent.service_table[name].kind.Request(), HAND_CALL_SEC))

    def _ask(self, name, request, seconds):
        """Call service `name` and return its response; Refused when none comes in `seconds`."""
        future = self._agent.call(name, request)
        answered = threading.Event()
        future.add_done_callback(lambda _: answered.set())
        if not answered.wait(seconds):
            raise Refused(f'{name} did not answer in {seconds:.0f} s')
        return future.result()
