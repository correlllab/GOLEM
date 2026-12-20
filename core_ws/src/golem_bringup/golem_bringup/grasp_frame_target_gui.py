"""
Send /grasp_frame_target goals from sliders: GraspFrameTargetGUI.

Run in golem_ros with a display: ``ros2 run golem_bringup grasp_frame_target_gui``.
Each arm has six sliders, its grasp frame's position (m) and roll, pitch, yaw (deg, the
pelvis frame's fixed axes x, y, z in that order), all in the pelvis frame, each with a
number field for an exact value. They start at the measured pose from
/<arm>_grasp_frame_pose and follow it until a slider or field is changed. A goal carries
only the ticked arms; an unticked arm stays where it is. Home puts the controls on the
grasp frames' poses at the robot's ``home`` named configuration (golem_upper_ik's
robot.yaml); the ``robot`` parameter (h12 or g1, default h12) picks the robot.

Sample pose puts the controls on one goal drawn at random from the goals the H1-2 skills
sent and reached in the sim (config/h12/skill_goal_poses.csv, made by
scripts/extract_skill_goal_poses.py; the ``skill_goals`` parameter names another such table)
and ticks the arms in it; an arm not in it follows its measured pose again. It sends
nothing and turns live sending off: the goal goes out only on Send, and each click
replaces the pending goal. The G1
has no table, so the button is off there.
"""
import csv
import math
import os
import random
import sys

# Slider ranges, pelvis frame: (min, max) in m for x, y, z and deg for roll, pitch, yaw.
RANGES = {
    'x': (-0.30, 0.80), 'y': (-0.90, 0.90), 'z': (-0.70, 0.80),
    'roll': (-180.0, 180.0), 'pitch': (-90.0, 90.0), 'yaw': (-180.0, 180.0),
}
AXES = ('x', 'y', 'z', 'roll', 'pitch', 'yaw')
STEPS_PER_UNIT = {'x': 1000, 'y': 1000, 'z': 1000, 'roll': 10, 'pitch': 10, 'yaw': 10}
ARMS = ('left', 'right')
OUTCOMES = {0: 'FAILED', 1: 'REACHED', 2: 'NOT_REACHED', 3: 'CANCELED', 4: 'REACHED_APPROXIMATE'}


def rpy_to_quaternion(roll, pitch, yaw):
    """Return (x, y, z, w) of fixed-axis roll, pitch, yaw in rad: Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return (sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy)


def quaternion_to_rpy(x, y, z, w):
    """Return fixed-axis (roll, pitch, yaw) in rad of a quaternion, normalised first."""
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def pose_to_values(pose):
    """Return the slider values {axis: m or deg} of a geometry_msgs Pose."""
    q = pose.orientation
    roll, pitch, yaw = quaternion_to_rpy(q.x, q.y, q.z, q.w)
    return {'x': pose.position.x, 'y': pose.position.y, 'z': pose.position.z,
            'roll': math.degrees(roll), 'pitch': math.degrees(pitch), 'yaw': math.degrees(yaw)}


def values_to_pose(values, pose):
    """Fill a geometry_msgs Pose from slider values {axis: m or deg} and return it."""
    pose.position.x, pose.position.y, pose.position.z = values['x'], values['y'], values['z']
    q = rpy_to_quaternion(*(math.radians(values[a]) for a in ('roll', 'pitch', 'yaw')))
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = q
    return pose


def matrix_to_values(transform):
    """Return the slider values {axis: m or deg} of a 4x4 pose (nested lists or array)."""
    m = [[float(v) for v in row] for row in transform]
    trace = m[0][0] + m[1][1] + m[2][2]
    if trace > 0:
        s = 2 * math.sqrt(trace + 1)
        q = ((m[2][1] - m[1][2]) / s, (m[0][2] - m[2][0]) / s, (m[1][0] - m[0][1]) / s, s / 4)
    else:
        i = max(range(3), key=lambda k: m[k][k])
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * math.sqrt(1 + m[i][i] - m[j][j] - m[k][k])
        v = [0.0, 0.0, 0.0]
        v[i], v[j], v[k] = s / 4, (m[j][i] + m[i][j]) / s, (m[k][i] + m[i][k]) / s
        q = (*v, (m[k][j] - m[j][k]) / s)
    roll, pitch, yaw = quaternion_to_rpy(*q)
    return {'x': m[0][3], 'y': m[1][3], 'z': m[2][3],
            'roll': math.degrees(roll), 'pitch': math.degrees(pitch), 'yaw': math.degrees(yaw)}


def load_skill_goals(path):
    """Return a skill goal table's goals [{'name', 'arms': {arm: slider values}}], no empty arm."""
    goals = []
    with open(path, newline='') as f:
        for row in csv.DictReader(line for line in f if not line.startswith('#')):
            arms = {}
            for arm in ARMS:
                cols = [row[f'{arm}_{k}'] for k in ('x', 'y', 'z', 'qx', 'qy', 'qz', 'qw')]
                if all(cols):
                    x, y, z, qx, qy, qz, qw = map(float, cols)
                    roll, pitch, yaw = quaternion_to_rpy(qx, qy, qz, qw)
                    arms[arm] = {'x': x, 'y': y, 'z': z, 'roll': math.degrees(roll),
                                 'pitch': math.degrees(pitch), 'yaw': math.degrees(yaw)}
            if arms:
                goals.append({'name': f"{row['run']} goal {row['goal_idx']} ({row['phase']})",
                              'arms': arms})
    return goals


def skill_goals_path(robot, share_dir):
    """Return the shipped skill goal table of robot under share_dir, or None if it has none."""
    path = os.path.join(share_dir, 'config', robot, 'skill_goal_poses.csv')
    return path if os.path.isfile(path) else None


def sample_skill_goal(goals, rng=random):
    """Return one of goals, drawn uniformly with rng (a random.Random or the random module)."""
    return rng.choice(goals)


def home_values(robot):
    """Return {arm: slider values} of each grasp frame at robot's home configuration."""
    from golem_upper_ik.core.robot_model import RobotModel
    from golem_upper_ik.profile import load_profile
    profile = load_profile(robot)
    model = RobotModel(profile)
    return {arm: matrix_to_values(model.get_frame_transformation_reduced(
                frame.name, profile.named_configs['home']))
            for arm, frame in zip(ARMS, profile.grasp_frames)}


def main(args=None):
    """Run the GUI until its window closes."""
    import rclpy
    from rclpy.action import ActionClient
    from rclpy.node import Node
    from ament_index_python.packages import get_package_share_directory
    from geometry_msgs.msg import PoseStamped
    from custom_ros_messages.action import GraspFrameTarget
    from python_qt_binding import QtCore, QtWidgets

    class GraspFrameTargetGUI(Node):
        """Hold the measured grasp-frame poses and send /grasp_frame_target goals."""

        def __init__(self):
            """Subscribe to both grasp-frame pose topics and make the action client."""
            super().__init__('grasp_frame_target_gui')
            self.robot = self.declare_parameter('robot', 'h12').value
            self.home = home_values(self.robot)
            path = self.declare_parameter('skill_goals', '').value or skill_goals_path(
                self.robot, get_package_share_directory('golem_bringup'))
            self.skill_goals = load_skill_goals(path) if path else []
            self.measured = {arm: None for arm in ARMS}
            for arm in ARMS:
                self.create_subscription(
                    PoseStamped, f'/{arm}_grasp_frame_pose',
                    lambda msg, a=arm: self.measured.__setitem__(a, msg.pose), 10)
            self.client = ActionClient(self, GraspFrameTarget, '/grasp_frame_target')
            self.goal_handle = None
            self.status = 'idle'

        def send(self, targets, plan, timeout_s):
            """Send one goal: targets maps a ticked arm to its slider values."""
            if not self.client.server_is_ready():
                self.status = 'no /grasp_frame_target server'
                return
            goal = GraspFrameTarget.Goal()
            for arm, values in targets.items():
                stamped = getattr(goal, arm)
                stamped.header.frame_id = 'pelvis'
                values_to_pose(values, stamped.pose)
            goal.plan = plan
            goal.timeout.sec = int(timeout_s)
            goal.timeout.nanosec = int((timeout_s % 1) * 1e9)
            self.status = 'sending'
            future = self.client.send_goal_async(goal, feedback_callback=self._on_feedback)
            future.add_done_callback(self._on_accepted)

        def cancel(self):
            """Cancel the goal in flight, if any."""
            if self.goal_handle is not None:
                self.goal_handle.cancel_goal_async()

        def _on_accepted(self, future):
            """Record the goal handle and wait for its result."""
            handle = future.result()
            if not handle.accepted:
                self.status = 'goal rejected'
                return
            self.goal_handle = handle
            self.status = 'running'
            handle.get_result_async().add_done_callback(self._on_result)

        def _on_feedback(self, msg):
            """Show each arm's error from its target."""
            f = msg.feedback
            self.status = (f'running  left {f.left_error_m * 100:.1f} cm '
                           f'{math.degrees(f.left_error_rad):.1f} deg  '
                           f'right {f.right_error_m * 100:.1f} cm '
                           f'{math.degrees(f.right_error_rad):.1f} deg')

        def _on_result(self, future):
            """Show how the goal ended."""
            r = future.result().result
            self.goal_handle = None
            self.status = f'{OUTCOMES.get(r.outcome, r.outcome)}: {r.message}'

    class ArmPanel(QtWidgets.QGroupBox):
        """Six sliders, each with a number field, and a tick box for one arm."""

        def __init__(self, arm):
            """Build the controls at 0; they follow the measured pose until changed."""
            super().__init__(f'{arm} grasp frame (pelvis)')
            self.enabled = QtWidgets.QCheckBox('send this arm')
            self.enabled.setChecked(arm == 'right')
            self.touched = False
            self.sliders, self.fields = {}, {}
            grid = QtWidgets.QGridLayout(self)
            grid.addWidget(self.enabled, 0, 0, 1, 3)
            for row, axis in enumerate(AXES, start=1):
                lo, hi = RANGES[axis]
                k = STEPS_PER_UNIT[axis]
                slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
                slider.setRange(round(lo * k), round(hi * k))
                slider.setMinimumWidth(300)
                field = QtWidgets.QDoubleSpinBox()
                field.setRange(lo, hi)
                field.setDecimals(3 if axis in 'xyz' else 1)
                field.setSingleStep(0.01 if axis in 'xyz' else 1.0)  # 1 cm, 1 deg
                field.setSuffix(' m' if axis in 'xyz' else ' deg')
                field.setKeyboardTracking(False)  # a typed value applies on Enter or focus out
                field.setMinimumWidth(110)
                slider.sliderMoved.connect(lambda v, a=axis: self._on_slider(a, v))
                field.valueChanged.connect(lambda v, a=axis: self._on_field(a, v))
                grid.addWidget(QtWidgets.QLabel(axis), row, 0)
                grid.addWidget(slider, row, 1)
                grid.addWidget(field, row, 2)
                self.sliders[axis], self.fields[axis] = slider, field

        def values(self):
            """Return the target values {axis: m or deg}, as the number fields hold them."""
            return {a: f.value() for a, f in self.fields.items()}

        def set_values(self, values):
            """Move every field and slider to values {axis: m or deg}, clipped to their ranges."""
            for axis, value in values.items():
                for widget, v in ((self.fields[axis], value),
                                  (self.sliders[axis], round(value * STEPS_PER_UNIT[axis]))):
                    widget.blockSignals(True)
                    widget.setValue(v)
                    widget.blockSignals(False)

        def _on_slider(self, axis, step):
            """Copy a dragged slider into its field and stop following the measured pose."""
            self.touched = True
            field = self.fields[axis]
            field.blockSignals(True)
            field.setValue(step / STEPS_PER_UNIT[axis])
            field.blockSignals(False)

        def _on_field(self, axis, value):
            """Move the slider to a typed or stepped value and stop following the measured pose."""
            self.touched = True
            slider = self.sliders[axis]
            slider.blockSignals(True)
            slider.setValue(round(value * STEPS_PER_UNIT[axis]))
            slider.blockSignals(False)

    rclpy.init(args=args)
    node = GraspFrameTargetGUI()
    app = QtWidgets.QApplication(sys.argv[:1])
    window = QtWidgets.QWidget()
    window.setWindowTitle(f'GraspFrameTargetGUI ({node.robot})')
    layout = QtWidgets.QVBoxLayout(window)
    arms_row = QtWidgets.QHBoxLayout()
    panels = {arm: ArmPanel(arm) for arm in ARMS}
    for arm in ARMS:
        arms_row.addWidget(panels[arm])
    layout.addLayout(arms_row)

    controls = QtWidgets.QHBoxLayout()
    plan = QtWidgets.QCheckBox('plan (golem_ompl)')
    live = QtWidgets.QCheckBox('send on slider release or Enter')
    timeout = QtWidgets.QDoubleSpinBox()
    plan.setChecked(True)
    timeout.setRange(0.0, 600.0)
    timeout.setValue(120.0)  # long enough for a planned move across the workspace
    timeout.setSuffix(' s timeout (0: controller default)')
    send_btn = QtWidgets.QPushButton('Send')
    cancel_btn = QtWidgets.QPushButton('Cancel')
    sync_btn = QtWidgets.QPushButton('Sync to measured')
    home_btn = QtWidgets.QPushButton('Home')
    sample_btn = QtWidgets.QPushButton('Sample pose')
    sample_btn.setEnabled(bool(node.skill_goals))
    # Taking focus would end a field's edit, which sends when live sending is on.
    sample_btn.setFocusPolicy(QtCore.Qt.NoFocus)
    sample_btn.setToolTip(f'a random goal of the skills ({len(node.skill_goals)}); sends nothing'
                          if node.skill_goals else f'no skill goal table for {node.robot}')
    for w in (plan, live, timeout, home_btn, sample_btn, sync_btn, send_btn, cancel_btn):
        controls.addWidget(w)
    layout.addLayout(controls)
    status = QtWidgets.QLabel()
    status.setWordWrap(True)
    layout.addWidget(status)

    def send():
        """Send the ticked arms' slider poses."""
        targets = {arm: p.values() for arm, p in panels.items() if p.enabled.isChecked()}
        if not targets:
            node.status = 'tick at least one arm'
            return
        node.send(targets, plan.isChecked(), timeout.value())

    def sync():
        """Put every slider back on the measured pose and follow it again."""
        for panel in panels.values():
            panel.touched = False

    def home():
        """Put every control on the home pose (sends nothing)."""
        for arm, panel in panels.items():
            panel.touched = True
            panel.set_values(node.home[arm])

    def sample():
        """Put the controls on a random skill goal, ticking only its arms (sends nothing)."""
        live.setChecked(False)  # a later field edit must not send the sample: only Send does
        goal = sample_skill_goal(node.skill_goals)
        for arm, panel in panels.items():
            panel.enabled.setChecked(arm in goal['arms'])
            panel.touched = arm in goal['arms']
            if panel.touched:
                panel.set_values(goal['arms'][arm])
        node.status = f"sampled {goal['name']}: not sent, Send sends it"

    def on_released():
        """Send on a slider's release or a field's Enter when live sending is on."""
        if live.isChecked():
            send()

    for panel in panels.values():
        for slider in panel.sliders.values():
            slider.sliderReleased.connect(on_released)
        for field in panel.fields.values():
            field.editingFinished.connect(on_released)
    send_btn.clicked.connect(send)
    cancel_btn.clicked.connect(node.cancel)
    sync_btn.clicked.connect(sync)
    home_btn.clicked.connect(home)
    sample_btn.clicked.connect(sample)

    def tick():
        """Spin ROS once, let untouched sliders follow the measured pose, show the status."""
        if not rclpy.ok():  # rclpy's SIGINT/SIGTERM handler shut the context down
            app.quit()
            return
        for _ in range(10):  # both pose topics (25 Hz each) and the action's replies
            rclpy.spin_once(node, timeout_sec=0.0)
        for arm, panel in panels.items():
            if not panel.touched and node.measured[arm] is not None:
                panel.set_values(pose_to_values(node.measured[arm]))
        waiting = [a for a in ARMS if node.measured[a] is None]
        status.setText(node.status + (f'   (no /{waiting[0]}_grasp_frame_pose yet)'
                                      if waiting else ''))

    timer = QtCore.QTimer()
    timer.timeout.connect(tick)
    timer.start(20)
    window.show()
    try:
        app.exec_()
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
