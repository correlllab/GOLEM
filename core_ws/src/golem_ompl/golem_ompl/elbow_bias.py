"""
Elbows-out posture geometry, cost and guard helpers for humanoid arm planning.

On both Unitree H1-2 and G1 (pelvis frame: +X forward, +Y left, +Z up):
  * left_shoulder_roll_joint > 0 abducts the left upper arm outward (+Y);
  * right_shoulder_roll_joint < 0 abducts the right upper arm outward (-Y);
  * an elbow sits outward of its shoulder when (y_elbow - y_shoulder) > 0 on
    the left arm and (y_shoulder - y_elbow) > 0 on the right arm.

ElbowOutModel inspects the Pinocchio model once so it works identically on H1-2
and G1 and turns itself off cleanly on synthetic models that lack those joints
and links.
"""
import numpy as np


# (arm, shoulder_roll joint name, outward roll sign, shoulder link, elbow link)
_ARM_SPECS = (
    ('left', 'left_shoulder_roll_joint', 1.0,
     'left_shoulder_pitch_link', 'left_elbow_link'),
    ('right', 'right_shoulder_roll_joint', -1.0,
     'right_shoulder_pitch_link', 'right_elbow_link'),
)


class ElbowOutModel:
    """Measure elbows-out clearance and posture cost on a humanoid RobotModel."""

    def __init__(self, robot_model):
        """Inspect `robot_model` for shoulder-roll indices and shoulder/elbow frames."""
        self.robot_model = robot_model
        # arm -> dict(roll_idx, sign, shoulder_link, elbow_link)
        self.arms = {}
        reduced = getattr(robot_model, 'model_body_reduced', None)
        body = getattr(robot_model, 'model_body', None)
        if reduced is None or body is None:
            return
        if not (hasattr(reduced, 'names') and hasattr(body, 'existFrame')):
            return

        # reduced joint name -> index in q_reduced
        q_idx = {}
        for jid in range(1, reduced.njoints):
            q_idx[reduced.names[jid]] = int(reduced.joints[jid].idx_q)

        for arm, roll_joint, sign, shoulder_link, elbow_link in _ARM_SPECS:
            if (roll_joint in q_idx
                    and body.existFrame(shoulder_link)
                    and body.existFrame(elbow_link)):
                self.arms[arm] = {
                    'roll_idx': q_idx[roll_joint],
                    'sign': sign,
                    'shoulder_link': shoulder_link,
                    'elbow_link': elbow_link,
                }

    @property
    def available(self):
        """Return True when at least one humanoid arm's roll joint and elbow link exist."""
        return bool(self.arms)

    def active_arms(self, active_mask):
        """Return the tuple of arms whose shoulder-roll joint is active in `active_mask`."""
        return tuple(
            arm for arm, spec in self.arms.items()
            if active_mask[spec['roll_idx']]
        )

    def outward_roll(self, q_reduced, arm):
        """Return signed outward shoulder roll [rad] for `arm` (> 0 = elbows out)."""
        spec = self.arms[arm]
        return float(spec['sign'] * q_reduced[spec['roll_idx']])

    def outward_y(self, body_q, arm):
        """Return signed lateral elbow offset from shoulder [m] (> 0 = elbows out)."""
        spec = self.arms[arm]
        y_shoulder = float(self.robot_model.get_frame_position(
            spec['shoulder_link'], body_q)[1])
        y_elbow = float(self.robot_model.get_frame_position(
            spec['elbow_link'], body_q)[1])
        return float(spec['sign'] * (y_elbow - y_shoulder))

    def guard_floors(self, start_q_reduced, goal_q_reduced, start_body_q,
                     goal_body_q, active_arms, min_roll, min_y):
        """
        Return {arm: (roll_floor, y_floor)} for active arms, never stricter than endpoints.

        Endpoints already slightly inward are not rejected, while any state that
        collapses further inward than both endpoints and the configured floors is
        rejected during the guarded OMPL pass.
        """
        floors = {}
        for arm in active_arms:
            r0 = self.outward_roll(start_q_reduced, arm)
            r1 = self.outward_roll(goal_q_reduced, arm)
            y0 = self.outward_y(start_body_q, arm)
            y1 = self.outward_y(goal_body_q, arm)
            floors[arm] = (min(float(min_roll), r0, r1),
                           min(float(min_y), y0, y1))
        return floors

    def apply_roll_bounds(self, lower, upper, floors):
        """Narrow shoulder-roll sampling bounds [lower, upper] to stay above each arm's floor."""
        lo = np.copy(lower)
        hi = np.copy(upper)
        for arm, (roll_floor, _) in floors.items():
            spec = self.arms[arm]
            idx = spec['roll_idx']
            if spec['sign'] > 0.0:
                lo[idx] = max(lo[idx], min(roll_floor, hi[idx]))
            else:
                hi[idx] = min(hi[idx], max(-roll_floor, lo[idx]))
        return lo, hi

    def collapse_failure(self, q_reduced, body_q, floors, name, margin=1e-4):
        """Return why `q_reduced` collapses an active elbow inward past `floors`, or ''."""
        for arm, (roll_floor, y_floor) in floors.items():
            roll = self.outward_roll(q_reduced, arm)
            if roll + margin < roll_floor:
                return (f'{name} collapses {arm} shoulder roll inward '
                        f'(outward={roll:.3f} rad < {roll_floor:.3f} rad)')
            out_y = self.outward_y(body_q, arm)
            if out_y + margin < y_floor:
                return (f'{name} collapses {arm} elbow inward '
                        f'(outward_y={out_y:.3f} m < {y_floor:.3f} m)')
        return ''

    def is_collapsed(self, q_reduced, body_q, arms, min_roll, min_y):
        """Return True if any arm in `arms` has its shoulder roll or elbow below the floors."""
        for arm in arms:
            if arm not in self.arms:
                continue
            if (self.outward_roll(q_reduced, arm) < min_roll
                    or self.outward_y(body_q, arm) < min_y):
                return True
        return False

    def posture_cost(self, q_reduced, body_q, arms, preferred_roll, min_roll, min_y):
        """
        Return a non-negative elbows-out cost (lower = more elbows-out) over `arms`.

        Gently prefers outward shoulder roll >= `preferred_roll` and strongly
        penalizes inward collapse below `min_roll` or `min_y`.
        """
        cost = 0.0
        for arm in arms:
            if arm not in self.arms:
                continue
            roll = self.outward_roll(q_reduced, arm)
            out_y = self.outward_y(body_q, arm)
            if roll < preferred_roll:
                cost += (preferred_roll - roll) ** 2
            if roll < min_roll:
                cost += 10.0 * (min_roll - roll) ** 2
            if out_y < min_y:
                cost += 100.0 * (min_y - out_y) ** 2
        return float(cost)

    def ik_bias_target_and_cost(self, q_reduced_base, arms, preferred_roll, ik_cost):
        """
        Return (target_q, cost_vector) for a Pink PostureTask biasing `arms` elbows-out.

        Only the active arms' shoulder-roll joints carry non-zero weight, so the
        null-space pulls elbows outward without fighting other joints.
        """
        nq = int(self.robot_model.model_body_reduced.nq)
        target = np.array(q_reduced_base, dtype=float)
        weights = np.zeros(nq, dtype=float)
        lo = np.asarray(self.robot_model.model_body_reduced.lowerPositionLimit, dtype=float)
        hi = np.asarray(self.robot_model.model_body_reduced.upperPositionLimit, dtype=float)
        for arm in arms:
            if arm not in self.arms:
                continue
            spec = self.arms[arm]
            idx = spec['roll_idx']
            target[idx] = float(np.clip(spec['sign'] * preferred_roll, lo[idx], hi[idx]))
            weights[idx] = float(ik_cost)
        return target, weights
