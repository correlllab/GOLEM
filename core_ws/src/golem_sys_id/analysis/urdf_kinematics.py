"""Pure-Python URDF kinematics and fixed-base CRBA inertia for the Unitree H1-2."""

from dataclasses import dataclass
import xml.etree.ElementTree as ET

import numpy as np


def _rpy_to_matrix(rpy: np.ndarray) -> np.ndarray:
    """Return 3x3 rotation matrix Rz(yaw) @ Ry(pitch) @ Rx(roll) from URDF rpy (rad)."""
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = np.cos(r), np.sin(r)
    cp, sp = np.cos(p), np.sin(p)
    cy, sy = np.cos(y), np.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def _axis_angle_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    """Return 3x3 Rodrigues rotation matrix for unit axis and angle (rad)."""
    a = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(a)
    if norm == 0.0 or angle == 0.0:
        return np.eye(3, dtype=np.float64)
    a = a / norm
    c, s = np.cos(angle), np.sin(angle)
    k = np.array([[0.0, -a[2], a[1]], [a[2], 0.0, -a[0]], [-a[1], a[0], 0.0]])
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(a, a)


def _skew(v: np.ndarray) -> np.ndarray:
    """Return 3x3 skew-symmetric matrix [v]_x."""
    return np.array([
        [0.0, -v[2], v[1]],
        [v[2], 0.0, -v[0]],
        [-v[1], v[0], 0.0],
    ], dtype=np.float64)


def _rot_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """Return unit quaternion (w, x, y, z) from 3x3 rotation matrix."""
    tr = float(np.trace(r))
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        q = np.array([0.25 * s, (r[2, 1] - r[1, 2]) / s,
                      (r[0, 2] - r[2, 0]) / s, (r[1, 0] - r[0, 1]) / s])
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2])
        q = np.array([(r[2, 1] - r[1, 2]) / s, 0.25 * s,
                      (r[0, 1] + r[1, 0]) / s, (r[0, 2] + r[2, 0]) / s])
    elif r[1, 1] > r[2, 2]:
        s = 2.0 * np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2])
        q = np.array([(r[0, 2] - r[2, 0]) / s, (r[0, 1] + r[1, 0]) / s,
                      0.25 * s, (r[1, 2] + r[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1])
        q = np.array([(r[1, 0] - r[0, 1]) / s, (r[0, 2] + r[2, 0]) / s,
                      (r[1, 2] + r[2, 1]) / s, 0.25 * s])
    return q / np.linalg.norm(q)


@dataclass
class _Link:
    """Rigid link inertial properties in the link frame."""

    name: str
    mass: float
    com: np.ndarray
    inertia_origin: np.ndarray  # 3x3 inertia about link origin in link frame


@dataclass
class _Joint:
    """URDF joint connecting parent link to child link."""

    name: str
    joint_type: str
    parent: str
    child: str
    xyz: np.ndarray
    rot: np.ndarray
    axis: np.ndarray


class UrdfModel:
    """Fixed-base URDF kinematic and inertial model (FK and exact CRBA diagonal)."""

    def __init__(self, urdf_path: str):
        """Parse link inertias and joint tree from urdf_path."""
        root = ET.parse(urdf_path).getroot()
        self.links = {}
        for elem in root.findall('link'):
            name = elem.attrib['name']
            inertial = elem.find('inertial')
            if inertial is None:
                self.links[name] = _Link(name, 0.0, np.zeros(3), np.zeros((3, 3)))
                continue
            mass_el = inertial.find('mass')
            mass = float(mass_el.attrib['value']) if mass_el is not None else 0.0
            orig = inertial.find('origin')
            xyz = (np.fromstring(orig.attrib.get('xyz', '0 0 0'), sep=' ')
                   if orig is not None else np.zeros(3))
            rpy = (np.fromstring(orig.attrib.get('rpy', '0 0 0'), sep=' ')
                   if orig is not None else np.zeros(3))
            r_in = _rpy_to_matrix(rpy)
            in_el = inertial.find('inertia')
            if in_el is not None:
                ixx = float(in_el.attrib.get('ixx', 0.0))
                ixy = float(in_el.attrib.get('ixy', 0.0))
                ixz = float(in_el.attrib.get('ixz', 0.0))
                iyy = float(in_el.attrib.get('iyy', 0.0))
                iyz = float(in_el.attrib.get('iyz', 0.0))
                izz = float(in_el.attrib.get('izz', 0.0))
                i_com = np.array([
                    [ixx, ixy, ixz],
                    [ixy, iyy, iyz],
                    [ixz, iyz, izz],
                ], dtype=np.float64)
            else:
                i_com = np.zeros((3, 3), dtype=np.float64)
            # Rotate COM inertia into link frame, then shift to link origin via parallel axis.
            i_link_com = r_in @ i_com @ r_in.T
            c_skew = _skew(xyz)
            i_origin = i_link_com - mass * (c_skew @ c_skew)
            self.links[name] = _Link(name, mass, xyz, i_origin)

        self.joints = {}
        self.children = {name: [] for name in self.links}
        child_set = set()
        for elem in root.findall('joint'):
            name = elem.attrib['name']
            jtype = elem.attrib['type']
            parent = elem.find('parent').attrib['link']
            child = elem.find('child').attrib['link']
            orig = elem.find('origin')
            xyz = (np.fromstring(orig.attrib.get('xyz', '0 0 0'), sep=' ')
                   if orig is not None else np.zeros(3))
            rpy = (np.fromstring(orig.attrib.get('rpy', '0 0 0'), sep=' ')
                   if orig is not None else np.zeros(3))
            ax_el = elem.find('axis')
            axis = (np.fromstring(ax_el.attrib.get('xyz', '1 0 0'), sep=' ')
                    if ax_el is not None else np.array([1.0, 0.0, 0.0]))
            norm = np.linalg.norm(axis)
            if norm > 0.0:
                axis = axis / norm
            j = _Joint(name, jtype, parent, child, xyz, _rpy_to_matrix(rpy), axis)
            self.joints[name] = j
            self.children.setdefault(parent, []).append(j)
            child_set.add(child)

        roots = [name for name in self.links if name not in child_set]
        if len(roots) != 1:
            raise ValueError(f'Expected 1 root link in {urdf_path}, found {roots}')
        self.root_link = roots[0]

        # Build topological order (BFS from root).
        self.topo_joints = []
        queue = [self.root_link]
        while queue:
            parent = queue.pop(0)
            for j in self.children.get(parent, []):
                self.topo_joints.append(j)
                queue.append(j.child)

    def forward_kinematics(self, q_map: dict) -> dict:
        """Return {link_name: (pos_3, rot_3x3)} in the root link frame for joint dict q_map."""
        poses = {self.root_link: (np.zeros(3, dtype=np.float64), np.eye(3, dtype=np.float64))}
        for j in self.topo_joints:
            p_pos, p_rot = poses[j.parent]
            is_rot = j.joint_type in ('revolute', 'continuous')
            angle = float(q_map.get(j.name, 0.0)) if is_rot else 0.0
            c_pos = p_pos + p_rot @ j.xyz
            c_rot = p_rot @ j.rot @ _axis_angle_matrix(j.axis, angle)
            poses[j.child] = (c_pos, c_rot)
        return poses

    def frame_quat_wxyz(self, q_map: dict, link_name: str) -> np.ndarray:
        """Return quaternion (w, x, y, z) of link_name in the root frame."""
        _, rot = self.forward_kinematics(q_map)[link_name]
        return _rot_to_quat_wxyz(rot)

    def crba_diagonal(self, q_map: dict, joint_names: list) -> dict:
        """Return exact fixed-base M(q)[j, j] (kg*m^2) for each revolute joint in joint_names."""
        poses = self.forward_kinematics(q_map)
        # Express each link's inertia in root frame about root origin (parallel axis),
        # then propagate composite (mass, mass*com, I_root_origin) bottom-up.
        comp_m = {}
        comp_mc = {}
        comp_i = {}
        for name, link in self.links.items():
            pos, rot = poses[name]
            m = link.mass
            com_w = pos + rot @ link.com
            i_com_l = link.inertia_origin + m * (_skew(link.com) @ _skew(link.com))
            i_com_w = rot @ i_com_l @ rot.T
            c_skew = _skew(com_w)
            comp_m[name] = m
            comp_mc[name] = m * com_w
            comp_i[name] = i_com_w - m * (c_skew @ c_skew)

        for j in reversed(self.topo_joints):
            comp_m[j.parent] += comp_m[j.child]
            comp_mc[j.parent] += comp_mc[j.child]
            comp_i[j.parent] += comp_i[j.child]

        out = {}
        for jname in joint_names:
            j = self.joints[jname]
            pos_j, rot_j = poses[j.child]
            axis_w = rot_j @ j.axis
            m_sub = comp_m[j.child]
            mc_sub = comp_mc[j.child]
            i_orig = comp_i[j.child]
            if m_sub <= 0.0:
                out[jname] = 0.0
                continue
            com_sub = mc_sub / m_sub
            # Shift composite inertia from root origin to joint origin pos_j:
            # I_joint = I_com + m * [com - pos_j]_x^T [com - pos_j]_x
            c0 = _skew(com_sub)
            i_com_sub = i_orig + m_sub * (c0 @ c0)
            r = com_sub - pos_j
            r_skew = _skew(r)
            i_joint = i_com_sub - m_sub * (r_skew @ r_skew)
            out[jname] = float(axis_w @ i_joint @ axis_w)
        return out

    def crba_free_base_diagonal(self, q_map: dict, joint_names: list) -> dict:
        """
        Return floating-base effective inertia I_free = M_jj - M_jb M_bb^-1 M_bj (kg*m^2).

        Models one active joint moving while all other body joints are braked (rigid)
        and the 6-DOF base is free to recoil (exact lower bound for a gantry-hung test).
        """
        poses = self.forward_kinematics(q_map)
        comp_m = {}
        comp_mc = {}
        comp_i = {}
        for name, link in self.links.items():
            pos, rot = poses[name]
            m = link.mass
            com_w = pos + rot @ link.com
            i_com_l = link.inertia_origin + m * (_skew(link.com) @ _skew(link.com))
            i_com_w = rot @ i_com_l @ rot.T
            c_skew = _skew(com_w)
            comp_m[name] = m
            comp_mc[name] = m * com_w
            comp_i[name] = i_com_w - m * (c_skew @ c_skew)

        for j in reversed(self.topo_joints):
            comp_m[j.parent] += comp_m[j.child]
            comp_mc[j.parent] += comp_mc[j.child]
            comp_i[j.parent] += comp_i[j.child]

        # Whole-body 6x6 spatial inertia about root origin: [lin_vel; ang_vel].
        m_tot = comp_m[self.root_link]
        mc_tot = comp_mc[self.root_link]
        i_tot = comp_i[self.root_link]
        mc_skew = _skew(mc_tot)
        m_bb = np.zeros((6, 6), dtype=np.float64)
        m_bb[:3, :3] = m_tot * np.eye(3)
        m_bb[:3, 3:] = -mc_skew
        m_bb[3:, :3] = mc_skew
        m_bb[3:, 3:] = i_tot

        out = {}
        for jname in joint_names:
            j = self.joints[jname]
            pos_j, rot_j = poses[j.child]
            axis_w = rot_j @ j.axis
            m_sub = comp_m[j.child]
            mc_sub = comp_mc[j.child]
            i_orig = comp_i[j.child]
            if m_sub <= 0.0:
                out[jname] = 0.0
                continue
            com_sub = mc_sub / m_sub
            c0 = _skew(com_sub)
            i_com_sub = i_orig + m_sub * (c0 @ c0)
            r = com_sub - pos_j
            r_skew = _skew(r)
            i_joint = i_com_sub - m_sub * (r_skew @ r_skew)
            m_jj = float(axis_w @ i_joint @ axis_w)

            # Spatial coupling M_bj = [p_dot_sub; L_origin_sub] for unit joint speed:
            # linear momentum = m_sub * (axis_w x (com_sub - pos_j))
            # angular momentum about root origin = I_com_sub @ axis_w + com_sub x lin_mom
            lin_mom = m_sub * np.cross(axis_w, r)
            ang_mom = i_com_sub @ axis_w + np.cross(com_sub, lin_mom)
            m_bj = np.concatenate([lin_mom, ang_mom])
            recoil = float(m_bj @ np.linalg.solve(m_bb, m_bj))
            out[jname] = max(0.0, m_jj - recoil)
        return out
