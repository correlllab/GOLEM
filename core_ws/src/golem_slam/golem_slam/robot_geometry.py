"""
Reduce URDF collision geometry to per-link bounding boxes; small rotation helpers.

Every collision element (mesh, box, cylinder, sphere) is reduced to its
axis-aligned bounding box in its link's frame. The boxes are conservative:
a point inside the real geometry is always inside its box.
"""

import os
import struct
import xml.etree.ElementTree as ET

import numpy as np


def rpy_to_matrix(roll, pitch, yaw):
    """Return the rotation of URDF rpy (rad, fixed axes): R = Rz(yaw) Ry(pitch) Rx(roll)."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def quat_to_matrix(x, y, z, w):
    """Return the rotation matrix of a quaternion, normalising it; identity for zero."""
    n = x * x + y * y + z * z + w * w
    s = 2.0 / n if n > 0.0 else 0.0
    return np.array([
        [1 - s * (y * y + z * z), s * (x * y - z * w), s * (x * z + y * w)],
        [s * (x * y + z * w), 1 - s * (x * x + z * z), s * (y * z - x * w)],
        [s * (x * z - y * w), s * (y * z + x * w), 1 - s * (x * x + y * y)],
    ])


def matrix_to_quat(r):
    """Return (x, y, z, w) for a proper rotation matrix."""
    tr = r[0, 0] + r[1, 1] + r[2, 2]
    if tr > 0.0:
        s = 2.0 * np.sqrt(tr + 1.0)
        return ((r[2, 1] - r[1, 2]) / s, (r[0, 2] - r[2, 0]) / s,
                (r[1, 0] - r[0, 1]) / s, 0.25 * s)
    i = int(np.argmax([r[0, 0], r[1, 1], r[2, 2]]))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = 2.0 * np.sqrt(1.0 + r[i, i] - r[j, j] - r[k, k])
    q = [0.0, 0.0, 0.0]
    q[i] = 0.25 * s
    q[j] = (r[j, i] + r[i, j]) / s
    q[k] = (r[k, i] + r[i, k]) / s
    return q[0], q[1], q[2], (r[k, j] - r[j, k]) / s


def transform_to_rt(transform):
    """Return (3x3 rotation, translation) of a geometry_msgs/Transform."""
    q = transform.rotation
    t = transform.translation
    return quat_to_matrix(q.x, q.y, q.z, q.w), np.array([t.x, t.y, t.z])


def rotation_aligning(a, b):
    """Return the smallest rotation taking direction a onto direction b."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c < -1.0 + 1e-9:
        # Antiparallel: rotate pi about any axis perpendicular to a.
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]])
    return np.eye(3) + vx + vx @ vx / (1.0 + c)


def load_stl_vertices(path):
    """Return the vertices of a binary or ASCII STL as an (N, 3) array."""
    with open(path, 'rb') as f:
        data = f.read()
    if len(data) >= 84:
        (count,) = struct.unpack_from('<I', data, 80)
        if 84 + 50 * count == len(data):
            tri = np.frombuffer(data, dtype=np.dtype([
                ('normal', '<f4', 3), ('v', '<f4', (3, 3)), ('attr', '<u2')]),
                count=count, offset=84)
            return tri['v'].reshape(-1, 3).astype(np.float64)
    verts = [line.split()[1:4] for line in data.decode('ascii', 'ignore').splitlines()
             if line.strip().startswith('vertex')]
    return np.array(verts, dtype=np.float64).reshape(-1, 3)


def resolve_mesh_path(filename):
    """Return the file path of a URDF mesh filename (package://, file:// or a path)."""
    if filename.startswith('package://'):
        from ament_index_python.packages import get_package_share_directory
        pkg, _, rel = filename[len('package://'):].partition('/')
        return os.path.join(get_package_share_directory(pkg), rel)
    if filename.startswith('file://'):
        return filename[len('file://'):]
    return filename


def _parse_floats(text, default):
    """Return space-separated floats as an array, or default for no text."""
    return np.array([float(v) for v in text.split()]) if text else np.array(default)


def _geometry_points(geom):
    """Return points whose bounding box bounds the geometry, in the geometry's own frame."""
    if geom.tag == 'mesh':
        scale = _parse_floats(geom.get('scale'), [1.0, 1.0, 1.0])
        return load_stl_vertices(resolve_mesh_path(geom.get('filename'))) * scale
    if geom.tag == 'box':
        half = 0.5 * _parse_floats(geom.get('size'), [0.0, 0.0, 0.0])
        return np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1)
                         for sz in (-1, 1)]) * half
    if geom.tag == 'cylinder':
        r, h = float(geom.get('radius')), 0.5 * float(geom.get('length'))
        return np.array([[-r, -r, -h], [r, r, h]])
    if geom.tag == 'sphere':
        r = float(geom.get('radius'))
        return np.array([[-r, -r, -r], [r, r, r]])
    raise ValueError(f'unsupported collision geometry <{geom.tag}>')


def link_collision_points(urdf_xml):
    """Return {link name: (N, 3) points in the link frame bounding its collision geometry}."""
    root = ET.fromstring(urdf_xml)
    links = {}
    for link in root.findall('link'):
        chunks = []
        for col in link.findall('collision'):
            geom_el = col.find('geometry')
            if geom_el is None or len(geom_el) == 0:
                continue
            pts = _geometry_points(geom_el[0])
            origin = col.find('origin')
            xyz = _parse_floats(origin.get('xyz') if origin is not None else None,
                                [0.0, 0.0, 0.0])
            rpy = _parse_floats(origin.get('rpy') if origin is not None else None,
                                [0.0, 0.0, 0.0])
            chunks.append(pts @ rpy_to_matrix(*rpy).T + xyz)
        if chunks:
            links[link.get('name')] = np.vstack(chunks)
    return links


def link_boxes(urdf_xml, padding):
    """Return {link name: (lo, hi)}, padded (m) axis-aligned boxes in each link's frame."""
    return {name: (pts.min(axis=0) - padding, pts.max(axis=0) + padding)
            for name, pts in link_collision_points(urdf_xml).items()}


def _fixed_offset(root, link, other):
    """Return `other`'s (rotation, translation) in `link`; ValueError if a joint can move them."""
    fixed = {}
    for joint in root.findall('joint'):
        if joint.get('type') == 'fixed':
            origin = joint.find('origin')
            at = {} if origin is None else origin.attrib
            fixed[joint.find('child').get('link')] = (
                joint.find('parent').get('link'),
                rpy_to_matrix(*_parse_floats(at.get('rpy'), [0.0, 0.0, 0.0])),
                _parse_floats(at.get('xyz'), [0.0, 0.0, 0.0]))

    def chain(name):
        """Return {ancestor: (rotation, translation) of `name` in it} over fixed joints."""
        rot, trans = np.eye(3), np.zeros(3)
        found = {name: (rot, trans)}
        while name in fixed:
            name, r, t = fixed[name]
            rot, trans = r @ rot, r @ trans + t
            found[name] = (rot, trans)
        return found

    ours, theirs = chain(link), chain(other)
    for name, (rot, trans) in ours.items():
        if name in theirs:
            r, t = theirs[name]
            return rot.T @ r, rot.T @ (t - trans)
    raise ValueError(f'{link} and {other} are not joined by fixed joints')


def close_gap(boxes, urdf_xml, link, other):
    """
    Lengthen `link`'s box to meet `other`'s, along the axis they stand apart on.

    boxes is link_boxes' result, changed in place; boxes that already meet stay as they are.
    Raises ValueError when a link has no box, a joint between the two can move, or their boxes
    stand apart on more than one of `link`'s axes.
    """
    for name in (link, other):
        if name not in boxes:
            raise ValueError(f'{name} has no collision geometry')
    rot, trans = _fixed_offset(ET.fromstring(urdf_xml), link, other)
    lo, hi = boxes[link]
    far_lo, far_hi = boxes[other]
    corners = np.array([[x, y, z] for x in (far_lo[0], far_hi[0])
                        for y in (far_lo[1], far_hi[1])
                        for z in (far_lo[2], far_hi[2])]) @ rot.T + trans
    far_lo, far_hi = corners.min(axis=0), corners.max(axis=0)
    apart = np.flatnonzero((far_lo > hi) | (far_hi < lo))
    if len(apart) > 1:
        raise ValueError(f'{link} and {other} do not face each other')
    lo, hi = lo.copy(), hi.copy()
    for axis in apart:
        if far_lo[axis] > hi[axis]:
            hi[axis] = far_lo[axis]
        else:
            lo[axis] = far_hi[axis]
    boxes[link] = lo, hi


def points_in_box(points, rot, trans, lo, hi):
    """Return the mask of points (frame F) in box [lo, hi] of a link posed (rot, trans) in F."""
    local = (points - trans) @ rot
    return np.all((local >= lo) & (local <= hi), axis=1)
