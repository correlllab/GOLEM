"""Keep planned arm paths off the voxels of observed obstacles: ObstacleChecker.

The planner node turns each obstacle cloud (the SLAM OctoMap's occupied centres, the head
camera's depth points) into points in the pelvis frame and hands them here once per plan.
ObstacleChecker drops the points on the robot itself (within its collision spheres at the
measured pose, padded) and near the arms' start and goal grasp frames (so a hand may start on,
and end at, the object it grasps), voxelises the rest per source, and then answers, for each
arm pose the planner tries, whether an arm sphere comes within its radius plus a padding (plus
the source's inflation) of an obstacle point. The voxel grid finds the spheres whose cube may
hold one, and the exact distances to the points in that cube decide.

The self filter reaches at least as far as the check (self_padding >= padding), so the arms
at the measured pose are never in collision: a plan never fails at its own start.
"""
from dataclasses import dataclass

import numpy as np
import pinocchio as pin
from scipy.spatial import cKDTree

__all__ = ['ArmSpheres', 'DEFAULT_OBSTACLES', 'ObstacleChecker', 'ObstacleSettings',
           'VoxelGrid', 'obstacles_text']

# The clouds a plan keeps the arms off by default, each with the radius (m) around its points:
# golem_slam's OctoMap centres (half its 0.10 m resolution, config/<robot>/octomap.yaml) and
# the head RealSense's depth points, as they are.
OCTOMAP_CLOUD = ('/octomap_point_cloud_centers', 0.05)
HEAD_CAMERA_CLOUD = ('/realsense/head/depth/color/points', 0.0)
DEFAULT_OBSTACLES = (OCTOMAP_CLOUD, HEAD_CAMERA_CLOUD)


def obstacles_text(clouds) -> str:
    """Return clouds ((topic, m), ...) as planner.launch.py's obstacles text."""
    return ','.join(f'{topic}={inflation:g}' for topic, inflation in clouds)


@dataclass(frozen=True)
class ObstacleSettings:
    """Hold the obstacle check's settings; every value in m, the region in the pelvis frame."""

    voxel_size: float = 0.04
    # how close an arm sphere may come to an occupied voxel
    padding: float = 0.03
    # points within a body sphere's radius plus this, at the measured pose, are the robot
    self_padding: float = 0.05
    # points within this of an arm's grasp frame at its start or goal are ignored
    endpoint_clearance: float = 0.12
    # (x min, x max, y min, y max, z min, z max): the volume voxelised around the pelvis
    region: tuple = (-0.6, 1.4, -1.4, 1.4, -1.2, 1.4)

    def check(self):
        """Raise ValueError for a setting the checker cannot run with."""
        if self.self_padding < self.padding:
            raise ValueError(f'self_padding ({self.self_padding}) must be at least padding '
                             f'({self.padding}), or the measured pose could be in collision')
        if not self.voxel_size > 0.0:
            raise ValueError(f'voxel_size must be positive, not {self.voxel_size}')
        for name in ('padding', 'self_padding', 'endpoint_clearance'):
            value = getattr(self, name)
            if not (np.isfinite(value) and value >= 0.0):
                raise ValueError(f'{name} must be finite and not negative, not {value}')
        region = tuple(float(v) for v in self.region)
        if len(region) != 6 or not all(np.isfinite(region)) or not (
                region[0] < region[1] and region[2] < region[3] and region[4] < region[5]):
            raise ValueError(f'region must be (x min, x max, y min, y max, z min, z max) with '
                             f'each min below its max, not {self.region}')


class VoxelGrid:
    """Points on a regular grid, with O(1) box queries (a summed-volume table).

    It keeps the points inside its region (points), and a tree of them for exact distances:
    a depth camera gives close to a million points, and a plan asks at hundreds of arm poses.
    """

    def __init__(self, points, voxel_size, region):
        """Voxelise points ((N, 3) m) within region (x0, x1, y0, y1, z0, z1) at voxel_size m."""
        self.voxel_size = float(voxel_size)
        self.origin = np.array(region[0::2], dtype=float)
        upper = np.array(region[1::2], dtype=float)
        self.shape = np.maximum(np.ceil((upper - self.origin) / self.voxel_size), 1).astype(int)
        occupied = np.zeros(self.shape, dtype=np.int32)
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        self.points = np.empty((0, 3))
        if len(points):
            index = np.floor((points - self.origin) / self.voxel_size).astype(int)
            inside = np.all((index >= 0) & (index < self.shape), axis=1)
            self.points = points[inside]
            index = index[inside]
            occupied[index[:, 0], index[:, 1], index[:, 2]] = 1
        self.count = int(occupied.sum())
        # table[i, j, k]: occupied voxels with index below (i, j, k) on every axis
        table = np.zeros(self.shape + 1, dtype=np.int32)
        table[1:, 1:, 1:] = occupied.cumsum(0).cumsum(1).cumsum(2)
        self.table = table
        self.tree = cKDTree(self.points, balanced_tree=False)

    def occupied_in_boxes(self, centers, half_widths):
        """Return, per box, whether a voxel it overlaps is occupied.

        centers: (M, 3) m; half_widths: (M,) m. A box outside the grid reads as free.
        """
        centers = np.asarray(centers, dtype=float).reshape(-1, 3)
        half = np.asarray(half_widths, dtype=float).reshape(-1, 1)
        low = np.floor((centers - half - self.origin) / self.voxel_size).astype(int)
        high = np.floor((centers + half - self.origin) / self.voxel_size).astype(int) + 1
        low = np.clip(low, 0, self.shape)
        high = np.clip(high, 0, self.shape)
        t = self.table
        x0, y0, z0 = low.T
        x1, y1, z1 = high.T
        total = (t[x1, y1, z1] - t[x0, y1, z1] - t[x1, y0, z1] - t[x1, y1, z0]
                 + t[x0, y0, z1] + t[x0, y1, z0] + t[x1, y0, z0] - t[x0, y0, z0])
        return total > 0

    def within(self, centers, reaches):
        """Return, per sphere, whether a point lies within reach (m) of its centre (m)."""
        centers = np.asarray(centers, dtype=float).reshape(-1, 3)
        reaches = np.asarray(reaches, dtype=float).reshape(-1)
        hit = self.occupied_in_boxes(centers, reaches)
        near = np.flatnonzero(hit)
        if len(near):
            hit[near] = self.tree.query(centers[near])[0] <= reaches[near]
        return hit


class ArmSpheres:
    """Place a robot's collision spheres (its sphere URDF) at a body pose."""

    def __init__(self, profile):
        """Load the profile's sphere model; the arm spheres are those the IK joints move.

        ValueError for a profile without a self-collision model.
        """
        if profile.collision is None:
            raise ValueError(f'robot {profile.robot} has no collision sphere model')
        model, geometry, _ = pin.buildModelsFromUrdf(profile.collision[0])
        self.model, self.geometry = model, geometry
        self.data, self.geometry_data = model.createData(), pin.GeometryData(geometry)
        names = list(profile.body_joints)
        # the model's q index of each body joint; joints the model has beyond them stay at 0
        self.q_index = np.array([model.joints[model.getJointId(n)].idx_q for n in names])
        moving = {model.getJointId(n) for n in profile.enabled_joints}
        self.radii = np.array([g.geometry.radius for g in geometry.geometryObjects])
        self.links = [model.frames[g.parentFrame].name for g in geometry.geometryObjects]

        def moved(joint_id):
            """Return whether an IK joint moves joint_id (it or an ancestor is one)."""
            while joint_id > 0:
                if joint_id in moving:
                    return True
                joint_id = model.parents[joint_id]
            return False
        self.arm = np.array([moved(g.parentJoint) for g in geometry.geometryObjects])

    def centers(self, body_q):
        """Return every sphere's centre ((K, 3) m, pelvis frame) at body_q (rad per body joint)."""
        q = pin.neutral(self.model)
        q[self.q_index] = body_q
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateGeometryPlacements(self.model, self.data, self.geometry, self.geometry_data)
        return np.array([placement.translation for placement in self.geometry_data.oMg])


class ObstacleChecker:
    """Say whether an arm pose comes too close to the obstacles of one plan (module doc)."""

    def __init__(self, spheres, sources, measured_q, clear_points, settings):
        """Voxelise the sources' points, less the robot's own and those near clear_points.

        spheres: an ArmSpheres; sources: [(name, (N, 3) points in the pelvis frame, inflation
        m)], the inflation added around each point (half a voxel for an OctoMap's centres);
        measured_q: rad per body joint; clear_points: (P, 3) m, the grasp frames' start and goal
        positions; settings: ObstacleSettings.
        """
        settings.check()
        self.spheres, self.settings = spheres, settings
        body = spheres.centers(measured_q)
        clear_points = np.asarray(clear_points, dtype=float).reshape(-1, 3)
        self.grids = []
        self.summary = []
        for name, points, inflation in sources:
            points = np.asarray(points, dtype=float).reshape(-1, 3)
            keep = np.ones(len(points), dtype=bool)
            if len(points):
                reach = spheres.radii + settings.self_padding + inflation
                for center, radius in zip(body, reach):
                    keep &= np.sum((points - center) ** 2, axis=1) > radius ** 2
                for center in clear_points:
                    keep &= (np.sum((points - center) ** 2, axis=1)
                             > (settings.endpoint_clearance + inflation) ** 2)
            grid = VoxelGrid(points[keep], settings.voxel_size, settings.region)
            self.grids.append((name, grid, float(inflation)))
            self.summary.append(f'{name}: {grid.count} voxels')
        self.arm_radii = spheres.radii[spheres.arm]
        self.arm_links = [link for link, arm in zip(spheres.links, spheres.arm) if arm]

    def blocked(self, body_qs):
        """Return, per body q (rad per body joint), whether failure() names an obstacle.

        One grid query per source answers for every sphere of every pose.
        """
        centers = np.array([self.spheres.centers(q)[self.spheres.arm] for q in body_qs])
        blocked = np.zeros(len(centers), dtype=bool)
        for _, grid, inflation in self.grids:
            reaches = self.arm_radii + self.settings.padding + inflation
            hit = grid.within(centers, np.tile(reaches, len(centers)))
            blocked |= hit.reshape(len(centers), -1).any(axis=1)
        return blocked

    def failure(self, body_q, name):
        """Return why body_q (called name) brings an arm sphere too near an obstacle, or ''."""
        centers = self.spheres.centers(body_q)[self.spheres.arm]
        for source, grid, inflation in self.grids:
            hit = grid.within(centers, self.arm_radii + self.settings.padding + inflation)
            if np.any(hit):
                index = int(np.argmax(hit))
                x, y, z = centers[index]
                return (f'{name} brings {self.arm_links[index]} within '
                        f'{self.settings.padding:.3f} m of an obstacle ({source}) near '
                        f'({x:.3f}, {y:.3f}, {z:.3f}) in the pelvis frame')
        return ''
