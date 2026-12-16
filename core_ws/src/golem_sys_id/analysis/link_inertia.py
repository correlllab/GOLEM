"""
Write each body joint's distal-link inertia about its axis, from the URDF, as JSON.

    python3 link_inertia.py <urdf> <out.json>

Run where pinocchio is installed (the ros container). The value per joint is the diagonal of
the joint-space mass matrix at q = 0 with the pelvis fixed: the inertia of every link beyond
the joint about the joint's axis, with no rotor (the URDF has no armature). Joint names come
from golem_safety's robots/h12.yaml.
"""

import json
import sys

import pinocchio as pin
import sysid_common as common


def main():
    """Write the JSON for the URDF given."""
    urdf, out = sys.argv[1], sys.argv[2]
    model = pin.buildModelFromUrdf(urdf)
    data = model.createData()
    mass = pin.crba(model, data, pin.neutral(model))
    inertia = {}
    for joint in common.joints():
        index = model.joints[model.getJointId(joint['name'])].idx_v
        inertia[joint['name']] = float(mass[index, index])
    with open(out, 'w') as stream:
        json.dump(inertia, stream, indent=1)
    print('wrote', out)


if __name__ == '__main__':
    main()
