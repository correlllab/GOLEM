import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'golem_control'


def files(pattern):
    """Return the files matching pattern that exist, sorted."""
    return [path for path in sorted(glob(pattern)) if os.path.isfile(path)]


def config_files():
    """Return (install dir, files) for every config file excluding example.*.yaml."""
    entries = []
    top_configs = [
        path for path in sorted(glob('config/*.yaml'))
        if os.path.isfile(path) and not os.path.basename(path).startswith('example.')
    ]
    if top_configs:
        entries.append((os.path.join('share', package_name, 'config'), top_configs))
    for robot_dir in sorted(glob('config/*/')):
        for directory, _, names in sorted(os.walk(robot_dir)):
            paths = sorted(os.path.join(directory, name) for name in names
                           if not name.startswith('example.'))
            paths = [path for path in paths if os.path.isfile(path)]
            if paths:
                entries.append((os.path.join('share', package_name,
                                             os.path.normpath(directory)), paths))
    return entries


def whole_body_policies():
    """Return (install dir, files) for every folder of an H1-2 whole-body policy."""
    return [(os.path.join('share', package_name, os.path.normpath(folder)), files(folder + '*'))
            for folder in sorted(glob('policies/lmg_h12*/'))]


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), files('launch/*.launch.py')),
        # Lower-body & whole-body policies' weights and metadata
        (os.path.join('share', package_name, 'policies', 'walk'),
            files('policies/walk/*')),
        (os.path.join('share', package_name, 'policies', 'fame'),
            files('policies/fame/*')),
        (os.path.join('share', package_name, 'policies', 'almi'),
            files('policies/almi/*')),
        # HOMIE's network with its licence (CC BY-NC-SA 4.0) and README isolated
        (os.path.join('share', package_name, 'policies', 'homie'),
            ['policies/homie/deploy.onnx', 'policies/homie/LICENSE',
             'policies/homie/README.md']),
    ] + whole_body_policies() + config_files(),
    package_data={'': ['py.typed']},
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='maxconway',
    maintainer_email='maxlconway@gmail.com',
    description=(
        'Unified robot control: kinematics, observations, policy inference, '
        'Pink IK, and split/whole-body control nodes.'
    ),
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'lower_control_node = golem_control.ros.lower_node:main',
            'upper_control_node = golem_control.ros.upper_node:main',
            'whole_body_control_node = golem_control.ros.whole_body_node:main',
            'joint_state_publisher = golem_control.ros.joint_state_publisher:main',
            'calibrate_imu = golem_control.calibrate_imu:main',
        ],
    },
)
