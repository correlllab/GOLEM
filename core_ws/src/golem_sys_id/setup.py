"""Install golem_sys_id: its module, console scripts, launch files and safety config."""
import os
from glob import glob

from setuptools import find_packages, setup

package_name = 'golem_sys_id'


def files(pattern):
    """Return the files matching pattern that exist."""
    # A --symlink-install build directory keeps dangling links to files deleted from the
    # source; they are skipped.
    return [path for path in sorted(glob(pattern)) if os.path.exists(path)]


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), files('launch/*.py')),
        # config/<robot>/: golem_safety refuses a config path under another robot's name.
        (os.path.join('share', package_name, 'config', 'h12'), files('config/h12/*.yaml')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='max',
    maintainer_email='maxlconway@gmail.com',
    description='System identification of the H1-2: zero-torque runs recorded to a bag.',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'set_zero_torque = golem_sys_id.set_zero_torque:main',
            'ankle_limits = golem_sys_id.ankle_limits:main',
            'wrist_step = golem_sys_id.wrist_step:main',
            'joint_excite = golem_sys_id.joint_excite:main',
            'collect_hand_calibration = golem_sys_id.hand_calibration.collector:main',
            'solve_hand_calibration = golem_sys_id.hand_calibration.solve_report:main',
        ],
    },
)
