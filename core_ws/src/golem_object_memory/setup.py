"""Install the golem_object_memory Python package, its node and its launch file."""

from setuptools import find_packages, setup

package_name = 'golem_object_memory'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/object_memory.launch.py']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='maxconway',
    maintainer_email='maxlconway@gmail.com',
    description='Visual memory of where the robot saw things, recalled by text',
    license='MIT',
    entry_points={
        'console_scripts': [
            'object_memory = golem_object_memory.node:main',
        ],
    },
    extras_require={
        'test': [
            'pytest',
        ],
    },
)
