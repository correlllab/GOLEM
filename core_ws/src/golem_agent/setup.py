"""Install the golem_agent Python package, its node and its launch file."""

from setuptools import find_packages, setup

package_name = 'golem_agent'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', ['launch/agent.launch.py']),
        # beside the nodes: chat starts the agent with it
        ('lib/' + package_name, ['scripts/golem_cli.sh']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='maxconway',
    maintainer_email='maxlconway@gmail.com',
    description="Agent node: the robot's data and its skills, arms, hands and navigation",
    license='MIT',
    entry_points={
        'console_scripts': [
            'agent = golem_agent.node:main',
            'chat = golem_agent.chat:main',
        ],
    },
    extras_require={
        'test': [
            'pytest',
        ],
    },
)
