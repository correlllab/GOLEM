"""Install the golem_object_memory Python package."""

from setuptools import find_packages, setup

package_name = 'golem_object_memory'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='maxconway',
    maintainer_email='maxlconway@gmail.com',
    description='Visual memory of where the robot saw things, recalled by text',
    license='MIT',
    extras_require={
        'test': [
            'pytest',
        ],
    },
)
