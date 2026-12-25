"""Set up the tests: ROS domain 94 (never 0, the real robots' bus), for the nodes some start."""
import os

os.environ['ROS_DOMAIN_ID'] = '94'
