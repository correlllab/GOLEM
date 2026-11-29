"""Run every ROS test of the package on DDS domain 98, never 0 (the real robots) or 1 (the sim)."""
import os

os.environ['ROS_DOMAIN_ID'] = '98'
