"""
Save and list places from a shell.

  ros2 run golem_slam place save <name> [--overwrite]   through the running bringup
  ros2 run golem_slam place list [--dir <places_dir>]   from the folder; needs no bringup

Exits 0 when done, 1 when nothing was saved or no answer came, 2 for bad arguments. A save
already asked for goes on in the bringup when this command is interrupted or gets no answer.
"""
import argparse
import sys

import rclpy
from custom_ros_messages.srv import SavePlace

from golem_slam import places

# s to wait for the save: longer than the node's own two timeouts together
SAVE_TIMEOUT = 60.0


def save(name, overwrite):
    """Ask the running places node to save; return (success, message)."""
    rclpy.init(args=[])
    node = rclpy.create_node('place_command')
    try:
        client = node.create_client(SavePlace, '/places/save')
        if not client.wait_for_service(timeout_sec=5.0):
            return False, '/places/save is not available: is the bringup running with SLAM?'
        future = client.call_async(SavePlace.Request(name=name, overwrite=overwrite))
        rclpy.spin_until_future_complete(node, future, timeout_sec=SAVE_TIMEOUT)
        if not future.done():
            return False, f'no answer in {SAVE_TIMEOUT:.0f} s; check with "place list"'
        return future.result().success, future.result().message
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main(argv=None):
    """Run one command and exit with its status."""
    parser = argparse.ArgumentParser(prog='place', description='Save and list places.')
    commands = parser.add_subparsers(dest='command', required=True)
    saver = commands.add_parser('save', help='save the running map and polygon')
    saver.add_argument('name')
    saver.add_argument('--overwrite', action='store_true', help='replace a place that exists')
    lister = commands.add_parser('list', help='list the saved places')
    lister.add_argument('--dir', default='', help='the folder (default: where places are saved)')
    args = parser.parse_args(argv)
    if args.command == 'list':
        print(places.describe(args.dir or places.storage_dir()))
        sys.exit(0)
    success, message = save(args.name, args.overwrite)
    print(message, file=sys.stdout if success else sys.stderr)
    sys.exit(0 if success else 1)
