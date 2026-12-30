"""
Test the node parameters that pick the visual servo's box source and measurement.

Starts SkillsBase nodes on a loopback test domain. The file sorts after
test_flake8.py on purpose: flake8 forks workers, and a fork after rclpy has
started its threads can deadlock.
"""

import os

import pytest
import rclpy

from golem_skills.box_sources import DetectionsBoxSource, MemoryBoxSource
from test_heartbeat_halt import DDS_CONFIG

TEST_DOMAIN = 95


@pytest.fixture
def node_with(tmp_path):
    """Yield a builder of SkillsBase nodes with extra parameters, on a loopback test domain."""
    config = tmp_path / 'cyclonedds.xml'
    config.write_text(DDS_CONFIG)
    os.environ['CYCLONEDDS_URI'] = 'file://' + str(config)
    os.environ['ROS_DOMAIN_ID'] = str(TEST_DOMAIN)
    os.environ['ROS_LOCALHOST_ONLY'] = '0'
    made = []

    def build(*params):
        """Start rclpy with `params` (name:=value) and return a SkillsBase."""
        from golem_skills.base import SkillsBase
        args = ['--ros-args', '-p', 'wait_for_services:=false', '-p', 'record_runs:=false']
        for p in params:
            args += ['-p', p]
        rclpy.init(args=args)
        made.append(SkillsBase('box_source_test'))
        return made[-1]

    yield build
    for n in made:
        n.destroy_node()
    rclpy.shutdown()


def test_the_default_source_is_the_memory_with_masks(node_with):
    """With no parameters the servo looks where the memory says and segments with SAM."""
    node = node_with()
    assert isinstance(node.servo_box_source, MemoryBoxSource)
    assert node.get_parameter('servo_box_only').value is False


def test_the_parameter_selects_the_detections_source_on_its_topics(node_with):
    """servo_box_source:=detections reads yolo_server's topics unless others are given."""
    node = node_with('servo_box_source:=detections',
                     'servo_detection_topic_left:=/my_detector/left')
    assert isinstance(node.servo_box_source, DetectionsBoxSource)
    topics = {t.topic_name for t in node.subscriptions}
    assert '/my_detector/left' in topics
    assert '/realsense/right_hand/color/image_rect_raw/compressed/detections' in topics
    assert '/realsense/right_hand/aligned_depth_to_color/image_raw/compressedDepth' in topics


def test_each_camera_is_read_on_its_own_colour_topic(node_with):
    """The hand cameras publish color/image_rect_raw, the head color/image_raw."""
    topics = {t.topic_name for t in node_with().subscriptions}
    colour = {t for t in topics if t.startswith('/realsense/') and '/color/image' in t}
    assert colour == {'/realsense/head/color/image_raw/compressed',
                      '/realsense/left_hand/color/image_rect_raw/compressed',
                      '/realsense/right_hand/color/image_rect_raw/compressed'}
