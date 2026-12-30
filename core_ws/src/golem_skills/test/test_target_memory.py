"""Test the object memory: what it remembers, holds and releases, and when it trusts a hint."""

import numpy as np
import pytest

from golem_skills.target_memory import (
    FRESH_MAX_AGE_SEC, FRESH_MAX_MOVED_M, MEMORY_MAX_AGE_SEC, MEMORY_MAX_MOVED_M, ObjectMemory,
    memory_key)


def test_names_are_matched_case_and_space_insensitively():
    """Names that differ in case and spacing are one entry."""
    m = ObjectMemory()
    m.remember('Red  Block', (1, 2, 3), 'camera_init', 10.0, 'head')
    assert m.recall('red block').point == (1.0, 2.0, 3.0)
    assert memory_key(' Red  Block ') == 'red block'


def test_a_fresh_entry_is_a_hint_and_an_old_or_far_one_is_not():
    """Age and the pelvis's travel since the sighting bound the trust."""
    m = ObjectMemory()
    m.remember('cube', (0.3, 0.2, -0.2), 'camera_init', 100.0, 'head', pelvis=(0, 0, 0))
    assert m.hint('cube', 110.0, (0.1, 0, 0))[0] is not None
    assert 'ago' in m.hint('cube', 100.0 + MEMORY_MAX_AGE_SEC + 1, None)[1]
    assert 'moved' in m.hint('cube', 110.0, (MEMORY_MAX_MOVED_M + 0.1, 0, 0))[1]
    assert 'not in memory' in m.hint('ball', 110.0)[1]


def test_a_held_object_is_no_hint_and_a_release_puts_it_down():
    """A grasp marks the object held; the place moves it to the release point."""
    m = ObjectMemory()
    m.remember('cube', (0.3, 0.2, -0.2), 'camera_init', 1.0, 'head')
    m.hold('cube', 'left', 2.0)
    assert m.held_by('left') == 'cube' and m.held_by('right') is None
    assert 'left hand' in m.hint('cube', 3.0)[1]
    assert m.release('left', (0.4, 0.0, -0.1), 'camera_init', 4.0) == 'cube'
    e = m.recall('cube')
    assert (e.point, e.source, e.held_by) == ((0.4, 0.0, -0.1), 'placed', None)
    assert m.release('left', (0, 0, 0), 'camera_init', 5.0) is None


def test_a_new_hold_lets_go_of_what_the_hand_held_and_a_sighting_ends_a_hold():
    """One object per hand; seeing an object again means it is no longer held."""
    m = ObjectMemory()
    m.hold('a', 'right', 1.0)
    m.hold('b', 'right', 2.0)
    assert m.held_by('right') == 'b' and m.recall('a').held_by is None
    m.remember('b', (0, 0, 0), 'camera_init', 3.0, 'right_hand')
    assert m.held_by('right') is None


def test_what_a_hand_holds_is_as_large_as_its_last_grasp_measured():
    """The reach is the held object's; a grasp nobody measured, or an empty hand, has none."""
    m = ObjectMemory()
    m.hold('pan', 'right', 1.0, 0.3)
    assert m.held_reach('right') == 0.3 and m.held_reach('left') is None
    m.hold('pan', 'right', 2.0)
    assert m.held_reach('right') is None
    m.hold('pan', 'right', 3.0, 0.3)
    m.release('right', (0.4, 0.0, -0.1), 'camera_init', 4.0)
    assert m.held_reach('right') is None


def test_an_unknown_source_is_refused():
    """Only the listed sources write the memory."""
    with pytest.raises(ValueError):
        ObjectMemory().remember('a', (0, 0, 0), 'x', 0.0, 'lidar')


def test_a_recent_hand_camera_entry_is_fresh_and_others_are_not():
    """Freshness needs a hand camera's top, a short age, a still base and no hold."""
    m = ObjectMemory()
    m.remember('cube', (0.3, 0, -0.2), 'camera_init', 10.0, 'left_hand', pelvis=(0, 0, 0),
               top=(0.3, 0, -0.17))
    assert m.fresh('cube', 20.0, (0.05, 0, 0))[0].top == (0.3, 0.0, -0.17)
    assert 'ago' in m.fresh('cube', 10.0 + FRESH_MAX_AGE_SEC + 1, (0, 0, 0))[1]
    assert 'moved' in m.fresh('cube', 20.0, (FRESH_MAX_MOVED_M + 0.01, 0, 0))[1]
    assert 'unknown' in m.fresh('cube', 20.0, None)[1]
    m.remember('ball', (0.3, 0, -0.2), 'camera_init', 10.0, 'head', pelvis=(0, 0, 0),
               top=(0.3, 0, -0.17))
    assert 'not a hand camera' in m.fresh('ball', 20.0, (0, 0, 0))[1]
    m.hold('cube', 'left', 21.0)
    assert 'held' in m.fresh('cube', 22.0, (0, 0, 0))[1]
    m.release('left', (0.4, 0, -0.1), 'camera_init', 23.0, (0, 0, 0))
    assert 'its top unknown' in m.fresh('cube', 24.0, (0, 0, 0))[1]


def test_a_release_with_its_top_known_is_fresh():
    """A place that knows the released object's top writes an entry fresh() accepts."""
    m = ObjectMemory()
    m.hold('cube', 'right', 0.0)
    assert m.release('right', (0.4, -0.2, -0.045), 'camera_init', 10.0, (0, 0, 0),
                     top=(0.4, -0.2, -0.02), bottom=(0.4, -0.2, -0.07)) == 'cube'
    e, why = m.fresh('cube', 20.0, (0, 0, 0))
    assert why is None and e.source == 'placed' and e.top == (0.4, -0.2, -0.02)
    assert e.bottom == (0.4, -0.2, -0.07) and e.held_by is None


def test_noted_and_remembered_names_are_known_once():
    """A goal's target is noted before it is found; names() lists each name once."""
    m = ObjectMemory()
    m.note('Red Block')
    m.remember('red block', (0, 0, 0), 'x', 0.0, 'head')
    m.note('cube')
    assert m.names() == ['Red Block', 'cube']


def test_clear_forgets_every_object_and_hold():
    """A cleared memory recalls nothing, holds nothing and counts what it forgot."""
    m = ObjectMemory()
    m.remember('cube', (0.3, 0.2, -0.2), 'camera_init', 10.0, 'head')
    m.note('ball')
    m.hold('cube', 'right', 11.0)
    assert m.clear() == (2, 1)
    assert m.recall('cube') is None and m.held_by('right') is None and m.names() == []
    assert m.clear() == (0, 0)


def _reset_node(running=None):
    """Return a stand-in node for reset_memory, skill `running` in the slot, and one hold."""
    from types import SimpleNamespace
    from golem_skills.actions.slot import SkillSlot
    slot = SkillSlot()
    if running:
        slot.enter(running)
    m = ObjectMemory()
    m.remember('cube', (0.3, 0.2, -0.2), 'camera_init', 10.0, 'head')
    m.hold('cube', 'left', 11.0)
    log = SimpleNamespace(info=lambda *_: None)
    return SimpleNamespace(object_memory=m, _last_grasp_outcome=object(), _skill_slot=slot,
                           get_logger=lambda: log)


def test_reset_memory_clears_the_memory_holds_and_last_grasp():
    """With no goal running, the service forgets everything and says what it cleared."""
    from types import SimpleNamespace
    from golem_skills.node import SkillsNode
    node = _reset_node()
    r = SkillsNode._on_reset_memory(node, None, SimpleNamespace())
    assert r.success
    assert r.message == 'cleared 1 remembered object(s), 1 hold(s) and the last grasp outcome'
    assert node._last_grasp_outcome is None and node.object_memory.held_by('left') is None
    assert SkillsNode._on_reset_memory(node, None, SimpleNamespace()).success, 'slot not freed'


def test_reset_memory_is_refused_while_a_goal_runs():
    """A running skill goal makes the service refuse and change nothing."""
    from types import SimpleNamespace
    from golem_skills.node import SkillsNode
    node = _reset_node('grasp')
    r = SkillsNode._on_reset_memory(node, None, SimpleNamespace())
    assert not r.success and 'grasp is running' in r.message
    assert node.object_memory.held_by('left') == 'cube' and node._last_grasp_outcome is not None


CORNERS = [(x, y, z) for x in (0.0, 0.1) for y in (0.0, 0.1) for z in (0.0, 0.1)]


def test_an_entry_with_corners_says_which_object_is_meant():
    """Not without corners, when doubted, held or too old; a new sighting ends the doubt."""
    m = ObjectMemory()
    m.remember('cup', (0, 0, 0), 'camera_init', 10.0, 'head')
    assert m.known('cup', 11.0) is None
    m.remember('cup', (0, 0, 0), 'camera_init', 10.0, 'head', corners=CORNERS, by_name=False)
    assert m.known('cup', 11.0).by_name is False
    assert m.known('cup', 10.0 + MEMORY_MAX_AGE_SEC + 1) is None
    m.doubt('cup')
    assert m.known('cup', 11.0) is None and m.hint('cup', 11.0)[0] is not None
    m.remember('cup', (0, 0, 0), 'camera_init', 12.0, 'head', corners=CORNERS)
    assert m.known('cup', 13.0) is not None
    m.hold('cup', 'left', 14.0)
    assert m.known('cup', 15.0) is None


def test_a_placed_object_takes_its_corners_along():
    """They are centred on the middle the place gives; at a bare pinch point there are none."""
    m = ObjectMemory()
    m.remember('cup', (0, 0, 0), 'camera_init', 10.0, 'head', corners=CORNERS, by_name=False)
    m.hold('cup', 'left', 11.0)
    m.release('left', (1.0, 2.0, 3.0), 'camera_init', 12.0, top=(1.0, 2.0, 3.05))
    e = m.known('cup', 13.0)
    assert np.mean(e.corners, axis=0) == pytest.approx([1.0, 2.0, 3.0])
    assert np.ptp(e.corners, axis=0) == pytest.approx([0.1, 0.1, 0.1])
    assert e.by_name is False
    m.hold('cup', 'left', 14.0)
    m.release('left', (1.0, 2.0, 3.0), 'camera_init', 15.0)
    assert m.known('cup', 16.0) is None
