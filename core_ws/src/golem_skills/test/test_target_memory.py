"""Test the object memory: what it remembers, holds and releases, and when it trusts a hint."""

import pytest

from golem_skills.target_memory import (
    MEMORY_MAX_AGE_SEC, MEMORY_MAX_MOVED_M, ObjectMemory, memory_key)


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


def test_an_unknown_source_is_refused():
    """Only the listed sources write the memory."""
    with pytest.raises(ValueError):
        ObjectMemory().remember('a', (0, 0, 0), 'x', 0.0, 'lidar')
