"""Test when the workspace polygon allows a search and a move, without ROS communication."""

from types import SimpleNamespace

from golem_slam.workspace import Workspace, WorkspaceState

from golem_skills.workspace_bounds import WorkspaceBounds

SQUARE = Workspace([(0, 0), (6, 0), (6, 6), (0, 6)],
                   [(0.45, 0.275), (0.45, -0.275), (-0.2, -0.275), (-0.2, 0.275)], 0.5)


class Bounds(WorkspaceBounds):
    """Bounds on a scripted clock."""

    def __init__(self):
        """Start with nothing heard."""
        self.now = 0.0
        super().__init__(SimpleNamespace(create_subscription=lambda *_, **__: None),
                         clock=lambda: self.now)

    def hear(self, ready, reason='', workspace=None, stopped='', arms_block=False):
        """Receive a state."""
        self.on_state(SimpleNamespace(
            data=WorkspaceState(ready, reason, workspace, stopped, arms_block).to_json()))


def test_nothing_confirmed_bounds_no_step_and_allows_no_search():
    """With no polygon, or no workspace node at all, steps go on as before; searches do not."""
    b = Bounds()
    assert b.inside_workspace(100.0, 0.0, 0.0) == (True, '')
    assert b.ready()[0] is None and 'no workspace state' in b.ready()[1]
    b.hear(False, 'no polygon is confirmed')
    assert b.inside_workspace(100.0, 0.0, 0.0) == (True, '')
    assert b.in_doubt() is None
    assert b.ready() == (None, 'no polygon is confirmed')
    b.now = 5.0
    assert b.inside_workspace(100.0, 0.0, 0.0) == (True, '')


def test_a_confirmed_polygon_bounds_both():
    """A move that ends or passes too near the edge is refused with the reason."""
    b = Bounds()
    b.hear(True, '', SQUARE)
    assert b.ready()[0] is not None
    assert b.inside_workspace(3.0, 3.0, 0.0)[0]
    ok, why = b.inside_workspace(5.4, 3.0, 0.0)
    assert not ok and 'from its edge' in why
    # back in from past the margin, but not further out
    assert b.inside_workspace(4.8, 3.0, 0.0, start=(5.4, 3.0, 0.0))[0]
    assert not b.inside_workspace(5.5, 3.0, 0.0, start=(5.4, 3.0, 0.0))[0]


def test_doubt_and_silence_stop_both():
    """After a map jump, or when the node dies with a polygon in force, nothing moves."""
    b = Bounds()
    b.hear(False, 'the map moved', SQUARE)
    assert b.ready() == (None, 'the map moved') and b.in_doubt() == 'the map moved'
    assert b.inside_workspace(3.0, 3.0, 0.0) == (False, 'the map moved')
    b.hear(True, '', SQUARE)
    b.now = 1.5
    assert b.ready()[0] is None
    assert b.inside_workspace(3.0, 3.0, 0.0) == (False, 'the workspace node has gone silent')


def test_only_arms_in_the_way_end_every_drive():
    """A way too narrow for the arms is one goal's; an arm over a table is every goal's."""
    b = Bounds()
    assert b.arms_block() is None
    b.hear(True, '', SQUARE, 'too narrow')
    assert b.stopped() == 'too narrow' and b.arms_block() is None
    b.hear(True, '', SQUARE, 'an arm is over a table', True)
    assert b.arms_block() == 'an arm is over a table'
    b.now = 5.0
    assert b.arms_block() is None
