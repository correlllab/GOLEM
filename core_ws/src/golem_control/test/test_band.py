"""Verify BandRelease single-shot toggle contract in both post-start and pre-start modes."""

from golem_control.lifecycle.band import BandRelease


def test_band_release_post_start_calls_once():
    """Verify BandRelease asks once when running with arm pose (or max_wait) and never repeats."""
    band = BandRelease(enabled=True, max_wait=30.0)
    assert band.poll(10.0, None, True, True) is None
    assert band.poll(10.0, 5.0, False, True) is None
    assert band.poll(10.0, 5.0, True, False) is None
    assert band.service_missing is True
    reason = band.poll(10.0, 5.0, True, True)
    assert reason is not None and band.awaiting and band.called
    # Never asks a second time
    assert band.poll(50.0, 5.0, True, True) is None
    assert band.result(True) is True
    assert band.released is True and not band.awaiting
    # Late duplicate result changes nothing
    assert band.result(False) is False
    assert band.released is True


def test_band_release_before_policy():
    """poll_first asks once when may_start and service_ready, then awaits final result."""
    band = BandRelease(enabled=True, max_wait=30.0)
    assert band.poll_first(False, True) is False
    assert band.poll_first(True, False) is False
    assert band.poll_first(True, True) is True
    assert band.poll_first(True, True) is False
    assert band.result(True) is True
    assert band.released is True
