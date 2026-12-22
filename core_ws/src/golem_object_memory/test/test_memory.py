"""Tests of ObjectMemory: the capture contract, live recall, restart recovery and time windows."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEmbedder, frame  # noqa: E402

from golem_object_memory.memory import ObjectMemory, in_time_window  # noqa: E402


class ObjectMemoryTest(unittest.TestCase):
    """Check ObjectMemory against a fake embedder in a temporary data directory."""

    def setUp(self):
        """Open an empty memory."""
        self.temp_dir = TemporaryDirectory()
        self.embedder = FakeEmbedder()
        self.memory = ObjectMemory(self.temp_dir.name, self.embedder)
        self.assertTrue(self.memory.wait_until_ready(5.0))

    def tearDown(self):
        """Close the memory and remove its directory."""
        self.memory.close()
        self.temp_dir.cleanup()

    def test_capture_writes_contract_and_is_immediately_queryable(self):
        """A captured frame writes its image and sidecars and is recalled once flushed."""
        memory_id = self.memory.add_frame(
            Image.new('RGB', (8, 8), color='red'), (1.25, -2.5, 0.75),
            timestamp='2026-07-22T12:34:56+00:00')
        self.assertEqual(memory_id, 'mem_000000')
        capture = Path(self.temp_dir.name) / 'capture'
        self.assertTrue((capture / 'color/000000.png').is_file())
        self.assertEqual((capture / 'robot_xy/000000.txt').read_text().split(),
                         ['1.250000000', '-2.500000000', '0.750000000'])
        meta = json.loads((capture / 'frame_meta/000000.json').read_text())
        self.assertEqual(meta['memory_id'], memory_id)
        self.assertEqual(meta['timestamp'], '2026-07-22T12:34:56+00:00')
        self.assertFalse(list(capture.glob('color/*.tmp.png')))

        self.memory.flush()
        outcome = self.memory.query('find the red object', top_k=3)
        self.assertEqual([hit.memory_id for hit in outcome.hits], [memory_id])
        self.assertEqual(outcome.hits[0].robot_pose, (1.25, -2.5, 0.75))
        self.assertEqual(outcome.hits[0].timestamp, '2026-07-22T12:34:56+00:00')
        self.assertEqual(outcome.hits[0].faiss_rank, 1)
        self.assertFalse(outcome.rerank_attempted)
        self.assertEqual(outcome.fallback_reason, '')

    def test_stale_marks_hide_frames_from_one_query_and_survive_a_restart(self):
        """A stale frame leaves that object's query alone, and still does after a restart."""
        ids = [self.memory.add_frame(frame('red'), (float(i), 0.0, 0.0)) for i in range(3)]
        self.memory.flush()
        self.assertEqual(self.memory.mark_stale('Red  Mug', ids[:2]), 2)
        self.assertEqual(self.memory.mark_stale('red mug', ids[1:2]), 0)
        self.memory.close()
        self.memory = ObjectMemory(self.temp_dir.name, self.embedder)
        self.assertTrue(self.memory.wait_until_ready(5.0))
        # one hit asked for: the stale frames may not use up the places
        self.assertEqual([h.memory_id for h in self.memory.query(' red mug', top_k=1).hits],
                         [ids[2]])
        self.assertEqual(len(self.memory.query('red cup', top_k=3).hits), 3)

    def test_marks_that_cannot_be_made_mark_nothing(self):
        """An empty query or an unknown frame raises and leaves the known frame unmarked."""
        known = self.memory.add_frame(frame('red'), (0.0, 0.0, 0.0))
        self.memory.flush()
        with self.assertRaises(ValueError):
            self.memory.mark_stale(' ', [known])
        with self.assertRaises(ValueError):
            self.memory.mark_stale('red', [known, 'mem_000009'])
        self.assertEqual(len(self.memory.query('red').hits), 1)

    def test_after_memory_id_returns_only_later_frames(self):
        """after_memory_id leaves out frames up to it, frame 0 included; a bad id raises."""
        ids = [self.memory.add_frame(frame('red'), (float(i), 0.0, 0.0)) for i in range(3)]
        self.memory.flush()
        hits = self.memory.query('red', top_k=3, after_memory_id=ids[0]).hits
        self.assertEqual(sorted(h.memory_id for h in hits), ids[1:])
        self.assertEqual(self.memory.query('red', after_memory_id=ids[2]).hits, ())
        with self.assertRaises(ValueError):
            self.memory.query('red', after_memory_id='latest')

    def test_query_ranks_by_similarity(self):
        """The frame whose colour the query names ranks first."""
        ids = {colour: self.memory.add_frame(frame(colour), (float(i), 0.0, 0.0),
                                             timestamp=f'2026-07-22T12:00:0{i}+00:00')
               for i, colour in enumerate(('red', 'green', 'blue'))}
        self.memory.flush()
        for colour, memory_id in ids.items():
            hits = self.memory.query(f'the {colour} thing', top_k=3).hits
            self.assertEqual(hits[0].memory_id, memory_id)
            self.assertEqual([h.faiss_rank for h in hits], [1, 2, 3])
            self.assertGreater(hits[0].score, hits[1].score)

    def test_rerank_asked_for_keeps_faiss_order(self):
        """A rerank asked for is not run: the hits keep the FAISS order and say why."""
        memory_id = self.memory.add_frame(frame('red'), (0.0, 0.0, 0.0),
                                          timestamp='2026-07-22T12:00:00+00:00')
        self.memory.flush()
        outcome = self.memory.query('red', rerank=True)
        self.assertEqual(outcome.hits[0].memory_id, memory_id)
        self.assertFalse(outcome.rerank_attempted)
        self.assertFalse(outcome.rerank_valid)
        self.assertEqual(outcome.fallback_reason, 'rerank_unavailable')

    def test_time_window_filters_after_full_recall(self):
        """A time window recalls every frame, keeps those inside it, then takes top_k."""
        early = self.memory.add_frame(frame('red'), (0.0, 0.0, 0.0),
                                      timestamp='2026-07-22T09:00:00+00:00')
        late = self.memory.add_frame(frame('blue'), (1.0, 0.0, 0.0),
                                     timestamp='2026-07-22T15:00:00+00:00')
        self.memory.flush()
        hits = self.memory.query('red', top_k=1, time_from='12:00', time_to='18:00').hits
        self.assertEqual([h.memory_id for h in hits], [late])
        hits = self.memory.query('red', top_k=1).hits
        self.assertEqual([h.memory_id for h in hits], [early])

    def test_restart_recovers_and_indexes_each_frame_once(self):
        """A reopened memory keeps its frames, continues their ids and indexes none twice."""
        first = self.memory.add_frame(frame('red'), (0.0, 0.0, 0.0),
                                      timestamp='2026-07-22T12:00:00+00:00')
        self.memory.close()
        reopened = ObjectMemory(self.temp_dir.name, self.embedder)
        try:
            self.assertTrue(reopened.wait_until_ready(5.0))
            reopened.flush()
            hits = reopened.query('red', top_k=5).hits
            self.assertEqual([h.memory_id for h in hits], [first])
            second = reopened.add_frame(frame('blue'), (1.0, 0.0, 0.0),
                                        timestamp='2026-07-22T12:00:02+00:00')
            self.assertEqual(second, 'mem_000001')
            reopened.flush()
            self.assertEqual(len(reopened.query('blue', top_k=5).hits), 2)
        finally:
            reopened.close()

    def test_restart_indexes_frames_the_last_run_left_unindexed(self):
        """A complete frame on disk that never reached the index is indexed at the next start."""
        self.memory.close()
        self.embedder.fail_images = True
        failing = ObjectMemory(self.temp_dir.name, self.embedder)
        failing.add_frame(frame('green'), (2.0, 3.0, 0.5), timestamp='2026-07-22T12:00:00+00:00')
        failing.close()
        self.embedder.fail_images = False
        recovered = ObjectMemory(self.temp_dir.name, self.embedder)
        try:
            self.assertTrue(recovered.wait_until_ready(5.0))
            recovered.flush()
            hits = recovered.query('green').hits
            self.assertEqual([h.memory_id for h in hits], ['mem_000000'])
            self.assertEqual(hits[0].robot_pose, (2.0, 3.0, 0.5))
        finally:
            recovered.close()

    def test_bad_inputs_are_refused(self):
        """A bad pose, naive timestamp, empty query or bad window bound raises ValueError."""
        with self.assertRaises(ValueError):
            self.memory.add_frame(frame('red'), (0.0, 0.0))
        with self.assertRaises(ValueError):
            self.memory.add_frame(frame('red'), (0.0, 0.0, 0.0), timestamp='2026-07-22T12:00:00')
        with self.assertRaises(ValueError):
            self.memory.query('   ')
        with self.assertRaises(ValueError):
            self.memory.query('red', time_from='25:00')

    def test_closed_memory_refuses_calls(self):
        """A closed memory refuses frames and queries."""
        self.memory.close()
        with self.assertRaises(RuntimeError):
            self.memory.add_frame(frame('red'), (0.0, 0.0, 0.0))
        with self.assertRaises(RuntimeError):
            self.memory.query('red')


class TimeWindowTest(unittest.TestCase):
    """Check the clock-time window."""

    def test_time_window_can_cross_midnight(self):
        """A window whose start is after its end wraps through midnight."""
        self.assertTrue(in_time_window('00:01:00', '23:59:00', '00:02:00'))
        self.assertFalse(in_time_window('12:00:00', '23:59:00', '00:02:00'))

    def test_iso_timestamps_compare_by_clock_time(self):
        """An ISO 8601 timestamp is compared by its time of day."""
        self.assertTrue(in_time_window('2026-07-22T12:30:00+00:00', '12:00', '13:00'))
        self.assertFalse(in_time_window('2026-07-22T14:30:00+00:00', '12:00', '13:00'))

    def test_unparseable_values_are_outside(self):
        """An unparseable timestamp lies outside any window; no window keeps everything."""
        self.assertFalse(in_time_window('noon', '12:00', None))
        self.assertTrue(in_time_window('noon', None, None))


if __name__ == '__main__':
    unittest.main()
