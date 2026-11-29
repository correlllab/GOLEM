"""Tests of EpisodicMemory, FrameIndex and retrieve_memory_candidates on their own."""

import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
from fakes import FakeEmbedder, frame  # noqa: E402

from golem_object_memory.episodic_memory import EpisodicMemory  # noqa: E402
from golem_object_memory.frame_index import FrameIndex  # noqa: E402
from golem_object_memory.retrieval import retrieve_memory_candidates  # noqa: E402


class EpisodicMemoryTest(unittest.TestCase):
    """Check the append-only record store."""

    def test_entries_survive_a_reopen(self):
        """Stored entries are found again by a new store on the same directory."""
        with TemporaryDirectory() as d:
            store = EpisodicMemory(d)
            store.add_entry(store.create_entry('mem_000003', '/x/000003.png', [1.0, 2.0, 0.5],
                                               timestamp='2026-07-22T12:00:00+00:00'))
            reopened = EpisodicMemory(d)
            self.assertEqual(len(reopened), 1)
            entry = reopened.get_entry('mem_000003')
            self.assertEqual(entry.sensor.robot_pose, [1.0, 2.0, 0.5])
            self.assertEqual(entry.sensor.timestamp, '2026-07-22T12:00:00+00:00')
            self.assertIsNone(reopened.get_entry('mem_999999'))
            line = json.loads(Path(d, 'entries.jsonl').read_text().splitlines()[0])
            self.assertEqual(set(line), {'memory_id', 'sensor', 'embeddings', 'source'})

    def test_scan_import_is_idempotent(self):
        """Importing a capture directory stores each frame once, with its pose."""
        with TemporaryDirectory() as d:
            capture = Path(d, 'capture')
            (capture / 'color').mkdir(parents=True)
            (capture / 'robot_xy').mkdir()
            Image.new('RGB', (2, 2)).save(capture / 'color/000007.png')
            (capture / 'robot_xy/000007.txt').write_text('1.5 -2.0 0.25\n')
            Image.new('RGB', (2, 2)).save(capture / 'color/thumbnail.png')
            store = EpisodicMemory(str(Path(d, 'memory')))
            self.assertEqual(store.build_from_scan_dir(str(capture)), 1)
            self.assertEqual(store.build_from_scan_dir(str(capture)), 0)
            entry = store.get_entry('mem_000007')
            self.assertEqual(entry.sensor.robot_pose, [1.5, -2.0, 0.25])
            self.assertEqual(entry.source.source_type, 'scan_wasd')


class FrameIndexTest(unittest.TestCase):
    """Check the background FAISS index."""

    def test_rows_paths_and_masks_stay_in_lockstep_on_disk(self):
        """After a flush the three index files hold the same rows, and a new index warm-starts."""
        with TemporaryDirectory() as d:
            index = FrameIndex(d, FakeEmbedder())
            for i, colour in enumerate(('red', 'green')):
                index.enqueue(frame(colour), f'/f/{i:06d}.png', np.zeros(2), 0.0)
            index.flush()
            index.stop()
            self.assertEqual(json.loads(Path(d, 'frame_paths.json').read_text()),
                             ['/f/000000.png', '/f/000001.png'])
            self.assertEqual(json.loads(Path(d, 'mask_indices.json').read_text()), [0, 0])
            warm = FrameIndex(d, FakeEmbedder())
            try:
                self.assertTrue(_wait(warm))
                self.assertEqual(warm.size, 2)
                self.assertEqual(warm.query_text('green', 1)[0]['frame_path'], '/f/000001.png')
            finally:
                warm.stop()

    def test_failed_embeds_are_skipped(self):
        """A frame the embedder fails on is counted and left out; flush still returns."""
        with TemporaryDirectory() as d:
            index = FrameIndex(d, FakeEmbedder(fail_images=True))
            index.enqueue(frame('red'), '/f/000000.png', np.zeros(2), 0.0)
            index.flush()
            self.assertEqual((index.size, index.failed, index.embedded), (0, 1, 0))
            index.stop()

    def test_queries_return_scores_best_first(self):
        """Hits come best first, -1 returns every row and a failed text embed returns []."""
        with TemporaryDirectory() as d:
            embedder = FakeEmbedder()
            index = FrameIndex(d, embedder)
            for i, colour in enumerate(('red', 'green', 'blue')):
                index.enqueue(frame(colour), f'/f/{i:06d}.png', np.zeros(2), 0.0)
            index.flush()
            hits = index.query_text('blue', top_k=-1)
            self.assertEqual(len(hits), 3)
            self.assertEqual(hits[0]['frame_path'], '/f/000002.png')
            scores = [h['score'] for h in hits]
            self.assertEqual(scores, sorted(scores, reverse=True))
            self.assertLessEqual(len(index.query_text('blue', top_k=10)), 3)
            embedder.fail_texts = True
            self.assertEqual(index.query_text('blue'), [])
            index.stop()


class RetrievalTest(unittest.TestCase):
    """Check the join of index hits with poses and timestamps."""

    def test_candidates_carry_id_pose_and_timestamp(self):
        """Each hit gets the memory_id of its file name, its pose file and its stored timestamp."""
        with TemporaryDirectory() as d:
            capture = Path(d, 'capture')
            (capture / 'robot_xy').mkdir(parents=True)
            (capture / 'robot_xy/000004.txt').write_text('3.0 4.0\n')
            store = EpisodicMemory(str(Path(d, 'memory')))
            store.add_entry(store.create_entry('mem_000004', '/f/000004.png', [3.0, 4.0, 0.0],
                                               timestamp='2026-07-22T12:00:00+00:00'))
            index = FrameIndex(str(Path(d, 'index')), FakeEmbedder())
            index.enqueue(frame('red'), '/f/000004.png', np.zeros(2), 0.0)
            index.enqueue(frame('blue'), '/f/no_number.png', np.zeros(2), 0.0)
            index.flush()
            candidates = retrieve_memory_candidates('red', str(capture), index, top_k=2,
                                                    episodic_memory=store)
            index.stop()
            first, second = candidates
            self.assertEqual(first.memory_id, 'mem_000004')
            self.assertEqual(first.robot_pose, [3.0, 4.0, 0.0])
            self.assertEqual(first.timestamp, '2026-07-22T12:00:00+00:00')
            self.assertEqual(first.frame_idx, 4)
            self.assertEqual(second.memory_id, 'mem_no_number')
            self.assertEqual(second.robot_pose, [])
            self.assertIsNone(second.frame_idx)


def _wait(index, timeout=5.0):
    """Wait up to `timeout` s for `index` to warm-start; return whether it did."""
    import time
    deadline = time.monotonic() + timeout
    while not index.is_ready and time.monotonic() < deadline:
        time.sleep(0.01)
    return index.is_ready


if __name__ == '__main__':
    unittest.main()
