"""
Persist timestamped frames with their poses, index them live and recall them by text.

ObjectMemory is the spatial-memory branch's EmbodiedAgentMemory
(origin/spatial-memory-robocasa-benchmark, h12_skills/skills/spatial_memory.py) on this
package's port of EmbodiedAgent's store and index, with the embedding model behind an
embedder (model_server's /embed in the node). Its data directory:

    <data_dir>/capture/color/<idx>.png        the frame (written last: its presence
                                              marks a complete record)
    <data_dir>/capture/robot_xy/<idx>.txt     x y yaw (m, m, rad, world frame)
    <data_dir>/capture/frame_meta/<idx>.json  capture time, memory_id, caller metadata
    <data_dir>/memory/                        EpisodicMemory (entries.jsonl)
    <data_dir>/memory/stale.json              query -> memory_ids mark_stale named for it
    <data_dir>/index/                         FrameIndex (index.bin, frame_paths.json)

Frame <idx> is memory_id mem_<idx>. A hit is the pose a frame was taken from, not the
position of the object in it.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from golem_object_memory.episodic_memory import EpisodicMemory, read_pose
from golem_object_memory.frame_index import FrameIndex
from golem_object_memory.retrieval import retrieve_memory_candidates


@dataclass(frozen=True)
class MemoryHit:
    """Hold one recalled frame as the skill reports it."""

    memory_id: str
    image_path: str
    robot_pose: tuple[float, ...]    # x, y, yaw: m, m, rad, world frame
    timestamp: str
    score: float                     # the rerank's confidence, else the FAISS cosine
    faiss_score: float
    faiss_rank: int                  # 1-based rank in the FAISS recall
    rerank_reasoning: str = ''


@dataclass(frozen=True)
class QueryOutcome:
    """Hold a query's ranked hits and what happened to its rerank."""

    hits: tuple[MemoryHit, ...]
    rerank_attempted: bool = False
    rerank_valid: bool = False
    fallback_reason: str = ''


def query_key(text: str) -> str:
    """Return what queries are compared by: case and surrounding or repeated space ignored."""
    return ' '.join(str(text).lower().split())


def frame_number(memory_id: str) -> int:
    """Return the frame index in 'mem_<idx>'; ValueError for anything else."""
    prefix, _, digits = str(memory_id).partition('_')
    if prefix != 'mem' or not digits.isdecimal():
        raise ValueError(f'invalid memory_id: {memory_id!r}')
    return int(digits)


def seconds_of_day(value: str) -> Optional[float]:
    """Return the clock time of 'HH:MM[:SS]' or ISO 8601 `value` in s after midnight, or None."""
    text = (value or '').strip()
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace('Z', '+00:00'))
        return (parsed.hour * 3600.0 + parsed.minute * 60.0
                + parsed.second + parsed.microsecond * 1e-6)
    except ValueError:
        pass
    pieces = text.split(':')
    if len(pieces) not in (2, 3):
        return None
    try:
        hours, minutes = int(pieces[0]), int(pieces[1])
        seconds = float(pieces[2]) if len(pieces) == 3 else 0.0
    except ValueError:
        return None
    if not (0 <= hours < 24 and 0 <= minutes < 60 and 0 <= seconds < 60):
        return None
    return hours * 3600.0 + minutes * 60.0 + seconds


def in_time_window(timestamp: str, start: Optional[str], end: Optional[str]) -> bool:
    """
    Return whether the clock time of `timestamp` lies in [start, end].

    Either bound may be empty. A window whose start is after its end crosses midnight.
    An unparseable timestamp or bound is outside every window.
    """
    if not start and not end:
        return True
    value = seconds_of_day(timestamp)
    lower = seconds_of_day(start or '')
    upper = seconds_of_day(end or '')
    if value is None or (start and lower is None) or (end and upper is None):
        return False
    if lower is not None and upper is not None and lower > upper:
        return value >= lower or value <= upper
    return ((lower is None or value >= lower)
            and (upper is None or value <= upper))


class ObjectMemory:
    """
    Own the frame captures, the live index and text recall of one data directory.

    add_frame may be called from one capture thread while query runs on others.
    """

    def __init__(self, data_dir: str, embedder, model: str = 'siglip_base', on_indexed=None):
        """
        Open (creating it if needed) the memory in `data_dir` and index unindexed frames.

        on_indexed(image_path, success), when given, runs on the index's thread once a
        frame can be recalled, or once its embedding has failed.
        """
        self.data_dir = Path(data_dir).expanduser().resolve()
        self.capture_dir = self.data_dir / 'capture'
        self.memory_dir = self.data_dir / 'memory'
        self.index_dir = self.data_dir / 'index'
        for directory in (self.capture_dir / 'color', self.capture_dir / 'robot_xy',
                          self.capture_dir / 'frame_meta', self.memory_dir, self.index_dir):
            directory.mkdir(parents=True, exist_ok=True)
        self.model = model
        self._memory = EpisodicMemory(str(self.memory_dir))
        self._stale_path = self.memory_dir / 'stale.json'
        self._stale = self._load_stale()
        self._index = FrameIndex(str(self.index_dir), embedder, model_name=model,
                                 on_indexed=on_indexed)
        self._capture_lock = threading.Lock()
        self._query_lock = threading.Lock()
        self._closed = False
        self._next_frame = self._discover_next_frame()
        self._recover_capture_files()

    @property
    def ready(self) -> bool:
        """Return whether the index has warm-started and can be queried."""
        return self._index.is_ready

    def wait_until_ready(self, timeout_sec: float = 180.0) -> bool:
        """Wait up to `timeout_sec` s (wall time) for ready; return it."""
        deadline = time.monotonic() + max(0.0, float(timeout_sec))
        while not self.ready and time.monotonic() < deadline:
            time.sleep(0.05)
        return self.ready

    def _discover_next_frame(self) -> int:
        """Return one past the highest frame index on disk, so new frames never reuse an id."""
        indices = []
        for path in (self.capture_dir / 'color').glob('*.png'):
            try:
                indices.append(int(path.stem))
            except ValueError:
                continue
        return max(indices, default=-1) + 1

    def _recover_capture_files(self) -> None:
        """Store and index the complete frames a previous run left unstored or unindexed."""
        self._memory.build_from_scan_dir(str(self.capture_dir), embedding_model=self.model)
        paths_file = self.index_dir / FrameIndex.PATHS_JSON
        try:
            indexed = set(json.loads(paths_file.read_text(encoding='utf-8')))
        except (OSError, ValueError, TypeError):
            indexed = set()
        for image_path in sorted((self.capture_dir / 'color').glob('*.png')):
            resolved = str(image_path.resolve())
            if resolved in indexed:
                continue
            pose_path = self.capture_dir / 'robot_xy' / f'{image_path.stem}.txt'
            if not pose_path.is_file():
                continue
            pose = read_pose(pose_path)
            if len(pose) < 2:
                continue
            try:
                rgb = np.asarray(Image.open(image_path).convert('RGB'))
            except OSError:
                continue
            self._index.enqueue(rgb, resolved, np.asarray(pose[:2], dtype=np.float64), pose[2])

    def _load_stale(self) -> dict[str, set[str]]:
        """Return the stale marks on disk; a file that cannot be read marks nothing."""
        try:
            stored = json.loads(self._stale_path.read_text(encoding='utf-8'))
            return {key: set(ids) for key, ids in stored.items()}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            print(f'[ObjectMemory] ignoring unreadable {self._stale_path}: {exc}')
            return {}

    def mark_stale(self, text: str, memory_ids) -> int:
        """
        Leave the frames `memory_ids` out of later queries for `text`; return how many are new.

        For an object looked for from where those frames were taken and not found. Other
        queries still recall them. Raises ValueError, marking nothing, on an empty query or
        an unknown memory_id.
        """
        key = query_key(text)
        if not key:
            raise ValueError('query must not be empty')
        ids = set(memory_ids)
        unknown = sorted(i for i in ids if self._memory.get_entry(i) is None)
        if unknown:
            raise ValueError(f'unknown memory_ids: {unknown}')
        with self._query_lock:
            known = self._stale.get(key, set())
            marks = {**self._stale, key: known | ids}
            temp = self._stale_path.with_suffix('.tmp')
            temp.write_text(json.dumps({k: sorted(v) for k, v in marks.items()}),
                            encoding='utf-8')
            temp.replace(self._stale_path)
            self._stale = marks
            return len(ids - known)

    def add_frame(self, rgb, robot_pose: tuple[float, float, float],
                  timestamp: Optional[str] = None, metadata: Optional[dict] = None,
                  before_index=None) -> str:
        """
        Store one RGB frame taken from `robot_pose`, queue it for indexing; return its memory_id.

        `rgb` is an HxWx3 uint8 array or a PIL image; `robot_pose` (x, y, yaw) in m, m,
        rad; `timestamp` ISO 8601 with a timezone (now, UTC, when None). The sidecars are
        written before the image, so a crash never leaves an image without its pose.
        before_index(image_path), when given, runs just before the frame is queued.
        Raises ValueError on a bad pose or timestamp, RuntimeError once closed.
        """
        if self._closed:
            raise RuntimeError('memory is closed')
        try:
            pose = tuple(float(value) for value in robot_pose)
        except (TypeError, ValueError) as exc:
            raise ValueError('robot_pose must contain numeric x, y, yaw') from exc
        if len(pose) != 3:
            raise ValueError('robot_pose must contain x, y, yaw')
        captured_at = timestamp or datetime.now(timezone.utc).isoformat()
        try:
            parsed = datetime.fromisoformat(captured_at.replace('Z', '+00:00'))
        except (AttributeError, ValueError) as exc:
            raise ValueError('timestamp must be ISO8601') from exc
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError('timestamp must include a timezone')

        with self._capture_lock:
            frame_idx = self._next_frame
            self._next_frame += 1
            stem = f'{frame_idx:06d}'
            memory_id = f'mem_{stem}'
            image_path = self.capture_dir / 'color' / f'{stem}.png'
            pose_path = self.capture_dir / 'robot_xy' / f'{stem}.txt'
            meta_path = self.capture_dir / 'frame_meta' / f'{stem}.json'

            image = rgb if isinstance(rgb, Image.Image) else Image.fromarray(rgb)
            image = image.convert('RGB')
            temp_image = image_path.with_suffix('.tmp.png')
            frame_meta = {
                **(metadata or {}),
                'memory_id': memory_id,
                'timestamp': captured_at,
                'source_type': 'agent_observe',
            }
            try:
                image.save(temp_image)
                pose_path.write_text(f'{pose[0]:.9f} {pose[1]:.9f} {pose[2]:.9f}\n',
                                     encoding='utf-8')
                meta_path.write_text(json.dumps(frame_meta, sort_keys=True) + '\n',
                                     encoding='utf-8')
                # the PNG is the commit marker: it appears only once both sidecars exist
                temp_image.replace(image_path)
            except Exception:
                temp_image.unlink(missing_ok=True)
                raise

            self._memory.add_entry(self._memory.create_entry(
                memory_id=memory_id,
                image_path=str(image_path.resolve()),
                robot_pose=list(pose),
                timestamp=captured_at,
                embedding_model=self.model,
                source_type='agent_observe',
                episode_id=frame_meta.get('episode_id'),
            ))
            if before_index is not None:
                before_index(str(image_path.resolve()))
            self._index.enqueue(np.asarray(image), str(image_path.resolve()),
                                np.asarray(pose[:2], dtype=np.float64), pose[2])
        return memory_id

    def flush(self) -> None:
        """Block until every stored frame has reached the index."""
        self._index.flush()

    def query(self, text: str, top_k: int = 3, rerank: bool = False,
              time_from: str = '', time_to: str = '', after_memory_id: str = '') -> QueryOutcome:
        """
        Return the top_k frames that best match `text`, captured within the time window.

        Frames marked stale for `text` (mark_stale) and, with after_memory_id, frames
        stored up to that one are left out.
        time_from and time_to are 'HH:MM[:SS]' or ISO 8601 clock times; either may be
        empty. A rerank asked for is not run (fallback_reason 'rerank_unavailable'):
        hits keep the FAISS order. Raises ValueError on an empty query or a bad bound or id,
        RuntimeError before the index is ready or once closed.
        """
        if self._closed:
            raise RuntimeError('memory is closed')
        query_text = str(text).strip()
        if not query_text:
            raise ValueError('query must not be empty')
        top_k = max(1, int(top_k))
        if time_from and seconds_of_day(time_from) is None:
            raise ValueError(f'invalid time_from: {time_from!r}')
        if time_to and seconds_of_day(time_to) is None:
            raise ValueError(f'invalid time_to: {time_to!r}')
        after = frame_number(after_memory_id) if after_memory_id else -1
        if not self.ready:
            raise RuntimeError('frame index is still loading')

        with self._query_lock:
            stale = self._stale.get(query_key(query_text), set())
            filtered = bool(time_from or time_to or after_memory_id or stale)
            candidates = retrieve_memory_candidates(
                query=query_text,
                capture_out_dir=str(self.capture_dir),
                frame_index=self._index,
                top_k=-1 if filtered else top_k,
                episodic_memory=self._memory,
            )
            candidates = [c for c in candidates
                          if in_time_window(c.timestamp or '', time_from or None, time_to or None)
                          and c.memory_id not in stale
                          and (not after_memory_id or (c.frame_idx or 0) > after)]
            candidates = candidates[:top_k]
            hits = tuple(
                MemoryHit(
                    memory_id=c.memory_id,
                    image_path=c.image_path,
                    robot_pose=tuple(float(v) for v in c.robot_pose),
                    timestamp=c.timestamp or '',
                    score=float(c.retrieval_score),
                    faiss_score=float(c.retrieval_score),
                    faiss_rank=rank,
                )
                for rank, c in enumerate(candidates, start=1))
            return QueryOutcome(hits=hits, rerank_attempted=False, rerank_valid=False,
                                fallback_reason='rerank_unavailable' if rerank else '')

    def close(self) -> None:
        """Index what is queued, then stop the index worker; later calls do nothing."""
        if self._closed:
            return
        self._closed = True
        self._index.flush()
        self._index.stop()
