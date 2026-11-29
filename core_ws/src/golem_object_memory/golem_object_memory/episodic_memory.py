"""
Store frame records in an append-only log and look them up by memory_id.

Ported from EmbodiedAgent's agent/episodic_memory.py (github.com/robonana/EmbodiedAgent
at 5e5819c, with its author's permission); the files are EmbodiedAgent's:

    <memory_dir>/entries.jsonl       append-only, one MemoryEntry JSON object per line
    <memory_dir>/memory_index.json   {"memory_ids": [...], "id_to_line": {id: line}}

entries.jsonl is the durable log; memory_index.json is a lookup table rewritten on every
append, which can always be rebuilt from the log. Similarity search is FrameIndex's
(frame_index.py); this store resolves the memory_ids it returns to records.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

from golem_object_memory.schemas import (
    EmbeddingRefs, MemoryCandidate, MemoryEntry, MemorySource, SensorData)


def frame_to_memory_id(frame_idx: int) -> str:
    """Return the memory_id of a frame index: 42 -> 'mem_000042'."""
    return f"mem_{frame_idx:06d}"


def read_pose(path) -> list[float]:
    """
    Return the [x, y, yaw] of a robot_xy/<idx>.txt file, or [] when it is unreadable.

    The file holds 'x y' or 'x y yaw'; a missing yaw reads as 0.
    """
    try:
        data = np.loadtxt(path).flatten()
        return [float(data[0]), float(data[1]), float(data[2]) if len(data) >= 3 else 0.0]
    except Exception:
        return []


class EpisodicMemory:
    """
    Append frame records to entries.jsonl and look them up by memory_id.

    Thread-safe: add_entry and get_entry may be called from any thread.
    """

    _ENTRIES_FILE = "entries.jsonl"
    _INDEX_FILE = "memory_index.json"

    def __init__(self, memory_dir: str):
        """Open (creating it if needed) the store in `memory_dir` and load its index."""
        self.memory_dir = Path(memory_dir)
        self.memory_dir.mkdir(parents=True, exist_ok=True)
        self._entries_path = self.memory_dir / self._ENTRIES_FILE
        self._index_path = self.memory_dir / self._INDEX_FILE
        # Guards both maps and the append: a line number is valid only if the line was
        # written at that position.
        self._lock = threading.Lock()
        self._id_to_line: dict[str, int] = {}
        self._ordered_ids: list[str] = []      # insertion order, which is line order
        self._load_index()

    def add_entry(self, entry: MemoryEntry) -> None:
        """Append `entry` to entries.jsonl and rewrite the index."""
        with self._lock:
            line_no = len(self._ordered_ids)
            with open(self._entries_path, "a") as f:
                f.write(json.dumps(entry.to_dict()) + "\n")
            self._id_to_line[entry.memory_id] = line_no
            self._ordered_ids.append(entry.memory_id)
            self._save_index_locked()

    def get_entry(self, memory_id: str) -> Optional[MemoryEntry]:
        """
        Return the entry of `memory_id`, or None when it is unknown or unreadable.

        The file is read without the lock: the log is append-only, so a known line never
        moves.
        """
        with self._lock:
            line_no = self._id_to_line.get(memory_id)
            if line_no is None:
                return None
        try:
            with open(self._entries_path) as f:
                for i, line in enumerate(f):
                    if i == line_no:
                        return MemoryEntry.from_dict(json.loads(line))
        except Exception as e:
            print(f"[EpisodicMemory] get_entry({memory_id}) error: {e}")
        return None

    def create_entry(
        self,
        memory_id: str,
        image_path: str,
        robot_pose: list[float],
        timestamp: Optional[str] = None,
        embedding_model: str = "unknown",
        source_type: str = "agent_observe",
        episode_id: Optional[str] = None,
    ) -> MemoryEntry:
        """Build an entry without storing it; add_entry stores it."""
        return MemoryEntry(
            memory_id=memory_id,
            sensor=SensorData(image_path=image_path, robot_pose=robot_pose,
                              timestamp=timestamp or time.strftime("%H:%M:%S")),
            embeddings=EmbeddingRefs(embedding_model=embedding_model),
            source=MemorySource(source_type=source_type, episode_id=episode_id),
        )

    def enrich_candidates(self, candidates: list[MemoryCandidate]) -> list[MemoryCandidate]:
        """Fill each candidate's missing timestamp from its stored entry; return the list."""
        for c in candidates:
            entry = self.get_entry(c.memory_id)
            if entry is None:
                continue
            if c.timestamp is None and entry.sensor.timestamp:
                c.timestamp = entry.sensor.timestamp
        return candidates

    def build_from_scan_dir(self, capture_out_dir: str, embedding_model: str = "unknown") -> int:
        """
        Store the color/<idx>.png frames of a capture directory that are not stored yet.

        Each frame's pose comes from robot_xy/<idx>.txt when present. Idempotent: a frame
        whose memory_id is already stored is skipped. Returns the number stored.
        """
        color_dir = os.path.join(capture_out_dir, "color")
        xy_dir = os.path.join(capture_out_dir, "robot_xy")
        if not os.path.isdir(color_dir):
            return 0
        imported = 0
        for fname in sorted(os.listdir(color_dir)):
            if not fname.endswith(".png"):
                continue
            stem = os.path.splitext(fname)[0]
            try:
                frame_idx = int(stem)
            except ValueError:
                continue
            memory_id = frame_to_memory_id(frame_idx)
            if memory_id in self._id_to_line:
                continue
            xy_path = os.path.join(xy_dir, f"{frame_idx:06d}.txt")
            pose = read_pose(xy_path) if os.path.exists(xy_path) else []
            self.add_entry(self.create_entry(
                memory_id=memory_id,
                image_path=os.path.join(color_dir, fname),
                robot_pose=pose,
                embedding_model=embedding_model,
                source_type="scan_wasd",
            ))
            imported += 1
        if imported:
            print(f"[EpisodicMemory] imported {imported} scan frames from {color_dir}")
        return imported

    def __len__(self) -> int:
        """Return the number of stored entries."""
        return len(self._ordered_ids)

    def _load_index(self) -> None:
        """Load memory_index.json; a missing or corrupt index leaves the store empty."""
        if not self._index_path.exists():
            return
        try:
            with open(self._index_path) as f:
                idx = json.load(f)
            self._id_to_line = idx.get("id_to_line", {})
            self._ordered_ids = idx.get("memory_ids", [])
        except Exception as e:
            print(f"[EpisodicMemory] could not load index: {e}")

    def _save_index_locked(self) -> None:
        """Rewrite memory_index.json; the caller holds self._lock."""
        try:
            with open(self._index_path, "w") as f:
                json.dump({"memory_ids": self._ordered_ids, "id_to_line": self._id_to_line}, f)
        except Exception as e:
            print(f"[EpisodicMemory] index save error: {e}")
