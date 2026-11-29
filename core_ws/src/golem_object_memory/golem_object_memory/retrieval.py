"""
Turn a text query into ranked MemoryCandidates: frame, pose, score and capture time.

Ported from EmbodiedAgent's memory/retrieval.py, retrieve_memory_candidates
(github.com/robonana/EmbodiedAgent at 5e5819c, with its author's permission). FrameIndex
answers with {frame_path, score}; this joins in each frame's memory_id (from its file
name, color/000042.png -> mem_000042), its pose (robot_xy/000042.txt) and its timestamp
(EpisodicMemory).
"""

from __future__ import annotations

import os
from typing import Optional

from golem_object_memory.episodic_memory import frame_to_memory_id, read_pose
from golem_object_memory.schemas import MemoryCandidate


def retrieve_memory_candidates(
    query: str,
    capture_out_dir: str,
    frame_index,
    top_k: int = 5,
    episodic_memory=None,
) -> list[MemoryCandidate]:
    """
    Search `frame_index` for `query` and return up to top_k candidates, best first.

    top_k == -1 returns every indexed frame (the caller then filters by time). Returns []
    when the index is not ready, empty, or the search fails. A frame without a readable
    pose file keeps an empty robot_pose; timestamps come from `episodic_memory` when given.
    """
    if frame_index is None or not frame_index.is_ready:
        return []
    fetch_k = frame_index.size if top_k == -1 else top_k
    if fetch_k == 0:
        return []
    raw_frames = frame_index.query_text(query, top_k=fetch_k)
    if not raw_frames:
        return []

    candidates = []
    for frame in raw_frames:
        frame_path = frame.get("frame_path", "")
        stem = os.path.splitext(os.path.basename(frame_path))[0]
        frame_idx: Optional[int]
        try:
            frame_idx = int(stem)
        except ValueError:
            frame_idx = None
        memory_id = frame_to_memory_id(frame_idx) if frame_idx is not None else f"mem_{stem}"
        pose: list[float] = []
        if frame_idx is not None:
            xy_path = os.path.join(capture_out_dir, "robot_xy", f"{frame_idx:06d}.txt")
            if os.path.exists(xy_path):
                pose = read_pose(xy_path)
        candidates.append(MemoryCandidate(
            memory_id=memory_id,
            image_path=frame_path,
            robot_pose=pose,
            retrieval_score=float(frame.get("score", 0.0)),
            frame_idx=frame_idx,
        ))

    if episodic_memory is not None:
        try:
            episodic_memory.enrich_candidates(candidates)
        except Exception as e:
            print(f"[retrieve_memory_candidates] enrichment error: {e}")
    return candidates
