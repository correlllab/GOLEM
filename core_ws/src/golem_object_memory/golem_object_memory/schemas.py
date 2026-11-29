"""
Define the records of the object memory: one stored frame and one retrieval hit.

Ported from EmbodiedAgent's agent/schemas.py (github.com/robonana/EmbodiedAgent at
5e5819c, with its author's permission); the field names and the JSON layout of
MemoryEntry are EmbodiedAgent's, so its tools read this package's memory files.

A MemoryEntry holds only what the robot sensed: an image path, the pose it was taken
from and its capture time. It never holds simulator ground truth (object names, poses
or segmentation), which would work in the sim and fail on the real robot.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class SensorData:
    """Hold what the robot sensed at one capture."""

    image_path: str
    robot_pose: list[float]       # [x, y, yaw]: m, m, rad in the world frame
    timestamp: str                # ISO 8601 with a timezone (HH:MM:SS in older files)


@dataclass
class EmbeddingRefs:
    """Name the encoder that embedded the frame, and its vector file if one is kept."""

    image_embedding_path: Optional[str] = None
    embedding_model: str = "unknown"


@dataclass
class MemorySource:
    """Record where a frame came from."""

    source_type: str = "agent_observe"   # "agent_observe" (live capture) | "scan_wasd"
    episode_id: Optional[str] = None


@dataclass
class MemoryEntry:
    """Hold one stored frame: its id, its sensor data, its encoder and its source."""

    memory_id: str
    sensor: SensorData
    embeddings: EmbeddingRefs = field(default_factory=EmbeddingRefs)
    source: MemorySource = field(default_factory=MemorySource)

    def to_dict(self) -> dict:
        """Return the entry as the JSON object entries.jsonl stores."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MemoryEntry":
        """
        Rebuild an entry from one entries.jsonl object.

        memory_id and sensor are required (KeyError otherwise); embeddings and source
        take their defaults when absent.
        """
        s = d["sensor"]
        emb = d.get("embeddings", {})
        src = d.get("source", {})
        return cls(
            memory_id=d["memory_id"],
            sensor=SensorData(image_path=s["image_path"], robot_pose=s["robot_pose"],
                              timestamp=s["timestamp"]),
            embeddings=EmbeddingRefs(
                image_embedding_path=emb.get("image_embedding_path"),
                embedding_model=emb.get("embedding_model", "unknown")),
            source=MemorySource(source_type=src.get("source_type", "agent_observe"),
                                episode_id=src.get("episode_id")),
        )


@dataclass
class MemoryCandidate:
    """Hold one retrieval hit: a stored frame, its pose and its similarity to the query."""

    memory_id: str                  # "mem_000042" for color/000042.png
    image_path: str
    robot_pose: list[float]         # [x, y, yaw]: m, m, rad; empty when no pose was stored
    retrieval_score: float          # cosine similarity to the query, higher is closer
    timestamp: Optional[str] = None
    frame_idx: Optional[int] = None

    def to_dict(self) -> dict:
        """Return the hit as a JSON-serialisable dict."""
        return asdict(self)
