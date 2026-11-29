# golem_object_memory

A visual memory of where the robot saw things. It keeps timestamped head-camera frames
with the pose each was taken from, indexes them with SigLIP image embeddings in FAISS,
and recalls them by text: "the mug" returns the frames that look most like a mug, the
pose the robot stood at for each and when it was there. A hit is that observation pose,
not the position of the object.

This is the spatial memory of the `spatial-memory-robocasa-benchmark` branch, brought
onto main without changing its design. Its store, index and retrieval are ported from
EmbodiedAgent (`github.com/robonana/EmbodiedAgent` at `5e5819c`, with its author's
permission), with the same files on disk, so EmbodiedAgent's tools and this package read
each other's memories. The embedding model is `model_server`'s `embedding_server`
(`/embed`), which computes SigLIP as EmbodiedAgent does.

Status: the Python core (below). The ROS node that captures frames and serves
`/skill/retrieve_memory` (`custom_ros_messages/action/SkillRetrieveMemory`) and the
Gemini rerank are not here yet.

## Modules

| Module | What it does |
|---|---|
| `memory.py` | `ObjectMemory`: stores a frame with its pose and capture time (`add_frame`), indexes it live, recovers the frames a previous run left unindexed, and answers `query(text, top_k, rerank, time_from, time_to)` with ranked `MemoryHit`s. A rerank asked for is not run yet (`fallback_reason` `rerank_unavailable`) |
| `frame_index.py` | `FrameIndex`: embeds queued frames on a background thread into a FAISS `IndexFlatIP` of unit vectors, written after every frame, and searches it by text (EmbodiedAgent's `EmbeddingWorker`) |
| `episodic_memory.py` | `EpisodicMemory`: the append-only record of each frame (EmbodiedAgent's) |
| `retrieval.py` | `retrieve_memory_candidates`: joins index hits with their memory_id, pose and timestamp (EmbodiedAgent's) |
| `schemas.py` | the records: `MemoryEntry` and `MemoryCandidate` (EmbodiedAgent's) |

The embedder is any object with `embed_images(list of HxWx3 uint8 RGB arrays)` and
`embed_texts(list of str)`, each returning an (N, D) float32 array of unit rows in one
space and raising on failure; the node passes a client of `/embed`.

## Data directory

```text
<data_dir>/capture/color/000042.png        the frame; written last, so it marks a complete record
<data_dir>/capture/robot_xy/000042.txt     x y yaw (m, m, rad, world frame)
<data_dir>/capture/frame_meta/000042.json  capture time (ISO 8601 with a timezone), memory_id, metadata
<data_dir>/memory/entries.jsonl            one record per frame, append-only
<data_dir>/memory/memory_index.json        memory_id -> line of entries.jsonl
<data_dir>/index/index.bin                 FAISS IndexFlatIP, one row per frame
<data_dir>/index/frame_paths.json          row -> frame file
<data_dir>/index/mask_indices.json         one 0 per row (EmbodiedAgent's per-row slot)
```

Frame `000042.png` is `memory_id` `mem_000042`. The vectors in `index.bin` belong to one
model (`embedding_server`'s `SIGLIP_MODEL`); another model's vectors are not comparable
with them.

## Dependencies

`numpy`, `pillow` and `faiss-cpu` (the `ros` image's lock step
`docker/locks/ros-amd64-12.txt`).

## Tests

In the `ros` container, after building the package:

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
colcon test --packages-select golem_object_memory --event-handlers console_direct+; colcon test-result --verbose
```

The linters, `test/test_store_and_index.py` (the record store, the index and its files,
warm starts, failed embeds, the join of hits with poses and timestamps) and
`test/test_memory.py` (the capture files and their order, live recall, time windows,
restarts that continue ids and index each frame once, refusals), all against the fake
embedder in `test/fakes.py`. They need no GPU, model or ROS graph.
