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

Status: the Python core and the ROS node, which `h12_desktop.launch.py` starts with
`embedding_server`. The Gemini rerank
is not here yet: a goal asking for it gets the FAISS order (`fallback_reason`
`rerank_unavailable`).

## The node

`object_memory` (`launch/object_memory.launch.py`, whose arguments describe every
parameter). Every `capture_interval_sec` (2 s of robot time) it stores the latest head-camera
frame (`/realsense/head/color/image_raw/compressed`) with the pose of `pelvis` in `map`, looked
up in TF at the image's stamp, and the UTC wall time; `/embed` indexes it. It captures nothing
until `/embed` answers, and skips a frame whose pose TF cannot give. `map` is slam_toolbox's on
FAST-LIO: no simulator ground truth is read. `map` starts anew with every bringup, so each
start opens a new data directory under `~/.ros/golem_object_memory/<UTC start time>` unless
`data_dir` names one.

It serves `/skill/retrieve_memory` (`custom_ros_messages/action/SkillRetrieveMemory`): a text
query, `top_k` (0: `default_top_k`) and an optional clock-time window (`time_from`,
`time_to`); the result is the matching frames' `memory_ids`, `image_paths`, the `robot_poses`
they were taken from (`Pose2D` in `map`), `scores` and `timestamps`. It succeeds with at least
one hit and never moves the robot. `after_memory_id` limits a query to frames stored after
that one.

`/object_memory/mark_stale` (`custom_ros_messages/srv/MarkMemoryStale`) takes an object's name
and `memory_ids`: frames it was looked for from and not found. Later queries for that name leave
them out; other queries still recall them. An empty name or an unknown id marks nothing.

`/object_memory/observed` (`nav_msgs/OccupancyGrid`, latched, `map`) says which cells the camera
has seen: 100 observed, 0 not, and nothing outside the grid is. A cell is observed once an indexed
frame's depth image shows a surface in it within `observed_max_range`, no higher than
`observed_max_height` above the floor. Space behind a wall or a counter is not. A frame taken while
the camera moves faster than `observed_max_speed` or `observed_max_turn_rate`, or without a depth
image and `camera_info` to match, is stored and recalled but observes nothing; the node's log says
why. The stamp is that of the newest frame counted.

Limits:

- The observed cells start empty with the node, also when `data_dir` reopens a memory.
- They stay where they were drawn: a large SLAM correction leaves the older ones shifted.
- The space under a table counts as observed once the table's top is seen.
- The speed limits are unmeasured on the real robots.

```bash
# in golem_ros, with the sim's bringup and model_server's embedding_server running
ros2 run model_server embedding_server &
ros2 launch golem_object_memory object_memory.launch.py use_sim_time:=true
ros2 action send_goal /skill/retrieve_memory custom_ros_messages/action/SkillRetrieveMemory \
  "{query: 'the refrigerator', top_k: 3}" --feedback
```

`golem_skills` walks to these poses to find an object that is out of view: see
[navigate to a remembered object](../golem_bringup/common_cmds.md#navigate-to-a-remembered-object).

## Modules

| Module | What it does |
|---|---|
| `node.py` | `ObjectMemoryNode`: the capture timer, the TF lookup and `/skill/retrieve_memory` |
| `coverage.py` | `Coverage` and `observed_cells`: the cells a depth image shows, counted once its frame is indexed |
| `embed_client.py` | `EmbedClient`: the embedder over `/embed`, callable from any thread |
| `memory.py` | `ObjectMemory`: stores a frame with its pose and capture time (`add_frame`), indexes it live, recovers the frames a previous run left unindexed, and answers `query(text, top_k, rerank, time_from, time_to)` with ranked `MemoryHit`s. A rerank asked for is not run yet (`fallback_reason` `rerank_unavailable`) |
| `frame_index.py` | `FrameIndex`: embeds queued frames on a background thread into a FAISS `IndexFlatIP` of unit vectors, written after every frame, and searches it by text (EmbodiedAgent's `EmbeddingWorker`) |
| `episodic_memory.py` | `EpisodicMemory`: the append-only record of each frame (EmbodiedAgent's) |
| `retrieval.py` | `retrieve_memory_candidates`: joins index hits with their memory_id, pose and timestamp (EmbodiedAgent's) |
| `schemas.py` | the records: `MemoryEntry` and `MemoryCandidate` (EmbodiedAgent's) |

The embedder is any object with `embed_images(list of HxWx3 uint8 RGB arrays)` and
`embed_texts(list of str)`, each returning an (N, D) float32 array of unit rows in one
space and raising on failure; the node passes `EmbedClient`.

## Data directory

```text
<data_dir>/capture/color/000042.png        the frame; written last, so it marks a complete record
<data_dir>/capture/robot_xy/000042.txt     x y yaw (m, m, rad, world frame)
<data_dir>/capture/frame_meta/000042.json  capture time (ISO 8601 with a timezone), memory_id, metadata
<data_dir>/memory/entries.jsonl            one record per frame, append-only
<data_dir>/memory/memory_index.json        memory_id -> line of entries.jsonl
<data_dir>/memory/stale.json               object name -> memory_ids marked stale for it
<data_dir>/index/index.bin                 FAISS IndexFlatIP, one row per frame
<data_dir>/index/frame_paths.json          row -> frame file
<data_dir>/index/mask_indices.json         one 0 per row (EmbodiedAgent's per-row slot)
```

Frame `000042.png` is `memory_id` `mem_000042`. The vectors in `index.bin` belong to one
model (`embedding_server`'s `SIGLIP_MODEL`); another model's vectors are not comparable
with them.

## Dependencies

`rclpy`, `tf2_ros`, `nav_msgs`, `custom_ros_messages`, `numpy`, `opencv`, `pillow`, and `faiss-cpu`
(the `ros` image's lock step `docker/locks/ros-amd64-12.txt`); at run time `model_server`'s
`embedding_server`.

## Tests

In the `ros` container, after building the package:

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
colcon test --packages-select golem_object_memory --event-handlers console_direct+; colcon test-result --verbose
```

The linters, `test/test_store_and_index.py` (the record store, the index and its files,
warm starts, failed embeds, the join of hits with poses and timestamps) and
`test/test_memory.py` (the capture files and their order, live recall, time windows,
stale marks, restarts that continue ids and index each frame once, refusals), against the fake embedder in
`test/fakes.py`, and `test/test_node.py`: the node in one process with a stub `/embed` on that
embedder, a fake camera and a static `map -> pelvis` (a frame stored with its pose and recalled
through the action, one store per new frame, no capture without `/embed` or a pose, goals that
abort, a still view observed at its place in the map and a turning one not, frames marked
stale), and `test/test_coverage.py` (range, occlusion, height, camera motion, the wait for the
index). The ROS tests run on DDS domain 98 (`test/conftest.py`). None needs a GPU or a model.
