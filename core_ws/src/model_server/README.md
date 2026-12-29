# model_server

Self-contained ROS 2 (ament_python) package hosting the project's heavy
model-inference servers. Each server is a single file that imports nothing from
other workspace perception packages; the servers share only this package's
`lifecycle`, `model_logging` and `rotations` modules (`model_logging` and
`rotations` are imported by `golem_skills` too).

## Executables

| Executable | Service | Interface | Notes |
|---|---|---|---|
| `gemini_server` | `/gemini_query`, `/gemini_point` | `custom_ros_messages/srv/GeminiQuery`, `custom_ros_messages/srv/GeminiPoint` | `/gemini_query`: image/text → Gemini text (optional captioned `images` and per-request `model`). `/gemini_point`: image + prompt → list of pixel points (`geometry_msgs/Point[]`, x=col, y=row) + labels from Gemini's normalized `[y, x]` output. Needs `GEMINI_API_KEY` (or `GOOGLE_API_KEY`). |
| `sam_server` | `/sam_segment` | `custom_ros_messages/srv/SamSegment` | SAM3 segmentation from a name and boxes. With a positive box it answers with the mask that fits the box, or fails if none does; by name alone, with the best score. `alike` counts the objects that fit about as well: more than one means the prompt does not say which is meant. Loads `weights/sam3.pt`. |
| `graspgen_server` | `/graspgen` | `custom_ros_messages/srv/GraspGen` | GraspGenX 6-DOF grasp planning. Loads `weights/graspgen/release/{gen,dis}`. |
| `yolo_server` | pub/sub: `<image_topic>/detections` | `custom_ros_messages/msg/DetectionBundle` | YOLO-World open-vocabulary detection. Subscribes to N `image_topics` (CompressedImage), publishes a DetectionBundle per input topic at `publish_rate_hz` (default 5 Hz). Classes come from the live `queries` param. Loads `weights/yolo_world_battery_best.pt`. |
| `embedding_server` | `/embed` | `custom_ros_messages/srv/Embed` | Images or texts → unit vectors in one space (SigLIP base, `google/siglip-base-patch16-256`, 768-d), so a text vector ranks images by inner product. Loads `weights/siglip-base-patch16-256/` when present, else downloads from HuggingFace. At most 64 inputs per request. |

Run with `ros2 run model_server <executable>`.

## Weights

All checkpoints live under `weights/`. The YOLO-World and GraspGenX ones are
tracked with Git LFS; `sam3.pt` is not in git (`weights/.gitignore` ignores it):
download it yourself (gated, see `weights/README.md`):

```
weights/
  sam3.pt                                    # SAM3 (facebook/sam3)
  yolo_world_battery_best.pt                 # YOLO-World, fine-tuned for the battery workcell
  graspgen/release/gen/{config.yaml,epoch_736.pth}   # GraspGenX generator
  graspgen/release/dis/{config.yaml,epoch_1056.pth}  # GraspGenX discriminator
  siglip-base-patch16-256/                   # SigLIP (optional local copy; not in git)
```

`sam_server`, `yolo_server` and `embedding_server` resolve weights relative to this
package via `__file__` (works with `colcon build --symlink-install`);
`MODEL_SERVER_WEIGHTS_DIR` overrides that root for those three. `graspgen_server` reads its checkpoints only
from `GRASPGENX_CHECKPOINT_DIR` (required; the ros compose sets it to this
package's `weights/graspgen`) and its gripper description from
`GRASPGENX_ASSETS_DIR` (required; the ros compose sets it to
`/opt/graspgenx/assets`, where the ros image stages it).

## Dependencies

ROS deps are in `package.xml`. The model libraries are pip-installed in the ros
container and have no rosdep keys: `google-genai`, `pillow` (gemini); `torch`,
`pillow`, `sam3` (sam); `torch`, `graspgenx` (graspgen); `torch`, `ultralytics`
(yolo); `torch`, `transformers`, `sentencepiece` (SigLIP's tokenizer), `pillow`
(embedding).

Previous logs are retained by default. Archive them before setting
`clear_logs:=true` on a model node or `model_clear_logs:=true` in H1-2
vision bringup. This deletes the affected model log directories at startup
even when logging is disabled.

## Tests

In the `ros` container, after building the package:

```bash
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
colcon test --packages-select model_server --event-handlers console_direct+; colcon test-result --verbose
```

`test/test_embedding_server.py` checks `embedding_server`'s request checks, where it
loads the model from, and that its vectors are float32 unit rows with texts padded to
the maximum length (SigLIP's training convention), on a stubbed model; it needs no GPU
or weights. `test/test_gemini_server.py` checks the order in which `gemini_server` sends
a request's image, prompt, captions and further images, its refusals, pointing parser,
and the config of a request that names another model; it calls no API.
`test/test_graspgen_server.py` checks `graspgen_server`'s model lock timeout and gripper
width lookup without loading weights. `test/test_lifecycle.py` checks startup log
retention, `clear_logs`, and ordered server teardown on spin errors.
`test/test_mask_choice.py` and `test/test_sam_server.py` check which mask `sam_server`
answers with and how many objects it counts, on a stubbed model. `yolo_server` has no
tests.
