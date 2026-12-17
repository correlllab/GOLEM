# Building GOLEM images

## Purpose and dependencies

Use this guide when changing image dependencies or diagnosing a build.
Linux uses x86 with an NVIDIA GPU. Follow the [Mac guide](../docs/MAC.md)
for the reduced arm64 stack. Check out the submodules and LFS assets
and configure credentials as described in [Setup](../docs/SETUP.md).

## Build and launch

From the repository root, select profiles or omit them to build all
supported images. The wrapper builds `golem_base` for its dependents.

```bash
docker/scripts/docker_build.sh robocasa ros
```

Use [Running the stack](../docs/RUNNING.md) to start the containers.
The ROS launcher builds the workspace and opens a sourced shell.
Use the stack wrapper for simulator readiness checks and automatic bringup.

## Images and runtime inputs

### 3. `golem_base`

[BaseDockerfile](BaseDockerfile) supplies Ubuntu 22.04, ROS 2 Humble,
Python 3.10, CycloneDDS, the Unitree SDK and shared GPU and IK libraries.
Rebuild both dependent profiles when this image changes.

### 4. `golem_ros`

[RosDockerfile](RosDockerfile) layers ROS build tools, Livox SDK,
controllers, perception, navigation and drivers on the base. Use the
numbered constraints for each pip step. The default launcher builds
both robots’ packages from mounted `core_ws/src` and persists
`core_ws/{build,install,log}` on Linux.

### 5. `golem_sim_robocasa`

[RobocasaDockerfile](RobocasaDockerfile) adds the simulator, kitchen
assets and Livox messages to the base. Startup builds interface packages
in `msgs_ws` and reads mounted robot models. Linux requires EGL even
headless.

### 6. `golem_sim_isaac`

[IsaacDockerfile](IsaacDockerfile) starts from NVIDIA Isaac Sim and
supports H1-2 only. Use Isaac’s `python.sh` for Kit and its bundled libraries.

## Configuration

Rebuild images after changing Dockerfiles, copied inputs or dependencies.
Restart the launcher to rebuild mounted ROS packages. The [ROS launcher](scripts/launch_ros.sh)
stages a private copy of Livox with its ROS 2 manifest and Humble flags.
Keep that step intact. Running upstream `build.sh` in the shared workspace
can delete caches and hide build failures.

- Shell exports override `docker/.env`. Set `GOLEM_ASSETS_DIR` for host
  assets and `GOLEM_CACHE_DIR` for simulator caches (default `container_cache`).
  Keep credentials out of images, logs and version control.
- Follow [build input provenance](locks/SOURCES.md) for source revisions,
  apt snapshots, Python constraints and the kitchen asset digest. Update
  related pins together, including the shared Livox SDK revision.
- Put stable layers first. Add ROS dependencies before the final pip step
  that restores `setuptools==59.6.0`, `wheel<0.44` and `numpy<2` for
  colcon and the SciPy/Pinocchio ABI.
- Keep RoboCasa’s final MuJoCo version aligned with both [patches](patches/).
  The image intentionally overrides the upstream constraints. Check that
  patches apply and the simulator starts after changing any of these pins.

## Safety and limitations

Use the wrappers for mount checks and DDS isolation. Reserve domain 0 for
hardware. Run one stack per domain. Keep the ROS, RoboCasa and Isaac
Python environments separate because their NumPy and CUDA requirements differ.

## Testing and troubleshooting

```bash
python3 -m unittest discover -s tests/docker
```

Require the wrapper and pin tests to pass, rebuild affected images and
run the [smoke tests](../docs/DOCKER_TESTING.md). For shared runtime
changes run [both closed-loop tests](../tests/sim/README.md).

For stale ROS installs, compare the package named by the launcher with
the current source tree. Move obsolete build and install outputs aside
together before rebuilding. For missing Livox messages verify the
installed interfaces in `/opt/livox_ws` inside RoboCasa. An upstream
build script’s exit status alone cannot establish that they installed.
