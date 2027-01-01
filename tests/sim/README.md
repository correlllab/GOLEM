# Closed-loop simulation tests

## Purpose and dependencies

Use RoboCasa and ROS to check walking, arm control, SLAM and safety together.
Build both images with the [Docker wrappers](../../docker/BUILD.md).
The tests build the ROS workspace themselves.

## Run the tests

Run sequentially from the repository root. Leave `GOLEM_SIM_ODOM` unset.

```bash
tests/sim/test_sim_stack.sh --h12
tests/sim/test_sim_stack.sh --g1
tests/sim/test_lmg_explore.sh  # separate H1-2 frontier exploration test
```

## Checks and output

- The [stack test](test_sim_stack.py) waits for band release and Nav2, then
  sends a 1.5 m goal. The first arm goal must start while walking. Both
  the outward move and return home must reach their targets. Check the
  report for goal clearance, final position, balance, contacts, FAST-LIO
  rate, transform age, scan gaps and map growth.
- The [exploration test](test_lmg_explore.py) confirms LMG engagement
  and a workspace polygon, sends `/skill/frontier_explore` and checks at least 95% reachable floor
  coverage. Nav2 drives via `/nav_cmd_vel` when operator input is idle.
- Both check for falls, estops, unexpected `/lowcmd` publishers and
  ground-truth `/odom`. Keep `run.json`, `report.json` and logs from the
  printed output directory under `tests/results/` when reporting failures.

## Configuration

Set options in the shell. See the [stack](test_sim_stack.sh) and
[exploration](test_lmg_explore.sh) script headers for sensor options.

- Use a fresh `OUT` directory per run. The shared incremental build lives
  under `container_cache/sim_tests` by default. Set `GOLEM_CACHE_DIR` to
  isolate a build. `CORE_WS` builds the specified workspace in place.
- `GOLEM_TEST_VIDEO=1` records `stack.mp4` from MuJoCo and RViz on the
  host display (requires `DISPLAY`, `xauth`, `xwininfo` and FFmpeg with
  x11grab). Exploration renders `explore.mp4` from recordings.

## Safety and limitations

The containers share an isolated network namespace. The default DDS domains
are 199 for stack tests and 197 for exploration. Domain 0 is refused.
Use FAST-LIO odometry and `GOLEM_SIM_RATE=1` for acceptance. Other rates
are diagnostic. Video adds rendering load.

## Testing and troubleshooting

Require exit 0 and all checks passing. For stack tests, exit 1 means a
failed check or runtime failure. Match `FAIL` in `report.log` to
`sim.log`, `launch.log` and `drive.log`. For exit 2 check arguments,
domain, odometry and `OUT`. For exit 3 inspect `ros_build.log`.
Check `video.log` separately because video failure can leave the test green.
