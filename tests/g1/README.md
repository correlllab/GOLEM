# G1 acceptance tests

End-to-end tests of the G1 in the RoboCasa sim with its whole bringup (`golem_bringup`). Each one
builds `core_ws` for the G1, starts the sim headless in the layout 9 (the walk
test: 34, with open floor ahead of the robot) / style 9 / seed 42 kitchen,
runs `g1_sim.launch.py` and the test's steps beside it, and then checks the sim's own
recording of the run.

```bash
tests/g1/test_sim_bringup.sh                 # the arm test
tests/g1/test_sim_bringup.sh --walk          # the walk test
tests/g1/test_sim_nav.sh                     # the nav test, FAST_LIO odometry
tests/g1/test_sim_explore.sh                 # frontier exploration of the kitchen
```

A test that passes ends with `PASSED: <n>/<n> checks` and exits 0. A failing check prints `FAIL`
with its reason, and the last line reads `FAILED: <passed>/<total> checks`. Each script's header
lists its environment knobs, and each `test_sim_*.py` docstring says what it checks.

## Choose a check

| Test | Inspect |
|---|---|
| Arms | Startup, band release, `arms_front_45` tracking, left-hand closure and waist hold after arm-controller shutdown |
| Walk | Unsupported standing, five seconds at 0.3 m/s, then waist hold after arm-controller shutdown |
| Navigation | Goal completion, stability, contacts, scan rate, map quality and localization. Use `NAV_GOAL` for a specific goal or `NAV_USE_HANDS=false` to isolate hand-driver effects. |
| Exploration | At least 95% reachable-floor coverage, no phantom cells, stable stance and no obstacle contacts or estop |

For arms and walking, check the sensor rates and frames, pre-pose and
release sequence. The G1 starts HOMIE on band release. When the arm
controller exits, the waist must hold while the legs balance. See
[G1 safety](../../docs/g1/safety.md) for the expected shutdown behavior.

## Run conditions

- Build the `robocasa` and `ros` images first. The wrapper builds the workspace
  under `container_cache/g1_tests`. Run one test at a time. `CORE_WS` selects
  an alternate workspace and builds it in place.
- The containers share an isolated network. Arm, walk, navigation and
  exploration default to domains 195–198 respectively. A shell export
  overrides the domain. Domain 0 is refused.
- Keep `GOLEM_SIM_ODOM=0`. Navigation uses FAST-LIO. The harness records
  state in the simulator process. See [shared test infrastructure](../sim/README.md)
  for the container workflow.

## Investigate failures

For low exploration coverage, inspect backward goals, pelvis tilt and
progress-checker aborts. For phantom cells, compare the raw returns with
the scan height band as described in the [lidar diagnostic](../../docs/superpowers/specs/2026-11-05-sim-speed-results.md#tier-2).
Keep the failing check and preserve the complete run directory.

When changing simulator hooks, sensor names or log messages, update the
corresponding test parsers in the same commit. Check `SimInterface` recording,
band timing, policy start and fault logs, launch refusals and safety events.

## Output

Each run writes to `tests/results/g1-<test>-<time>-<pid>/`, where `<test>` is `bringup`, `walk`,
`nav` or `explore`. The directory holds:

- `run.json`: the exit codes, the domain, the commit, the submodules, the working tree and the
  image IDs.
- `report.log` and `report.json`: the checks and their numbers.
- `sim.log`, `launch.log`, `drive.log` and `ros_build.log`.
- the recordings: `sim.npz`, `events.json` and, for nav and explore, `drive.npz`, `map.npz`,
  `scene.npz`, `goal.json` and `contacts.json`.

Each test stops the sim (`stop` file) and waits for its recording before it stops the bringup,
so the recordings end with the robot standing, not with it falling once `rt/lowcmd` is silent.
The report cuts a recording at the first sim-time reversal (MuJoCo resetting the scene): a reset
before the test's `end` mark fails the run, one after it is noted.

When a test fails, keep the whole directory.
