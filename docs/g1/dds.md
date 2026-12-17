# DDS and networking

## Domains

**Domain 0 controls real hardware. Use one robot stack per domain.**
The H1-2 and G1 share command topics and wire types. ROS `/lowcmd` and
Unitree DDS `rt/lowcmd` reach the same motors.

- Choose an unused simulation domain from 1 to 232 in `docker/.env`.
  The default is 1. Check shell overrides with
  `env | grep -E '^(ROS_DOMAIN_ID|GOLEM_ROBOT)='`.
- Simulator wrappers reject domain 0. The Linux ROS wrapper requires explicit
  confirmation on 0. Manual simulator containers use host networking and
  can reach other hosts. G1 acceptance tests isolate their network.
- Prefer [paired startup](../RUNNING.md#paired-startup). It checks
  `rt/lowstate.mode_machine` before launching (G1 5, H1-2 6). Manual
  bringup skips this check. The [safety layer](safety.md) checks state
  identity but cannot identify which robot a controller intended to command.

## The robot's network

Use the wired interface for DDS multicast. Configure the laptop with
`192.168.123.222/24` and no gateway. The motion computer is
`192.168.123.161` and the development computer is `192.168.123.164`.
Check the interface name and link with `ip -br link`. See [hardware](hardware.md)
for the lab unit.

## The robot's topics

The ones that matter first:

| Kind | Topics |
| --- | --- |
| State | `rt/lowstate` (joints, IMU, remote; `rt/lf/lowstate` is a lower-rate copy), `rt/dex3/{left,right}/state`, `rt/secondary_imu`, `rt/lf/bmsstate` (battery), `rt/sportmodestate`, `rt/odommodestate`, `rt/state_estimator/*` |
| Commands | `rt/lowcmd` (every motor), `rt/arm_sdk` (arms, while Unitree's controller balances), `rt/dex3/{left,right}/cmd` |
| Services | `rt/api/<name>/request` and `/response`, e.g. `sport`, `motion_switcher`, `arm`, `voice` |

`rt/lowstate`'s layout and motor slots are in [Our G1](hardware.md#rtlowstate).

## Reading the robot without the stack

**`tools/read_lowstate.py` always subscribes on domain 0**, regardless of
`ROS_DOMAIN_ID`. It never publishes. Use it only for coordinated hardware
inspection. For the container procedure see [step 6](first-session.md).

For a laptop environment, run these commands from the GOLEM root after
initializing submodules. Set `G1_DDS_INTERFACE` to the wired port.

```bash
conda create -n g1 python=3.10
conda activate g1
python -m pip install -e ./unitree_sdk2_python
export G1_DDS_INTERFACE=enp130s0
python tools/read_lowstate.py
```

Check `mode_machine`, `mode_pr`, tick, IMU and joint angles. Stop with Ctrl+C.
For burst losses, see [DDS tuning](../DDS_TUNING.md). For missing simulator
topics, compare the domain in the client shell and the ROS container.
