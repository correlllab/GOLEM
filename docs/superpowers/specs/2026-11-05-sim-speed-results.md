# Checking RoboCasa timing

Run `tests/sim/test_sim_stack.sh --h12` and `tests/sim/test_sim_stack.sh --g1`
separately on an unused simulation domain. Use the default rate of 1 for
acceptance. Record the printed CPU sets, sensor settings, host, revision and
real-time factor (sim seconds per wall second). Repeat both configurations on
the same host. Measure viewer-only runs separately.

## CPU pinning

Compare the default with `GOLEM_CPU_PINNING=0`. On the i7-14700F, the original
single full-stack runs went from 0.79 to 0.86 on H1-2 and 0.92 to 0.98 on G1.
These samples do not establish a performance threshold.

## Tier 2

When a G1 navigation check reports phantom cells, compare raw `/livox/lidar`
points in the scan height band with the filtered scan. Check timestamps, frame
alignment and FAST-LIO throughput before changing the caster. The reference
run had no free-space returns in that band within 4 m among 2.1 million raw
points. See [G1 checks](../../../tests/g1/README.md) for the affected area.

## Physics and timeouts

Compare `mj_step` with matching fixture collisions and sensor load. With fixture
exclusions the two standing H1-2 medians were 0.497 and 0.492 ms on MuJoCo
3.3.1 and 0.288 and 0.286 ms on 3.17.0. Both full stacks were capped at 1x.
Keep the MuJoCo lock and compatibility patches together.

Check `/clock` progress during a DeliGrasp timeout. A 0.2 s simulation settle
would exhaust its 20 s wall limit at 0.01x. Keep the wall limit so a stalled
physics loop cannot block the caller indefinitely.
