# Diagnose dropped DDS samples on Linux

Start on the receiving host. GOLEM uses host networking on Linux, so kernel
settings affect other applications too. Record current settings and compare
the same workload before and after each change. Schedule network changes
with the operator while hardware control is stopped.

## Check the receiver

Run these commands twice during a representative sensor workload. Match
each counter to the label in the line above it and compare the two readings.

```bash
grep -E '^(Udp|Ip):' /proc/net/snmp
sysctl net.core.rmem_max net.core.rmem_default net.core.netdev_max_backlog
sysctl net.ipv4.ipfrag_high_thresh net.ipv4.ipfrag_max_dist net.ipv4.ipfrag_time
ip -s link
```

| Observation | Next check |
|---|---|
| UDP `RcvbufErrors` increases | Check the receive buffer requested by CycloneDDS and the host limit. |
| IP `ReasmFails` or `ReasmTimeout` increases | Check fragment loss, reassembly limits and the sender’s message size. |
| Interface drops increase or a CPU saturates | Inspect the active interface, receive queues and IRQ distribution. |
| No counter increases | Check the selected domain, publisher rate, QoS and subscriber load before tuning the kernel. |

## Receive buffers

The ROS container mounts `core_ws/cyclonedds.xml` at
`/home/code/cyclonedds.xml`. Check `CYCLONEDDS_URI` inside the container.
Keep multicast limited to discovery to avoid flooding the robot network
with sensor data. The Linux config requests a 16 MB receive buffer.

If the host limit is below the request, record the current value and raise
the ceiling for a test. Skip this command if the ceiling is already higher.

```bash
previous_rmem_max=$(sysctl -n net.core.rmem_max)
sudo sysctl -w net.core.rmem_max=16777216
```

Restart the affected processes to recreate their sockets. Repeat the checks.
To restore the recorded value in the same shell, run
`sudo sysctl -w net.core.rmem_max="$previous_rmem_max"`.
For a persistent change, use a reviewed `key=value` entry in
`/etc/sysctl.d/10-cyclonedds.conf`.

## Receive queues and CPU load

Identify the actual network interface with `ip -s link`. Compare its queue
interrupts in `/proc/interrupts` and the per-CPU counts below under load.

```bash
grep NET_RX /proc/softirqs
systemctl is-active irqbalance
```

If one receive queue shares a busy core, review the IRQ affinity and the
stack’s printed CPU sets together. IRQ numbers and idle cores vary by host.
Record the existing affinity and service state before testing a change.

## Fragment reassembly

A large UDP datagram can span many IP fragments. Losing one fragment loses
the datagram before UDP sees it. If reassembly errors rise while UDP counters
stay flat, check link drops, path MTU and the sender’s `MaxMessageSize`.
Test smaller datagrams before increasing host-wide reassembly memory or
changing discard limits.

## Verify

Under the same load, compare counter deltas and the affected topic’s rate
and gaps. In a sourced ROS shell, use `ros2 topic hz /lowstate` and repeat
with the affected sensor topic. Check that both streams remain stable.
