"""Say what marl_deploy_node waited for when its control tick stood still, without ROS and without waiting itself.

Off unless PAUSE_LOG_ENV names a folder. The node then only writes times into shared memory at each tick (PauseLog); a
process of its own (watch) reads them, and Linux's records of the node's threads, and writes the reports. So neither a
held interpreter lock nor a blocked file keeps a pause from being recorded, and the logging can't block the tick.

The folder gets, per node process, pauses_<pid>.jsonl (one report a pause) and stacks_<pid>.txt (each Python thread's line
DUMP_S into a pause, written by faulthandler's signal handler, which needs no interpreter lock).
"""

import collections
import faulthandler
import gc
import json
import mmap
import os
import signal
import subprocess
import sys
import time

PAUSE_LOG_ENV = "GOLEM_PAUSE_LOG"
PAUSE_S = 0.05        # s: a tick this long, or this long without a tick, is a pause
DUMP_S = 0.1          # s into a pause: write the Python stacks
POLL_S = 0.005        # s between two looks of the watcher
BASELINE_S = 0.05     # s between two notes of the threads' counters while ticks come
GIVE_UP_S = 5.0       # s: a pause still going on is reported and then left
MAX_REPORTS = 500     # reports a process writes
DUMP_SIGNAL = signal.SIGUSR2
# the shared memory's doubles: monotonic s, except TICKING (1 while a tick runs), TICKS (count) and CLOSED (1 at the end);
# LONG_START and LONG_END: the last pause as the node itself saw it, for a watcher that stood still as well
BEAT, TICKING, TICKS, GC_START, GC_END, CLOSED, LONG_START, LONG_END = range(8)
SLOTS = 8


class PauseLog:
    """Note the ticks and Python's garbage collections for the watcher process, which it starts."""

    def __init__(self, folder: str):
        """folder: where the reports go; made if missing. Takes over DUMP_SIGNAL. Call it from the ticks' thread."""
        os.makedirs(folder, exist_ok=True)
        self._stacks = open(os.path.join(folder, f"stacks_{os.getpid()}.txt"), "a")   # the watcher adds headings
        faulthandler.register(DUMP_SIGNAL, file=self._stacks, all_threads=True)
        shared = os.memfd_create("pause_log")
        os.ftruncate(shared, 8 * SLOTS)
        self._slots = memoryview(mmap.mmap(shared, 8 * SLOTS)).cast("d")
        self._slots[BEAT] = time.monotonic()
        gc.callbacks.append(self._on_gc)
        self._watcher = subprocess.Popen(
            [sys.executable, "-m", "lmg_deploy.pause_log", str(shared), folder], pass_fds=[shared])
        os.close(shared)

    def timed(self, tick):
        """Return tick, noting when it starts and ends."""
        slots = self._slots

        def beat():
            """Note a tick's start or end, and the pause before it if it was one."""
            now, last = time.monotonic(), slots[BEAT]
            if now - last >= PAUSE_S and slots[TICKS]:
                slots[LONG_END], slots[LONG_START] = now, last
            slots[BEAT] = now

        def timed_tick():
            """Run the tick between two beats."""
            beat()
            slots[TICKING] = 1.0
            slots[TICKS] += 1.0
            try:
                return tick()
            finally:
                slots[TICKING] = 0.0
                beat()
        return timed_tick

    def _on_gc(self, phase: str, _info: dict) -> None:
        """Note a garbage collection's start or end."""
        self._slots[GC_START if phase == "start" else GC_END] = time.monotonic()

    def close(self) -> None:
        """End the watcher once it has written what it has."""
        self._slots[CLOSED] = 1.0
        gc.callbacks.remove(self._on_gc)
        self._watcher.wait(timeout=5.0)
        faulthandler.unregister(DUMP_SIGNAL)
        self._stacks.close()


def _read(path: str) -> str:
    """Return a /proc file's text, "" where there is none (a thread that ended) or no permission."""
    try:
        with open(path) as file:
            return file.read()
    except OSError:
        return ""


def _threads(pid: int) -> list[int]:
    """Return the process's thread ids, [] when it has ended."""
    try:
        return [int(tid) for tid in os.listdir(f"/proc/{pid}/task")]
    except OSError:
        return []


def _counters(pid: int) -> dict:
    """Return {thread id: its name, ms on a core, ms waiting for one, page faults (from memory, from disk)}."""
    out = {}
    for tid in _threads(pid):
        stat, sched = _read(f"/proc/{pid}/task/{tid}/stat"), _read(f"/proc/{pid}/task/{tid}/schedstat").split()
        if not stat or len(sched) < 2:
            continue
        name, fields = stat[stat.index("(") + 1:stat.rindex(")")], stat[stat.rindex(")") + 2:].split()
        out[tid] = {"name": name, "ran_ms": 1e-6 * int(sched[0]), "waited_core_ms": 1e-6 * int(sched[1]),
                    "faults": int(fields[7]), "disk_faults": int(fields[9])}
    return out


def _doing(pid: int, tid: int) -> str:
    """Return what a thread does now: its state (R runs or wants a core, S sleeps, D waits for a device, T stopped), the
    system call it is in with the file it is on, and the kernel function it sleeps in."""
    stat = _read(f"/proc/{pid}/task/{tid}/stat")
    if not stat:
        return "ended"
    state = stat[stat.rindex(")") + 2]
    if state == "R":
        return state
    call = _read(f"/proc/{pid}/task/{tid}/syscall").split()
    text = f"{state} in {_read(f'/proc/{pid}/task/{tid}/wchan') or '?'}"
    if len(call) > 2 and call[0] in FILE_CALLS:
        try:
            on = os.readlink(f"/proc/{pid}/fd/{int(call[1], 16)}")
        except OSError:
            on = "?"
        text += f", {FILE_CALLS[call[0]]} on {on}"
    return text


# x86-64 and arm64 numbers of the system calls that wait for the file in their first argument
FILE_CALLS = ({"0": "read", "1": "write", "20": "writev", "44": "sendto", "46": "sendmsg", "74": "fsync",
               "75": "fdatasync"} if os.uname().machine == "x86_64" else
              {"63": "read", "64": "write", "66": "writev", "206": "sendto", "211": "sendmsg", "82": "fsync",
               "83": "fdatasync"})


def _pressure() -> dict:
    """Return ms so far in which some task of the computer waited for a core, a disk or memory (Linux's PSI)."""
    out = {}
    for kind in ("cpu", "io", "memory"):
        text = _read(f"/proc/pressure/{kind}")
        if text:
            out[kind] = 1e-3 * int(text.splitlines()[0].rsplit("total=", 1)[1])
    return out


STOOD_STILL = "the watcher did not run either: the computer, the container or its cores stood still"


def _cause(length: float, report: dict, main: int) -> str:
    """Return in words what most of a pause of length ms went to, "not known" where the records don't say.

    report: its watcher_late_ms, gc_ms and threads. main: the thread id of the ticks.
    """
    half, threads = 0.5 * length, report["threads"]
    if report["watcher_late_ms"] > half:
        return STOOD_STILL
    if report["gc_ms"] > half:
        return "Python's garbage collection"
    tick = threads.get(main)
    if tick is None:
        return "not known"
    most = max(tick["doing"], key=tick["doing"].get, default="")
    if most[:1] in ("T", "t"):
        return "the process was stopped by a signal"
    if tick["waited_core_ms"] > half:
        return "the tick's thread waited for a core"
    if tick["ran_ms"] > half:
        return "the tick's thread itself was computing"
    if ", " in most:
        return f"the tick's thread waited: {most}"
    for tid, thread in threads.items():
        if tid == main:
            continue
        if thread["ran_ms"] > half:
            return f"thread {tid} ({thread['name']}) computed while the tick's thread waited: see its Python line"
        doing = max(thread["doing"], key=thread["doing"].get, default="")
        if ", " in doing and ", read" not in doing:
            return f"thread {tid} ({thread['name']}) waited: {doing}, while the tick's thread waited: see its Python line"
    return "not known" if report["in_tick"] else "no tick was called (no /clock or timer), or not known"


def watch(shared: int, folder: str) -> None:
    """Report every pause of the parent process until it closes or dies. shared: its PauseLog's memory file."""
    pid = os.getppid()
    slots = memoryview(mmap.mmap(shared, 8 * SLOTS)).cast("d")
    while not slots[TICKS] and not slots[CLOSED] and os.getppid() == pid:   # the node's start is no pause
        time.sleep(POLL_S)
    before, pressure, noted, last, written = _counters(pid), _pressure(), time.monotonic(), time.monotonic(), 0
    told = slots[LONG_START]   # the start of the last pause reported
    with open(os.path.join(folder, f"pauses_{pid}.jsonl"), "w") as out:
        while written < MAX_REPORTS and not slots[CLOSED] and os.getppid() == pid:
            time.sleep(POLL_S)
            now, late, last = time.monotonic(), time.monotonic() - last - POLL_S, time.monotonic()
            beat, in_tick, ticks = slots[BEAT], bool(slots[TICKING]), slots[TICKS]
            if slots[LONG_START] > told and now - beat < PAUSE_S:   # it was over when this process ran again
                told = slots[LONG_START]
                length = 1e3 * (slots[LONG_END] - told)
                cause = STOOD_STILL if 1e3 * late > 0.5 * length else "not known: over before the watcher looked"
                out.write(json.dumps({"cause": cause, "wall_time": time.time() - (now - told), "monotonic_s": told,
                                      "length_ms": round(length, 1), "over": True, "tick": int(ticks), "in_tick": None,
                                      "watcher_late_ms": round(1e3 * late, 1), "load": os.getloadavg()[0]}) + "\n")
                out.flush()
                written += 1
            if now - beat < PAUSE_S:
                if now - noted > BASELINE_S:
                    before, pressure, noted = _counters(pid), _pressure(), now
                continue
            doing, dumped, after = collections.defaultdict(collections.Counter), False, {}
            while slots[BEAT] == beat and now - beat < GIVE_UP_S and not slots[CLOSED] and os.getppid() == pid:
                if not dumped and now - beat >= DUMP_S:
                    with open(os.path.join(folder, f"stacks_{pid}.txt"), "a") as stacks:
                        stacks.write(f"\n=== tick {ticks:.0f}, {1e3 * (now - beat):.0f} ms into its pause\n")
                    os.kill(pid, DUMP_SIGNAL)
                    dumped = True
                after.update(_counters(pid))   # kept for the threads that end with the pause
                for tid in after:
                    doing[tid][_doing(pid, tid)] += 1
                time.sleep(POLL_S)
                now, late, last = time.monotonic(), max(late, time.monotonic() - last - POLL_S), time.monotonic()
            over = slots[BEAT] != beat
            end = min(slots[BEAT], now) if over else now
            after.update(_counters(pid))
            length = 1e3 * (end - beat)
            collected = max(0.0, (slots[GC_END] if slots[GC_END] > slots[GC_START] else end) - max(slots[GC_START], beat))
            threads = {tid: {"name": a["name"], "ran_ms": round(a["ran_ms"] - b["ran_ms"], 1),
                             "waited_core_ms": round(a["waited_core_ms"] - b["waited_core_ms"], 1),
                             "faults": a["faults"] - b["faults"], "disk_faults": a["disk_faults"] - b["disk_faults"],
                             "doing": dict(doing[tid].most_common(4))}
                       for tid, a in after.items()
                       for b in [before.get(tid, dict.fromkeys(a, 0))]}   # a thread started since counts from 0
            report = {"wall_time": time.time() - (now - beat), "monotonic_s": beat, "length_ms": round(length, 1), "over": over,
                      "tick": int(ticks), "in_tick": in_tick, "watcher_late_ms": round(1e3 * late, 1),
                      "gc_ms": round(1e3 * collected, 1) if slots[GC_START] else 0.0,
                      "counted_ms": round(1e3 * (now - noted), 1), "load": os.getloadavg()[0],
                      "pressure_ms": {k: round(v - pressure.get(k, v), 1) for k, v in _pressure().items()}, "threads": threads}
            report = {"cause": _cause(length, report, pid), **report}
            out.write(json.dumps(report) + "\n")
            out.flush()
            written += 1
            told = beat
            while slots[BEAT] == beat and not slots[CLOSED] and os.getppid() == pid:   # given up: wait for its end
                time.sleep(POLL_S)
            before, pressure, noted, last = _counters(pid), _pressure(), time.monotonic(), time.monotonic()


if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_IGN)   # Ctrl-C ends the node, whose end ends this
    watch(int(sys.argv[1]), sys.argv[2])
