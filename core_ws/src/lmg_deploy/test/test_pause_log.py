"""Test pause_log on a real process: it ticks every 10 ms, one pause of a known cause is made, and the report must name it."""

import json
import os
import signal
import subprocess
import sys
import textwrap
import time

import pytest

SETUP = """
import ctypes, gc, os, signal, sys, threading, time
from lmg_deploy.pause_log import PauseLog
folder = sys.argv[1]
in_tick, held = [], ctypes.PyDLL(None)      # PyDLL: the interpreter lock stays held during a call
def busy(seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        pass
def tick():
    if in_tick:
        in_tick.pop()()
def other_thread(work):
    def start_and_wait():
        threading.Thread(target=work, name="goal").start()
        time.sleep(0.001)
    return start_and_wait
log = PauseLog(folder)
run = log.timed(tick)
def ticks(count):
    for _ in range(count):
        run()
        time.sleep(0.009)
time.sleep(0.5)                             # the watcher starts
ticks(50)
"""
END = """
ticks(30)
log.close()
"""


def _report(tmp_path, pause, outside=None):
    """Run a ticking process that makes pause, outside(process) meanwhile; return its reports from 0.5 s on and its stacks."""
    code = SETUP + textwrap.dedent(pause) + END
    process = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)])
    if outside is not None:
        outside(process)
    assert process.wait(timeout=30) == 0
    lines = (tmp_path / f"pauses_{process.pid}.jsonl").read_text().splitlines()
    return [r for r in map(json.loads, lines) if r["tick"] > 0], (tmp_path / f"stacks_{process.pid}.txt").read_text()


def test_ticks_on_time_report_nothing(tmp_path):
    """Without a pause there is no report and no stack."""
    reports, stacks = _report(tmp_path, "")
    assert reports == [] and stacks == ""


@pytest.mark.parametrize("pause, cause, line", [
    # the tick computes
    ("in_tick.append(lambda: busy(0.3)); ticks(1)", "the tick's thread itself was computing", "in busy"),
    # another thread sleeps in C with the interpreter lock, as rclpy's log and publish calls do
    ("def hold(): held.usleep(300000)\nin_tick.append(other_thread(hold)); ticks(1)", "not known", "in hold"),
    # another thread writes to a full pipe with the interpreter lock: a log file that takes nothing
    ("""
     r, w = os.pipe()
     os.set_blocking(w, False)
     try:
         while True: os.write(w, bytes(4096))
     except BlockingIOError: pass
     os.set_blocking(w, True)
     # another process empties it, as every thread of this one waits
     child = os.fork()
     if child == 0:
         time.sleep(0.35); os.read(r, 65536); time.sleep(0.2); os._exit(0)
     def blocked(): held.write(w, bytes(4096), 4096)
     in_tick.append(other_thread(blocked)); ticks(1)
     """, "write on pipe:", "in blocked"),
    # a garbage collection
    ("""
     gc.disable(); junk = [[i] for i in range(6000000)]; ticks(10)
     in_tick.append(gc.collect); ticks(1); gc.freeze()
     """, "Python's garbage collection", None),
])
def test_a_pause_is_reported_with_its_cause(tmp_path, pause, cause, line):
    """The one pause is reported with about its length and what it went to, and the Python line of the thread behind it."""
    reports, stacks = _report(tmp_path, pause)
    in_tick = [r for r in reports if r["in_tick"]]
    assert len(in_tick) == 1, reports
    assert cause in in_tick[0]["cause"], json.dumps(in_tick[0])
    if line is not None:
        assert 280 < in_tick[0]["length_ms"] < 420 and in_tick[0]["over"]
        assert line in stacks


def test_a_stopped_process_is_named(tmp_path):
    """A process the system stops for 0.3 s: the report says so, though the process could not log anything."""
    def stop(process):
        time.sleep(3.0)
        os.kill(process.pid, signal.SIGSTOP)
        time.sleep(0.3)
        os.kill(process.pid, signal.SIGCONT)
    reports, _ = _report(tmp_path, "ticks(400)", stop)
    assert len(reports) == 1 and "stopped by a signal" in reports[0]["cause"], reports


def test_a_pause_the_watcher_slept_through_is_reported(tmp_path):
    """Node and watcher stopped together, the node goes on first: the pause is reported, as the computer's."""
    def stop(process):
        time.sleep(3.0)
        watcher = int((tmp_path / "watcher").read_text())
        for pid in (watcher, process.pid):
            os.kill(pid, signal.SIGSTOP)
        time.sleep(0.3)
        os.kill(process.pid, signal.SIGCONT)
        time.sleep(0.03)
        os.kill(watcher, signal.SIGCONT)
    reports, _ = _report(tmp_path, "open(folder + '/watcher', 'w').write(str(log._watcher.pid)); ticks(400)", stop)
    assert len(reports) == 1 and 280 < reports[0]["length_ms"] < 420, reports
    assert reports[0]["cause"].startswith("the watcher did not run either"), reports


def test_a_pause_just_over_the_limit_is_not_blamed_on_the_computer(tmp_path):
    """Ticks of 51 to 53 ms, which the watcher may see only when they are over: each is reported, none as its own stop."""
    reports, _ = _report(tmp_path, "for n in range(30): in_tick.append(lambda: busy(0.051 + 0.0001 * (n % 20))); ticks(1)")
    assert len(reports) == 30
    assert not [r for r in reports if r["cause"].startswith("the watcher did not run") and r["watcher_late_ms"] < 25]


def test_a_wait_between_ticks_is_not_blamed_on_a_tick(tmp_path):
    """No tick for 0.3 s, as when the simulator stalls: reported as such."""
    reports, _ = _report(tmp_path, "time.sleep(0.3)")
    assert len(reports) == 1 and not reports[0]["in_tick"] and reports[0]["cause"].startswith("no tick was called"), reports


def test_the_watcher_ends_with_its_process(tmp_path):
    """A node that dies leaves no watcher behind."""
    code = SETUP + "print(log._watcher.pid, flush=True); os.kill(os.getpid(), signal.SIGKILL)"
    process = subprocess.run([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, text=True)
    watcher = int(process.stdout)
    for _ in range(100):
        stat = f"/proc/{watcher}/stat"
        if not os.path.exists(stat) or open(stat).read().rsplit(")", 1)[1].split()[0] == "Z":
            return
        time.sleep(0.05)
    pytest.fail("the watcher still runs")
