"""Check the estop box both H1-2 sims serve, and that estop_node's serial reader follows it.

The RoboCasa sim's server (golem_robocasa/estop_server.py) and the Isaac sim's copy
(CL_isaaclab_sim/src/python/sensors/estop_server.py) are loaded by path and run the same
tests on a free local port: the lines a client gets, the toggle, what a client sees when the
sim stops, and the port of a ROS domain. The last class runs the estop package's
EstopSerialInterface, as estop_node does, against the RoboCasa server over pyserial's
socket:// URL; it is skipped without pyserial or the estop submodule.
"""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import socket
import sys
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
SERVERS = {
    'robocasa': ROOT / 'golem_robocasa' / 'estop_server.py',
    'isaac': ROOT / 'CL_isaaclab_sim' / 'src' / 'python' / 'sensors' / 'estop_server.py',
}
SIM_ESTOP = ROOT / 'core_ws' / 'src' / 'golem_bringup' / 'golem_bringup' / 'sim_estop.py'
SERIAL_INTERFACE = ROOT / 'core_ws' / 'src' / 'estop' / 'estop' / 'serial_interface.py'
# s, how long a test waits for lines or a state change before it fails.
WAIT_S = 3.0


def load(path, name):
    """Import the module at path under name, without its package."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def free_port():
    """Return a TCP port on 127.0.0.1 that was free a moment ago."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(('127.0.0.1', 0))
        return probe.getsockname()[1]


class Client:
    """Read the estop box's lines as estop_node's socket would."""

    def __init__(self, port):
        """Connect to the server on port."""
        self.sock = socket.create_connection(('127.0.0.1', port), timeout=WAIT_S)
        self.file = self.sock.makefile('rb')

    def line(self):
        """Return the next line without its line ending, or '' at end of stream."""
        return self.file.readline().decode().rstrip('\r\n')

    def wait_for(self, expected):
        """Read lines until one equals expected; return how many were read. Fails after WAIT_S."""
        deadline = time.monotonic() + WAIT_S
        count = 0
        while time.monotonic() < deadline:
            count += 1
            if self.line() == expected:
                return count
        raise AssertionError(f'no {expected!r} line within {WAIT_S} s')

    def close(self):
        """Close the connection."""
        self.file.close()
        self.sock.close()


class EstopServerTests:
    """The tests both sims' servers pass; a subclass names the sim."""

    sim = None

    def setUp(self):
        """Load the sim's module and start its server on a free port, quietly."""
        self.module = load(SERVERS[self.sim], f'estop_server_{self.sim}')
        # Without a terminal, even when the tests run in one: its key thread would read the
        # terminal that a test puts in sys.stdin.
        with patch.object(sys, 'stdin', io.StringIO()):
            self.server = self.module.EstopServer(free_port(), 'test')
        with contextlib.redirect_stdout(io.StringIO()):
            self.server.start()
        self.addCleanup(self.shutdown)
        self.clients = []

    def shutdown(self):
        """Close the test's clients and stop the server."""
        for client in self.clients:
            client.close()
        self.server.shutdown()

    def client(self):
        """Return a new client of the server."""
        client = Client(self.server.port)
        self.clients.append(client)
        return client

    def toggle(self):
        """Press or release the button, quietly."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.server.toggle()

    def test_a_client_gets_boot_then_the_clear_state(self):
        """A new connection reads ESTOP,BOOT first, as the box prints at power-up, then ESTOP,0."""
        client = self.client()
        self.assertEqual(client.line(), 'ESTOP,BOOT')
        self.assertEqual(client.line(), 'ESTOP,0')

    def test_lines_end_as_the_arduino_ends_them(self):
        """Each line ends in CR LF, which the serial reader's readline() splits on."""
        client = self.client()
        self.assertEqual(client.file.readline(), b'ESTOP,BOOT\r\n')
        self.assertEqual(client.file.readline(), b'ESTOP,0\r\n')

    def test_the_stream_keeps_estop_nodes_stale_timeout(self):
        """
        Lines arrive about every 1 / LINE_HZ s, none 0.1 s after the last (estop_node's line_stale_timeout_sec).

        One of three stretches of 25 lines must pass: a loaded machine can pause the test itself.
        """
        client = self.client()
        client.wait_for('ESTOP,0')
        seen = []
        for _ in range(3):
            stamps = []
            for _ in range(25):
                self.assertEqual(client.line(), 'ESTOP,0')
                stamps.append(time.monotonic())
            longest = max(b - a for a, b in zip(stamps, stamps[1:]))
            rate = (len(stamps) - 1) / (stamps[-1] - stamps[0])
            seen.append((longest, rate))
            if longest < 0.1 and abs(rate - self.module.LINE_HZ) < 0.2 * self.module.LINE_HZ:
                return
        self.fail(f'(longest gap s, lines per s) of each stretch: {seen}')

    def test_toggle_presses_and_releases_the_button(self):
        """toggle() switches the stream to ESTOP,1, and a second toggle back to ESTOP,0."""
        client = self.client()
        client.wait_for('ESTOP,0')
        self.toggle()
        self.assertLess(client.wait_for('ESTOP,1'), 25)   # lines: within half a second
        self.assertEqual(client.line(), 'ESTOP,1')        # and it stays pressed
        self.toggle()
        self.assertLess(client.wait_for('ESTOP,0'), 25)

    def test_toggle_logs_the_state(self):
        """Each toggle logs TRIGGERED or released under the server's tag."""
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.server.toggle()
            self.server.toggle()
        self.assertEqual(out.getvalue().splitlines(), ['[test] estop TRIGGERED', '[test] estop released'])

    def test_every_client_gets_the_stream(self):
        """Two connections each get BOOT and then the same state."""
        first, second = self.client(), self.client()
        self.assertEqual((first.line(), second.line()), ('ESTOP,BOOT', 'ESTOP,BOOT'))
        self.toggle()
        first.wait_for('ESTOP,1')
        second.wait_for('ESTOP,1')

    def test_a_client_that_connects_while_pressed_sees_it_pressed(self):
        """A connection made after the press gets BOOT, then ESTOP,1: a restarted estop_node reads it."""
        self.toggle()
        client = self.client()
        self.assertEqual(client.line(), 'ESTOP,BOOT')
        self.assertEqual(client.line(), 'ESTOP,1')

    def test_shutdown_ends_every_stream(self):
        """SAFETY: a stopped sim closes the connection, which estop_node reads as an unplugged box."""
        client = self.client()
        client.wait_for('ESTOP,0')
        self.server.shutdown()
        deadline = time.monotonic() + WAIT_S
        while client.line():
            self.assertLess(time.monotonic(), deadline, 'the stream did not end')
        with self.assertRaises(OSError):
            socket.create_connection(('127.0.0.1', self.server.port), timeout=0.5)

    def test_a_client_that_leaves_does_not_stop_the_others(self):
        """After one client disconnects, the server drops it and keeps streaming to the rest."""
        leaver, stayer = self.client(), self.client()
        leaver.wait_for('ESTOP,0')
        leaver.close()
        self.clients.remove(leaver)
        self.toggle()
        stayer.wait_for('ESTOP,1')
        deadline = time.monotonic() + WAIT_S
        while len(self.server._clients) != 1:
            self.assertLess(time.monotonic(), deadline, 'the closed client was never dropped')
            time.sleep(0.02)

    def test_a_second_server_on_the_port_is_refused(self):
        """Binding a port a server holds raises OSError."""
        with self.assertRaises(OSError):
            self.module.EstopServer(self.server.port, 'second')

    def test_start_estop_server_exits_naming_the_domain_when_the_port_is_taken(self):
        """start_estop_server on a domain whose port is held exits with a message naming ROS_DOMAIN_ID."""
        domain = str(self.server.port - self.module.BASE_PORT)
        with patch.dict(os.environ, {'ROS_DOMAIN_ID': domain}):
            with self.assertRaises(SystemExit) as caught:
                self.module.start_estop_server('test')
        message = str(caught.exception)
        self.assertIn(f'127.0.0.1:{self.server.port}', message)
        self.assertIn(f"ROS_DOMAIN_ID={domain!r}", message)

    def test_port_is_the_base_port_plus_the_domain(self):
        """estop_port is BASE_PORT + the ROS domain, 1 when ROS_DOMAIN_ID is unset or empty."""
        base = self.module.BASE_PORT
        self.assertEqual(self.module.estop_port('7'), base + 7)
        self.assertEqual(self.module.estop_port(' 42 '), base + 42)
        for env in ({}, {'ROS_DOMAIN_ID': ''}):
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(self.module.estop_port(), base + 1)
        with patch.dict(os.environ, {'ROS_DOMAIN_ID': '199'}):
            self.assertEqual(self.module.estop_port(), base + 199)

    def test_no_terminal_thread_without_a_terminal(self):
        """With stdin not a terminal (a container, a test) the server reads no keys from it."""
        with patch.object(sys, 'stdin', io.StringIO()):
            server = self.module.EstopServer(free_port(), 'test')
        self.addCleanup(server._listener.close)   # never started: only the port to free
        self.assertEqual([t.name for t in server._threads], ['estop_accept', 'estop_send'])

    def test_enter_on_the_terminal_toggles_the_button(self):
        """With stdin a terminal, each line typed there presses or releases the button."""
        typing, stdin = os.openpty()
        terminal = os.fdopen(stdin)
        self.addCleanup(os.close, typing)
        self.addCleanup(terminal.close)
        reading = patch.object(sys, 'stdin', terminal)
        reading.start()
        self.addCleanup(reading.stop)
        server = self.module.EstopServer(free_port(), 'test')
        # Before the terminal closes: the key thread ends within its 0.2 s poll of shutdown.
        self.addCleanup(server._threads[-1].join, WAIT_S)
        self.addCleanup(server.shutdown)
        with contextlib.redirect_stdout(io.StringIO()):
            server.start()
            client = Client(server.port)
            self.clients.append(client)
            client.wait_for('ESTOP,0')
            os.write(typing, b'\n')
            client.wait_for('ESTOP,1')
            os.write(typing, b'\n')
            client.wait_for('ESTOP,0')

    def test_start_estop_server_serves_the_domains_port(self):
        """start_estop_server returns a server that already streams on the port of ROS_DOMAIN_ID."""
        port = free_port()
        with patch.dict(os.environ, {'ROS_DOMAIN_ID': str(port - self.module.BASE_PORT)}), \
                contextlib.redirect_stdout(io.StringIO()):
            server = self.module.start_estop_server('test')
        self.addCleanup(server.shutdown)
        self.assertEqual(server.port, port)
        client = Client(port)
        self.clients.append(client)
        client.wait_for('ESTOP,0')


class RobocasaEstopServerTests(EstopServerTests, unittest.TestCase):
    """Run the tests on the RoboCasa sim's server, plus its viewer key."""

    sim = 'robocasa'

    def test_only_enter_in_the_viewer_toggles(self):
        """key_callback toggles on GLFW's ENTER and ignores every other key (SPACE is the band's)."""
        client = self.client()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):   # each toggle logs one line, before it returns
            for key in (32, 256, 65, 0):
                self.server.key_callback(key)
            self.assertEqual(out.getvalue(), '')
            self.server.key_callback(self.module.GLFW_KEY_ENTER)
        self.assertEqual(out.getvalue().splitlines(), ['[test] estop TRIGGERED'])
        client.wait_for('ESTOP,1')
        self.assertEqual(self.module.GLFW_KEY_ENTER, 257)


class IsaacEstopServerTests(EstopServerTests, unittest.TestCase):
    """Run the tests on the Isaac sim's copy of the server."""

    sim = 'isaac'


class EstopPortContractTests(unittest.TestCase):
    """The sims and the bringup must agree on where the estop box is."""

    def test_both_sims_and_the_bringup_share_one_base_port(self):
        """BASE_PORT is the same in both servers and in golem_bringup.sim_estop."""
        ports = {name: load(path, f'port_{name}').BASE_PORT for name, path in SERVERS.items()}
        ports['bringup'] = load(SIM_ESTOP, 'sim_estop').BASE_PORT
        self.assertEqual(len(set(ports.values())), 1, ports)

    def test_the_bringups_url_is_the_servers_port_on_every_domain(self):
        """sim_estop_url names the port the sim on that domain listens on, 1 when the domain is unset."""
        sim_estop = load(SIM_ESTOP, 'sim_estop')
        for name, path in SERVERS.items():
            server = load(path, f'url_{name}')
            for env in ({}, {'ROS_DOMAIN_ID': ''}, {'ROS_DOMAIN_ID': '1'}, {'ROS_DOMAIN_ID': '199'},
                        {'ROS_DOMAIN_ID': '232'}):
                with self.subTest(sim=name, env=env), patch.dict(os.environ, env, clear=True):
                    self.assertEqual(sim_estop.sim_estop_url(),
                                     f'socket://127.0.0.1:{server.estop_port()}')

    def test_no_sim_serves_the_real_robots_domain_port_by_default(self):
        """An unset domain maps to domain 1's port, never domain 0's, the real robots' bus."""
        for name, path in SERVERS.items():
            server = load(path, f'default_{name}')
            with self.subTest(sim=name), patch.dict(os.environ, {}, clear=True):
                self.assertNotEqual(server.estop_port(), server.BASE_PORT)


try:
    import serial  # noqa: F401  (pyserial: the estop package's dependency)
    HAVE_PYSERIAL = True
except ModuleNotFoundError:
    HAVE_PYSERIAL = False


@unittest.skipUnless(HAVE_PYSERIAL, 'needs pyserial (the estop package reads the box through it)')
@unittest.skipUnless(SERIAL_INTERFACE.exists(), 'needs the core_ws/src/estop submodule')
class EstopNodeReaderTests(unittest.TestCase):
    """Run estop_node's serial reader against the RoboCasa sim's server, end to end."""

    def setUp(self):
        """Start the server and the reader estop_node builds, on the sim's socket:// URL."""
        self.module = load(SERVERS['robocasa'], 'estop_server_reader')
        self.reader_module = load(SERIAL_INTERFACE, 'estop_serial_interface')
        self.server = self.module.EstopServer(free_port(), 'test')
        with contextlib.redirect_stdout(io.StringIO()):
            self.server.start()
        self.addCleanup(self.server.shutdown)
        # estop_node.py's defaults, but a shorter probe, connect grace and reconnect interval.
        self.config = self.reader_module.EstopSerialConfig(
            serial_port=f'socket://127.0.0.1:{self.server.port}', probe_timeout_sec=1.0,
            line_stale_timeout_sec=0.1, stale_connect_grace_sec=0.3, stale_reopen_timeout_sec=3.0,
            reconnect_interval_sec=0.2, state_debounce_sec=0.08)

    def reader(self):
        """Return a connected reader, closed at the end of the test."""
        reader = self.reader_module.EstopSerialInterface(self.config)
        self.addCleanup(reader.close)
        return reader

    def tick_until(self, reader, done, what):
        """Tick the reader as estop_node's timer does until done() holds; fail after WAIT_S."""
        deadline = time.monotonic() + WAIT_S
        while not done():
            self.assertLess(time.monotonic(), deadline, what)
            reader.tick()
            time.sleep(0.005)

    def toggle(self):
        """Press or release the sim's button, quietly."""
        with contextlib.redirect_stdout(io.StringIO()):
            self.server.toggle()

    def test_the_reader_finds_the_box_plugged_in_and_clear(self):
        """The reader connects, reports plugged in, and reads the button as clear."""
        reader = self.reader()
        self.assertTrue(reader.plugged_in)
        self.tick_until(reader, lambda: reader.triggered is False, 'the reader never read a clear button')
        self.assertTrue(reader.plugged_in)

    def test_a_press_in_the_sim_reaches_the_reader_and_a_release_clears_it(self):
        """ENTER in the sim becomes triggered at the reader after its debounce, and a release clears it."""
        reader = self.reader()
        self.tick_until(reader, lambda: reader.triggered is False, 'never clear')
        self.toggle()
        start = time.monotonic()
        self.tick_until(reader, lambda: reader.triggered is True, 'the press never reached the reader')
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertTrue(reader.plugged_in)
        self.toggle()
        self.tick_until(reader, lambda: reader.triggered is False, 'the release never reached the reader')

    def test_a_stopped_sim_reads_as_unplugged(self):
        """SAFETY: once the sim stops, the reader reports the box unplugged, which golem_safety latches on."""
        reader = self.reader()
        self.tick_until(reader, lambda: reader.triggered is False, 'never clear')
        self.server.shutdown()
        self.tick_until(reader, lambda: reader.plugged_in is False, 'a stopped sim still read as plugged in')

    def test_no_sim_means_unplugged_from_the_start(self):
        """With no server on the port the reader's first attempt ends unplugged, with no button state."""
        self.server.shutdown()
        reader = self.reader()
        self.assertIs(reader.plugged_in, False)
        self.assertIsNone(reader.triggered)

    def test_the_reader_reconnects_to_a_restarted_sim(self):
        """After the sim restarts on the same port, the reader's retry finds the box again."""
        port = self.server.port
        reader = self.reader()
        self.tick_until(reader, lambda: reader.triggered is False, 'never clear')
        self.server.shutdown()
        self.tick_until(reader, lambda: reader.plugged_in is False, 'never unplugged')
        self.server = self.module.EstopServer(port, 'test')
        with contextlib.redirect_stdout(io.StringIO()):
            self.server.start()
        self.addCleanup(self.server.shutdown)
        self.tick_until(reader, lambda: reader.plugged_in is True, 'the reader never reconnected')


if __name__ == '__main__':
    unittest.main()
