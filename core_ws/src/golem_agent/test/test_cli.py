"""Test scripts/golem_cli.sh with stand-ins for the terminal agents."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import re
import subprocess
import threading

from golem_agent.toolnames import MOTION_TOOLS, READ_TOOLS
import pytest

SCRIPT = Path(__file__).resolve().parents[1] / 'scripts' / 'golem_cli.sh'


@pytest.fixture
def cli(tmp_path):
    """Yield a function that runs the script against a node on `domain`."""
    domain = ['95']

    class Node(BaseHTTPRequestHandler):
        """Answer /robot."""

        def do_GET(self):  # noqa: N802
            """Send the domain."""
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"domain":' + domain[0].encode() + b'}')

        def log_message(self, *_):
            """Stay quiet."""

    server = HTTPServer(('127.0.0.1', 0), Node)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    programs = tmp_path / 'bin'
    programs.mkdir()
    for name in ('claude', 'agy', 'codex'):
        program = programs / name
        program.write_text('#!/bin/bash\n[ "${@: -1}" != list ] || { echo "$MCP_LIST"; exit; }\n'
                           'printf "%s\\n" "$@"\n')
        program.chmod(0o755)

    def run(*args, on='95', listed='golem http://x - enabled', port=server.server_port):
        """Return the finished script."""
        domain[0] = on
        return subprocess.run(
            ['bash', str(SCRIPT), *args], capture_output=True, text=True, timeout=20.0,
            env={'PATH': f'{programs}:{os.environ["PATH"]}', 'HOME': str(tmp_path),
                 'GOLEM_MCP_PORT': str(port), 'MCP_LIST': listed})

    yield run
    server.shutdown()
    server.server_close()


def test_names_the_nodes_tools():
    """The script's two lists are toolnames.py's."""
    text = SCRIPT.read_text()
    for name, tools in (('READ', READ_TOOLS), ('MOTION', MOTION_TOOLS)):
        assert re.search(rf"^{name}='(.*)'$", text, re.M).group(1).split() == list(tools)


def test_claude_has_only_the_robot(cli):
    """Claude starts without built-in tools, and only --yes allows a motion beforehand."""
    asking, sure = cli('claude', '-p', 'hi'), cli('claude', '--yes', '-p', 'hi')
    for run in (asking, sure):
        args = run.stdout.split('\n')
        assert args[args.index('--tools') + 1] == '' and '--strict-mcp-config' in args
        assert args[-3:-1] == ['-p', 'hi']
    assert 'mcp__golem__look' in asking.stdout and 'mcp__golem__step' not in asking.stdout
    assert 'mcp__golem__step' in sure.stdout


def test_agy_has_only_the_robot(cli, tmp_path):
    """Antigravity denies commands, files and the web, asks for motions, knows arguments."""
    for args, asked in ((('agy',), len(MOTION_TOOLS)), (('agy', '--yes'), 0)):
        out = cli(*args).stdout.split('\n')
        rules = json.loads(out[out.index('--settings') + 1])['permissions']
        assert {'command(*)', 'write_file(*)', 'read_file(*)'} <= set(rules['deny'])
        assert len(rules['ask']) == asked and rules['allow'] == ['mcp(golem/*)']
    work = tmp_path / '.local/state/golem_agent/.agents'
    tools = json.loads((work / 'mcp_config.json').read_text())['mcpServers']['golem']['tools']
    assert tools == {name: {'eager': True} for name in READ_TOOLS + MOTION_TOOLS}
    assert 'excludeDefaultComponents: true' in (work / 'agents/golem.md').read_text()


def test_codex_has_no_shell_and_heeds_its_organization(cli):
    """Codex starts without its shell; one whose organization blocks the server is not started."""
    args = cli('codex').stdout.split('\n')
    assert args[args.index('shell_tool') - 1] == '--disable' and 'read-only' in args
    for listed, word in (('golem http://x - disabled: requirements (managed)  No', 'managed'),
                         ('none', 'organization')):
        blocked = cli('codex', listed=listed)
        assert blocked.returncode == 1 and word in blocked.stderr
        assert blocked.stdout == ''


def test_real_robot_needs_a_person(cli):
    """On domain 0 --yes is refused; a chat and --unattended warn; no node, no agent."""
    refused = cli('claude', '--yes', on='0')
    assert refused.returncode == 1 and refused.stdout == ''
    assert 'REAL ROBOT' in cli('claude', on='0').stderr
    unattended = cli('claude', '--unattended', on='0')
    assert 'REAL ROBOT' in unattended.stderr and 'mcp__golem__step' in unattended.stdout
    assert cli('claude', port=1).returncode == 1
    assert cli('gpt').returncode == 2
