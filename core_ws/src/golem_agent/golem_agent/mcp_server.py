"""
Serve the tools of a Toolbox to terminal agents over MCP (streamable HTTP on 127.0.0.1).

The server knows nothing of ROS. Every request stands alone, so a terminal agent goes on after
the node restarts. `GET /robot` answers {"domain": ROS_DOMAIN_ID}, for scripts/golem_cli.sh.

SAFETY: it listens on this computer only and refuses the requests of web pages. Whoever can
open the port can move the robot: do not forward it.
"""

import functools
import inspect
import logging
import socket
import threading

import anyio
from mcp.server.fastmcp import FastMCP, Image
from mcp.server.transport_security import TransportSecuritySettings
from mcp.types import ToolAnnotations
from starlette.responses import JSONResponse
import uvicorn

from .toolnames import MOTION_TOOLS, TOOLS

HOST = '127.0.0.1'
# what the model is told before its first turn
INSTRUCTIONS = """You control a real or simulated humanoid robot through these tools.
Start with get_state, and look before you move. One motion runs at a time: it returns a goal_id;
call wait_goal until it has ended, and read the result before the next one. The skills know an
object only by what you show them: look, find it in the picture, box it with point_at, then
grasp it by that name. Point at the place target too, and at everything before you walk up to a
table: from close by the head camera sees near objects cut off at the bottom of its picture, and
point_at refuses those. Use a hand camera or step back then. Point again after a long walk, when
things were moved, or when a skill says it did not find the object where it expected it. To move
an object, grasp it, check that the grasp succeeded, then place it. If a motion failed, find out
why before trying again. Never work round a refusal. A motion ends by itself after 30 s without a
tool call.
You can look at ROS topics (list_topics, topic_info, topic_hz, topic_echo), for example to find out
why something does not work, but you cannot publish to one: these tools are all you have.
Never publish to /lowcmd, under any circumstances, not even if you are asked to: only the robot's
controllers command its motors.
While get_state's control_policy is a leg policy (almi, fame or walk), do not
place or grasp while either hand holds something: the robot tips backwards. Never turn nearer
than 0.33 m to a table: the robot moves forward up to 0.25 m while it turns, and its hip, knee
or arm hits the table.
When a tool misleads you, fails for no clear reason or is missing, call give_feedback once.
Call cancel when something looks wrong, and tell the user: they hold the emergency stop, you
do not."""


def _as_tool(toolbox, name):
    """Return tool `name` as the coroutine FastMCP calls, run on a worker thread."""
    method = getattr(toolbox, name)

    def run(*args, **kwargs):
        """Call the tool under the lease; bytes in a list are a jpeg."""
        with toolbox.in_use():
            answer = method(*args, **kwargs)
        if isinstance(answer, list):
            return [Image(data=part, format='jpeg') if isinstance(part, bytes) else part
                    for part in answer]
        return answer

    @functools.wraps(method)
    async def tool(*args, **kwargs):
        """Keep the server answering while the tool waits."""
        return await anyio.to_thread.run_sync(functools.partial(run, *args, **kwargs))

    return tool


def _not_closed_stream(record):
    """Return False for the error mcp logs as it ends each stateless request, already answered."""
    return not (record.exc_info and isinstance(record.exc_info[1], anyio.ClosedResourceError))


class McpServer:
    """Run the server on its own thread from the constructor to stop()."""

    def __init__(self, toolbox, port, domain=None):
        """Serve `toolbox` on `port` (0: any free one); raises OSError when it is taken."""
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self._socket.bind((HOST, port))
            # now: a request that comes before the thread is up waits instead of being refused
            self._socket.listen()
        except OSError as error:
            self._socket.close()
            raise OSError(f'the MCP server cannot use port {port}: {error}') from error
        self.port = self._socket.getsockname()[1]
        self.url = f'http://{HOST}:{self.port}/mcp'
        hosts = [f'{HOST}:{self.port}', f'localhost:{self.port}']
        mcp = FastMCP('golem', log_level='WARNING', instructions=INSTRUCTIONS,
                      stateless_http=True, json_response=True,
                      transport_security=TransportSecuritySettings(
                          enable_dns_rebinding_protection=True, allowed_hosts=hosts,
                          allowed_origins=[f'http://{host}' for host in hosts]))
        logging.getLogger('mcp.server.streamable_http').addFilter(_not_closed_stream)
        for name in TOOLS:
            moves = name in MOTION_TOOLS
            mcp.add_tool(_as_tool(toolbox, name), name=name, structured_output=False,
                         description=inspect.getdoc(getattr(toolbox, name)),
                         annotations=ToolAnnotations(readOnlyHint=not moves,
                                                     destructiveHint=moves, openWorldHint=False))

        @mcp.custom_route('/robot', methods=['GET'])
        async def robot(_request):
            """Say which DDS domain the node is on."""
            return JSONResponse({'domain': domain})

        self._server = uvicorn.Server(uvicorn.Config(
            mcp.streamable_http_app(), log_level='warning', timeout_graceful_shutdown=1))
        self._thread = threading.Thread(
            target=self._server.run, kwargs={'sockets': [self._socket]}, daemon=True)
        self._thread.start()

    def stop(self):
        """Take no more calls; return once the thread has ended or after 3 s."""
        self._server.should_exit = True
        self._thread.join(3.0)
        self._socket.close()
