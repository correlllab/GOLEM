"""Keep a node's log lines from stopping it when nobody reads its terminal."""

import os
import stat


def never_block_on_stderr(fd: int = 2) -> bool:
    """
    Let writes to stderr drop what a full terminal or pipe cannot take, instead of waiting.

    SAFETY: ros2 launch stops reading its nodes while its own terminal is paused (Ctrl-S). The
    node's terminal fills up within minutes, and the next log line would then wait inside the
    control loop, with the motors held at the last targets. Call it before rclpy.init().

    fd: the descriptor to change. The file behind it is opened anew, so that the setting stays in
    this process: a shell or another node that shares the terminal keeps waiting writes. A file
    or a socket stays as it is. Returns whether fd no longer waits.
    """
    try:
        mode = os.fstat(fd).st_mode
        if not (stat.S_ISCHR(mode) or stat.S_ISFIFO(mode)):
            return False
        try:
            own = os.open(f'/proc/self/fd/{fd}', os.O_WRONLY | os.O_NONBLOCK | os.O_NOCTTY)
        except OSError:  # not allowed to open it: the setting is then shared
            os.set_blocking(fd, False)
        else:
            os.dup2(own, fd, inheritable=True)
            os.close(own)
    except OSError:  # no stderr at all
        return False
    return True
