"""Name a policy as the rest of the workspace does: by its run and its agent."""

from pathlib import PurePosixPath


def policy_key(source):
    """Return "<run>/<agent>" of an export's source block, or "" when its checkpoint names none."""
    path = PurePosixPath(str((source or {}).get("checkpoint") or ""))
    run = path.parent.parent.name
    return f"{run}/{path.stem}" if path.parent.name == "checkpoints" and run else ""
