"""Workspace path guard: turn a client-supplied relative path into a safe absolute path."""
from pathlib import Path


class PathError(ValueError):
    pass


def safe_path(root: Path, rel: str) -> Path:
    root = root.resolve()
    if not isinstance(rel, str) or "\x00" in rel or ":" in rel:  # ':' blocks drive letters and NTFS streams
        raise PathError("invalid path")
    parts = [p for p in rel.replace("\\", "/").split("/") if p not in ("", ".")]
    if ".." in parts:
        raise PathError("'..' is not allowed")
    cur = root
    for p in parts:
        cur = cur / p
        if cur.is_symlink():
            raise PathError("symlinks are not allowed")
    full = cur.resolve()  # also catches Windows junctions pointing outside
    if full != root and root not in full.parents:
        raise PathError("path is outside the workspace")
    return full
