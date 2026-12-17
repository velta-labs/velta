"""Publish complete files atomically, so readers never see a partial or truncated file."""

from __future__ import annotations

import errno
import os
import secrets
import stat
from pathlib import Path


def _temporary(path: Path, mode: int = 0o666) -> tuple[int, Path]:
    # O_EXCL with mode 0o666 lets the kernel apply the process umask, as open() does.
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    while True:
        tmp = path.parent / f".{path.name}.{secrets.token_hex(8)}.tmp"
        try:
            return os.open(tmp, flags, mode), tmp
        except FileExistsError:
            continue


def _exists(path: Path) -> FileExistsError:
    return FileExistsError(errno.EEXIST, "File exists", str(path))


def publish(path: str | os.PathLike, data, *, overwrite: bool = False) -> Path:
    """Write ``data`` to a new file in ``path``'s directory, then move it into place.

    Without ``overwrite`` an existing path raises FileExistsError and is left
    untouched, even against a concurrent writer. With ``overwrite`` a regular
    file is replaced by rename, so a program mapping the old file keeps reading
    the old, complete bytes. Non-regular targets (e.g. /dev/null) are written
    in place.
    """
    path = Path(path)
    try:
        mode = path.stat().st_mode
    except FileNotFoundError:
        mode = None
    if mode is not None:
        if not overwrite:
            raise _exists(path)
        if not stat.S_ISREG(mode):
            with path.open("wb") as file:
                file.write(data)
            return path
    # When overwriting an existing regular file, start restrictive and match its mode
    # so private files are never temporarily widened.
    fd, tmp = _temporary(path, 0o600 if mode is not None else 0o666)
    try:
        if mode is not None and hasattr(os, "fchmod"):
            os.fchmod(fd, stat.S_IMODE(mode))
        with os.fdopen(fd, "wb") as file:
            fd = -1
            file.write(data)
        if overwrite:
            os.replace(tmp, path)
            return path
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise _exists(path) from None
        except OSError as exc:
            if exc.errno not in (
                errno.EPERM,
                errno.EOPNOTSUPP,
                errno.ENOSYS,
                errno.EMLINK,
            ):
                raise
            # Filesystems without hard links: exclusive create, cleaning up on failure.
            try:
                with path.open("xb") as file:
                    file.write(data)
            except BaseException:
                try:
                    path.unlink()
                except OSError:
                    pass
                raise
    finally:
        if fd >= 0:
            os.close(fd)
        try:
            tmp.unlink()
        except FileNotFoundError:
            pass
    return path
