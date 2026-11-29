#!/usr/bin/env python3
"""Atomically publish a completed deployment output without replacement."""

import argparse
import ctypes
import errno
import os
from pathlib import Path

AT_FDCWD = -100
RENAME_NOREPLACE = 1


def publish(source: Path, output: Path) -> None:
    """Rename source to output atomically, refusing any existing target."""
    source = Path(source)
    output = Path(output)
    parent = output.parent.resolve(strict=True)
    if source.parent.parent.resolve(strict=True) != parent:
        raise ValueError("source staging directory must be inside output parent")
    if source.name != output.name or output.name in {"", ".", ".."}:
        raise ValueError("source and output names must match")

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    directory_fd = os.open(parent, flags)
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        renameat2 = getattr(libc, "renameat2", None)
        if renameat2 is None:
            raise OSError(errno.ENOSYS, "renameat2 is required for fail-closed publication")
        renameat2.argtypes = (
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        )
        renameat2.restype = ctypes.c_int
        source_relative = f"{source.parent.name}/{source.name}".encode()
        if renameat2(
            directory_fd,
            source_relative,
            directory_fd,
            output.name.encode(),
            RENAME_NOREPLACE,
        ):
            error = ctypes.get_errno()
            if error == errno.EEXIST:
                raise FileExistsError(error, os.strerror(error), output)
            raise OSError(error, os.strerror(error), output)
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    publish(args.source, args.output)


if __name__ == "__main__":
    main()
