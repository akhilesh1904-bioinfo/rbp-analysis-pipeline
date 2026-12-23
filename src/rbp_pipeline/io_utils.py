"""Transparent reading of plain or gzip-compressed text inputs.

Public reference files arrive compressed: every ENCODE peak BED is `.bed.gz` and GENCODE
annotation is `.gtf.gz`. Reading one with a plain `open()` fails with an opaque
"utf-8 codec can't decode byte 0x8b" error, so every input the user supplies is opened
through `open_text` instead.
"""
from __future__ import annotations

import gzip
import io
from pathlib import Path
from typing import IO, Union

GZIP_MAGIC = b"\x1f\x8b"


def is_gzipped(path: Union[str, Path]) -> bool:
    """True if the file starts with the gzip magic bytes.

    Decided by content, not by file name: a `.gz` file that was decompressed without being
    renamed reads correctly, and so does a compressed file saved as `.bed`.
    """
    try:
        with open(path, "rb") as f:
            return f.read(2) == GZIP_MAGIC
    except OSError:
        return False


def open_text(path: Union[str, Path], encoding: str = "utf-8", errors: str = "strict") -> IO[str]:
    """Open `path` for reading as text, decompressing transparently if it is gzipped.

    bgzip-compressed files (the samtools variant) are valid gzip and are handled too.
    """
    path = Path(path)
    if is_gzipped(path):
        return io.TextIOWrapper(gzip.open(path, "rb"), encoding=encoding, errors=errors)
    return open(path, encoding=encoding, errors=errors)
