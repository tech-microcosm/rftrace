"""Canonical SHA-256 checksums of NumPy arrays (GB-1 provenance).

The digest of an array covers its dtype, shape, and values, independent of memory layout and
host byte order:

    header = "rftrace-array-v1;dtype=<canonical dtype str>;shape=<d0,d1,...>;"
    digest = SHA-256(header (ASCII) || little-endian C-order element bytes)

The canonical dtype string is the little-endian NumPy type string (e.g. ``<f8``, ``<i4``,
``|b1``), so a big-endian array with the same values hashes identically. Object, structured,
and other non-numeric dtypes are rejected because their bytes are not a stable encoding.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping

import numpy as np

_FORMAT = "rftrace-array-v1"


def _canonical(a: np.ndarray) -> tuple[bytes, bytes]:
    a = np.asarray(a)
    if a.dtype.kind not in "biufc":
        raise TypeError(f"unsupported dtype for checksum: {a.dtype}")
    le = a.dtype.newbyteorder("<")  # no-op for single-byte types ("|")
    data = np.ascontiguousarray(a, dtype=le).tobytes(order="C")
    shape = ",".join(str(n) for n in a.shape)
    header = f"{_FORMAT};dtype={le.str};shape={shape};".encode("ascii")
    return header, data


def array_sha256(a: np.ndarray) -> str:
    """Hex SHA-256 of one array in the canonical encoding described in the module docstring."""
    header, data = _canonical(a)
    h = hashlib.sha256(header)
    h.update(data)
    return h.hexdigest()


def arrays_sha256(arrays: Mapping[str, np.ndarray]) -> str:
    """Hex SHA-256 over named arrays: hashes ``name=<array digest>;`` in sorted name order."""
    h = hashlib.sha256(f"{_FORMAT}-set;".encode("ascii"))
    for name in sorted(arrays):
        h.update(f"{name}={array_sha256(arrays[name])};".encode())
    return h.hexdigest()
