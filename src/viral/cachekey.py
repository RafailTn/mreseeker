#!/usr/bin/env python3
"""Content fingerprints for this folder's cached arrays.

Every cached array here is tied to its table by **row position alone**. A prediction is
a bare float vector, a stratum sidecar a bare column block; neither records which rows
it was computed from. So a cache outlives a rebuild that reorders or replaces those
rows, and is then read against the new table -- silently, with plausible numbers.

Row count is not a test for this. Rebuilding the microT, host and viral sets from a
corrected input left 20 of 24 cached prediction arrays at exactly their previous length
while changing their row order; the length check in ``eval_viral.cmd_predict`` passed
all 20, and ``froc_scan.cmd_predict`` checked only that the file existed.

Each cached artefact ``X`` therefore gets a sidecar ``X.sha256`` holding the fingerprint
of the input it was computed from, and a reader that finds a missing or mismatched
fingerprint refuses the artefact rather than using it. The fingerprint covers content
and order and nothing else, so re-labelling a row does not invalidate a score computed
from that row's sequence.

Three states a reader has to tell apart:

* ``fresh``   -- sidecar present and equal: usable.
* ``stale``   -- sidecar present and different: the input changed under the cache.
                 Recompute.
* ``unkeyed`` -- no sidecar: written before this module existed, or by hand. Also not
                 usable, but recoverable *without* recomputing if the inputs can be
                 shown unchanged -- which is what the ``adopt`` subcommands of
                 ``eval_viral.py`` and ``froc_scan.py`` are for. Adoption is an explicit
                 step and never a fallback, because it asserts something this code
                 cannot check.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

# Bumped only if a key's *definition* changes, which invalidates every sidecar on disk.
TAG = "viral-cache-v1"


def _new(kind: str) -> "hashlib._Hash":
    h = hashlib.sha256()
    h.update(f"{TAG}\0{kind}\0".encode())
    return h


def rows_key(df, cols: tuple[str, ...] = ("gene", "noncodingRNA"),
             kind: str = "rows") -> str:
    """Fingerprint of a table's predictor *input*, in row order.

    Only the columns a predictor actually reads are hashed. ``label`` deliberately is
    not: a score is a function of the sequence pair, so a set whose labels were fixed up
    does not need hours of re-prediction to become usable again.
    """
    h = _new(kind)
    h.update(f"{len(df)}\0{','.join(cols)}\0".encode())
    for c in cols:
        for v in df[c].astype(str):
            h.update(v.encode())
            h.update(b"\0")
    return h.hexdigest()


def parts_key(parts, kind: str) -> str:
    """Fingerprint of an ordered sequence of byte strings or scalars.

    Each part is length-prefixed, so ("ab", "c") and ("a", "bc") do not collide.
    """
    h = _new(kind)
    for p in parts:
        b = p if isinstance(p, (bytes, bytearray)) else str(p).encode()
        h.update(f"{len(b)}\0".encode())
        h.update(b)
    return h.hexdigest()


def keyfile(path: Path) -> Path:
    """Sidecar path. Appended, not substituted: ``scores_X.npy.sha256``, so the sidecar
    cannot collide with another artefact that differs only in extension."""
    return Path(str(path) + ".sha256")


def write(path: Path, key: str) -> None:
    keyfile(path).write_text(key + "\n")


def read(path: Path) -> str | None:
    kf = keyfile(path)
    if not kf.exists():
        return None
    txt = kf.read_text().split()
    return txt[0] if txt else None


def state(path: Path, key: str) -> str:
    """One of ``absent``, ``unkeyed``, ``stale``, ``fresh``."""
    if not Path(path).exists():
        return "absent"
    got = read(path)
    if got is None:
        return "unkeyed"
    return "fresh" if got == key else "stale"


def drop(path: Path) -> None:
    """Remove an artefact's sidecar, so nothing claims a fingerprint it no longer has."""
    keyfile(path).unlink(missing_ok=True)
