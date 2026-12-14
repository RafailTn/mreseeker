#!/usr/bin/env python3
"""Run a miRBench predictor across worker processes, with the row order preserved.

Why this exists. The competitors are scored one row at a time by Python: for
``TargetScanCnn_McGeary2019``, miRBench's encoder aligns each miRNA to each window with
``Bio.pairwise2`` before TensorFlow ever runs. Measured on this machine, encoding runs at
191 rows/s and inference at 219, so the pair reaches 102 rows/s while using 1.5 of 64
cores. A 54 M-row scan is then 4.4 days. Both halves are per-row independent, so sharding
them over processes measures 2 000 rows/s at 56 workers -- the same arithmetic in 7.5 h.

A GPU is the wrong lever here and this is not a substitute for one: inference is only half
the cost, and the encoder is single-core Python that no accelerator touches, so a GPU caps
the whole job at ~2x where this gives ~20x.

**The arithmetic must not change.** Every row is encoded and scored exactly as the serial
path does it; only the order of work across processes differs. Sub-chunks are reassembled
by index, never by completion order, so the returned vector is positional-aligned with
``df`` just as its caller requires. ``froc_scan.py --workers`` is checked against the
cached serial scores before use, and the fingerprints in ``cachekey.py`` would refuse the
array otherwise.

The pool is a module-level singleton: ``froc_scan`` calls the predictor once per 400 k-row
chunk, and paying ~20 s of model loading per chunk would hand back a sizeable share of
what the parallelism buys. Workers are forked, which is safe only because the parent never
imports TensorFlow on this path -- the model is built inside each child by ``_init``.
"""
from __future__ import annotations

import multiprocessing as mp

import numpy as np
import pandas as pd

# Rows per unit of work. Small enough that 56 workers all get something on a 400 k chunk
# and a straggler cannot hold the chunk open; large enough that the per-task pickling of a
# DataFrame slice stays negligible against ~2.5 s of encoding.
SUB = 250

_STATE: dict = {}
_POOL: dict = {}


def _init(name: str) -> None:
    """Build the encoder and the predictor once per worker, in the worker."""
    from miRBench.encoder import get_encoder                        # noqa: PLC0415
    from miRBench.predictor import get_predictor                    # noqa: PLC0415
    _STATE["enc"] = get_encoder(name)
    _STATE["pred"] = get_predictor(name)


def _score(arg: tuple[int, pd.DataFrame]) -> tuple[int, np.ndarray]:
    i, df = arg
    out = np.asarray(_STATE["pred"](_STATE["enc"](df))).reshape(-1)
    return i, out.astype(np.float64)


def _pool(name: str, workers: int):
    key = (name, workers)
    if key not in _POOL:
        for k in list(_POOL):                    # one model in flight at a time
            _POOL.pop(k).terminate()
        _POOL[key] = mp.get_context("fork").Pool(
            workers, initializer=_init, initargs=(name,))
    return _POOL[key]


def predict(name: str, df: pd.DataFrame, workers: int) -> np.ndarray:
    """``eval_viral.predict(name, df)`` for a miRBench predictor, over ``workers`` processes."""
    if not len(df):
        return np.empty(0, dtype=np.float64)
    parts = [(i, df.iloc[s:s + SUB].reset_index(drop=True))
             for i, s in enumerate(range(0, len(df), SUB))]
    res = dict(_pool(name, workers).map(_score, parts, chunksize=1))
    out = np.concatenate([res[i] for i in range(len(parts))])
    if len(out) != len(df):                      # a worker returning a short vector would
        raise RuntimeError(                      # silently shift every later row
            f"{name}: parallel scoring returned {len(out)} scores for {len(df)} rows")
    return out


def shutdown() -> None:
    for k in list(_POOL):
        _POOL.pop(k).terminate()
