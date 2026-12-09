"""Small shared helpers: seeding, devices, argparse, tables and CSV/JSON output."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import polars as pl
import torch

ROOT = Path(__file__).resolve().parents[2]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def generator(seed: int, device: str | torch.device = "cpu") -> torch.Generator:
    return torch.Generator(device=device).manual_seed(int(seed))


def layer_generator(seed: int, l: int, device: str | torch.device = "cpu") -> torch.Generator:
    """Deterministic generator for layer ``l`` of run ``seed``, so layers can be regenerated on demand
    (needed by the forward/backward sweeps of the Lyapunov routine without storing all matrices)."""
    return generator(seed * 1_000_003 + l * 7919 + 17, device)


def pick_device(arg: str, dtype: torch.dtype) -> torch.device:
    """``auto``: CUDA for float32 work, CPU for float64.

    On consumer GPUs (here an RTX 2050) float64 throughput is ~1/64 of float32 and measured no faster than the
    CPU for the QR-heavy spectrum code, so float64 stays on the CPU unless asked otherwise.
    """
    if arg == "auto":
        if dtype == torch.float32 and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(arg)


def base_parser(description: str, default_out: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description,
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--seed", type=int, default=0, help="base random seed")
    p.add_argument("--out", type=str, default=str(ROOT / "results" / default_out), help="output directory")
    p.add_argument("--quick", action="store_true", help="tiny sizes for a smoke test")
    p.add_argument("--device", type=str, default="auto", help="auto | cpu | cuda")
    return p


def outdir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def table(const: dict | None = None, **columns) -> pl.DataFrame:
    """One block of a long-format table.

    ``columns`` are equal-length arrays (numpy, torch on the CPU, or lists), one value per row: a spectrum
    index, a layer, a time step. ``const`` holds the configuration that produced them (n, L, init, ...), which
    is repeated on every row and placed first. Build one block per configuration and pass the list to
    ``write_csv``, which concatenates them once.
    """
    df = pl.DataFrame({k: np.asarray(v) for k, v in columns.items()})
    return df.select(*[pl.lit(v).alias(k) for k, v in (const or {}).items()], pl.all())


def to_frame(rows: pl.DataFrame | list[pl.DataFrame] | list[dict]) -> pl.DataFrame:
    """A DataFrame from a frame, a list of frames (from ``table``), or a list of row dicts (one row per
    configuration, for summary tables). Columns missing from some parts are filled with nulls."""
    if isinstance(rows, pl.DataFrame):
        return rows
    if not rows:
        return pl.DataFrame()
    if isinstance(rows[0], pl.DataFrame):
        return pl.concat(rows, how="diagonal_relaxed")
    return pl.from_dicts(rows, infer_schema_length=None)


def write_csv(path: Path, rows: pl.DataFrame | list[pl.DataFrame] | list[dict]) -> None:
    df = to_frame(rows)
    if not df.is_empty():
        df.write_csv(path)


def write_json(path: Path, obj) -> None:
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=float)


def band(a, axis: int = 0, lo: float = 10, hi: float = 90):
    """mean, 10th and 90th percentile along ``axis`` (numpy)."""
    a = np.asarray(a)
    return a.mean(axis=axis), np.percentile(a, lo, axis=axis), np.percentile(a, hi, axis=axis)


class Timer:
    def __init__(self, label: str):
        self.label = label

    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *exc):
        print(f"[{self.label}] {time.time() - self.t:.1f}s", flush=True)
