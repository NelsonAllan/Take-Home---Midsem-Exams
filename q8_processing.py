"""Question 8: three equivalent ways to process the transaction file.

process_loops   - the csv module, one row at a time, plain dicts and lists (no pandas)
process_pandas  - one pd.read_csv, then vectorised filtering and groupby
process_chunks  - pd.read_csv in chunks, mergeable partial aggregates

All three return the same dict structure (see _result). The functions live in a module
so that they can also be run in a fresh child process to measure its memory (Windows
"spawn" start method, as in Question 7).
"""
from __future__ import annotations

import csv
import gc
import math
import threading
import tracemalloc
from dataclasses import dataclass
from datetime import datetime
from time import perf_counter
from typing import Any, Callable

import numpy as np
import pandas as pd
import psutil

# The task (identical for every approach)
Q4_START = datetime(2025, 10, 1)
Q4_END = datetime(2026, 1, 1)                # exclusive
AMOUNT_THRESHOLD = 1000.0                    # GHS, strict ">"
EXCLUDED_TYPE = "Deposit"

# Reading options for the pandas-based approaches
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
USECOLS = ["amount", "date", "type", "location"]     # the IDs are not needed for this task
DTYPES = {"amount": "float64", "type": "category", "location": "category"}

# Fixed log10 histogram for the approximate (mergeable) median: GHS 0.01 to 1,000,000
HIST_EDGES = np.linspace(-2.0, 6.0, 8001)    # 0.001 dex per bin, about 0.23% relative width

Result = dict[str, Any]


def _stats(count: int, mean: float, std: float, minimum: float, maximum: float,
           median: float | None, median_approx: float | None = None) -> dict[str, Any]:
    """One block of summary statistics (same keys for every approach)."""
    return {"count": int(count), "mean": float(mean), "std": float(std),
            "min": float(minimum), "max": float(maximum),
            "median": None if median is None else float(median),
            "median_approx": None if median_approx is None else float(median_approx)}


def _result(approach: str, n_rows: int, groups: dict[str, dict[str, list]],
            overall: dict[str, Any], by_type: dict[str, dict[str, Any]]) -> Result:
    """Assemble the common result structure.

    groups = {"type": {key: [count, total]}, "location": {key: [count, total]}} on the
    filtered set; overall / by_type = statistics blocks on the full dataset.
    """
    filtered = {
        dim: {k: {"count": int(c), "total": float(s)} for k, (c, s) in sorted(d.items())}
        for dim, d in groups.items()
    }
    return {
        "approach": approach,
        "n_rows": int(n_rows),
        "filtered": {
            "count": sum(v["count"] for v in filtered["type"].values()),
            "total": sum(v["total"] for v in filtered["type"].values()),
            "by_type": filtered["type"],
            "by_location": filtered["location"],
        },
        "stats": {"overall": overall, "by_type": dict(sorted(by_type.items()))},
    }


# ----------------------------------------------------------------------------------
# Approach 1: conventional Python loops
# ----------------------------------------------------------------------------------
def _exact_stats_list(values: list[float]) -> dict[str, Any]:
    """Exact statistics of a list of floats in pure Python (two-pass std, sorted median)."""
    n = len(values)
    mean = sum(values) / n
    m2 = 0.0
    for x in values:
        m2 += (x - mean) ** 2
    s = sorted(values)
    median = s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2
    std = math.sqrt(m2 / (n - 1)) if n > 1 else math.nan
    return _stats(n, mean, std, s[0], s[-1], median)


def process_loops(path: str, nrows: int | None = None) -> Result:
    """Approach 1: read the CSV row by row with csv.DictReader; dicts and lists only.

    Every row is fully parsed (amount to float, date to datetime), as the other
    approaches do. The amounts are kept in lists because the exact median needs them.
    """
    groups: dict[str, dict[str, list]] = {"type": {}, "location": {}}
    amounts: list[float] = []
    amounts_by_type: dict[str, list[float]] = {}
    n_rows = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if nrows is not None and n_rows >= nrows:
                break
            n_rows += 1
            amount = float(row["amount"])
            when = datetime.fromisoformat(row["date"])
            ttype = row["type"]
            amounts.append(amount)
            amounts_by_type.setdefault(ttype, []).append(amount)
            if Q4_START <= when < Q4_END and amount > AMOUNT_THRESHOLD and ttype != EXCLUDED_TYPE:
                for dim, key in (("type", ttype), ("location", row["location"])):
                    acc = groups[dim].setdefault(key, [0, 0.0])
                    acc[0] += 1
                    acc[1] += amount
    overall = _exact_stats_list(amounts)
    by_type = {t: _exact_stats_list(v) for t, v in amounts_by_type.items()}
    return _result("loops", n_rows, groups, overall, by_type)


# ----------------------------------------------------------------------------------
# Approach 2: Pandas, vectorised, whole file in memory
# ----------------------------------------------------------------------------------
def _read(path: str, nrows: int | None = None, chunksize: int | None = None):
    """pd.read_csv with the optimised options: 4 columns, category / float64 / datetime64."""
    return pd.read_csv(path, usecols=USECOLS, dtype=DTYPES, parse_dates=["date"],
                       date_format=DATE_FORMAT, nrows=nrows, chunksize=chunksize)


def _filter_mask(df: pd.DataFrame) -> pd.Series:
    """Boolean mask of the filter (Q4 2025, amount > 1000, not a Deposit)."""
    return ((df["date"] >= Q4_START) & (df["date"] < Q4_END)
            & (df["amount"] > AMOUNT_THRESHOLD) & (df["type"] != EXCLUDED_TYPE))


def _group_count_sum(df: pd.DataFrame, by: str) -> dict[str, list]:
    """{group: [count, sum of amount]} for the groups present in df."""
    g = df.groupby(by, observed=True)["amount"].agg(["count", "sum"])
    return {str(k): [int(c), float(s)] for k, c, s in zip(g.index, g["count"], g["sum"])}


def process_pandas(path: str, nrows: int | None = None) -> Result:
    """Approach 2: load the needed columns at once and use vectorised operations."""
    df = _read(path, nrows)
    f = df.loc[_filter_mask(df)]
    groups = {"type": _group_count_sum(f, "type"), "location": _group_count_sum(f, "location")}

    a = df["amount"]
    overall = _stats(a.count(), a.mean(), a.std(), a.min(), a.max(), a.median())
    g = df.groupby("type", observed=True)["amount"].agg(
        ["count", "mean", "std", "min", "max", "median"])
    by_type = {str(t): _stats(*row) for t, row in zip(g.index, g.itertuples(index=False))}
    return _result("pandas", len(df), groups, overall, by_type)


# ----------------------------------------------------------------------------------
# Approach 3: chunk-based processing with mergeable statistics
# ----------------------------------------------------------------------------------
@dataclass
class Moments:
    """Mergeable summary of a set of numbers: count, mean, M2 = sum (x - mean)^2, min, max."""
    n: int = 0
    mean: float = 0.0
    m2: float = 0.0
    min: float = math.inf
    max: float = -math.inf

    def merge(self, n: int, mean: float, m2: float, mn: float, mx: float) -> None:
        """Combine with another summary (Chan-Golub-LeVeque parallel Welford update)."""
        if n == 0:
            return
        total = self.n + n
        delta = mean - self.mean
        self.mean += delta * n / total
        self.m2 += m2 + delta * delta * self.n * n / total
        self.n = total
        self.min = min(self.min, mn)
        self.max = max(self.max, mx)

    def std(self) -> float:
        """Sample standard deviation (n - 1)."""
        return math.sqrt(self.m2 / (self.n - 1)) if self.n > 1 else math.nan


def median_from_histogram(counts: np.ndarray, edges: np.ndarray = HIST_EDGES) -> float:
    """Approximate median from a histogram of log10(amount), interpolating within the bin."""
    cum = np.cumsum(counts)
    half = cum[-1] / 2
    i = int(np.searchsorted(cum, half))            # first bin where cum >= n/2
    before = cum[i - 1] if i > 0 else 0
    frac = (half - before) / counts[i]
    return float(10 ** (edges[i] + frac * (edges[i + 1] - edges[i])))


def _log_hist(values: np.ndarray) -> np.ndarray:
    """Counts of log10(values) in the fixed bins (values must lie in [0.01, 1e6])."""
    return np.histogram(np.log10(values), bins=HIST_EDGES)[0]


def process_chunks(path: str, nrows: int | None = None, chunksize: int = 100_000) -> Result:
    """Approach 3: read `chunksize` rows at a time; keep only mergeable partial results.

    Memory held between chunks: per-group [count, total], one Moments per type plus one
    overall, and the fixed histograms (8,000 integers each) for the approximate median.
    """
    groups: dict[str, dict[str, list]] = {"type": {}, "location": {}}
    overall = Moments()
    by_type: dict[str, Moments] = {}
    hist_all = np.zeros(len(HIST_EDGES) - 1, dtype=np.int64)
    hist_type: dict[str, np.ndarray] = {}
    n_rows = 0

    for chunk in _read(path, nrows, chunksize):
        n_rows += len(chunk)
        f = chunk.loc[_filter_mask(chunk)]
        for dim in groups:                                   # filtered aggregates
            for key, (c, s) in _group_count_sum(f, dim).items():
                acc = groups[dim].setdefault(key, [0, 0.0])
                acc[0] += c
                acc[1] += s

        a = chunk["amount"].to_numpy()                       # full-data statistics
        mu = a.mean()
        overall.merge(len(a), mu, float(((a - mu) ** 2).sum()), a.min(), a.max())
        hist_all += _log_hist(a)
        for t, idx in chunk.groupby("type", observed=True).indices.items():
            x = a[idx]
            mu = x.mean()
            by_type.setdefault(str(t), Moments()).merge(
                len(x), mu, float(((x - mu) ** 2).sum()), x.min(), x.max())
            hist_type.setdefault(str(t), np.zeros_like(hist_all))
            hist_type[str(t)] += _log_hist(x)

    def block(m: Moments, h: np.ndarray) -> dict[str, Any]:
        assert h.sum() == m.n, "amount outside the histogram range"
        return _stats(m.n, m.mean, m.std(), m.min, m.max, None, median_from_histogram(h))

    return _result("chunks", n_rows, groups, block(overall, hist_all),
                   {t: block(m, hist_type[t]) for t, m in by_type.items()})


APPROACHES: dict[str, Callable[..., Result]] = {
    "loops": process_loops, "pandas": process_pandas, "chunks": process_chunks}


# ----------------------------------------------------------------------------------
# Peak memory, each measured in a fresh child process
# ----------------------------------------------------------------------------------
def run_with_tracemalloc(approach: str, path: str, nrows: int | None = None,
                         chunksize: int | None = None) -> dict[str, float]:
    """Run one approach under tracemalloc and report its peak traced allocation (MB).

    tracemalloc sees memory allocated through Python's allocators (Python objects and
    NumPy array buffers) but not memory that C code obtains directly with malloc (for
    example, the buffers of pandas' CSV parser). Tracing also slows the code down, so
    this run is never used for timing.
    """
    fn = APPROACHES[approach]
    kwargs = {"chunksize": chunksize} if chunksize else {}
    fn(path, nrows=1_000, **kwargs)                          # warm-up (lazy imports)
    gc.collect()
    tracemalloc.start()
    try:
        fn(path, nrows=nrows, **kwargs)
        return {"tracemalloc_mb": tracemalloc.get_traced_memory()[1] / 2**20}
    finally:
        tracemalloc.stop()


def run_with_rss_sampling(approach: str, path: str, nrows: int | None = None,
                          chunksize: int | None = None, interval: float = 0.002) -> dict[str, float]:
    """Run one approach and report its peak RSS above the process's baseline.

    Intended to run in a fresh child process. A warm-up call on 1,000 rows loads the
    lazily imported parts of pandas first, so the baseline already includes the
    libraries. A daemon thread then samples psutil's RSS every `interval` seconds.
    On Windows psutil also gives the OS-recorded peak working set (peak_wset), which
    cannot miss a short spike; it is reported as a check on the sampled value.
    """
    fn = APPROACHES[approach]
    kwargs = {"chunksize": chunksize} if chunksize else {}
    fn(path, nrows=1_000, **kwargs)                          # warm-up (lazy imports)
    gc.collect()
    proc = psutil.Process()
    baseline = proc.memory_info().rss
    peak = baseline
    stop = threading.Event()

    def sampler() -> None:
        nonlocal peak
        while not stop.is_set():
            peak = max(peak, proc.memory_info().rss)
            stop.wait(interval)

    thread = threading.Thread(target=sampler, daemon=True)
    thread.start()
    t0 = perf_counter()
    result = fn(path, nrows=nrows, **kwargs)
    elapsed = perf_counter() - t0
    stop.set()
    thread.join()
    info = proc.memory_info()
    peak = max(peak, info.rss)
    out = {"rows": result["n_rows"], "time_s": elapsed, "rss_peak_mb": (peak - baseline) / 2**20}
    if hasattr(info, "peak_wset"):                           # Windows only
        out["os_peak_mb"] = max(info.peak_wset - baseline, 0) / 2**20
    return out
