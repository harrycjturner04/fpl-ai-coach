"""Chip scan: solve the no-chip plan and every available (chip, gameweek) window, rank by gain."""

from __future__ import annotations

import math
import os
import pickle
import time
from collections.abc import Collection
from concurrent.futures import ProcessPoolExecutor, wait
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from optimisation.model import InfeasibleError, Plan, SolveTimeout
from optimisation.planning import PlanContext, plan

COLUMNS = ["chip", "gameweek", "objective", "gain_vs_none", "week1_same_as_none", "exact", "note"]
TIME_LIMIT = 300.0  # seconds per window; normal is under 100 s (4 Dec 2026: one window ran an hour)
GRACE = 60.0        # extra wall time before a worker that ignores the solver's limit is killed
TIMEOUT_NOTE = "timed out"


def _label(chips) -> str:
    return " ".join(f"{c} GW{g}" for g, c in chips.items()) if chips else "no chip"


def _dump(dump_dir: Path | None, job) -> str:
    """Save a window's solver inputs so a timeout can be reproduced; returns where, or ''."""
    if dump_dir is None:
        return ""
    ctx, table, chips, banned, forced, gap, _, _ = job
    path = Path(dump_dir) / f"chip_timeout_{_label(chips).replace(' ', '_')}_{datetime.now(timezone.utc):%Y%m%d-%H%M%S}.pkl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fh:
        pickle.dump({"ctx": ctx, "table": table, "chips": chips, "banned": banned, "forced": forced, "gap": gap}, fh)
    return f"; inputs saved to {path}"


def _solve(job) -> tuple[Plan | None, str]:
    ctx, table, chips, banned, forced, gap, limit, dump_dir = job
    label, t = _label(chips), time.perf_counter()
    print(f"chip scan: {label} started", flush=True)
    try:
        p = plan(ctx, table, chips=chips, banned=banned, forced=forced, gap=gap, time_limit=limit)
        print(f"chip scan: {label} solved in {time.perf_counter() - t:.1f} s", flush=True)
        return p, ""
    except SolveTimeout as e:
        note = f"{TIMEOUT_NOTE}: {e}{_dump(dump_dir, job)}"
    except (RuntimeError, ValueError) as e:  # RuntimeError covers InfeasibleError and an illegal plan
        note = f"{type(e).__name__}: {e}"
    print(f"chip scan: {label} FAILED after {time.perf_counter() - t:.1f} s ({note})", flush=True)
    return None, note


def _week1_key(p: Plan):
    w = p.weeks[0]
    return sorted(w.squad), w.captain, sorted(w.transfers_in), sorted(w.transfers_out)


def chip_scan(ctx: PlanContext, table: pd.DataFrame, windows: list[tuple[str, int]],
              banned: Collection[int] = (), forced: Collection[int] = (), gap: float = 0.0,
              workers: int | None = None, none_plan: Plan | None = None,
              plans: dict | None = None, time_limit: float | None = TIME_LIMIT,
              dump_dir: Path | None = None) -> pd.DataFrame:
    """One row per window, sorted by gain over the no-chip plan (failed windows last, with a note).
    `none_plan` reuses an already solved no-chip plan; it must come from the same ctx, table,
    banned, forced and gap, or the gains (and `exact`) are wrong. gap 0 is exact.
    `plans`, when given, is filled with (chip, gameweek) -> solved Plan.
    A window that hits `time_limit` fails with a "timed out" note and its inputs go to `dump_dir`;
    a worker still running `GRACE` s after its wave should have ended is killed."""
    jobs = [(ctx, table, {gw: chip}, banned, forced, gap, time_limit, dump_dir) for chip, gw in windows]
    if none_plan is None:
        jobs.insert(0, (ctx, table, None, banned, forced, gap, time_limit, dump_dir))
    workers = workers or min(16, os.cpu_count() or 1)
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(_solve, j) for j in jobs]
            wall = None if time_limit is None else math.ceil(len(jobs) / workers) * time_limit + GRACE
            done, stuck = wait(futures, timeout=wall)
            if stuck:
                ex.kill_workers()
            results = []
            for f, j in zip(futures, jobs):
                if f in done and f.exception() is None:
                    results.append(f.result())
                elif f in done:  # e.g. a worker crashed (BrokenProcessPool)
                    results.append((None, f"{type(f.exception()).__name__}: {f.exception()}"))
                else:
                    note = f"{TIMEOUT_NOTE}: worker killed after {wall:g} s, solver ignored its limit{_dump(dump_dir, j)}"
                    print(f"chip scan: {_label(j[2])} FAILED ({note})", flush=True)
                    results.append((None, note))
    else:
        results = [_solve(j) for j in jobs]
    if none_plan is None:
        none_plan, note = results.pop(0)
        if none_plan is None:
            raise InfeasibleError(f"no-chip plan failed: {note}")
    rows = []
    for (chip, gw), (p, note) in zip(windows, results):
        if plans is not None and p is not None:
            plans[(chip, int(gw))] = p
        rows.append({
            "chip": chip, "gameweek": int(gw),
            "objective": float(p.objective) if p else float("nan"),
            "gain_vs_none": float(p.objective - none_plan.objective) if p else float("nan"),
            "week1_same_as_none": bool(p and _week1_key(p) == _week1_key(none_plan)),
            "exact": gap == 0, "note": note})
    return (pd.DataFrame(rows, columns=COLUMNS)
            .sort_values("gain_vs_none", ascending=False, na_position="last", kind="stable")
            .reset_index(drop=True))
