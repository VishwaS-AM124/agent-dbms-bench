"""Scoring: execution accuracy (BIRD's EX metric).

The gold query runs on the original SQLite database; the agent's query runs on the DuckDB
copy. A prediction is correct when both return the same *set* of rows, as in BIRD's
official evaluation. Values are normalised so engine differences don't count as errors:
numbers compare at 4 decimals (3 == 3.0), dates/timestamps as ISO text, and numeric-looking
strings as numbers.
"""
from __future__ import annotations

import datetime as dt
import decimal
import json
import re
import sqlite3
import time
from pathlib import Path

from .db import Database

NUM_RE = re.compile(r"^-?\d+(\.\d+)?([eE][-+]?\d+)?$")


def norm_value(v):
    if v is None:
        return None
    if isinstance(v, bool):
        return float(v)
    if isinstance(v, (int, float, decimal.Decimal)):
        f = float(v)
        return round(f, 4) if f == f else "NaN"
    if isinstance(v, (dt.datetime, dt.date, dt.time)):
        return str(v)
    if isinstance(v, bytes):
        return v.hex()
    s = str(v)
    if NUM_RE.match(s.strip()):
        return round(float(s), 4)
    return s


def norm_rows(rows) -> set[tuple]:
    return {tuple(norm_value(v) for v in r) for r in rows}


def gold_result(sqlite_path: Path, sql: str, cache: Path | None = None, timeout_s: float = 120) -> dict:
    """Run a gold query on SQLite (cached). Returns {"ok", "rows" | "error"}."""
    if cache is not None and cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    con = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", errors="replace")
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10_000)
    try:
        rows = con.execute(sql).fetchall()
        res = {"ok": True, "rows": [[norm_value(v) for v in r] for r in rows]}
    except sqlite3.Error as e:
        res = {"ok": False, "error": str(e)}
    finally:
        con.close()
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(res), encoding="utf-8")
    return res


def score(db: Database, predicted_sql: str | None, gold: dict, timeout_s: float = 60) -> dict:
    """Execute the prediction and compare with the gold result. Returns correctness and an outcome label."""
    if not predicted_sql:
        return {"correct": False, "outcome": "no_answer"}
    out = db.run(predicted_sql, timeout_s=timeout_s, fetch_cap=200_000)
    if not out.ok:
        label = "final_sql_timeout" if out.timed_out else f"final_sql_error:{out.error_type}"
        return {"correct": False, "outcome": label, "error": out.error}
    pred = norm_rows(out.rows)
    g = {tuple(r) for r in gold["rows"]}
    if pred == g:
        return {"correct": True, "outcome": "correct", "pred_rows": out.row_count}
    if not pred and g:
        outcome = "empty_result"
    elif gold["rows"] and out.columns and len(out.columns) != len(gold["rows"][0]):
        outcome = "wrong_columns"
    else:
        outcome = "wrong_rows"
    return {"correct": False, "outcome": outcome, "pred_rows": out.row_count, "gold_rows": len(gold["rows"])}
