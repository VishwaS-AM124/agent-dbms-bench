"""Read-only DuckDB access with a per-query timeout.

Agents send arbitrary SQL, so the connection is opened read-only, without file-system
access, and with its configuration locked (the agent cannot `SET` its way out).
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import duckdb


@dataclass
class QueryOutcome:
    ok: bool
    columns: list[str] = field(default_factory=list)
    types: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)  # at most `fetch_cap` rows
    truncated: bool = False  # True if the result had more than `fetch_cap` rows
    error_type: str | None = None  # e.g. BinderException
    error: str | None = None
    timed_out: bool = False
    elapsed_s: float = 0.0

    @property
    def row_count(self) -> int:
        return len(self.rows)


class Database:
    def __init__(self, path: str | Path, timeout_s: float = 20.0, threads: int = 2):
        self.path = str(path)
        self.timeout_s = timeout_s
        self.con = duckdb.connect(self.path, read_only=True, config={
            "enable_external_access": False,
            "threads": threads,
            "memory_limit": "2GB",
        })
        try:
            self.con.execute("SET lock_configuration = true")
        except duckdb.InvalidInputException:
            pass  # DuckDB shares one instance per file within a process; it is already locked
        self._lock = threading.Lock()

    def close(self) -> None:
        self.con.close()

    def run(self, sql: str, params: list[Any] | None = None, timeout_s: float | None = None,
            fetch_cap: int = 10_000) -> QueryOutcome:
        timeout = self.timeout_s if timeout_s is None else timeout_s
        with self._lock:
            timer = threading.Timer(timeout, self.con.interrupt)
            t0 = time.perf_counter()
            timer.start()
            try:
                cur = self.con.execute(sql, params) if params else self.con.execute(sql)
                desc = cur.description
                if desc is None:
                    return QueryOutcome(ok=True, elapsed_s=time.perf_counter() - t0)
                rows = cur.fetchmany(fetch_cap + 1)
                return QueryOutcome(
                    ok=True,
                    columns=[d[0] for d in desc],
                    types=[str(d[1]) for d in desc],
                    rows=rows[:fetch_cap],
                    truncated=len(rows) > fetch_cap,
                    elapsed_s=time.perf_counter() - t0,
                )
            except duckdb.InterruptException:
                return QueryOutcome(ok=False, error_type="Timeout", timed_out=True,
                                    error=f"query exceeded the {timeout:g}s time limit and was cancelled",
                                    elapsed_s=time.perf_counter() - t0)
            except duckdb.Error as e:
                return QueryOutcome(ok=False, error_type=type(e).__name__, error=str(e).strip(),
                                    elapsed_s=time.perf_counter() - t0)
            finally:
                timer.cancel()

    def scalar(self, sql: str, params: list[Any] | None = None, timeout_s: float = 5.0) -> Any:
        out = self.run(sql, params, timeout_s=timeout_s, fetch_cap=1)
        if not out.ok or not out.rows:
            return None
        return out.rows[0][0]


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'
