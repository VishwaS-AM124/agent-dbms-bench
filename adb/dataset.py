"""BIRD Mini-Dev tasks."""
from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Task:
    question_id: int
    db_id: str
    question: str
    evidence: str
    sql: str
    difficulty: str


def load_tasks(path: Path) -> list[Task]:
    tasks = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                tasks.append(Task(r["question_id"], r["db_id"], r["question"], r.get("evidence", "") or "",
                                  r["SQL"], r.get("difficulty", "")))
    return tasks


def sample_tasks(tasks: list[Task], n: int | None, seed: int = 0, dbs: list[str] | None = None,
                 difficulty: str | None = None) -> list[Task]:
    """Stratified by database so every database keeps its share; deterministic for a given seed."""
    pool = [t for t in tasks if (not dbs or t.db_id in dbs) and (not difficulty or t.difficulty == difficulty)]
    if n is None or n >= len(pool):
        return sorted(pool, key=lambda t: t.question_id)
    rng = random.Random(seed)
    by_db: dict[str, list[Task]] = defaultdict(list)
    for t in pool:
        by_db[t.db_id].append(t)
    quota = {db: max(1, round(n * len(ts) / len(pool))) for db, ts in by_db.items()}
    while sum(quota.values()) > n:  # trim rounding overshoot from the largest strata
        quota[max(quota, key=lambda d: quota[d])] -= 1
    picked = []
    for db in sorted(by_db):
        ts = sorted(by_db[db], key=lambda t: t.question_id)
        picked += rng.sample(ts, min(quota[db], len(ts)))
    return sorted(picked, key=lambda t: t.question_id)
