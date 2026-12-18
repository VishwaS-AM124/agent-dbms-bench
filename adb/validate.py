"""Check that the DuckDB copies are faithful to BIRD's SQLite databases.

    python -m adb.validate [--variant plain]

Every gold query is transpiled from SQLite to DuckDB SQL (sqlglot) and run on the DuckDB copy;
its result is compared with the gold result from SQLite. Agreement measures conversion
fidelity plus how well SQLite SQL translates to DuckDB. It is an upper bound on what an agent
that writes perfect queries can score. Disagreements are written to
DATA_DIR/validation_<variant>.jsonl for inspection.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from .config import Paths, Settings
from .dataset import load_tasks
from .db import Database
from .evaluate import gold_result, score
from .llm import MockLLM


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="plain", choices=["plain"])
    ap.add_argument("--questions")
    args = ap.parse_args()
    s = Settings.from_env()
    paths = Paths(s.data_dir)
    tasks = load_tasks(Path(args.questions) if args.questions else paths.questions)
    dbs: dict[str, Database] = {}
    stats: Counter = Counter()
    per_db: dict[str, Counter] = {}
    bad = []
    for t in tasks:
        gold = gold_result(paths.sqlite(t.db_id), t.sql, paths.gold / f"{t.question_id}.json")
        if not gold["ok"]:
            stats["gold_failed"] += 1
            continue
        if t.db_id not in dbs:
            dbs[t.db_id] = Database(paths.duckdb(t.db_id, args.variant), timeout_s=60)
        sql = MockLLM.transpile(t.sql)
        res = score(dbs[t.db_id], sql, gold)
        stats["agree" if res["correct"] else "disagree"] += 1
        per_db.setdefault(t.db_id, Counter())["agree" if res["correct"] else "disagree"] += 1
        if not res["correct"]:
            bad.append({"question_id": t.question_id, "db_id": t.db_id, "outcome": res["outcome"],
                        "error": res.get("error"), "sqlite_sql": t.sql, "duckdb_sql": sql})
    for db in dbs.values():
        db.close()
    total = stats["agree"] + stats["disagree"]
    print(f"Agreement: {stats['agree']}/{total} = {100 * stats['agree'] / max(1, total):.1f}% "
          f"(gold failed on SQLite: {stats['gold_failed']})")
    for db, c in sorted(per_db.items()):
        n = c["agree"] + c["disagree"]
        print(f"  {db:28s} {c['agree']:3d}/{n:<3d} {100 * c['agree'] / n:5.1f}%")
    print("Disagreements by outcome:", dict(Counter(b["outcome"] for b in bad)))
    out = paths.root / f"validation_{args.variant}.jsonl"
    out.write_text("".join(json.dumps(b) + "\n" for b in bad), encoding="utf-8")
    print(f"Details: {out}")


if __name__ == "__main__":
    main()
