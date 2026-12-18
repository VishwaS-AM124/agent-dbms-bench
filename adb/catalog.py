"""Schema metadata produced by `adb.convert`: tables, columns, descriptions, profiles, foreign keys."""
from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Column:
    name: str
    type: str
    description: str = ""
    value_description: str = ""
    profile: dict = field(default_factory=dict)


@dataclass
class ForeignKey:
    column: str
    ref_table: str
    ref_column: str


@dataclass
class Table:
    name: str
    row_count: int
    columns: list[Column]
    foreign_keys: list[ForeignKey] = field(default_factory=list)

    def column(self, name: str) -> Column | None:
        low = name.lower()
        return next((c for c in self.columns if c.name.lower() == low), None)


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def similarity(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    score = difflib.SequenceMatcher(None, na, nb).ratio()
    if na == nb:
        score = 1.0
    elif na in nb or nb in na:
        score = max(score, 0.8)
    return score


class Catalog:
    def __init__(self, meta: dict):
        self.db_id: str = meta["db_id"]
        self.variant: str = meta.get("variant", "plain")
        self.tables: dict[str, Table] = {}
        for tname, t in meta["tables"].items():
            self.tables[tname] = Table(
                name=tname,
                row_count=t["row_count"],
                columns=[Column(**c) for c in t["columns"]],
                foreign_keys=[ForeignKey(**fk) for fk in t.get("foreign_keys", [])],
            )

    @classmethod
    def load(cls, path: str | Path) -> "Catalog":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def table(self, name: str) -> Table | None:
        name = name.strip().strip('"').strip("`")
        if "." in name and name.split(".")[-1].lower() in {t.lower() for t in self.tables}:
            name = name.split(".")[-1]
        low = name.lower()
        return next((t for n, t in self.tables.items() if n.lower() == low), None)

    def all_columns(self) -> list[tuple[Table, Column]]:
        return [(t, c) for t in self.tables.values() for c in t.columns]

    def closest_tables(self, name: str, n: int = 3) -> list[str]:
        scored = sorted(((similarity(name, t), t) for t in self.tables), reverse=True)
        return [t for s, t in scored[:n] if s >= 0.5]

    def closest_columns(self, name: str, n: int = 5, min_score: float = 0.55) -> list[tuple[str, str, float]]:
        scored = sorted(((similarity(name, c.name), t.name, c.name) for t, c in self.all_columns()), reverse=True)
        return [(t, c, s) for s, t, c in scored[:n] if s >= min_score]

    def foreign_key_edges(self) -> list[tuple[str, str, str, str]]:
        """(table, column, ref_table, ref_column) for every declared foreign key."""
        return [(t.name, fk.column, fk.ref_table, fk.ref_column) for t in self.tables.values() for fk in t.foreign_keys]
