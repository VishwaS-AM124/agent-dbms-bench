"""Convert BIRD's SQLite databases to DuckDB and write schema metadata.

    python -m adb.convert                      # all databases, plain + opaque variants
    python -m adb.convert --dbs demo_school --variants plain

For every database this writes
  DATA_DIR/duckdb/<variant>/<db>.duckdb   the data, with column/table COMMENTs
  DATA_DIR/meta/<variant>/<db>.json       tables, columns, descriptions, profiles, foreign keys

Type inference: SQLite is dynamically typed, so each column's DuckDB type is chosen from the
storage classes actually present (integer -> BIGINT, integer+real -> DOUBLE, otherwise VARCHAR).
Text columns declared DATE/DATETIME become DATE/TIMESTAMP only when every value is a clean ISO
date, so results stay comparable with the SQLite gold answers.

Variants:
  plain   original column names
  opaque  columns renamed c1..cN; descriptions are kept (robustness test: can the agent use
          metadata when names carry no meaning?)

All metadata (descriptions, foreign keys) is also stored as DuckDB COMMENTs, so even the
SQL-only interface can reach it through `duckdb_columns()` / `duckdb_tables()`. The interfaces
therefore differ in *how* information is exposed, not in *whether* it exists.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import re
import sqlite3
from pathlib import Path

import duckdb
import pyarrow as pa

from .config import Paths, Settings
from .db import quote_ident

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
CHUNK = 50_000
TOP_VALUES = 3


def _sq_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _sql_str(s: str) -> str:
    return "'" + s.replace("'", "''") + "'"


def load_descriptions(folder: Path) -> dict[str, dict[str, dict]]:
    """BIRD ships one CSV per table: original_column_name, column_name, column_description,
    data_format, value_description. Encodings vary, so try a few."""
    out: dict[str, dict[str, dict]] = {}
    if not folder.is_dir():
        return out
    for path in sorted(folder.glob("*.csv")):
        raw = path.read_bytes()
        text = None
        for enc in ("utf-8-sig", "cp1252", "latin-1"):
            try:
                text = raw.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            continue
        reader = csv.DictReader(io.StringIO(text))
        cols: dict[str, dict] = {}
        for row in reader:
            row = {(k or "").strip().lower(): (v or "").strip() for k, v in row.items() if k}
            orig = row.get("original_column_name", "")
            if not orig:
                continue
            cols[orig.lower()] = {
                "label": row.get("column_name", ""),
                "description": row.get("column_description", ""),
                "value_description": row.get("value_description", ""),
            }
        out[path.stem.strip().lower()] = cols
    return out


def _clip(s: str, n: int) -> str:
    s = " ".join(s.split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _choose_type(storage: set[str], declared: str, values_ok: dict[str, bool]) -> str:
    storage = storage - {"null"}
    decl = declared.upper()
    if not storage:
        if "INT" in decl:
            return "BIGINT"
        if any(k in decl for k in ("REAL", "FLOA", "DOUB", "NUMERIC", "DECIMAL")):
            return "DOUBLE"
        return "VARCHAR"
    if storage == {"integer"}:
        return "BIGINT"
    if storage <= {"integer", "real"}:
        return "DOUBLE"
    if storage == {"text"}:
        if values_ok.get("date"):
            return "DATE"
        if values_ok.get("timestamp"):
            return "TIMESTAMP"
        return "VARCHAR"
    if storage == {"blob"}:
        return "BLOB"
    return "VARCHAR"  # mixed storage classes


def _converter(duck_type: str):
    if duck_type == "BIGINT":
        return lambda v: None if v is None else int(v)
    if duck_type == "DOUBLE":
        return lambda v: None if v is None else float(v)
    if duck_type == "DATE":
        return lambda v: None if v is None else dt.date.fromisoformat(v)
    if duck_type == "TIMESTAMP":
        return lambda v: None if v is None else dt.datetime.fromisoformat(v)
    if duck_type == "BLOB":
        return lambda v: None if v is None else (v if isinstance(v, bytes) else str(v).encode())
    return lambda v: None if v is None else (v if isinstance(v, str) else (v.decode("utf-8", "replace") if isinstance(v, bytes) else str(v)))


ARROW = {"BIGINT": pa.int64(), "DOUBLE": pa.float64(), "DATE": pa.date32(), "TIMESTAMP": pa.timestamp("us"),
         "BLOB": pa.binary(), "VARCHAR": pa.string()}


def _date_check(sq: sqlite3.Connection, table: str, col: str, regex: re.Pattern, glob: str) -> bool:
    bad = sq.execute(
        f"SELECT count(*) FROM {_sq_ident(table)} WHERE {_sq_ident(col)} IS NOT NULL "
        f"AND NOT ({_sq_ident(col)} GLOB ?)", [glob]).fetchone()[0]
    if bad:
        return False
    # GLOB can't reject impossible dates like 2010-02-30, so parse every distinct value.
    parse = dt.date.fromisoformat if regex is DATE_RE else dt.datetime.fromisoformat
    for (v,) in sq.execute(f"SELECT DISTINCT {_sq_ident(col)} FROM {_sq_ident(table)} WHERE {_sq_ident(col)} IS NOT NULL"):
        try:
            parse(v)
        except (ValueError, TypeError):
            return False
    return True


def _resolve_table(name: str, tables: list[str]) -> str | None:
    low = name.lower()
    return next((t for t in tables if t.lower() == low), None)


def convert_database(paths: Paths, db_id: str, variant: str = "plain") -> dict:
    src = paths.sqlite(db_id)
    if not src.exists():
        raise FileNotFoundError(src)
    sq = sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True)
    sq.text_factory = lambda b: b.decode("utf-8", errors="replace")
    tables = [r[0] for r in sq.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name")]
    descs = load_descriptions(paths.descriptions(db_id))

    out = paths.duckdb(db_id, variant)
    out.parent.mkdir(parents=True, exist_ok=True)
    for p in (out, Path(str(out) + ".wal")):
        if p.exists():
            p.unlink()
    con = duckdb.connect(str(out))

    meta: dict = {"db_id": db_id, "variant": variant, "tables": {}, "column_map": {}}
    renames: dict[str, dict[str, str]] = {}

    # Pass 1: schema, types and data.
    for t in tables:
        info = sq.execute(f"PRAGMA table_info({_sq_ident(t)})").fetchall()  # cid, name, type, notnull, dflt, pk
        names = [r[1] for r in info]
        declared = [r[2] or "" for r in info]
        rename = {n: (f"c{i + 1}" if variant == "opaque" else n) for i, n in enumerate(names)}
        renames[t] = rename
        types = []
        for n, decl in zip(names, declared):
            storage = {r[0] for r in sq.execute(f"SELECT DISTINCT typeof({_sq_ident(n)}) FROM {_sq_ident(t)}")}
            ok = {}
            if storage - {"null"} == {"text"} and any(k in decl.upper() for k in ("DATE", "TIME")):
                ok["date"] = _date_check(sq, t, n, DATE_RE, "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]")
                if not ok["date"]:
                    ok["timestamp"] = _date_check(
                        sq, t, n, TS_RE, "[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9] [0-9][0-9]:[0-9][0-9]:[0-9][0-9]")
            types.append(_choose_type(storage, decl, ok))

        cols_ddl = ", ".join(f"{quote_ident(rename[n])} {ty}" for n, ty in zip(names, types))
        con.execute(f"CREATE TABLE {quote_ident(t)} ({cols_ddl})")
        convs = [_converter(ty) for ty in types]
        schema = pa.schema([(rename[n], ARROW[ty]) for n, ty in zip(names, types)])
        cur = sq.execute(f"SELECT * FROM {_sq_ident(t)}")
        while True:
            rows = cur.fetchmany(CHUNK)
            if not rows:
                break
            cols = list(zip(*rows))
            arrays = [pa.array([f(v) for v in col], type=ARROW[ty]) for col, f, ty in zip(cols, convs, types)]
            chunk = pa.Table.from_arrays(arrays, schema=schema)
            con.register("_chunk", chunk)
            con.execute(f"INSERT INTO {quote_ident(t)} SELECT * FROM _chunk")
            con.unregister("_chunk")

        tdesc = descs.get(t.lower(), {})
        columns = []
        for n, ty in zip(names, types):
            d = tdesc.get(n.lower(), {})
            description = d.get("description", "")
            if variant == "plain" and d.get("label") and d["label"].lower() != n.lower():
                description = f"{d['label']}: {description}" if description else d["label"]
            if variant == "opaque" and not description:
                description = d.get("label", "")  # a human label, not the identifier
            columns.append({"name": rename[n], "type": ty, "description": _clip(description, 300),
                            "value_description": _clip(d.get("value_description", ""), 300), "profile": {}})
        meta["tables"][t] = {"row_count": con.execute(f"SELECT count(*) FROM {quote_ident(t)}").fetchone()[0],
                             "columns": columns, "foreign_keys": []}
        if variant == "opaque":
            meta["column_map"][t] = rename

    # Pass 2: foreign keys (need every table's rename map).
    for t in tables:
        for fk in sq.execute(f"PRAGMA foreign_key_list({_sq_ident(t)})").fetchall():
            _, _, ref_table, col_from, col_to = fk[:5]
            ref = _resolve_table(ref_table, tables)
            if ref is None:
                continue
            if col_to is None:  # references the primary key
                pk = [r[1] for r in sq.execute(f"PRAGMA table_info({_sq_ident(ref)})") if r[5]]
                if len(pk) != 1:
                    continue
                col_to = pk[0]
            src_map, ref_map = renames[t], renames[ref]
            cf = next((v for k, v in src_map.items() if k.lower() == col_from.lower()), None)
            ct = next((v for k, v in ref_map.items() if k.lower() == col_to.lower()), None)
            if cf and ct:
                meta["tables"][t]["foreign_keys"].append({"column": cf, "ref_table": ref, "ref_column": ct})

    # Pass 3: profiles and COMMENTs.
    for t, tm in meta["tables"].items():
        summary = {r[0]: r for r in con.execute(f"SUMMARIZE {quote_ident(t)}").fetchall()}
        for c in tm["columns"]:
            s = summary.get(c["name"])
            prof = {}
            if s is not None:
                # column_name, column_type, min, max, approx_unique, avg, std, q25, q50, q75, count, null_percentage
                prof = {"min": _clip(str(s[2]), 40) if s[2] is not None else None,
                        "max": _clip(str(s[3]), 40) if s[3] is not None else None,
                        "approx_unique": int(s[4]) if s[4] is not None else None,
                        "null_pct": float(s[11]) if s[11] is not None else None}
            if c["type"] == "VARCHAR" and tm["row_count"]:
                top = con.execute(
                    f"SELECT {quote_ident(c['name'])}, count(*) AS n FROM {quote_ident(t)} "
                    f"WHERE {quote_ident(c['name'])} IS NOT NULL GROUP BY 1 ORDER BY n DESC, 1 LIMIT {TOP_VALUES}").fetchall()
                prof["top_values"] = [_clip(str(v), 60) for v, _ in top]
            c["profile"] = prof
            note = c["description"]
            if c["value_description"]:
                note = f"{note} Values: {c['value_description']}".strip()
            if note:
                con.execute(f"COMMENT ON COLUMN {quote_ident(t)}.{quote_ident(c['name'])} IS {_sql_str(note)}")
        if tm["foreign_keys"]:
            fks = "; ".join(f"{fk['column']} -> {fk['ref_table']}.{fk['ref_column']}" for fk in tm["foreign_keys"])
            con.execute(f"COMMENT ON TABLE {quote_ident(t)} IS {_sql_str('Foreign keys: ' + fks)}")

    con.execute("CHECKPOINT")
    con.close()
    sq.close()
    mp = paths.meta(db_id, variant)
    mp.parent.mkdir(parents=True, exist_ok=True)
    mp.write_text(json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8")
    return meta


def available_dbs(paths: Paths) -> list[str]:
    if not paths.sqlite_dir.is_dir():
        return []
    return sorted(p.name for p in paths.sqlite_dir.iterdir() if (p / f"{p.name}.sqlite").exists())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dbs", help="comma-separated db_ids (default: all downloaded)")
    ap.add_argument("--variants", default="plain,opaque")
    args = ap.parse_args()
    paths = Paths(Settings.from_env().data_dir)
    dbs = args.dbs.split(",") if args.dbs else available_dbs(paths)
    if not dbs:
        raise SystemExit(f"No SQLite databases under {paths.sqlite_dir}. Run `python -m adb.download` first.")
    for db in dbs:
        for variant in args.variants.split(","):
            meta = convert_database(paths, db, variant)
            n_cols = sum(len(t["columns"]) for t in meta["tables"].values())
            n_rows = sum(t["row_count"] for t in meta["tables"].values())
            print(f"{db:28s} {variant:6s} {len(meta['tables']):3d} tables {n_cols:4d} columns {n_rows:>10,} rows")


if __name__ == "__main__":
    main()
