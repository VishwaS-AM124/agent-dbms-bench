"""The tools behind each interface, as plain functions returning text.

`Toolbox` is independent of MCP so it can be unit-tested; `adb.server` wraps it.

  sql        run_sql (raw)
  discovery  run_sql (raw) + list_tables, describe_table, search_schema, search_values, join_hints
  feedback   run_sql (with diagnosis) + explain_query
  full       everything
"""
from __future__ import annotations

import json
import re
from collections import deque

import sqlglot
from sqlglot import exp

from .catalog import Catalog, similarity
from .db import Database, QueryOutcome, quote_ident

MAX_CELL = 80

# SQLite habits that fail on DuckDB, keyed by function name.
SQLITE_FUNCTION_HINTS = {
    "iif": "DuckDB has no IIF; use CASE WHEN cond THEN a ELSE b END.",
    "julianday": "DuckDB has no julianday; use date_diff('day', start, end) or subtract two DATE values.",
    "strftime": "DuckDB's strftime needs a DATE/TIMESTAMP value: strftime(CAST(col AS DATE), '%Y'); "
                "year(d), month(d) and date_part('year', d) also extract parts.",
    "datetime": "Use CAST(x AS TIMESTAMP), or current_timestamp for now.",
    "date": "Use CAST(x AS DATE), or current_date for today.",
    "group_concat": "Use string_agg(col, ',').",
}


# ---------------------------------------------------------------- formatting

def _cell(v) -> str:
    if v is None:
        return "NULL"
    if isinstance(v, float):
        s = f"{v:.10g}"
    else:
        s = str(v)
    s = s.replace("\n", " ")
    return s if len(s) <= MAX_CELL else s[: MAX_CELL - 1] + "…"


def format_rows(out: QueryOutcome, max_rows: int) -> str:
    n = out.row_count
    count = f"{n}+ rows" if out.truncated else f"{n} row{'s' if n != 1 else ''}"
    shown = out.rows[:max_rows]
    lines = [count + (f" (showing first {len(shown)})" if len(shown) < n else "")]
    if out.columns:
        lines.append(" | ".join(out.columns))
        lines += [" | ".join(_cell(v) for v in row) for row in shown]
    return "\n".join(lines)


def _fmt_count(n: int | None) -> str:
    return "?" if n is None else f"{n:,}"


# ---------------------------------------------------------------- SQL helpers

def _parse(sql: str) -> exp.Expression | None:
    try:
        return sqlglot.parse_one(sql, read="duckdb")
    except Exception:
        return None


def _outer_select(tree: exp.Expression | None) -> exp.Select | None:
    if isinstance(tree, exp.Select):
        return tree
    return None


def _conjuncts(e: exp.Expression) -> list[exp.Expression]:
    if isinstance(e, exp.And):
        return _conjuncts(e.left) + _conjuncts(e.right)
    if isinstance(e, exp.Paren):
        return _conjuncts(e.this)
    return [e]


def _alias_map(select: exp.Select) -> dict[str, str]:
    """alias-or-name (lowercase) -> table name, for tables in FROM / JOIN."""
    out = {}
    for t in select.find_all(exp.Table):
        if not t.name:
            continue
        out[t.name.lower()] = t.name
        if t.alias:
            out[t.alias.lower()] = t.name
    return out


def _string_literals(e: exp.Expression) -> list[str]:
    return [lit.this for lit in e.find_all(exp.Literal) if lit.is_string]


# ---------------------------------------------------------------- the toolbox

class Toolbox:
    def __init__(self, db: Database, catalog: Catalog, max_rows: int = 20):
        self.db = db
        self.cat = catalog
        self.max_rows = max_rows

    # ---- shared: raw SQL -------------------------------------------------
    def run_sql_raw(self, sql: str) -> str:
        out = self.db.run(sql)
        if not out.ok:
            return f"Error: {out.error}"
        return format_rows(out, self.max_rows)

    # ---- feedback interface ---------------------------------------------
    def run_sql_feedback(self, sql: str) -> str:
        out = self.db.run(sql)
        if not out.ok:
            diag = self.diagnose_error(sql, out)
            text = f"Error ({out.error_type}): {out.error}"
            if diag:
                text += "\nDiagnosis:\n" + "\n".join(f"- {d}" for d in diag)
            return text
        text = format_rows(out, self.max_rows)
        if out.columns:
            text = text.replace("\n", f"\nColumn types: {', '.join(f'{c} {t}' for c, t in zip(out.columns, out.types))}\n", 1)
        notes = self.diagnose_result(sql, out)
        if notes:
            text += "\nDiagnosis:\n" + "\n".join(f"- {d}" for d in notes)
        return text

    def diagnose_error(self, sql: str, out: QueryOutcome) -> list[str]:
        msg = out.error or ""
        notes: list[str] = []
        tree = _parse(sql)
        select = _outer_select(tree)
        in_query = {t.lower() for t in (_alias_map(select).values() if select else [])}

        if out.timed_out:
            plan_notes = self._plan_warnings(sql)
            notes += plan_notes or ["Add selective filters or check the join conditions; use explain_query to see the plan."]
            return notes

        if m := re.search(r'column "([^"]+)" not found', msg) or re.search(r'Referenced column "?([^"\s]+)"? not found', msg):
            col = m.group(1).split(".")[-1]
            exact = [(t.name, c.name) for t, c in self.cat.all_columns() if c.name.lower() == col.lower()]
            if exact:
                for t, c in exact[:3]:
                    where = "" if t.lower() in in_query else " - that table is not in your FROM clause; join it"
                    notes.append(f'Column "{c}" exists in table "{t}"{where}.')
            else:
                close = self.cat.closest_columns(col, n=5)
                if close:
                    notes.append("Closest column names: " + ", ".join(
                        f'"{t}"."{c}"' + ("" if t.lower() in in_query else " (table not in query)") for t, c, _ in close))
                hits = self._search_descriptions(col, limit=3)
                if hits:
                    notes.append("Columns whose description mentions it: " + ", ".join(f'"{t}"."{c}"' for t, c in hits))

        elif m := re.search(r"Table with name ([^\s!]+) does not exist", msg):
            close = self.cat.closest_tables(m.group(1).strip('"'))
            notes.append("Available tables: " + ", ".join(f'"{t}"' for t in self.cat.tables)
                         + (f'. Closest: {", ".join(close)}' if close else ""))

        elif "Ambiguous reference" in msg:
            notes.append("Qualify the column with a table alias, e.g. T1.col.")

        elif m := re.search(r"Could not convert string '(.*?)' to (\w+)", msg):
            notes.append(f"The value '{m.group(1)}' cannot be read as {m.group(2)}. Check that you compare with the "
                         "right column, or use TRY_CAST(... AS type) to skip bad values.")

        elif "invalid date field format" in msg and "now" in msg.lower():
            notes.append("For today's date use current_date (or current_timestamp).")

        elif any(k in msg for k in ("No function matches", "Could not choose a best candidate function",
                                    "Function with name")):
            fn = (re.search(r"Function with name (\w+) does not exist", msg)
                  or re.search(r"argument types '(\w+)\(", msg) or re.search(r'function call "(\w+)\(', msg))
            name = fn.group(1).lower() if fn else ""
            if name in SQLITE_FUNCTION_HINTS:
                notes.append(SQLITE_FUNCTION_HINTS[name])
            if "VARCHAR" in msg or "STRING_LITERAL" in msg:
                notes.append("An argument is text (VARCHAR). If it holds dates, convert with CAST(col AS DATE) or "
                             "strptime(col, '%Y-%m-%d'); if it holds numbers, use CAST(col AS DOUBLE).")
            if not notes:
                notes.append("Check the function name and argument types; use CAST(...) to convert values.")

        elif out.error_type == "ParserException":
            if re.search(r"\bLIMIT\s+\d+\s*,", sql, re.I):
                notes.append("DuckDB uses LIMIT n OFFSET m, not LIMIT m, n.")
            if not notes:
                notes.append("Syntax error near the marked position. Identifiers containing spaces or symbols need double quotes.")

        return notes

    def diagnose_result(self, sql: str, out: QueryOutcome) -> list[str]:
        notes: list[str] = []
        tree = _parse(sql)
        select = _outer_select(tree)
        if out.row_count == 0:
            notes += self._why_empty(select, base_is_input=False)
        elif out.row_count == 1 and select is not None and select.find(exp.AggFunc) and not select.args.get("group") \
                and all(v is None or v == 0 for v in out.rows[0]):
            n_input = self._count_input_rows(select)
            if n_input == 0:
                notes.append("The aggregate ran over 0 input rows, so this 0/NULL is probably not a real answer.")
                notes += self._why_empty(select, base_is_input=True)
        if out.row_count:
            for i, col in enumerate(out.columns):
                if all(r[i] is None for r in out.rows):
                    notes.append(f'Column "{col}" is NULL in every returned row.')
            notes += self._plan_warnings(sql)
        return notes

    # ---- helpers for diagnosis -------------------------------------------
    def _count_input_rows(self, select: exp.Select) -> int | None:
        base = select.copy()
        base.set("expressions", [exp.Count(this=exp.Star())])
        for k in ("group", "having", "order", "limit", "offset", "distinct", "qualify"):
            base.set(k, None)
        return self.db.scalar(base.sql(dialect="duckdb"), timeout_s=5)

    def _why_empty(self, select: exp.Select | None, base_is_input: bool) -> list[str]:
        if select is None:
            return []
        where = select.args.get("where")
        if where is None:
            return ["There is no WHERE clause, so the joined tables themselves produce no rows: check the join conditions."]
        conj = _conjuncts(where.this)
        notes = []
        if len(conj) <= 8:
            for i, c in enumerate(conj):
                rest = [x.copy() for j, x in enumerate(conj) if j != i]
                probe = select.copy()
                probe.set("where", exp.Where(this=exp.and_(*rest)) if rest else None)
                if base_is_input:
                    probe.set("expressions", [exp.Count(this=exp.Star())])
                    for k in ("group", "having", "order", "limit", "offset", "distinct"):
                        probe.set(k, None)
                    n = self.db.scalar(probe.sql(dialect="duckdb"), timeout_s=3)
                else:
                    n = self.db.scalar(f"SELECT count(*) FROM ({probe.sql(dialect='duckdb')}) AS _q", timeout_s=3)
                if n:
                    notes.append(f"Without the condition `{c.sql(dialect='duckdb')}` the query returns {_fmt_count(n)} rows, "
                                 "so this condition removes every row.")
        notes += self._check_literals(select, conj)
        if not notes:
            notes.append("No single condition explains the empty result; the combination of joins and filters matches nothing.")
        return notes

    def _check_literals(self, select: exp.Select, conj: list[exp.Expression]) -> list[str]:
        aliases = _alias_map(select)
        tables_in_query = list(dict.fromkeys(aliases.values()))
        notes = []
        for c in conj:
            if not isinstance(c, (exp.EQ, exp.In, exp.Like, exp.ILike)):
                continue
            col = c.this if isinstance(c.this, exp.Column) else (
                c.expression if isinstance(c.expression, exp.Column) else None)
            if col is None:
                continue
            lits = [l.this for l in (c.expressions if isinstance(c, exp.In) else [c.expression, c.this])
                    if isinstance(l, exp.Literal) and l.is_string]
            if not lits:
                continue
            table = aliases.get(col.table.lower()) if col.table else next(
                (t for t in tables_in_query if self.cat.table(t) and self.cat.table(t).column(col.name)), None)
            tmeta = self.cat.table(table) if table else None
            cmeta = tmeta.column(col.name) if tmeta else None
            if cmeta is None:
                continue
            qt, qc = quote_ident(tmeta.name), quote_ident(cmeta.name)
            for lit in lits[:3]:
                op = "ILIKE" if isinstance(c, exp.ILike) else ("LIKE" if isinstance(c, exp.Like) else "=")
                hit = self.db.scalar(f"SELECT count(*) FROM {qt} WHERE CAST({qc} AS VARCHAR) {op} ?", [lit], timeout_s=3)
                if hit:
                    continue
                close = self.db.run(
                    f"SELECT v FROM (SELECT DISTINCT CAST({qc} AS VARCHAR) AS v FROM {qt} WHERE {qc} IS NOT NULL) "
                    f"ORDER BY jaro_winkler_similarity(lower(v), lower(?)) DESC, v LIMIT 5", [lit.strip('%')], timeout_s=3)
                sugg = ", ".join(repr(r[0]) for r in close.rows) if close.ok and close.rows else "none"
                notes.append(f'The value {lit!r} never occurs in "{tmeta.name}"."{cmeta.name}". Closest existing values: {sugg}.')
        return notes

    def _search_descriptions(self, term: str, limit: int = 5) -> list[tuple[str, str]]:
        words = [w for w in re.split(r"[^a-z0-9]+", term.lower()) if len(w) > 2]
        if not words:
            return []
        scored = []
        for t, c in self.cat.all_columns():
            text = f"{c.description} {c.value_description}".lower()
            hits = sum(w in text for w in words)
            if hits:
                scored.append((hits, t.name, c.name))
        scored.sort(key=lambda x: -x[0])
        return [(t, c) for _, t, c in scored[:limit]]

    def _plan(self, sql: str) -> dict | None:
        out = self.db.run(f"EXPLAIN (FORMAT JSON) {sql}", timeout_s=5)
        if not out.ok or not out.rows:
            return None
        try:
            data = json.loads(out.rows[0][1])
            return data[0] if isinstance(data, list) else data
        except (ValueError, IndexError, TypeError):
            return None

    def _plan_warnings(self, sql: str) -> list[str]:
        plan = self._plan(sql)
        if plan is None:
            return []
        names = []
        stack = [plan]
        while stack:
            node = stack.pop()
            names.append(node.get("name", ""))
            stack.extend(node.get("children", []))
        if "CROSS_PRODUCT" in names:
            return ["The plan contains a CROSS_PRODUCT: two tables are combined without a join condition. "
                    "Check that every joined table has an ON/WHERE condition linking it."]
        return []

    def explain_query(self, sql: str) -> str:
        plan = self._plan(sql)
        if plan is None:
            out = self.db.run(f"EXPLAIN {sql}", timeout_s=5)
            if not out.ok:
                return f"Error ({out.error_type}): {out.error}"
            return "Could not read the plan."
        lines: list[str] = []

        def walk(node: dict, depth: int) -> None:
            info = node.get("extra_info", {}) or {}
            parts = [node.get("name", "?")]
            for key in ("Table", "Join Type", "Conditions", "Filters", "Expression", "Groups", "Aggregates"):
                if key in info:
                    v = info[key]
                    v = ", ".join(v) if isinstance(v, list) else str(v)
                    parts.append(f"{key.lower()}: {v[:120]}")
            if "Estimated Cardinality" in info:
                parts.append(f"~{info['Estimated Cardinality']} rows")
            lines.append("  " * depth + " | ".join(parts))
            for ch in node.get("children", []):
                walk(ch, depth + 1)

        walk(plan, 0)
        warn = self._plan_warnings(sql)
        return "Query plan (not executed; row counts are estimates):\n" + "\n".join(lines) + (
            "\nWarning: " + warn[0] if warn else "")

    # ---- discovery interface ---------------------------------------------
    def list_tables(self) -> str:
        lines = [f"{len(self.cat.tables)} tables in database {self.cat.db_id}:"]
        for t in self.cat.tables.values():
            cols = ", ".join(c.name for c in t.columns[:10]) + (", …" if len(t.columns) > 10 else "")
            lines.append(f"- {t.name} ({t.row_count:,} rows, {len(t.columns)} columns): {cols}")
        return "\n".join(lines)

    def describe_table(self, table: str) -> str:
        t = self.cat.table(table)
        if t is None:
            close = self.cat.closest_tables(table)
            return f"Unknown table {table!r}." + (f" Did you mean: {', '.join(close)}?" if close else
                                                    f" Tables: {', '.join(self.cat.tables)}")
        lines = [f"Table {t.name}: {t.row_count:,} rows"]
        if t.foreign_keys:
            lines.append("Foreign keys: " + "; ".join(f"{fk.column} -> {fk.ref_table}.{fk.ref_column}" for fk in t.foreign_keys))
        lines.append("Columns:")
        for c in t.columns:
            p = c.profile or {}
            bits = [f'"{c.name}" {c.type}']
            if p.get("null_pct"):
                bits.append(f"{p['null_pct']:.0f}% null")
            if p.get("approx_unique") is not None:
                bits.append(f"~{p['approx_unique']:,} distinct")
            if c.type == "VARCHAR" and p.get("top_values"):
                bits.append("e.g. " + ", ".join(repr(v) for v in p["top_values"]))
            elif p.get("min") is not None:
                bits.append(f"range {p['min']} .. {p['max']}")
            line = "- " + ", ".join(bits)
            if c.description:
                line += f" | {c.description}"
            if c.value_description:
                line += f" | values: {c.value_description}"
            lines.append(line)
        return "\n".join(lines)

    def search_schema(self, keyword: str) -> str:
        kw = keyword.strip().lower()
        words = [w for w in re.split(r"[^a-z0-9]+", kw) if w]
        if not words:
            return "Give a keyword to search for."
        scored = []
        for t, c in self.cat.all_columns():
            name_score = similarity(kw, c.name)
            text = f"{c.description} {c.value_description}".lower()
            desc_hits = sum(w in text for w in words) / len(words)
            score = max(name_score, 0.6 * desc_hits + (0.2 if kw in text else 0))
            if score >= 0.45:
                scored.append((score, t.name, c))
        for name in self.cat.tables:
            s = similarity(kw, name)
            if s >= 0.6:
                scored.append((s + 0.01, name, None))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return f"Nothing in the schema matches {keyword!r}. Try search_values to look for it as a data value."
        lines = [f"Schema matches for {keyword!r}:"]
        for s, t, c in scored[:15]:
            if c is None:
                lines.append(f"- table {t}")
            else:
                d = f" | {c.description}" if c.description else ""
                lines.append(f'- "{t}"."{c.name}" {c.type}{d}')
        return "\n".join(lines)

    def search_values(self, keyword: str, table: str = "") -> str:
        kw = keyword.strip()
        if not kw:
            return "Give a value to search for."
        tables = [self.cat.table(table)] if table else list(self.cat.tables.values())
        if table and tables[0] is None:
            return f"Unknown table {table!r}. Tables: {', '.join(self.cat.tables)}"
        lines, scanned = [], 0
        for t in tables:
            for c in t.columns:
                if c.type != "VARCHAR" or scanned >= 80:
                    continue
                scanned += 1
                qc, qt = quote_ident(c.name), quote_ident(t.name)
                out = self.db.run(f"SELECT DISTINCT {qc} FROM {qt} WHERE {qc} ILIKE ? LIMIT 4", [f"%{kw}%"], timeout_s=3)
                if out.ok and out.rows:
                    vals = [r[0] for r in out.rows]
                    exact = any(str(v).lower() == kw.lower() for v in vals)
                    lines.append(f'- "{t.name}"."{c.name}": ' + ", ".join(repr(_cell(v)) for v in vals)
                                 + (" (exact match)" if exact else ""))
        if not lines:
            return f"No text value containing {keyword!r} was found ({scanned} text columns searched)."
        return f"Text values containing {keyword!r}:\n" + "\n".join(lines[:25])

    def join_hints(self, table_a: str, table_b: str) -> str:
        a, b = self.cat.table(table_a), self.cat.table(table_b)
        if a is None or b is None:
            missing = table_a if a is None else table_b
            return f"Unknown table {missing!r}. Tables: {', '.join(self.cat.tables)}"
        graph: dict[str, list[tuple[str, str, str]]] = {t: [] for t in self.cat.tables}
        for t, col, rt, rc in self.cat.foreign_key_edges():
            graph[t].append((rt, col, rc))
            graph[rt].append((t, rc, col))
        # Heuristic edges: identically named columns (case-insensitive) that look like keys.
        names = list(self.cat.tables.values())
        for i, x in enumerate(names):
            for y in names[i + 1:]:
                for cx in x.columns:
                    cy = y.column(cx.name)
                    if cy and (cx.name.lower().endswith("id") or cx.name.lower().endswith("code") or cx.name.lower() == "id"):
                        if not any(e[0] == y.name and e[1] == cx.name for e in graph[x.name]):
                            graph[x.name].append((y.name, cx.name, cy.name))
                            graph[y.name].append((x.name, cy.name, cx.name))
        # BFS for the shortest join path.
        prev: dict[str, tuple[str, str, str] | None] = {a.name: None}
        queue = deque([a.name])
        while queue:
            cur = queue.popleft()
            if cur == b.name:
                break
            for nxt, col, ncol in graph[cur]:
                if nxt not in prev:
                    prev[nxt] = (cur, col, ncol)
                    queue.append(nxt)
        if b.name not in prev:
            return f"No foreign-key or key-name path links {a.name} and {b.name}."
        steps = []
        node = b.name
        while prev[node] is not None:
            parent, col, ncol = prev[node]
            steps.append(f'JOIN "{node}" ON "{parent}"."{col}" = "{node}"."{ncol}"')
            node = parent
        steps.reverse()
        declared = {(t, c) for t, c, _, _ in self.cat.foreign_key_edges()}
        note = "" if declared else " (no declared foreign keys; based on matching key names)"
        return f'Join path from {a.name} to {b.name}{note}:\nFROM "{a.name}"\n' + "\n".join(steps)
