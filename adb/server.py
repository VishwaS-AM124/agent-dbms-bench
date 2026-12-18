"""MCP server exposing one DuckDB database through one of four interfaces.

    python -m adb.server --db-id california_schools --interface full [--variant plain]

The benchmark harness starts this over stdio. You can also plug it into any MCP client,
e.g. Claude Code:  claude mcp add bird-schools -- <venv python> -m adb.server --db-id california_schools
"""
from __future__ import annotations

import argparse
from pathlib import Path

from mcp.server.mcpserver import MCPServer

from .catalog import Catalog
from .config import INTERFACES, Paths, Settings
from .db import Database
from .tools import Toolbox

INSTRUCTIONS = "Read-only access to a DuckDB database. Use the tools to explore the data and run SQL."


def build_server(toolbox: Toolbox, interface: str) -> MCPServer:
    if interface not in INTERFACES:
        raise ValueError(f"unknown interface {interface!r}; choose from {', '.join(INTERFACES)}")
    app = MCPServer(f"adb-{interface}", instructions=INSTRUCTIONS, log_level="WARNING")
    feedback = interface in ("feedback", "full")
    discovery = interface in ("discovery", "full")

    if feedback:
        def run_sql(sql: str) -> str:
            """Run one read-only DuckDB SQL query and return the result rows.

            On errors, empty results, or aggregates over zero rows, the response also includes
            a diagnosis with likely causes and suggested fixes.

            Args:
                sql: a single DuckDB SQL query
            """
            return toolbox.run_sql_feedback(sql)

        def explain_query(sql: str) -> str:
            """Show the query plan DuckDB would use, with estimated row counts, without running it.

            Args:
                sql: a single DuckDB SQL query
            """
            return toolbox.explain_query(sql)
    else:
        def run_sql(sql: str) -> str:
            """Run one read-only DuckDB SQL query and return the result rows.

            Args:
                sql: a single DuckDB SQL query
            """
            return toolbox.run_sql_raw(sql)

    app.add_tool(run_sql)
    if feedback:
        app.add_tool(explain_query)

    if discovery:
        def list_tables() -> str:
            """List the tables with row counts and their first columns."""
            return toolbox.list_tables()

        def describe_table(table: str) -> str:
            """Describe a table: columns, types, null share, distinct counts, example values,
            value ranges, documentation, and foreign keys.

            Args:
                table: table name
            """
            return toolbox.describe_table(table)

        def search_schema(keyword: str) -> str:
            """Find tables and columns whose name or documentation matches a keyword.

            Args:
                keyword: word or phrase, e.g. "free meal" or "birth date"
            """
            return toolbox.search_schema(keyword)

        def search_values(keyword: str, table: str = "") -> str:
            """Find text columns containing a value (case-insensitive substring match), to learn
            exactly how a value is spelled and which column holds it.

            Args:
                keyword: the value to look for, e.g. "Alameda"
                table: optional table to restrict the search to
            """
            return toolbox.search_values(keyword, table)

        def join_hints(table_a: str, table_b: str) -> str:
            """Suggest how to join two tables (shortest path over foreign keys and key columns).

            Args:
                table_a: first table
                table_b: second table
            """
            return toolbox.join_hints(table_a, table_b)

        for fn in (list_tables, describe_table, search_schema, search_values, join_hints):
            app.add_tool(fn)
    return app


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db-id", required=True)
    ap.add_argument("--interface", default="full", choices=list(INTERFACES))
    ap.add_argument("--variant", default="plain", choices=["plain", "opaque"])
    ap.add_argument("--data-dir", help="overrides DATA_DIR")
    ap.add_argument("--timeout", type=float, help="query timeout in seconds (overrides QUERY_TIMEOUT_S)")
    ap.add_argument("--max-rows", type=int, help="rows shown per result (overrides MAX_ROWS)")
    args = ap.parse_args()
    s = Settings.from_env()
    paths = Paths(Path(args.data_dir) if args.data_dir else s.data_dir)
    toolbox = Toolbox(Database(paths.duckdb(args.db_id, args.variant), timeout_s=args.timeout or s.query_timeout_s),
                      Catalog.load(paths.meta(args.db_id, args.variant)), max_rows=args.max_rows or s.max_rows)
    build_server(toolbox, args.interface).run("stdio")


if __name__ == "__main__":
    main()
