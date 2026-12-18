import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path

from mcp import Client

from adb.agent import mcp_tools_to_claude, run_episode, user_prompt
from adb.catalog import Catalog
from adb.config import ROOT
from adb.db import Database
from adb.demo import DB_ID, QUESTIONS
from adb.evaluate import gold_result, score
from adb.llm import MockLLM
from adb.server import build_server
from adb.tools import Toolbox

EXPECTED_TOOLS = {
    "sql": {"run_sql"},
    "discovery": {"run_sql", "list_tables", "describe_table", "search_schema", "search_values", "join_hints"},
    "feedback": {"run_sql", "explain_query"},
    "full": {"run_sql", "explain_query", "list_tables", "describe_table", "search_schema", "search_values", "join_hints"},
}


def _toolbox(paths):
    return Toolbox(Database(paths.duckdb(DB_ID)), Catalog.load(paths.meta(DB_ID)))


def test_each_interface_exposes_its_tools(paths):
    async def go():
        for iface, expected in EXPECTED_TOOLS.items():
            async with Client(build_server(_toolbox(paths), iface)) as c:
                names = {t.name for t in (await c.list_tools()).tools}
                assert names == expected, iface
            async with Client(build_server(_toolbox(paths), iface)) as c:
                out = await c.call_tool("run_sql", {"sql": "SELECT Countyy FROM schools"})
                text = out.content[0].text
                assert text.startswith("Error")
                assert ("Diagnosis" in text) == (iface in ("feedback", "full"))
    asyncio.run(go())


def test_mock_episode_end_to_end(paths):
    """The mock agent explores, runs the transpiled gold SQL and submits it."""
    async def go():
        tasks = {q: sql for q, _, sql, _ in QUESTIONS}
        evaluator = Database(paths.duckdb(DB_ID))
        correct = 0
        async with Client(build_server(_toolbox(paths), "full")) as c:
            tools = mcp_tools_to_claude((await c.list_tools()).tools)
            for q, ev, sql, _ in QUESTIONS:
                ep = await run_episode(MockLLM(tasks), c, tools, user_prompt(DB_ID, q, ev), max_turns=6)
                assert ep.stop == "submitted" and ep.turns == 3
                assert [t.name for t in ep.tool_calls] == ["list_tables", "run_sql"]
                correct += score(evaluator, ep.submitted_sql, gold_result(paths.sqlite(DB_ID), sql))["correct"]
        evaluator.close()
        return correct
    assert asyncio.run(go()) == len(QUESTIONS)  # sqlglot translates every demo gold query faithfully


def test_runner_and_report_over_stdio(paths, tmp_path):
    """Full CLI path: stdio MCP servers in subprocesses, resumable results, report."""
    env = {**os.environ, "DATA_DIR": str(paths.root), "PYTHONIOENCODING": "utf-8"}
    out = tmp_path / "run"
    cmd = [sys.executable, "-m", "adb.run", "--name", "t", "--llm", "mock", "--out", str(out),
           "--questions", str(paths.bird / "demo_questions.jsonl"), "--interfaces", "sql,full", "--concurrency", "2"]
    r = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    assert r.returncode == 0, r.stderr[-2000:]
    rows = [json.loads(line) for line in (out / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2 * len(QUESTIONS) and all(row["correct"] for row in rows)
    assert (out / "transcripts" / "full" / "9000_r0.json").exists()
    # Resuming finds nothing left to do.
    r2 = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=180)
    assert "0 episodes to run" in r2.stdout
    rep = subprocess.run([sys.executable, "-m", "adb.report", str(out)], cwd=ROOT, env=env,
                         capture_output=True, text=True, timeout=120)
    assert rep.returncode == 0, rep.stderr[-2000:]
    md = (out / "report.md").read_text(encoding="utf-8")
    assert "| sql | 6 | **100.0%**" in md and "| full | 6 | **100.0%**" in md
    assert Path(out / "accuracy.png").exists()
