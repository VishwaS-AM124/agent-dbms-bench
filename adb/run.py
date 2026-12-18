"""Run the controlled study: same model, same prompt, same budget; only the interface changes.

    python -m adb.run --name pilot --n 20 --interfaces sql,discovery,feedback
    python -m adb.run --name main  --n 150 --interfaces sql,discovery,feedback,full --repeats 2
    python -m adb.run --name opaque --n 150 --variant opaque
    python -m adb.run --name smoke --llm mock --n 30        # offline, no API calls

Results go to results/<name>/: episodes.jsonl (one line per episode), transcripts/, config.json.
Re-running the same command resumes: finished episodes are skipped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from mcp import Client, StdioServerParameters

from .agent import mcp_tools_to_claude, run_episode, user_prompt
from .config import INTERFACES, ROOT, Paths, Settings
from .dataset import Task, load_tasks, sample_tasks
from .db import Database
from .evaluate import gold_result, score
from .llm import ClaudeLLM, MockLLM, OpenAICompatLLM


def episode_key(interface: str, qid: int, rep: int) -> str:
    return f"{interface}/{qid}/{rep}"


# API errors that no retry will fix: stop the whole run instead of failing every episode.
FATAL_API_ERRORS = ("AuthenticationError", "PermissionDeniedError", "NotFoundError", "credit balance")
# Rate-limit errors that mean the daily or monthly quota is used up (not just this minute's).
QUOTA_WORDS = ("per day", "daily", "(RPD)", "(TPD)", "quota", "month")
# Stop after this many episodes in a row fail on the API side, whatever the error.
MAX_CONSECUTIVE_API_ERRORS = 5


def is_fatal(error: str | None) -> bool:
    if not error:
        return False
    if any(s in error for s in FATAL_API_ERRORS):
        return True
    return error.startswith("RateLimitError") and any(w.lower() in error.lower() for w in QUOTA_WORDS)


def load_done(path: Path) -> set[str]:
    if not path.exists():
        return set()
    done = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("stop") != "llm_error":  # retry episodes that failed on the API side
                done.add(r["key"])
    return done


async def run_group(db_id: str, interface: str, items: list[tuple[Task, int]], model, s: Settings, paths: Paths,
                    variant: str, use_evidence: bool, out_dir: Path, sem: asyncio.Semaphore, progress: dict) -> None:
    async with sem:
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "adb.server", "--db-id", db_id, "--interface", interface, "--variant", variant,
                  "--data-dir", str(paths.root), "--timeout", str(s.query_timeout_s), "--max-rows", str(s.max_rows)],
            cwd=str(ROOT))
        evaluator = Database(paths.duckdb(db_id, variant), timeout_s=60)
        try:
            async with Client(params) as mcp:
                tools = mcp_tools_to_claude((await mcp.list_tools()).tools)
                for task, rep in items:
                    if progress["fatal"]:
                        break
                    prompt = user_prompt(db_id, task.question, task.evidence if use_evidence else None)
                    ep = await run_episode(model, mcp, tools, prompt, s.max_turns)
                    gold = gold_result(paths.sqlite(db_id), task.sql, paths.gold / f"{task.question_id}.json")
                    result = score(evaluator, ep.submitted_sql, gold)
                    cost = s.cost_usd(ep.input_tokens, ep.output_tokens, ep.cache_write_tokens, ep.cache_read_tokens)
                    row = {"key": episode_key(interface, task.question_id, rep), "interface": interface,
                           "variant": variant, "evidence": use_evidence, "question_id": task.question_id,
                           "db_id": db_id, "difficulty": task.difficulty, "repeat": rep, "model": s.model,
                           "effort": s.effort, **ep.summary(), **result, "cost_usd": round(cost, 6)}
                    with open(out_dir / "episodes.jsonl", "a", encoding="utf-8") as f:
                        f.write(json.dumps(row, default=str) + "\n")
                    tdir = out_dir / "transcripts" / interface
                    tdir.mkdir(parents=True, exist_ok=True)
                    (tdir / f"{task.question_id}_r{rep}.json").write_text(json.dumps(
                        {"prompt": prompt, "gold_sql": task.sql, "result": result, "summary": ep.summary(),
                         "tool_calls": [asdict(c) for c in ep.tool_calls], "transcript": ep.transcript},
                        indent=1, default=str), encoding="utf-8")
                    progress["done"] += 1
                    progress["correct"] += int(result["correct"])
                    outcome = result["outcome"]
                    if ep.stop == "llm_error":
                        progress["api_errors"] += 1
                        progress["consecutive_errors"] += 1
                        progress["first_error"] = progress["first_error"] or ep.error
                        outcome = "API_ERROR"
                        if is_fatal(ep.error):
                            progress["fatal"] = ep.error
                        elif progress["consecutive_errors"] >= MAX_CONSECUTIVE_API_ERRORS:
                            progress["fatal"] = (f"{MAX_CONSECUTIVE_API_ERRORS} episodes in a row failed on the "
                                                 f"API side. Last error: {ep.error}")
                    else:
                        progress["consecutive_errors"] = 0
                    mark = "ok " if result["correct"] else "-- "
                    limiter = getattr(model, "limiter", None)
                    pace = f" pace={limiter.rpm:.0f}/min" if limiter is not None and limiter.interval else ""
                    print(f"[{progress['done']:4d}/{progress['total']}] {mark}{interface:9s} q{task.question_id:<4d} "
                          f"{db_id:24s} turns={ep.turns:2d} tools={len(ep.tool_calls):2d} ${cost:.4f} {outcome}{pace}",
                          flush=True)
        finally:
            evaluator.close()


async def main_async(args) -> None:
    s = Settings.from_env()
    if args.llm != "mock":
        s.check_llm()
    if args.max_turns:
        s.max_turns = args.max_turns
    paths = Paths(s.data_dir)
    qpath = Path(args.questions) if args.questions else paths.questions
    if not qpath.exists():
        raise SystemExit(f"{qpath} not found. Run `python -m adb.download` (or `python -m adb.demo`).")
    tasks = load_tasks(qpath)
    if args.validated_only:
        vpath = paths.root / "validation_plain.jsonl"
        if not vpath.exists():
            raise SystemExit(f"{vpath} not found. Run `python -m adb.validate` first.")
        with open(vpath, encoding="utf-8") as f:
            failing = {json.loads(line)["question_id"] for line in f if line.strip()}
        tasks = [t for t in tasks if t.question_id not in failing]
        print(f"--validated-only: {len(tasks)} questions whose gold SQL also runs correctly on DuckDB")
    dbs = args.dbs.split(",") if args.dbs else None
    tasks = sample_tasks(tasks, args.n, seed=args.seed, dbs=dbs, difficulty=args.difficulty)
    missing = sorted({t.db_id for t in tasks if not paths.duckdb(t.db_id, args.variant).exists()})
    if missing:
        raise SystemExit(f"Not converted yet: {', '.join(missing)}. Run `python -m adb.convert`.")

    interfaces = args.interfaces.split(",")
    for i in interfaces:
        if i not in INTERFACES:
            raise SystemExit(f"unknown interface {i!r}; choose from {', '.join(INTERFACES)}")

    # Gold answers first, so tasks whose gold query fails are dropped up front.
    usable = []
    for t in tasks:
        g = gold_result(paths.sqlite(t.db_id), t.sql, paths.gold / f"{t.question_id}.json")
        if g["ok"]:
            usable.append(t)
        else:
            print(f"skipping q{t.question_id}: gold query failed on SQLite: {g['error']}")
    tasks = usable

    out_dir = Path(args.out) if args.out else ROOT / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    config = {"name": args.name, "provider": "mock" if args.llm == "mock" else s.provider,
              "model": "mock" if args.llm == "mock" else s.model, "effort": s.effort,
              "base_url": s.base_url if s.provider != "claude" and args.llm != "mock" else None,
              "interfaces": interfaces, "variant": args.variant, "evidence": not args.no_evidence,
              "n_tasks": len(tasks), "repeats": args.repeats, "seed": args.seed, "max_turns": s.max_turns,
              "query_timeout_s": s.query_timeout_s, "max_rows": s.max_rows,
              "question_ids": [t.question_id for t in tasks]}
    (out_dir / "config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")

    done = load_done(out_dir / "episodes.jsonl")
    groups: dict[tuple[str, str], list[tuple[Task, int]]] = defaultdict(list)
    for iface in interfaces:
        for t in tasks:
            for rep in range(args.repeats):
                if episode_key(iface, t.question_id, rep) not in done:
                    groups[(t.db_id, iface)].append((t, rep))
    total = sum(len(v) for v in groups.values())
    print(f"{len(tasks)} tasks x {len(interfaces)} interfaces x {args.repeats} repeats; "
          f"{total} episodes to run ({len(done)} already done). Model: {config['model']}")
    if total == 0:
        return

    if args.llm == "mock":
        model = MockLLM({t.question: t.sql for t in tasks})
    elif s.provider == "claude":
        model = ClaudeLLM(s)
    else:
        model = OpenAICompatLLM.from_settings(s)
    sem = asyncio.Semaphore(args.concurrency)
    progress = {"done": 0, "correct": 0, "total": total, "api_errors": 0, "consecutive_errors": 0,
                "first_error": None, "fatal": None}
    t0 = time.time()
    await asyncio.gather(*(run_group(db, iface, items, model, s, paths, args.variant, not args.no_evidence,
                                     out_dir, sem, progress) for (db, iface), items in sorted(groups.items())))
    if progress["fatal"]:
        raise SystemExit(f"Stopped after API failures that retrying didn't fix.\n  {progress['fatal']}\n"
                         f"Fix the cause (network, credits, key or permissions), then rerun the same command: "
                         f"finished episodes are kept and failed ones are retried.")
    print(f"Done in {time.time() - t0:.0f}s. {progress['correct']}/{progress['done']} correct. "
          f"Report: python -m adb.report {out_dir}")
    if progress["api_errors"]:
        print(f"{progress['api_errors']} episodes failed on the API side and are left out of the report; "
              f"rerun the same command to retry them. First error: {progress['first_error']}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True, help="run name; results go to results/<name>")
    ap.add_argument("--interfaces", default="sql,discovery,feedback")
    ap.add_argument("--n", type=int, help="number of tasks (stratified sample); default: all")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--dbs", help="comma-separated db_ids to restrict to")
    ap.add_argument("--difficulty", choices=["simple", "moderate", "challenging"])
    ap.add_argument("--variant", default="plain", choices=["plain", "opaque"])
    ap.add_argument("--no-evidence", action="store_true", help="hide BIRD's hints from the agent")
    ap.add_argument("--validated-only", action="store_true",
                    help="skip questions whose transpiled gold SQL disagrees on DuckDB (see adb.validate)")
    ap.add_argument("--max-turns", type=int)
    ap.add_argument("--concurrency", type=int, default=4, help="databases x interfaces run in parallel")
    ap.add_argument("--llm", default="env", choices=["env", "mock"],
                    help="env: the PROVIDER/MODEL in .env; mock: offline stand-in, no API calls")
    ap.add_argument("--questions", help="question file (default: BIRD Mini-Dev in DATA_DIR)")
    ap.add_argument("--out", help="results directory (default: results/<name>)")
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
