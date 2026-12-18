"""Summarise one or more runs into a markdown report with plots.

    python -m adb.report results/main [results/opaque ...] [--out results/main/report.md]

Per interface (and variant): execution accuracy with a 95% Wilson interval, turns, tool calls,
SQL errors, tokens, cost per task and per correct answer, latency; paired comparisons between
interfaces on the same tasks (exact McNemar test); outcome breakdown; per-difficulty accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

ORDER = ["sql", "discovery", "feedback", "full"]


def load(run_dirs: list[Path]) -> list[dict]:
    """Finished episodes of each run, restricted to the questions in the run's config.json.

    A run directory can hold episodes for questions outside its current sample (e.g. after
    rerunning with a smaller --n); those would skew per-interface numbers, so they're dropped.
    """
    rows = []
    for d in run_dirs:
        f = d / "episodes.jsonl"
        if not f.exists():
            raise SystemExit(f"{f} not found")
        run_rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        cfg = d / "config.json"
        qids = json.loads(cfg.read_text(encoding="utf-8")).get("question_ids") if cfg.exists() else None
        if qids:
            keep = set(qids)
            run_rows = [r for r in run_rows if r["question_id"] in keep]
        rows += run_rows
    return [r for r in rows if r.get("stop") != "llm_error"]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from the discordant pair counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def group_key(r: dict) -> str:
    label = r["interface"]
    if r.get("variant", "plain") != "plain":
        label += f" ({r['variant']})"
    if r.get("evidence") is False:
        label += " (no hints)"
    return label


def sort_key(label: str) -> tuple:
    base = label.split(" ")[0]
    return (ORDER.index(base) if base in ORDER else 99, label)


def summarise(rows: list[dict]) -> list[dict]:
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[group_key(r)].append(r)
    out = []
    for label in sorted(groups, key=sort_key):
        g = groups[label]
        n, k = len(g), sum(r["correct"] for r in g)
        lo, hi = wilson(k, n)
        cost = sum(r["cost_usd"] for r in g)
        tokens = sum(r["input_tokens"] + r["cache_read_tokens"] + r["cache_write_tokens"] + r["output_tokens"] for r in g)
        out.append({
            "label": label, "n": n, "correct": k, "acc": k / n, "lo": lo, "hi": hi,
            "turns": mean(r["turns"] for r in g),
            "tool_calls": mean(r["n_tool_calls"] for r in g),
            "sql_errors": mean(r["n_sql_errors"] for r in g),
            "in_tok": mean(r["input_tokens"] + r["cache_read_tokens"] + r["cache_write_tokens"] for r in g),
            "out_tok": mean(r["output_tokens"] for r in g),
            "cost_task": cost / n,
            "cost_correct": cost / k if k else float("nan"),
            "tok_task": tokens / n,
            "tok_correct": tokens / k if k else float("nan"),
            "wall_s": median(r["wall_time_s"] for r in g),
            "llm_share": sum(r["llm_time_s"] for r in g) / max(1e-9, sum(r["wall_time_s"] for r in g)),
            "db_s": mean(r["tool_time_s"] for r in g),
            "submitted": sum(r["stop"] == "submitted" for r in g) / n,
            "fallback": sum(bool(r.get("fallback_used")) for r in g),
        })
    return out


def paired(rows: list[dict]) -> list[str]:
    """Compare interfaces on tasks both attempted (repeat 0 of each)."""
    by: dict[str, dict[int, bool]] = defaultdict(dict)
    for r in rows:
        if r["repeat"] == 0:
            by[group_key(r)][r["question_id"]] = bool(r["correct"])
    labels = sorted(by, key=sort_key)
    lines = []
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            common = by[a].keys() & by[b].keys()
            if not common:
                continue
            only_a = sum(by[a][q] and not by[b][q] for q in common)
            only_b = sum(by[b][q] and not by[a][q] for q in common)
            p = mcnemar_exact(only_a, only_b)
            lines.append(f"| {a} vs {b} | {len(common)} | {only_a} | {only_b} | {p:.3f} |")
    return lines


def plots(summary: list[dict], out_dir: Path) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return []
    files = []
    labels = [s["label"] for s in summary]
    acc = [100 * s["acc"] for s in summary]
    err = [[max(0.0, 100 * (s["acc"] - s["lo"])) for s in summary],
           [max(0.0, 100 * (s["hi"] - s["acc"])) for s in summary]]
    fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(labels)), 3.6))
    ax.bar(labels, acc, yerr=err, capsize=4, color="#4C72B0")
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Accuracy by interface (95% CI)")
    for i, v in enumerate(acc):
        ax.text(i, v + 2, f"{v:.0f}", ha="center", fontsize=9)
    plt.xticks(rotation=15, ha="right")
    fig.tight_layout()
    fig.savefig(out_dir / "accuracy.png", dpi=150)
    plt.close(fig)
    files.append("accuracy.png")

    # On free providers nothing is priced, so tokens stand in for cost.
    priced = any(s["cost_task"] > 0 for s in summary)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    for s in summary:
        x = s["cost_task"] * 100 if priced else s["tok_task"] / 1000
        ax.scatter(x, 100 * s["acc"], s=60)
        ax.annotate(s["label"], (x, 100 * s["acc"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
    ax.set_xlabel("Cost per task (US cents)" if priced else "Tokens per task (thousands)")
    ax.set_ylabel("Execution accuracy (%)")
    ax.set_title("Accuracy vs. cost" if priced else "Accuracy vs. tokens")
    fig.tight_layout()
    fig.savefig(out_dir / "cost_vs_accuracy.png", dpi=150)
    plt.close(fig)
    files.append("cost_vs_accuracy.png")
    return files


def render(rows: list[dict], run_dirs: list[Path], out: Path) -> str:
    summary = summarise(rows)
    cfg = {}
    for d in run_dirs:
        p = d / "config.json"
        if p.exists():
            cfg[d.name] = json.loads(p.read_text(encoding="utf-8"))
    md = ["# Agent–DBMS interface benchmark: results", ""]
    for name, c in cfg.items():
        md.append(f"- **{name}**: model `{c['model']}` (effort {c['effort']}), {c['n_tasks']} tasks x {c['repeats']} repeat(s), "
                  f"variant `{c['variant']}`, hints {'on' if c['evidence'] else 'off'}, max {c['max_turns']} turns")
    priced = any(s["cost_task"] > 0 for s in summary)
    cost_cols = "$/task | $/correct" if priced else "Tokens/task | Tokens/correct"
    md += ["", "## Summary", "",
           f"| Interface | n | Accuracy | 95% CI | Turns | Tool calls | SQL errors | Input tok | Output tok | {cost_cols} | Median time (s) | LLM share | Submitted |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in summary:
        costs = (f"{s['cost_task']:.4f} | {s['cost_correct']:.4f}" if priced
                 else f"{s['tok_task']:,.0f} | {s['tok_correct']:,.0f}")
        md.append(f"| {s['label']} | {s['n']} | **{100 * s['acc']:.1f}%** | {100 * s['lo']:.1f}–{100 * s['hi']:.1f} | "
                  f"{s['turns']:.1f} | {s['tool_calls']:.1f} | {s['sql_errors']:.2f} | {s['in_tok']:,.0f} | {s['out_tok']:,.0f} | "
                  f"{costs} | {s['wall_s']:.1f} | {100 * s['llm_share']:.0f}% | "
                  f"{100 * s['submitted']:.0f}% |")
    if not priced:
        md += ["", "The model was served free, so tokens per task stand in for cost."]
    if any(s["fallback"] for s in summary):
        md += ["", "Episodes answered by a fallback model after a refusal: " +
               ", ".join(f"{s['label']}: {s['fallback']}" for s in summary if s["fallback"])]

    pl = paired(rows)
    if pl:
        md += ["", "## Paired comparison (same tasks, repeat 0)", "",
               "Tasks solved by one interface but not the other; p from an exact McNemar test.", "",
               "| Pair | Tasks | Only first | Only second | p |", "|---|---|---|---|---|"] + pl

    o = sorted({r["outcome"].split(":")[0] for r in rows})
    md += ["", "## Outcomes", "", "| Interface | " + " | ".join(o) + " |", "|---|" + "---|" * len(o)]
    for label in sorted({group_key(r) for r in rows}, key=sort_key):
        c = Counter(r["outcome"].split(":")[0] for r in rows if group_key(r) == label)
        md.append(f"| {label} | " + " | ".join(str(c.get(x, 0)) for x in o) + " |")

    diffs = sorted({r["difficulty"] for r in rows if r.get("difficulty")})
    if len(diffs) > 1:
        md += ["", "## Accuracy by difficulty", "", "| Interface | " + " | ".join(diffs) + " |", "|---|" + "---|" * len(diffs)]
        for label in sorted({group_key(r) for r in rows}, key=sort_key):
            cells = []
            for d in diffs:
                g = [r for r in rows if group_key(r) == label and r["difficulty"] == d]
                cells.append(f"{100 * sum(r['correct'] for r in g) / len(g):.0f}% (n={len(g)})" if g else "-")
            md.append(f"| {label} | " + " | ".join(cells) + " |")

    tool_use: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        tool_use[group_key(r)].update(r.get("tool_counts", {}))
    md += ["", "## Tool usage (mean calls per episode)", ""]
    for label in sorted(tool_use, key=sort_key):
        n = sum(1 for r in rows if group_key(r) == label)
        md.append(f"- **{label}**: " + ", ".join(f"{k} {v / n:.2f}" for k, v in tool_use[label].most_common()))

    figs = plots(summary, out.parent)
    if figs:
        md += ["", "## Plots", ""] + [f"![{f}]({f})" for f in figs]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    rows = load(args.runs)
    if not rows:
        raise SystemExit("No finished episodes yet.")
    out = args.out or (args.runs[0] / "report.md")
    out.write_text(render(rows, args.runs, out), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
