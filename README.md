# Agent–DBMS Interface Benchmark

**Question.** When an LLM agent answers questions over a database, how much does the *interface*
the database exposes matter, independent of the model? A DBMS built for agents could offer more
than "run this SQL string": schema discovery, value lookup, join-path hints, and error messages
that diagnose instead of just reporting. This benchmark measures what each of those buys, in
accuracy, turns, failed queries and tokens.

The agent answers [BIRD](https://bird-bench.github.io/) Mini-Dev questions over DuckDB copies of the BIRD databases. The database is served over
[MCP](https://modelcontextprotocol.io) in one of four interfaces. The model is pluggable: any
OpenAI-compatible endpoint (by default NVIDIA's `nemotron-3.5-super-vl-120b-a12b` on its free API
catalog) or Claude through the Anthropic API.

**Headline result** (102 paired BIRD tasks, one model): adding schema-discovery tools cut the
agent's turns by 30% and tool calls by 42% (p < 0.001), and accuracy rose from 67.6% to 77.5%
(p = 0.10) at a similar token cost per correct answer. Diagnostic error feedback on its own
changed little. Details in [Results](#results).

| Interface | Tools | What changes |
|---|---|---|
| `sql` | `run_sql` | Baseline: raw DuckDB results and raw error text. |
| `discovery` | `run_sql`, `list_tables`, `describe_table`, `search_schema`, `search_values`, `join_hints` | The agent can explore schema, documentation and data values without writing SQL for it. |
| `feedback` | `run_sql` (diagnosing), `explain_query` | Errors and suspicious results come with a diagnosis: the closest existing column or table, "this column lives in table X, join it", values that never occur in the data plus the nearest ones, the WHERE condition that empties the result, aggregates over zero rows, DuckDB equivalents of SQLite habits, cross-product warnings from the plan. |
| `full` | all of the above | |

The agent starts each episode knowing only the database name and the question (plus BIRD's
hint, unless `--no-evidence`). The system prompt, model, effort, turn limit and row limit are
identical across interfaces. Only the tools differ.

**Fairness by construction.** Column documentation, foreign keys and value profiles are also
stored as DuckDB `COMMENT`s, so an agent on the `sql` interface *can* reach the same information
(`duckdb_columns()`, `information_schema`). The interfaces differ in how information is exposed,
not whether it exists.

**Two schema variants.** `plain` keeps BIRD's column names. `opaque` renames every column to
`c1..cN` and keeps only the documentation, which simulates the undocumented, cryptically named
schemas found in enterprise warehouses and separates "the model guessed from the name" from
"the interface helped it find the column".

## What is measured

Per episode: correctness (BIRD execution accuracy: result-set comparison against the gold
query's result on the original SQLite database), turns, tool calls by tool, failed SQL calls,
input/output/cache tokens, cost, wall time split into LLM time and tool time, and why it stopped
(submitted, turn limit, refusal, no submission). Full transcripts are saved.

The report (`python -m adb.report`) gives accuracy with Wilson 95% intervals, **paired**
comparisons between interfaces (same questions; exact McNemar test), outcome breakdowns
(wrong rows, wrong columns, empty result, SQL error by type, timeout), accuracy by difficulty,
tool usage, and cost-vs-accuracy and accuracy plots.

## Data and conversion fidelity

- 500 BIRD Mini-Dev questions over 11 databases (8 simple, 32 moderate, 460 challenging in the
  2026 revision of the question file).
- `adb.convert` converts each SQLite database to DuckDB. It infers real column types from
  the stored values: SQLite's declared types are unreliable. It also loads BIRD's column
  descriptions, adds foreign keys, and profiles every column.
- `adb.validate` transpiles each gold query to DuckDB (sqlglot) and compares the result with the
  SQLite gold result: **417 of 500 (83.4%) agree**. The rest are dialect gaps in the *gold SQL*,
  not lost data. Most come from comparing TEXT columns with numbers, which relies on SQLite's
  loose typing (`CDSCode = 01100170109835`, `RNP` holding `'negative'`), plus `strftime('%s')`
  and string functions applied to columns that are now real DATEs. Use `--validated-only` to run
  only on the 417 questions that are provably answerable on DuckDB.

## Setup

Python 3.11+.

```bash
uv venv && uv pip install -r requirements.txt      # or: python -m venv .venv && pip install -r requirements.txt
cp .env.example .env                               # then edit DATA_DIR (keep it outside OneDrive/Dropbox)
```

**Model provider** (only needed for real runs, not for tests or the mock agent). Set `PROVIDER`
in `.env` and paste the key into `LLM_API_KEY`:

| `PROVIDER` | Cost | Limits (December 2026; they change often) | Key |
|---|---|---|---|
| `nvidia` (default) | free | unpublished per-model rate limit that varies with load (35 requests/min drew 429s; the run starts at 20 and adapts). After roughly 1,000 requests a model was throttled to 3–7 requests/min for hours while other models stayed fast. For development and testing | [build.nvidia.com](https://build.nvidia.com) → Get API Key |
| `groq` | free tier | about 100 requests and 200K tokens per day per model | [console.groq.com/keys](https://console.groq.com/keys) |
| `gemini` | free tier | low daily caps; see AI Studio's rate-limit page | [aistudio.google.com/apikey](https://aistudio.google.com/apikey) |
| `openrouter` | free models | 50 requests/day on `:free` models | [openrouter.ai/keys](https://openrouter.ai/keys) |
| `custom` | | any OpenAI-compatible endpoint (`LLM_BASE_URL`, `MODEL`), e.g. a local Ollama | |
| `claude` | paid | | `ant auth login`, or `ANTHROPIC_API_KEY` |

A pilot is about 500 requests and 3–5M tokens; the full study about 10,000 requests. Only the
`nvidia` tier fits that without waiting days for daily quotas to reset. The run paces itself to
`LLM_RPM` (a preset per provider), the client retries rate-limited requests with backoff, and a
run stops on errors that retrying won't fix (bad key, unknown model, exhausted daily quota, no
credit); rerunning the same command then continues where it stopped. Network drops and server
errors are waited out with backoff (up to about 8 minutes) before an episode is given up.

## Running

```bash
python -m adb.download              # BIRD Mini-Dev questions + 11 SQLite databases (~800 MB zip)
python -m adb.convert               # -> DuckDB, plain and opaque variants
python -m adb.validate              # gold-SQL fidelity check (writes validation_plain.jsonl)

# end-to-end check without any API calls (a scripted agent that replays the gold SQL):
python -m adb.run --name smoke --llm mock --n 30 --validated-only --interfaces sql,discovery,feedback,full

# the runs reported below
python -m adb.run --name pilot --n 40 --validated-only --interfaces sql,full
python -m adb.run --name main --n 104 --validated-only --interfaces sql,full --concurrency 4
python -m adb.run --name main --n 104 --validated-only --interfaces discovery,feedback --concurrency 4
python -m adb.report results/main

# not run yet: opaque column names
python -m adb.run --name opaque --variant opaque --n 104 --validated-only --interfaces sql,full
```

`--n` draws a sample stratified by database (seed 0); `--n 104` yields 102 questions after
rounding per database. Runs are resumable: rerunning the same `--name` skips finished episodes,
and episodes that failed on API errors are retried. Useful flags: `--dbs`, `--difficulty`,
`--no-evidence`, `--max-turns`, `--concurrency`, `--seed`, `--repeats`.

**Cost.** On the free providers the runs cost nothing; only the rate limits matter. With
`PROVIDER=claude` and `claude-opus-5-5` at `EFFORT=medium`, expect roughly $0.10–0.20 per episode,
depending on how many turns the agent takes; the report prints the measured number. A 40-question
pilot on two interfaces (80 episodes) is therefore about $10–15, and all 417 validated questions
× 4 interfaces about $200–250. `MODEL=claude-haiku-5-5` costs about 40× less per token and is a
good way to check the pipeline on real model behaviour first. Prompt caching is on (top-level
`cache_control`), and tool definitions plus the system prompt are identical within an
interface, so most turns read the prefix from cache. Mock runs report synthetic token counts
priced at the configured model's rates, for testing the report only.

## Using an interface from Claude Code or another MCP client

```bash
claude mcp add bird-schools -- <path-to-venv-python> -m adb.server --db-id california_schools --interface full
```

## Implementation notes

- `adb/agent.py`: a manual agent loop (not the SDK tool runner), so every turn can be timed
  and counted. The history is kept in the Messages API shape (content blocks, `tool_use`,
  `tool_result`).
- `adb/llm.py`: the model clients. `OpenAICompatLLM` converts that history to chat-completions
  messages and back, cleans tool schemas, and paces requests with a shared rate limiter.
  `ClaudeLLM` uses adaptive thinking with explicit `effort` and appends `response.content`
  unchanged, so thinking blocks round-trip; a refusal fallback is optional and flagged per
  episode.
- With either client, agents submit answers via a `submit_answer` tool and get one nudge if
  they reply without tools.
- `adb/tools.py`: the diagnoses. Examples: unknown-column errors search the other tables and
  the documentation; an empty result is re-run with one WHERE conjunct dropped at a time to
  find the culprit, and its string literals are checked against the data (Jaro–Winkler closest
  values); plans are scanned for cross products.
- `adb/db.py`: read-only DuckDB, external access disabled, configuration locked, per-query
  timeout via `interrupt()`, memory and thread limits.
- `adb/evaluate.py`: BIRD execution accuracy (set comparison) with numeric normalisation; gold
  results come from SQLite and are cached.
- Tests: `python -m pytest` (27 tests, ~15 s) build a small synthetic BIRD-style database and
  exercise conversion, every tool, scoring, the mock agent end to end over MCP, the runner and
  report, and the OpenAI-compatible client against a scripted fake provider (history
  conversion, rate limiting, retries on 429s and network drops).

## Results

**Setup.** Model `nvidia/nemotron-3.5-super-vl-120b-a12b` (NVIDIA API catalog, default reasoning
effort), BIRD hints on, 15-turn limit, 20-row result limit, December 2026. 102 questions sampled
from the 417 validated ones, stratified by database (97 challenging, 4 moderate, 1 simple). Every
interface answered every question once, so all comparisons are paired.

| Interface | Accuracy (95% CI) | Turns | Tool calls | Failed SQL calls | Tokens/task | Tokens/correct | Median time |
|---|---|---|---|---|---|---|---|
| `sql` | 67.6% (58.1–75.9) | 8.8 | 11.6 | 0.17 | 21.6K | 31.9K | 35 s |
| `discovery` | 74.5% (65.3–82.0) | 6.6 | 7.3 | 0.06 | 25.8K | 34.7K | 31 s |
| `feedback` | 72.5% (63.2–80.3) | 8.5 | 11.4 | 0.19 | 23.6K | 32.6K | 39 s |
| `full` | **77.5%** (68.4–84.5) | **6.1** | **6.8** | **0.05** | 23.3K | **30.0K** | **30 s** |

Paired against `sql` (tasks solved by only one side; exact McNemar test for accuracy, sign test
for the per-task counts):

| vs `sql` | Accuracy: only `sql` / only other | p | Turns: fewer / more | p | Tokens per task |
|---|---|---|---|---|---|
| `discovery` | 11 / 18 | 0.27 | 66 / 17 | < 0.001 | +20% (p = 0.013) |
| `feedback` | 10 / 15 | 0.42 | 39 / 34 | 0.64 | +10% (p = 0.013) |
| `full` | 10 / 20 | 0.10 | 74 / 10 | < 0.001 | +8% (p = 0.28) |

**What it shows.**

- **Discovery tools drive the efficiency gain.** With them the agent lists the tables, describes
  about two of them and then writes its query, instead of probing with raw SQL: `run_sql` calls
  drop from 11.6 to 3.4 per task with `full`. Feedback alone leaves turns unchanged.
- **Accuracy rises with richer interfaces, but not significantly at this sample size.** The
  order is `sql` < `feedback` < `discovery` < `full`; the largest gap (+9.8 points) has p = 0.10.
  Episodes lost to the turn limit or a failing final query fall from 6 (`sql`) to 0 (`full`).
- **Feedback has little to act on with this model.** Failed SQL calls were rare (0.17 per task
  on `sql`), so diagnosed errors seldom came into play. Weaker models or opaque schemas, where
  more queries fail, are where it should matter.
- **Tokens.** Schema descriptions are long, so `discovery` spends 20% more tokens per task. For
  `full`, which needs the fewest turns, the overhead is 8% (not significant), and per correct
  answer it is the cheapest interface.

**Error analysis.** All 110 wrong answers were re-executed and compared with the gold results,
and the near-misses, the 8 questions every interface missed and all failing final queries were
read by hand. None traced back to the harness (engine differences, scoring or conversion).
Typical model errors: double counting through a table that stores each bond in both directions,
counting appearances instead of distinct entities, extra columns despite the prompt, and missing
placeholder values such as `'-'` meaning "no race". In 6 of the 10 tasks only `sql` solved,
`full` ran its query just once before submitting: the richer interface makes the agent confident
sooner, and it verifies less.

**Limits.** One model, one run per task, 102 tasks (confidence intervals of about ±9 points),
almost all of them "challenging". The opaque-schema variant has not been run yet.

Raw data: [results/main/report.md](results/main/report.md), per-episode records in
`results/main/episodes.jsonl` and full transcripts in `results/main/transcripts/`. The episodes
file also holds runs from earlier, larger configurations and API failures that were retried; the
report keeps only the 102 questions listed in `results/main/config.json`. The 40-question pilot
(`sql` vs `full`) is in [results/pilot/](results/pilot/report.md).

## Layout

```
adb/        config, download, convert, validate, db, catalog, tools, server (MCP), llm, agent,
            dataset, evaluate, run, report, demo
tests/      pytest suite (uses a generated demo database, no downloads)
results/    the main study and the pilot: reports, plots, episodes, transcripts
```

Related: [vecengine](https://github.com/VishwaS-AM124/vecengine), a vectorized SQL engine in Rust
whose EXPLAIN ANALYZE is exposed to agents over MCP.

## License

The code is released under the [MIT License](LICENSE). BIRD questions and data that appear in
`results/` (for example in the transcripts) remain under the BIRD benchmark's own license.
