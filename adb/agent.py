"""One agent episode: a question, a set of MCP tools, and a turn budget.

The loop is written out by hand (rather than using an SDK tool runner) because the experiment
needs to measure every turn: tokens, model latency, each tool call and its latency, and when
the agent submits.
"""
from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from typing import Any, Protocol

from .llm import LLMResponse, block_to_dict

SYSTEM_PROMPT = """You are a data analyst agent connected to a DuckDB database through tools.

Your job: answer the user's question with ONE final DuckDB SQL query, then call submit_answer with that query.

How to work:
- You start knowing only the database name. Explore it with the available tools before writing the final query.
- Test your query with run_sql before submitting, and check that the result actually answers the question.
- Return exactly the columns the question asks for, in the order it asks for them; do not add extra columns.
- Write DuckDB SQL. Quote identifiers that contain spaces or symbols with double quotes, e.g. "Free Meal Count".
- The hint (if given) explains domain terms; follow it.
- Your turn budget is limited. Submit your best query before it runs out."""

SUBMIT_TOOL = {
    "name": "submit_answer",
    "description": "Submit the final DuckDB SQL query that answers the question. This ends the task.",
    "input_schema": {
        "type": "object",
        "properties": {"sql": {"type": "string", "description": "the final DuckDB SQL query"}},
        "required": ["sql"],
        "additionalProperties": False,
    },
}

NUDGE = "You have not submitted an answer. Call submit_answer with your final SQL query now."


class ToolClient(Protocol):
    async def call_tool(self, name: str, arguments: dict | None = None) -> Any: ...


class Model(Protocol):
    async def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse: ...


@dataclass
class ToolCall:
    turn: int
    name: str
    arguments: dict
    latency_s: float
    output_chars: int
    is_error: bool


@dataclass
class Episode:
    submitted_sql: str | None = None
    stop: str = ""  # submitted | max_turns | refusal | llm_error
    turns: int = 0
    tool_calls: list[ToolCall] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    llm_time_s: float = 0.0
    tool_time_s: float = 0.0
    wall_time_s: float = 0.0  # excludes rate-limit waits, which depend on the provider, not the interface
    rate_limit_wait_s: float = 0.0
    fallback_used: bool = False
    error: str | None = None
    transcript: list[dict] = field(default_factory=list)

    def summary(self) -> dict:
        d = asdict(self)
        d.pop("transcript")
        d["n_tool_calls"] = len(self.tool_calls)
        d["n_sql_errors"] = sum(1 for c in self.tool_calls if c.name == "run_sql" and c.is_error)
        d["tool_counts"] = {}
        for c in self.tool_calls:
            d["tool_counts"][c.name] = d["tool_counts"].get(c.name, 0) + 1
        d.pop("tool_calls")
        return d


def mcp_tools_to_claude(tools: list[Any]) -> list[dict]:
    return [{"name": t.name, "description": t.description or "", "input_schema": t.input_schema} for t in tools]


def user_prompt(db_id: str, question: str, evidence: str | None) -> str:
    text = f"Database: {db_id}\nQuestion: {question}"
    if evidence:
        text += f"\nHint: {evidence}"
    return text


def _text_of(result: Any) -> tuple[str, bool]:
    parts = [getattr(c, "text", "") for c in getattr(result, "content", []) or []]
    text = "\n".join(p for p in parts if p)
    is_error = bool(getattr(result, "is_error", False)) or text.startswith("Error")
    return text, is_error


async def run_episode(model: Model, mcp: ToolClient, tools: list[dict], prompt: str, max_turns: int) -> Episode:
    ep = Episode()
    t_start = time.perf_counter()
    all_tools = tools + [SUBMIT_TOOL]
    messages: list[dict] = [{"role": "user", "content": prompt}]
    nudged = False
    try:
        for turn in range(1, max_turns + 1):
            ep.turns = turn
            resp = await model.create(SYSTEM_PROMPT, messages, all_tools)
            ep.input_tokens += resp.input_tokens
            ep.output_tokens += resp.output_tokens
            ep.cache_write_tokens += resp.cache_write_tokens
            ep.cache_read_tokens += resp.cache_read_tokens
            ep.llm_time_s += resp.latency_s
            ep.rate_limit_wait_s += resp.wait_s
            ep.fallback_used |= resp.fallback_used
            messages.append({"role": "assistant", "content": resp.content})
            ep.transcript.append({"role": "assistant", "turn": turn, "stop_reason": resp.stop_reason,
                                  "content": [block_to_dict(b) for b in resp.content]})
            if resp.stop_reason == "refusal":
                ep.stop = "refusal"
                break
            uses = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not uses:
                if nudged:
                    ep.stop = "no_submission"
                    break
                nudged = True
                messages.append({"role": "user", "content": NUDGE})
                ep.transcript.append({"role": "user", "turn": turn, "content": NUDGE})
                continue
            results = []
            for u in uses:
                if u.name == "submit_answer":
                    ep.submitted_sql = (u.input or {}).get("sql", "")
                    results.append({"type": "tool_result", "tool_use_id": u.id, "content": "Submitted."})
                    continue
                t0 = time.perf_counter()
                try:
                    r = await mcp.call_tool(u.name, dict(u.input or {}))
                    text, is_error = _text_of(r)
                except Exception as e:  # transport problems surface to the model as tool errors
                    text, is_error = f"Error: tool call failed: {e}", True
                dt = time.perf_counter() - t0
                ep.tool_time_s += dt
                ep.tool_calls.append(ToolCall(turn, u.name, dict(u.input or {}), dt, len(text), is_error))
                block = {"type": "tool_result", "tool_use_id": u.id, "content": text or "(empty)"}
                if is_error:
                    block["is_error"] = True
                results.append(block)
            if ep.submitted_sql is not None:
                ep.stop = "submitted"
                break
            if turn == max_turns - 1:
                results.append({"type": "text", "text": "This is your last turn: call submit_answer now."})
            messages.append({"role": "user", "content": results})
            ep.transcript.append({"role": "user", "turn": turn, "content": results})
        else:
            ep.stop = "max_turns"
    except Exception as e:  # API failure: record and move on, the run can be resumed
        ep.stop = "llm_error"
        ep.error = f"{type(e).__name__}: {e}"
    ep.wall_time_s = time.perf_counter() - t_start - ep.rate_limit_wait_s
    return ep
