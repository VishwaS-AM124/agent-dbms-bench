"""Model clients for the agent loop.

- ClaudeLLM: Claude via the Messages API.
- OpenAICompatLLM: any OpenAI-compatible chat-completions endpoint (Mistral, Groq, Gemini,
  OpenRouter, ...), which is how the free tiers are reached.
- MockLLM: an offline stand-in for tests.

The agent loop keeps its history in the Messages API shape (content blocks, tool_use /
tool_result); OpenAICompatLLM converts it on the way out and converts replies back.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import sqlglot

from .config import FALLBACK_MODELS, Settings


@dataclass
class LLMResponse:
    content: list[Any]  # content blocks; appended to the history unchanged
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0
    cache_write_tokens: int = 0
    cache_read_tokens: int = 0
    latency_s: float = 0.0
    wait_s: float = 0.0  # time spent pacing or backing off from rate limits (not model time)
    fallback_used: bool = False
    model: str = ""


def block_to_dict(b: Any) -> dict:
    if isinstance(b, dict):
        return b
    if hasattr(b, "model_dump"):
        return b.model_dump(mode="json", exclude_none=True)
    return {k: v for k, v in vars(b).items() if not k.startswith("_")}


class ClaudeLLM:
    """Claude via the Messages API.

    - The whole history is re-sent every turn (append-only), with automatic prompt caching,
      so each turn re-reads earlier turns from the cache.
    - Thinking is adaptive (always on for current models); `EFFORT` sets its depth.
    - On models that support it, refusals are retried server-side with `fallbacks="default"`;
      such episodes are flagged (`fallback_used`) because another model answered.
    """

    def __init__(self, settings: Settings):
        import anthropic  # imported lazily so tests run without credentials

        self.s = settings
        self.client = anthropic.AsyncAnthropic()

    async def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        kwargs = dict(
            model=self.s.model,
            max_tokens=self.s.max_tokens,
            system=system,
            messages=messages,
            tools=tools,
            cache_control={"type": "ephemeral"},
            output_config={"effort": self.s.effort},
        )
        t0 = time.perf_counter()
        if self.s.refusal_fallback and self.s.model in FALLBACK_MODELS:
            resp = await self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = await self.client.messages.create(**kwargs)
        latency = time.perf_counter() - t0
        u = resp.usage
        iterations = getattr(u, "iterations", None) or []
        return LLMResponse(
            content=list(resp.content),
            stop_reason=resp.stop_reason or "",
            input_tokens=u.input_tokens or 0,
            output_tokens=u.output_tokens or 0,
            cache_write_tokens=u.cache_creation_input_tokens or 0,
            cache_read_tokens=u.cache_read_input_tokens or 0,
            latency_s=latency,
            fallback_used=any(getattr(it, "type", "") == "fallback_message" for it in iterations),
            model=getattr(resp, "model", self.s.model),
        )


@dataclass
class _Block:
    type: str
    text: str = ""
    id: str = ""
    name: str = ""
    input: dict = field(default_factory=dict)


# --------------------------------------------------- OpenAI-compatible endpoints

class RateLimiter:
    """Spaces out request starts so a provider's requests-per-minute limit isn't hit.

    Shared by every episode in the run, so the limit holds across concurrent episodes. Some
    providers (NVIDIA) don't publish their limit or send rate-limit headers, so the pace adapts:
    a 429 slows it down by a third, and each success speeds it up by 3%, never past `rpm`.
    Concurrent episodes tend to hit the same 429 together, so 429s within one
    `THROTTLE_WINDOW_S` count as a single slowdown (otherwise six of them would compound to
    a 10x slowdown that takes many minutes to recover from).
    """

    MIN_RPM = 3.0
    THROTTLE_WINDOW_S = 10.0

    def __init__(self, rpm: float):
        self.base = 60.0 / rpm if rpm and rpm > 0 else 0.0
        self.interval = self.base
        self.next_at = 0.0
        self.last_throttle = float("-inf")
        self.lock = asyncio.Lock()

    async def wait(self) -> None:
        if not self.interval:
            return
        async with self.lock:
            now = time.monotonic()
            delay = self.next_at - now
            self.next_at = max(now, self.next_at) + self.interval
        if delay > 0:
            await asyncio.sleep(delay)

    def throttled(self) -> None:
        now = time.monotonic()
        if now - self.last_throttle < self.THROTTLE_WINDOW_S:
            return
        self.last_throttle = now
        self.interval = min(max(self.interval * 1.5, 60.0 / 20), 60.0 / self.MIN_RPM)

    def succeeded(self) -> None:
        self.interval = max(self.base, self.interval * 0.97)

    @property
    def rpm(self) -> float:
        return 60.0 / self.interval if self.interval else float("inf")


def _clean_schema(schema: Any, in_properties: bool = False) -> Any:
    """Drop JSON-Schema keys that some providers reject ($schema) or that only add noise (title)."""
    if isinstance(schema, dict):
        out = {}
        for k, v in schema.items():
            if not in_properties and k in ("$schema", "title"):
                continue
            out[k] = _clean_schema(v, in_properties=(k == "properties" and not in_properties))
        return out
    if isinstance(schema, list):
        return [_clean_schema(v) for v in schema]
    return schema


def to_openai_tools(tools: list[dict]) -> list[dict]:
    return [{"type": "function",
             "function": {"name": t["name"], "description": t.get("description", ""),
                          "parameters": _clean_schema(t["input_schema"])}}
            for t in tools]


def to_openai_messages(system: str, messages: list[dict]) -> list[dict]:
    """Messages-API-shaped history -> chat-completions messages."""
    out: list[dict] = [{"role": "system", "content": system}]
    tool_names: dict[str, str] = {}
    for m in messages:
        content = m["content"]
        if m["role"] == "assistant":
            blocks = [block_to_dict(b) for b in content] if isinstance(content, list) else \
                [{"type": "text", "text": str(content)}]
            text = "\n".join(b["text"] for b in blocks if b.get("type") == "text" and b.get("text"))
            calls = []
            for b in blocks:
                if b.get("type") == "tool_use":
                    tool_names[b["id"]] = b["name"]
                    calls.append({"id": b["id"], "type": "function",
                                  "function": {"name": b["name"], "arguments": json.dumps(b.get("input") or {})}})
            msg: dict = {"role": "assistant", "content": text or ("" if calls else "(no response)")}
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        elif isinstance(content, str):
            out.append({"role": "user", "content": content})
        else:
            extra = []
            for b in map(block_to_dict, content):
                if b.get("type") == "tool_result":
                    out.append({"role": "tool", "tool_call_id": b["tool_use_id"],
                                "name": tool_names.get(b["tool_use_id"], ""), "content": str(b.get("content", ""))})
                elif b.get("type") == "text":
                    extra.append(b["text"])
            if extra:
                if out[-1]["role"] == "tool":
                    # Some providers (Mistral) reject a user message directly after tool results.
                    out[-1]["content"] += "\n\n" + "\n".join(extra)
                else:
                    out.append({"role": "user", "content": "\n".join(extra)})
    return out


_FINISH = {"tool_calls": "tool_use", "stop": "end_turn", "length": "max_tokens", "content_filter": "refusal"}


def _message_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts = []  # some providers return a list of chunks (text, thinking, ...)
    for c in content:
        c = block_to_dict(c)
        if c.get("type") == "text" and c.get("text"):
            parts.append(c["text"])
    return "\n".join(parts)


def parse_completion(resp: Any, latency_s: float = 0.0) -> LLMResponse:
    """Chat-completions response -> LLMResponse with Messages-API-shaped blocks."""
    choice = resp.choices[0]
    msg = choice.message
    blocks: list[_Block] = []
    text = _message_text(msg.content)
    if text:
        blocks.append(_Block("text", text=text))
    for tc in msg.tool_calls or []:
        fn = getattr(tc, "function", None)
        if fn is None:
            continue
        try:
            args = json.loads(fn.arguments or "{}")
        except json.JSONDecodeError:
            args = None
        if not isinstance(args, dict):  # surfaces to the model as a tool error
            args = {"_invalid_arguments": fn.arguments}
        # Mistral wants 9-character alphanumeric ids; others accept anything.
        blocks.append(_Block("tool_use", id=tc.id or uuid.uuid4().hex[:9], name=fn.name, input=args))
    if any(b.type == "tool_use" for b in blocks):
        stop = "tool_use"
    else:
        stop = _FINISH.get(choice.finish_reason or "", choice.finish_reason or "")
    u = resp.usage
    prompt = (u.prompt_tokens or 0) if u else 0
    cached = (getattr(getattr(u, "prompt_tokens_details", None), "cached_tokens", 0) or 0) if u else 0
    return LLMResponse(content=blocks, stop_reason=stop, input_tokens=prompt - cached,
                       output_tokens=(u.completion_tokens or 0) if u else 0, cache_read_tokens=cached,
                       latency_s=latency_s, model=getattr(resp, "model", "") or "")


def _is_rate_limit(e: Exception) -> bool:
    return getattr(e, "status_code", None) == 429


def _is_transient(e: Exception) -> bool:
    """Network drops, timeouts and 5xx: worth waiting out rather than failing the episode."""
    if type(e).__name__ in ("APIConnectionError", "APITimeoutError"):
        return True
    status = getattr(e, "status_code", None)
    return isinstance(status, int) and status >= 500


class OpenAICompatLLM:
    """Any OpenAI-compatible chat-completions endpoint (the free tiers: NVIDIA, Groq, Gemini, ...).

    The RateLimiter keeps the run under the provider's requests-per-minute limit. The SDK
    retries 5xx, connection errors and brief 429s quickly; whatever outlasts those (a 429, a
    network drop of a few minutes, an overloaded server) is retried here with long backoff
    (15 s doubling to 2 min, `rate_limit_retries` times, about 8 minutes in all). Only 429s
    slow the whole run down.
    """

    rate_limit_retries = 6
    backoff_s = 15.0
    max_backoff_s = 120.0

    def __init__(self, model: str, base_url: str, api_key: str, max_tokens: int, rpm: float = 0,
                 reasoning_effort: str | None = None, client: Any = None):
        if client is None:
            import openai  # imported lazily so tests and Claude runs don't need it

            client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key, max_retries=3, timeout=180)
        self.client = client
        self.model = model
        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort or None
        self.limiter = RateLimiter(rpm)

    @classmethod
    def from_settings(cls, s: Settings) -> "OpenAICompatLLM":
        return cls(s.model, s.base_url, s.api_key, s.max_tokens, s.rpm, s.reasoning_effort)

    async def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        kwargs: dict = dict(model=self.model, messages=to_openai_messages(system, messages),
                            tools=to_openai_tools(tools), max_tokens=self.max_tokens)
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        waited = 0.0
        for attempt in range(self.rate_limit_retries + 1):
            t_wait = time.perf_counter()
            await self.limiter.wait()
            t0 = time.perf_counter()
            waited += t0 - t_wait
            try:
                resp = await self.client.chat.completions.create(**kwargs)
            except Exception as e:
                if not (_is_rate_limit(e) or _is_transient(e)) or attempt == self.rate_limit_retries:
                    raise
                if _is_rate_limit(e):
                    self.limiter.throttled()
                pause = min(self.backoff_s * 2 ** attempt, self.max_backoff_s)
                await asyncio.sleep(pause)
                waited += time.perf_counter() - t0
                continue
            self.limiter.succeeded()
            r = parse_completion(resp, time.perf_counter() - t0)
            r.wait_s = waited
            return r
        raise AssertionError("unreachable")


# ----------------------------------------------------------------- offline mock


class MockLLM:
    """Deterministic stand-in used by tests and `--llm mock`.

    It looks at the schema once, runs the gold SQL (transpiled from SQLite to DuckDB with
    sqlglot), and submits it. It measures the plumbing and the SQLite->DuckDB dialect gap;
    it says nothing about how a real model uses the interfaces.
    """

    def __init__(self, gold_sql_by_question: dict[str, str]):
        self.gold = gold_sql_by_question
        self.calls = 0

    @staticmethod
    def transpile(sql: str) -> str:
        try:
            return sqlglot.transpile(sql, read="sqlite", write="duckdb")[0]
        except Exception:
            return sql

    async def create(self, system: str, messages: list[dict], tools: list[dict]) -> LLMResponse:
        self.calls += 1
        question = messages[0]["content"]
        gold = next((sql for q, sql in self.gold.items() if q in question), "SELECT 1")
        sql = self.transpile(gold)
        n_assistant = sum(1 for m in messages if m["role"] == "assistant")
        names = {t["name"] for t in tools}
        if n_assistant == 0:
            if "list_tables" in names:
                call = _Block("tool_use", id=f"toolu_mock_{self.calls}", name="list_tables", input={})
            else:
                call = _Block("tool_use", id=f"toolu_mock_{self.calls}", name="run_sql",
                              input={"sql": "SELECT table_name FROM information_schema.tables"})
        elif n_assistant == 1:
            call = _Block("tool_use", id=f"toolu_mock_{self.calls}", name="run_sql", input={"sql": sql})
        else:
            call = _Block("tool_use", id=f"toolu_mock_{self.calls}", name="submit_answer", input={"sql": sql})
        text = json.dumps(messages, default=str)
        return LLMResponse(content=[_Block("text", text="Working on it."), call], stop_reason="tool_use",
                           input_tokens=len(text) // 4, output_tokens=40, latency_s=0.0, model="mock")
