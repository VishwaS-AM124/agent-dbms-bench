"""OpenAI-compatible backend: history conversion, response parsing, and a full episode with a fake provider."""
import asyncio
import json
import time
from types import SimpleNamespace

from openai.types.chat import ChatCompletion

from adb.agent import SUBMIT_TOOL, run_episode
from adb.llm import (OpenAICompatLLM, RateLimiter, _Block, _clean_schema, parse_completion, to_openai_messages,
                     to_openai_tools)
from adb.run import is_fatal


def completion(content=None, tool_calls=None, finish="stop", prompt=100, completion_tokens=20, cached=0):
    return ChatCompletion.model_validate({
        "id": "c1", "object": "chat.completion", "created": 0, "model": "fake-model",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens,
                  "total_tokens": prompt + completion_tokens, "prompt_tokens_details": {"cached_tokens": cached}},
    })


def call(id_, name, args):
    return {"id": id_, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_history_conversion():
    history = [
        {"role": "user", "content": "Database: x\nQuestion: how many?"},
        {"role": "assistant", "content": [_Block("text", text="Let me look."),
                                          _Block("tool_use", id="abc123def", name="run_sql", input={"sql": "SELECT 1"})]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "abc123def", "content": "1 row"},
                                     {"type": "text", "text": "This is your last turn: call submit_answer now."}]},
        {"role": "assistant", "content": [_Block("text", text="Hmm.")]},
        {"role": "user", "content": "You have not submitted an answer."},
    ]
    out = to_openai_messages("SYSTEM", history)
    assert [m["role"] for m in out] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert out[2]["content"] == "Let me look."
    assert out[2]["tool_calls"] == [call("abc123def", "run_sql", {"sql": "SELECT 1"})]
    assert out[3]["tool_call_id"] == "abc123def" and out[3]["name"] == "run_sql"
    # text after tool results is folded into the tool message (no user message right after a tool one)
    assert out[3]["content"].startswith("1 row") and "last turn" in out[3]["content"]


def test_tool_schema_conversion_keeps_property_named_title():
    schema = {"$schema": "x", "title": "Args", "type": "object",
              "properties": {"title": {"title": "Title", "type": "string"}, "sql": {"type": "string"}},
              "required": ["sql"], "additionalProperties": False}
    cleaned = _clean_schema(schema)
    assert cleaned == {"type": "object", "properties": {"title": {"type": "string"}, "sql": {"type": "string"}},
                       "required": ["sql"], "additionalProperties": False}
    tools = to_openai_tools([SUBMIT_TOOL])
    assert tools[0]["type"] == "function" and tools[0]["function"]["name"] == "submit_answer"
    assert tools[0]["function"]["parameters"]["required"] == ["sql"]


def test_parse_completion():
    r = parse_completion(completion("thinking", [call("id1", "run_sql", {"sql": "SELECT 2"})], finish="tool_calls",
                                    prompt=1000, completion_tokens=50, cached=600), latency_s=0.5)
    assert r.stop_reason == "tool_use"
    assert [b.type for b in r.content] == ["text", "tool_use"]
    assert r.content[1].input == {"sql": "SELECT 2"} and r.content[1].id == "id1"
    assert (r.input_tokens, r.cache_read_tokens, r.output_tokens) == (400, 600, 50)

    bad = completion(None, [{"id": "", "type": "function", "function": {"name": "run_sql", "arguments": "{oops"}}])
    r = parse_completion(bad)
    assert r.stop_reason == "tool_use"  # providers sometimes say "stop" with tool calls
    assert r.content[0].input == {"_invalid_arguments": "{oops"} and len(r.content[0].id) == 9

    assert parse_completion(completion(None, finish="content_filter")).stop_reason == "refusal"
    assert parse_completion(completion("done", finish="length")).stop_reason == "max_tokens"


class FakeProvider:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    async def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.replies.pop(0)


class FakeMCP:
    async def call_tool(self, name, arguments=None):
        return SimpleNamespace(content=[SimpleNamespace(text=f"ran {arguments['sql']}")], is_error=False)


def test_full_episode_through_openai_backend():
    provider = FakeProvider([
        completion("Exploring.", [call("t1", "run_sql", {"sql": "SELECT 1"})], finish="tool_calls"),
        completion("No tool call this time."),
        completion(None, [call("t2", "submit_answer", {"sql": "SELECT 42"})], finish="tool_calls"),
    ])
    llm = OpenAICompatLLM("fake-model", "", "", max_tokens=512, client=provider)
    tools = [{"name": "run_sql", "description": "run", "input_schema": {"type": "object",
                                                                       "properties": {"sql": {"type": "string"}}}}]
    ep = asyncio.run(run_episode(llm, FakeMCP(), tools, "Database: x\nQuestion: q", max_turns=5))
    assert ep.stop == "submitted" and ep.submitted_sql == "SELECT 42"
    assert ep.turns == 3 and len(ep.tool_calls) == 1 and ep.input_tokens == 300
    last = provider.requests[-1]
    assert last["model"] == "fake-model" and last["max_tokens"] == 512 and "reasoning_effort" not in last
    roles = [m["role"] for m in last["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "user"]  # ends with the nudge
    assert last["messages"][3]["content"] == "ran SELECT 1"


def test_fatal_error_classification():
    assert is_fatal("BadRequestError: 400 Your credit balance is too low")
    assert is_fatal("AuthenticationError: 401 invalid api key")
    assert is_fatal("NotFoundError: 404 model not found")
    assert is_fatal("RateLimitError: Rate limit reached on requests per day (RPD): Limit 1000")
    assert is_fatal("RateLimitError: You exceeded your current quota")
    assert not is_fatal("RateLimitError: Rate limit reached on tokens per minute (TPM)")
    assert not is_fatal("APITimeoutError: Request timed out.")
    assert not is_fatal(None)


def test_rate_limiter_spaces_requests():
    async def go():
        limiter = RateLimiter(rpm=3000)  # one request every 20 ms
        t0 = time.monotonic()
        for _ in range(4):
            await limiter.wait()
        return time.monotonic() - t0
    assert asyncio.run(go()) >= 0.055
    assert RateLimiter(0).interval == 0.0


class TooManyRequests(Exception):
    status_code = 429


class FlakyProvider(FakeProvider):
    """Returns 429 for the first `fails` requests."""

    def __init__(self, replies, fails):
        super().__init__(replies)
        self.fails = fails

    async def _create(self, **kwargs):
        if self.fails:
            self.fails -= 1
            raise TooManyRequests("429 Too Many Requests")
        return await super()._create(**kwargs)


def test_rate_limited_requests_back_off_and_recover():
    llm = OpenAICompatLLM("fake-model", "", "", max_tokens=64, rpm=600,
                          client=FlakyProvider([completion("hi")], fails=2))
    llm.backoff_s = 0.01
    r = asyncio.run(llm.create("S", [{"role": "user", "content": "q"}], []))
    assert r.content[0].text == "hi" and r.wait_s >= 0.02
    assert llm.limiter.rpm < 600  # slowed down after the 429s

    llm = OpenAICompatLLM("fake-model", "", "", max_tokens=64, client=FlakyProvider([], fails=99))
    llm.backoff_s, llm.rate_limit_retries = 0.0, 2
    try:
        asyncio.run(llm.create("S", [{"role": "user", "content": "q"}], []))
        raise AssertionError("should have raised")
    except TooManyRequests:
        pass


def test_rate_limiter_adapts():
    lim = RateLimiter(rpm=30)
    lim.throttled()
    assert lim.rpm == 20  # 30 -> 20 (interval x1.5)
    for _ in range(5):  # the same burst of 429s from concurrent episodes counts once
        lim.throttled()
    assert lim.rpm == 20
    for _ in range(200):
        lim.succeeded()
    assert abs(lim.rpm - 30) < 1e-9  # recovers, never above the configured pace
    lim.THROTTLE_WINDOW_S = 0.0  # separate congestion events do compound
    for _ in range(50):
        lim.throttled()
    assert lim.rpm == RateLimiter.MIN_RPM


class APIConnectionError(Exception):  # same class name as the SDK's, which is what _is_transient checks
    pass


class DroppingProvider(FakeProvider):
    """Raises a connection error for the first `fails` requests, like a network drop."""

    def __init__(self, replies, fails):
        super().__init__(replies)
        self.fails = fails

    async def _create(self, **kwargs):
        if self.fails:
            self.fails -= 1
            raise APIConnectionError("Connection error.")
        return await super()._create(**kwargs)


def test_network_drops_are_waited_out_without_slowing_the_run():
    llm = OpenAICompatLLM("fake-model", "", "", max_tokens=64, rpm=600,
                          client=DroppingProvider([completion("back")], fails=3))
    llm.backoff_s = 0.01
    r = asyncio.run(llm.create("S", [{"role": "user", "content": "q"}], []))
    assert r.content[0].text == "back"
    assert llm.limiter.rpm == 600  # only 429s slow the pace

    class BadRequest(Exception):
        status_code = 400
    llm = OpenAICompatLLM("fake-model", "", "", max_tokens=64, client=FakeProvider([]))

    async def bad(**kwargs):
        raise BadRequest("400")
    llm.client.chat.completions.create = bad
    try:
        asyncio.run(llm.create("S", [{"role": "user", "content": "q"}], []))
        raise AssertionError("a 400 must not be retried")
    except BadRequest:
        pass
