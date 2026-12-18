"""Settings, loaded from `.env` (see `.env.example`)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent

# The four interfaces under test. Every interface has `run_sql`; they differ in the
# extra tools and in how much `run_sql` says about errors and results.
INTERFACES = {
    "sql": "SQL only: run_sql returns rows or DuckDB's raw error message",
    "discovery": "SQL + data-discovery tools (tables, column profiles, schema/value search, join hints)",
    "feedback": "SQL + informative execution feedback (diagnosed errors, empty-result analysis, explain)",
    "full": "discovery tools + execution feedback",
}

# USD per million tokens: input, output, cache read. Cache writes (5 min) cost 1.25x input.
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10),
    "claude-haiku-5-5": (0.10, 0.50, 0.01),
    "claude-fable-5-2": (8.00, 40.00, 0.20),
}

# OpenAI-compatible providers: base URL, default model, and the requests per minute the run is
# paced to (a little under the provider's limit). Free tiers change often (December 2026: NVIDIA's
# API catalog is rate-limited, unpublished and load-dependent; 35 RPM drew 429s, so the run
# starts at 20 and adapts; Groq, Gemini and OpenRouter have
# low daily caps; Mistral's free API access is unconfirmed). Override with MODEL / LLM_RPM in .env.
PROVIDERS = {
    "nvidia": ("https://integrate.api.nvidia.com/v1", "nvidia/nemotron-3.5-super-vl-120b-a12b", 20),
    "mistral": ("https://api.mistral.ai/v1", "mistral-large-latest", 50),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-120b", 25),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash", 8),
    "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-oss-120b:free", 15),
}

# Models that accept server-side refusal fallbacks (`fallbacks="default"`).
FALLBACK_MODELS = {"claude-fable-5-2", "claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


def load_env() -> None:
    load_dotenv(ROOT / ".env", override=False)
    # An empty ANTHROPIC_API_KEY would shadow an `ant auth login` profile, so drop it.
    if os.environ.get("ANTHROPIC_API_KEY", None) == "":
        del os.environ["ANTHROPIC_API_KEY"]


def _path(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


@dataclass
class Settings:
    data_dir: Path
    model: str
    effort: str
    max_turns: int
    max_tokens: int
    query_timeout_s: float
    max_rows: int
    refusal_fallback: bool
    price_in: float
    price_out: float
    price_cache_read: float
    provider: str = "claude"  # claude | nvidia | mistral | groq | gemini | openrouter | custom
    base_url: str = ""  # OpenAI-compatible providers only
    api_key: str = ""  # LLM_API_KEY, OpenAI-compatible providers only
    rpm: float = 0.0  # requests per minute the run is paced to (0: no pacing)
    reasoning_effort: str = ""  # sent as reasoning_effort when set (OpenAI-compatible providers)

    @classmethod
    def from_env(cls) -> "Settings":
        load_env()
        provider = (os.environ.get("PROVIDER") or "claude").strip().lower()
        base_url, default_model, default_rpm = PROVIDERS.get(provider, ("", "", 0))
        if provider == "claude":
            default_model = "claude-opus-5-5"
        model = (os.environ.get("MODEL") or "").strip() or default_model
        p_in, p_out, p_cr = PRICES.get(model, (0.0, 0.0, 0.0))
        reasoning_effort = (os.environ.get("LLM_REASONING_EFFORT") or "").strip()
        return cls(
            data_dir=_path(os.environ.get("DATA_DIR", "./data")),
            model=model,
            effort=(os.environ.get("EFFORT") or "medium").strip() if provider == "claude"
            else (reasoning_effort or "default"),
            max_turns=int(os.environ.get("MAX_TURNS", "15")),
            max_tokens=int(os.environ.get("MAX_TOKENS", "16000")),
            query_timeout_s=float(os.environ.get("QUERY_TIMEOUT_S", "20")),
            max_rows=int(os.environ.get("MAX_ROWS", "20")),
            refusal_fallback=os.environ.get("REFUSAL_FALLBACK", "default").strip().lower() != "off",
            price_in=float(os.environ.get("PRICE_INPUT_PER_MTOK") or p_in),
            price_out=float(os.environ.get("PRICE_OUTPUT_PER_MTOK") or p_out),
            price_cache_read=float(os.environ.get("PRICE_CACHE_READ_PER_MTOK") or p_cr),
            provider=provider,
            base_url=(os.environ.get("LLM_BASE_URL") or "").strip() or base_url,
            api_key=(os.environ.get("LLM_API_KEY") or "").strip(),
            rpm=float(os.environ.get("LLM_RPM") or default_rpm),
            reasoning_effort=reasoning_effort,
        )

    def check_llm(self) -> None:
        """Fail early, with a useful message, if the model settings can't work."""
        known = ["claude", "custom", *PROVIDERS]
        if self.provider not in known:
            raise SystemExit(f"PROVIDER={self.provider!r} is not one of: {', '.join(known)}")
        if self.provider == "claude":
            return
        if not self.api_key or self.api_key.startswith("<"):
            raise SystemExit(f"PROVIDER={self.provider} needs LLM_API_KEY in .env (see .env.example).")
        if not self.base_url:
            raise SystemExit("PROVIDER=custom needs LLM_BASE_URL (an OpenAI-compatible endpoint) in .env.")
        if not self.model:
            raise SystemExit("PROVIDER=custom needs MODEL in .env.")
        if self.model.startswith("claude-"):
            raise SystemExit(f"MODEL={self.model} is a Claude model but PROVIDER={self.provider}. "
                             f"Leave MODEL empty for the provider's default, or name one of its models.")

    def cost_usd(self, inp: int, out: int, cache_write: int, cache_read: int) -> float:
        return (inp * self.price_in + out * self.price_out + cache_write * self.price_in * 1.25
                + cache_read * self.price_cache_read) / 1e6


class Paths:
    """Layout of DATA_DIR."""

    def __init__(self, data_dir: Path):
        self.root = data_dir
        self.bird = data_dir / "bird"
        self.questions = self.bird / "mini_dev_sqlite.jsonl"
        self.sqlite_dir = self.bird / "sqlite"
        self.gold = data_dir / "gold"

    def sqlite(self, db_id: str) -> Path:
        return self.sqlite_dir / db_id / f"{db_id}.sqlite"

    def descriptions(self, db_id: str) -> Path:
        return self.sqlite_dir / db_id / "database_description"

    def duckdb(self, db_id: str, variant: str = "plain") -> Path:
        return self.root / "duckdb" / variant / f"{db_id}.duckdb"

    def meta(self, db_id: str, variant: str = "plain") -> Path:
        return self.root / "meta" / variant / f"{db_id}.json"
