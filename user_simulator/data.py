"""Shared runtime pieces: the persona record, the LLM client, and the paths.

Everything else in the package imports from here, so this module holds the
resolved environment configuration and nothing that depends on the pipeline.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import tiktoken
from dotenv import load_dotenv
from openai import AsyncOpenAI

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")
API_URL = os.getenv("OPENAI_BASE_URL") or "https://api.openai.com/v1"
API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("MODEL_NAME") or "gpt-4o-mini"
SIM_MODEL = os.getenv("SIM_MODEL") or MODEL
OUT_DIR = ROOT / "output"
ENC = tiktoken.get_encoding("cl100k_base")


@dataclass
class Persona:
    id: str
    attributes: dict = field(default_factory=dict)
    summary: str = ""
    metadata: dict = field(default_factory=dict)

    @property
    def refined_summary(self) -> str:
        return self.metadata.get("refined_summary", "") or self.summary

    @property
    def behavioral_metadata(self) -> dict:
        return self.metadata.get("behavioral_metadata", {})


class LLM:
    """Async chat client for any OpenAI-compatible endpoint, with retries and usage counts."""

    def __init__(self, model=None, max_concurrent=10, retries=3, log_calls=False):
        if not API_KEY:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in; "
                "a local server without authentication accepts any value."
            )
        self.model = model or MODEL
        self.client = AsyncOpenAI(base_url=API_URL, api_key=API_KEY)
        self.sem = asyncio.Semaphore(max_concurrent)
        self.retries = retries
        self.calls = 0
        self.tokens = 0

        self._log_file = None
        if log_calls:
            log_dir = OUT_DIR / "llm_logs"
            log_dir.mkdir(parents=True, exist_ok=True)
            safe_model = self.model.replace("/", "_")
            self._log_file = log_dir / f"calls_{safe_model}_{int(time.time())}.jsonl"

    def _log_call(self, record: dict):
        if not self._log_file:
            return
        record["timestamp"] = time.time()
        record["call_index"] = self.calls
        with open(self._log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    async def chat(
        self,
        messages,
        temperature=0.7,
        max_tokens=4096,
        json_mode=False,
        return_thinking=False,
        call_type: str = "chat",
        seed: int | None = None,
    ) -> str | tuple[str, str]:
        """Send a chat request. If return_thinking=True, returns (content, thinking) tuple.

        GPT-5 and later accept only their default temperature, so it is not sent to them.
        """
        is_reasoning_gpt = re.search(r"gpt-([5-9]|\d\d)", self.model.lower())
        async with self.sem:
            for attempt in range(1, self.retries + 1):
                try:
                    if is_reasoning_gpt:
                        kw = dict(
                            model=self.model, messages=messages, max_completion_tokens=max_tokens
                        )
                    else:
                        kw = dict(
                            model=self.model,
                            messages=messages,
                            temperature=temperature,
                            max_tokens=max_tokens,
                        )
                    if json_mode:
                        kw["response_format"] = {"type": "json_object"}
                    if seed is not None:
                        kw["seed"] = seed
                    t0 = time.time()
                    r = await self.client.chat.completions.create(**kw)
                    elapsed = time.time() - t0
                    self.calls += 1
                    usage = {}
                    if r.usage:
                        self.tokens += r.usage.total_tokens
                        usage = {
                            "prompt": r.usage.prompt_tokens,
                            "completion": r.usage.completion_tokens,
                            "total": r.usage.total_tokens,
                        }
                    msg = r.choices[0].message
                    content = msg.content or ""
                    thinking = ""
                    if return_thinking:
                        thinking = getattr(msg, "reasoning_content", None) or ""
                    self._log_call(
                        {
                            "call_type": call_type,
                            "model": self.model,
                            "temperature": temperature,
                            "max_tokens": max_tokens,
                            "output_preview": content[:300],
                            "usage": usage,
                            "elapsed_s": round(elapsed, 2),
                            "attempt": attempt,
                        }
                    )
                    if return_thinking:
                        return content, thinking
                    return content
                except Exception as e:
                    logger.warning("LLM attempt %d/%d: %s", attempt, self.retries, e)
                    if attempt < self.retries:
                        await asyncio.sleep(2 * attempt)
                    else:
                        raise

    async def chat_json(self, messages, **kw) -> dict:
        text = await self.chat(messages, json_mode=True, **kw)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            s, e = text.find("{"), text.rfind("}") + 1
            if s >= 0 and e > s:
                return json.loads(text[s:e])
            raise

    @property
    def stats(self):
        s = {"calls": self.calls, "tokens": self.tokens}
        if self._log_file:
            s["log_file"] = str(self._log_file)
        return s


def read_jsonl(path: Path | str) -> list[dict]:
    """Read a JSONL file, reporting the file and line number of any malformed record."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}, line {line_no}: invalid JSON ({e})") from e
    return rows


def load_personas(path: Path | str) -> list[Persona]:
    """Load persona profiles from a JSONL file with one persona per line."""
    personas = [
        Persona(
            id=raw["persona_id"],
            attributes=raw.get("attributes") or {},
            summary=raw.get("summary", ""),
            metadata={k: raw[k] for k in ("behavioral_metadata", "refined_summary") if raw.get(k)},
        )
        for raw in read_jsonl(path)
    ]
    logger.info("Loaded %d personas from %s", len(personas), path)
    return personas


def save_json(data, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_tokens(text: str) -> int:
    return len(ENC.encode(text))


def format_conversation(conv: list[dict], up_to=None) -> str:
    """Format conversation as User:/Assistant: text for prompt injection."""
    parts = []
    for m in conv[:up_to] if up_to else conv:
        role = "User" if m["role"] == "user" else "Assistant"
        parts.append(f"{role}: {m['content']}")
    return "\n".join(parts)
