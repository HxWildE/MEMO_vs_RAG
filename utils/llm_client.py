"""Centralized Executive LLM client with multi-key & model failover.

Every pipeline (`rag_pipeline/`, `memo_pipeline/`, `evaluation/`) MUST route
remote LLM calls through this module so rate limits, retries, failover, and
fairness metadata stay consistent and auditable.
"""

from __future__ import annotations

import os
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, Optional

try:
    from pathlib import Path
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


DEFAULT_PRIMARY_MODEL = "gemini-4-hydrogen"
DEFAULT_BACKUP_MODEL = "gemini-3.5-flash-lite"


@dataclass
class LLMResponse:
    """Structured LLM output with mandatory fairness & latency metadata."""

    text: str
    model_used: str
    key_slot: str  # "primary" | "backup"
    provider_used: str  # "gemini" | "openai_compat"
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    latency_ms: float
    fell_back: bool = False
    fallback_reason: Optional[str] = None
    attempts: int = 1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class _SlotConfig:
    slot_name: str  # "primary" | "backup"
    api_key: str
    model: str
    provider: str  # "gemini" | "openai_compat"
    base_url: Optional[str] = None


class LLMClientError(RuntimeError):
    """Raised when all configured LLM key/model slots fail."""


def _detect_provider(api_key: str, base_url: Optional[str], explicit: str) -> str:
    explicit_clean = explicit.strip().lower()
    if explicit_clean in {"gemini", "openai_compat"}:
        return explicit_clean
    if base_url:
        return "openai_compat"
    if api_key.startswith(("gsk_", "sk-")):
        return "openai_compat"
    return "gemini"


def _extract_status_code(exc: Exception) -> Optional[int]:
    for attr in ("status_code", "code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    msg = str(exc).lower()
    for code in (429, 503, 502, 504, 500):
        if str(code) in msg:
            return code
    return None


def _is_quota_or_rate_limit(exc: Exception) -> bool:
    code = _extract_status_code(exc)
    if code in {429, 503, 504}:
        return True
    msg = str(exc).lower()
    keywords = (
        "resource_exhausted",
        "quota",
        "rate limit",
        "ratelimit",
        "too many requests",
        "overloaded",
        "service unavailable",
        "deadline_exceeded",
        "deadline expired",
        "503",
        "504",
        "429",
    )
    return any(k in msg for k in keywords)


def _is_transient(exc: Exception) -> bool:
    code = _extract_status_code(exc)
    if code in {408, 429, 500, 502, 503, 504}:
        return True
    msg = str(exc).lower()
    keywords = ("timeout", "timed out", "temporarily", "connection reset", "try again")
    return any(k in msg for k in keywords)


class UnifiedLLMClient:
    """Multi-key, multi-model LLM client with exponential backoff & failover.

    Failover flow:
      1. Try `PRIMARY_API_KEY` + `PRIMARY_MODEL` (up to `max_retries` retries
         with exponential backoff for transient errors).
      2. On HTTP 429 / 503 / quota exhaustion — or after primary retries are
         exhausted — automatically switch to `BACKUP_API_KEY` + `BACKUP_MODEL`.
      3. Record exact `model_used`, `key_slot`, tokens, latency, and whether
         failover occurred on every returned `LLMResponse`.
    """

    def __init__(
        self,
        primary_api_key: Optional[str] = None,
        primary_model: Optional[str] = None,
        backup_api_key: Optional[str] = None,
        backup_model: Optional[str] = None,
        backup_base_url: Optional[str] = None,
        primary_provider: Optional[str] = None,
        backup_provider: Optional[str] = None,
        max_retries: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        backoff_base_seconds: float = 1.0,
        default_temperature: Optional[float] = None,
        _transport: Optional[Callable[..., tuple[str, int, int]]] = None,
        _sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.max_retries = (
            max_retries
            if max_retries is not None
            else int(os.getenv("LLM_MAX_RETRIES", "2"))
        )
        self.timeout_seconds = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))
        )
        self.backoff_base_seconds = backoff_base_seconds
        self.default_temperature = (
            default_temperature
            if default_temperature is not None
            else float(os.getenv("LLM_TEMPERATURE", "0.0"))
        )
        self._transport = _transport
        self._sleep = _sleep

        p_key = (primary_api_key if primary_api_key is not None else os.getenv("PRIMARY_API_KEY", "")).strip()
        p_model = (primary_model if primary_model is not None else os.getenv("PRIMARY_MODEL", DEFAULT_PRIMARY_MODEL)).strip()
        p_prov = _detect_provider(
            p_key,
            None,
            primary_provider if primary_provider is not None else os.getenv("PRIMARY_PROVIDER", ""),
        )

        b_key = (backup_api_key if backup_api_key is not None else os.getenv("BACKUP_API_KEY", "")).strip()
        b_model = (backup_model if backup_model is not None else os.getenv("BACKUP_MODEL", DEFAULT_BACKUP_MODEL)).strip()
        b_url = (
            backup_base_url
            if backup_base_url is not None
            else os.getenv("BACKUP_BASE_URL", "")
        ).strip() or None
        if b_key.startswith("gsk_") and not b_url:
            b_url = "https://api.groq.com/openai/v1"
        b_prov = _detect_provider(
            b_key,
            b_url,
            backup_provider if backup_provider is not None else os.getenv("BACKUP_PROVIDER", ""),
        )

        self.slots: list[_SlotConfig] = []
        if p_key:
            self.slots.append(_SlotConfig("primary", p_key, p_model, p_prov, None))
        if b_key:
            self.slots.append(_SlotConfig("backup", b_key, b_model, b_prov, b_url))

    def _call_gemini(
        self,
        slot: _SlotConfig,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
    ) -> tuple[str, int, int]:
        from google import genai
        from google.genai import types

        http_options = types.HttpOptions(
            timeout=max(10000, int(self.timeout_seconds * 1000)),
            retry_options=types.HttpRetryOptions(attempts=1),
        )
        client = genai.Client(api_key=slot.api_key, http_options=http_options)
        config_kwargs: dict[str, Any] = {"temperature": temperature}
        if system_prompt:
            config_kwargs["system_instruction"] = system_prompt
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens

        resp = client.models.generate_content(
            model=slot.model,
            contents=prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        text = getattr(resp, "text", None) or ""
        usage = getattr(resp, "usage_metadata", None)
        prompt_toks = int(getattr(usage, "prompt_token_count", 0) or 0)
        comp_toks = int(getattr(usage, "candidates_token_count", 0) or 0)
        return text, prompt_toks, comp_toks

    def _call_openai_compat(
        self,
        slot: _SlotConfig,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
    ) -> tuple[str, int, int]:
        from openai import OpenAI

        client_kwargs: dict[str, Any] = {
            "api_key": slot.api_key,
            "timeout": self.timeout_seconds,
        }
        if slot.base_url:
            client_kwargs["base_url"] = slot.base_url

        client = OpenAI(**client_kwargs)
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        req_kwargs: dict[str, Any] = {
            "model": slot.model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens is not None:
            req_kwargs["max_tokens"] = max_tokens

        resp = client.chat.completions.create(**req_kwargs)
        text = (resp.choices[0].message.content or "") if resp.choices else ""
        usage = getattr(resp, "usage", None)
        prompt_toks = int(getattr(usage, "prompt_tokens", 0) or 0)
        comp_toks = int(getattr(usage, "completion_tokens", 0) or 0)
        return text, prompt_toks, comp_toks

    def _invoke_slot(
        self,
        slot: _SlotConfig,
        prompt: str,
        system_prompt: Optional[str],
        temperature: float,
        max_tokens: Optional[int],
    ) -> tuple[str, int, int]:
        if self._transport is not None:
            return self._transport(
                slot=slot,
                prompt=prompt,
                system_prompt=system_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        if slot.provider == "openai_compat":
            return self._call_openai_compat(slot, prompt, system_prompt, temperature, max_tokens)
        return self._call_gemini(slot, prompt, system_prompt, temperature, max_tokens)

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Generate text with automatic backoff and primary->backup failover."""
        if not self.slots:
            raise LLMClientError(
                "No API keys configured. Copy .env.example to .env and set PRIMARY_API_KEY "
                "(and optionally BACKUP_API_KEY)."
            )

        temp = self.default_temperature if temperature is None else temperature
        total_attempts = 0
        fallback_reason: Optional[str] = None
        last_error: Optional[Exception] = None

        for slot_idx, slot in enumerate(self.slots):
            is_backup = slot_idx > 0 or slot.slot_name == "backup"
            has_next_slot = slot_idx + 1 < len(self.slots)

            for retry in range(self.max_retries + 1):
                total_attempts += 1
                start = time.perf_counter()
                try:
                    text, prompt_toks, comp_toks = self._invoke_slot(
                        slot=slot,
                        prompt=prompt,
                        system_prompt=system_prompt,
                        temperature=temp,
                        max_tokens=max_tokens,
                    )
                    latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
                    return LLMResponse(
                        text=text,
                        model_used=slot.model,
                        key_slot=slot.slot_name,
                        provider_used=slot.provider,
                        prompt_tokens=prompt_toks,
                        completion_tokens=comp_toks,
                        total_tokens=prompt_toks + comp_toks,
                        latency_ms=latency_ms,
                        fell_back=is_backup,
                        fallback_reason=fallback_reason if is_backup else None,
                        attempts=total_attempts,
                    )
                except Exception as exc:  # noqa: BLE001
                    last_error = exc
                    # Immediately fail over on 429 / 503 / quota if backup exists
                    if has_next_slot and _is_quota_or_rate_limit(exc):
                        fallback_reason = f"{slot.slot_name}({slot.model}): {exc}"
                        break
                    # Retry transient errors with exponential backoff
                    if retry < self.max_retries and _is_transient(exc):
                        delay = self.backoff_base_seconds * (2 ** retry)
                        self._sleep(delay)
                        continue
                    # Exhausted retries on this slot -> move to backup if available
                    if has_next_slot:
                        fallback_reason = f"{slot.slot_name}({slot.model}): {exc}"
                        break
                    raise LLMClientError(
                        f"All LLM slots exhausted after {total_attempts} attempt(s). "
                        f"Last error: {exc}"
                    ) from exc

        raise LLMClientError(f"All LLM slots failed. Last error: {last_error}")


_singleton: Optional[UnifiedLLMClient] = None


def get_llm_client() -> UnifiedLLMClient:
    """Return a shared module-level `UnifiedLLMClient` instance."""
    global _singleton
    if _singleton is None:
        _singleton = UnifiedLLMClient()
    return _singleton
