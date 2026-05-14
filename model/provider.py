"""
agent/model/provider.py

Async model provider abstraction layer.
Supports llama.cpp server, OpenAI-compatible endpoints, and OpenRouter.

Responsibilities:
- Abstract all model calls behind a single async complete() interface
- Route to the correct backend based on config
- Handle HTTP retries with exponential backoff on transient failures
- Enforce per-request timeouts
- Parse and normalize responses from different provider formats
- Never expose backend-specific logic to the agent layer
"""

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

import aiohttp

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Provider backend enum
# ---------------------------------------------------------------------------

class ProviderBackend(Enum):
    LLAMACPP      = "llamacpp"       # llama.cpp HTTP server (local Termux)
    OPENAI_COMPAT = "openai_compat"  # Any OpenAI-compatible endpoint
    OPENROUTER    = "openrouter"     # OpenRouter cloud API


# ---------------------------------------------------------------------------
# HTTP status codes that warrant a retry
# ---------------------------------------------------------------------------

# Checked directly against resp.status (integer) — never string-matched.
_RETRYABLE_STATUS: frozenset[int] = frozenset({500, 502, 503, 504})
_RATELIMIT_STATUS: frozenset[int] = frozenset({429})

# Status codes that are permanent failures — no retry makes sense.
_PERMANENT_FAILURE_STATUS: frozenset[int] = frozenset({400, 401, 403, 404, 422})


# ---------------------------------------------------------------------------
# Config dataclass
# ---------------------------------------------------------------------------

@dataclass
class ProviderConfig:
    """
    Configuration for a model provider backend.

    Fields:
        backend       : Which backend to use.
        base_url      : Base URL of the API server (trailing slash stripped).
        api_key       : API key; empty string for local llama.cpp.
        model         : Model name/ID (required for OpenAI-compat / OpenRouter).
        max_tokens    : Default maximum tokens to generate per call.
        temperature   : Sampling temperature (0.0 = deterministic).
        timeout_s     : Per-request HTTP timeout in seconds.
        max_retries   : Maximum retry attempts on transient failures (≥ 1).
        retry_delay_s : Base delay between retries in seconds; doubles each attempt.
    """
    backend: ProviderBackend
    base_url: str
    api_key: str = ""
    model: str = ""
    max_tokens: int = 1024
    temperature: float = 0.2
    timeout_s: int = 60
    max_retries: int = 3
    retry_delay_s: float = 1.0
    fallback_models: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProviderConfig":
        """
        Build a ProviderConfig from a config.json section dict.

        Recognized keys (all optional — defaults shown):
            provider      : "llamacpp"           (backend selector)
            base_url      : "http://localhost:8080"
            api_key       : ""
            model         : ""
            max_tokens    : 1024
            temperature   : 0.2
            timeout       : 60
            max_retries   : 3
            retry_delay   : 1.0

        Raises:
            ValueError: if the provider value is not a known backend.
        """
        backend_str = str(d.get("provider", "llamacpp")).lower().strip()
        try:
            backend = ProviderBackend(backend_str)
        except ValueError:
            valid = [b.value for b in ProviderBackend]
            raise ValueError(
                f"Unknown model provider '{backend_str}'. "
                f"Valid values: {valid}"
            ) from None  # Suppress the internal ValueError chain.

        fallbacks = d.get("fallback_models", [])
        if not isinstance(fallbacks, list):
            fallbacks = []

        return cls(
            backend=backend,
            base_url=str(d.get("base_url", "http://localhost:8080")).rstrip("/"),
            api_key=str(d.get("api_key", "")),
            model=str(d.get("model", "")),
            max_tokens=int(d.get("max_tokens", 1024)),
            temperature=float(d.get("temperature", 0.2)),
            timeout_s=int(d.get("timeout", 60)),
            max_retries=max(1, int(d.get("max_retries", 3))),
            retry_delay_s=float(d.get("retry_delay", 1.0)),
            fallback_models=[str(m) for m in fallbacks],
        )


# ---------------------------------------------------------------------------
# Normalized model response
# ---------------------------------------------------------------------------

@dataclass
class ModelResponse:
    """
    Normalized response returned by every provider call.

    Fields:
        text        : Generated text content (empty string on failure).
        ok          : True when a valid, non-empty response was received.
        error       : Human-readable error when ok is False.
        tokens_used : Total tokens consumed (prompt + completion) if reported.
        duration_s  : Wall-clock seconds for the full round-trip (incl. body).
        backend     : Backend value string that produced this response.
    """
    text: str
    ok: bool
    error: str = ""
    tokens_used: int = 0
    duration_s: float = 0.0
    backend: str = ""

    def __bool__(self) -> bool:
        return self.ok


# ---------------------------------------------------------------------------
# Internal sentinel exception for retryable HTTP failures
# ---------------------------------------------------------------------------

class _RetryableError(Exception):
    """Raised inside backend methods to signal the retry loop."""
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body[:200]}")


class _PermanentError(Exception):
    """Raised inside backend methods to signal a non-retryable failure."""
    def __init__(self, status: int, body: str) -> None:
        self.status = status
        self.body = body
        super().__init__(f"HTTP {status}: {body[:200]}")


# ---------------------------------------------------------------------------
# ModelProvider
# ---------------------------------------------------------------------------

class ModelProvider:
    """
    Async model provider with backend abstraction and retry logic.

    Exposes two public methods: complete() and complete_structured().
    All backend-specific logic is hidden behind this interface.

    The aiohttp.ClientSession is created lazily on the first request
    and is protected by an asyncio.Lock to prevent concurrent creation
    races.  The session is reused across calls for connection pooling.

    Supports async context manager protocol for guaranteed cleanup::

        async with ModelProvider(config) as provider:
            text = await provider.complete("Write hello world in Python")

    Or manually::

        provider = ModelProvider(config)
        try:
            text = await provider.complete("...")
        finally:
            await provider.close()
    """

    def __init__(self, config: ProviderConfig) -> None:
        self._cfg = config
        self._session: Optional[aiohttp.ClientSession] = None
        # Lock prevents concurrent session creation on the very first call.
        self._session_lock: asyncio.Lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Async context manager support
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "ModelProvider":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def complete(
        self,
        prompt: str,
        system: str = "",
        max_tokens: Optional[int] = None,
        history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        """
        Generate a completion and return the text string.

        Returns "" on unrecoverable failure so callers never need to
        catch exceptions — check the return value instead.

        Args:
            prompt     : User / task prompt text.
            system     : System instruction for the model.
            max_tokens : Override default max_tokens for this call.
                         None uses the configured default.
            history    : Optional list of prior messages in OpenAI format
                         [{"role": "user"/"assistant", "content": "..."}].
                         Injected before the current prompt for conversation memory.

        Returns:
            Generated text string, or "" on failure.
        """
        response = await self._complete_with_retry(prompt, system, max_tokens, history)
        if not response.ok:
            logger.error(
                "Model completion failed [%s]: %s",
                response.backend, response.error,
            )
            return ""
        return response.text

    async def complete_structured(
        self,
        prompt: str,
        system: str = "",
        max_tokens: Optional[int] = None,
    ) -> ModelResponse:
        """
        Like complete(), but returns the full ModelResponse object.
        Useful when the caller needs token counts, timing, or error details.
        """
        return await self._complete_with_retry(prompt, system, max_tokens)

    async def close(self) -> None:
        """
        Release the aiohttp ClientSession.

        Safe to call multiple times.  Should be called when the agent
        shuts down to avoid ResourceWarning from unclosed connections.
        """
        async with self._session_lock:
            if self._session is not None and not self._session.closed:
                await self._session.close()
            self._session = None

    # ------------------------------------------------------------------
    # Internal — session management
    # ------------------------------------------------------------------

    async def _get_session(self) -> aiohttp.ClientSession:
        """
        Return the shared aiohttp session, creating it lazily if needed.

        Protected by a lock so concurrent first-calls cannot both create
        a session — only one is created and the other sees it on unlock.
        The session is created here (not in __init__) because aiohttp
        requires a running event loop at construction time.
        """
        async with self._session_lock:
            if self._session is None or self._session.closed:
                timeout = aiohttp.ClientTimeout(total=self._cfg.timeout_s)
                headers: dict[str, str] = {
                    "Content-Type": "application/json",
                    "Accept": "application/json",
                }
                if self._cfg.api_key:
                    headers["Authorization"] = f"Bearer {self._cfg.api_key}"
                self._session = aiohttp.ClientSession(
                    timeout=timeout,
                    headers=headers,
                )
        return self._session

    # ------------------------------------------------------------------
    # Internal — retry loop
    # ------------------------------------------------------------------

    async def _complete_with_retry(
        self,
        prompt: str,
        system: str,
        max_tokens: Optional[int],
        history: Optional[list[dict[str, str]]] = None,
    ) -> ModelResponse:
        """
        Call the model backend up to max_retries times, with automatic
        fallback rotation on 429 rate-limit errors.

        Retry on:  transient HTTP errors (5xx), network errors, timeouts.
        Rotate on: HTTP 429 (rate-limit) — switch to the next fallback model.
        No retry:  permanent HTTP failures (400, 401, 403, 404, 422).

        Backoff: base_delay * 2^(attempt-1) between retries.
        Fallback models are tried in order; if all are exhausted, returns
        a failure response.
        """
        effective_tokens: int = (
            self._cfg.max_tokens if max_tokens is None else max_tokens
        )

        # Build the full model queue: primary + fallbacks
        model_queue: list[str] = [self._cfg.model] + list(self._cfg.fallback_models)
        current_model_idx: int = 0
        last_error = "no attempts made"

        for attempt in range(1, self._cfg.max_retries + 1):
            # Use the current model in the rotation
            active_model = model_queue[current_model_idx] if model_queue else self._cfg.model

            try:
                response = await self._dispatch(
                    prompt, system, effective_tokens, history,
                    model_override=active_model,
                )
                return response

            except _PermanentError as exc:
                err_str = str(exc)
                # 429 = rate limit → rotate to next fallback instead of giving up
                if "429" in err_str and current_model_idx < len(model_queue) - 1:
                    current_model_idx += 1
                    next_model = model_queue[current_model_idx]
                    logger.warning(
                        "Rate limit on '%s' — switching to fallback '%s'",
                        active_model, next_model,
                    )
                    last_error = err_str
                    # No sleep needed — just switch model immediately
                    continue
                return ModelResponse(
                    text="", ok=False, error=err_str,
                    backend=self._cfg.backend.value,
                )

            except _RetryableError as exc:
                last_error = str(exc)
                logger.warning(
                    "Retryable error on attempt %d/%d (model: %s): %s",
                    attempt, self._cfg.max_retries, active_model, exc,
                )

            except asyncio.TimeoutError:
                last_error = f"request timed out after {self._cfg.timeout_s}s"
                logger.warning(
                    "Timeout on attempt %d/%d (model: %s)",
                    attempt, self._cfg.max_retries, active_model,
                )

            except aiohttp.ClientError as exc:
                last_error = f"HTTP client error: {type(exc).__name__}: {exc}"
                logger.warning(
                    "Client error on attempt %d/%d: %s",
                    attempt, self._cfg.max_retries, exc,
                )

            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                logger.error(
                    "Unexpected error on attempt %d/%d: %s",
                    attempt, self._cfg.max_retries, exc,
                )

            if attempt < self._cfg.max_retries:
                delay = self._cfg.retry_delay_s * (2 ** (attempt - 1))
                await asyncio.sleep(delay)

        return ModelResponse(
            text="", ok=False,
            error=f"All {self._cfg.max_retries} attempts failed. Last error: {last_error}",
            backend=self._cfg.backend.value,
        )

    # ------------------------------------------------------------------
    # Internal — backend dispatch
    # ------------------------------------------------------------------

    async def _dispatch(
        self,
        prompt: str,
        system: str,
        max_tokens: int,
        history: Optional[list[dict[str, str]]] = None,
        model_override: str = "",
    ) -> ModelResponse:
        """Route to the correct backend handler."""
        if self._cfg.backend == ProviderBackend.LLAMACPP:
            return await self._call_llamacpp(prompt, system, max_tokens)
        if self._cfg.backend in (
            ProviderBackend.OPENAI_COMPAT,
            ProviderBackend.OPENROUTER,
        ):
            return await self._call_openai_compat(
                prompt, system, max_tokens, history, model_override=model_override
            )

        # Defensive — all ProviderBackend members are handled above.
        return ModelResponse(
            text="",
            ok=False,
            error=f"Unhandled backend: {self._cfg.backend.value}",
            backend=self._cfg.backend.value,
        )

    # ------------------------------------------------------------------
    # Internal — llama.cpp backend
    # ------------------------------------------------------------------

    async def _call_llamacpp(
        self,
        prompt: str,
        system: str,
        max_tokens: int,
    ) -> ModelResponse:
        """
        Call the llama.cpp HTTP server /completion endpoint.

        llama.cpp takes a raw prompt string (not chat messages) and
        returns {"content": "...", "tokens_evaluated": N, "tokens_predicted": N}.
        The system prompt is prepended to the user prompt inline.

        Raises:
            _RetryableError  : on 429 / 5xx HTTP status.
            _PermanentError  : on 400 / 401 / 403 / 404 / 422 HTTP status.
            aiohttp.ClientError : on network-level failures.
            asyncio.TimeoutError : when the server doesn't respond in time.
        """
        url = f"{self._cfg.base_url}/completion"
        payload: dict[str, Any] = {
            "prompt": _build_llamacpp_prompt(system, prompt),
            "n_predict": max_tokens,
            "temperature": self._cfg.temperature,
            "stop": ["</s>", "### Human:", "### Assistant:"],
            "stream": False,
        }

        session = await self._get_session()
        start = time.monotonic()

        async with session.post(url, json=payload) as resp:
            # Read body before computing duration — body read is part of
            # the total round-trip that the caller cares about.
            try:
                data: dict[str, Any] = await resp.json(content_type=None)
            except Exception:
                body = await resp.text()
                data = {}
                raw_body = body
            else:
                raw_body = ""

            duration = round(time.monotonic() - start, 3)

            if resp.status in _RETRYABLE_STATUS:
                raise _RetryableError(resp.status, raw_body or str(data))
            if resp.status in _PERMANENT_FAILURE_STATUS:
                raise _PermanentError(resp.status, raw_body or str(data))
            if resp.status != 200:
                # Unknown status — treat as retryable to be safe.
                raise _RetryableError(resp.status, raw_body or str(data))

            text = str(data.get("content", "")).strip()
            if not text:
                return ModelResponse(
                    text="",
                    ok=False,
                    error="llama.cpp returned empty content field",
                    duration_s=duration,
                    backend=ProviderBackend.LLAMACPP.value,
                )

            tokens = (
                int(data.get("tokens_evaluated", 0))
                + int(data.get("tokens_predicted", 0))
            )
            return ModelResponse(
                text=text,
                ok=True,
                tokens_used=tokens,
                duration_s=duration,
                backend=ProviderBackend.LLAMACPP.value,
            )

    # ------------------------------------------------------------------
    # Internal — OpenAI-compatible backend
    # ------------------------------------------------------------------

    async def _call_openai_compat(
        self,
        prompt: str,
        system: str,
        max_tokens: int,
        history: Optional[list[dict[str, str]]] = None,
        model_override: str = "",
    ) -> ModelResponse:
        """
        Call any OpenAI-compatible /v1/chat/completions endpoint.

        Works for local OpenAI-compat servers, LM Studio, Ollama,
        and OpenRouter.  The model field is included only when set —
        some local servers ignore it; OpenRouter requires it.

        Raises:
            _RetryableError  : on 429 / 5xx HTTP status.
            _PermanentError  : on 400 / 401 / 403 / 404 / 422 HTTP status.
            aiohttp.ClientError : on network-level failures.
            asyncio.TimeoutError : when the server doesn't respond in time.
        """
        url = f"{self._cfg.base_url}/v1/chat/completions"
        payload: dict[str, Any] = {
            "messages": _build_chat_messages(system, prompt, history),
            "max_tokens": max_tokens,
            "temperature": self._cfg.temperature,
        }
        # Use model_override (fallback rotation) if provided, else config model
        active_model = model_override or self._cfg.model
        if active_model:
            payload["model"] = active_model

        session = await self._get_session()
        start = time.monotonic()

        async with session.post(url, json=payload) as resp:
            # Read body before computing duration.
            try:
                data: dict[str, Any] = await resp.json(content_type=None)
            except Exception:
                body = await resp.text()
                data = {}
                raw_body = body
            else:
                raw_body = ""

            duration = round(time.monotonic() - start, 3)

            if resp.status in _RATELIMIT_STATUS:
                # 429 → raise as PermanentError so rotation logic catches it
                raise _PermanentError(resp.status, raw_body or str(data))
            if resp.status in _RETRYABLE_STATUS:
                raise _RetryableError(resp.status, raw_body or str(data))
            if resp.status in _PERMANENT_FAILURE_STATUS:
                raise _PermanentError(resp.status, raw_body or str(data))
            if resp.status not in (200, 201):
                raise _RetryableError(resp.status, raw_body or str(data))

            # Navigate choices[0].message.content safely.
            try:
                text = str(
                    data["choices"][0]["message"]["content"]
                ).strip()
            except (KeyError, IndexError, TypeError) as exc:
                return ModelResponse(
                    text="",
                    ok=False,
                    error=(
                        f"Unexpected response structure: {exc}. "
                        f"Raw: {str(data)[:300]}"
                    ),
                    duration_s=duration,
                    backend=self._cfg.backend.value,
                )

            if not text:
                return ModelResponse(
                    text="",
                    ok=False,
                    error="Model returned an empty content field",
                    duration_s=duration,
                    backend=self._cfg.backend.value,
                )

            tokens = int(
                (data.get("usage") or {}).get("total_tokens", 0)
            )
            return ModelResponse(
                text=text,
                ok=True,
                tokens_used=tokens,
                duration_s=duration,
                backend=self._cfg.backend.value,
            )


# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

def _build_llamacpp_prompt(system: str, prompt: str) -> str:
    """
    Format a raw prompt string for llama.cpp's /completion endpoint.

    Uses the ### Human / ### Assistant template understood by most
    instruction-tuned GGUF models.  The system text, if provided,
    is placed before the first human turn.
    """
    parts: list[str] = []
    if system:
        parts.append(system.strip())
    parts.append(f"### Human:\n{prompt.strip()}")
    parts.append("### Assistant:")
    return "\n\n".join(parts)


def _build_chat_messages(
    system: str,
    prompt: str,
    history: Optional[list[dict[str, str]]] = None,
) -> list[dict[str, str]]:
    """
    Build the messages list for OpenAI /v1/chat/completions format.

    Structure:
        [system]                     ← optional
        [user, assistant, user, ...]  ← conversation history (optional)
        [user: current prompt]        ← always last

    Includes a system message only when system is non-empty — some
    local servers reject an empty system role.
    History messages are injected between system and current prompt,
    giving the model full conversation context.
    """
    messages: list[dict[str, str]] = []
    if system.strip():
        messages.append({"role": "system", "content": system.strip()})
    if history:
        messages.extend(history)
    messages.append({"role": "user", "content": prompt.strip()})
    return messages
