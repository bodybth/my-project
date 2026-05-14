"""
agent/model/formatter.py

Prompt and response formatting utilities for the autonomous AI agent.

Responsibilities:
- Format system prompts per task type (code gen, fix, shell, question, file)
- Format code-fix prompts using DebugReport context
- Format task history for multi-turn memory injection
- Format execution results as readable text for the model or user
- Truncate / token-budget all formatted blocks to safe limits
- Parse and clean model responses (strip fences, extract code blocks)
- Never make model calls — pure text transformation only

Import note:
    This module intentionally does NOT import from core.agent to avoid a
    circular dependency.  Methods that accept task history or task results
    use duck-typed dataclass-compatible dicts or TYPE_CHECKING-guarded
    annotations so the runtime import chain is:
        model/formatter.py → core/debugger.py   (safe, one-way)
    agent.py may freely import formatter.py without any cycle.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, Any, Optional

from core.debugger import DebugReport

# TaskResult is imported only for type annotations — never at runtime.
# This breaks the potential circular import:
#   agent.py → formatter.py → agent.py
if TYPE_CHECKING:
    from core.agent import TaskResult


# ---------------------------------------------------------------------------
# Task type enum for system prompt selection
# ---------------------------------------------------------------------------

class PromptTask(Enum):
    CODE_GEN = auto()  # Generate code from scratch
    CODE_FIX = auto()  # Fix failing code using a debug report
    SHELL    = auto()  # Produce a single shell command
    FILE_OP  = auto()  # Produce a file operation command
    QUESTION = auto()  # Answer a factual / conceptual question


# ---------------------------------------------------------------------------
# Token budget constants
# ---------------------------------------------------------------------------

# Character counts used as cheap token proxies (1 token ≈ 4 chars).
# These are soft limits — content is truncated with a visible marker.
# Adjust to fit your model's context window and RAM budget.

_CHARS_PER_TOKEN: int = 4
_MAX_CODE_BLOCK_CHARS: int = 800 * _CHARS_PER_TOKEN   # ~800 tokens of code
_MAX_STDERR_CHARS: int     = 400 * _CHARS_PER_TOKEN   # ~400 tokens of stderr
_MAX_STDOUT_CHARS: int     = 200 * _CHARS_PER_TOKEN   # ~200 tokens of stdout
_MAX_HISTORY_CHARS: int    = 600 * _CHARS_PER_TOKEN   # ~600 tokens of history
_MAX_HISTORY_ENTRIES: int  = 5                        # Max history items shown
_MAX_ENTRY_CHARS: int      = 300                      # Per-history-item cap

_TRUNCATION_LABEL = "truncated"


# ---------------------------------------------------------------------------
# Formatted prompt container
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FormattedPrompt:
    """
    A formatted prompt ready to send to the model provider.

    Frozen so callers cannot accidentally mutate system / user after
    construction — formatting is a pure transformation, not mutable state.

    Fields:
        system          : System instruction string.
        user            : User / task content string.
        task            : PromptTask that produced this prompt.
        estimated_tokens: Rough token estimate (chars / 4).
    """
    system: str
    user: str
    task: PromptTask

    @property
    def chars(self) -> int:
        """Total character count of system + user."""
        return len(self.system) + len(self.user)

    @property
    def estimated_tokens(self) -> int:
        """Cheap token estimate: chars // 4."""
        return self.chars // _CHARS_PER_TOKEN


# ---------------------------------------------------------------------------
# System prompt templates
# ---------------------------------------------------------------------------
# Templates that include {language} must ONLY be used via system_prompt(),
# which calls .format(language=lang).  Templates without {language} are
# formatted with the same call (a no-op when the key is absent).
# All templates are formatted with **kwargs to swallow unused keys safely.

_SYSTEM_CODE_GEN = (
    "You are an expert {language} programmer running inside Termux on Android.\n"
    "Your task: write {language} code that fulfills the request exactly.\n"
    "Rules:\n"
    "- Output ONLY raw executable {language} code.\n"
    "- No explanations, no markdown, no code fences.\n"
    "- The code must run correctly on Python 3.11+ / Termux Linux.\n"
    "- Use only standard library modules unless the task requires otherwise.\n"
    "- Handle errors gracefully with try/except where appropriate."
)

_SYSTEM_CODE_FIX = (
    "You are an expert {language} debugger running inside Termux on Android.\n"
    "Your task: fix the provided code so it runs without errors.\n"
    "Rules:\n"
    "- Output ONLY the complete corrected {language} code.\n"
    "- No explanations, no markdown, no code fences.\n"
    "- Address the exact error reported — do not rewrite unrelated sections.\n"
    "- The fixed code must be complete and executable as-is."
)

_SYSTEM_SHELL = (
    "You are a Linux shell expert running inside Termux on Android.\n"
    "Your task: produce a single shell command that fulfills the request.\n"
    "Rules:\n"
    "- Output ONLY the raw shell command string.\n"
    "- No explanation, no markdown, no code fences.\n"
    "- Use commands available in Termux (bash, coreutils, pkg packages).\n"
    "- The command must be safe to run as a non-root user."
)

_SYSTEM_FILE_OP = (
    "You are a file management assistant running inside Termux on Android.\n"
    "Your task: produce a single shell command for the requested file operation.\n"
    "Rules:\n"
    "- Output ONLY the raw shell command string.\n"
    "- No explanation, no markdown, no code fences.\n"
    "- Use relative or absolute paths — no path traversal outside workspace.\n"
    "- Do not use sudo or commands requiring root."
)

_SYSTEM_QUESTION = (
    "You are a concise and accurate technical assistant.\n"
    "Answer the user's question clearly and directly.\n"
    "Rules:\n"
    "- Be concise — prefer short, accurate answers over verbose ones.\n"
    "- If the answer involves code, wrap it in triple backticks.\n"
    "- If you are uncertain, say so explicitly."
)

# Single source of truth — all template keys present here.
_SYSTEM_TEMPLATES: dict[PromptTask, str] = {
    PromptTask.CODE_GEN: _SYSTEM_CODE_GEN,
    PromptTask.CODE_FIX: _SYSTEM_CODE_FIX,
    PromptTask.SHELL:    _SYSTEM_SHELL,
    PromptTask.FILE_OP:  _SYSTEM_FILE_OP,
    PromptTask.QUESTION: _SYSTEM_QUESTION,
}


# ---------------------------------------------------------------------------
# Formatter
# ---------------------------------------------------------------------------

class Formatter:
    """
    Prompt and response formatting utility for the autonomous agent.

    All public methods are pure functions of their arguments — no I/O,
    no model calls, no mutable shared state.  `self.language` is set
    once at construction and never changed, making instances thread-safe.

    Usage::

        fmt = Formatter(language="python")
        prompt = fmt.code_generation("Print the first 10 prime numbers")
        response = await provider.complete(prompt.user, system=prompt.system)
        code = fmt.extract_code(response)
    """

    def __init__(self, language: str = "python") -> None:
        """
        Args:
            language: Default programming language for code prompts.
                      Normalized to lowercase at construction time.
                      Can be overridden per individual method call.
        """
        # Stored as a property name starting with _ to signal immutability.
        # Exposed via a read-only property below.
        self._language: str = language.lower().strip() or "python"

    @property
    def language(self) -> str:
        """Default language (read-only after construction)."""
        return self._language

    # ------------------------------------------------------------------
    # System prompt builder
    # ------------------------------------------------------------------

    def system_prompt(
        self,
        task: PromptTask,
        language: Optional[str] = None,
    ) -> str:
        """
        Return the system prompt string for a given PromptTask.

        Templates with {language} placeholders are interpolated.
        Templates without {language} are returned unchanged — the format
        call uses **kwargs to absorb the unused key without raising.

        Args:
            task     : PromptTask to build the system prompt for.
            language : Override the instance default language.

        Returns:
            Formatted system prompt string.
        """
        lang = (language or self._language).lower().strip() or "python"
        template = _SYSTEM_TEMPLATES.get(task, _SYSTEM_QUESTION)
        # Use a class-style format_map with a defaultdict fallback so
        # templates without {language} are not broken by extra keys.
        return _safe_format(template, language=lang)

    # ------------------------------------------------------------------
    # Prompt builders
    # ------------------------------------------------------------------

    def code_generation(
        self,
        task_prompt: str,
        language: Optional[str] = None,
        history: Optional[list[TaskResult]] = None,
    ) -> FormattedPrompt:
        """
        Build a code generation prompt.

        Args:
            task_prompt : The user's task description.
            language    : Override language for this call.
            history     : Recent task results for context injection.
                          Accepts any objects with .success, .output,
                          and .intent.name attributes (duck-typed).

        Returns:
            FormattedPrompt
        """
        lang = (language or self._language).lower().strip()
        system = self.system_prompt(PromptTask.CODE_GEN, lang)

        parts: list[str] = []
        if history:
            hist_block = _format_history(history)
            if hist_block:
                parts.append(hist_block)
        parts.append(f"Task:\n{task_prompt.strip()}")

        return FormattedPrompt(
            system=system,
            user="\n\n".join(parts),
            task=PromptTask.CODE_GEN,
        )

    def code_fix(
        self,
        task_prompt: str,
        failed_code: str,
        report: DebugReport,
        attempt: int = 1,
        language: Optional[str] = None,
    ) -> FormattedPrompt:
        """
        Build a code-fix prompt incorporating the DebugReport context.

        Raw stderr is NOT appended separately — DebugReport.prompt_context()
        already includes the relevant extracted error information.  Appending
        raw stderr too would duplicate content and waste tokens.

        Args:
            task_prompt : Original task description.
            failed_code : The code that produced the error.
            report      : DebugReport from Debugger.analyze().
            attempt     : Current fix attempt number (shown to model).
            language    : Override language.

        Returns:
            FormattedPrompt
        """
        lang = (language or self._language).lower().strip()
        system = self.system_prompt(PromptTask.CODE_FIX, lang)

        code_block = truncate_chars(
            failed_code.strip(),
            _MAX_CODE_BLOCK_CHARS,
            label="code",
        )
        debug_block = report.prompt_context()

        parts: list[str] = [
            f"Original task:\n{task_prompt.strip()}",
            f"Fix attempt: {attempt}",
            f"Failed {lang} code:\n{code_block}",
            f"Error analysis:\n{debug_block}",
        ]

        return FormattedPrompt(
            system=system,
            user="\n\n".join(parts),
            task=PromptTask.CODE_FIX,
        )

    def shell_command(
        self,
        task_prompt: str,
        context: Optional[str] = None,
    ) -> FormattedPrompt:
        """
        Build a shell command generation prompt.

        Args:
            task_prompt : The user's shell task description.
            context     : Optional extra context (cwd, OS version, etc.).

        Returns:
            FormattedPrompt
        """
        system = self.system_prompt(PromptTask.SHELL)
        parts: list[str] = []
        if context and context.strip():
            parts.append(f"Context:\n{context.strip()}")
        parts.append(f"Request:\n{task_prompt.strip()}")
        return FormattedPrompt(
            system=system,
            user="\n\n".join(parts),
            task=PromptTask.SHELL,
        )

    def file_operation(self, task_prompt: str) -> FormattedPrompt:
        """
        Build a file operation shell command prompt.

        Args:
            task_prompt : The file operation request.

        Returns:
            FormattedPrompt
        """
        system = self.system_prompt(PromptTask.FILE_OP)
        return FormattedPrompt(
            system=system,
            user=f"File operation request:\n{task_prompt.strip()}",
            task=PromptTask.FILE_OP,
        )

    def question(
        self,
        task_prompt: str,
        history: Optional[list[TaskResult]] = None,
    ) -> FormattedPrompt:
        """
        Build a question-answering prompt.

        Args:
            task_prompt : The user's question.
            history     : Optional recent task results for context.

        Returns:
            FormattedPrompt
        """
        system = self.system_prompt(PromptTask.QUESTION)
        parts: list[str] = []
        if history:
            hist_block = _format_history(history)
            if hist_block:
                parts.append(hist_block)
        parts.append(f"Question:\n{task_prompt.strip()}")
        return FormattedPrompt(
            system=system,
            user="\n\n".join(parts),
            task=PromptTask.QUESTION,
        )

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def extract_code(self, response: str) -> str:
        """
        Extract clean code from a model response.

        Handles the following formats:
        - Raw code with no fences → returned as-is after strip.
        - ```language\\ncode\\n``` → code inside the first fence extracted.
        - ``` \\ncode\\n``` (no language tag) → code extracted.
        - Text before the fence is discarded (e.g. "Here is the code:\\n```").
        - If the extracted code itself contains \\`\\`\\`, only the content up to
          the first inner \\`\\`\\` is returned (inherent Markdown ambiguity).

        Args:
            response: Raw model response string.

        Returns:
            Cleaned code string, or "" if the response is empty or contains
            only a fence with no content inside.
        """
        text = response.strip()
        if not text:
            return ""

        fence_start = text.find("```")
        if fence_start == -1:
            # No fences at all — treat entire response as code.
            return text

        # Discard any prose before the opening fence.
        # Skip past the fence line (``` or ```python etc.) to the first newline.
        newline = text.find("\n", fence_start)
        if newline == -1:
            # Degenerate: ``` with no newline — nothing inside.
            return ""

        inner = text[newline + 1:]

        # Find the closing fence.
        fence_end = inner.find("```")
        if fence_end != -1:
            inner = inner[:fence_end]

        return inner.strip()

    def extract_command(self, response: str) -> str:
        """
        Extract a single shell command from a model response.

        Steps:
        1. Run extract_code() to strip any Markdown fences.
        2. Strip leading shell prompt markers ($ / # / >).
        3. Return only the first line (models sometimes add explanations).

        Args:
            response: Raw model response string.

        Returns:
            Single command string, or "" if the response is empty.
        """
        text = self.extract_code(response).strip()
        if not text:
            return ""

        # Strip leading shell prompt characters — one pass, then break.
        for prefix in ("$ ", "# ", "> "):
            if text.startswith(prefix):
                text = text[len(prefix):]
                break  # Only strip one prefix — prevents cascading strips.

        lines = text.splitlines()
        return lines[0].strip() if lines else ""

    # ------------------------------------------------------------------
    # Result and execution output formatting
    # ------------------------------------------------------------------

    def format_execution_result(
        self,
        stdout: str,
        stderr: str,
        exit_code: Optional[int],
        language: str = "",
        max_chars: int = 2000,
    ) -> str:
        """
        Format a code/shell execution result for display or model injection.

        The status line distinguishes success, failure, and timeout.
        stdout and stderr are each capped independently before combining.
        The final output is capped at max_chars.

        Args:
            stdout    : Captured standard output.
            stderr    : Captured standard error.
            exit_code : Process exit code; None means killed by timeout.
            language  : Optional language label shown in the status header.
            max_chars : Total character cap for the formatted output.

        Returns:
            Human-readable formatted result string.
        """
        lang_label = f" [{language}]" if language.strip() else ""

        # Determine status line.
        if exit_code == 0:
            status = f"\u2713 OK{lang_label}"
        elif exit_code is None:
            status = f"\u2717 TIMEOUT{lang_label}"
        else:
            status = f"\u2717 FAILED{lang_label} (exit {exit_code})"

        parts: list[str] = [status]

        if stdout.strip():
            out = truncate_chars(stdout.strip(), _MAX_STDOUT_CHARS, label="stdout")
            parts.append(f"stdout:\n{out}")

        if stderr.strip():
            err = truncate_chars(stderr.strip(), _MAX_STDERR_CHARS, label="stderr")
            parts.append(f"stderr:\n{err}")

        combined = "\n\n".join(parts)
        return truncate_chars(combined, max_chars, label="output")

    def format_task_result(self, result: Any) -> str:
        """
        Format a TaskResult-like object as a concise display string.
        Suitable for Telegram messages and terminal output.

        Accepts any object exposing: success, status.value, intent.name,
        duration_s, attempts, output, error, debug_summary.
        Using Any avoids a runtime import of core.agent.

        Args:
            result: A TaskResult-compatible object.

        Returns:
            Formatted string capped for display.
        """
        icon = "\u2713" if result.success else "\u2717"
        header = (
            f"{icon} [{result.status.value.upper()}] "
            f"{result.intent.name} \u2014 {result.duration_s:.2f}s"
        )
        if result.attempts > 1:
            header += f" ({result.attempts} attempts)"

        parts: list[str] = [header]

        if result.output and result.output.strip():
            out = truncate_chars(result.output.strip(), 1200, label="output")
            parts.append(out)

        if result.error:
            parts.append(f"Error: {result.error}")

        if hasattr(result, "debug_summary") and result.debug_summary:
            parts.append(f"Debug: {result.debug_summary}")

        return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Module-level public helpers
# ---------------------------------------------------------------------------

def truncate_chars(text: str, max_chars: int, label: str = "") -> str:
    """
    Truncate *text* to at most *max_chars* characters.

    When truncation occurs, a visible marker is appended so the model
    knows the content is incomplete.  Truncation snaps back to the last
    newline boundary in the latter half of the cut window, avoiding
    mid-line cuts that produce confusing partial statements.

    Args:
        text     : Input string to potentially truncate.
        max_chars: Maximum character length of the output.
        label    : Optional label included in the truncation marker.

    Returns:
        Original text if within limit; truncated string otherwise.
    """
    if len(text) <= max_chars:
        return text

    marker = f"\n... [{label} {_TRUNCATION_LABEL}] ..." if label \
        else f"\n... [{_TRUNCATION_LABEL}] ..."

    cut = max_chars - len(marker)
    if cut <= 0:
        # Degenerate: marker itself exceeds the budget — return just marker.
        return marker.lstrip("\n")

    truncated = text[:cut]

    # Snap to last newline in the latter half to avoid mid-line cuts.
    last_nl = truncated.rfind("\n")
    if last_nl > cut // 2:
        truncated = truncated[:last_nl]

    return truncated + marker


def estimate_tokens(text: str) -> int:
    """
    Cheap token count estimate: len(text) // 4.

    Avoids a tokenizer dependency.  Conservative for code-heavy content
    (real count is often lower, never higher for typical ASCII code).

    Args:
        text: Any string.

    Returns:
        Non-negative estimated token count.
    """
    return max(0, len(text) // _CHARS_PER_TOKEN)


def format_code_block(code: str, language: str = "") -> str:
    """
    Wrap code in a Markdown code fence for display (e.g. Telegram).

    Args:
        code    : Source code string to wrap.
        language: Language identifier for syntax highlighting hint.

    Returns:
        Fenced code block string.
    """
    lang_tag = language.strip()
    return f"```{lang_tag}\n{code.strip()}\n```"


def sanitize_response(response: str, max_chars: int = 4000) -> str:
    """
    Sanitize a raw model response for safe terminal / Telegram display.

    - Strips leading/trailing whitespace.
    - Removes null bytes (crash some Android terminal emulators).
    - Truncates to max_chars (Telegram's hard limit is 4096).

    Args:
        response : Raw model response string.
        max_chars: Maximum character length of the output.

    Returns:
        Sanitized string.
    """
    text = response.strip().replace("\x00", "")
    return truncate_chars(text, max_chars, label="response")


# ---------------------------------------------------------------------------
# Module-level private helpers
# ---------------------------------------------------------------------------

def _safe_format(template: str, **kwargs: str) -> str:
    """
    Format *template* with **kwargs, ignoring keys not present in the template.

    Uses str.format_map with a defaultdict-like class so templates that
    don't contain a given placeholder (e.g. {language}) are left unchanged
    rather than raising KeyError.

    Args:
        template: A str.format()-style template string.
        **kwargs: Key-value pairs for substitution.

    Returns:
        Formatted string.
    """
    class _PassThrough(dict):  # type: ignore[type-arg]
        def __missing__(self, key: str) -> str:
            return "{" + key + "}"

    return template.format_map(_PassThrough(kwargs))


def _format_history(history: list[Any]) -> str:
    """
    Format recent task history for injection into a prompt.

    Only successful results with non-empty output are included.
    Each entry is capped at _MAX_ENTRY_CHARS characters.
    Total output is capped at _MAX_HISTORY_CHARS characters.
    Entries are processed newest-first; oldest are dropped when over budget.

    Args:
        history: List of TaskResult-compatible objects with .success,
                 .output, and .intent attributes. Newest-first ordering
                 is assumed (as returned by Agent.get_history()).

    Returns:
        Formatted history string, or "" if nothing useful to include.
    """
    if not history:
        return ""

    budget = _MAX_HISTORY_CHARS
    entries: list[str] = []
    used = 0

    for result in history[:_MAX_HISTORY_ENTRIES]:
        if not result.success:
            continue
        output = (result.output or "").strip()
        if not output:
            continue

        intent_name = getattr(result.intent, "name", "TASK")
        # Cap each individual entry before budget check.
        entry_output = output[:_MAX_ENTRY_CHARS]
        if len(output) > _MAX_ENTRY_CHARS:
            entry_output += "…"

        entry = f"[{intent_name}] {entry_output}"

        # Skip this entry if it alone would exceed the remaining budget.
        if used + len(entry) > budget:
            continue  # Not break — a smaller later entry might still fit.

        entries.append(entry)
        used += len(entry)

    if not entries:
        return ""

    lines = ["Recent context:"] + [f"  \u2022 {e}" for e in entries]
    return "\n".join(lines)
