"""
agent/core/code_runner.py

Executes model-generated code in a sandboxed, resource-limited environment.
Designed for Termux on Android — low RAM, no root, no Docker.

Responsibilities:
- Accept code strings (Python, Bash, etc.) from the agent
- Write code to a temp file inside the workspace sandbox
- Execute via the Executor with timeout + output caps
- Parse stdout / stderr into a structured CodeResult
- Never mutate or persist generated code beyond the execution lifecycle
- Provide interpreter validation and extension mapping
- Surface structured output for the debugger loop
"""

import hashlib
import os
import shlex
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from core.executor import Executor, ExecutionResult


# ---------------------------------------------------------------------------
# Supported languages
# ---------------------------------------------------------------------------

# Maps normalised language key → (interpreter binary, file extension).
# Only interpreters available on stock Termux or via `pkg install` are listed.
# This is the single source of truth — no interpreter names or extensions
# are hardcoded anywhere else in this module.
_LANG_MAP: dict[str, tuple[str, str]] = {
    "python":  ("python3", ".py"),
    "python3": ("python3", ".py"),
    "bash":    ("bash",    ".sh"),
    "sh":      ("sh",      ".sh"),
    "node":    ("node",    ".js"),
    "nodejs":  ("node",    ".js"),
    "ruby":    ("ruby",    ".rb"),
    "perl":    ("perl",    ".pl"),
}

# Default language when the caller does not specify one.
_DEFAULT_LANG: str = "python"

# Maximum size of code accepted for execution (protects against huge pastes
# and model hallucinations that produce runaway output).
_MAX_CODE_BYTES: int = 256 * 1024  # 256 KB


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class CodeResult:
    """
    Structured result returned by every CodeRunner execution.

    Fields:
        ok          : True when the code ran and exited with code 0.
        language    : Normalised language key used for execution.
        stdout      : Captured standard output (may be truncated).
        stderr      : Captured standard error (may be truncated).
        exit_code   : Process exit code; None if killed by timeout.
        timed_out   : True when the process was killed due to timeout.
        blocked     : True when execution was refused before spawning.
        block_reason: Human-readable reason when blocked is True.
        duration_s  : Wall-clock seconds from spawn to termination.
        truncated   : True when output was capped by the executor.
        code_hash   : SHA-256 hex digest of the executed code (UTF-8 bytes).
                      Lets the debugger detect when a "fix" is byte-for-byte
                      identical to the code that just failed.
    """
    ok: bool
    language: str
    stdout: str = ""
    stderr: str = ""
    exit_code: Optional[int] = None
    timed_out: bool = False
    blocked: bool = False
    block_reason: str = ""
    duration_s: float = 0.0
    truncated: bool = False
    code_hash: str = ""

    @property
    def failed(self) -> bool:
        return not self.ok

    @property
    def has_output(self) -> bool:
        return bool(self.stdout.strip() or self.stderr.strip())

    def summary(self) -> str:
        """One-line human-readable summary for logging / Telegram replies."""
        if self.blocked:
            return f"BLOCKED [{self.language}]: {self.block_reason}"
        if self.timed_out:
            return f"TIMEOUT [{self.language}] after {self.duration_s:.1f}s"
        status = "OK" if self.ok else f"FAILED(exit={self.exit_code})"
        trunc = " [truncated]" if self.truncated else ""
        return f"{status} [{self.language}] in {self.duration_s:.2f}s{trunc}"

    def error_text(self) -> str:
        """
        Return the most useful error signal for the debugger.
        Prefers stderr; falls back to stdout when stderr is empty.
        """
        return self.stderr.strip() or self.stdout.strip()


# ---------------------------------------------------------------------------
# CodeRunner
# ---------------------------------------------------------------------------

class CodeRunner:
    """
    Sandboxed code execution layer.

    Wraps Executor to manage the full lifecycle of model-generated code:
    temp-file creation, interpreter dispatch, result normalisation,
    and guaranteed cleanup.

    All execution is confined to `workspace_dir`.  This class never imports
    or eval()s user code in-process — everything runs in an isolated
    subprocess via the Executor.

    Usage::

        runner = CodeRunner(
            workspace_dir="/data/data/com.termux/files/home/agent/workspace",
            executor=executor_instance,
        )
        result = await runner.run(code="print('hello')", language="python")
    """

    def __init__(
        self,
        workspace_dir: str,
        executor: Executor,
        default_timeout: int = 30,
    ) -> None:
        """
        Args:
            workspace_dir   : Absolute path to the sandboxed workspace.
                              Temp files are written here rather than /tmp
                              because some Android kernels mount /tmp noexec,
                              which would silently prevent script execution.
            executor        : A configured Executor instance.
            default_timeout : Default execution timeout in seconds.
        """
        self.workspace = Path(workspace_dir).resolve()
        self.executor = executor
        self.default_timeout = default_timeout

        if not self.workspace.is_dir():
            raise RuntimeError(
                f"CodeRunner workspace does not exist or is not a directory: "
                f"{self.workspace}"
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        code: str,
        language: str = _DEFAULT_LANG,
        timeout: Optional[int] = None,
        extra_env: Optional[dict[str, str]] = None,
    ) -> CodeResult:
        """
        Execute a code string and return a structured CodeResult.

        Always returns — never raises.  The caller should inspect
        result.ok / result.failed for outcome.

        Args:
            code      : Source code string to execute.
            language  : Language key (python, bash, node, …).
                        Case-insensitive.  Defaults to "python".
            timeout   : Override default execution timeout (seconds).
            extra_env : Additional environment variables forwarded to the
                        executor.  Protected keys (PATH, LD_PRELOAD, …)
                        are silently dropped by the executor.

        Returns:
            CodeResult
        """
        lang = language.lower().strip()
        effective_timeout = (
            timeout if timeout is not None else self.default_timeout
        )

        # Encode once — reused for size check, hash, and file write.
        # errors="replace" prevents UnicodeEncodeError on model output that
        # contains non-UTF-8 characters.
        code_bytes: bytes = code.encode("utf-8", errors="replace")
        code_hash: str = hashlib.sha256(code_bytes).hexdigest()

        # --- Cheap pre-flight checks (no I/O) ---------------------------

        # Empty code check first — cheapest possible rejection.
        if not code.strip():
            return CodeResult(
                ok=False,
                language=lang,
                blocked=True,
                block_reason="code is empty or contains only whitespace",
                code_hash=code_hash,
            )

        # Language validation.
        if lang not in _LANG_MAP:
            return CodeResult(
                ok=False,
                language=lang,
                blocked=True,
                block_reason=(
                    f"unsupported language '{lang}'. "
                    f"Supported: {sorted(_LANG_MAP)}"
                ),
                code_hash=code_hash,
            )

        # Size guard — after language check so the error message is useful.
        if len(code_bytes) > _MAX_CODE_BYTES:
            return CodeResult(
                ok=False,
                language=lang,
                blocked=True,
                block_reason=(
                    f"code size {len(code_bytes):,} bytes exceeds the "
                    f"{_MAX_CODE_BYTES:,}-byte limit"
                ),
                code_hash=code_hash,
            )

        interpreter, extension = _LANG_MAP[lang]

        # tmp_path is assigned immediately after mkstemp so the finally
        # block can always clean up, even if fdopen raises before the
        # context manager takes ownership of the fd.
        tmp_path: Optional[Path] = None
        tmp_fd: int = -1

        try:
            # --- Write temp file inside workspace -----------------------
            # mkstemp returns an open fd + path string atomically.
            # Writing through the fd means the file is fully populated
            # before any other process could observe it.
            tmp_fd, tmp_str = tempfile.mkstemp(
                suffix=extension,
                dir=str(self.workspace),
            )
            # Assign path immediately so finally can clean up if fdopen fails.
            tmp_path = Path(tmp_str)

            # os.fdopen takes ownership of tmp_fd.  After this point,
            # the context manager closes the fd on exit — we must NOT
            # call os.close(tmp_fd) ourselves or we double-close.
            # On fdopen failure the fd is still open; the except block
            # below closes it explicitly before re-raising.
            try:
                with os.fdopen(tmp_fd, "wb") as f:
                    # Write pre-encoded bytes — avoids a second encode() call.
                    f.write(code_bytes)
                # Mark fd as consumed so the except block does not double-close.
                tmp_fd = -1
            except Exception:
                if tmp_fd != -1:
                    try:
                        os.close(tmp_fd)
                    except OSError:
                        pass
                    tmp_fd = -1
                raise

            # Restrict temp file to owner read-only.
            # All interpreters receive the path as a CLI argument and read
            # the file themselves — no exec bit is needed.  0o400 prevents
            # other Termux processes from modifying the script while it runs.
            tmp_path.chmod(0o400)

            # --- Build command string ------------------------------------
            # interpreter comes from our static _LANG_MAP — no user input,
            # no shell metacharacters possible.
            # shlex.quote makes the temp path safe against spaces and any
            # special characters that mkstemp might produce (it doesn't,
            # but defensive quoting costs nothing).
            command = f"{interpreter} {shlex.quote(str(tmp_path))}"

            # --- Delegate to Executor -----------------------------------
            # Executor enforces its own safety filter, timeout, output cap,
            # environment sanitisation, and process cleanup.
            exec_result: ExecutionResult = await self.executor.run(
                command=command,
                timeout=effective_timeout,
                extra_env=extra_env,
            )

            return CodeResult(
                ok=exec_result.success,
                language=lang,
                stdout=exec_result.stdout,
                stderr=exec_result.stderr,
                exit_code=exec_result.exit_code,
                timed_out=exec_result.timed_out,
                blocked=exec_result.blocked,
                block_reason=exec_result.block_reason,
                duration_s=exec_result.duration_s,
                truncated=exec_result.truncated,
                code_hash=code_hash,
            )

        except Exception as exc:  # noqa: BLE001
            # Catch-all — CodeRunner must never crash the agent loop.
            return CodeResult(
                ok=False,
                language=lang,
                stderr=(
                    f"CodeRunner internal error: {type(exc).__name__}: {exc}"
                ),
                exit_code=-1,
                code_hash=code_hash,
            )

        finally:
            # Guaranteed cleanup regardless of outcome — timeout, exception,
            # or normal return.  missing_ok=True is atomic; avoids a TOCTOU
            # race that a prior exists() check would introduce.
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def supported_languages(self) -> list[str]:
        """Return a sorted list of supported language keys."""
        return sorted(_LANG_MAP)
