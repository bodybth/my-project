"""
agent/core/executor.py

Async shell command executor for the autonomous AI agent.
Designed for Termux on Android — low RAM, no root, sandboxed execution.

Responsibilities:
- Run shell commands via asyncio subprocess
- Enforce timeouts (SIGTERM to process GROUP to catch child processes)
- Capture and cap stdout/stderr to prevent memory blowout
- Filter and block dangerous command patterns before execution
- Scrub secrets from the subprocess environment
- Return a structured ExecutionResult for all callers
"""

import asyncio
import os
import re
import shlex
import signal
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ExecutionResult:
    """
    Structured response returned by every executor call.

    Fields:
        command      : the original command string that was requested
        stdout       : captured standard output (may be truncated)
        stderr       : captured standard error (may be truncated)
        exit_code    : process exit code; None if killed by timeout
        timed_out    : True when the process was killed due to timeout
        blocked      : True when command was rejected by safety filter
        block_reason : human-readable reason for the block (if blocked)
        duration_s   : wall-clock seconds the process ran (0.0 if blocked)
        truncated    : True if stdout or stderr was capped at the size limit
    """
    command: str = ""
    stdout: str = ""
    stderr: str = ""
    exit_code: Optional[int] = None
    timed_out: bool = False
    blocked: bool = False
    block_reason: str = ""
    duration_s: float = 0.0
    truncated: bool = False

    @property
    def success(self) -> bool:
        return (
            not self.blocked
            and not self.timed_out
            and self.exit_code == 0
        )

    @property
    def ok(self) -> bool:
        """Alias for success — used by agent.py."""
        return self.success

    @property
    def failed(self) -> bool:
        return not self.success

    def summary(self) -> str:
        if self.blocked:
            return f"BLOCKED: {self.block_reason}"
        if self.timed_out:
            return f"TIMEOUT after {self.duration_s:.1f}s"
        status = "OK" if self.success else f"ERR(exit={self.exit_code})"
        trunc = " [truncated]" if self.truncated else ""
        return f"{status} in {self.duration_s:.2f}s{trunc}"


# ---------------------------------------------------------------------------
# Safety filter
# ---------------------------------------------------------------------------

_BLOCKED_PATTERNS: list[tuple[re.Pattern, str]] = [
    # Recursive removal
    (re.compile(r"\brm\b.*(-[a-zA-Z]*r[a-zA-Z]*|--(recursive|force))", re.I),
     "recursive remove is forbidden"),
    # Wipe via mkfs
    (re.compile(r"\bmkfs\b", re.I),
     "filesystem formatting is forbidden"),
    # Destructive dd
    (re.compile(r"\bdd\b.*(if|of)\s*=\s*/dev/", re.I),
     "dd on block device is forbidden"),
    # Fork bomb
    (re.compile(r":\s*\(\s*\)\s*\{.*:\s*\|.*:\s*&", re.I),
     "fork bomb pattern detected"),
    # Privilege escalation
    (re.compile(r"(?<!\w)(sudo|doas)(?!\w)", re.I),
     "privilege escalation via sudo/doas is forbidden"),
    (re.compile(r"(?<!\w)su(?!\w)", re.I),
     "privilege escalation via su is forbidden"),
    # Shell obfuscation
    (re.compile(r"\beval\b", re.I),
     "eval is forbidden"),
    (re.compile(r"\bbase64\b.*\|\s*(bash|sh|python\S*|perl|ruby)", re.I),
     "base64-pipe-to-shell is forbidden"),
    # Download-and-pipe
    (re.compile(r"\b(curl|wget)\b.*\|\s*(bash|sh|python\S*|perl|ruby)", re.I),
     "pipe-to-shell from network is forbidden"),
    # Partition tools
    (re.compile(r"\b(fdisk|parted|sgdisk)\b", re.I),
     "partition table modification is forbidden"),
    # Dangerous redirects
    (re.compile(r">\s*/(etc|system|proc|sys)/", re.I),
     "redirect into system paths is forbidden"),
    # Power commands
    (re.compile(r"(?<!\w)(reboot|shutdown|halt|poweroff)(?!\w)", re.I),
     "system power commands are forbidden"),
    # Kernel modules
    (re.compile(r"\b(insmod|modprobe|rmmod)\b", re.I),
     "kernel module operations are forbidden"),
]

_ALLOWED_INTERPRETERS: frozenset[str] = frozenset({
    "bash", "sh", "python3", "python", "perl", "ruby", "node",
})

_SCRUBBED_ENV_KEYS: frozenset[str] = frozenset({
    "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY",
    "TELEGRAM_TOKEN", "TELEGRAM_BOT_TOKEN", "SECRET_KEY",
    "DB_PASSWORD", "DATABASE_URL",
})

_PROTECTED_ENV_KEYS: frozenset[str] = frozenset({
    "PATH", "LD_PRELOAD", "LD_LIBRARY_PATH", "PYTHONPATH",
})


def _check_safety(command: str) -> tuple[bool, str]:
    for pattern, reason in _BLOCKED_PATTERNS:
        if pattern.search(command):
            return False, reason
    return True, ""


def _build_env(extra_env: Optional[dict[str, str]]) -> dict[str, str]:
    env = os.environ.copy()
    for key in _SCRUBBED_ENV_KEYS:
        env.pop(key, None)
    if extra_env:
        for key, value in extra_env.items():
            if key in _PROTECTED_ENV_KEYS:
                continue
            env[key] = value
    return env


# ---------------------------------------------------------------------------
# Executor
# ---------------------------------------------------------------------------

DEFAULT_TIMEOUT_S: int = 30
DEFAULT_MAX_OUTPUT_BYTES: int = 512 * 1024


class Executor:
    """
    Async shell command executor with safety filtering and resource limits.

    Key behaviours:
    - All commands run inside `workspace_dir` as the cwd.
    - On timeout, SIGTERM is sent to the entire process GROUP (os.setsid),
      which ensures child processes spawned by the command are also killed.
    - Output is capped at max_output_bytes per stream.
    - Dangerous commands are rejected before spawning any process.
    """

    def __init__(
        self,
        workspace_dir: str,
        default_timeout: int = DEFAULT_TIMEOUT_S,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
    ):
        self.workspace = Path(workspace_dir).resolve()
        self.default_timeout = default_timeout
        self.max_output_bytes = max_output_bytes

        self.workspace.mkdir(parents=True, exist_ok=True)

        if os.getuid() == 0:
            raise RuntimeError(
                "Executor refuses to run as root. "
                "Start the agent as a normal Termux user."
            )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(
        self,
        command: str,
        timeout: Optional[int] = None,
        extra_env: Optional[dict[str, str]] = None,
    ) -> ExecutionResult:
        """
        Execute a shell command and return a structured ExecutionResult.
        Always returns — never raises.
        """
        command = command.strip()
        effective_timeout = timeout if timeout is not None else self.default_timeout

        # Safety filter
        safe, reason = _check_safety(command)
        if not safe:
            return ExecutionResult(command=command, blocked=True, block_reason=reason)

        env = _build_env(extra_env)
        start = time.perf_counter()
        proc: Optional[asyncio.subprocess.Process] = None

        try:
            # os.setsid creates a new process group so we can kill the
            # entire group on timeout — not just the shell wrapper.
            proc = await asyncio.create_subprocess_shell(
                command,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                cwd=str(self.workspace),
                env=env,
                preexec_fn=os.setsid,
            )

            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(),
                    timeout=effective_timeout,
                )
            except asyncio.TimeoutError:
                # Kill the entire process group (catches child processes too).
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except (ProcessLookupError, OSError):
                    pass
                # Drain so the transport is properly closed — avoids ResourceWarning.
                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(
                        proc.communicate(), timeout=5
                    )
                except asyncio.TimeoutError:
                    stdout_bytes, stderr_bytes = b"", b""
                await proc.wait()

                return ExecutionResult(
                    command=command,
                    timed_out=True,
                    exit_code=None,
                    duration_s=round(time.perf_counter() - start, 3),
                )

            duration = time.perf_counter() - start
            truncated = False

            if len(stdout_bytes) > self.max_output_bytes:
                stdout_bytes = stdout_bytes[: self.max_output_bytes]
                truncated = True
            if len(stderr_bytes) > self.max_output_bytes:
                stderr_bytes = stderr_bytes[: self.max_output_bytes]
                truncated = True

            return ExecutionResult(
                command=command,
                stdout=stdout_bytes.decode("utf-8", errors="replace"),
                stderr=stderr_bytes.decode("utf-8", errors="replace"),
                exit_code=proc.returncode,
                duration_s=round(duration, 3),
                truncated=truncated,
            )

        except Exception as exc:
            if proc is not None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    await proc.wait()
                except Exception:
                    pass
            return ExecutionResult(
                command=command,
                stderr=f"Executor internal error: {type(exc).__name__}: {exc}",
                exit_code=-1,
                duration_s=round(time.perf_counter() - start, 3),
            )

    async def run_script(
        self,
        script: str,
        interpreter: str = "bash",
        timeout: Optional[int] = None,
    ) -> ExecutionResult:
        """
        Write a multi-line script to a temp file inside the workspace
        and execute it with the given interpreter.
        """
        if interpreter not in _ALLOWED_INTERPRETERS:
            return ExecutionResult(
                command=f"[script:{interpreter}]",
                blocked=True,
                block_reason=(
                    f"interpreter '{interpreter}' is not in the allowlist: "
                    f"{sorted(_ALLOWED_INTERPRETERS)}"
                ),
            )

        suffix_map = {
            "python3": ".py", "python": ".py",
            "bash": ".sh", "sh": ".sh",
            "perl": ".pl", "ruby": ".rb", "node": ".js",
        }
        suffix = suffix_map.get(interpreter, ".tmp")
        tmp_path: Optional[Path] = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w", suffix=suffix,
                dir=str(self.workspace),
                delete=False, encoding="utf-8",
            ) as f:
                f.write(script)
                tmp_path = Path(f.name)

            tmp_path.chmod(0o700)
            result = await self.run(
                f"{interpreter} {shlex.quote(str(tmp_path))}",
                timeout=timeout,
            )
            return ExecutionResult(
                command=f"[script:{interpreter}]\n{script}",
                stdout=result.stdout, stderr=result.stderr,
                exit_code=result.exit_code, timed_out=result.timed_out,
                blocked=result.blocked, block_reason=result.block_reason,
                duration_s=result.duration_s, truncated=result.truncated,
            )
        finally:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
