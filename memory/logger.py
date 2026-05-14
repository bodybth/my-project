"""
agent/memory/logger.py

Central structured logging system for the autonomous AI agent.
Designed for Termux on Android — lightweight, rotating files, no external deps.

Responsibilities:
- Configure the 'agent' logger once at startup with console + file handlers
- Rotating file handler with configurable size and backup count
- Console handler with optional ANSI color (auto-detected via TTY check)
- Structured log helpers for task, execution, fix-loop, and error events
- Safe directory creation for log files
- Configurable log levels per handler
- Explicit shutdown() to flush and close file handlers on agent exit
"""

import logging
import logging.handlers
import sys
import time
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Public level constants (re-export stdlib values for convenience)
# ---------------------------------------------------------------------------

DEBUG    = logging.DEBUG
INFO     = logging.INFO
WARNING  = logging.WARNING
ERROR    = logging.ERROR
CRITICAL = logging.CRITICAL

# Root logger name for the entire agent codebase.
AGENT_LOGGER: str = "agent"


# ---------------------------------------------------------------------------
# ANSI codes for console output
# Termux terminal emulator supports ANSI escape codes natively.
# ---------------------------------------------------------------------------

_RESET = "\033[0m"
_BOLD  = "\033[1m"
_DIM   = "\033[2m"

_COLOR_MAP: dict[int, str] = {
    logging.DEBUG:    "\033[36m",   # Cyan
    logging.INFO:     "\033[32m",   # Green
    logging.WARNING:  "\033[33m",   # Yellow
    logging.ERROR:    "\033[31m",   # Red
    logging.CRITICAL: "\033[35m",   # Magenta
}


# ---------------------------------------------------------------------------
# Formatters
# ---------------------------------------------------------------------------

class ConsoleFormatter(logging.Formatter):
    """
    Human-readable single-line formatter for stderr console output.

    Format:  HH:MM:SS LEVEL    module:line   message [traceback if any]

    ANSI color is applied when `use_color=True`.  Traceback lines appear
    on subsequent lines so the primary message line stays readable.
    """

    def __init__(self, use_color: bool = True) -> None:
        super().__init__()
        self._use_color = use_color

    def format(self, record: logging.LogRecord) -> str:
        color    = _COLOR_MAP.get(record.levelno, "")
        time_str = time.strftime("%H:%M:%S", time.localtime(record.created))
        # Use only the last dotted segment of the logger name to keep lines short.
        module   = record.name.split(".")[-1]

        if self._use_color:
            t = f"{_DIM}{time_str}{_RESET}"
            l = f"{color}{_BOLD}{record.levelname:<8}{_RESET}"
            m = f"{_DIM}{module}:{record.lineno:<4}{_RESET}"
        else:
            t = time_str
            l = f"{record.levelname:<8}"
            m = f"{module}:{record.lineno:<4}"

        msg = record.getMessage()
        if record.exc_info:
            # formatException returns a multi-line string; append after msg.
            msg = msg + "\n" + self.formatException(record.exc_info)

        return f"{t} {l} {m}  {msg}"


class FileFormatter(logging.Formatter):
    """
    Structured plain-text formatter for the rotating log file.

    Format:  2024-01-15T14:30:00 | INFO     | agent.core.executor       | message

    No ANSI codes — safe to grep, tail, forward to monitoring systems.
    Exception tracebacks are appended after the primary line.
    """

    def __init__(self) -> None:
        super().__init__(
            fmt="{asctime} | {levelname:<8} | {name:<30} | {message}",
            datefmt="%Y-%m-%dT%H:%M:%S",
            style="{",
        )

    def format(self, record: logging.LogRecord) -> str:
        # Call super() first so asctime and message are populated.
        base = super().format(record)
        # Append traceback only when present and not already formatted.
        if record.exc_info and not record.exc_text:
            record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            base = base + "\n" + record.exc_text
        return base


# ---------------------------------------------------------------------------
# AgentLogger
# ---------------------------------------------------------------------------

class AgentLogger:
    """
    Central logging coordinator for the autonomous agent.

    Configures the 'agent' logger with a console handler and an optional
    rotating file handler.  Provides structured log helpers that emit
    consistently formatted lines for each major agent event type.

    The class holds no mutable state beyond handler references stored on
    the underlying logging.Logger — it is safe to pass between modules.

    Usage::

        agent_log = AgentLogger(log_dir="logs/")
        agent_log.setup()
        agent_log.log_task_start("abc", user_id="42", prompt="do something")
        # ... agent runs ...
        agent_log.shutdown()
    """

    def __init__(
        self,
        log_dir: str = "logs",
        log_filename: str = "agent.log",
        console_level: int = logging.INFO,
        file_level: int = logging.DEBUG,
        max_bytes: int = 5 * 1024 * 1024,   # 5 MB per file
        backup_count: int = 3,
        use_color: Optional[bool] = None,
    ) -> None:
        """
        Args:
            log_dir       : Directory for log files (created if needed).
            log_filename  : Log file name inside log_dir.
            console_level : Minimum level written to the console.
            file_level    : Minimum level written to the log file.
            max_bytes     : Maximum file size before rotation (bytes).
            backup_count  : Number of rotated backup files to retain.
            use_color     : Force ANSI color on/off.
                            None = auto-detect: on only when stderr is a TTY.
        """
        self._log_dir      = Path(log_dir)
        self._log_file     = self._log_dir / log_filename
        self._console_level = console_level
        self._file_level   = file_level
        self._max_bytes    = max_bytes
        self._backup_count = backup_count
        self._use_color    = use_color
        self._logger       = logging.getLogger(AGENT_LOGGER)
        # Track whether file logging is active (may be disabled on OSError).
        self._file_logging_active: bool = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def setup(self) -> None:
        """
        Configure console and rotating file handlers on the 'agent' logger.

        Idempotent — subsequent calls close existing handlers cleanly
        before adding new ones, preventing handler accumulation.

        After setup(), the logger is ready for use by any module that
        calls get_logger(__name__).
        """
        # Create log directory before setting up handlers.
        self._log_dir.mkdir(parents=True, exist_ok=True)

        # Remove existing handlers cleanly: close each before removing
        # to flush buffered records and release file descriptors.
        # Using list() avoids mutation-during-iteration issues.
        for handler in list(self._logger.handlers):
            try:
                handler.close()
            except Exception:  # noqa: BLE001
                pass
            self._logger.removeHandler(handler)

        # The logger itself passes everything through; handlers filter.
        self._logger.setLevel(logging.DEBUG)
        # Prevent records from propagating to the root logger, which
        # would cause duplicate output if the root logger has handlers.
        self._logger.propagate = False

        # --- Console handler -------------------------------------------
        console_handler = logging.StreamHandler(sys.stderr)
        console_handler.setLevel(self._console_level)
        color = (
            self._use_color
            if self._use_color is not None
            else (hasattr(sys.stderr, "isatty") and sys.stderr.isatty())
        )
        console_handler.setFormatter(ConsoleFormatter(use_color=color))
        self._logger.addHandler(console_handler)

        # --- Rotating file handler ------------------------------------
        self._file_logging_active = False
        try:
            file_handler = logging.handlers.RotatingFileHandler(
                filename=str(self._log_file),
                maxBytes=self._max_bytes,
                backupCount=self._backup_count,
                encoding="utf-8",
                delay=True,   # Don't open the file until the first write.
            )
            file_handler.setLevel(self._file_level)
            file_handler.setFormatter(FileFormatter())
            self._logger.addHandler(file_handler)
            self._file_logging_active = True
        except OSError as exc:
            # Console is still available; warn and continue.
            self._logger.warning(
                "File logging DISABLED — could not open %s: %s",
                self._log_file, exc,
            )

        self._logger.info(
            "Logging ready | console=%s file=%s%s path=%s",
            logging.getLevelName(self._console_level),
            logging.getLevelName(self._file_level),
            "" if self._file_logging_active else " (DISABLED)",
            self._log_file,
        )

    def shutdown(self) -> None:
        """
        Flush and close all handlers.

        Must be called when the agent exits to ensure the last log records
        are flushed to disk.  On some Android kernels, unflushed records
        are silently lost if the process exits without explicit flush.
        """
        for handler in list(self._logger.handlers):
            try:
                handler.flush()
                handler.close()
            except Exception:  # noqa: BLE001
                pass
            self._logger.removeHandler(handler)
        self._file_logging_active = False

    # ------------------------------------------------------------------
    # Structured log helpers
    # ------------------------------------------------------------------

    def log_task_start(
        self,
        task_id: str,
        user_id: str,
        prompt: str,
        intent: str = "",
        language: str = "",
    ) -> None:
        """Log the start of a new task."""
        self._logger.info(
            "TASK START | id=%s user=%s intent=%s lang=%s | %s",
            task_id, user_id,
            intent or "?", language or "?",
            _truncate(prompt, 120),
        )

    def log_task_end(
        self,
        task_id: str,
        status: str,
        duration_s: float,
        attempts: int = 1,
        error: str = "",
    ) -> None:
        """
        Log the completion of a task.

        Uses WARNING level for non-success statuses so failed tasks are
        visible even when the console is filtered to WARNING and above.
        """
        extra = f" | error={_truncate(error, 80)}" if error else ""
        is_success = status.lower() in ("success", "ok")
        level = logging.INFO if is_success else logging.WARNING
        self._logger.log(
            level,
            "TASK END   | id=%s status=%s duration=%.2fs attempts=%d%s",
            task_id, status, duration_s, attempts, extra,
        )

    def log_execution(
        self,
        task_id: str,
        command_or_language: str,
        exit_code: Optional[int],
        duration_s: float,
        attempt: int = 1,
        timed_out: bool = False,
        truncated: bool = False,
        stderr_snippet: str = "",
    ) -> None:
        """Log a single code or shell execution attempt."""
        flags: list[str] = []
        if timed_out:
            flags.append("TIMEOUT")
        if truncated:
            flags.append("TRUNCATED")
        flag_str = " [" + ",".join(flags) + "]" if flags else ""

        level = logging.INFO if exit_code == 0 else logging.WARNING
        stderr_part = (
            f" | stderr={_truncate(stderr_snippet, 80)}"
            if stderr_snippet.strip() else ""
        )
        self._logger.log(
            level,
            "EXEC       | id=%s attempt=%d cmd=%s exit=%s duration=%.2fs%s%s",
            task_id, attempt,
            _truncate(command_or_language, 40),
            str(exit_code) if exit_code is not None else "KILLED",
            duration_s,
            flag_str,
            stderr_part,
        )

    def log_fix_attempt(
        self,
        task_id: str,
        attempt: int,
        error_type: str,
        error_message: str,
        is_loop: bool = False,
    ) -> None:
        """Log one iteration of the autonomous debug-and-fix loop."""
        loop_warn = " [LOOP DETECTED — identical code retried]" if is_loop else ""
        self._logger.warning(
            "FIX LOOP   | id=%s attempt=%d error=%s%s | %s",
            task_id, attempt, error_type, loop_warn,
            _truncate(error_message, 120),
        )

    def log_model_call(
        self,
        task_id: str,
        prompt_chars: int,
        backend: str = "",
        duration_s: float = 0.0,
        tokens_used: int = 0,
        success: bool = True,
    ) -> None:
        """Log a model API call at DEBUG level (high-frequency event)."""
        self._logger.debug(
            "MODEL CALL | id=%s backend=%s chars=%d tokens=%d "
            "duration=%.2fs ok=%s",
            task_id, backend or "?", prompt_chars,
            tokens_used, duration_s, success,
        )

    def log_error(
        self,
        task_id: str,
        message: str,
        exc: Optional[BaseException] = None,
        context: Optional[dict[str, Any]] = None,
    ) -> None:
        """
        Log an error with optional exception traceback and context dict.

        The full traceback is written to the log file when `exc` is provided.
        Context key-value pairs are appended inline.
        """
        ctx_str = (
            " | " + " ".join(f"{k}={v}" for k, v in context.items())
            if context else ""
        )
        self._logger.error(
            "ERROR      | id=%s | %s%s",
            task_id, message, ctx_str,
            exc_info=exc,
        )

    def log_command_blocked(
        self,
        task_id: str,
        command: str,
        reason: str,
    ) -> None:
        """Log a command rejected by the executor safety filter."""
        self._logger.warning(
            "BLOCKED    | id=%s reason=%s | %s",
            task_id, reason, _truncate(command, 100),
        )

    def log_debug_analysis(
        self,
        task_id: str,
        attempt: int,
        error_class: str,
        error_type: str,
        line_number: Optional[int],
        offending_name: Optional[str],
    ) -> None:
        """Log the Debugger's classification of a failed execution."""
        self._logger.debug(
            "ANALYSIS   | id=%s attempt=%d class=%s type=%s line=%s sym=%s",
            task_id, attempt, error_class, error_type,
            str(line_number) if line_number is not None else "?",
            offending_name or "?",
        )

    def log_startup(self, config_summary: dict[str, Any]) -> None:
        """Log agent startup with a flat key=value config summary."""
        self._logger.info(
            "AGENT START | %s",
            " ".join(f"{k}={v}" for k, v in config_summary.items()),
        )

    def log_shutdown(self, reason: str = "normal") -> None:
        """Log agent shutdown reason before calling shutdown()."""
        self._logger.info("AGENT STOP  | reason=%s", reason)

    # ------------------------------------------------------------------
    # Runtime control and inspection
    # ------------------------------------------------------------------

    @property
    def logger(self) -> logging.Logger:
        """Return the underlying logging.Logger for direct use."""
        return self._logger

    @property
    def log_file_path(self) -> Path:
        """Return the path of the active log file."""
        return self._log_file

    @property
    def file_logging_active(self) -> bool:
        """True if the file handler was successfully created during setup()."""
        return self._file_logging_active

    def set_console_level(self, level: int) -> None:
        """
        Change the console handler log level at runtime.

        Useful for toggling verbose DEBUG output via a Telegram /loglevel command
        without restarting the agent.
        """
        for handler in self._logger.handlers:
            # StreamHandler is the console handler; FileHandler subclasses
            # StreamHandler, so we exclude it explicitly.
            if (
                isinstance(handler, logging.StreamHandler)
                and not isinstance(handler, logging.FileHandler)
            ):
                handler.setLevel(level)
                self._logger.info(
                    "Console log level set to %s",
                    logging.getLevelName(level),
                )
                return

    def tail_log(self, lines: int = 50) -> str:
        """
        Return the last `lines` lines of the current log file.

        Reads only the final chunk of the file (up to 64 KB) rather than
        loading the entire file into memory, keeping RAM usage low on Termux.

        Args:
            lines: Number of tail lines to return (capped at 200).

        Returns:
            Newline-joined string of the last N lines, or "" if the file
            does not exist or cannot be read.
        """
        lines = min(lines, 200)  # Prevent absurdly large tails.
        if not self._log_file.exists():
            return ""
        try:
            # Read only the last 64 KB to avoid loading multi-MB log files.
            chunk_size = 65_536  # 64 KB
            with self._log_file.open("rb") as f:
                f.seek(0, 2)           # Seek to end.
                file_size = f.tell()
                start = max(0, file_size - chunk_size)
                f.seek(start)
                chunk = f.read()
            text = chunk.decode("utf-8", errors="replace")
            all_lines = text.splitlines()
            # If we didn't start from the beginning, the first line may be
            # a partial line — drop it unless we read the whole file.
            if start > 0 and len(all_lines) > 1:
                all_lines = all_lines[1:]
            return "\n".join(all_lines[-lines:])
        except OSError as exc:
            self._logger.warning("tail_log: could not read %s: %s",
                                 self._log_file, exc)
            return ""


# ---------------------------------------------------------------------------
# Module-level helpers
# ---------------------------------------------------------------------------

def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the 'agent' namespace.

    Modules should call this at import time::

        from memory.logger import get_logger
        logger = get_logger(__name__)

    All returned loggers inherit handlers from the 'agent' parent,
    so AgentLogger.setup() only needs to be called once at startup.

    Args:
        name: Typically the __name__ of the calling module.

    Returns:
        A logging.Logger with name 'agent.<name>' (or 'agent' if name
        is already under the agent namespace).
    """
    prefix = AGENT_LOGGER + "."
    if name == AGENT_LOGGER or name.startswith(prefix):
        return logging.getLogger(name)
    return logging.getLogger(f"{AGENT_LOGGER}.{name}")


def _truncate(text: str, max_len: int) -> str:
    """
    Truncate `text` to at most `max_len` characters for log-line safety.

    - Newlines and carriage returns are replaced with spaces so each log
      record stays on a single line (essential for grep / tail workflows).
    - When truncation occurs, '...' is appended so the cut is visible.
    - max_len values below 4 are treated as 4 to avoid negative slices.

    Args:
        text   : Input string.
        max_len: Maximum output length (inclusive).

    Returns:
        Original text (collapsed to single line) if within max_len,
        otherwise the first max_len-3 characters followed by '...'.
    """
    max_len = max(max_len, 4)  # Guard against max_len < 4.
    text = text.replace("\n", " ").replace("\r", "").strip()
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."
