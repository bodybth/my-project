"""
agent/core/debugger.py

Analyzes execution errors from CodeRunner and produces structured debugging
feedback for the agent's autonomous fix loop.

Responsibilities:
- Parse stdout / stderr from CodeResult
- Classify errors by type (syntax, runtime, import, timeout, etc.)
- Extract line numbers, offending symbols, and traceback context
- Generate a structured DebugReport consumed by the agent / model prompt builder
- Suggest fix strategies per error class
- Detect fix loops (same code hash retried repeatedly)
- Never execute or import user code — pure text analysis only
"""

import re
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

from core.code_runner import CodeResult


# ---------------------------------------------------------------------------
# Error classification
# ---------------------------------------------------------------------------

class ErrorClass(Enum):
    SYNTAX        = auto()  # SyntaxError, IndentationError, TabError
    IMPORT        = auto()  # ModuleNotFoundError, ImportError
    NAME          = auto()  # NameError, UnboundLocalError
    TYPE          = auto()  # TypeError
    VALUE         = auto()  # ValueError, OverflowError, UnicodeError
    ATTRIBUTE     = auto()  # AttributeError
    INDEX         = auto()  # IndexError, KeyError
    RUNTIME       = auto()  # RuntimeError, NotImplementedError, etc.
    TIMEOUT       = auto()  # Process killed by timeout
    MEMORY        = auto()  # MemoryError
    PERMISSION    = auto()  # PermissionError, FileNotFoundError, IsADirectoryError
    ASSERTION     = auto()  # AssertionError
    ZERO_DIVISION = auto()  # ZeroDivisionError
    RECURSION     = auto()  # RecursionError
    OS            = auto()  # OSError subclasses not covered above
    SHELL         = auto()  # Non-Python shell script errors
    UNKNOWN       = auto()  # Could not classify


# Maps Python exception name → ErrorClass.
# Matched against the exception class name extracted from the traceback.
_EXCEPTION_CLASS_MAP: dict[str, ErrorClass] = {
    "SyntaxError":          ErrorClass.SYNTAX,
    "IndentationError":     ErrorClass.SYNTAX,
    "TabError":             ErrorClass.SYNTAX,
    "ModuleNotFoundError":  ErrorClass.IMPORT,
    "ImportError":          ErrorClass.IMPORT,
    "NameError":            ErrorClass.NAME,
    "UnboundLocalError":    ErrorClass.NAME,
    "TypeError":            ErrorClass.TYPE,
    "ValueError":           ErrorClass.VALUE,
    "OverflowError":        ErrorClass.VALUE,
    "UnicodeDecodeError":   ErrorClass.VALUE,
    "UnicodeEncodeError":   ErrorClass.VALUE,
    "UnicodeError":         ErrorClass.VALUE,
    "AttributeError":       ErrorClass.ATTRIBUTE,
    "IndexError":           ErrorClass.INDEX,
    "KeyError":             ErrorClass.INDEX,
    "RuntimeError":         ErrorClass.RUNTIME,
    "NotImplementedError":  ErrorClass.RUNTIME,
    "StopIteration":        ErrorClass.RUNTIME,
    "GeneratorExit":        ErrorClass.RUNTIME,
    "SystemExit":           ErrorClass.RUNTIME,
    "KeyboardInterrupt":    ErrorClass.RUNTIME,
    "EOFError":             ErrorClass.RUNTIME,
    "MemoryError":          ErrorClass.MEMORY,
    "PermissionError":      ErrorClass.PERMISSION,
    "FileNotFoundError":    ErrorClass.PERMISSION,
    "IsADirectoryError":    ErrorClass.PERMISSION,
    "NotADirectoryError":   ErrorClass.PERMISSION,
    "AssertionError":       ErrorClass.ASSERTION,
    "ZeroDivisionError":    ErrorClass.ZERO_DIVISION,
    "RecursionError":       ErrorClass.RECURSION,
    "OSError":              ErrorClass.OS,
    "IOError":              ErrorClass.OS,
    "ConnectionError":      ErrorClass.OS,
    "BrokenPipeError":      ErrorClass.OS,
    "TimeoutError":         ErrorClass.TIMEOUT,
}

# Fix strategy text per error class — injected into model fix prompts.
_FIX_STRATEGIES: dict[ErrorClass, str] = {
    ErrorClass.SYNTAX: (
        "Check for mismatched brackets, quotes, or indentation. "
        "Fix the specific line reported and verify surrounding blocks."
    ),
    ErrorClass.IMPORT: (
        "The required module is missing or misspelled. "
        "Install it with `pkg install python-<name>` or "
        "`pip install <name>`, or correct the import name."
    ),
    ErrorClass.NAME: (
        "A variable or function is used before it is defined. "
        "Ensure all names are declared before use and check for typos."
    ),
    ErrorClass.TYPE: (
        "An operation received an argument of the wrong type. "
        "Add explicit type conversions (int(), str(), list()) where needed."
    ),
    ErrorClass.VALUE: (
        "A function received an argument of the right type but wrong value. "
        "Validate inputs and handle edge cases before passing them."
    ),
    ErrorClass.ATTRIBUTE: (
        "An object does not have the accessed attribute. "
        "Verify the object type and check the attribute name for typos."
    ),
    ErrorClass.INDEX: (
        "A sequence index is out of range or a dict key is missing. "
        "Add bounds checks, use .get() for dicts, or handle the exception."
    ),
    ErrorClass.RUNTIME: (
        "A general runtime error occurred. "
        "Wrap the failing section in try/except and add diagnostic logging."
    ),
    ErrorClass.TIMEOUT: (
        "Execution exceeded the time limit. "
        "Identify infinite loops, blocking calls, or inefficient algorithms "
        "and add early termination conditions."
    ),
    ErrorClass.MEMORY: (
        "The process ran out of memory. "
        "Process data in smaller chunks, release references early, "
        "and avoid large in-memory collections."
    ),
    ErrorClass.PERMISSION: (
        "A file or resource could not be accessed. "
        "Verify the path exists, check permissions, and use absolute paths."
    ),
    ErrorClass.ASSERTION: (
        "An assert statement failed. "
        "Investigate the asserted condition and fix the underlying logic."
    ),
    ErrorClass.ZERO_DIVISION: (
        "Division by zero occurred. "
        "Guard with `if denominator != 0:` before the division."
    ),
    ErrorClass.RECURSION: (
        "Maximum recursion depth exceeded. "
        "Add a base case, reduce recursion depth, or convert to iteration."
    ),
    ErrorClass.OS: (
        "An OS-level error occurred (file, network, or process). "
        "Check paths, permissions, and whether required resources exist."
    ),
    ErrorClass.SHELL: (
        "A shell command returned a non-zero exit code. "
        "Check command syntax, verify tools are installed via `pkg install`, "
        "and inspect stderr for specific messages."
    ),
    ErrorClass.UNKNOWN: (
        "The error could not be classified automatically. "
        "Review the full stderr output and fix based on the error message."
    ),
}


# ---------------------------------------------------------------------------
# Compiled regex patterns
# ---------------------------------------------------------------------------
# All compiled at module load time — zero cost at call time.

# Python traceback frame: `  File "path", line N, in funcname`
_RE_TB_FRAME: re.Pattern = re.compile(
    r'^\s{2,}File "(?P<file>[^"]+)", line (?P<line>\d+), in (?P<func>\S+)',
    re.MULTILINE,
)

# Exception line at the end of a traceback.
# Anchored to start-of-line (after MULTILINE) and requires the exception
# name to start with an uppercase letter, preventing false matches on
# comment lines or source-line context inside a traceback.
_RE_EXCEPTION_LINE: re.Pattern = re.compile(
    r'^(?P<etype>[A-Z][A-Za-z0-9_]*(?:\.[A-Z][A-Za-z0-9_]*)*'
    r'(?:Error|Exception|Warning|Interrupt|Exit|Break|Fault))'
    r'\s*:\s*(?P<msg>.+)$',
    re.MULTILINE,
)

# SyntaxError line number (appears before the caret marker).
_RE_SYNTAX_LINE: re.Pattern = re.compile(
    r'File "[^"]+", line (?P<line>\d+)',
    re.MULTILINE,
)

# Symbol extraction patterns for specific error classes.
_RE_MODULE_NAME: re.Pattern = re.compile(
    r"No module named '(?P<name>[^']+)'"
)
_RE_NAME_NAME: re.Pattern = re.compile(
    r"name '(?P<name>[^']+)' is not defined"
)
_RE_ATTR_NAME: re.Pattern = re.compile(
    r"has no attribute '(?P<name>[^']+)'"
)

# Shell "command not found" — common on stock / fresh Termux installs.
_RE_SHELL_NOT_FOUND: re.Pattern = re.compile(
    r"(?P<cmd>\S+):\s*(?:command not found|not found)"
)

# Detect whether a line looks like a traceback frame header.
# Used to stop source-line extraction from bleeding into the next frame.
_RE_FRAME_HEADER: re.Pattern = re.compile(
    r'^\s{2,}File "[^"]+", line \d+'
)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TracebackEntry:
    """One frame extracted from a Python traceback."""
    file_path: str
    line_number: Optional[int]
    function_name: str
    source_line: str  # The source line shown below the frame header.


@dataclass
class DebugReport:
    """
    Structured debugging feedback produced by the Debugger.

    Consumed by the agent orchestrator and the model prompt builder
    to construct a targeted fix request.

    Fields:
        error_class    : Classified ErrorClass enum value.
        error_type     : Raw exception class name (e.g. "NameError").
        error_message  : The exception message text.
        line_number    : Line number where the error occurred (if extractable).
        traceback      : Parsed traceback frames, outermost-first.
        fix_strategy   : Human-readable fix suggestion for this error class.
        raw_stderr     : Full stderr text (may be truncated by executor).
        raw_stdout     : Full stdout text (may be truncated by executor).
        is_timeout     : True when the process was killed by timeout.
        is_loop        : True when this code_hash was seen before — the model
                         produced byte-for-byte identical code on a retry.
        truncated      : True when executor capped output — traceback may be
                         incomplete; model should be warned.
        code_hash      : SHA-256 hex digest of the code that failed.
        language       : Language key (python, bash, etc.).
        offending_name : Extracted symbol for NAME / IMPORT / ATTRIBUTE errors.
    """
    error_class: ErrorClass
    error_type: str
    error_message: str
    fix_strategy: str
    raw_stderr: str
    raw_stdout: str
    language: str
    code_hash: str
    line_number: Optional[int] = None
    traceback: list[TracebackEntry] = field(default_factory=list)
    is_timeout: bool = False
    is_loop: bool = False
    truncated: bool = False
    offending_name: Optional[str] = None

    def prompt_context(self) -> str:
        """
        Render a concise block for injection into a model fix prompt.

        Only the information directly useful to the model is included —
        not the full raw stderr.  Raw text is available via raw_stderr
        for callers that want to include it separately.
        """
        parts: list[str] = [
            f"Language: {self.language}",
            f"Error type: {self.error_type}",
        ]
        if self.error_message:
            parts.append(f"Error message: {self.error_message}")
        if self.line_number is not None:
            parts.append(f"Line: {self.line_number}")
        if self.offending_name:
            parts.append(f"Symbol: {self.offending_name}")
        if self.traceback:
            parts.append("Traceback (innermost last, up to 3 frames):")
            for entry in self.traceback[-3:]:
                loc = f"line {entry.line_number}" if entry.line_number else "?"
                parts.append(
                    f"  File {entry.file_path!r}, {loc}, "
                    f"in {entry.function_name}"
                )
                if entry.source_line:
                    parts.append(f"    {entry.source_line}")
        parts.append(f"Fix strategy: {self.fix_strategy}")
        if self.truncated:
            parts.append(
                "NOTE: Output was truncated — the traceback above may be "
                "incomplete. Fix based on the available information."
            )
        if self.is_loop:
            parts.append(
                "WARNING: This exact code was already tried and failed. "
                "The fix must change the logic, not just reformat."
            )
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Debugger
# ---------------------------------------------------------------------------

class Debugger:
    """
    Pure text-analysis debugger for model-generated code errors.

    Accepts a CodeResult, parses its stderr / stdout, classifies the error,
    and returns a DebugReport.  Never executes code, never makes network
    calls, never touches the filesystem.

    The fix-loop detector tracks recent code hashes in a paired list+set
    structure (O(1) lookup, O(1) eviction) so repeated identical code is
    caught reliably without degrading under load.

    analyze() is synchronous — all work is pure string processing.  Call it
    directly from async code; it is fast enough that asyncio.to_thread is
    not needed unless you are processing megabytes of stderr, which the
    executor's output cap prevents in practice.

    Usage::

        debugger = Debugger(max_loop_memory=20)
        report = debugger.analyze(result)
        prompt_addition = report.prompt_context()
    """

    def __init__(self, max_loop_memory: int = 20) -> None:
        """
        Args:
            max_loop_memory : Number of recent code hashes to retain for
                              fix-loop detection.  Oldest entries evicted
                              automatically when the limit is reached.
        """
        if max_loop_memory < 1:
            raise ValueError(
                f"max_loop_memory must be >= 1, got {max_loop_memory}"
            )
        self._max_loop_memory = max_loop_memory
        # Paired list (for insertion-order eviction) + set (for O(1) lookup).
        # Invariant: _seen_list and _seen_set always contain the same elements.
        self._seen_list: list[str] = []
        self._seen_set: set[str] = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def analyze(self, result: CodeResult) -> DebugReport:
        """
        Analyze a CodeResult and return a structured DebugReport.

        Always returns — never raises.  Unexpected parsing errors are
        caught and surfaced as UNKNOWN class reports.

        Args:
            result: CodeResult from CodeRunner.run().

        Returns:
            DebugReport
        """
        try:
            return self._analyze(result)
        except Exception as exc:  # noqa: BLE001
            # Parsing must never crash the agent loop.
            return DebugReport(
                error_class=ErrorClass.UNKNOWN,
                error_type="DebuggerInternalError",
                error_message=f"{type(exc).__name__}: {exc}",
                fix_strategy=_FIX_STRATEGIES[ErrorClass.UNKNOWN],
                raw_stderr=result.stderr or "",
                raw_stdout=result.stdout or "",
                language=result.language,
                code_hash=result.code_hash,
                truncated=result.truncated,
            )

    def reset_loop_memory(self) -> None:
        """Clear the fix-loop hash memory (e.g. when a new task starts)."""
        self._seen_list.clear()
        self._seen_set.clear()

    # ------------------------------------------------------------------
    # Internal — dispatch
    # ------------------------------------------------------------------

    def _analyze(self, result: CodeResult) -> DebugReport:
        """Core analysis dispatch — called by the public analyze() wrapper."""

        is_loop = self._record_hash(result.code_hash)
        stderr = result.stderr or ""
        stdout = result.stdout or ""

        # Timeout: first-class case, no traceback to parse.
        if result.timed_out:
            return DebugReport(
                error_class=ErrorClass.TIMEOUT,
                error_type="TimeoutError",
                error_message=(
                    f"Execution exceeded the time limit "
                    f"({result.duration_s:.1f}s elapsed)."
                ),
                fix_strategy=_FIX_STRATEGIES[ErrorClass.TIMEOUT],
                raw_stderr=stderr,
                raw_stdout=stdout,
                language=result.language,
                code_hash=result.code_hash,
                is_timeout=True,
                is_loop=is_loop,
                truncated=result.truncated,
            )

        # Blocked before spawning: no stderr to analyse.
        if result.blocked:
            return DebugReport(
                error_class=ErrorClass.UNKNOWN,
                error_type="BlockedExecution",
                error_message=result.block_reason or "execution was blocked",
                fix_strategy=_FIX_STRATEGIES[ErrorClass.UNKNOWN],
                raw_stderr=stderr,
                raw_stdout=stdout,
                language=result.language,
                code_hash=result.code_hash,
                is_loop=is_loop,
                truncated=result.truncated,
            )

        # Route to language-specific analyser.
        if result.language in ("python", "python3"):
            return self._analyze_python(
                stderr, stdout,
                result.language, result.code_hash,
                result.truncated, is_loop,
            )
        return self._analyze_shell(
            stderr, stdout,
            result.language, result.code_hash,
            result.truncated, is_loop,
        )

    # ------------------------------------------------------------------
    # Internal — language analysers
    # ------------------------------------------------------------------

    def _analyze_python(
        self,
        stderr: str,
        stdout: str,
        language: str,
        code_hash: str,
        truncated: bool,
        is_loop: bool,
    ) -> DebugReport:
        """Parse a Python traceback and classify the error."""
        error_type, error_message = self._extract_exception(stderr)
        error_class = _EXCEPTION_CLASS_MAP.get(error_type, ErrorClass.UNKNOWN)
        tb_entries = self._parse_traceback(stderr)
        line_number = self._extract_line_number(stderr, error_class, tb_entries)
        offending_name = self._extract_offending_name(error_class, error_message)

        # No exception found in stderr — fall back to stdout if non-zero exit.
        if not error_type:
            fallback = stderr.strip() or stdout.strip()
            error_type = "UnknownError"
            error_message = fallback[:500] if fallback else "no output captured"
            error_class = ErrorClass.UNKNOWN

        fix_strategy = _FIX_STRATEGIES.get(
            error_class, _FIX_STRATEGIES[ErrorClass.UNKNOWN]
        )

        return DebugReport(
            error_class=error_class,
            error_type=error_type,
            error_message=error_message,
            line_number=line_number,
            traceback=tb_entries,
            fix_strategy=fix_strategy,
            raw_stderr=stderr,
            raw_stdout=stdout,
            language=language,
            code_hash=code_hash,
            is_timeout=False,
            is_loop=is_loop,
            truncated=truncated,
            offending_name=offending_name,
        )

    def _analyze_shell(
        self,
        stderr: str,
        stdout: str,
        language: str,
        code_hash: str,
        truncated: bool,
        is_loop: bool,
    ) -> DebugReport:
        """Classify shell / interpreter errors for non-Python languages."""
        error_type = "ShellError"
        error_message = (stderr.strip() or stdout.strip())[:500]
        offending_name: Optional[str] = None

        # Most common Termux failure: tool not installed.
        m = _RE_SHELL_NOT_FOUND.search(stderr)
        if m:
            offending_name = m.group("cmd")
            error_type = "CommandNotFound"
            error_message = f"Command not found: {offending_name}"

        if not error_message:
            error_message = "non-zero exit code with no output"

        return DebugReport(
            error_class=ErrorClass.SHELL,
            error_type=error_type,
            error_message=error_message,
            fix_strategy=_FIX_STRATEGIES[ErrorClass.SHELL],
            raw_stderr=stderr,
            raw_stdout=stdout,
            language=language,
            code_hash=code_hash,
            is_timeout=False,
            is_loop=is_loop,
            truncated=truncated,
            offending_name=offending_name,
        )

    # ------------------------------------------------------------------
    # Internal — loop detection
    # ------------------------------------------------------------------

    def _record_hash(self, code_hash: str) -> bool:
        """
        Record code_hash in the loop-detection memory.
        Returns True if this hash was already present (fix loop detected).

        Empty hashes (e.g. from blocked results) are ignored — we do not
        want every blocked execution to falsely count as a loop.
        """
        if not code_hash:
            return False

        if code_hash in self._seen_set:
            return True

        # New hash — record it and evict the oldest if over capacity.
        self._seen_list.append(code_hash)
        self._seen_set.add(code_hash)

        if len(self._seen_list) > self._max_loop_memory:
            evicted = self._seen_list.pop(0)
            self._seen_set.discard(evicted)

        return False

    # ------------------------------------------------------------------
    # Internal — text extraction helpers
    # ------------------------------------------------------------------

    def _extract_exception(self, stderr: str) -> tuple[str, str]:
        """
        Extract the exception class name and message from stderr.

        Uses the last match when multiple exception lines are present
        (chained exceptions) because the final one is the root cause
        that Python actually raises from.

        Returns ("", "") when no exception line is found.
        """
        matches = _RE_EXCEPTION_LINE.findall(stderr)
        if not matches:
            return "", ""
        etype, msg = matches[-1]
        return etype.strip(), msg.strip()

    def _parse_traceback(self, stderr: str) -> list[TracebackEntry]:
        """
        Parse Python traceback frames from stderr.

        Returns entries outermost-first (matching Python's own ordering).

        Source-line extraction stops at the next frame header or at any
        line that matches the exception line pattern, preventing one frame's
        source from bleeding into the next frame's header text.
        """
        entries: list[TracebackEntry] = []
        frames = list(_RE_TB_FRAME.finditer(stderr))

        for i, m in enumerate(frames):
            file_path = m.group("file")
            func = m.group("func")

            try:
                line_no: Optional[int] = int(m.group("line"))
            except (ValueError, TypeError):
                line_no = None

            # Extract the source line: first non-empty line after this frame
            # header, stopping before the next frame header or exception line.
            source = ""
            after = stderr[m.end():]
            for ln in after.splitlines():
                stripped = ln.strip()
                if not stripped:
                    continue
                # Stop if this line is the next frame header or exception.
                if _RE_FRAME_HEADER.match(ln) or _RE_EXCEPTION_LINE.match(ln):
                    break
                source = stripped
                break  # Only want the first source line per frame.

            entries.append(TracebackEntry(
                file_path=file_path,
                line_number=line_no,
                function_name=func,
                source_line=source,
            ))

        return entries

    def _extract_line_number(
        self,
        stderr: str,
        error_class: ErrorClass,
        tb_entries: list[TracebackEntry],
    ) -> Optional[int]:
        """
        Return the most relevant line number from stderr.

        SyntaxError: use the line reported in the `File "x", line N` header
        that appears before the caret marker (Python's syntax error format).

        All others: take the line number from the innermost parsed frame,
        which avoids re-running the regex and stays consistent with the
        already-parsed TracebackEntry list.
        """
        if error_class == ErrorClass.SYNTAX:
            m = _RE_SYNTAX_LINE.search(stderr)
            if m:
                try:
                    return int(m.group("line"))
                except ValueError:
                    pass

        # Use the innermost frame from already-parsed entries.
        if tb_entries and tb_entries[-1].line_number is not None:
            return tb_entries[-1].line_number

        return None

    def _extract_offending_name(
        self,
        error_class: ErrorClass,
        error_message: str,
    ) -> Optional[str]:
        """
        Extract a symbol name from the error message for targeted errors.
        Returned in DebugReport.offending_name and included in prompt context.
        """
        if error_class == ErrorClass.IMPORT:
            m = _RE_MODULE_NAME.search(error_message)
            if m:
                return m.group("name")

        if error_class == ErrorClass.NAME:
            m = _RE_NAME_NAME.search(error_message)
            if m:
                return m.group("name")

        if error_class == ErrorClass.ATTRIBUTE:
            m = _RE_ATTR_NAME.search(error_message)
            if m:
                return m.group("name")

        return None
