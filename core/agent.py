"""
agent/core/agent.py

Main autonomous agent controller.
Coordinates all modules and drives the task execution + fix loop.

Responsibilities:
- Receive tasks from Telegram or terminal interfaces
- Classify task intent via LLM routing (with fast keyword fallback)
- Dispatch to Executor, CodeRunner, FileManager, or ProjectScanner
- Drive the autonomous debug-and-fix retry loop with Debugger
- Handle project-level tasks: scan dir, read files, fix bugs, write back
- Surface structured results back to the interface layer
- Maintain bounded in-memory task history
"""

import asyncio
import inspect
import logging
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable, Optional

from core.code_runner import CodeResult, CodeRunner
from core.debugger import DebugReport, Debugger
from core.executor import ExecutionResult, Executor
from core.file_manager import FileManager, FileResult
from memory.db import Database

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Task intent classification
# ---------------------------------------------------------------------------

class TaskIntent(Enum):
    SHELL    = auto()   # Run a shell command directly
    CODE     = auto()   # Generate and execute code
    FILE     = auto()   # File read / write / list operation
    PROJECT  = auto()   # Scan a project dir and fix bugs in it
    DATA     = auto()   # Read a file and answer a question about its content
    QUESTION = auto()   # Pure text question — no execution
    UNKNOWN  = auto()   # Fallback — treated as CODE


class TaskStatus(Enum):
    PENDING   = "pending"
    RUNNING   = "running"
    SUCCESS   = "success"
    FAILED    = "failed"
    CANCELLED = "cancelled"
    TIMEOUT   = "timeout"


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class TaskRequest:
    prompt: str
    user_id: str = "terminal"
    task_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    intent: TaskIntent = TaskIntent.UNKNOWN
    language: str = "python"
    timeout: Optional[int] = None
    max_retries: int = 3


@dataclass
class TaskResult:
    task_id: str
    status: TaskStatus
    output: str
    error: str = ""
    attempts: int = 1
    duration_s: float = 0.0
    intent: TaskIntent = TaskIntent.UNKNOWN
    debug_summary: str = ""

    @property
    def success(self) -> bool:
        return self.status == TaskStatus.SUCCESS

    def summary(self) -> str:
        attempts_str = f" ({self.attempts} attempts)" if self.attempts > 1 else ""
        return f"[{self.status.value.upper()}]{attempts_str} {self.duration_s:.2f}s"


# Progress callback — sync or async
ProgressCallback = Callable[[str, str], Any]


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# Fast-path keyword prefixes — avoids an LLM call for obvious cases.
_SHELL_PREFIXES: tuple[str, ...] = (
    "run ", "execute ", "$ ", "shell:", "cmd:",
)
_FILE_PREFIXES: tuple[str, ...] = (
    "read file", "write file", "create file", "list files",
    "show file", "edit file", "delete file", "append to",
)
_PROJECT_PREFIXES: tuple[str, ...] = (
    "scan ", "scan project", "fix project", "fix bugs in",
    "review project", "check project", "analyse project", "analyze project",
    "fix all bugs", "debug project",
)
_QUESTION_PREFIXES: tuple[str, ...] = (
    "what is", "what are", "how do", "explain",
    "describe", "why ", "who ", "when ", "where ",
)

# Signals that a prompt wants to READ a file and answer a question about it
# (not fix bugs, not run code — just read and respond).
_DATA_QUERY_SIGNALS: tuple[str, ...] = (
    "tell me", "from it", "from the file", "what is the",
    "what are the", "show me", "extract", "read and",
    "get the", "find the", "parse", "summarise", "summarize",
)

# Non-source file extensions — never treated as code to fix.
_DATA_EXTENSIONS: frozenset[str] = frozenset({
    ".json", ".csv", ".xml", ".yaml", ".yml", ".toml",
    ".ini", ".cfg", ".log", ".txt", ".md", ".rst",
})

_MAX_HISTORY: int = 50

# File extensions considered source code for project scanning.
_SOURCE_EXTENSIONS: frozenset[str] = frozenset({
    ".py", ".js", ".ts", ".sh", ".rb", ".go", ".java", ".c", ".cpp",
    ".h", ".rs", ".kt", ".swift", ".php", ".lua",
})

# Max single file size we'll read and send to the model (bytes).
_MAX_FILE_READ_BYTES: int = 32 * 1024   # 32 KB per file

# Max total context we'll build for a project scan (characters).
_MAX_PROJECT_CONTEXT_CHARS: int = 60_000


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

class Agent:
    """
    Autonomous agent controller.

    Coordinates Executor, CodeRunner, FileManager, Debugger, and a model
    provider to autonomously execute tasks and fix generated code.

    Project scanning flow:
        1. Recursively read source files from the given path.
        2. Send file contents to the model asking it to identify bugs.
        3. For each file the model wants to fix, ask it to produce the
           corrected full file content.
        4. Write fixes back via FileManager (atomic write).
        5. Optionally run the fixed code to verify.

    Usage::

        agent = Agent(config, executor, code_runner, file_manager,
                      debugger, model_provider)
        result = await agent.run_task(TaskRequest(prompt="scan ~/myproject and fix bugs"))
    """

    def __init__(
        self,
        config: dict[str, Any],
        executor: Executor,
        code_runner: CodeRunner,
        file_manager: FileManager,
        debugger: Debugger,
        model_provider: Any,
        db: Optional["Database"] = None,
    ) -> None:
        self._config = config
        self._executor = executor
        self._code_runner = code_runner
        self._file_manager = file_manager
        self._debugger = debugger
        self._model = model_provider
        self._db: Optional[Database] = db   # None = pattern memory disabled

        self._default_timeout: int = int(config.get("default_timeout", 30))
        self._default_retries: int = int(config.get("default_max_retries", 3))

        self._history: deque[TaskResult] = deque(maxlen=_MAX_HISTORY)
        self._active: dict[str, asyncio.Task] = {}
        self._callbacks: dict[str, ProgressCallback] = {}

        # Conversation memory — list of {role, content} dicts kept per session.
        # Only used for QUESTION and DATA intents where context matters.
        # Capped at _MAX_CONV_TURNS * 2 messages (user + assistant pairs).
        self._conversation: list[dict[str, str]] = []
        self._max_conv_turns: int = int(config.get("max_conv_turns", 10))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run_task(
        self,
        request: TaskRequest,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> TaskResult:
        """Execute a task and return a structured TaskResult. Never raises."""
        task_id = request.task_id
        start = time.monotonic()

        if progress_callback is not None:
            self._callbacks[task_id] = progress_callback

        result: Optional[TaskResult] = None
        try:
            task = asyncio.create_task(self._execute_task(request))
            self._active[task_id] = task
            result = await task

        except asyncio.CancelledError:
            result = TaskResult(
                task_id=task_id, status=TaskStatus.CANCELLED,
                output="", error="Task was cancelled.", intent=request.intent,
            )

        except Exception as exc:
            logger.exception("Unhandled error in run_task for %s", task_id)
            result = TaskResult(
                task_id=task_id, status=TaskStatus.FAILED,
                output="", error=f"Unexpected agent error: {type(exc).__name__}: {exc}",
                intent=request.intent,
            )

        finally:
            self._active.pop(task_id, None)
            self._callbacks.pop(task_id, None)

        result.duration_s = round(time.monotonic() - start, 3)
        self._history.append(result)
        logger.info("Task %s → %s", task_id, result.summary())
        return result

    # Alias used by terminal mode in main.py
    async def execute_task(
        self,
        request: TaskRequest,
        on_update: Optional[Callable[[str], Any]] = None,
    ) -> TaskResult:
        """Thin wrapper around run_task that adapts the on_update callback."""
        async def _cb(task_id: str, message: str) -> None:
            if on_update:
                if asyncio.iscoroutinefunction(on_update):
                    await on_update(message)
                else:
                    on_update(message)

        return await self.run_task(request, progress_callback=_cb if on_update else None)

    async def cancel_task(self, task_id: str) -> bool:
        task = self._active.get(task_id)
        if task is None or task.done():
            return False
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass
        return True

    def get_history(self, limit: int = 10) -> list[TaskResult]:
        items = list(self._history)
        return list(reversed(items[-limit:]))

    def get_active_task_ids(self) -> list[str]:
        return list(self._active.keys())

    def clear_conversation(self) -> int:
        """
        Clear the in-memory conversation history for this session.
        Returns the number of messages that were cleared.
        """
        count = len(self._conversation)
        self._conversation.clear()
        return count

    def get_conversation(self) -> list[dict[str, str]]:
        """Return a copy of the current conversation history."""
        return list(self._conversation)

    def _record_exchange(self, user_prompt: str, assistant_reply: str) -> None:
        """
        Append a user/assistant pair to the conversation history.
        Trims oldest pairs when the cap is reached.
        """
        self._conversation.append({"role": "user",      "content": user_prompt})
        self._conversation.append({"role": "assistant",  "content": assistant_reply})
        # Keep only the last N turns (each turn = 2 messages)
        max_messages = self._max_conv_turns * 2
        if len(self._conversation) > max_messages:
            self._conversation = self._conversation[-max_messages:]

    # ------------------------------------------------------------------
    # Internal — orchestration
    # ------------------------------------------------------------------

    async def _execute_task(self, request: TaskRequest) -> TaskResult:
        timeout = request.timeout or self._default_timeout
        max_retries = (
            request.max_retries if request.max_retries >= 0
            else self._default_retries
        )

        await self._progress(request.task_id, "Routing task…")
        intent = await self._classify_intent(request)
        logger.debug("Task %s classified as %s", request.task_id, intent.name)

        if intent == TaskIntent.SHELL:
            return await self._handle_shell(request, intent, timeout)
        if intent == TaskIntent.FILE:
            return await self._handle_file(request, intent, timeout)
        if intent == TaskIntent.QUESTION:
            return await self._handle_question(request, intent)
        if intent == TaskIntent.PROJECT:
            return await self._handle_project(request, intent, timeout, max_retries)
        if intent == TaskIntent.DATA:
            return await self._handle_data(request, intent, timeout)
        # CODE and UNKNOWN → code generation + fix loop
        return await self._handle_code(request, intent, timeout, max_retries)

    # ------------------------------------------------------------------
    # Internal — intent handlers
    # ------------------------------------------------------------------

    async def _handle_shell(self, request, intent, timeout) -> TaskResult:
        command = _strip_prefix(request.prompt, _SHELL_PREFIXES)
        await self._progress(request.task_id, f"Running: `{command}`")

        exec_result: ExecutionResult = await self._executor.run(
            command=command, timeout=timeout,
        )
        if exec_result.success:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.SUCCESS,
                output=exec_result.stdout or "(no output)", intent=intent,
            )
        status = TaskStatus.TIMEOUT if exec_result.timed_out else TaskStatus.FAILED
        return TaskResult(
            task_id=request.task_id, status=status,
            output=exec_result.stdout, error=exec_result.stderr or exec_result.summary(),
            intent=intent,
        )

    async def _handle_file(self, request, intent, timeout) -> TaskResult:
        prompt_lower = request.prompt.lower()

        if "list" in prompt_lower:
            await self._progress(request.task_id, "Listing workspace…")
            file_result: FileResult = await self._file_manager.listdir()
            if file_result.ok:
                entries = file_result.data or []
                lines = [
                    f"{e['type']:7}  {e['size']:>8}  {e['name']}"
                    for e in entries
                ]
                return TaskResult(
                    task_id=request.task_id, status=TaskStatus.SUCCESS,
                    output="\n".join(lines) if lines else "(empty)", intent=intent,
                )
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error=file_result.error, intent=intent,
            )

        await self._progress(request.task_id, "Generating file command…")
        system = (
            "You are a file operation assistant running inside Termux on Android. "
            "Respond with ONLY a single shell command that fulfills the request. "
            "No explanation. No markdown. Just the raw command string."
        )
        command = (await self._call_model(request.prompt, system=system)).strip().strip("`")

        if not command:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error="Model returned an empty command.", intent=intent,
            )

        await self._progress(request.task_id, f"Running: `{command}`")
        exec_result = await self._executor.run(command=command, timeout=timeout)

        if exec_result.success:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.SUCCESS,
                output=exec_result.stdout or "(no output)", intent=intent,
            )
        return TaskResult(
            task_id=request.task_id, status=TaskStatus.FAILED,
            output=exec_result.stdout,
            error=exec_result.stderr or exec_result.summary(), intent=intent,
        )

    async def _handle_question(self, request, intent) -> TaskResult:
        await self._progress(request.task_id, "Thinking…")
        system = (
            "You are a helpful assistant running inside Termux on Android. "
            "Answer the user's question concisely and accurately. "
            "You have access to the conversation history shown above."
        )
        # Pass current conversation history so the model has context
        history = list(self._conversation) if self._conversation else None
        answer = await self._call_model(
            request.prompt, system=system, history=history
        )
        if not answer.strip():
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error="Model returned an empty answer.", intent=intent,
            )
        # Record this exchange for future turns
        self._record_exchange(request.prompt, answer.strip())
        return TaskResult(
            task_id=request.task_id, status=TaskStatus.SUCCESS,
            output=answer.strip(), intent=intent,
        )

    async def _handle_code(self, request, intent, timeout, max_retries) -> TaskResult:
        self._debugger.reset_loop_memory()

        await self._progress(request.task_id, "Generating code…")
        system_gen = (
            f"You are a {request.language} code generator running inside "
            f"Termux on Android. "
            f"Write ONLY the raw {request.language} code that fulfills the task. "
            f"No explanation. No markdown. No code fences. "
            f"Output only executable code."
        )
        code = _strip_code_fences(
            await self._call_model(request.prompt, system=system_gen)
        )

        if not code:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error="Model returned empty code on initial generation.",
                intent=intent,
            )

        last_debug_summary = ""
        attempt = 0
        last_failed_code = ""
        last_report: Optional[DebugReport] = None

        while attempt <= max_retries:
            attempt += 1
            await self._progress(
                request.task_id,
                f"Running code (attempt {attempt}/{max_retries + 1})…",
            )
            code_result: CodeResult = await self._code_runner.run(
                code=code, language=request.language, timeout=timeout,
            )

            if code_result.ok:
                # --- Save successful fix pattern to memory ---
                if attempt > 1 and last_failed_code and self._db is not None:
                    await self._save_pattern(last_report, last_failed_code, code)
                return TaskResult(
                    task_id=request.task_id, status=TaskStatus.SUCCESS,
                    output=code_result.stdout or "(no output)",
                    attempts=attempt, intent=intent,
                )

            report: DebugReport = self._debugger.analyze(code_result)
            last_report = report
            last_failed_code = code
            last_debug_summary = f"{report.error_type}: {report.error_message}"
            logger.debug("Task %s attempt %d: %s", request.task_id, attempt, last_debug_summary)

            if attempt > max_retries:
                break

            await self._progress(
                request.task_id,
                f"Error: {report.error_type}. Generating fix…",
            )

            # --- Inject past-fix examples from memory ---
            memory_block = await self._build_memory_hint(report)

            system_fix = (
                f"You are a {request.language} debugger. "
                f"Fix the code based on the error report below. "
                f"Output ONLY the corrected raw code. "
                f"No explanation. No markdown. No code fences."
            )
            fix_prompt = (
                f"Original task:\n{request.prompt}\n\n"
                f"Failed code:\n{code}\n\n"
                f"Error report:\n{report.prompt_context()}"
                + (f"\n\n{memory_block}" if memory_block else "")
            )
            fixed = _strip_code_fences(
                await self._call_model(fix_prompt, system=system_fix)
            )
            if not fixed:
                last_debug_summary = f"{report.error_type}: model returned empty fix."
                break
            code = fixed

        return TaskResult(
            task_id=request.task_id, status=TaskStatus.FAILED,
            output="", error=last_debug_summary or "All fix attempts exhausted.",
            attempts=attempt, intent=intent, debug_summary=last_debug_summary,
        )

    # ------------------------------------------------------------------
    # Internal — PROJECT handler
    # ------------------------------------------------------------------

    async def _handle_data(self, request, intent, timeout) -> TaskResult:
        """
        Read a file (any type) and answer a question about its content.

        Used when the user says things like:
          "scan /path/to/file.json and tell me the temperature"
          "read data.csv and show me the totals"
          "from /tmp/log.txt what errors occurred?"

        Unlike _handle_project, this never tries to fix the file —
        it just reads it and passes the content + question to the model.
        Large files are trimmed to fit in context.
        """
        await self._progress(request.task_id, "Extracting file path…")
        path_str = await self._extract_project_path(request.prompt)

        if not path_str:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="",
                error=(
                    "Could not find a file path in your prompt. "
                    "Example: read /path/to/file.json and tell me the temperature"
                ),
                intent=intent,
            )

        file_path = Path(path_str).expanduser().resolve()

        if not file_path.exists():
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error=f"File not found: {file_path}",
                intent=intent,
            )

        if file_path.is_dir():
            # User pointed at a dir — redirect to project handler
            return await self._handle_project(
                request, TaskIntent.PROJECT, timeout, self._default_retries
            )

        await self._progress(request.task_id, f"Reading {file_path.name}…")
        try:
            raw = file_path.read_bytes()
        except OSError as exc:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error=f"Cannot read file: {exc}", intent=intent,
            )

        # Extract the question BEFORE processing
        question = _extract_question_from_prompt(request.prompt, path_str)

        # Pre-process structured files in Python — extract only relevant
        # fields so the model gets a small focused context, not the whole file.
        # This is what was causing the timeout on cairo_weather.json (35 KB).
        await self._progress(request.task_id, "Processing file…")
        file_content, was_preprocessed = _preprocess_data_file(
            raw, file_path.suffix.lower(), question
        )

        await self._progress(request.task_id, "Analysing…")
        system = (
            "You are a data analyst. "
            "Answer the question directly and concisely based on the data shown. "
            "Do not describe the structure — just answer the question."
        )
        note = " [pre-processed: key fields extracted]" if was_preprocessed else ""
        prompt = (
            f"File: {file_path.name}{note}\n\n"
            f"Data:\n{file_content}\n\n"
            f"Question: {question}"
        )

        # Include conversation history so follow-up questions work
        # e.g. "what about tomorrow?" after reading a weather file
        history = list(self._conversation) if self._conversation else None
        answer = await self._call_model(
            prompt, system=system, max_tokens=256, history=history
        )

        if not answer.strip():
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error="Model returned empty answer.", intent=intent,
            )
        # Record as a short exchange (use question, not the full file content)
        self._record_exchange(question, answer.strip())
        return TaskResult(
            task_id=request.task_id, status=TaskStatus.SUCCESS,
            output=answer.strip(), intent=intent,
        )

    async def _handle_project(self, request, intent, timeout, max_retries) -> TaskResult:
        """
        Scan a project directory and fix bugs file-by-file.

        Key design: each file is analysed INDIVIDUALLY — never batch-sent.
        This keeps each LLM call small enough for a 3B model to handle
        within the timeout on CPU, regardless of project size.

        Flow per file:
          1. Read the file content.
          2. Ask the model: does this file have bugs? (short focused call)
          3. If yes: ask the model for the full fixed content.
          4. Write back atomically via FileManager.
        """
        await self._progress(request.task_id, "Extracting project path…")
        path_str = await self._extract_project_path(request.prompt)

        if not path_str:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="",
                error=(
                    "Could not determine a project path from your prompt. "
                    "Example: scan /path/to/project and fix bugs"
                ),
                intent=intent,
            )

        project_path = Path(path_str).expanduser().resolve()

        if not project_path.exists():
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error=f"Path does not exist: {project_path}",
                intent=intent,
            )

        if not project_path.is_dir():
            return await self._handle_single_file_fix(
                request, intent, timeout, max_retries, project_path
            )

        await self._progress(request.task_id, f"Scanning {project_path} …")
        files = _collect_source_files(project_path)

        if not files:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.SUCCESS,
                output=f"No source files found in {project_path}",
                intent=intent,
            )

        await self._progress(
            request.task_id,
            f"Found {len(files)} source file(s). Analysing one by one…",
        )

        fixed_files:  list[str] = []
        failed_files: list[str] = []
        clean_files:  list[str] = []
        summary_lines: list[str] = [
            f"Project: {project_path}",
            f"Files scanned: {len(files)}",
            "",
        ]

        system_scan = (
            "You are a code reviewer. You will be shown ONE file. "
            "If it has bugs, respond EXACTLY:\n"
            "BUGS: <one concise line describing all bugs>\n"
            "If the file is clean, respond with exactly: CLEAN"
        )
        system_fix = (
            "You are a code fixer. Fix the bugs in the file shown. "
            "Output ONLY the complete corrected file content. "
            "No explanations. No markdown. No code fences."
        )

        for i, file_path in enumerate(files, 1):
            rel = str(file_path.relative_to(project_path)
                      if file_path.is_absolute() else file_path)
            await self._progress(
                request.task_id,
                f"[{i}/{len(files)}] Checking {file_path.name}…",
            )

            try:
                raw = file_path.read_bytes()
            except OSError as exc:
                failed_files.append(rel)
                summary_lines.append(f"  ✗ {rel} — cannot read: {exc}")
                continue

            if len(raw) > _MAX_FILE_READ_BYTES:
                raw = raw[:_MAX_FILE_READ_BYTES]
            content_str = raw.decode("utf-8", errors="replace")

            # --- Scan this single file ---
            scan_prompt = f"File: {file_path}\n\n{content_str}"
            scan_resp = (
                await self._call_model(scan_prompt, system=system_scan, max_tokens=128)
            ).strip()

            if not scan_resp or "CLEAN" in scan_resp.upper():
                clean_files.append(rel)
                continue

            # Extract bug description
            bug_desc = scan_resp
            if scan_resp.upper().startswith("BUGS:"):
                bug_desc = scan_resp[5:].strip()

            await self._progress(request.task_id, f"  Fixing {file_path.name}…")

            fix_prompt = (
                f"File: {file_path}\n"
                f"Bugs: {bug_desc}\n\n"
                f"{content_str}"
            )
            fixed_content = _strip_code_fences(
                await self._call_model(fix_prompt, system=system_fix, max_tokens=2048)
            )

            if not fixed_content.strip():
                failed_files.append(rel)
                summary_lines.append(f"  ✗ {rel} — model returned empty fix")
                continue

            try:
                write_result = await self._file_manager.write(
                    str(file_path), fixed_content, create_parents=False
                )
                if write_result.ok:
                    fixed_files.append(rel)
                    summary_lines.append(f"  ✓ {rel} — {bug_desc}")
                else:
                    failed_files.append(rel)
                    summary_lines.append(
                        f"  ✗ {rel} — write failed: {write_result.error}"
                    )
            except Exception as exc:
                failed_files.append(rel)
                summary_lines.append(f"  ✗ {rel} — error: {exc}")

        summary_lines.append("")
        summary_lines.append(
            f"Result: {len(fixed_files)} fixed, "
            f"{len(clean_files)} clean, "
            f"{len(failed_files)} failed."
        )

        final_status = (
            TaskStatus.FAILED if (not fixed_files and failed_files)
            else TaskStatus.SUCCESS
        )
        return TaskResult(
            task_id=request.task_id,
            status=final_status,
            output="\n".join(summary_lines),
            error="" if not failed_files else f"{len(failed_files)} file(s) failed.",
            intent=intent,
        )

    async def _handle_single_file_fix(
        self,
        request: TaskRequest,
        intent: TaskIntent,
        timeout: int,
        max_retries: int,
        file_path: Path,
    ) -> TaskResult:
        """Fix bugs in a single source code file."""
        # Redirect non-source files (json, csv, txt…) to the data handler
        if file_path.suffix.lower() in _DATA_EXTENSIONS:
            return await self._handle_data(request, TaskIntent.DATA, timeout)

        await self._progress(request.task_id, f"Reading {file_path.name}…")
        try:
            content = file_path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error=f"Cannot read file: {exc}", intent=intent,
            )

        await self._progress(request.task_id, "Analysing and fixing…")
        system = (
            "You are a code fixer. "
            "Find and fix all bugs in the given file. "
            "Output ONLY the complete corrected file content. "
            "No explanations. No markdown. No code fences."
        )
        prompt = f"File: {file_path.name}\n\nContent:\n{content}"
        fixed = _strip_code_fences(
            await self._call_model(prompt, system=system, max_tokens=4096)
        )

        if not fixed.strip():
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error="Model returned empty fix.", intent=intent,
            )

        try:
            write_result = await self._file_manager.write(
                str(file_path), fixed, create_parents=False
            )
            if write_result.ok:
                return TaskResult(
                    task_id=request.task_id, status=TaskStatus.SUCCESS,
                    output=f"✓ Fixed: {file_path}", intent=intent,
                )
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error=f"Write failed: {write_result.error}", intent=intent,
            )
        except Exception as exc:
            return TaskResult(
                task_id=request.task_id, status=TaskStatus.FAILED,
                output="", error=str(exc), intent=intent,
            )

    # ------------------------------------------------------------------
    # Internal — model calls
    # ------------------------------------------------------------------
    # Internal — few-shot memory helpers
    # ------------------------------------------------------------------

    async def _save_pattern(
        self,
        report: "DebugReport",
        broken_code: str,
        working_code: str,
    ) -> None:
        """
        Persist a confirmed (error → fix) pattern to the database.
        Called only when a fix attempt succeeds after at least one failure.
        Silently skipped when db is None.
        """
        if self._db is None:
            return
        try:
            # Store the first 300 chars of the broken code as the snippet.
            # Short enough to be a useful "fingerprint", not a full copy.
            snippet = broken_code.strip()[:300]
            fix_excerpt = working_code.strip()[:800]
            await self._db.save_fix_pattern(
                error_class=report.error_class.name,
                error_type=report.error_type,
                broken_snippet=snippet,
                working_fix=fix_excerpt,
                offending_name=report.offending_name or "",
            )
            logger.debug(
                "Saved fix pattern: %s / %s (name=%s)",
                report.error_class.name, report.error_type,
                report.offending_name,
            )
        except Exception as exc:
            # Pattern saving must never interrupt the agent loop.
            logger.warning("Could not save fix pattern: %s", exc)

    async def _build_memory_hint(self, report: "DebugReport") -> str:
        """
        Query the database for past successful fixes matching this error.
        Returns a formatted hint block to inject into the fix prompt,
        or an empty string when nothing useful is found.
        """
        if self._db is None:
            return ""
        try:
            patterns = await self._db.get_fix_patterns(
                error_class=report.error_class.name,
                error_type=report.error_type,
                limit=2,
            )
            if not patterns:
                return ""

            lines = ["--- Past fixes that worked for this error type ---"]
            for p in patterns:
                times = p["success_count"]
                name = f" (symbol: {p['offending_name']})" if p["offending_name"] else ""
                lines.append(
                    f"[seen {times}x] {p['error_type']}{name}\n"
                    f"  Fix applied:\n{p['working_fix'][:400]}"
                )
            lines.append("--- Apply similar logic if relevant ---")
            return "\n".join(lines)
        except Exception as exc:
            logger.warning("Could not retrieve fix patterns: %s", exc)
            return ""

    # ------------------------------------------------------------------

    async def _call_model(
        self,
        prompt: str,
        system: str = "",
        max_tokens: int = 1024,
        history: Optional[list[dict[str, str]]] = None,
    ) -> str:
        try:
            return await self._model.complete(
                prompt=prompt, system=system, max_tokens=max_tokens,
                history=history,
            )
        except Exception as exc:
            logger.error("Model call failed: %s: %s", type(exc).__name__, exc)
            return ""

    async def _extract_project_path(self, prompt: str) -> str:
        """
        Extract a filesystem path from the user's prompt.
        First tries regex (fast, no LLM cost), then falls back to LLM.
        """
        import re
        # Match common path patterns: ~/..., /absolute/..., ./relative/..., plain word
        m = re.search(
            r'(?:^|[\s\'"])('
            r'(?:~/|\.{0,2}/)[^\s\'"]+|'   # ~/... or /... or ./...
            r'[A-Za-z0-9_\-]+(?:/[A-Za-z0-9_\-\.]+)+'  # word/word/...
            r')',
            prompt,
        )
        if m:
            return m.group(1).strip()

        # LLM fallback
        system = (
            "Extract the filesystem path from the user's message. "
            "Respond with ONLY the path string. "
            "No explanation. If there is no path, respond with: NONE"
        )
        result = (await self._call_model(prompt, system=system, max_tokens=64)).strip()
        return "" if result.upper() == "NONE" or not result else result

    # ------------------------------------------------------------------
    # Internal — intent classification
    # ------------------------------------------------------------------

    async def _classify_intent(self, request: TaskRequest) -> TaskIntent:
        """
        Two-stage intent classification:
          1. Fast keyword prefix match (no LLM cost).
          2. LLM routing call only when keywords don't match.
        """
        if request.intent != TaskIntent.UNKNOWN:
            return request.intent

        prompt_lower = request.prompt.lower().strip()

        # Fast-path keyword checks

        # DATA: "scan/read X and tell me Y" — file read + question.
        # Must be checked BEFORE PROJECT so "scan X and tell me" doesn't
        # get routed to the bug-fixer.
        _has_data_signal = any(sig in prompt_lower for sig in _DATA_QUERY_SIGNALS)
        _has_path_like = any(
            c in prompt_lower for c in ("/", "~", "./")
        ) or any(
            prompt_lower.endswith(ext) or (f"{ext} " in prompt_lower)
            for ext in _DATA_EXTENSIONS
        )
        if _has_data_signal and _has_path_like:
            return TaskIntent.DATA

        if any(prompt_lower.startswith(p) for p in _PROJECT_PREFIXES):
            # Only route to PROJECT if there's no data-query signal.
            # "scan X and tell me" → DATA, "scan X and fix bugs" → PROJECT
            if not _has_data_signal:
                return TaskIntent.PROJECT
        if any(kw in prompt_lower for kw in (
            "fix bugs in", "scan project", "fix all bugs", "review project",
            "check project", "debug project",
        )):
            return TaskIntent.PROJECT
        if any(prompt_lower.startswith(p) for p in _SHELL_PREFIXES):
            return TaskIntent.SHELL
        if any(prompt_lower.startswith(p) for p in _FILE_PREFIXES):
            return TaskIntent.FILE
        if any(prompt_lower.startswith(p) for p in _QUESTION_PREFIXES):
            return TaskIntent.QUESTION

        # LLM routing — only reached when keywords don't match
        router_system = (
            "You are a task router. Classify the user's request into EXACTLY ONE category:\n"
            "  SHELL    - run a shell/terminal command\n"
            "  CODE     - generate and run code to accomplish a task\n"
            "  FILE     - read, write, list, or manage files\n"
            "  PROJECT  - scan a code directory and fix bugs in source files\n"
            "  DATA     - read a data file (json/csv/txt/log) and answer a question about it\n"
            "  QUESTION - answer a question without running anything\n"
            "Respond with ONLY the category word."
        )
        raw = await self._call_model(
            request.prompt, system=router_system, max_tokens=10
        )
        intent_str = raw.strip().upper()

        mapping = {
            "SHELL": TaskIntent.SHELL,
            "CODE": TaskIntent.CODE,
            "FILE": TaskIntent.FILE,
            "PROJECT": TaskIntent.PROJECT,
            "DATA": TaskIntent.DATA,
            "QUESTION": TaskIntent.QUESTION,
        }
        return mapping.get(intent_str, TaskIntent.CODE)

    # ------------------------------------------------------------------
    # Internal — progress delivery
    # ------------------------------------------------------------------

    async def _progress(self, task_id: str, message: str) -> None:
        callback = self._callbacks.get(task_id)
        if callback is None:
            return
        try:
            result = callback(task_id, message)
            if inspect.isawaitable(result):
                await result
        except Exception as exc:
            logger.warning("Progress callback error for task %s: %s", task_id, exc)


# ---------------------------------------------------------------------------
# Module-level pure helpers
# ---------------------------------------------------------------------------

def _strip_prefix(prompt: str, prefixes: tuple[str, ...]) -> str:
    prompt_lower = prompt.lower()
    for prefix in prefixes:
        if prompt_lower.startswith(prefix):
            return prompt[len(prefix):].strip()
    return prompt.strip()


def _strip_code_fences(text: str) -> str:
    """Remove Markdown code fences from model output."""
    text = text.strip()
    if not text.startswith("```"):
        return text
    newline = text.find("\n")
    if newline == -1:
        return ""
    text = text[newline + 1:]
    if text.endswith("```"):
        last_fence = text.rfind("```")
        text = text[:last_fence].rstrip()
    return text.strip()


def _collect_source_files(project_path: Path) -> list[Path]:
    """
    Walk project_path and return source files up to size limits.
    Skips hidden dirs, __pycache__, node_modules, .git, venv, etc.
    """
    _SKIP_DIRS = frozenset({
        ".git", "__pycache__", "node_modules", ".venv", "venv",
        "env", ".env", "dist", "build", ".idea", ".vscode",
    })

    result: list[Path] = []
    for p in sorted(project_path.rglob("*")):
        # Skip hidden and blacklisted directories
        if any(part.startswith(".") or part in _SKIP_DIRS for part in p.parts):
            continue
        if p.is_file() and p.suffix in _SOURCE_EXTENSIONS:
            result.append(p)
    return result


def _build_project_context(
    files: list[Path],
) -> tuple[str, dict[str, tuple[Path, str]]]:
    """
    Build a combined text context from source files for the model.

    Returns:
        context_block : formatted string of all file contents
        file_map      : {relative_str -> (abs_path, content)}
    """
    file_map: dict[str, tuple[Path, str]] = {}
    parts: list[str] = []
    total_chars = 0

    for f in files:
        try:
            raw = f.read_bytes()
        except OSError:
            continue

        # Truncate per-file
        if len(raw) > _MAX_FILE_READ_BYTES:
            raw = raw[:_MAX_FILE_READ_BYTES]
        content = raw.decode("utf-8", errors="replace")

        rel = str(f)  # will be filtered by model using the full path
        # Use a short relative-looking key for readability
        try:
            # Try to get the path relative to the project root
            # We don't have the root here, so store the full path as key
            pass
        except Exception:
            pass

        entry = f"--- FILE: {f} ---\n{content}\n"

        if total_chars + len(entry) > _MAX_PROJECT_CONTEXT_CHARS:
            break

        parts.append(entry)
        file_map[str(f)] = (f, content)
        total_chars += len(entry)

    return "\n".join(parts), file_map


def _parse_bug_report(
    model_response: str,
    file_map: dict[str, tuple[Path, str]],
) -> list[tuple[str, str, str]]:
    """
    Parse the model's bug report into a list of (rel_path, bug_desc, content).

    The model is asked to respond in:
        FILE: <path>
        BUGS: <description>
    """
    import re
    result: list[tuple[str, str, str]] = []

    blocks = re.findall(
        r"FILE:\s*(.+?)\s*\nBUGS:\s*(.+?)(?=\nFILE:|\Z)",
        model_response,
        re.DOTALL,
    )

    for raw_path, bug_desc in blocks:
        raw_path = raw_path.strip()
        bug_desc = bug_desc.strip()

        # Match against known files (exact or suffix match)
        matched_key: Optional[str] = None
        for key in file_map:
            if key == raw_path or key.endswith(raw_path) or raw_path.endswith(key):
                matched_key = key
                break

        if matched_key is None:
            continue

        abs_path, content = file_map[matched_key]
        result.append((str(abs_path), bug_desc, content))

    return result


def _extract_question_from_prompt(prompt: str, path_str: str) -> str:
    """
    Given a prompt like "scan /path/to/file.json and tell me the temperature",
    extract just the question part: "tell me the temperature".

    Strategy: find the path in the prompt, then take everything after
    common connectors ("and", "then", ":", " — ").
    Falls back to returning the full prompt if nothing matches.
    """
    import re

    # Remove the path itself from the prompt
    cleaned = prompt.replace(path_str, "").strip()

    # Strip common leading connectors
    cleaned = re.sub(
        r"^(scan|read|open|parse|check|look at|analyse|analyze)\s*", "",
        cleaned, flags=re.I,
    ).strip()
    cleaned = re.sub(
        r"^(and|then|,|:|—|-)\s*", "",
        cleaned, flags=re.I,
    ).strip()

    return cleaned if cleaned else prompt


def _preprocess_data_file(
    raw: bytes,
    ext: str,
    question: str,
) -> tuple[str, bool]:
    """
    Pre-process a data file before sending to the model.

    For JSON and CSV, extract only the fields that are likely relevant
    to the question, producing a compact summary instead of the raw file.
    For other types, return the raw text trimmed to 6 KB.

    Returns:
        (content_str, was_preprocessed)
        was_preprocessed=True means the content was reduced/summarised.
    """
    import json as _json
    import csv as _csv
    import io

    text = raw.decode("utf-8", errors="replace")

    # --- JSON ---
    if ext == ".json":
        try:
            data = _json.loads(text)
            summary = _json_smart_extract(data, question)
            if summary:
                return summary, True
        except Exception:
            pass

    # --- CSV ---
    if ext == ".csv":
        try:
            reader = _csv.DictReader(io.StringIO(text))
            rows = list(reader)
            if rows:
                headers = list(rows[0].keys())
                # Keep only first 20 rows to stay small
                preview = rows[:20]
                lines = [", ".join(headers)]
                for r in preview:
                    lines.append(", ".join(str(r.get(h, "")) for h in headers))
                if len(rows) > 20:
                    lines.append(f"... ({len(rows) - 20} more rows)")
                return "\n".join(lines), True
        except Exception:
            pass

    # --- Fallback: trim to 6 KB ---
    _MAX = 6 * 1024
    trimmed = text[:_MAX]
    return (trimmed + "\n[truncated]" if len(text) > _MAX else trimmed), len(text) > _MAX


def _json_smart_extract(data: object, question: str) -> str:
    """
    Walk a JSON structure and extract a flat key→value summary,
    keeping only leaves that are strings/numbers (skip URLs, icons).
    For weather-style data, flattens nested lists automatically.
    Caps output at ~2 KB so the model gets a tiny focused context.
    """
    import json as _json

    _SKIP_KEYS = frozenset({
        "weathericonurl", "weatherurl", "value",
        "weatherdesc", "winddirDegree",
    })

    lines: list[str] = []

    def _walk(obj: object, prefix: str = "", depth: int = 0) -> None:
        if depth > 6 or len(lines) > 120:
            return
        if isinstance(obj, dict):
            for k, v in obj.items():
                if k.lower() in _SKIP_KEYS:
                    continue
                key = f"{prefix}.{k}" if prefix else k
                _walk(v, key, depth + 1)
        elif isinstance(obj, list):
            if not obj:
                return
            # For lists of dicts (e.g. hourly), walk the first and last items
            # so the model sees the range without getting all 8 hourly entries.
            items_to_walk = [obj[0]] if len(obj) == 1 else [obj[0], obj[-1]]
            for i, item in enumerate(items_to_walk):
                tag = "first" if i == 0 else "last"
                _walk(item, f"{prefix}[{tag}]", depth + 1)
        elif isinstance(obj, (str, int, float, bool)) and obj != "":
            # Skip URLs
            s = str(obj)
            if s.startswith("http"):
                return
            lines.append(f"{prefix}: {s}")

    _walk(data)

    result = "\n".join(lines)
    # Hard cap at 2 KB
    if len(result) > 2048:
        result = result[:2048] + "\n[truncated]"
    return result
