"""
agent/memory/db.py

Lightweight SQLite storage layer for the autonomous AI agent.
Designed for Termux on Android — single file, no server, WAL mode,
low RAM footprint.

Responsibilities:
- Store and retrieve task history (TaskResult)
- Store per-attempt execution results
- Store debug / fix-loop history
- Store per-user key-value session memory
- Provide async-friendly wrappers via asyncio.to_thread
- Auto-initialize schema on first run
- Prune old records to bound disk usage
"""

import asyncio
import json
import logging
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Generator, Optional

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

# Bump _SCHEMA_VERSION when any table or column is changed.
# The version is stored in the DB so future migrations can detect staleness.
_SCHEMA_VERSION: int = 2

# DDL executed once at startup.
# PRAGMAs that need to survive across connections are applied via the
# connection object directly in _init_sync(), NOT here, because
# executescript() only applies per-connection PRAGMAs for the duration
# of that script and they reset on the next connection open.
_DDL: str = """
CREATE TABLE IF NOT EXISTS schema_version (
    version  INTEGER NOT NULL,
    set_at   REAL    NOT NULL
);

CREATE TABLE IF NOT EXISTS tasks (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id       TEXT    NOT NULL UNIQUE,
    user_id       TEXT    NOT NULL DEFAULT '',
    prompt        TEXT    NOT NULL DEFAULT '',
    intent        TEXT    NOT NULL DEFAULT '',
    language      TEXT    NOT NULL DEFAULT '',
    status        TEXT    NOT NULL DEFAULT '',
    output        TEXT    NOT NULL DEFAULT '',
    error         TEXT    NOT NULL DEFAULT '',
    attempts      INTEGER NOT NULL DEFAULT 1,
    duration_s    REAL    NOT NULL DEFAULT 0.0,
    debug_summary TEXT    NOT NULL DEFAULT '',
    created_at    REAL    NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS execution_results (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id    TEXT    NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
    attempt    INTEGER NOT NULL DEFAULT 1,
    exit_code  INTEGER,
    stdout     TEXT    NOT NULL DEFAULT '',
    stderr     TEXT    NOT NULL DEFAULT '',
    duration_s REAL    NOT NULL DEFAULT 0.0,
    timed_out  INTEGER NOT NULL DEFAULT 0,
    truncated  INTEGER NOT NULL DEFAULT 0,
    created_at REAL    NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS fix_history (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id        TEXT    NOT NULL REFERENCES tasks(task_id) ON DELETE CASCADE,
    attempt        INTEGER NOT NULL DEFAULT 1,
    error_type     TEXT    NOT NULL DEFAULT '',
    error_message  TEXT    NOT NULL DEFAULT '',
    error_class    TEXT    NOT NULL DEFAULT '',
    line_number    INTEGER,
    offending_name TEXT,
    fix_strategy   TEXT    NOT NULL DEFAULT '',
    code_hash      TEXT    NOT NULL DEFAULT '',
    is_loop        INTEGER NOT NULL DEFAULT 0,
    raw_stderr     TEXT    NOT NULL DEFAULT '',
    created_at     REAL    NOT NULL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS session_memory (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id    TEXT NOT NULL,
    key        TEXT NOT NULL,
    value      TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL DEFAULT 0.0,
    updated_at REAL NOT NULL DEFAULT 0.0,
    UNIQUE(user_id, key)
);

CREATE INDEX IF NOT EXISTS idx_tasks_user_id    ON tasks(user_id);
CREATE INDEX IF NOT EXISTS idx_tasks_created_at ON tasks(created_at);
CREATE INDEX IF NOT EXISTS idx_exec_task_id     ON execution_results(task_id);
CREATE INDEX IF NOT EXISTS idx_fix_task_id      ON fix_history(task_id);
CREATE INDEX IF NOT EXISTS idx_session_user_id  ON session_memory(user_id);

CREATE TABLE IF NOT EXISTS fix_patterns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    error_class     TEXT    NOT NULL,
    error_type      TEXT    NOT NULL,
    offending_name  TEXT    NOT NULL DEFAULT \'\',
    broken_snippet  TEXT    NOT NULL DEFAULT \'\',
    working_fix     TEXT    NOT NULL DEFAULT \'\',
    success_count   INTEGER NOT NULL DEFAULT 1,
    last_seen       REAL    NOT NULL DEFAULT 0.0,
    created_at      REAL    NOT NULL DEFAULT 0.0
);

CREATE INDEX IF NOT EXISTS idx_patterns_error_class ON fix_patterns(error_class);
CREATE INDEX IF NOT EXISTS idx_patterns_error_type  ON fix_patterns(error_type);
"""

# Table names allowed in _get_stats_sync — explicit allowlist prevents any
# future f-string SQL injection if the method is extended carelessly.
_STAT_TABLES: tuple[str, ...] = (
    "tasks",
    "execution_results",
    "fix_history",
    "session_memory",
    "fix_patterns",
)


# ---------------------------------------------------------------------------
# Database
# ---------------------------------------------------------------------------

class Database:
    """
    SQLite-backed persistent storage for the autonomous agent.

    All public methods are async — blocking SQLite calls are dispatched to
    a thread pool via asyncio.to_thread so the event loop is never blocked.

    A single sqlite3.Connection is used across all threads.  A
    threading.Lock serializes access so concurrent asyncio.to_thread
    calls never touch the connection simultaneously.  This is safe and
    sufficient for the single-user Termux use case.

    WAL mode is enabled so reads and writes can overlap without blocking
    each other at the OS level.

    Supports async context manager protocol for guaranteed cleanup::

        async with Database(path) as db:
            await db.initialize()
            await db.save_task(result, user_id="...", prompt="...")

    Or manually::

        db = Database(path)
        await db.initialize()
        try:
            ...
        finally:
            await db.close()
    """

    def __init__(
        self,
        db_path: str,
        retention_days: int = 7,
    ) -> None:
        """
        Args:
            db_path        : Absolute path to the SQLite database file.
                             Parent directories are created automatically.
            retention_days : Tasks older than this many days are pruned on
                             initialize().  Set to 0 to disable pruning.
        """
        self._path = Path(db_path)
        self._retention_days = int(retention_days)
        self._conn: Optional[sqlite3.Connection] = None
        # Serializes all connection access across asyncio.to_thread workers.
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Async context manager
    # ------------------------------------------------------------------

    async def __aenter__(self) -> "Database":
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    async def initialize(self) -> None:
        """
        Open the database connection, apply WAL mode and PRAGMAs,
        create schema, and prune expired records.

        Must be called exactly once before any other method.
        Safe to await from any async context.
        """
        await asyncio.to_thread(self._init_sync)
        if self._retention_days > 0:
            pruned = await self.prune_old_records()
            if pruned:
                logger.info("Pruned %d expired task records on startup", pruned)
        logger.info("Database ready at %s", self._path)

    async def close(self) -> None:
        """
        Close the connection.  Safe to call multiple times.
        After close(), the Database must not be used.
        """
        await asyncio.to_thread(self._close_sync)

    # ------------------------------------------------------------------
    # Task history
    # ------------------------------------------------------------------

    async def save_task(
        self,
        task_result: Any,
        user_id: str = "",
        prompt: str = "",
    ) -> None:
        """
        Persist a completed TaskResult to the tasks table.

        If a row with the same task_id already exists (e.g. from an
        earlier RUNNING state save), only the mutable status fields are
        updated — created_at and prompt are preserved.

        Args:
            task_result : Duck-typed TaskResult object with .task_id,
                          .status, .intent, .output, .error, .attempts,
                          .duration_s, and optionally .debug_summary.
            user_id     : Identifier of the submitting user.
            prompt      : Original task prompt text.
        """
        intent_val = (
            task_result.intent.name
            if hasattr(task_result.intent, "name")
            else str(task_result.intent)
        )
        status_val = (
            task_result.status.value
            if hasattr(task_result.status, "value")
            else str(task_result.status)
        )
        row: dict[str, Any] = {
            "task_id":       task_result.task_id,
            "user_id":       str(user_id),
            "prompt":        str(prompt),
            "intent":        intent_val,
            "language":      str(getattr(task_result, "language", "")),
            "status":        status_val,
            "output":        str(task_result.output or ""),
            "error":         str(task_result.error or ""),
            "attempts":      int(task_result.attempts),
            "duration_s":    float(task_result.duration_s),
            "debug_summary": str(getattr(task_result, "debug_summary", "")),
            "created_at":    time.time(),
        }
        await asyncio.to_thread(self._save_task_sync, row)

    async def get_task(self, task_id: str) -> Optional[dict[str, Any]]:
        """
        Fetch a single task row by task_id.

        Returns:
            Row dict, or None if not found.
        """
        return await asyncio.to_thread(self._get_task_sync, task_id)

    async def get_task_history(
        self,
        user_id: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """
        Fetch task history, newest first.

        Args:
            user_id : Filter to a specific user (None = all users).
            limit   : Maximum rows returned.
            offset  : Pagination offset.

        Returns:
            List of row dicts, newest first.
        """
        return await asyncio.to_thread(
            self._get_task_history_sync, user_id, limit, offset
        )

    # ------------------------------------------------------------------
    # Execution results
    # ------------------------------------------------------------------

    async def save_execution_result(
        self,
        task_id: str,
        attempt: int,
        exit_code: Optional[int],
        stdout: str,
        stderr: str,
        duration_s: float,
        timed_out: bool = False,
        truncated: bool = False,
    ) -> None:
        """
        Persist a single code/shell execution result row.

        Args:
            task_id    : Parent task identifier.
            attempt    : Attempt number within the fix loop (1-based).
            exit_code  : Process exit code; None if killed by timeout.
            stdout     : Captured standard output.
            stderr     : Captured standard error.
            duration_s : Execution wall-clock time in seconds.
            timed_out  : True if the process was killed by a timeout.
            truncated  : True if executor capped output at its size limit.
        """
        row: dict[str, Any] = {
            "task_id":    task_id,
            "attempt":    int(attempt),
            "exit_code":  exit_code,  # None is stored as SQL NULL.
            "stdout":     str(stdout),
            "stderr":     str(stderr),
            "duration_s": float(duration_s),
            "timed_out":  int(timed_out),
            "truncated":  int(truncated),
            "created_at": time.time(),
        }
        await asyncio.to_thread(self._save_execution_result_sync, row)

    async def get_execution_results(
        self, task_id: str
    ) -> list[dict[str, Any]]:
        """
        Fetch all execution result rows for a task, ordered by attempt.

        Args:
            task_id: Parent task identifier.

        Returns:
            List of row dicts ordered by attempt ASC.
        """
        return await asyncio.to_thread(self._get_execution_results_sync, task_id)

    # ------------------------------------------------------------------
    # Fix history
    # ------------------------------------------------------------------

    async def save_fix_attempt(
        self,
        task_id: str,
        attempt: int,
        error_type: str,
        error_message: str,
        error_class: str,
        fix_strategy: str,
        code_hash: str,
        raw_stderr: str,
        line_number: Optional[int] = None,
        offending_name: Optional[str] = None,
        is_loop: bool = False,
    ) -> None:
        """
        Record one iteration of the autonomous debug-and-fix loop.

        Args:
            task_id        : Parent task identifier.
            attempt        : Fix attempt number (1-based).
            error_type     : Exception class name (e.g. "NameError").
            error_message  : Exception message text.
            error_class    : ErrorClass enum name (e.g. "NAME").
            fix_strategy   : Strategy text from the Debugger.
            code_hash      : SHA-256 hex digest of the failing code.
            raw_stderr     : Full stderr output from the execution.
            line_number    : Error line number if extractable, else None.
            offending_name : Offending symbol name if extracted, else None.
            is_loop        : True if this code_hash was seen before.
        """
        row: dict[str, Any] = {
            "task_id":        task_id,
            "attempt":        int(attempt),
            "error_type":     str(error_type),
            "error_message":  str(error_message),
            "error_class":    str(error_class),
            "line_number":    line_number,       # SQL NULL if None.
            "offending_name": offending_name,    # SQL NULL if None.
            "fix_strategy":   str(fix_strategy),
            "code_hash":      str(code_hash),
            "is_loop":        int(is_loop),
            "raw_stderr":     str(raw_stderr),
            "created_at":     time.time(),
        }
        await asyncio.to_thread(self._save_fix_attempt_sync, row)

    async def get_fix_history(self, task_id: str) -> list[dict[str, Any]]:
        """
        Fetch the complete fix-loop history for a task.

        Args:
            task_id: Parent task identifier.

        Returns:
            List of row dicts ordered by attempt ASC.
        """
        return await asyncio.to_thread(self._get_fix_history_sync, task_id)

    # ------------------------------------------------------------------
    # Session / conversation memory
    # ------------------------------------------------------------------

    async def set_memory(self, user_id: str, key: str, value: Any) -> None:
        """
        Upsert a key-value memory entry for a user.

        Values are JSON-serialized so any JSON-compatible Python type
        (str, int, float, list, dict, bool, None) can be stored.

        Args:
            user_id : User identifier.
            key     : Memory key string (must not be empty).
            value   : Any JSON-serializable value.

        Raises:
            ValueError  : If key is empty.
            TypeError   : If value is not JSON-serializable.
        """
        if not key:
            raise ValueError("Memory key must not be empty.")
        serialized = json.dumps(value, ensure_ascii=False)
        now = time.time()
        await asyncio.to_thread(
            self._set_memory_sync, user_id, key, serialized, now
        )

    async def get_memory(
        self,
        user_id: str,
        key: str,
        default: Any = None,
    ) -> Any:
        """
        Retrieve a memory value by key.

        Args:
            user_id : User identifier.
            key     : Memory key string.
            default : Returned when the key does not exist.

        Returns:
            Deserialized Python value, or `default` if not found.
        """
        raw = await asyncio.to_thread(self._get_memory_sync, user_id, key)
        if raw is None:
            return default
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            logger.warning(
                "Corrupt memory value for user=%r key=%r — returning default",
                user_id, key,
            )
            return default

    async def delete_memory(self, user_id: str, key: str) -> bool:
        """
        Delete a single memory key.

        Returns:
            True if a row was deleted, False if the key did not exist.
        """
        return await asyncio.to_thread(self._delete_memory_sync, user_id, key)

    async def get_all_memory(self, user_id: str) -> dict[str, Any]:
        """
        Retrieve all memory entries for a user as a dict.

        Entries with corrupt JSON are returned as raw strings.

        Returns:
            Dict mapping key → deserialized value.
        """
        rows = await asyncio.to_thread(self._get_all_memory_sync, user_id)
        result: dict[str, Any] = {}
        for key, raw_value in rows:
            try:
                result[key] = json.loads(raw_value)
            except json.JSONDecodeError:
                result[key] = raw_value  # Fall back to raw string.
        return result

    async def clear_memory(self, user_id: str) -> int:
        """
        Delete all memory entries for a user.

        Returns:
            Number of rows deleted.
        """
        return await asyncio.to_thread(self._clear_memory_sync, user_id)

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    async def prune_old_records(self) -> int:
        """
        Delete tasks older than retention_days.

        Cascade delete removes linked execution_results and fix_history
        rows automatically via the ON DELETE CASCADE foreign keys.

        Returns:
            Number of task rows deleted.
        """
        cutoff = time.time() - self._retention_days * 86_400
        return await asyncio.to_thread(self._prune_sync, cutoff)

    # ------------------------------------------------------------------
    # Fix patterns — few-shot memory for the autonomous fix loop
    # ------------------------------------------------------------------

    async def save_fix_pattern(
        self,
        error_class: str,
        error_type: str,
        broken_snippet: str,
        working_fix: str,
        offending_name: str = "",
    ) -> None:
        """
        Upsert a confirmed (error → fix) pattern.

        If an identical (error_class, error_type, offending_name,
        broken_snippet) record already exists, its success_count is
        incremented and last_seen is updated.  Otherwise a new row is
        inserted.  This lets high-frequency patterns naturally rank
        above rare ones.

        Args:
            error_class    : ErrorClass enum name (e.g. "INDEX").
            error_type     : Exception class name (e.g. "KeyError").
            broken_snippet : The failing code excerpt (trimmed).
            working_fix    : The code that fixed it (trimmed).
            offending_name : Symbol extracted from the error, if any.
        """
        await asyncio.to_thread(
            self._save_fix_pattern_sync,
            error_class, error_type,
            broken_snippet[:1000],   # Cap size — no need for huge snippets.
            working_fix[:2000],
            offending_name,
        )

    async def get_fix_patterns(
        self,
        error_class: str,
        error_type: str = "",
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the most-used fix patterns for a given error class.

        Args:
            error_class : Primary filter — always applied.
            error_type  : Optional secondary filter (e.g. "KeyError").
            limit       : Maximum number of patterns to return.

        Returns:
            List of row dicts ordered by success_count DESC.
            Empty list when no patterns exist yet.
        """
        return await asyncio.to_thread(
            self._get_fix_patterns_sync, error_class, error_type, limit
        )

    async def get_all_patterns_count(self) -> int:
        """Return total number of stored fix patterns."""
        return await asyncio.to_thread(self._get_all_patterns_count_sync)

    async def get_stats(self) -> dict[str, int]:
        """
        Return row counts for all tables.  Useful for health checks.

        Returns:
            Dict mapping table name → row count.
        """
        return await asyncio.to_thread(self._get_stats_sync)

    # ------------------------------------------------------------------
    # Synchronous internals — all run inside asyncio.to_thread
    # ------------------------------------------------------------------

    def _init_sync(self) -> None:
        """
        Open the SQLite connection, configure per-connection PRAGMAs,
        run DDL, and seed schema_version.

        Per-connection PRAGMAs (journal_mode, foreign_keys, synchronous)
        are set via conn.execute(), NOT inside executescript(), because
        executescript() does not persist per-connection settings beyond
        the script block.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            conn = sqlite3.connect(
                str(self._path),
                check_same_thread=False,  # Serialized by self._lock.
                isolation_level=None,     # Autocommit — we manage transactions.
            )
            conn.row_factory = sqlite3.Row

            # Per-connection settings — must be applied every time a
            # connection is opened, not just once.
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA synchronous = NORMAL")

            # Apply DDL.  executescript() commits before running and
            # handles multiple statements separated by semicolons.
            conn.executescript(_DDL)

            # Seed schema_version if the table is empty.
            # INSERT OR IGNORE prevents duplicate rows on re-init.
            row = conn.execute(
                "SELECT version FROM schema_version LIMIT 1"
            ).fetchone()
            if row is None:
                conn.execute(
                    "INSERT OR IGNORE INTO schema_version(version, set_at) "
                    "VALUES (?, ?)",
                    (_SCHEMA_VERSION, time.time()),
                )
                conn.commit()
            elif row[0] != _SCHEMA_VERSION:
                logger.warning(
                    "DB schema version mismatch: file=%d code=%d. "
                    "Manual migration may be required.",
                    row[0], _SCHEMA_VERSION,
                )

            self._conn = conn

    def _close_sync(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    @contextmanager
    def _transaction(self) -> Generator[sqlite3.Connection, None, None]:
        """
        Yield the connection inside a BEGIN / COMMIT block.

        ROLLBACK is attempted on any exception.  If ROLLBACK itself
        fails, that error is logged and suppressed so the original
        exception propagates cleanly.

        The lock is held for the entire transaction duration to prevent
        interleaved writes from concurrent asyncio.to_thread calls.
        """
        with self._lock:
            conn = self._conn
            if conn is None:
                raise RuntimeError(
                    "Database is not initialized. Call initialize() first."
                )
            conn.execute("BEGIN")
            try:
                yield conn
                conn.execute("COMMIT")
            except BaseException as exc:
                try:
                    conn.execute("ROLLBACK")
                except Exception as rollback_exc:
                    logger.error(
                        "ROLLBACK failed after %s: %s",
                        type(exc).__name__, rollback_exc,
                    )
                raise

    def _read_conn(self) -> sqlite3.Connection:
        """
        Return the connection for read-only operations.
        Acquires the lock and validates the connection is open.
        """
        # For reads we still acquire the lock to serialize access
        # with concurrent writers on the same connection object.
        with self._lock:
            if self._conn is None:
                raise RuntimeError(
                    "Database is not initialized. Call initialize() first."
                )
            return self._conn

    # -- Task -----------------------------------------------------------

    def _save_task_sync(self, row: dict[str, Any]) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO tasks
                    (task_id, user_id, prompt, intent, language, status,
                     output, error, attempts, duration_s, debug_summary,
                     created_at)
                VALUES
                    (:task_id, :user_id, :prompt, :intent, :language, :status,
                     :output, :error, :attempts, :duration_s, :debug_summary,
                     :created_at)
                ON CONFLICT(task_id) DO UPDATE SET
                    status        = excluded.status,
                    output        = excluded.output,
                    error         = excluded.error,
                    attempts      = excluded.attempts,
                    duration_s    = excluded.duration_s,
                    debug_summary = excluded.debug_summary
                """,
                row,
            )

    def _get_task_sync(self, task_id: str) -> Optional[dict[str, Any]]:
        conn = self._read_conn()
        row = conn.execute(
            "SELECT * FROM tasks WHERE task_id = ?", (task_id,)
        ).fetchone()
        return dict(row) if row else None

    def _get_task_history_sync(
        self,
        user_id: Optional[str],
        limit: int,
        offset: int,
    ) -> list[dict[str, Any]]:
        conn = self._read_conn()
        if user_id is not None:
            rows = conn.execute(
                """
                SELECT * FROM tasks
                WHERE  user_id = ?
                ORDER  BY created_at DESC
                LIMIT  ? OFFSET ?
                """,
                (user_id, limit, offset),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM tasks
                ORDER  BY created_at DESC
                LIMIT  ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
        return [dict(r) for r in rows]

    # -- Execution results ----------------------------------------------

    def _save_execution_result_sync(self, row: dict[str, Any]) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO execution_results
                    (task_id, attempt, exit_code, stdout, stderr,
                     duration_s, timed_out, truncated, created_at)
                VALUES
                    (:task_id, :attempt, :exit_code, :stdout, :stderr,
                     :duration_s, :timed_out, :truncated, :created_at)
                """,
                row,
            )

    def _get_execution_results_sync(
        self, task_id: str
    ) -> list[dict[str, Any]]:
        conn = self._read_conn()
        rows = conn.execute(
            """
            SELECT * FROM execution_results
            WHERE  task_id = ?
            ORDER  BY attempt ASC
            """,
            (task_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- Fix history ----------------------------------------------------

    def _save_fix_attempt_sync(self, row: dict[str, Any]) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO fix_history
                    (task_id, attempt, error_type, error_message, error_class,
                     line_number, offending_name, fix_strategy, code_hash,
                     is_loop, raw_stderr, created_at)
                VALUES
                    (:task_id, :attempt, :error_type, :error_message, :error_class,
                     :line_number, :offending_name, :fix_strategy, :code_hash,
                     :is_loop, :raw_stderr, :created_at)
                """,
                row,
            )

    def _get_fix_history_sync(self, task_id: str) -> list[dict[str, Any]]:
        conn = self._read_conn()
        rows = conn.execute(
            """
            SELECT * FROM fix_history
            WHERE  task_id = ?
            ORDER  BY attempt ASC
            """,
            (task_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # -- Session memory -------------------------------------------------

    def _set_memory_sync(
        self,
        user_id: str,
        key: str,
        serialized: str,
        now: float,
    ) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                INSERT INTO session_memory
                    (user_id, key, value, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(user_id, key) DO UPDATE SET
                    value      = excluded.value,
                    updated_at = excluded.updated_at
                """,
                (user_id, key, serialized, now, now),
            )

    def _get_memory_sync(self, user_id: str, key: str) -> Optional[str]:
        conn = self._read_conn()
        row = conn.execute(
            "SELECT value FROM session_memory WHERE user_id = ? AND key = ?",
            (user_id, key),
        ).fetchone()
        return row[0] if row else None

    def _delete_memory_sync(self, user_id: str, key: str) -> bool:
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM session_memory WHERE user_id = ? AND key = ?",
                (user_id, key),
            )
            return cur.rowcount > 0

    def _get_all_memory_sync(
        self, user_id: str
    ) -> list[tuple[str, str]]:
        conn = self._read_conn()
        rows = conn.execute(
            "SELECT key, value FROM session_memory WHERE user_id = ?",
            (user_id,),
        ).fetchall()
        return [(row[0], row[1]) for row in rows]

    def _clear_memory_sync(self, user_id: str) -> int:
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM session_memory WHERE user_id = ?",
                (user_id,),
            )
            return cur.rowcount

    # -- Maintenance ----------------------------------------------------

    def _prune_sync(self, cutoff: float) -> int:
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM tasks WHERE created_at < ?",
                (cutoff,),
            )
            return cur.rowcount

    def _get_stats_sync(self) -> dict[str, int]:
        # _STAT_TABLES is a module-level constant containing only known
        # safe table names — f-string interpolation here is not an
        # injection risk.
        conn = self._read_conn()
        stats: dict[str, int] = {}
        for table in _STAT_TABLES:
            row = conn.execute(
                f"SELECT COUNT(*) FROM {table}"  # noqa: S608
            ).fetchone()
            stats[table] = int(row[0]) if row else 0
        return stats

    # -- Fix patterns ---------------------------------------------------

    def _save_fix_pattern_sync(
        self,
        error_class: str,
        error_type: str,
        broken_snippet: str,
        working_fix: str,
        offending_name: str,
    ) -> None:
        now = time.time()
        with self._transaction() as conn:
            # Check if an identical pattern already exists.
            row = conn.execute(
                """
                SELECT id, success_count FROM fix_patterns
                WHERE error_class = ?
                  AND error_type  = ?
                  AND offending_name = ?
                  AND broken_snippet = ?
                LIMIT 1
                """,
                (error_class, error_type, offending_name, broken_snippet),
            ).fetchone()

            if row:
                conn.execute(
                    """
                    UPDATE fix_patterns
                    SET success_count = success_count + 1,
                        working_fix   = ?,
                        last_seen     = ?
                    WHERE id = ?
                    """,
                    (working_fix, now, row[0]),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO fix_patterns
                        (error_class, error_type, offending_name,
                         broken_snippet, working_fix,
                         success_count, last_seen, created_at)
                    VALUES (?, ?, ?, ?, ?, 1, ?, ?)
                    """,
                    (error_class, error_type, offending_name,
                     broken_snippet, working_fix, now, now),
                )

    def _get_fix_patterns_sync(
        self,
        error_class: str,
        error_type: str,
        limit: int,
    ) -> list[dict[str, Any]]:
        conn = self._read_conn()
        if error_type:
            rows = conn.execute(
                """
                SELECT error_class, error_type, offending_name,
                       broken_snippet, working_fix, success_count
                FROM fix_patterns
                WHERE error_class = ? AND error_type = ?
                ORDER BY success_count DESC
                LIMIT ?
                """,
                (error_class, error_type, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT error_class, error_type, offending_name,
                       broken_snippet, working_fix, success_count
                FROM fix_patterns
                WHERE error_class = ?
                ORDER BY success_count DESC
                LIMIT ?
                """,
                (error_class, limit),
            ).fetchall()
        return [dict(r) for r in rows]

    def _get_all_patterns_count_sync(self) -> int:
        conn = self._read_conn()
        row = conn.execute("SELECT COUNT(*) FROM fix_patterns").fetchone()
        return int(row[0]) if row else 0
