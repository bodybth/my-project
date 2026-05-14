"""
agent/bot/session.py

Telegram user session management for the autonomous AI agent.
Manages per-user conversation state, active task tracking, and session cleanup.

Responsibilities:
- Maintain one UserSession per active Telegram user
- Enforce single-task-per-user concurrency atomically
- Store lightweight conversation context (last N turns via deque)
- Track the running task_id and language preference per user
- Provide idle session cleanup with a background loop
- Never persist sessions to disk — memory only (DB layer handles persistence)
"""

import asyncio
import logging
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Union

logger = logging.getLogger("agent.bot.session")


# ---------------------------------------------------------------------------
# Session constants
# ---------------------------------------------------------------------------

# Sessions idle longer than this are eligible for cleanup.
_DEFAULT_SESSION_TTL_S: int = 60 * 60   # 1 hour

# Maximum conversation turns kept per session (deque enforces this).
_MAX_CONTEXT_TURNS: int = 20

# Maximum sessions held in memory at once.
_MAX_SESSIONS: int = 100


# ---------------------------------------------------------------------------
# Conversation turn
# ---------------------------------------------------------------------------

@dataclass
class ConversationTurn:
    """
    One user↔agent exchange stored in session memory.

    Fields:
        role     : "user" or "agent".
        text     : Message text (prompt or response). Newlines collapsed
                   to spaces so each turn is a single printable line.
        task_id  : Associated task_id if this turn triggered a task.
        timestamp: Unix timestamp of when this turn was recorded.
    """
    role: str
    text: str
    task_id: str = ""
    timestamp: float = field(default_factory=time.time)


# ---------------------------------------------------------------------------
# User session
# ---------------------------------------------------------------------------

class UserSession:
    """
    Per-user session state.

    Created on first contact, updated on every user interaction,
    cleaned up when idle beyond the TTL (unless a task is running).

    Uses a deque for conversation context so the maxlen cap is enforced
    automatically with O(1) append and O(1) eviction from the left.

    Fields (public attributes):
        user_id        : Telegram user identifier (str).
        username       : Telegram @username or display name.
        language       : Preferred code language for this session.
        active_task_id : task_id of the currently running task, or None.
        created_at     : Unix timestamp of session creation.
        last_active_at : Unix timestamp of the most recent user interaction.
        message_count  : Number of user messages received in this session.
    """

    __slots__ = (
        "user_id",
        "username",
        "language",
        "active_task_id",
        "_context",
        "created_at",
        "last_active_at",
        "message_count",
    )

    def __init__(
        self,
        user_id: str,
        username: str = "",
        language: str = "python",
    ) -> None:
        self.user_id: str = user_id
        self.username: str = username
        self.language: str = language
        self.active_task_id: Optional[str] = None
        self._context: deque[ConversationTurn] = deque(maxlen=_MAX_CONTEXT_TURNS)
        now = time.time()
        self.created_at: float = now
        self.last_active_at: float = now
        self.message_count: int = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def is_busy(self) -> bool:
        """True when this user has a running task registered."""
        return self.active_task_id is not None

    @property
    def idle_seconds(self) -> float:
        """Seconds elapsed since the last recorded user interaction."""
        return time.time() - self.last_active_at

    @property
    def context(self) -> list[ConversationTurn]:
        """Read-only view of context as a list (newest last)."""
        return list(self._context)

    # ------------------------------------------------------------------
    # Mutation — called under the manager's lock
    # ------------------------------------------------------------------

    def touch(self) -> None:
        """
        Mark a user-initiated interaction.

        Updates `last_active_at` and increments `message_count`.
        Should be called once per incoming user message, not per
        agent response.
        """
        self.last_active_at = time.time()
        self.message_count += 1

    def add_turn(
        self,
        role: str,
        text: str,
        task_id: str = "",
    ) -> None:
        """
        Append a conversation turn to the bounded context deque.

        Oldest turns are evicted automatically when maxlen is reached.
        Newlines in text are collapsed to spaces so each turn is a single
        printable line, safe for log injection and prompt formatting.

        Args:
            role   : "user" or "agent".
            text   : Message text.
            task_id: Associated task_id (optional).
        """
        clean_text = text.replace("\n", " ").replace("\r", "").strip()
        self._context.append(
            ConversationTurn(
                role=role,
                text=clean_text,
                task_id=task_id,
                timestamp=time.time(),
            )
        )

    def clear_context(self) -> None:
        """Clear all conversation context (e.g. on /reset)."""
        self._context.clear()

    # ------------------------------------------------------------------
    # Formatting
    # ------------------------------------------------------------------

    def formatted_context(self, max_turns: int = 5) -> str:
        """
        Return the most recent conversation turns as a formatted string
        for injection into model prompts.

        Args:
            max_turns: Maximum number of turns to include (newest last).

        Returns:
            Newline-joined "Role: text" lines, or "" if no context.
        """
        if not self._context:
            return ""
        recent = list(self._context)[-max(1, max_turns):]
        lines: list[str] = []
        for turn in recent:
            prefix = "User" if turn.role == "user" else "Agent"
            # Text is already single-line from add_turn(), but cap length
            # defensively to keep prompts token-efficient.
            lines.append(f"{prefix}: {turn.text[:200]}")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return (
            f"UserSession(user_id={self.user_id!r}, "
            f"busy={self.is_busy}, "
            f"turns={len(self._context)}, "
            f"idle={self.idle_seconds:.0f}s)"
        )


# ---------------------------------------------------------------------------
# Session manager
# ---------------------------------------------------------------------------

class SessionManager:
    """
    In-memory manager for all active Telegram user sessions.

    Concurrency model:
        A single asyncio.Lock serializes all session mutations.
        `acquire_task()` atomically checks is_busy and sets active_task_id
        in one lock acquisition, eliminating the TOCTOU race that separate
        `get_or_create` + `set_active_task` calls would create.

    Session cap:
        When at max_sessions capacity, the oldest idle (non-busy) session
        is evicted.  If all sessions are busy, the globally oldest is evicted
        and a warning is logged.

    Background cleanup:
        `cleanup_loop()` runs as a background asyncio.Task.  Start it with::

            asyncio.create_task(session_manager.cleanup_loop())

    Usage::

        manager = SessionManager()
        session, acquired = await manager.acquire_task("123456", task_id)
        if not acquired:
            return "A task is already running. Use /cancel to stop it."
        try:
            result = await agent.run_task(...)
        finally:
            await manager.release_task("123456", task_id)
    """

    def __init__(
        self,
        session_ttl_s: int = _DEFAULT_SESSION_TTL_S,
        max_sessions: int = _MAX_SESSIONS,
    ) -> None:
        """
        Args:
            session_ttl_s : Idle seconds before a session is eligible for cleanup.
            max_sessions  : Maximum sessions held in memory simultaneously.
                            Must be >= 1.
        """
        if max_sessions < 1:
            raise ValueError(f"max_sessions must be >= 1, got {max_sessions}")
        self._sessions: dict[str, UserSession] = {}
        self._ttl_s = int(session_ttl_s)
        self._max_sessions = int(max_sessions)
        self._lock: asyncio.Lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Session lifecycle
    # ------------------------------------------------------------------

    async def get_or_create(
        self,
        user_id: Union[str, int],
        username: str = "",
        language: str = "python",
    ) -> UserSession:
        """
        Return the existing session for user_id, or create a new one.

        Updates `last_active_at` on every call so that returning users
        are not passively aged toward TTL eviction.

        Args:
            user_id  : Telegram user ID (int or str).
            username : Display name / @username (used for new sessions
                       and to fill in a blank username on existing ones).
            language : Default language for newly created sessions only.

        Returns:
            UserSession for this user.
        """
        uid = str(user_id)
        async with self._lock:
            if uid in self._sessions:
                session = self._sessions[uid]
                # Update username if it was previously unknown.
                if username and not session.username:
                    session.username = username
                # Touch so returning users don't age toward TTL eviction.
                session.last_active_at = time.time()
                return session

            if len(self._sessions) >= self._max_sessions:
                self._evict_oldest_idle()

            session = UserSession(
                user_id=uid,
                username=username,
                language=language,
            )
            self._sessions[uid] = session
            logger.debug("Session created | user=%s username=%s", uid, username or "?")
            return session

    async def get(
        self, user_id: Union[str, int]
    ) -> Optional[UserSession]:
        """
        Return the session for user_id, or None if no session exists.

        Does not create a session or update last_active_at.
        """
        uid = str(user_id)
        async with self._lock:
            return self._sessions.get(uid)

    async def delete(self, user_id: Union[str, int]) -> bool:
        """
        Delete a session by user_id.

        Returns:
            True if the session existed and was deleted, False otherwise.
        """
        uid = str(user_id)
        async with self._lock:
            if uid in self._sessions:
                del self._sessions[uid]
                logger.debug("Session deleted | user=%s", uid)
                return True
            return False

    # ------------------------------------------------------------------
    # Task tracking — atomic operations
    # ------------------------------------------------------------------

    async def acquire_task(
        self,
        user_id: Union[str, int],
        task_id: str,
        username: str = "",
        language: str = "python",
    ) -> tuple[UserSession, bool]:
        """
        Atomically check if the user is free, then register task_id.

        This is the correct way to start a task — it checks `is_busy`
        and sets `active_task_id` in a single lock acquisition, eliminating
        the TOCTOU race of calling `get_or_create` then `set_active_task`
        separately.

        Creates the session if it does not exist.

        Args:
            user_id  : Telegram user ID.
            task_id  : Task identifier to register as active.
            username : Display name for session creation.
            language : Default language for session creation.

        Returns:
            (session, acquired):
                acquired=True  → task registered; caller should proceed.
                acquired=False → user already has a running task; reject.
        """
        uid = str(user_id)
        async with self._lock:
            # Get or create inside the lock to avoid a separate round-trip.
            if uid not in self._sessions:
                if len(self._sessions) >= self._max_sessions:
                    self._evict_oldest_idle()
                self._sessions[uid] = UserSession(
                    user_id=uid,
                    username=username,
                    language=language,
                )
                logger.debug(
                    "Session created | user=%s username=%s", uid, username or "?"
                )

            session = self._sessions[uid]
            if session.is_busy:
                logger.debug(
                    "Task rejected — user busy | user=%s task=%s active=%s",
                    uid, task_id, session.active_task_id,
                )
                return session, False

            session.active_task_id = task_id
            session.last_active_at = time.time()
            logger.debug(
                "Task acquired | user=%s task=%s", uid, task_id
            )
            return session, True

    async def release_task(
        self,
        user_id: Union[str, int],
        task_id: Optional[str] = None,
    ) -> None:
        """
        Clear the active task for a user.

        The optional `task_id` guard prevents a late-arriving release from
        clearing a newer task that started after the first one completed.
        If `task_id` is provided, the active_task_id is only cleared when
        it matches the provided value.

        Args:
            user_id : Telegram user ID.
            task_id : Expected active task_id (pass the one you acquired).
        """
        uid = str(user_id)
        async with self._lock:
            session = self._sessions.get(uid)
            if session is None:
                return
            if task_id is None or session.active_task_id == task_id:
                prev = session.active_task_id
                session.active_task_id = None
                logger.debug(
                    "Task released | user=%s task=%s", uid, prev
                )

    async def get_active_task_id(
        self, user_id: Union[str, int]
    ) -> Optional[str]:
        """
        Return the active task_id for a user, or None if idle.
        """
        uid = str(user_id)
        async with self._lock:
            session = self._sessions.get(uid)
            return session.active_task_id if session else None

    # ------------------------------------------------------------------
    # Conversation context
    # ------------------------------------------------------------------

    async def add_user_message(
        self,
        user_id: Union[str, int],
        text: str,
        task_id: str = "",
    ) -> None:
        """
        Record an incoming user message and touch the session.

        Increments message_count (via touch()) exactly once per user message.

        Args:
            user_id : Telegram user ID.
            text    : Message text.
            task_id : Associated task_id (optional).
        """
        uid = str(user_id)
        async with self._lock:
            session = self._sessions.get(uid)
            if session is not None:
                session.add_turn(role="user", text=text, task_id=task_id)
                session.touch()

    async def add_agent_response(
        self,
        user_id: Union[str, int],
        text: str,
        task_id: str = "",
    ) -> None:
        """
        Record an agent response without touching the session.

        Does NOT increment message_count — that is reserved for user messages.

        Args:
            user_id : Telegram user ID.
            text    : Response text.
            task_id : Associated task_id (optional).
        """
        uid = str(user_id)
        async with self._lock:
            session = self._sessions.get(uid)
            if session is not None:
                session.add_turn(role="agent", text=text, task_id=task_id)

    async def set_language(
        self,
        user_id: Union[str, int],
        language: str,
    ) -> bool:
        """
        Set the preferred code language for a user's session.

        Args:
            user_id  : Telegram user ID.
            language : Language key (e.g. "python", "bash").

        Returns:
            True if the session was found and updated, False if no session.
        """
        uid = str(user_id)
        language = language.lower().strip()
        async with self._lock:
            session = self._sessions.get(uid)
            if session is None:
                return False
            session.language = language
            return True

    async def clear_context(self, user_id: Union[str, int]) -> bool:
        """
        Clear the conversation context for a user (e.g. on /reset).

        Returns:
            True if the session was found and context cleared.
        """
        uid = str(user_id)
        async with self._lock:
            session = self._sessions.get(uid)
            if session is None:
                return False
            session.clear_context()
            return True

    # ------------------------------------------------------------------
    # Cleanup
    # ------------------------------------------------------------------

    async def cleanup_idle(self) -> int:
        """
        Remove sessions idle longer than session_ttl_s.

        Sessions with an active running task are never evicted, even if
        they have exceeded the TTL — task completion will release them.

        Returns:
            Number of sessions removed.
        """
        cutoff = time.time() - self._ttl_s
        async with self._lock:
            expired = [
                uid
                for uid, s in self._sessions.items()
                if s.last_active_at < cutoff and not s.is_busy
            ]
            for uid in expired:
                del self._sessions[uid]
        if expired:
            logger.info(
                "Idle session cleanup: removed %d session(s)", len(expired)
            )
        return len(expired)

    async def cleanup_loop(self, interval_s: int = 300) -> None:
        """
        Run cleanup_idle() periodically as a background asyncio.Task.

        Start from main.py::

            asyncio.create_task(session_manager.cleanup_loop())

        Exits cleanly on cancellation.

        Args:
            interval_s: Seconds between cleanup passes (default 5 minutes).
        """
        logger.debug(
            "Session cleanup loop started (interval=%ds, ttl=%ds)",
            interval_s, self._ttl_s,
        )
        while True:
            try:
                await asyncio.sleep(interval_s)
                await self.cleanup_idle()
            except asyncio.CancelledError:
                logger.debug("Session cleanup loop stopped")
                break
            except Exception as exc:  # noqa: BLE001
                # Never crash the background task on a cleanup error.
                logger.error("Session cleanup error: %s", exc, exc_info=True)

    # ------------------------------------------------------------------
    # Inspection
    # ------------------------------------------------------------------

    async def session_count(self) -> int:
        """Return total number of sessions currently in memory."""
        async with self._lock:
            return len(self._sessions)

    async def busy_count(self) -> int:
        """Return the number of sessions with an active running task."""
        async with self._lock:
            return sum(1 for s in self._sessions.values() if s.is_busy)

    async def all_user_ids(self) -> list[str]:
        """Return a snapshot list of all currently tracked user IDs."""
        async with self._lock:
            return list(self._sessions.keys())

    async def stats(self) -> dict[str, int]:
        """
        Return a summary dict for health checks and /status commands.

        Keys: total, busy, idle.
        """
        async with self._lock:
            total = len(self._sessions)
            busy = sum(1 for s in self._sessions.values() if s.is_busy)
            return {"total": total, "busy": busy, "idle": total - busy}

    # ------------------------------------------------------------------
    # Internal helpers — must be called with self._lock held
    # ------------------------------------------------------------------

    def _evict_oldest_idle(self) -> None:
        """
        Evict the least-recently-active idle session.

        Falls back to evicting the globally oldest session when all
        sessions are busy.  Logs a warning in both cases.

        Must be called with self._lock already held.
        """
        idle = [
            (uid, s)
            for uid, s in self._sessions.items()
            if not s.is_busy
        ]
        if idle:
            oldest_uid = min(idle, key=lambda x: x[1].last_active_at)[0]
            tag = "idle"
        elif self._sessions:
            # All busy — evict the globally oldest as a last resort.
            oldest_uid = min(
                self._sessions,
                key=lambda u: self._sessions[u].last_active_at,
            )
            tag = "busy (forced)"
        else:
            return  # Nothing to evict.

        del self._sessions[oldest_uid]
        logger.warning(
            "Session cap (%d) reached — evicted %s session for user %s",
            self._max_sessions, tag, oldest_uid,
        )
