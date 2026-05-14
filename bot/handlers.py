"""
agent/bot/handlers.py

Telegram bot command and message handlers for the autonomous AI agent.

Responsibilities:
- Register all aiogram command and message handlers on the Router
- Parse and validate incoming commands and arguments
- Coordinate with SessionManager for per-user task gating
- Dispatch tasks to the Agent with real-time progress updates
- Format and send results back to users
- Handle all errors without crashing the handler loop
"""

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Optional

from aiogram import F, Router
from aiogram.filters import Command, CommandStart
from aiogram.types import Message

from bot.session import SessionManager
from core.agent import Agent, TaskIntent, TaskRequest
from memory.logger import AgentLogger, get_logger

logger = get_logger(__name__)

# Telegram's hard message length limit.
_TG_MAX_LEN: int = 4096

# Maximum output characters sent to the user before truncation.
# Leaves room for the header line and truncation notice.
_MAX_OUTPUT_CHARS: int = 3500


# ---------------------------------------------------------------------------
# Router factory
# ---------------------------------------------------------------------------

def create_router(
    agent: Agent,
    sessions: SessionManager,
    agent_logger: Optional[AgentLogger] = None,
) -> Router:
    """
    Build and return a configured aiogram Router with all handlers registered.

    Use the factory pattern to avoid module-level global state::

        router = create_router(agent, session_manager, agent_logger)
        dp.include_router(router)

    Args:
        agent        : The configured Agent instance.
        sessions     : The SessionManager instance.
        agent_logger : Optional AgentLogger for /logs support.
                       When None, /logs falls back to scanning logging handlers.

    Returns:
        Configured aiogram Router.
    """
    router = Router(name="agent_handlers")
    _register(router, agent, sessions, agent_logger)
    return router


# ---------------------------------------------------------------------------
# Handler registration
# ---------------------------------------------------------------------------

def _register(
    router: Router,
    agent: Agent,
    sessions: SessionManager,
    agent_logger: Optional[AgentLogger],
) -> None:
    """Register all handler functions on the router."""

    # ------------------------------------------------------------------
    # /start  and  /help
    # ------------------------------------------------------------------

    @router.message(CommandStart())
    async def handle_start(message: Message) -> None:
        """Greet the user and display available commands."""
        if not _has_user(message):
            return
        user_id = str(message.from_user.id)
        username = _username(message)
        await sessions.get_or_create(user_id, username=username)
        await _reply(
            message,
            (
                "👋 *Autonomous AI Agent*\n\n"
                "I can run code, execute shell commands, "
                "manage files, and answer questions.\n\n"
                "*Commands:*\n"
                "/run `<command>` — run a shell command\n"
                "/ask `<prompt>` — generate and execute code or ask a question\n"
                "/lang `<language>` — set code language (default: python)\n"
                "/status — show session and task status\n"
                "/cancel — cancel the currently running task\n"
                "/logs `[n]` — show last N log lines (default 30)\n"
                "/reset — clear conversation context\n"
                "/help — show this message"
            ),
            parse_mode="Markdown",
        )

    @router.message(Command("help"))
    async def handle_help(message: Message) -> None:
        await handle_start(message)

    # ------------------------------------------------------------------
    # /run — direct shell command execution
    # ------------------------------------------------------------------

    @router.message(Command("run"))
    async def handle_run(message: Message) -> None:
        """Execute a shell command directly.  Usage: /run ls -la"""
        if not _has_user(message):
            return
        user_id = str(message.from_user.id)
        username = _username(message)

        command_text = _extract_args(message)
        if not command_text:
            await _reply(
                message,
                "Usage: `/run <shell command>`",
                parse_mode="Markdown",
            )
            return

        session, acquired = await sessions.acquire_task(
            user_id, _new_task_id(), username=username
        )
        if not acquired:
            await _busy_reply(message, session.active_task_id)
            return

        task_id = session.active_task_id
        request = TaskRequest(
            # Pass the raw command text — agent.py's _handle_shell does not
            # need the "run " prefix when intent is already SHELL.
            prompt=command_text,
            user_id=user_id,
            task_id=task_id,
            intent=TaskIntent.SHELL,
        )
        await _execute_task(message, agent, sessions, request)

    # ------------------------------------------------------------------
    # /ask — free-form task (code generation, questions, file ops)
    # ------------------------------------------------------------------

    @router.message(Command("ask"))
    async def handle_ask(message: Message) -> None:
        """Submit a free-form prompt.  Usage: /ask print fibonacci in python"""
        if not _has_user(message):
            return
        user_id = str(message.from_user.id)
        username = _username(message)

        prompt = _extract_args(message)
        if not prompt:
            await _reply(
                message,
                "Usage: `/ask <your prompt>`",
                parse_mode="Markdown",
            )
            return

        # acquire_task creates the session if needed — no pre-call required.
        session, acquired = await sessions.acquire_task(
            user_id, _new_task_id(), username=username
        )
        if not acquired:
            await _busy_reply(message, session.active_task_id)
            return

        task_id = session.active_task_id
        request = TaskRequest(
            prompt=prompt,
            user_id=user_id,
            task_id=task_id,
            intent=TaskIntent.UNKNOWN,
            language=session.language,  # Use language from session returned by acquire_task.
        )
        await _execute_task(message, agent, sessions, request)

    # ------------------------------------------------------------------
    # /lang — set preferred code language
    # ------------------------------------------------------------------

    @router.message(Command("lang"))
    async def handle_lang(message: Message) -> None:
        """Set the preferred code language.  Usage: /lang python"""
        if not _has_user(message):
            return
        user_id = str(message.from_user.id)
        lang = _extract_args(message).lower().strip()

        if not lang:
            session = await sessions.get(user_id)
            current = session.language if session else "python"
            await _reply(
                message,
                f"Current language: `{current}`\nUsage: `/lang <language>`",
                parse_mode="Markdown",
            )
            return

        # set_language returns False when no session exists; create one first.
        updated = await sessions.set_language(user_id, lang)
        if not updated:
            await sessions.get_or_create(user_id, username=_username(message))
            await sessions.set_language(user_id, lang)

        await _reply(
            message,
            f"✓ Language set to `{lang}`",
            parse_mode="Markdown",
        )

    # ------------------------------------------------------------------
    # /status — show session and task information
    # ------------------------------------------------------------------

    @router.message(Command("status"))
    async def handle_status(message: Message) -> None:
        """Show current session status and running task (if any)."""
        if not _has_user(message):
            return
        user_id = str(message.from_user.id)
        session = await sessions.get(user_id)

        if session is None:
            await _reply(message, "No active session. Send /start or a message to begin.")
            return

        if session.is_busy:
            await _reply(
                message,
                f"⚙️ Task running: `{session.active_task_id}`\n"
                "Use /cancel to stop it.",
                parse_mode="Markdown",
            )
        else:
            global_stats = await sessions.stats()
            await _reply(
                message,
                (
                    "✓ *Session status*\n"
                    f"Language: `{session.language}`\n"
                    f"Messages: {session.message_count}\n"
                    f"Context turns: {len(session.context)}\n"
                    f"Idle: {session.idle_seconds:.0f}s\n\n"
                    f"Global — total: {global_stats['total']} "
                    f"busy: {global_stats['busy']}"
                ),
                parse_mode="Markdown",
            )

    # ------------------------------------------------------------------
    # /cancel — cancel the running task
    # ------------------------------------------------------------------

    @router.message(Command("cancel"))
    async def handle_cancel(message: Message) -> None:
        """Cancel the currently running task."""
        if not _has_user(message):
            return
        user_id = str(message.from_user.id)
        task_id = await sessions.get_active_task_id(user_id)

        if task_id is None:
            await _reply(message, "No task is currently running.")
            return

        cancelled = await agent.cancel_task(task_id)
        # Always release the slot regardless of whether the task was found.
        await sessions.release_task(user_id, task_id)

        if cancelled:
            await _reply(
                message,
                f"✓ Task `{task_id[:8]}…` cancelled.",
                parse_mode="Markdown",
            )
        else:
            await _reply(message, "Task had already completed.")

    # ------------------------------------------------------------------
    # /logs — tail the agent log file
    # ------------------------------------------------------------------

    @router.message(Command("logs"))
    async def handle_logs(message: Message) -> None:
        """Show the last N lines of the agent log.  Usage: /logs [n]"""
        if not _has_user(message):
            return

        args = _extract_args(message).strip()
        n = 30
        if args.isdigit():
            n = max(1, min(int(args), 100))

        log_text = ""

        # Prefer AgentLogger.tail_log() when available.
        if agent_logger is not None:
            log_text = agent_logger.tail_log(n)
        else:
            # Fall back: scan the root 'agent' logger's file handlers.
            root = logging.getLogger("agent")
            for handler in root.handlers:
                base = getattr(handler, "baseFilename", None)
                if base:
                    try:
                        log_path = Path(base)
                        if log_path.exists():
                            chunk = log_path.read_bytes()[-65_536:]
                            lines = chunk.decode("utf-8", errors="replace").splitlines()
                            if len(lines) > 1:
                                lines = lines[1:]  # Drop possible partial first line.
                            log_text = "\n".join(lines[-n:])
                    except OSError:
                        pass
                    break

        if not log_text:
            await _reply(message, "No log output available.")
            return

        # Trim and wrap in a pre block using HTML to avoid Markdown parse errors
        # that log lines with special characters would cause.
        safe = _html_escape(log_text[-3000:])
        await _reply(message, f"<pre>{safe}</pre>", parse_mode="HTML")

    # ------------------------------------------------------------------
    # /reset — clear conversation context
    # ------------------------------------------------------------------

    @router.message(Command("reset"))
    async def handle_reset(message: Message) -> None:
        """Clear conversation context for this session."""
        if not _has_user(message):
            return
        user_id = str(message.from_user.id)
        session = await sessions.get(user_id)

        if session and session.is_busy:
            await _reply(
                message,
                "⚠️ Cannot reset while a task is running. Use /cancel first.",
            )
            return

        cleared = await sessions.clear_context(user_id)
        if cleared:
            await _reply(message, "✓ Conversation context cleared.")
        else:
            await _reply(message, "No active session to reset.")

    # ------------------------------------------------------------------
    # Free-text messages — treated as implicit /ask
    # ------------------------------------------------------------------

    @router.message(F.text)
    async def handle_free_text(message: Message) -> None:
        """
        Route plain text messages as implicit /ask prompts.

        Command handlers are registered before this handler, so commands
        are never routed here.  Only unmatched text reaches this handler.
        """
        if not _has_user(message):
            return
        user_id = str(message.from_user.id)
        username = _username(message)
        prompt = (message.text or "").strip()

        if not prompt:
            return

        session, acquired = await sessions.acquire_task(
            user_id, _new_task_id(), username=username
        )
        if not acquired:
            await _busy_reply(message, session.active_task_id)
            return

        task_id = session.active_task_id
        request = TaskRequest(
            prompt=prompt,
            user_id=user_id,
            task_id=task_id,
            intent=TaskIntent.UNKNOWN,
            language=session.language,
        )
        await _execute_task(message, agent, sessions, request)


# ---------------------------------------------------------------------------
# Task execution helper
# ---------------------------------------------------------------------------

async def _execute_task(
    message: Message,
    agent: Agent,
    sessions: SessionManager,
    request: TaskRequest,
) -> None:
    """
    Run a TaskRequest through the agent and deliver the result to Telegram.

    Flow:
        1. Send an immediate ACK message so the user sees "Processing…".
        2. Run agent.run_task() with a progress callback that edits the ACK.
        3. Delete the ACK and send the final result as a new message.
        4. Always release the session task slot in the finally block.

    CancelledError is re-raised after cleanup so that if _execute_task is
    ever wrapped in an asyncio.Task, the Task correctly reports cancellation.

    Args:
        message : Originating Telegram message.
        agent   : Agent instance.
        sessions: SessionManager instance.
        request : Fully prepared TaskRequest with task_id already registered.
    """
    user_id = request.user_id
    task_id = request.task_id
    ack_msg: Optional[Message] = None

    try:
        ack_msg = await message.answer("⚙️ Processing…")
    except Exception as exc:
        logger.warning("Could not send ACK for task %s: %s", task_id, exc)

    async def _progress(tid: str, status_text: str) -> None:
        """Edit the ACK message with the latest progress status."""
        if ack_msg is None:
            return
        try:
            await ack_msg.edit_text(f"⚙️ {status_text[:200]}")
        except Exception:
            # edit_text may fail if the message was deleted by the user
            # or expired — silently ignore so the task continues.
            pass

    try:
        result = await agent.run_task(request, progress_callback=_progress)

        # Record the exchange in session context.
        await sessions.add_user_message(user_id, request.prompt, task_id=task_id)
        await sessions.add_agent_response(
            user_id,
            _format_result(result)[:500],
            task_id=task_id,
        )

        # Delete ACK before sending result to avoid visual clutter.
        if ack_msg is not None:
            try:
                await ack_msg.delete()
            except Exception:
                pass

        await _send_result(message, result)

    except asyncio.CancelledError:
        # Update the ACK message to reflect cancellation, then re-raise
        # so the enclosing Task (if any) is correctly marked cancelled.
        if ack_msg is not None:
            try:
                await ack_msg.edit_text("✗ Task cancelled.")
            except Exception:
                pass
        raise

    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected error in _execute_task (task=%s)", task_id)
        err_text = f"✗ Internal error: {type(exc).__name__}: {str(exc)[:100]}"
        try:
            if ack_msg is not None:
                await ack_msg.edit_text(err_text)
            else:
                await message.answer(err_text)
        except Exception:
            pass

    finally:
        # Always release — prevents the user's slot being stuck on exception.
        await sessions.release_task(user_id, task_id)
        logger.debug("Task slot released | user=%s task=%s", user_id, task_id)


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------

def _format_result(result) -> str:
    """
    Format a TaskResult-like object as a plain display string.

    Args:
        result: Any object with .success, .status.value, .duration_s,
                .attempts, .output, .error, and .debug_summary.

    Returns:
        Multi-section string suitable for Telegram display.
    """
    icon = "✓" if result.success else "✗"
    header = f"{icon} [{result.status.value.upper()}] {result.duration_s:.2f}s"
    if result.attempts > 1:
        header += f" ({result.attempts} attempts)"

    parts = [header]
    if result.output and result.output.strip():
        parts.append(result.output.strip())
    if result.error:
        parts.append(f"Error: {result.error}")
    if getattr(result, "debug_summary", ""):
        parts.append(f"Debug: {result.debug_summary}")

    return "\n\n".join(parts)


async def _send_result(message: Message, result) -> None:
    """
    Send a formatted TaskResult to the user.

    Shell and code results are wrapped in an HTML <pre> block to preserve
    formatting and avoid Markdown parsing errors from special characters
    in terminal output.  Question / file answers are sent as plain text.
    """
    text = _format_result(result)
    if len(text) > _MAX_OUTPUT_CHARS:
        text = text[:_MAX_OUTPUT_CHARS] + "\n… [output truncated]"

    intent_name = getattr(getattr(result, "intent", None), "name", "")
    if intent_name in ("SHELL", "CODE"):
        safe = _html_escape(text)
        await _reply(message, f"<pre>{safe}</pre>", parse_mode="HTML")
    else:
        await _reply(message, text)


# ---------------------------------------------------------------------------
# Utility helpers
# ---------------------------------------------------------------------------

async def _reply(
    message: Message,
    text: str,
    parse_mode: Optional[str] = None,
) -> None:
    """
    Send a reply to the user, with error handling and length enforcement.

    If the parse_mode causes a Telegram API error (e.g. bad Markdown in
    output text), retries once with all formatting stripped so the user
    always receives a response.

    Args:
        message    : Originating Telegram message.
        text       : Text to send.
        parse_mode : "Markdown", "HTML", or None for plain text.
    """
    if len(text) > _TG_MAX_LEN:
        text = text[: _TG_MAX_LEN - 30] + "\n… [message truncated]"
    try:
        await message.answer(text, parse_mode=parse_mode)
    except Exception as exc:
        logger.warning("Reply failed (parse_mode=%s): %s", parse_mode, exc)
        if parse_mode:
            # Strip formatting and retry as plain text.
            try:
                plain = (
                    text.replace("*", "")
                    .replace("`", "")
                    .replace("_", "")
                    .replace("<pre>", "")
                    .replace("</pre>", "")
                )
                await message.answer(plain[:_TG_MAX_LEN])
            except Exception as exc2:
                logger.error("Plain fallback reply also failed: %s", exc2)


async def _busy_reply(
    message: Message, active_task_id: Optional[str]
) -> None:
    """Inform the user they already have a running task."""
    short_id = f"`{active_task_id[:8]}…`" if active_task_id else "unknown"
    await _reply(
        message,
        f"⏳ Task {short_id} is already running. Use /cancel to stop it.",
        parse_mode="Markdown",
    )


def _extract_args(message: Message) -> str:
    """
    Extract everything after the command word from a Telegram message.

    Handles both `/command args` and `/command@botname args` forms.
    The command itself (including any @botname suffix) is the first token;
    everything after the first whitespace boundary is the arguments.

    Args:
        message: Telegram Message object.

    Returns:
        Stripped argument string, or "" if no arguments were provided.
    """
    text = message.text or ""
    # Split on first whitespace block — index 0 is the command, 1 is args.
    parts = text.split(None, 1)
    return parts[1].strip() if len(parts) > 1 else ""


def _username(message: Message) -> str:
    """
    Extract a display name from the message sender.

    Prefers @username, falls back to first_name, then str(user.id).
    Returns "" if from_user is None (channel posts, anonymous messages).
    """
    user = message.from_user
    if user is None:
        return ""
    return user.username or user.first_name or str(user.id)


def _has_user(message: Message) -> bool:
    """
    Return True when message.from_user is not None.

    Telegram delivers some messages (channel posts, anonymous admin
    messages) without a from_user field.  Handlers guard with this
    check to avoid AttributeError on message.from_user.id.
    """
    if message.from_user is None:
        logger.debug("Ignoring message with no from_user (channel post?)")
        return False
    return True


def _html_escape(text: str) -> str:
    """
    Escape HTML special characters for safe use inside <pre> blocks.

    Only the three characters that break HTML context are replaced:
    &, <, and >.  This is sufficient for <pre> content.
    """
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _new_task_id() -> str:
    """Generate a new unique task ID (UUID4)."""
    return str(uuid.uuid4())
