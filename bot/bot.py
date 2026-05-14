"""
agent/bot/bot.py

Main Telegram bot launcher for the autonomous AI agent.
Initializes aiogram, wires all modules together, and manages the polling lifecycle.

Responsibilities:
- Load and validate config.json
- Initialize logging, database, workspace, and all core modules
- Build the Telegram bot and dispatcher
- Register handlers via create_router
- Start background tasks (session cleanup)
- Run polling with graceful SIGINT/SIGTERM shutdown
"""

import asyncio
import json
import logging
import os
import signal
import sys
from pathlib import Path
from typing import Any, Optional

from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ParseMode

from bot.handlers import create_router
from bot.session import SessionManager
from core.agent import Agent
from core.code_runner import CodeRunner
from core.debugger import Debugger
from core.executor import Executor
from core.file_manager import FileManager
from memory.db import Database
from memory.logger import AgentLogger, get_logger
from model.provider import ModelProvider, ProviderConfig

# Module-level logger — records before AgentLogger.setup() go to the root
# logger in its default format, which is acceptable for early startup messages.
logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def _read_token_file(path_str: str) -> str:
    """
    Read a token/API key from a plain-text file.
    Returns the stripped content, or "" if the file doesn't exist.
    """
    try:
        return Path(path_str).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _resolve_profile(raw: dict[str, Any], profile_override: str = "") -> dict[str, Any]:
    """
    Merge the active profile's model settings into the top-level config.

    Resolution order:
      1. --profile CLI flag (profile_override)
      2. active_profile key in config.json
      3. falls back to whatever is in config["model"] as-is

    Also resolves api_key_file and telegram_token_file automatically —
    no manual token copying into config.json needed.
    """
    profiles = raw.get("profiles", {})

    # Determine which profile to use
    active = profile_override or raw.get("active_profile", "")
    if active and active in profiles:
        raw["model"] = dict(profiles[active])  # copy so we don't mutate profiles
        raw["active_profile"] = active  # normalise

    model_cfg = raw.get("model", {})

    # Resolve api_key from file if api_key is empty and api_key_file is set
    if not model_cfg.get("api_key", "").strip():
        key_file = model_cfg.get("api_key_file", "").strip()
        if key_file:
            token = _read_token_file(key_file)
            if token:
                model_cfg["api_key"] = token

    # Resolve telegram_token from file if token is empty and token_file is set
    if not raw.get("telegram_token", "").strip():
        tok_file = raw.get("telegram_token_file", "").strip()
        if tok_file:
            token = _read_token_file(tok_file)
            if token:
                raw["telegram_token"] = token

    return raw


def load_config(
    config_path: str,
    profile_override: str = "",
) -> dict[str, Any]:
    """
    Load, parse, and type-validate the agent config from a JSON file.
    Resolves the active profile and reads token files automatically.

    Args:
        config_path:      Absolute or relative path to config.json.
        profile_override: If set, overrides active_profile in the file.

    Returns:
        Validated config dict with active profile merged in.

    Raises:
        RuntimeError: If the file is missing, contains invalid JSON,
                      or the top-level value is not a JSON object.
    """
    path = Path(config_path)
    if not path.exists():
        raise RuntimeError(f"Config file not found: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Invalid JSON in config file {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise RuntimeError(
            f"Config file {path} must contain a JSON object, "
            f"got {type(raw).__name__}"
        )
    return _resolve_profile(raw, profile_override)


# ---------------------------------------------------------------------------
# Module builder helpers
# ---------------------------------------------------------------------------

def _resolve_workspace(config: dict[str, Any]) -> str:
    """
    Resolve the workspace directory path to an absolute path and create it.

    Using an absolute path ensures all modules (Executor, CodeRunner,
    FileManager) agree on the same directory regardless of the process cwd.
    """
    workspace = str(config.get("workspace_dir", "workspace"))
    resolved = str(Path(workspace).resolve())
    Path(resolved).mkdir(parents=True, exist_ok=True)
    return resolved


def _build_executor(config: dict[str, Any], workspace: str) -> Executor:
    return Executor(
        workspace_dir=workspace,
        default_timeout=int(config.get("default_timeout", 30)),
        max_output_bytes=int(config.get("max_output_bytes", 512 * 1024)),
    )


def _build_code_runner(
    config: dict[str, Any],
    workspace: str,
    executor: Executor,
) -> CodeRunner:
    return CodeRunner(
        workspace_dir=workspace,
        executor=executor,
        default_timeout=int(config.get("default_timeout", 30)),
    )


def _build_file_manager(workspace: str) -> FileManager:
    return FileManager(workspace_dir=workspace)


def _build_debugger(config: dict[str, Any]) -> Debugger:
    return Debugger(
        max_loop_memory=int(config.get("max_loop_memory", 20)),
    )


def _build_model_provider(config: dict[str, Any]) -> ModelProvider:
    model_cfg = config.get("model", {})
    if not isinstance(model_cfg, dict):
        raise RuntimeError(
            f"config.model must be a JSON object, got {type(model_cfg).__name__}"
        )
    return ModelProvider(ProviderConfig.from_dict(model_cfg))


def _build_db(config: dict[str, Any]) -> Database:
    db_path = str(config.get("db_path", "memory/agent.db"))
    return Database(
        db_path=db_path,
        retention_days=int(config.get("retention_days", 7)),
    )


def _extract_token(config: dict[str, Any]) -> str:
    """
    Extract the Telegram bot token from config or environment.

    Config key takes precedence; falls back to TELEGRAM_TOKEN env var.
    Raises RuntimeError (not sys.exit) so callers can clean up resources.
    """
    token = str(config.get("telegram_token", "")).strip()
    if not token:
        token = os.environ.get("TELEGRAM_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            "Telegram bot token not set. "
            "Add 'telegram_token' to config.json or set TELEGRAM_TOKEN env var."
        )
    return token


# ---------------------------------------------------------------------------
# TelegramBot
# ---------------------------------------------------------------------------

class TelegramBot:
    """
    Autonomous agent Telegram bot.

    Wires together all core modules and manages the full lifecycle:
    startup → polling → graceful shutdown.

    All failures during startup raise RuntimeError rather than calling
    sys.exit(), so resources initialized before the failure are cleanly
    closed by the finally block in run().

    Usage::

        bot = TelegramBot(config_path="config/config.json")
        asyncio.run(bot.run())
    """

    def __init__(
        self,
        config_path: str = "config/config.json",
        profile_override: str = "",
        terminal_mode: bool = False,
    ) -> None:
        self._config_path = config_path
        self._profile_override = profile_override
        self._terminal_mode = terminal_mode   # set here so run() respects it
        self._config: dict[str, Any] = {}

        # All modules are None until _startup() succeeds.
        self._agent_logger: Optional[AgentLogger] = None
        self._db: Optional[Database] = None
        self._model_provider: Optional[ModelProvider] = None
        self._agent: Optional[Agent] = None
        self._sessions: Optional[SessionManager] = None
        self._bot: Optional[Bot] = None
        self._dp: Optional[Dispatcher] = None
        self._cleanup_task: Optional[asyncio.Task] = None

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    async def run(self) -> None:
        """
        Full lifecycle: startup → polling → shutdown.

        _shutdown() is always called in the finally block, even when
        startup raises — it safely skips any module that is still None.
        """
        try:
            await self._startup()
        except Exception as exc:
            # Logging may not be set up yet — also print to stderr.
            logger.critical("Startup failed: %s", exc, exc_info=True)
            print(f"[FATAL] Startup failed: {exc}", file=sys.stderr)
            raise
        try:
            await self._poll()
        finally:
            await self._shutdown()

    # ------------------------------------------------------------------
    # Startup
    # ------------------------------------------------------------------

    async def _startup(self, terminal_mode: bool = False) -> None:
        """Initialize all modules in strict dependency order."""
        self._config = load_config(self._config_path, self._profile_override)
        cfg = self._config
        # Only override if explicitly passed (terminal REPL path)
        if terminal_mode:
            self._terminal_mode = True

        # 1. Logging — first so all subsequent steps are logged.
        log_dir = str(cfg.get("log_dir", "logs"))
        log_level_str = str(cfg.get("log_level", "INFO")).upper()
        console_level = getattr(logging, log_level_str, logging.INFO)

        self._agent_logger = AgentLogger(
            log_dir=log_dir,
            console_level=console_level,
            file_level=logging.DEBUG,
        )
        self._agent_logger.setup()
        self._agent_logger.log_startup({
            "config":        self._config_path,
            "log_dir":       log_dir,
            "console_level": log_level_str,
        })

        # 2. Database.
        self._db = _build_db(cfg)
        await self._db.initialize()
        logger.info("Database ready")

        # 3. Workspace and independent core modules.
        workspace = _resolve_workspace(cfg)
        logger.info("Workspace: %s", workspace)

        executor     = _build_executor(cfg, workspace)
        code_runner  = _build_code_runner(cfg, workspace, executor)
        file_manager = _build_file_manager(workspace)
        debugger     = _build_debugger(cfg)

        # 4. Model provider.
        self._model_provider = _build_model_provider(cfg)
        logger.info(
            "Model provider: %s @ %s",
            cfg.get("model", {}).get("provider", "?"),
            cfg.get("model", {}).get("base_url", "?"),
        )

        # 5. Agent (depends on all core modules above).
        self._agent = Agent(
            config=cfg,
            executor=executor,
            code_runner=code_runner,
            file_manager=file_manager,
            debugger=debugger,
            model_provider=self._model_provider,
            db=self._db,
        )

        # 6. Session manager.
        self._sessions = SessionManager(
            session_ttl_s=int(cfg.get("session_ttl_s", 3600)),
            max_sessions=int(cfg.get("max_sessions", 100)),
        )

        # 7. Telegram bot — skipped in terminal mode (no token needed).
        if not self._terminal_mode:
            token = _extract_token(cfg)
            self._bot = Bot(
                token=token,
                default=DefaultBotProperties(parse_mode=ParseMode.HTML),
            )
            self._dp = Dispatcher()
            router = create_router(
                agent=self._agent,
                sessions=self._sessions,
                agent_logger=self._agent_logger,
            )
            self._dp.include_router(router)
            logger.info("Bot startup complete — ready to poll")
        else:
            self._bot = None
            self._dp = None
            logger.info("Terminal mode — Telegram bot skipped")

    # ------------------------------------------------------------------
    # Polling
    # ------------------------------------------------------------------

    async def _poll(self) -> None:
        """
        Start background tasks and run aiogram long-polling.

        Exits cleanly on CancelledError (signal handler) and re-raises
        any other unexpected polling exception after cancelling background
        tasks.
        """
        assert self._sessions is not None  # Set in _startup.
        assert self._bot is not None
        assert self._dp is not None

        # Start session cleanup in the background.
        self._cleanup_task = asyncio.create_task(
            self._sessions.cleanup_loop(interval_s=300),
            name="session_cleanup",
        )

        try:
            # Drop stale offline updates before starting.
            await self._bot.delete_webhook(drop_pending_updates=True)
            logger.info("Polling started")
            await self._dp.start_polling(
                self._bot,
                allowed_updates=self._dp.resolve_used_update_types(),
            )
        except asyncio.CancelledError:
            # Normal shutdown path — signal handler cancelled tasks.
            logger.info("Polling stopped (cancelled)")
        except Exception as exc:
            logger.exception("Unexpected polling error: %s", exc)
            raise
        finally:
            await self._cancel_cleanup_task()

    async def _cancel_cleanup_task(self) -> None:
        """Cancel and await the session cleanup background task."""
        task = self._cleanup_task
        if task is None or task.done():
            return
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
        except Exception as exc:
            logger.warning("Cleanup task error on shutdown: %s", exc)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------

    async def _shutdown(self) -> None:
        """
        Graceful shutdown: close all resources in reverse init order.

        Each step is guarded individually so a failure in one step does
        not prevent the others from running.

        Logs "Shutdown complete" BEFORE calling agent_logger.shutdown()
        so the message is captured by the file handler before it closes.
        """
        logger.info("Shutdown in progress…")

        # Close Telegram session.
        if self._bot is not None:
            try:
                await self._bot.session.close()
                logger.debug("Bot session closed")
            except Exception as exc:
                logger.warning("Bot session close error: %s", exc)

        # Close database connection.
        if self._db is not None:
            try:
                await self._db.close()
                logger.debug("Database closed")
            except Exception as exc:
                logger.warning("Database close error: %s", exc)

        # Close model provider HTTP session.
        if self._model_provider is not None:
            try:
                await self._model_provider.close()
                logger.debug("Model provider closed")
            except Exception as exc:
                logger.warning("Model provider close error: %s", exc)

        # Log "complete" BEFORE flushing handlers so it appears in the log file.
        if self._agent_logger is not None:
            self._agent_logger.log_shutdown("normal")
            logger.info("Shutdown complete")
            self._agent_logger.shutdown()  # Flush + close file handler.
        else:
            logger.info("Shutdown complete")


# ---------------------------------------------------------------------------
# Signal handling
# ---------------------------------------------------------------------------

def _install_signal_handlers(loop: asyncio.AbstractEventLoop) -> None:
    """
    Install SIGINT and SIGTERM handlers for clean shutdown on Termux.

    Uses loop.add_signal_handler (POSIX only — not supported on Windows).
    Each signal cancels all running asyncio tasks, which propagates
    CancelledError into dp.start_polling() and causes it to exit.

    asyncio.all_tasks() without a loop argument is used (the loop argument
    was deprecated in Python 3.10 and removed in 3.12).
    """
    def _on_signal(sig_name: str) -> None:
        logger.info("Signal %s received — initiating shutdown", sig_name)
        # Cancel all tasks on the loop so start_polling unwinds.
        for task in asyncio.all_tasks():
            task.cancel()

    if sys.platform == "win32":
        # Windows does not support add_signal_handler; rely on KeyboardInterrupt.
        return

    try:
        loop.add_signal_handler(signal.SIGINT,  lambda: _on_signal("SIGINT"))
        loop.add_signal_handler(signal.SIGTERM, lambda: _on_signal("SIGTERM"))
    except (NotImplementedError, RuntimeError) as exc:
        # Some environments don't support signal handlers (e.g. threads).
        logger.warning("Could not install signal handlers: %s", exc)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """
    Start the Telegram bot from the command line.

    Config path is read from the AGENT_CONFIG environment variable,
    with a fallback to config/config.json.

    Exit codes:
        0 — clean shutdown (SIGINT, SIGTERM, KeyboardInterrupt)
        1 — startup failure (bad config, missing token, etc.)
    """
    config_path = os.environ.get("AGENT_CONFIG", "config/config.json")
    profile = os.environ.get("AGENT_PROFILE", "")
    terminal = os.environ.get("AGENT_TERMINAL", "") == "1"
    bot = TelegramBot(config_path=config_path, profile_override=profile, terminal_mode=terminal)

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    _install_signal_handlers(loop)

    exit_code = 0
    try:
        loop.run_until_complete(bot.run())
    except (KeyboardInterrupt, asyncio.CancelledError):
        # Normal interactive shutdown — no error.
        pass
    except RuntimeError as exc:
        # Startup or config error — already logged; exit with error code.
        print(f"[FATAL] {exc}", file=sys.stderr)
        exit_code = 1
    except Exception as exc:
        # Unexpected error.
        print(f"[FATAL] Unexpected error: {exc}", file=sys.stderr)
        exit_code = 1
    finally:
        # Cancel any lingering tasks (e.g. if polling raised unexpectedly).
        pending = asyncio.all_tasks(loop)
        if pending:
            for task in pending:
                task.cancel()
            loop.run_until_complete(
                asyncio.gather(*pending, return_exceptions=True)
            )
        loop.close()

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
