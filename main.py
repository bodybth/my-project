"""
agent/main.py

Application entry point for the autonomous AI agent.

Responsibilities:
- Enforce Python 3.11+ requirement
- Configure sys.path so all packages resolve from any working directory
- Optionally auto-start and auto-stop Ollama (--ollama flag)
- Parse CLI arguments (--config, --version, --terminal, --ollama, --loglevel)
- Delegate Telegram bot lifecycle to bot.bot.main()
- Provide a terminal REPL for local testing without Telegram
"""

import argparse
import asyncio
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# Python version guard — must run before any project imports
# ---------------------------------------------------------------------------

_MIN_PYTHON: tuple[int, int] = (3, 11)

if sys.version_info < _MIN_PYTHON:
    print(
        f"[ERROR] Python {_MIN_PYTHON[0]}.{_MIN_PYTHON[1]}+ is required. "
        f"Running: Python {sys.version.split()[0]}",
        file=sys.stderr,
    )
    sys.exit(1)

# ---------------------------------------------------------------------------
# Path setup — ensures `from core.x import ...` works regardless of cwd
# ---------------------------------------------------------------------------

_AGENT_DIR = Path(__file__).parent.resolve()
if str(_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(_AGENT_DIR))

_VERSION = "2.6.1"

# ---------------------------------------------------------------------------
# Ollama manager — always auto-starts, no flag needed
# ---------------------------------------------------------------------------

def _is_ollama_running() -> bool:
    """Check if Ollama is already serving on port 11434."""
    import socket
    try:
        with socket.create_connection(("127.0.0.1", 11434), timeout=1):
            return True
    except OSError:
        return False


def _list_ollama_models() -> list[str]:
    """
    Return installed model names from `ollama list`.
    Returns empty list if ollama is not installed or no models found.
    """
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True, text=True, timeout=10,
        )
        models: list[str] = []
        for line in result.stdout.splitlines()[1:]:   # skip header row
            parts = line.split()
            if parts:
                models.append(parts[0])
        return models
    except Exception:
        return []


def _pick_model(models: list[str], current: str) -> str:
    """
    Interactive model picker shown at startup.
    Returns the chosen model name, or `current` if selection is skipped.
    """
    if not models:
        return current

    print("\n\033[1;96m── Available Ollama models ──\033[0m")
    for i, name in enumerate(models, 1):
        marker = " ◀ current" if name == current else ""
        print(f"  \033[96m{i}.\033[0m {name}{marker}")
    print(f"  \033[90m0. Keep current ({current})\033[0m")

    while True:
        try:
            raw = input("\033[1;96mPick a model [0]: \033[0m").strip()
        except (EOFError, KeyboardInterrupt):
            return current
        if not raw or raw == "0":
            return current
        try:
            idx = int(raw) - 1
            if 0 <= idx < len(models):
                return models[idx]
        except ValueError:
            pass
        print("  Invalid choice — enter a number from the list.")


class OllamaManager:
    """
    Auto-starts Ollama in the background when the agent launches,
    and stops it cleanly on exit — unless it was already running
    before we started (in that case we leave it alone).
    """

    def __init__(self) -> None:
        self._process: subprocess.Popen | None = None
        self._we_started_it: bool = False

    def ensure_running(self) -> None:
        """Start Ollama if not already running. Skips if already up."""
        if _is_ollama_running():
            print("\033[90m[ollama] Already running — skipping auto-start.\033[0m")
            self._we_started_it = False
            return

        logs_dir = _AGENT_DIR / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "ollama_serve.log"

        print("\033[94m[ollama] Starting server…\033[0m")
        with open(log_path, "w") as log_file:
            self._process = subprocess.Popen(
                ["ollama", "serve"],
                stdout=log_file,
                stderr=log_file,
                preexec_fn=os.setsid,
            )
        self._we_started_it = True

        # Wait up to 8 s for the port to open.
        for _ in range(16):
            time.sleep(0.5)
            if _is_ollama_running():
                print(f"\033[94m[ollama] Ready  (log: {log_path})\033[0m")
                return
        print("\033[93m[ollama] Warning: server may not be ready yet.\033[0m")

    def stop(self) -> None:
        """Stop Ollama only if we were the ones who started it."""
        if not self._we_started_it or self._process is None:
            return
        print("\n\033[93m[ollama] Stopping server…\033[0m")
        try:
            os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)
        except (ProcessLookupError, OSError):
            pass
        self._process = None
        self._we_started_it = False


# ---------------------------------------------------------------------------
# Terminal REPL
# ---------------------------------------------------------------------------

async def _run_terminal(config_path: str, ollama_mgr: OllamaManager, profile: str = "") -> None:
    """Interactive terminal REPL — no Telegram needed."""
    from bot.bot import TelegramBot
    from core.agent import TaskRequest

    bot_wrapper = TelegramBot(config_path=config_path, profile_override=profile, terminal_mode=True)
    await bot_wrapper._startup(terminal_mode=True)

    # bot._agent is set by _startup()
    agent = getattr(bot_wrapper, "_agent", None)
    if agent is None:
        print("\033[91m[FATAL] Agent instance not found after startup.\033[0m")
        return

    print(f"\n\033[1;92m🤖  Autonomous AI Agent v{_VERSION} — Terminal Mode\033[0m")
    print("\033[90mEnter a prompt and press Enter.  Type 'exit' or Ctrl-D to quit.\033[0m\n")

    async def print_update(msg: str) -> None:
        print(f"\033[94m  [{msg}]\033[0m")

    loop = asyncio.get_running_loop()

    try:
        while True:
            try:
                user_input: str = await loop.run_in_executor(
                    None, lambda: input("\033[1;32m>>> \033[0m").strip()
                )
            except EOFError:
                break  # Ctrl-D

            if not user_input:
                continue
            if user_input.lower() in ("exit", "quit"):
                break

            # Built-in REPL commands — no model call needed
            if user_input.lower() in ("clear", "clear history", "/clear"):
                count = agent.clear_conversation()
                print(f"\033[90m  Conversation cleared ({count} messages).\033[0m")
                continue

            if user_input.lower() in ("history", "/history"):
                conv = agent.get_conversation()
                if not conv:
                    print("\033[90m  No conversation history yet.\033[0m")
                else:
                    print()
                    for msg in conv:
                        role_color = "\033[1;32m" if msg["role"] == "user" else "\033[1;94m"
                        role_label = "You" if msg["role"] == "user" else "Agent"
                        print(f"{role_color}{role_label}:\033[0m {msg['content'][:200]}")
                    print()
                continue

            if user_input.lower() in ("tasks", "/tasks"):
                results = agent.get_history(limit=10)
                if not results:
                    print("\033[90m  No task history yet.\033[0m")
                else:
                    print()
                    for r in results:
                        status_color = "\033[92m" if r.success else "\033[91m"
                        print(
                            f"  {status_color}{r.status.value:8}\033[0m "
                            f"{r.duration_s:6.1f}s  "
                            f"\033[90m{r.intent.name:8}\033[0m  "
                            f"{r.output[:60].replace(chr(10),' ')}"
                        )
                    print()
                continue

            if user_input.lower() in ("help", "/help"):
                print("""
\033[1;96m  Built-in commands:\033[0m
  clear / /clear      — clear conversation memory
  history / /history  — show conversation so far
  tasks / /tasks      — show last 10 task results
  help / /help        — show this message
  exit / quit         — exit the agent
""")
                continue

            request = TaskRequest(prompt=user_input)
            start_clock = time.perf_counter()
            current_task: asyncio.Task | None = None

            try:
                current_task = asyncio.create_task(
                    agent.execute_task(request, on_update=print_update)
                )
                result = await current_task
                elapsed = time.perf_counter() - start_clock

                if result.success:
                    print(f"\n\033[1;32m✓ [SUCCESS] {elapsed:.2f}s\033[0m")
                    print(result.output)
                else:
                    print(f"\n\033[1;31m✗ [FAILED] {elapsed:.2f}s\033[0m")
                    print(f"Error: {result.error}")
                    if result.output:
                        print(result.output)

            except asyncio.CancelledError:
                elapsed = time.perf_counter() - start_clock
                print(f"\n\033[93m[!] Task stopped after {elapsed:.2f}s.\033[0m")

            except KeyboardInterrupt:
                # Ctrl-C cancels the current task but keeps the REPL alive.
                if current_task and not current_task.done():
                    current_task.cancel()
                    try:
                        await current_task
                    except asyncio.CancelledError:
                        pass
                elapsed = time.perf_counter() - start_clock
                print(f"\n\033[93m[!] Interrupted after {elapsed:.2f}s.\033[0m")

            except Exception as exc:
                elapsed = time.perf_counter() - start_clock
                print(f"\n\033[91m[Error] {elapsed:.2f}s: {exc}\033[0m")

    finally:
        try:
            await bot_wrapper._shutdown()
        except Exception:
            pass
        ollama_mgr.stop()


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def _load_config_json(config_path: str) -> dict:
    """Load config.json, return empty dict on failure."""
    import json
    try:
        with open(config_path) as f:
            return json.load(f)
    except Exception:
        return {}


def _save_model_to_config(config_path: str, model_name: str) -> None:
    """Persist the chosen model name back to config.json (legacy, top-level model)."""
    import json
    try:
        with open(config_path) as f:
            cfg = json.load(f)
        cfg.setdefault("model", {})["model"] = model_name
        with open(config_path, "w") as f:
            json.dump(cfg, f, indent=2)
    except Exception as exc:
        print(f"\033[93m[!] Could not save model choice: {exc}\033[0m")


def _save_model_to_profile(config_path: str, profile: str, model_name: str) -> None:
    """Persist the chosen model name into the named profile in config.json."""
    import json
    try:
        with open(config_path) as f:
            cfg = json.load(f)
        cfg.setdefault("profiles", {}).setdefault(profile, {})["model"] = model_name
        with open(config_path, "w") as f:
            json.dump(cfg, f, indent=2)
    except Exception as exc:
        print(f"\033[93m[!] Could not save model choice: {exc}\033[0m")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Autonomous AI Agent — Termux edition",
    )
    parser.add_argument(
        "--config",
        default="config/config.json",
        help="Path to config.json (default: config/config.json)",
    )
    parser.add_argument(
        "--terminal",
        action="store_true",
        help="Run interactive terminal REPL instead of Telegram bot",
    )
    parser.add_argument(
        "--profile",
        default=None,
        choices=["local", "cloud"],
        help="Model profile to use: 'local' (Ollama) or 'cloud' (OpenRouter). "
             "Overrides active_profile in config.json.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Ollama model to use (e.g. qwen2.5-coder:3b). Only applies to local profile.",
    )
    parser.add_argument(
        "--no-model-pick",
        action="store_true",
        help="Skip the model picker at startup and use whatever is in config.json",
    )
    parser.add_argument(
        "--loglevel",
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override log level from config",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {_VERSION}",
    )

    args = parser.parse_args()

    if args.loglevel:
        os.environ["AGENT_LOG_LEVEL"] = args.loglevel

    # Resolve effective profile
    profile = args.profile or ""

    # Determine if we're using local (Ollama) or cloud based on profile
    cfg_peek = _load_config_json(args.config)
    if not profile:
        profile = cfg_peek.get("active_profile", "local")

    is_local = (profile == "local")
    is_cloud  = (profile == "cloud")

    # Show which profile is active
    profile_color = "\033[94m" if is_local else "\033[95m"
    profile_label = f"LOCAL (Ollama)" if is_local else f"CLOUD (OpenRouter)"
    print(f"{profile_color}[profile] {profile_label}\033[0m")

    # --- Step 1: Ollama — only needed for local profile ---
    ollama_mgr = OllamaManager()
    if is_local:
        try:
            ollama_mgr.ensure_running()
        except FileNotFoundError:
            print("\033[91m[!] `ollama` not found. Install Ollama first.\033[0m")
            sys.exit(1)
    else:
        print("\033[90m[ollama] Cloud profile — skipping Ollama.\033[0m")

    # --- Step 2: Model picker — only for local profile ---
    if is_local:
        if args.model:
            _save_model_to_profile(args.config, "local", args.model)
            print(f"\033[94m[model] Using: {args.model}\033[0m")
        elif not args.no_model_pick:
            profiles = cfg_peek.get("profiles", {})
            current_model = profiles.get("local", {}).get("model", "")
            models = _list_ollama_models()
            chosen = _pick_model(models, current_model)
            if chosen and chosen != current_model:
                _save_model_to_profile(args.config, "local", chosen)
                print(f"\033[94m[model] Switched to: {chosen}\033[0m")
            elif chosen:
                print(f"\033[90m[model] Keeping: {chosen}\033[0m")
    else:
        # Show which cloud model is configured
        profiles = cfg_peek.get("profiles", {})
        cloud_model = profiles.get("cloud", {}).get("model", "?")
        print(f"\033[95m[model] {cloud_model}\033[0m")

    # --- Step 3: Run ---
    try:
        if args.terminal:
            try:
                asyncio.run(_run_terminal(args.config, ollama_mgr, profile))
            except KeyboardInterrupt:
                pass
        else:
            from bot.bot import main as _bot_main
            os.environ["AGENT_CONFIG"] = args.config
            os.environ["AGENT_PROFILE"] = profile
            os.environ["AGENT_TERMINAL"] = "0"
            try:
                _bot_main()
            except KeyboardInterrupt:
                pass
    finally:
        ollama_mgr.stop()


if __name__ == "__main__":
    main()
