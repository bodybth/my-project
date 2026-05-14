"""
agent/core/file_manager.py

Sandboxed file operations for the autonomous AI agent.
Designed for Termux on Android — all paths resolved and validated against
a configured workspace root before any I/O is performed.

Responsibilities:
- Read file contents (text or binary)
- Write / overwrite files safely (atomic write via temp file)
- Append to existing files
- Create new files (with optional parent directory creation)
- Delete files
- List directory contents
- Stat / existence checks
- Prevent path traversal outside the workspace root
- Return a structured FileResult for every operation
"""

import asyncio
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class FileResult:
    """
    Structured response returned by every FileManager operation.

    Fields:
        ok        : True when the operation completed without error.
        path      : Resolved absolute path that was operated on.
        data      : Operation payload — file contents, directory listing,
                    stat dict, etc.  None for write/delete operations.
        error     : Human-readable error message when ok is False.
        operation : Name of the operation that produced this result.
    """
    ok: bool
    path: str
    operation: str
    data: Any = None
    error: str = ""

    def __bool__(self) -> bool:
        return self.ok

    def summary(self) -> str:
        """One-line summary for logging / Telegram replies."""
        if self.ok:
            return f"OK [{self.operation}] {self.path}"
        return f"ERROR [{self.operation}] {self.path}: {self.error}"


# ---------------------------------------------------------------------------
# FileManager
# ---------------------------------------------------------------------------

class FileManager:
    """
    Sandboxed async-compatible file manager.

    All paths passed to every method are resolved to absolute paths and
    checked to ensure they remain inside `workspace_dir` before any I/O
    occurs.  Attempts to escape the workspace via ``../``, absolute paths
    outside the root, or symlinks that resolve outside are all rejected.

    File I/O is dispatched via `asyncio.to_thread` so the event loop is
    never blocked.  Path validation always happens on the async side before
    entering the thread — thread workers receive only pre-validated,
    fully-resolved Path objects and never call back into FileManager.

    Usage::

        fm = FileManager(
            workspace_dir="/data/data/com.termux/files/home/agent/workspace"
        )
        result = await fm.read("notes.txt")
        if result.ok:
            print(result.data)
    """

    def __init__(self, workspace_dir: str) -> None:
        """
        Args:
            workspace_dir: Absolute path to the sandboxed workspace root.
                           Every file operation is confined to this directory
                           and its descendants.

        Raises:
            RuntimeError: If the workspace does not exist, is not a directory,
                          or resolves to a path outside expected boundaries.
        """
        # Resolve once at construction time.  Stored as a string so that
        # containment checks use a stable, immutable reference even if the
        # filesystem changes (e.g. symlink retargeted) after init.
        root_path = Path(workspace_dir).resolve()

        if not root_path.exists():
            raise RuntimeError(
                f"FileManager workspace does not exist: {root_path}"
            )
        if not root_path.is_dir():
            raise RuntimeError(
                f"FileManager workspace is not a directory: {root_path}"
            )

        # Store as string — immutable, safe to compare from threads.
        self._root_str: str = str(root_path)
        self.root: Path = root_path

    # ------------------------------------------------------------------
    # Path helpers (synchronous — called on the async side only)
    # ------------------------------------------------------------------

    def _resolve(self, path: str | Path) -> Path:
        """
        Resolve *path* to an absolute Path, anchored to the workspace root
        when the path is relative.

        Does NOT check containment — use `_safe` for that.
        """
        p = Path(path)
        if p.is_absolute():
            return p.resolve()
        # Relative path → anchor to workspace root, then resolve.
        return (self.root / p).resolve()

    def _safe(self, path: str | Path) -> tuple[bool, Path, str]:
        """
        Resolve *path* and verify it stays inside the workspace root.

        Symlinks are fully resolved by `Path.resolve()` before the
        containment check, so a symlink whose target escapes the workspace
        is caught even if the link itself lives inside it.

        The containment check appends `os.sep` before the prefix comparison
        to prevent a workspace root of ``/home/agent`` from matching
        ``/home/agent-evil/...``.

        Returns:
            (True,  resolved_path, "")      — path is safe to use
            (False, resolved_path, reason)  — path escapes the workspace
        """
        resolved = self._resolve(path)
        resolved_str = str(resolved)

        if resolved_str != self._root_str and \
                not resolved_str.startswith(self._root_str + os.sep):
            return False, resolved, (
                f"path '{resolved}' is outside the workspace root "
                f"'{self._root_str}'"
            )

        return True, resolved, ""

    def _blocked(self, operation: str, resolved: Path, reason: str) -> FileResult:
        """Return a blocked/error FileResult using the resolved path string."""
        return FileResult(
            ok=False,
            path=str(resolved),
            operation=operation,
            error=reason,
        )

    # ------------------------------------------------------------------
    # Public async API
    # ------------------------------------------------------------------

    async def read(
        self,
        path: str | Path,
        encoding: str = "utf-8",
    ) -> FileResult:
        """
        Read a text file and return its contents as a string.

        Args:
            path     : Path to the file (relative to workspace or absolute
                       within workspace).
            encoding : Text encoding (default utf-8).

        Returns:
            FileResult with ``data`` set to the file contents string.
        """
        ok, resolved, reason = self._safe(path)
        if not ok:
            return self._blocked("read", resolved, reason)

        # Capture locals — thread worker must not call back into FileManager.
        _resolved = resolved
        _encoding = encoding

        def _read() -> FileResult:
            try:
                if not _resolved.is_file():
                    # Covers both "not found" and "is a directory".
                    return FileResult(
                        ok=False, path=str(_resolved), operation="read",
                        error=f"not a file or does not exist: {_resolved}",
                    )
                contents = _resolved.read_text(encoding=_encoding,
                                               errors="replace")
                return FileResult(ok=True, path=str(_resolved),
                                  operation="read", data=contents)
            except OSError as exc:
                return FileResult(ok=False, path=str(_resolved),
                                  operation="read",
                                  error=f"{type(exc).__name__}: {exc}")

        return await asyncio.to_thread(_read)

    async def read_bytes(self, path: str | Path) -> FileResult:
        """
        Read a file and return its raw bytes.

        Returns:
            FileResult with ``data`` set to a ``bytes`` object.
        """
        ok, resolved, reason = self._safe(path)
        if not ok:
            return self._blocked("read_bytes", resolved, reason)

        _resolved = resolved

        def _read() -> FileResult:
            try:
                if not _resolved.is_file():
                    return FileResult(
                        ok=False, path=str(_resolved), operation="read_bytes",
                        error=f"not a file or does not exist: {_resolved}",
                    )
                data = _resolved.read_bytes()
                return FileResult(ok=True, path=str(_resolved),
                                  operation="read_bytes", data=data)
            except OSError as exc:
                return FileResult(ok=False, path=str(_resolved),
                                  operation="read_bytes",
                                  error=f"{type(exc).__name__}: {exc}")

        return await asyncio.to_thread(_read)

    async def write(
        self,
        path: str | Path,
        content: str,
        encoding: str = "utf-8",
        create_parents: bool = True,
        overwrite: bool = True,
    ) -> FileResult:
        """
        Write text content to a file atomically.

        Uses a temp file in the same directory plus ``os.replace`` so the
        destination is never left in a partially-written state.

        When ``overwrite=False``, the file is created exclusively via
        ``O_CREAT | O_EXCL`` to eliminate the TOCTOU race that a
        separate exists-check would introduce.

        Args:
            path           : Destination path (relative or absolute in workspace).
            content        : Text to write.
            encoding       : Text encoding (default utf-8).
            create_parents : Create missing parent directories if True.
            overwrite      : If False, fail atomically when the file exists.

        Returns:
            FileResult with ``data=None`` on success.
        """
        ok, resolved, reason = self._safe(path)
        if not ok:
            return self._blocked("write", resolved, reason)

        # Validate parent containment on the async side before entering thread.
        parent = resolved.parent
        ok_parent, _, reason_parent = self._safe(parent)
        if not ok_parent:
            return self._blocked("write", resolved, reason_parent)

        _resolved = resolved
        _parent = parent
        _content = content
        _encoding = encoding
        _create_parents = create_parents
        _overwrite = overwrite

        def _write() -> FileResult:
            tmp_path: Optional[str] = None
            try:
                if _create_parents:
                    _parent.mkdir(parents=True, exist_ok=True)
                elif not _parent.is_dir():
                    return FileResult(
                        ok=False, path=str(_resolved), operation="write",
                        error=f"parent directory does not exist: {_parent}",
                    )

                if not _overwrite:
                    # Atomic exclusive create — no TOCTOU race.
                    try:
                        fd = os.open(
                            str(_resolved),
                            os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                            0o644,
                        )
                    except FileExistsError:
                        return FileResult(
                            ok=False, path=str(_resolved), operation="write",
                            error=f"file already exists and overwrite=False: "
                                  f"{_resolved}",
                        )
                    try:
                        with os.fdopen(fd, "w", encoding=_encoding) as f:
                            f.write(_content)
                    except OSError:
                        # Clean up the newly created empty file on write error.
                        try:
                            os.unlink(str(_resolved))
                        except OSError:
                            pass
                        raise
                    return FileResult(ok=True, path=str(_resolved),
                                      operation="write")

                # overwrite=True: atomic temp-file + os.replace.
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding=_encoding,
                    dir=str(_parent),
                    delete=False,
                    suffix=".tmp",
                ) as tmp:
                    tmp.write(_content)
                    tmp_path = tmp.name

                os.replace(tmp_path, str(_resolved))
                tmp_path = None  # Ownership transferred — do not delete.
                return FileResult(ok=True, path=str(_resolved), operation="write")

            except OSError as exc:
                return FileResult(ok=False, path=str(_resolved),
                                  operation="write",
                                  error=f"{type(exc).__name__}: {exc}")
            finally:
                # If os.replace never ran (exception between NamedTemp and
                # replace), clean up the orphaned temp file.
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except OSError:
                        pass

        return await asyncio.to_thread(_write)

    async def append(
        self,
        path: str | Path,
        content: str,
        encoding: str = "utf-8",
        create_parents: bool = True,
    ) -> FileResult:
        """
        Append text to a file.  Creates the file if it does not exist.

        Args:
            path           : Target file path.
            content        : Text to append.
            encoding       : Text encoding (default utf-8).
            create_parents : Create missing parent directories if True.

        Returns:
            FileResult with ``data=None`` on success.
        """
        ok, resolved, reason = self._safe(path)
        if not ok:
            return self._blocked("append", resolved, reason)

        _resolved = resolved
        _content = content
        _encoding = encoding
        _create_parents = create_parents

        def _append() -> FileResult:
            try:
                parent = _resolved.parent
                if _create_parents:
                    parent.mkdir(parents=True, exist_ok=True)
                elif not parent.is_dir():
                    return FileResult(
                        ok=False, path=str(_resolved), operation="append",
                        error=f"parent directory does not exist: {parent}",
                    )

                with _resolved.open("a", encoding=_encoding) as f:
                    f.write(_content)

                return FileResult(ok=True, path=str(_resolved),
                                  operation="append")
            except OSError as exc:
                return FileResult(ok=False, path=str(_resolved),
                                  operation="append",
                                  error=f"{type(exc).__name__}: {exc}")

        return await asyncio.to_thread(_append)

    async def delete(self, path: str | Path) -> FileResult:
        """
        Delete a single file.  Does not delete directories.

        Calls ``unlink`` directly and catches ``FileNotFoundError`` rather
        than doing an existence pre-check, eliminating the TOCTOU race.

        Returns:
            FileResult with ``data=None`` on success.
        """
        ok, resolved, reason = self._safe(path)
        if not ok:
            return self._blocked("delete", resolved, reason)

        _resolved = resolved

        def _delete() -> FileResult:
            try:
                # Attempt unlink directly — avoids TOCTOU from exists() check.
                _resolved.unlink()
                return FileResult(ok=True, path=str(_resolved),
                                  operation="delete")
            except FileNotFoundError:
                return FileResult(
                    ok=False, path=str(_resolved), operation="delete",
                    error=f"file not found: {_resolved}",
                )
            except IsADirectoryError:
                return FileResult(
                    ok=False, path=str(_resolved), operation="delete",
                    error="path is a directory; only files can be deleted",
                )
            except OSError as exc:
                return FileResult(ok=False, path=str(_resolved),
                                  operation="delete",
                                  error=f"{type(exc).__name__}: {exc}")

        return await asyncio.to_thread(_delete)

    async def mkdir(
        self,
        path: str | Path,
        parents: bool = True,
        exist_ok: bool = True,
    ) -> FileResult:
        """
        Create a directory (and optionally its parents).

        Args:
            path      : Directory path to create.
            parents   : Create missing parent directories (default True).
            exist_ok  : Do not error if the directory already exists.

        Returns:
            FileResult with ``data=None`` on success.
        """
        ok, resolved, reason = self._safe(path)
        if not ok:
            return self._blocked("mkdir", resolved, reason)

        _resolved = resolved
        _parents = parents
        _exist_ok = exist_ok

        def _mkdir() -> FileResult:
            try:
                _resolved.mkdir(parents=_parents, exist_ok=_exist_ok)
                return FileResult(ok=True, path=str(_resolved),
                                  operation="mkdir")
            except FileExistsError:
                return FileResult(
                    ok=False, path=str(_resolved), operation="mkdir",
                    error=f"path already exists and exist_ok=False: {_resolved}",
                )
            except OSError as exc:
                return FileResult(ok=False, path=str(_resolved),
                                  operation="mkdir",
                                  error=f"{type(exc).__name__}: {exc}")

        return await asyncio.to_thread(_mkdir)

    async def listdir(self, path: Optional[str | Path] = None) -> FileResult:
        """
        List the contents of a directory.

        Args:
            path: Directory to list.  Defaults to the workspace root when
                  None.  Explicit ``None`` rather than ``"."`` avoids
                  ambiguity with the process CWD.

        Returns:
            FileResult with ``data`` set to a list of dicts::

                [
                    {
                        "name"    : "filename.txt",
                        "type"    : "file" | "dir" | "symlink" | "other",
                        "size"    : 1024,    # bytes; 0 for dirs / unknowns
                        "path"    : "/abs/path/to/filename.txt",
                    },
                    ...
                ]
        """
        target = path if path is not None else self.root

        ok, resolved, reason = self._safe(target)
        if not ok:
            return self._blocked("listdir", resolved, reason)

        _resolved = resolved

        def _list() -> FileResult:
            entries = []
            try:
                # Use iterdir() directly — catches both "not found" and
                # "not a directory" without a separate pre-check.
                for entry in sorted(_resolved.iterdir(), key=lambda e: e.name):
                    if entry.is_symlink():
                        kind = "symlink"
                    elif entry.is_dir():
                        kind = "dir"
                    elif entry.is_file():
                        kind = "file"
                    else:
                        kind = "other"

                    try:
                        size = entry.stat().st_size if entry.is_file() else 0
                    except OSError:
                        size = 0

                    entries.append({
                        "name": entry.name,
                        "type": kind,
                        "size": size,
                        "path": str(entry),
                    })

                return FileResult(ok=True, path=str(_resolved),
                                  operation="listdir", data=entries)

            except FileNotFoundError:
                return FileResult(
                    ok=False, path=str(_resolved), operation="listdir",
                    error=f"directory not found: {_resolved}",
                )
            except NotADirectoryError:
                return FileResult(
                    ok=False, path=str(_resolved), operation="listdir",
                    error=f"path is not a directory: {_resolved}",
                )
            except OSError as exc:
                return FileResult(ok=False, path=str(_resolved),
                                  operation="listdir",
                                  error=f"{type(exc).__name__}: {exc}")

        return await asyncio.to_thread(_list)

    async def stat(self, path: str | Path) -> FileResult:
        """
        Return metadata about a file or directory.

        Returns:
            FileResult with ``data`` set to a dict::

                {
                    "path"      : "/abs/path",
                    "exists"    : True,
                    "is_file"   : True,
                    "is_dir"    : False,
                    "is_symlink": False,
                    "size"      : 2048,
                    "mode"      : "0o100644",
                }
        """
        ok, resolved, reason = self._safe(path)
        if not ok:
            return self._blocked("stat", resolved, reason)

        _resolved = resolved

        def _stat() -> FileResult:
            try:
                exists = _resolved.exists()
                info: dict[str, Any] = {
                    "path": str(_resolved),
                    "exists": exists,
                    "is_file": False,
                    "is_dir": False,
                    "is_symlink": _resolved.is_symlink(),
                    "size": 0,
                    "mode": "",
                }
                if exists:
                    st = _resolved.stat()
                    info["is_file"] = _resolved.is_file()
                    info["is_dir"] = _resolved.is_dir()
                    info["size"] = st.st_size
                    info["mode"] = oct(st.st_mode)

                return FileResult(ok=True, path=str(_resolved),
                                  operation="stat", data=info)
            except OSError as exc:
                return FileResult(ok=False, path=str(_resolved),
                                  operation="stat",
                                  error=f"{type(exc).__name__}: {exc}")

        return await asyncio.to_thread(_stat)

    async def exists(self, path: str | Path) -> bool:
        """
        Return True if *path* exists inside the workspace, False otherwise.

        Out-of-workspace paths return False rather than raising.
        """
        ok, resolved, _ = self._safe(path)
        if not ok:
            return False

        _resolved = resolved

        def _exists() -> bool:
            return _resolved.exists()

        return await asyncio.to_thread(_exists)

    async def move(
        self,
        src: str | Path,
        dst: str | Path,
        create_parents: bool = True,
        overwrite: bool = True,
    ) -> FileResult:
        """
        Move (rename) a file within the workspace.

        Both source and destination must resolve inside the workspace root.
        Uses ``os.replace`` which is atomic on POSIX / Android when both
        paths share the same filesystem (guaranteed here by the sandbox).

        Args:
            src            : Source file path.
            dst            : Destination file path.
            create_parents : Create missing parent directories for dst.
            overwrite      : If False, fail when the destination exists.

        Returns:
            FileResult with ``data=None`` on success; ``path`` is the dst.
        """
        ok_src, resolved_src, reason_src = self._safe(src)
        if not ok_src:
            return self._blocked("move", resolved_src, reason_src)

        ok_dst, resolved_dst, reason_dst = self._safe(dst)
        if not ok_dst:
            return self._blocked("move", resolved_dst, reason_dst)

        _src = resolved_src
        _dst = resolved_dst
        _create_parents = create_parents
        _overwrite = overwrite

        def _move() -> FileResult:
            try:
                if _create_parents:
                    _dst.parent.mkdir(parents=True, exist_ok=True)

                if not _overwrite:
                    # Atomic exclusive check via O_CREAT | O_EXCL on dst,
                    # then immediately close — we only want the reservation.
                    try:
                        fd = os.open(str(_dst),
                                     os.O_WRONLY | os.O_CREAT | os.O_EXCL,
                                     0o644)
                        os.close(fd)
                        # Slot reserved; now atomically replace with src.
                        os.replace(str(_src), str(_dst))
                    except FileExistsError:
                        return FileResult(
                            ok=False, path=str(_dst), operation="move",
                            error=f"destination exists and overwrite=False: "
                                  f"{_dst}",
                        )
                else:
                    # os.replace is atomic and overwrites dst if it exists.
                    os.replace(str(_src), str(_dst))

                return FileResult(ok=True, path=str(_dst), operation="move")

            except FileNotFoundError:
                return FileResult(
                    ok=False, path=str(_src), operation="move",
                    error=f"source not found: {_src}",
                )
            except OSError as exc:
                return FileResult(ok=False, path=str(_dst), operation="move",
                                  error=f"{type(exc).__name__}: {exc}")

        return await asyncio.to_thread(_move)
