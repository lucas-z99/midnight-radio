"""Vault Git backup sync and portable bookshelf EPUB scanner."""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal, Protocol

from midnight_radio.config import sanitize_vault_stem
from midnight_radio.parsers import BookParseError, BookParser
from midnight_radio.storage import LibraryStore

logger = logging.getLogger(__name__)

DEFAULT_GIT_TIMEOUT_SECONDS: float = 20.0
_REMOTE_AHEAD_MARKERS: tuple[str, ...] = ("non-fast-forward", "fetch first", "rejected")
_MAX_ERROR_DETAIL_CHARS = 240

VaultSyncStatus = Literal["pushed", "up_to_date"]


@dataclass(frozen=True)
class VaultSyncResult:
    """Outcome of a push-only vault repository sync."""

    status: VaultSyncStatus
    message: str

    def to_dict(self) -> dict[str, str]:
        """Serialize sync result for JSON API responses."""
        return {"status": self.status, "message": self.message}


@dataclass(frozen=True)
class VaultScanResult:
    """Outcome of scanning ``vault/books/*.epub`` for unimported books."""

    imported: int
    total: int

    def to_dict(self) -> dict[str, int]:
        """Serialize scan counts for JSON API responses."""
        return {"imported": self.imported, "total": self.total}


class VaultSyncError(RuntimeError):
    """Error raised when vault Git sync cannot complete, mapped to an HTTP status."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class GitCommandRunner(Protocol):
    """Callable interface for running a git command with explicit env and timeout."""

    def __call__(
        self,
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]: ...


def is_vault_git_enabled(vault_dir: Path) -> bool:
    """Return True when vault_dir contains a .git entry and git is available on PATH."""
    return (vault_dir / ".git").exists() and shutil.which("git") is not None


def run_git_command(
    args: Sequence[str],
    *,
    env: Mapping[str, str],
    timeout: float = DEFAULT_GIT_TIMEOUT_SECONDS,
) -> subprocess.CompletedProcess[str]:
    """Execute a git command without shell expansion and capture UTF-8 output."""
    kwargs: dict[str, object] = {}
    if sys.platform == "win32":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
    return subprocess.run(
        list(args),
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=dict(env),
        timeout=timeout,
        check=False,
        **kwargs,
    )


def _is_remote_ahead_error(output: str) -> bool:
    lowered = output.lower()
    return any(marker in lowered for marker in _REMOTE_AHEAD_MARKERS)


def _summarize_git_error(result: subprocess.CompletedProcess[str], action: str) -> str:
    raw = (result.stderr or "").strip() or (result.stdout or "").strip()
    if not raw:
        return f"git {action} failed (exit code {result.returncode})"

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    selected = next(
        (line for line in lines if line.lower().startswith(("fatal:", "error:"))),
        lines[0],
    )
    if len(selected) > _MAX_ERROR_DETAIL_CHARS:
        return selected[: _MAX_ERROR_DETAIL_CHARS - 3].rstrip() + "..."
    return selected


def sync_vault_repo(
    vault_dir: Path,
    *,
    git_runner: GitCommandRunner = run_git_command,
    timeout: float = DEFAULT_GIT_TIMEOUT_SECONDS,
    now_fn: Callable[[], datetime] = datetime.now,
) -> VaultSyncResult:
    """Stage/commit local vault changes if dirty and push to remote without pull/rebase."""
    if not (vault_dir / ".git").exists():
        raise VaultSyncError(400, "Vault folder is not a Git repository")

    resolved_dir = vault_dir.resolve()
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}

    def _run_git(subcommand: Sequence[str], action: str) -> subprocess.CompletedProcess[str]:
        cmd = ["git", "-C", str(resolved_dir), *subcommand]
        try:
            return git_runner(cmd, env=env, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise VaultSyncError(
                504,
                f"Git {action} timed out after {int(timeout)}s",
            ) from exc
        except FileNotFoundError as exc:
            raise VaultSyncError(502, "Git executable not found on PATH") from exc
        except OSError as exc:
            raise VaultSyncError(502, f"Failed to run git {action}: {exc}") from exc

    status_res = _run_git(["status", "--porcelain"], "status")
    if status_res.returncode != 0:
        raise VaultSyncError(502, _summarize_git_error(status_res, "status"))

    committed = False
    if status_res.stdout.strip():
        add_res = _run_git(["add", "-A"], "add")
        if add_res.returncode != 0:
            raise VaultSyncError(502, _summarize_git_error(add_res, "add"))

        timestamp = now_fn().strftime("%Y-%m-%d %H:%M")
        commit_res = _run_git(["commit", "-m", f"Sync vault ({timestamp})"], "commit")
        if commit_res.returncode == 0:
            committed = True
        else:
            combined_commit = f"{commit_res.stdout}\n{commit_res.stderr}".lower()
            if (
                "nothing to commit" in combined_commit
                or "nothing added to commit" in combined_commit
            ):
                committed = False
            else:
                raise VaultSyncError(502, _summarize_git_error(commit_res, "commit"))

    push_res = _run_git(["push"], "push")
    push_output = f"{push_res.stderr}\n{push_res.stdout}".strip()
    if push_res.returncode != 0:
        if _is_remote_ahead_error(push_output):
            raise VaultSyncError(409, "Remote is ahead — pull manually in vault/")
        raise VaultSyncError(502, _summarize_git_error(push_res, "push"))

    if not committed and "everything up-to-date" in push_output.lower():
        return VaultSyncResult(status="up_to_date", message="Vault already up to date")

    return VaultSyncResult(status="pushed", message="Backed up vault to GitHub")


def scan_vault_books(
    books_dir: Path,
    *,
    store: LibraryStore,
    parser: BookParser,
) -> VaultScanResult:
    """Import any unindexed ``*.epub`` files in ``books_dir`` idempotently."""
    if not books_dir.is_dir():
        return VaultScanResult(imported=0, total=len(store.list_books()))

    existing_stems = {stem.lower() for stem in store.list_vault_stems() if stem.strip()}
    imported = 0

    candidates = sorted(books_dir.iterdir(), key=lambda item: item.name.lower())
    for epub_path in candidates:
        if not epub_path.is_file() or epub_path.name.startswith("."):
            continue
        if epub_path.suffix.lower() != ".epub":
            continue

        raw_stem = epub_path.stem.strip()
        if not raw_stem:
            continue
        sanitized_stem = sanitize_vault_stem(raw_stem)
        if raw_stem.lower() in existing_stems or sanitized_stem.lower() in existing_stems:
            continue

        try:
            parsed = parser.parse(epub_path)
        except (BookParseError, OSError) as exc:
            logger.warning("Skipping unreadable vault EPUB %s: %s", epub_path, exc)
            continue

        save_result = store.save_book(
            parsed,
            epub_path=epub_path,
            vault_stem=raw_stem,
        )
        if not save_result.already_exists:
            imported += 1
            existing_stems.add(save_result.book.vault_stem.lower())

    return VaultScanResult(imported=imported, total=len(store.list_books()))
