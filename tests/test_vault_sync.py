"""Offline unit tests for vault_sync Git detection, push-only sync, and bookshelf scanning."""

from __future__ import annotations

import io
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path

import pytest
from ebooklib import epub

from midnight_radio.parsers import EpubParser
from midnight_radio.storage import LibraryStore
from midnight_radio.vault_sync import (
    DEFAULT_GIT_TIMEOUT_SECONDS,
    VaultScanResult,
    VaultSyncError,
    VaultSyncResult,
    is_vault_git_enabled,
    run_git_command,
    scan_vault_books,
    sync_vault_repo,
)


def _completed(
    args: Sequence[str],
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=list(args),
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


def _write_sample_epub(path: Path, *, title: str) -> None:
    book = epub.EpubBook()
    book.set_identifier(f"id-{title}")
    book.set_title(title)
    book.set_language("en")
    book.add_author("Author")
    ch0 = epub.EpubHtml(title="One", file_name="ch0.xhtml", lang="en")
    ch0.content = (
        '<html xmlns="http://www.w3.org/1999/xhtml">'
        f"<body><h1>{title}</h1><p>First sentence inside {title}.</p></body>"
        "</html>"
    )
    book.add_item(ch0)
    book.add_item(epub.EpubNcx())
    book.spine = [ch0]
    buf = io.BytesIO()
    epub.write_epub(buf, book, options={"raise_exceptions": True})
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.getvalue())


def test_is_vault_git_enabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    vault_dir = tmp_path / "vault"
    monkeypatch.setattr(shutil, "which", lambda cmd: "/usr/bin/git" if cmd == "git" else None)

    assert is_vault_git_enabled(vault_dir) is False

    vault_dir.mkdir(parents=True)
    assert is_vault_git_enabled(vault_dir) is False

    git_dir = vault_dir / ".git"
    git_dir.mkdir()
    assert is_vault_git_enabled(vault_dir) is True

    git_dir.rmdir()
    git_dir.write_text("gitdir: ../.git/modules/vault\n", encoding="utf-8")
    assert is_vault_git_enabled(vault_dir) is True

    monkeypatch.setattr(shutil, "which", lambda _cmd: None)
    assert is_vault_git_enabled(vault_dir) is False


def test_run_git_command_uses_shell_false_env_and_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    def _fake_subprocess_run(
        cmd: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return _completed(cmd, returncode=0, stdout="ok")

    monkeypatch.setattr(subprocess, "run", _fake_subprocess_run)

    res = run_git_command(
        ("git", "-C", "/tmp/vault", "status", "--porcelain"),
        env={"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin"},
    )

    assert res.returncode == 0
    assert res.stdout == "ok"
    assert captured["cmd"] == ["git", "-C", "/tmp/vault", "status", "--porcelain"]
    kwargs = captured["kwargs"]
    assert isinstance(kwargs, dict)
    assert kwargs["shell"] is False
    assert kwargs["capture_output"] is True
    assert kwargs["text"] is True
    assert kwargs["encoding"] == "utf-8"
    assert kwargs["errors"] == "replace"
    assert kwargs["timeout"] == DEFAULT_GIT_TIMEOUT_SECONDS
    assert kwargs["check"] is False
    assert kwargs["env"] == {"GIT_TERMINAL_PROMPT": "0", "PATH": "/usr/bin"}


def test_sync_vault_repo_missing_git_dir(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    vault_dir.mkdir(parents=True)
    calls: list[list[str]] = []

    def _runner(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        calls.append(list(args))
        return _completed(args)

    with pytest.raises(VaultSyncError) as exc_info:
        sync_vault_repo(vault_dir, git_runner=_runner)

    assert exc_info.value.status_code == 400
    assert exc_info.value.detail == "Vault folder is not a Git repository"
    assert calls == []


def test_sync_vault_repo_dirty_commits_and_pushes(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    (vault_dir / ".git").mkdir(parents=True)
    calls: list[tuple[list[str], dict[str, str], float]] = []

    def _runner(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        calls.append((list(args), dict(env), timeout))
        subcmd = list(args[3:])
        if subcmd == ["status", "--porcelain"]:
            return _completed(args, stdout=" M phonemes.json\n")
        if subcmd == ["add", "-A"]:
            return _completed(args)
        if subcmd[:2] == ["commit", "-m"]:
            return _completed(args, stdout="[main 1234abc] Sync vault\n")
        if subcmd == ["push"]:
            return _completed(args, stderr="To origin\n   1111111..2222222  main -> main\n")
        raise AssertionError(f"Unexpected git command: {args}")

    result = sync_vault_repo(
        vault_dir,
        git_runner=_runner,
        now_fn=lambda: datetime(2026, 12, 6, 2, 15, 30),
    )

    assert result == VaultSyncResult(status="pushed", message="Backed up vault to GitHub")
    resolved = str(vault_dir.resolve())
    assert [call[0] for call in calls] == [
        ["git", "-C", resolved, "status", "--porcelain"],
        ["git", "-C", resolved, "add", "-A"],
        ["git", "-C", resolved, "commit", "-m", "Sync vault (2026-12-06 02:15)"],
        ["git", "-C", resolved, "push"],
    ]
    for _args, env, timeout in calls:
        assert env["GIT_TERMINAL_PROMPT"] == "0"
        assert timeout == DEFAULT_GIT_TIMEOUT_SECONDS


def test_sync_vault_repo_clean_up_to_date(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    (vault_dir / ".git").mkdir(parents=True)
    commands: list[list[str]] = []

    def _runner(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        commands.append(list(args[3:]))
        if list(args[3:]) == ["status", "--porcelain"]:
            return _completed(args, stdout="")
        if list(args[3:]) == ["push"]:
            return _completed(args, stderr="Everything up-to-date\n")
        raise AssertionError(f"Unexpected git command: {args}")

    result = sync_vault_repo(vault_dir, git_runner=_runner)

    assert result == VaultSyncResult(status="up_to_date", message="Vault already up to date")
    assert commands == [["status", "--porcelain"], ["push"]]


def test_sync_vault_repo_clean_pushes_pending_commits(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    (vault_dir / ".git").mkdir(parents=True)
    commands: list[list[str]] = []

    def _runner(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        commands.append(list(args[3:]))
        if list(args[3:]) == ["status", "--porcelain"]:
            return _completed(args, stdout="")
        if list(args[3:]) == ["push"]:
            return _completed(args, stderr="To origin\n   abc1234..def5678  main -> main\n")
        raise AssertionError(f"Unexpected git command: {args}")

    result = sync_vault_repo(vault_dir, git_runner=_runner)

    assert result == VaultSyncResult(status="pushed", message="Backed up vault to GitHub")
    assert commands == [["status", "--porcelain"], ["push"]]


@pytest.mark.parametrize(
    "stderr_text",
    [
        "! [rejected] main -> main (non-fast-forward)",
        "error: failed to push some refs\nhint: Updates were rejected (fetch first)",
        "To origin\n ! [rejected] main -> main (fetch first)\n",
    ],
)
def test_sync_vault_repo_remote_ahead_rejected_without_pull_or_rebase(
    tmp_path: Path,
    stderr_text: str,
) -> None:
    vault_dir = tmp_path / "vault"
    (vault_dir / ".git").mkdir(parents=True)
    invoked: list[list[str]] = []

    def _runner(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        invoked.append(list(args))
        if list(args[3:]) == ["status", "--porcelain"]:
            return _completed(args, stdout="")
        if list(args[3:]) == ["push"]:
            return _completed(args, returncode=1, stderr=stderr_text)
        raise AssertionError(f"Unexpected git command: {args}")

    with pytest.raises(VaultSyncError) as exc_info:
        sync_vault_repo(vault_dir, git_runner=_runner)

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail == "Remote is ahead — pull manually in vault/"
    flat_tokens = [token for cmd in invoked for token in cmd]
    assert "pull" not in flat_tokens
    assert "rebase" not in flat_tokens


def test_sync_vault_repo_error_and_timeout_handling(tmp_path: Path) -> None:
    vault_dir = tmp_path / "vault"
    (vault_dir / ".git").mkdir(parents=True)

    def _auth_fail(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        if list(args[3:]) == ["status", "--porcelain"]:
            return _completed(args, stdout="")
        return _completed(
            args,
            returncode=128,
            stderr="remote: Invalid username or token.\nfatal: Authentication failed\n",
        )

    with pytest.raises(VaultSyncError) as auth_exc:
        sync_vault_repo(vault_dir, git_runner=_auth_fail)
    assert auth_exc.value.status_code == 502
    assert auth_exc.value.detail == "fatal: Authentication failed"

    def _missing_remote(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        if list(args[3:]) == ["status", "--porcelain"]:
            return _completed(args, stdout="")
        return _completed(
            args,
            returncode=128,
            stderr="fatal: 'origin' does not appear to be a git repository\n",
        )

    with pytest.raises(VaultSyncError) as remote_exc:
        sync_vault_repo(vault_dir, git_runner=_missing_remote)
    assert remote_exc.value.status_code == 502
    assert "does not appear to be a git repository" in remote_exc.value.detail

    def _timeout_runner(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        if list(args[3:]) == ["status", "--porcelain"]:
            return _completed(args, stdout="")
        raise subprocess.TimeoutExpired(cmd=list(args), timeout=timeout)

    with pytest.raises(VaultSyncError) as timeout_exc:
        sync_vault_repo(vault_dir, git_runner=_timeout_runner, timeout=20.0)
    assert timeout_exc.value.status_code == 504
    assert timeout_exc.value.detail == "Git push timed out after 20s"

    def _missing_git(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("git")

    with pytest.raises(VaultSyncError) as missing_exc:
        sync_vault_repo(vault_dir, git_runner=_missing_git)
    assert missing_exc.value.status_code == 502
    assert missing_exc.value.detail == "Git executable not found on PATH"

    def _long_error(
        args: Sequence[str],
        *,
        env: Mapping[str, str],
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        if list(args[3:]) == ["status", "--porcelain"]:
            return _completed(args, stdout="")
        return _completed(args, returncode=1, stderr="fatal: " + ("x" * 300))

    with pytest.raises(VaultSyncError) as long_exc:
        sync_vault_repo(vault_dir, git_runner=_long_error)
    assert long_exc.value.status_code == 502
    assert len(long_exc.value.detail) <= 240
    assert long_exc.value.detail.endswith("...")


def test_scan_vault_books_idempotent_and_skips_corrupt(tmp_path: Path) -> None:
    books_dir = tmp_path / "vault" / "books"
    store = LibraryStore(tmp_path / "data" / "library.db")
    parser = EpubParser()

    # Missing directory does not create vault/books/
    assert scan_vault_books(books_dir, store=store, parser=parser) == VaultScanResult(
        imported=0,
        total=0,
    )
    assert not books_dir.exists()

    _write_sample_epub(books_dir / "The Brothers Karamazov.epub", title="Brothers Karamazov")
    _write_sample_epub(books_dir / ".hidden.epub", title="Hidden Temp")
    (books_dir / "corrupt.epub").write_bytes(b"not-a-valid-epub")
    (books_dir / "notes.json").write_text("{}", encoding="utf-8")

    first = scan_vault_books(books_dir, store=store, parser=parser)
    assert first == VaultScanResult(imported=1, total=1)
    books = store.list_books()
    assert len(books) == 1
    assert books[0].book.vault_stem == "The Brothers Karamazov"
    assert Path(books[0].book.epub_path) == books_dir / "The Brothers Karamazov.epub"

    # Second scan is idempotent
    second = scan_vault_books(books_dir, store=store, parser=parser)
    assert second == VaultScanResult(imported=0, total=1)

    # Adding another EPUB imports only the new one
    _write_sample_epub(books_dir / "Crime and Punishment.epub", title="Crime and Punishment")
    third = scan_vault_books(books_dir, store=store, parser=parser)
    assert third == VaultScanResult(imported=1, total=2)
