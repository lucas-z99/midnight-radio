"""Offline unit tests for the Midnight Radio desktop launcher."""

from __future__ import annotations

import logging
import os
import socket
import struct
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import numpy as np
import pytest

from midnight_radio import desktop
from midnight_radio.config import AppConfig
from midnight_radio.main import create_app
from midnight_radio.tts import (
    CURATED_ENGLISH_VOICES,
    InvalidVoiceError,
    ModelStatus,
    VoiceInfo,
    pcm_to_wav_bytes,
)


class _FakeTTSEngine:
    """Offline in-memory TTSEngine stub for desktop server tests."""

    def model_status(self) -> ModelStatus:
        return "ready"

    def download_models(self, *, force: bool = False) -> tuple[str, str]:
        return ("fake.onnx", "fake.bin")

    def list_voices(self) -> list[VoiceInfo]:
        return list(CURATED_ENGLISH_VOICES[:2])

    def synthesize(self, text: str, voice: str, speed: float) -> tuple[bytes, int]:
        if voice not in {v.id for v in self.list_voices()}:
            raise InvalidVoiceError(f"Unknown voice {voice!r}")
        pcm = np.zeros(120, dtype=np.float32)
        return pcm_to_wav_bytes(pcm, 24_000), 24_000


def test_bind_desktop_socket_uses_preferred_and_falls_back() -> None:
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    probe.bind((desktop.DEFAULT_DESKTOP_HOST, 0))
    free_port = probe.getsockname()[1]
    probe.close()

    preferred_sock, bound_port = desktop.bind_desktop_socket(
        desktop.DEFAULT_DESKTOP_HOST,
        free_port,
    )
    try:
        assert bound_port == free_port
    finally:
        preferred_sock.close()

    occupier = socket.socket(socket.AF_INET, socket.SOCK_STREAM, socket.IPPROTO_TCP)
    if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        occupier.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    occupier.bind((desktop.DEFAULT_DESKTOP_HOST, 0))
    occupier.listen(1)
    occupied_port = occupier.getsockname()[1]

    try:
        fallback_sock, fallback_port = desktop.bind_desktop_socket(
            desktop.DEFAULT_DESKTOP_HOST,
            occupied_port,
        )
        try:
            assert fallback_port > 0
            assert fallback_port != occupied_port
        finally:
            fallback_sock.close()
    finally:
        occupier.close()


def test_desktop_server_starts_serves_health_and_stops_cleanly(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    app = create_app(cfg, engine=_FakeTTSEngine())
    server = desktop.DesktopServer(app, preferred_port=0)

    url = server.start(startup_timeout=10.0)
    try:
        assert server.is_running
        assert server.port is not None and server.port > 0
        response = httpx.get(f"{url}/api/health", timeout=5.0)
        assert response.status_code == 200
        payload = response.json()
        assert payload["status"] == "ready"
    finally:
        server.stop(timeout=5.0)

    assert not server.is_running


def test_resolve_desktop_port_precedence_and_validation() -> None:
    assert desktop.resolve_desktop_port(env={}) == desktop.DEFAULT_DESKTOP_PORT
    assert desktop.resolve_desktop_port(env={desktop.ENV_DESKTOP_PORT: "19123"}) == 19123
    assert (
        desktop.resolve_desktop_port(
            cli_port=20222,
            env={desktop.ENV_DESKTOP_PORT: "19123"},
        )
        == 20222
    )
    assert desktop.resolve_desktop_port(cli_port=0, env={}) == 0

    for bad_env in ("", "abc", "-1", "65536"):
        with pytest.raises(ValueError):
            desktop.resolve_desktop_port(env={desktop.ENV_DESKTOP_PORT: bad_env})

    for bad_cli in (-1, 65536, True):
        with pytest.raises(ValueError):
            desktop.resolve_desktop_port(cli_port=bad_cli)  # type: ignore[arg-type]


def test_ensure_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    project_root = tmp_path / "repo"
    project_root.mkdir()
    (project_root / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")

    outside = tmp_path / "outside"
    outside.mkdir()

    monkeypatch.chdir(outside)
    result_without_overrides = desktop.ensure_working_directory(project_root, env={})
    assert result_without_overrides.resolve() == project_root.resolve()
    assert Path.cwd().resolve() == project_root.resolve()

    monkeypatch.chdir(outside)
    result_with_data_override = desktop.ensure_working_directory(
        project_root,
        env={"MIDNIGHT_DATA_DIR": str(tmp_path / "custom-data")},
    )
    assert result_with_data_override.resolve() == outside.resolve()

    monkeypatch.chdir(outside)
    result_with_vault_override = desktop.ensure_working_directory(
        project_root,
        env={"MIDNIGHT_VAULT_DIR": str(tmp_path / "custom-vault")},
    )
    assert result_with_vault_override.resolve() == outside.resolve()


def test_configure_desktop_logging_windowless(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root_logger = logging.getLogger()
    before_handlers = list(root_logger.handlers)
    before_level = root_logger.level
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)

    log_dir = tmp_path / "data"
    added_handlers: list[logging.Handler] = []
    try:
        log_path = desktop.configure_desktop_logging(log_dir)
        assert log_path == (log_dir / "desktop.log").resolve()
        # Calling a second time must not attach duplicate handlers.
        assert desktop.configure_desktop_logging(log_dir) == log_path

        added_handlers = [h for h in root_logger.handlers if h not in before_handlers]
        assert len(added_handlers) == 1

        logging.getLogger("midnight_radio.test").info("windowless log check")
        for handler in added_handlers:
            handler.flush()
        assert "windowless log check" in log_path.read_text(encoding="utf-8")
    finally:
        for handler in added_handlers:
            root_logger.removeHandler(handler)
            handler.close()
        root_logger.setLevel(before_level)


class _FakeEvent:
    def __init__(self) -> None:
        self.handlers: list[Any] = []

    def __iadd__(self, handler: Any) -> _FakeEvent:
        self.handlers.append(handler)
        return self


class _FakeWebview:
    def __init__(self, *, raise_on_start: Exception | None = None) -> None:
        self.settings: dict[str, Any] = {
            "ALLOW_DOWNLOADS": False,
            "OPEN_EXTERNAL_LINKS_IN_BROWSER": False,
        }
        self.created_windows: list[dict[str, Any]] = []
        self.start_calls: list[dict[str, Any]] = []
        self.raise_on_start = raise_on_start

    def create_window(self, title: str, **kwargs: Any) -> SimpleNamespace:
        win = SimpleNamespace(
            title=title,
            kwargs=kwargs,
            events=SimpleNamespace(
                before_show=_FakeEvent(),
                closing=_FakeEvent(),
            ),
        )
        self.created_windows.append({"title": title, **kwargs, "window": win})
        return win

    def start(self, **kwargs: Any) -> None:
        self.start_calls.append(kwargs)
        if self.raise_on_start is not None:
            raise self.raise_on_start


def test_launch_desktop_wires_webview_and_stops_server_on_error(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    fake_webview = _FakeWebview(raise_on_start=RuntimeError("boom"))
    captured_server: dict[str, Any] = {}
    original_desktop_server = desktop.DesktopServer

    class _TrackingServer(original_desktop_server):
        def __init__(self, app: Any, **kwargs: Any) -> None:
            super().__init__(app, **kwargs)
            captured_server["instance"] = self
            captured_server["was_running_during_start"] = False

        def start(self, *, startup_timeout: float = 30.0) -> str:
            url = super().start(startup_timeout=startup_timeout)
            captured_server["was_running_during_start"] = self.is_running
            return url

    def _app_factory(config: AppConfig) -> Any:
        return create_app(config, engine=_FakeTTSEngine())

    original_cls = desktop.DesktopServer
    desktop.DesktopServer = _TrackingServer  # type: ignore[misc]
    try:
        with pytest.raises(RuntimeError, match="boom"):
            desktop.launch_desktop(
                port=0,
                config=cfg,
                app_factory=_app_factory,
                webview_module=fake_webview,
            )
    finally:
        desktop.DesktopServer = original_cls  # type: ignore[misc]

    assert captured_server["was_running_during_start"] is True
    assert not captured_server["instance"].is_running

    assert fake_webview.settings["ALLOW_DOWNLOADS"] is True
    assert fake_webview.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] is True

    assert len(fake_webview.created_windows) == 1
    win_call = fake_webview.created_windows[0]
    assert win_call["title"] == desktop.WINDOW_TITLE
    assert win_call["text_select"] is True
    assert win_call["background_color"] == "#0c0e13"
    assert win_call["url"].startswith("http://127.0.0.1:")

    assert len(fake_webview.start_calls) == 1
    start_call = fake_webview.start_calls[0]
    assert start_call["private_mode"] is False
    assert Path(start_call["storage_path"]).name == "webview"
    assert Path(start_call["storage_path"]).is_dir()
    if sys.platform == "win32":
        assert start_call["gui"] == "edgechromium"


def test_resolve_shortcut_target_prefers_gui_exe(tmp_path: Path) -> None:
    scripts_dir = tmp_path / ".venv" / "Scripts"
    scripts_dir.mkdir(parents=True)

    fallback_exe, fallback_args = desktop.resolve_shortcut_target(tmp_path)
    assert fallback_exe == Path(sys.executable)
    assert fallback_args == "-m midnight_radio.desktop"

    pythonw = scripts_dir / "pythonw.exe"
    pythonw.write_bytes(b"")
    exe_path, args = desktop.resolve_shortcut_target(tmp_path)
    assert exe_path == pythonw
    assert args == "-m midnight_radio.desktop"

    gui_exe = scripts_dir / "midnight-radio-app.exe"
    gui_exe.write_bytes(b"")
    exe_path, args = desktop.resolve_shortcut_target(tmp_path)
    assert exe_path == gui_exe
    assert args == ""


def test_midnight_radio_ico_is_valid() -> None:
    ico_path = desktop.default_icon_path()
    assert ico_path.is_file()
    raw = ico_path.read_bytes()
    assert len(raw) >= 6
    reserved, ico_type, count = struct.unpack_from("<HHH", raw, 0)
    assert (reserved, ico_type) == (0, 1)
    assert count == 5

    found_sizes: list[int] = []
    for index in range(count):
        width, height, _, _, _, bpp, size_bytes, offset = struct.unpack_from(
            "<BBBBHHII",
            raw,
            6 + index * 16,
        )
        assert bpp == 32
        frame = raw[offset : offset + size_bytes]
        assert frame.startswith(b"\x89PNG\r\n\x1a\n")
        png_width, png_height = struct.unpack_from(">II", frame, 16)
        expected_dim = 256 if width == 0 else width
        assert png_width == expected_dim
        assert png_height == (256 if height == 0 else height)
        found_sizes.append(png_width)

    assert found_sizes == [16, 32, 48, 64, 256]
    assert os.fspath(ico_path).endswith("midnight-radio.ico")


def test_desktop_closing_confirms_only_when_pdf_imports_active(tmp_path: Path) -> None:
    cfg = AppConfig(data_dir=tmp_path / "data", vault_dir=tmp_path / "vault")
    active_counts = [0]
    prompts: list[int] = []
    confirm_result = [False]
    closing_results: list[list[Any]] = []

    class _ClosingFakeWebview(_FakeWebview):
        def start(self, **kwargs: Any) -> None:
            self.start_calls.append(kwargs)
            closing_event = self.created_windows[0]["window"].events.closing
            # 1. Idle (0 active): closes immediately without prompting.
            active_counts[0] = 0
            closing_results.append([h() for h in closing_event.handlers])
            # 2. Active import & user declines -> handler returns False (blocks close).
            active_counts[0] = 2
            confirm_result[0] = False
            closing_results.append([h() for h in closing_event.handlers])
            # 3. Active import & user confirms -> handler returns True (allows close).
            confirm_result[0] = True
            closing_results.append([h() for h in closing_event.handlers])

    def _app_factory(config: AppConfig) -> Any:
        created = create_app(config, engine=_FakeTTSEngine())
        created.state.pdf_import_service.active_job_count = lambda: active_counts[0]  # type: ignore[method-assign]
        return created

    def _confirm(count: int) -> bool:
        prompts.append(count)
        return confirm_result[0]

    desktop.launch_desktop(
        port=0,
        config=cfg,
        app_factory=_app_factory,
        webview_module=_ClosingFakeWebview(),
        confirm_close_active_imports=_confirm,
    )

    assert prompts == [2, 2]
    assert closing_results == [[True], [False], [True]]
