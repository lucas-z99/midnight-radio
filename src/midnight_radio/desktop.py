"""Native Windows desktop wrapper for Midnight Radio using pywebview."""

from __future__ import annotations

import argparse
import ctypes
import logging
import os
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import uvicorn

from midnight_radio.config import AppConfig

logger = logging.getLogger(__name__)

DEFAULT_DESKTOP_HOST = "127.0.0.1"
DEFAULT_DESKTOP_PORT = 18420
ENV_DESKTOP_PORT = "MIDNIGHT_DESKTOP_PORT"
WINDOW_TITLE = "Midnight Radio"
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 860
WINDOW_MIN_SIZE = (820, 560)
WINDOW_BACKGROUND_COLOR = "#0c0e13"
APP_USER_MODEL_ID = "MidnightRadio.Desktop.1"
DEFAULT_STARTUP_TIMEOUT_SECONDS = 30.0
DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 5.0

_DWMWA_USE_IMMERSIVE_DARK_MODE = 20
_DWMWA_USE_IMMERSIVE_DARK_MODE_FALLBACK = 19
_MB_ICONERROR = 0x10
_MB_YESNO = 0x04
_MB_ICONWARNING = 0x30
_MB_DEFBUTTON2 = 0x100
_IDYES = 6


def resolve_project_root(module_file: Path | None = None) -> Path | None:
    """Return the repository root when running from a source checkout."""
    target = (module_file or Path(__file__)).resolve()
    try:
        candidate = target.parents[2]
    except IndexError:
        return None
    if (
        (candidate / "pyproject.toml").is_file()
        or (candidate / "vault").is_dir()
        or (candidate / "data").is_dir()
    ):
        return candidate
    return None


def ensure_working_directory(
    project_root: Path | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Switch to the project root when launched outside it without data/vault overrides."""
    source = os.environ if env is None else env
    has_overrides = "MIDNIGHT_DATA_DIR" in source or "MIDNIGHT_VAULT_DIR" in source
    if not has_overrides and not (Path.cwd() / "pyproject.toml").is_file():
        resolved_root = project_root if project_root is not None else resolve_project_root()
        if resolved_root is not None and resolved_root.is_dir():
            os.chdir(resolved_root)
    return Path.cwd()


def resolve_desktop_port(
    cli_port: int | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> int:
    """Resolve and validate the desktop server TCP port."""
    if cli_port is not None:
        if isinstance(cli_port, bool) or not isinstance(cli_port, int):
            raise ValueError(f"port must be an integer, got {cli_port!r}")
        port = cli_port
    else:
        source = os.environ if env is None else env
        raw = source.get(ENV_DESKTOP_PORT)
        if raw is None:
            port = DEFAULT_DESKTOP_PORT
        else:
            stripped = raw.strip()
            if not stripped:
                raise ValueError(f"{ENV_DESKTOP_PORT} must not be empty when set")
            try:
                port = int(stripped)
            except ValueError as exc:
                raise ValueError(
                    f"{ENV_DESKTOP_PORT} must be an integer, got {raw!r}"
                ) from exc

    if not (0 <= port <= 65535):
        raise ValueError(f"Desktop port must be between 0 and 65535, got {port}")
    return port


def _create_bound_socket(host: str, port: int) -> socket.socket:
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(family=family, type=socket.SOCK_STREAM, proto=socket.IPPROTO_TCP)
    if sys.platform == "win32" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
    else:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    try:
        sock.bind((host, port))
    except OSError:
        sock.close()
        raise
    sock.set_inheritable(True)
    return sock


def bind_desktop_socket(
    host: str = DEFAULT_DESKTOP_HOST,
    preferred_port: int = DEFAULT_DESKTOP_PORT,
) -> tuple[socket.socket, int]:
    """Bind a non-listening TCP socket on preferred_port, falling back to an ephemeral port."""
    try:
        sock = _create_bound_socket(host, preferred_port)
    except OSError:
        if preferred_port == 0:
            raise
        logger.info(
            "Preferred port %s on %s is busy; falling back to an ephemeral port.",
            preferred_port,
            host,
        )
        sock = _create_bound_socket(host, 0)
    return sock, int(sock.getsockname()[1])


def configure_desktop_logging(log_dir: Path) -> Path | None:
    """Route logs to data/desktop.log when running windowless (stdout/stderr missing)."""
    root_logger = logging.getLogger()
    formatter = logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")

    if sys.stdout is None or sys.stderr is None:
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = (log_dir / "desktop.log").resolve()
        already_configured = any(
            isinstance(handler, logging.FileHandler)
            and Path(handler.baseFilename).resolve() == log_path
            for handler in root_logger.handlers
        )
        if not already_configured:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        if root_logger.level == logging.NOTSET or root_logger.level > logging.INFO:
            root_logger.setLevel(logging.INFO)
        return log_path

    if not root_logger.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
        )
    return None


class DesktopServer:
    """Runs the Midnight Radio FastAPI app via uvicorn on a background thread."""

    def __init__(
        self,
        app: Any,
        *,
        host: str = DEFAULT_DESKTOP_HOST,
        preferred_port: int = DEFAULT_DESKTOP_PORT,
    ) -> None:
        self.app = app
        self.host = host
        self.preferred_port = preferred_port
        self.port: int | None = None
        self._sock: socket.socket | None = None
        self._server: uvicorn.Server | None = None
        self._thread: threading.Thread | None = None
        self._startup_error: BaseException | None = None

    @property
    def is_running(self) -> bool:
        """Return True while the background server thread is alive."""
        return self._thread is not None and self._thread.is_alive()

    def start(self, *, startup_timeout: float = DEFAULT_STARTUP_TIMEOUT_SECONDS) -> str:
        """Start uvicorn in a daemon thread and block until the server is accepting requests."""
        if self.is_running and self.port is not None:
            return f"http://{self.host}:{self.port}"

        sock, actual_port = bind_desktop_socket(self.host, self.preferred_port)
        self._sock = sock
        self.port = actual_port
        self._startup_error = None

        uv_config = uvicorn.Config(
            self.app,
            host=self.host,
            port=actual_port,
            log_config=None,
            access_log=False,
        )
        server = uvicorn.Server(uv_config)
        self._server = server

        def _run_server() -> None:
            try:
                server.run(sockets=[sock])
            except BaseException as exc:  # pragma: no cover - captured and re-raised on caller
                self._startup_error = exc
                logger.exception("Desktop backend server crashed")
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

        thread = threading.Thread(
            target=_run_server,
            name="midnight-radio-uvicorn",
            daemon=True,
        )
        self._thread = thread
        thread.start()

        deadline = time.monotonic() + startup_timeout
        while not server.started:
            if self._startup_error is not None:
                err = self._startup_error
                self.stop()
                raise RuntimeError(f"Desktop backend server failed to start: {err}") from err
            if not thread.is_alive():
                self.stop()
                raise RuntimeError("Desktop backend server exited before starting.")
            if time.monotonic() >= deadline:
                self.stop()
                raise TimeoutError(
                    f"Desktop backend server did not start within {startup_timeout:.1f}s."
                )
            time.sleep(0.05)

        return f"http://{self.host}:{actual_port}"

    def stop(self, *, timeout: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS) -> None:
        """Signal uvicorn to exit and wait for the background thread to finish."""
        server = self._server
        thread = self._thread
        sock = self._sock

        if server is not None:
            server.should_exit = True

        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)
            if thread.is_alive() and server is not None:
                logger.warning("Forcing desktop backend server shutdown after timeout.")
                server.force_exit = True
                thread.join(timeout=1.0)

        if sock is not None:
            try:
                sock.close()
            except OSError:
                pass

        self._server = None
        self._thread = None
        self._sock = None


def _set_windows_app_id(app_id: str = APP_USER_MODEL_ID) -> None:
    """Assign a dedicated Windows AppUserModelID for taskbar grouping and icon identity."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        logger.debug("Could not set Windows AppUserModelID", exc_info=True)


def _apply_windows_window_chrome(window: Any, icon_path: Path | None = None) -> None:
    """Apply dark title bar and native icon to the underlying WinForms window."""
    if sys.platform != "win32":
        return
    native = getattr(window, "native", None)
    if native is None:
        return

    try:
        hwnd = int(native.Handle.ToInt64())
        dwmapi = ctypes.windll.dwmapi
        enabled = ctypes.c_int(1)
        for attribute in (_DWMWA_USE_IMMERSIVE_DARK_MODE, _DWMWA_USE_IMMERSIVE_DARK_MODE_FALLBACK):
            hr = dwmapi.DwmSetWindowAttribute(
                ctypes.c_void_p(hwnd),
                ctypes.c_uint(attribute),
                ctypes.byref(enabled),
                ctypes.sizeof(enabled),
            )
            if hr == 0:
                break
    except Exception:
        logger.debug("Could not apply immersive dark title bar", exc_info=True)

    if icon_path is not None and icon_path.is_file():
        try:
            from System.Drawing import Icon  # type: ignore[import-not-found]

            native.Icon = Icon(str(icon_path))
        except Exception:
            logger.debug("Could not set native window icon from %s", icon_path, exc_info=True)


def _confirm_close_active_imports(window: Any, active_count: int) -> bool:
    """Ask the user whether to cancel active PDF conversions when closing the window."""
    if sys.platform != "win32":
        return True
    hwnd_arg: Any = None
    try:
        native = getattr(window, "native", None)
        if native is not None:
            hwnd_arg = ctypes.c_void_p(int(native.Handle.ToInt64()))
    except Exception:
        hwnd_arg = None

    noun = "PDF conversion is" if active_count == 1 else "PDF conversions are"
    message = (
        f"{active_count} {noun} still running in the background.\n\n"
        "Close Midnight Radio and cancel the conversion?"
    )
    try:
        choice = ctypes.windll.user32.MessageBoxW(
            hwnd_arg,
            message,
            WINDOW_TITLE,
            _MB_YESNO | _MB_ICONWARNING | _MB_DEFBUTTON2,
        )
        return int(choice) == _IDYES
    except Exception:
        logger.debug("Could not display active-import close confirmation", exc_info=True)
        return True


def _show_fatal_error(message: str, *, log_path: Path | None = None) -> None:
    """Log a fatal startup error and display a dialog when running windowless."""
    logger.error("%s", message)
    full_message = f"{message}\n\nLog file:\n{log_path}" if log_path is not None else message
    if sys.platform == "win32" and sys.stderr is None:
        try:
            ctypes.windll.user32.MessageBoxW(None, full_message, WINDOW_TITLE, _MB_ICONERROR)
            return
        except Exception:
            pass
    if sys.stderr is not None:
        print(full_message, file=sys.stderr)


def default_icon_path() -> Path:
    """Return the path to the bundled Midnight Radio Windows icon asset."""
    return Path(__file__).resolve().parent / "web" / "midnight-radio.ico"


def resolve_shortcut_target(project_root: Path) -> tuple[Path, str]:
    """Return (executable_path, arguments) preferring the windowless GUI entrypoint."""
    gui_exe = project_root / ".venv" / "Scripts" / "midnight-radio-app.exe"
    if gui_exe.is_file():
        return gui_exe, ""

    pythonw_exe = project_root / ".venv" / "Scripts" / "pythonw.exe"
    if pythonw_exe.is_file():
        return pythonw_exe, "-m midnight_radio.desktop"

    return Path(sys.executable), "-m midnight_radio.desktop"


def install_windows_shortcuts(
    *,
    project_root: Path | None = None,
    desktop: bool = True,
    start_menu: bool = True,
    icon_path: Path | None = None,
) -> list[Path]:
    """Create Midnight Radio Windows .lnk shortcuts on Desktop and/or Start Menu."""
    if sys.platform != "win32":
        raise RuntimeError("Windows shortcuts can only be installed on Windows.")
    if not desktop and not start_menu:
        return []

    resolved_root = project_root or resolve_project_root() or Path.cwd()
    target_path, target_args = resolve_shortcut_target(resolved_root)
    resolved_icon = icon_path if icon_path is not None else default_icon_path()

    env = dict(os.environ)
    env["MR_TARGET"] = str(target_path.resolve())
    env["MR_ARGS"] = target_args
    env["MR_WORKDIR"] = str(resolved_root.resolve())
    env["MR_ICON"] = f"{resolved_icon.resolve()},0" if resolved_icon.is_file() else ""
    env["MR_DESC"] = "Midnight Radio - Local EPUB TTS Book Reader"
    env["MR_CREATE_DESKTOP"] = "1" if desktop else "0"
    env["MR_CREATE_START_MENU"] = "1" if start_menu else "0"

    ps_script = (
        "$ErrorActionPreference = 'Stop'\n"
        "$shell = New-Object -ComObject WScript.Shell\n"
        "$dirs = @()\n"
        "if ($env:MR_CREATE_DESKTOP -eq '1') {\n"
        "  $dirs += [Environment]::GetFolderPath('Desktop')\n"
        "}\n"
        "if ($env:MR_CREATE_START_MENU -eq '1') {\n"
        "  $dirs += [Environment]::GetFolderPath('Programs')\n"
        "}\n"
        "foreach ($dir in $dirs) {\n"
        "  if (-not (Test-Path -LiteralPath $dir)) {\n"
        "    New-Item -ItemType Directory -Path $dir -Force | Out-Null\n"
        "  }\n"
        "  $lnkPath = Join-Path $dir 'Midnight Radio.lnk'\n"
        "  $sc = $shell.CreateShortcut($lnkPath)\n"
        "  $sc.TargetPath = $env:MR_TARGET\n"
        "  $sc.Arguments = $env:MR_ARGS\n"
        "  $sc.WorkingDirectory = $env:MR_WORKDIR\n"
        "  $sc.Description = $env:MR_DESC\n"
        "  if ($env:MR_ICON) { $sc.IconLocation = $env:MR_ICON }\n"
        "  $sc.Save()\n"
        "  Write-Output $lnkPath\n"
        "}\n"
    )

    result = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", ps_script],
        shell=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        check=False,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout or "").strip() or f"exit code {result.returncode}"
        raise RuntimeError(f"Failed to install Windows shortcuts: {detail}")

    return [Path(line.strip()) for line in result.stdout.splitlines() if line.strip()]


def launch_desktop(
    *,
    port: int | None = None,
    debug: bool = False,
    config: AppConfig | None = None,
    app_factory: Callable[[AppConfig], Any] | None = None,
    webview_module: Any | None = None,
    on_started: Callable[[Any], None] | None = None,
    confirm_close_active_imports: Callable[[int], bool] | None = None,
) -> int:
    """Start the local FastAPI backend and open Midnight Radio in a desktop window."""
    project_root = resolve_project_root()
    ensure_working_directory(project_root)

    resolved_config = config or AppConfig.from_env()
    resolved_config.ensure_dirs()
    configure_desktop_logging(resolved_config.data_dir)
    resolved_port = resolve_desktop_port(port)

    storage_dir = (resolved_config.data_dir / "webview").resolve()
    storage_dir.mkdir(parents=True, exist_ok=True)

    if webview_module is None:
        import webview as webview_module  # type: ignore[no-redef]

    webview_module.settings["ALLOW_DOWNLOADS"] = True
    webview_module.settings["OPEN_EXTERNAL_LINKS_IN_BROWSER"] = True

    if app_factory is not None:
        app = app_factory(resolved_config)
    else:
        from midnight_radio.main import create_app

        app = create_app(resolved_config)

    server = DesktopServer(
        app,
        host=DEFAULT_DESKTOP_HOST,
        preferred_port=resolved_port,
    )
    url = server.start()

    try:
        _set_windows_app_id()
        icon_file = default_icon_path()
        window = webview_module.create_window(
            WINDOW_TITLE,
            url=url,
            width=WINDOW_WIDTH,
            height=WINDOW_HEIGHT,
            min_size=WINDOW_MIN_SIZE,
            resizable=True,
            background_color=WINDOW_BACKGROUND_COLOR,
            text_select=True,
        )
        if (
            window is not None
            and hasattr(window, "events")
            and hasattr(window.events, "before_show")
        ):
            def _on_before_show(*_args: Any) -> None:
                _apply_windows_window_chrome(window, icon_file)

            window.events.before_show += _on_before_show

        if (
            window is not None
            and hasattr(window, "events")
            and hasattr(window.events, "closing")
        ):
            def _on_closing(*_args: Any) -> bool:
                app_state = getattr(app, "state", None)
                pdf_svc = getattr(app_state, "pdf_import_service", None)
                active = pdf_svc.active_job_count() if pdf_svc is not None else 0
                if active <= 0:
                    return True
                if confirm_close_active_imports is not None:
                    return bool(confirm_close_active_imports(active))
                return _confirm_close_active_imports(window, active)

            window.events.closing += _on_closing

        start_kwargs: dict[str, Any] = {
            "gui": "edgechromium" if sys.platform == "win32" else None,
            "debug": debug,
            "private_mode": False,
            "storage_path": str(storage_dir),
        }
        if icon_file.is_file():
            start_kwargs["icon"] = str(icon_file)
        if on_started is not None:
            start_kwargs["func"] = on_started
            start_kwargs["args"] = (window,)

        webview_module.start(**start_kwargs)
    finally:
        server.stop()

    return 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Midnight Radio desktop launcher."""
    parser = argparse.ArgumentParser(
        prog="midnight-radio",
        description="Launch Midnight Radio in a standalone desktop window.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Preferred local TCP port (default: {DEFAULT_DESKTOP_PORT}).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable WebView developer tools.",
    )
    parser.add_argument(
        "--install-shortcuts",
        action="store_true",
        help="Create Windows Desktop and Start Menu shortcuts and exit.",
    )
    parser.add_argument(
        "--no-desktop-shortcut",
        action="store_true",
        help="Skip creating the Desktop shortcut when using --install-shortcuts.",
    )
    parser.add_argument(
        "--no-start-menu-shortcut",
        action="store_true",
        help="Skip creating the Start Menu shortcut when using --install-shortcuts.",
    )
    return parser.parse_args(list(argv) if argv is not None else None)


def main(argv: Sequence[str] | None = None) -> int:
    """Entrypoint for midnight-radio / midnight-radio-app."""
    args = parse_args(argv)
    if args.install_shortcuts:
        created = install_windows_shortcuts(
            desktop=not args.no_desktop_shortcut,
            start_menu=not args.no_start_menu_shortcut,
        )
        for path in created:
            print(f"Created shortcut: {path}")
        return 0

    log_path: Path | None = None
    try:
        project_root = resolve_project_root()
        ensure_working_directory(project_root)
        cfg = AppConfig.from_env()
        cfg.ensure_dirs()
        log_path = configure_desktop_logging(cfg.data_dir)
        return launch_desktop(port=args.port, debug=args.debug, config=cfg)
    except Exception as exc:
        _show_fatal_error(f"Midnight Radio failed to start: {exc}", log_path=log_path)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
