#!/usr/bin/env python3
"""Robust launcher for a PyInstaller-bundled Streamlit app on Windows.

Place this file in the same folder as nanojeta_app.py and build it with
PyInstaller. It starts the bundled Streamlit app on a free local port and opens
it in the default browser.
"""

from __future__ import annotations

import os
import socket
import sys
import threading
import time
import webbrowser
from pathlib import Path


APP_FILENAME = "nanojeta_app.py"
DEFAULT_PORT = 8501


def base_dir() -> Path:
    """Return the folder containing bundled files or source files."""
    if hasattr(sys, "_MEIPASS"):
        # PyInstaller onefile temporary extraction folder.
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]

    # Normal Python execution or PyInstaller onedir mode.
    return Path(__file__).resolve().parent


def resource_path(relative_path: str) -> Path:
    """Return a path that works before and after PyInstaller packaging."""
    return base_dir() / relative_path


def find_free_port(start_port: int = DEFAULT_PORT) -> int:
    """Find a free localhost TCP port."""
    for port in range(start_port, start_port + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("No free local port found between 8501 and 8600.")


def open_browser_after_delay(port: int, delay_seconds: float = 1.5) -> None:
    """Open the app in the browser shortly after the server starts."""
    time.sleep(delay_seconds)
    webbrowser.open_new(f"http://127.0.0.1:{port}")


def main() -> int:
    app_path = resource_path(APP_FILENAME)
    if not app_path.exists():
        print(f"ERROR: Could not find bundled Streamlit app: {app_path}", file=sys.stderr)
        return 1

    port = find_free_port(DEFAULT_PORT)

    # Make Streamlit behave as a normal packaged app, not as a dev checkout.
    # This avoids: "server.port does not work when global.developmentMode is true".
    os.environ["STREAMLIT_GLOBAL_DEVELOPMENTMODE"] = "false"
    os.environ["STREAMLIT_SERVER_HEADLESS"] = "true"
    os.environ["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"

    # Keep Streamlit's working directory next to the bundled app file.
    os.chdir(str(base_dir()))

    from streamlit.web import cli as stcli

    sys.argv = [
        "streamlit",
        "run",
        str(app_path),
        "--global.developmentMode",
        "false",
        "--server.port",
        str(port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
        "--server.fileWatcherType",
        "none",
        "--browser.serverAddress",
        "localhost",
        "--browser.serverPort",
        str(port),
        "--browser.gatherUsageStats",
        "false",
    ]

    threading.Thread(target=open_browser_after_delay, args=(port,), daemon=True).start()
    stcli.main()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
