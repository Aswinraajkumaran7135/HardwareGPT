"""Safe loopback-only Streamlit launcher for HardwareGPT Phase 8."""

from __future__ import annotations

import argparse
import importlib.util
import os
import socket
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from hardwaregpt.security.privilege import PrivilegePolicy, PrivilegeViolationError
from hardwaregpt.ui.config import UIConfig


def resolve_app_script_path() -> Path:
    """Resolve packaged ui/app.py cleanly regardless of current working directory."""
    app_path = Path(__file__).resolve().parent / "app.py"
    if not app_path.is_file():
        raise FileNotFoundError(f"HardwareGPT UI entrypoint not found: {app_path}")
    return app_path


def is_streamlit_installed() -> bool:
    """Check whether Streamlit is installed without importing heavyweight UI modules."""
    return importlib.util.find_spec("streamlit") is not None


def check_loopback_port_available(host: str, port: int) -> bool:
    """Return True if nothing is currently listening on host:port."""
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.3)
        if sock.connect_ex((host, port)) == 0:
            return False
    return True


def build_clean_streamlit_env(
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Strip STREAMLIT_* overrides so untrusted/accidental env vars cannot alter bind or XSRF."""
    source = os.environ if base_env is None else base_env
    cleaned = {
        k: v
        for k, v in source.items()
        if not k.upper().startswith("STREAMLIT_")
    }
    return cleaned


def build_streamlit_launch_command(
    app_path: Path,
    *,
    config: UIConfig,
    python_executable: str | None = None,
    theme_base: str | None = None,
) -> list[str]:
    """Construct fixed shell=False invocation enforcing strict 127.0.0.1 loopback binding."""
    exe = python_executable or sys.executable
    cmd = [
        exe,
        "-m",
        "streamlit",
        "run",
        str(app_path),
        "--server.address",
        config.bind_address,
        "--server.port",
        str(config.port),
        "--server.headless",
        "true",
        "--server.enableCORS",
        "true",
        "--server.enableXsrfProtection",
        "true",
        "--browser.gatherUsageStats",
        "false",
        "--theme.dark.primaryColor",
        "#3B82F6",
        "--theme.dark.backgroundColor",
        "#0E1117",
        "--theme.dark.secondaryBackgroundColor",
        "#161B22",
        "--theme.dark.textColor",
        "#E6EDF3",
        "--theme.light.primaryColor",
        "#2563EB",
        "--theme.light.backgroundColor",
        "#FFFFFF",
        "--theme.light.secondaryBackgroundColor",
        "#F6F8FA",
        "--theme.light.textColor",
        "#1F2328",
    ]
    if theme_base in ("dark", "light"):
        cmd.extend(["--theme.base", theme_base])
    return cmd


def launch_ui(
    *,
    port: int | None = None,
    check_port: bool = True,
    theme: str | None = None,
) -> int:
    """Launch HardwareGPT Streamlit UI strictly on 127.0.0.1 using sys.executable."""
    policy = PrivilegePolicy()
    try:
        policy.ensure_unprivileged_process()
    except PrivilegeViolationError as exc:
        print(f"Security policy violation: {exc}", file=sys.stderr)
        return 1

    if not is_streamlit_installed():
        print(
            "Streamlit UI dependency is not installed. Install optional UI dependencies with:\n"
            "  pip install -e '.[ui]'",
            file=sys.stderr,
        )
        return 1

    try:
        cfg = UIConfig(port=port) if port is not None else UIConfig()
    except ValueError as exc:
        print(f"Invalid UI configuration: {exc}", file=sys.stderr)
        return 2

    if check_port and not check_loopback_port_available(cfg.bind_address, cfg.port):
        print(
            f"Port {cfg.port} on {cfg.bind_address} is already in use. "
            "Stop the existing service or select a free local port (--port).",
            file=sys.stderr,
        )
        return 1

    app_path = resolve_app_script_path()
    theme_base = theme if theme in ("dark", "light") else None
    cmd = build_streamlit_launch_command(app_path, config=cfg, theme_base=theme_base)
    env = build_clean_streamlit_env()

    print(
        f"Starting HardwareGPT Web UI at http://{cfg.bind_address}:{cfg.port} "
        f"(or http://localhost:{cfg.port} in Windows host browser)..."
    )
    try:
        completed = subprocess.run(cmd, env=env, shell=False, check=False)
        return int(completed.returncode)
    except KeyboardInterrupt:
        print("\nHardwareGPT Web UI stopped cleanly.")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Standalone console script entrypoint for `hardwaregpt-ui`."""
    parser = argparse.ArgumentParser(
        prog="hardwaregpt-ui",
        description="Launch HardwareGPT local Streamlit UI strictly on 127.0.0.1.",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help="Loopback port number between 1024 and 65535 (default: 8501).",
    )
    parser.add_argument(
        "--theme",
        choices=("auto", "dark", "light"),
        default="auto",
        help="Theme mode: 'auto' keeps Light/Dark switcher enabled in Settings; 'dark'/'light' pins a default.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    return launch_ui(port=args.port, theme=args.theme)


if __name__ == "__main__":
    sys.exit(main())
