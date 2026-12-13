"""CLI and end-to-end smoke tests for HardwareGPT."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from hardwaregpt.cli import main
from hardwaregpt.models import HardwareSnapshot


def test_cli_text_mode_smoke(capsys) -> None:
    exit_code = main(["--section", "all"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "HardwareGPT - Phase 1 Linux Hardware Inspection" in captured.out
    assert "[Environment & Virtualization Boundary]" in captured.out
    assert "[CPU Inspection]" in captured.out
    assert "[Memory & Swap Inspection]" in captured.out
    assert "[Storage Inspection]" in captured.out
    assert "[Phase 1 Limitations]" in captured.out
    assert "WSL2" in captured.out


def test_cli_json_mode_smoke(capsys) -> None:
    exit_code = main(["--json"])
    captured = capsys.readouterr()

    assert exit_code == 0
    snapshot = HardwareSnapshot.model_validate_json(captured.out)
    assert snapshot.environment.is_wsl is True
    assert snapshot.cpu.logical_cpus > 0
    assert snapshot.memory.total_bytes > 0
    assert len(snapshot.storage.block_devices) > 0


def test_cli_section_filter_smoke(capsys) -> None:
    exit_code = main(["--section", "memory"])
    captured = capsys.readouterr()

    assert exit_code == 0
    assert "[Memory & Swap Inspection]" in captured.out
    assert "[CPU Inspection]" not in captured.out


def test_module_entrypoint_subprocess_smoke() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["PYTHONPATH"] = str(repo_root / "src")

    completed = subprocess.run(
        [sys.executable, "-m", "hardwaregpt", "--json"],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    snapshot = HardwareSnapshot.model_validate_json(completed.stdout)
    assert snapshot.environment.scope == "wsl_virtual_guest"
