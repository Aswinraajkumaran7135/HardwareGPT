"""Capability-aware live WSL2 integration and editable entrypoint tests."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path

from hardwaregpt.cli import main
from hardwaregpt.inspectors.system import collect_hardware_snapshot
from hardwaregpt.models import HardwareSnapshot

_MAC_ADDR_RE = re.compile(r"\b(?:[0-9a-fA-F]{2}:){5}[0-9a-fA-F]{2}\b")


def test_live_wsl2_phase2_snapshot_capability_aware() -> None:
    snapshot = collect_hardware_snapshot()

    assert snapshot.environment.is_wsl is True
    assert snapshot.environment.scope == "wsl_virtual_guest"

    # GPU accuracy: Basic Render Driver must never be treated as a physical GPU.
    for phys in snapshot.gpu.physical_gpus:
        assert "basic render driver" not in phys.name.lower()
        assert phys.is_virtual_or_paravirtual is False

    if Path("/dev/dxg").exists():
        assert snapshot.gpu.dxg_interface_present is True

    if not snapshot.gpu.physical_gpus:
        assert snapshot.gpu.status in ("partial", "unavailable")
        assert snapshot.gpu.unavailable_reason is not None

    # DMI / SMBIOS capability-aware check: WSL2 typically lacks /sys/class/dmi/id.
    if not Path("/sys/class/dmi/id").exists():
        assert snapshot.motherboard.status in ("unavailable", "partial")
        assert snapshot.bios.status in ("unavailable", "partial")
        if snapshot.memory_hardware.status == "unavailable":
            assert snapshot.memory_hardware.slots_total is None
            assert snapshot.memory_hardware.max_capacity_bytes is None
            assert snapshot.memory_hardware.modules == []

    # No MAC addresses or serial/UUID keys leaked into JSON output.
    raw_json = snapshot.model_dump_json()
    assert not _MAC_ADDR_RE.search(raw_json)
    assert '"serial"' not in raw_json.lower()
    assert '"uuid"' not in raw_json.lower()


def test_editable_cli_and_module_run_without_pythonpath() -> None:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)

    python_exe = Path(sys.executable)
    console_script = python_exe.parent / "hardwaregpt"
    assert console_script.exists(), f"Editable console script missing: {console_script}"

    # Run from /tmp to prove no reliance on repo cwd or PYTHONPATH.
    res_bin = subprocess.run(
        [str(console_script), "--section", "gpu"],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res_bin.returncode == 0, res_bin.stderr
    assert "[GPU & Display Inspection]" in res_bin.stdout

    res_mod = subprocess.run(
        [str(python_exe), "-m", "hardwaregpt", "--json"],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert res_mod.returncode == 0, res_mod.stderr
    snapshot = HardwareSnapshot.model_validate_json(res_mod.stdout)
    assert snapshot.environment.is_wsl is True


def test_cli_phase2_sections_smoke(capsys) -> None:
    for section, header in (
        ("gpu", "[GPU & Display Inspection]"),
        ("motherboard", "[Motherboard Inspection]"),
        ("bios", "[BIOS / Firmware Inspection]"),
        ("memory", "[Advanced RAM Hardware Inspection]"),
    ):
        rc = main(["--section", section])
        captured = capsys.readouterr()
        assert rc == 0
        assert header in captured.out
