# HardwareGPT Web UI User Guide (Phase 8)

## 1. Launching the Local Interface

From the project workspace (or any directory such as `/tmp`):

```bash
/home/dell/HardwareGPT/.venv/bin/hardwaregpt --ui
# or directly via the dedicated entrypoint:
/home/dell/HardwareGPT/.venv/bin/hardwaregpt-ui
```

To use a custom loopback port (1024–65535):

```bash
/home/dell/HardwareGPT/.venv/bin/hardwaregpt-ui --port 8502
```

Open in your Windows or Linux browser:
- `http://localhost:8501` (or `http://127.0.0.1:8501`)

If optional UI dependencies were not installed in an environment:

```bash
pip install -e '.[ui]'
```

## 2. Pages & Navigation

1. **AI Assistant:** Welcome screen with microchip logo & 6 untruncated suggested cards -> transitions immediately on first submission into Conversation Mode with right-aligned user bubbles, left-aligned structured answers (`SpecCardItem` cards, tables, bullets, plain-English explanations, expandable evidence & technical details, contextual follow-ups), `New Chat` / `Reset Memory` controls, and `< 200 ms` deterministic hardware replies (even when Ollama is offline).
2. **System Overview:** Full read-only snapshot (`Inspect Full System`) covering environment scope, CPU, guest memory, storage summary, GPU scope note, and motherboard/BIOS availability.
3. **Processor:** CPU model, vendor, architecture, logical CPUs, cores/threads, cache hierarchy, virtualization vendor.
4. **Memory:** Two strictly separated sections: Kernel/Guest RAM & swap allocation vs. Physical DIMM slot/capacity availability (`Unavailable` when SMBIOS tables are inaccessible).
5. **Storage:** Block devices (distinguishing virtual disks) and mounted filesystems (classifying `wsl_virtual_root`, `windows_host_drive`, etc., with private `/mnt/...` paths omitted from model context and evidence facts).
6. **Graphics:** Displays physical GPU verification status (`No physical GPU independently verified` / `Unknown / Unavailable` when unverified — never misleadingly labeled `0 physical GPUs`) plus paravirtualized `/dev/dxg` status.
7. **Motherboard:** Board manufacturer, model, version, and vendor info (serial numbers and UUIDs stripped).
8. **BIOS and Firmware:** Firmware vendor, version, release date, or explicit unavailable explanation in WSL2.
9. **Security and Diagnostics:** Displays loopback bind status, least-privilege controls, cache memory meters (`KiB / 128 KiB`), manual Ollama check button, cache/session reset button, and the 9 approved tools from `TOOL_REGISTRY`.
10. **About HardwareGPT:** Phase 1–8 architecture summary and WSL2 hardware visibility principles.

## 3. Offline Operation

- If the local Ollama server (`http://127.0.0.1:11434`) is stopped or unreachable, **AI Assistant** displays an `[OFFLINE]` banner cleanly without crashing.
- All hardware dashboard tabs (**System Overview** through **Security and Diagnostics**) operate **100% offline** using deterministic Linux utilities via `ToolDispatcher`.

## 4. Theme Support & Accessibility

- Default `.streamlit/config.toml` configures a restrained charcoal dark theme with `#3B82F6` blue accents.
- Light theme can be switched dynamically in Streamlit's top-right Settings menu (`Settings -> Theme -> Light`).
- All availability states (`[ONLINE]`, `[OFFLINE]`, `[AVAILABLE]`, `[PARTIAL]`, `[UNAVAILABLE]`, `[NOT INSPECTED]`, `[STALE]`, `[HISTORICAL]`, `[FAILED]`) combine explicit text labels with status styling so color is never the sole indicator.
