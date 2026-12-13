# Ollama User-Local Installation & Operations Guide (Phase 5)

## 1. Storage & Environment Assessment (WSL2 Ubuntu)

Before installing Ollama, host storage and WSL2 virtual disk capacity must be checked separately:
- **WSL2 Virtual Disk (`/`):** Hosted inside `ext4.vhdx` on Windows `C:\`. While WSL reports `1007G` virtual size, Windows `C:\` had only `~4.13 GiB` free before installation.
- **Windows Host `D:\` (`/mnt/d`):** `~160 GiB` free.
- **Hardware Acceleration:** CPU-only inference (`Intel Core i7-10810U`, `x86_64`, `avx2` + `fma` supported). No physical GPU acceleration (`nvidia-smi`) is verified inside WSL2.

To avoid exhausting `C:\`, Ollama binaries/libraries (`2.53 GiB` uncompressed) are installed user-locally in `/home/dell/.local/ollama`, and model weights are stored outside the WSL2 `C:\` VHDX via `OLLAMA_MODELS=/mnt/d/.ollama_models` (and outside `/home/dell/HardwareGPT`).

## 2. Verified User-Local Installation (No `sudo`, No `install.sh`, No Systemd)

1. **Download Official Linux AMD64 Archive & Checksum (`v0.40.22`):**
   - Source: `https://github.com/ollama/ollama/releases/download/v0.40.22/ollama-linux-amd64.tar.zst` (`1,681,162,041` bytes)
   - Verified SHA-256 against official `sha256sum.txt`:
     `6145ff43ff5238ad5ff4ddec271f45ab87e6f068dd6be8c288b95417e78c4bc2`
2. **Inspect Archive Before Extraction:**
   - Verified `80` members (`bin/` and `lib/`), `2,714,621,778` bytes (`2.528 GiB`) uncompressed, zero unsafe paths or escaping symlinks.
3. **Extract Without `sudo` or Additional System Packages:**
   - Extracted via Python 3.14 standard library (`compression.zstd` + `tarfile`) into `/home/dell/.local/ollama` (no `/usr` or `/usr/local` modification, no `apt install`).
4. **Remove Staged Tarball:**
   - Deleted `/mnt/d/.ollama_stage/ollama-linux-amd64.tar.zst` after extraction.

## 3. Manual Startup & Security Configuration

Start the local Ollama server manually on demand (never bound to `0.0.0.0`, no systemd autostart):

```bash
export OLLAMA_HOST="127.0.0.1:11434"
export OLLAMA_NO_CLOUD="1"
export OLLAMA_MODELS="/mnt/d/.ollama_models"
/home/dell/.local/ollama/bin/ollama serve
```

- `OLLAMA_HOST=127.0.0.1:11434`: Binds strictly to literal loopback IPv4.
- `OLLAMA_NO_CLOUD=1`: Disables Ollama cloud features (remote inference / web search).
- **Important Security Caveat:** Localhost binding (`127.0.0.1`) prevents remote network access, **not** local multi-process access; it provides no authentication or isolation from other local processes running under the same user/host.

## 4. Removal Procedure

To completely remove Ollama binaries and downloaded model weights:

```bash
# 1. Stop any running ollama serve process
pkill -f "/home/dell/.local/ollama/bin/ollama serve" || true

# 2. Remove user-local binaries/libraries and model storage
rm -rf /home/dell/.local/ollama
rm -rf /mnt/d/.ollama_models
```
