# HardwareGPT

### AI-Powered Linux Hardware Assistant

HardwareGPT is a security-first hardware inspection and conversational
AI assistant that helps users understand their Linux system through
natural-language questions.

[![Python](https://img.shields.io/badge/Python-3.14-blue)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20UI-red)](https://streamlit.io/)
[![Tests](https://img.shields.io/badge/Tests-282%20Passed-brightgreen)](#testing)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%7C%20WSL2-orange)](#installation)

## Live Demo

**[Launch HardwareGPT](https://hardwaregpt-eufvdksj5vbgytxgen3pid.streamlit.app)**

The hosted demo uses synthetic hardware data and predefined responses.
It does not inspect visitors' devices or perform live LLM inference.

Install the full local application for real hardware inspection and
Ollama-powered AI conversations.

## Problem Statement

Understanding computer hardware on Linux often requires multiple
terminal commands, technical knowledge and manual interpretation.

General-purpose AI assistants may also provide inaccurate hardware
information when they cannot access verified system data.

HardwareGPT addresses these challenges through secure hardware
inspection, structured evidence and natural-language interaction.

## Key Features

- Natural-language hardware questions.
- CPU, RAM, GPU and storage inspection.
- Motherboard and BIOS information when available.
- Local AI inference using Ollama.
- Hybrid deterministic and AI-based question routing.
- Multi-turn conversational memory.
- Evidence-grounded hardware responses.
- Interactive Streamlit hardware dashboard.
- WSL2-aware hardware visibility and limitations.
- Offline hardware inspection.
- Security-first tool execution and privacy filtering.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python 3.14 | Core application |
| Pydantic | Structured data and validation |
| Ollama | Local LLM inference |
| Qwen2.5 3B | Natural-language processing |
| Streamlit | Interactive web interface |
| Linux / WSL2 | Hardware inspection environment |
| pytest | Automated testing |
| Git and GitHub | Version control |
| Streamlit Community Cloud | Public demo hosting |

## System Architecture

```mermaid
flowchart TD
    A[User Question] --> B[CLI or Streamlit UI]
    B --> C[Conversation Manager]
    C --> D[Hybrid Intent Router]
    D --> E[Deterministic Fast Path]
    D --> F[Local Ollama LLM]
    E --> G[Validated Tool Dispatcher]
    F --> G
    G --> H[Allow-listed Hardware Inspectors]
    H --> I[Normalization and Evidence]
    I --> J[Grounded Response Renderer]
    J --> B
```

## How It Works

1. The user submits a hardware-related question.
2. The conversation manager resolves relevant context.
3. The hybrid router selects deterministic or AI processing.
4. Tool requests are validated against an approved registry.
5. Read-only inspectors collect available hardware information.
6. Results are normalized into structured evidence.
7. The application renders a grounded response.
8. Follow-up questions use bounded session memory.

## Security and Privacy

HardwareGPT is designed around a restricted execution model.

- Fixed, allow-listed system commands.
- No arbitrary shell command execution.
- Strict tool input validation.
- Bounded execution time and output size.
- No automatic privilege escalation.
- Sensitive identifier filtering.
- Approved filesystem access.
- Evidence-based response generation.
- Local LLM endpoint restricted to loopback.
- Bounded, session-only conversation memory.

These controls reduce risk but do not constitute a formal
security certification.

## Performance

Hybrid routing avoids unnecessary LLM inference for supported
hardware questions.

In a controlled eight-question comparison:

| Metric | Before Optimization | After Optimization |
|---|---:|---:|
| Median response time | 43.51 seconds | 32.69 milliseconds |

This represents approximately a 99.92% reduction in median latency
for that benchmark workload.

Complex AI questions can still take considerably longer on CPU-only
systems. Results depend on hardware, question type and model state.

See [Benchmark Documentation](docs/benchmarks_phase9.md).

## Installation

### Prerequisites

- Linux or Ubuntu running through WSL2.
- Python 3.14 or newer.
- Git.
- Ollama for AI-powered functionality.

### Clone the Repository

```bash
git clone https://github.com/Aswinraajkumaran7135/HardwareGPT.git
cd HardwareGPT
```

### Create a Virtual Environment

```bash
python3.14 -m venv .venv
source .venv/bin/activate
```

### Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -e ".[dev,ui]"
```

### Install and Configure Ollama

Install Ollama using the official instructions:

https://ollama.com/download

Download the supported model:

```bash
ollama pull qwen2.5:3b
```

Start Ollama if it is not already running:

```bash
OLLAMA_HOST=127.0.0.1:11434 OLLAMA_NO_CLOUD=1 ollama serve
```

Keep the Ollama server running in a separate terminal.

### Launch HardwareGPT

```bash
hardwaregpt --ui
```

Open:

http://localhost:8501

## Command-Line Usage

Inspect the system:

```bash
hardwaregpt
```

Inspect specific hardware:

```bash
hardwaregpt --section cpu
hardwaregpt --section memory
hardwaregpt --section gpu
hardwaregpt --section storage
```

Ask a hardware question:

```bash
hardwaregpt --ask "What processor do I have?" --hybrid
```

Start an interactive conversation:

```bash
hardwaregpt --chat --hybrid
```

View available tools:

```bash
hardwaregpt --list-tools
```

Check the local LLM connection:

```bash
hardwaregpt --llm-status
```

## Example Questions

- What processor do I have?
- How many CPU cores are available?
- How much RAM is installed or visible?
- What graphics hardware is available?
- What is my storage capacity?
- Can I upgrade my RAM?
- What motherboard information is available?
- What is the difference between GB and GiB?

## Testing

Run the automated test suite:

```bash
python -m pytest -q
```

Latest verified local test results:

| Metric | Result |
|---|---:|
| Tests collected | 287 |
| Passed | 282 |
| Skipped | 5 |
| Failed | 0 |
| Execution time | 18.21 seconds |

The default suite includes security, normalization, tool validation,
conversation, routing and UI tests.

Optional live inference tests require a running Ollama server.

## Project Structure

```text
HardwareGPT/
├── src/
│   └── hardwaregpt/
│       ├── security/
│       ├── normalization/
│       ├── llm/
│       ├── ai/
│       ├── conversation/
│       └── ui/
├── tests/
├── docs/
├── demo/
│   ├── app.py
│   └── requirements.txt
├── .streamlit/
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Local Application vs Hosted Demo

| Feature | Local Application | Hosted Demo |
|---|---|---|
| Real hardware inspection | Yes | No |
| Local Ollama inference | Yes | No |
| Hardware dashboard | Yes | Sample data |
| Interactive questions | Yes | Predefined responses |
| Installation required | Yes | No |
| Browser interface | Yes | Yes |

## Limitations

- WSL2 exposes virtualized hardware information rather than complete
  physical host hardware details.
- Motherboard, BIOS and RAM slot information may be unavailable.
- CPU-only LLM inference may introduce noticeable latency.
- Hardware upgrade recommendations require verified compatibility data.
- The hosted demonstration does not perform real hardware inspection
  or live AI inference.

## Documentation

- [Architecture](docs/architecture.md)
- [Security Controls](docs/security.md)
- [Threat Model](docs/threat_model.md)
- [Evidence Model](docs/evidence_model.md)
- [AI Function Calling](docs/function_calling.md)
- [Hybrid Routing](docs/hybrid_routing.md)
- [Conversation Memory](docs/conversation_memory.md)
- [Performance Benchmarks](docs/benchmarks_phase9.md)
- [AI Evaluation](docs/evaluation_phase9.md)
- [Web UI Architecture](docs/ui_architecture.md)
- [User Guide](docs/ui_user_guide.md)
- [Development Progress](docs/progress.md)

## Future Enhancements

- Additional hardware diagnostic capabilities.
- Expanded native Linux hardware validation.
- Improved upgrade compatibility analysis.
- Faster local model inference.
- Extended conversational evaluation.
- Improved dashboard accessibility.

## Licensing

HardwareGPT is licensed under the [MIT License](LICENSE). Third-party dependencies and
language models remain subject to their respective licenses.
Model weights are not included in this repository.

## Author

**Aswinraajkumaran**

GitHub: https://github.com/Aswinraajkumaran7135

---

HardwareGPT — Secure hardware intelligence through conversational AI.

## Application Screenshots

### Local Application

![Welcome Screen](docs/screenshots/welcome.png)

### Hardware Conversation

![AI Conversation](docs/screenshots/ai-chat.png)

### Hardware Dashboard

![Hardware Dashboard](docs/screenshots/dashboard.png)

### Hosted Public Demo

![Public Demo](docs/screenshots/live-demo.png)
