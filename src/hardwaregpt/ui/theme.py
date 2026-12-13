"""Restrictive safe-text rendering, HTML neutralization, and minimal static UI theme."""

from __future__ import annotations

import importlib.metadata
import re
from html.parser import HTMLParser

from hardwaregpt.normalization.normalizer import sanitize_hardware_string, sanitize_multiline_hardware_string

# Minimal static CSS (zero external fonts, CDNs, JS, or interpolated untrusted content).
STATIC_UI_CSS: str = """
<style>
.block-container {
    padding-top: 1.35rem !important;
    padding-bottom: 2rem !important;
    max-width: 1120px;
}
.stAppDeployButton, [data-testid="stAppDeployButton"] {
    display: none !important;
}
.hwgpt-badge {
    display: inline-block;
    padding: 0.15rem 0.55rem;
    border-radius: 0.35rem;
    font-size: 0.78rem;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.35);
    margin-right: 0.35rem;
}
.hwgpt-badge-ok { border-color: #16A34A; color: #22C55E; }
.hwgpt-badge-warn { border-color: #D97706; color: #F59E0B; }
.hwgpt-badge-err { border-color: #DC2626; color: #EF4444; }
.hwgpt-badge-muted { border-color: #64748B; color: #94A3B8; }
.hwgpt-hero {
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
    padding: 1.0rem 0.5rem 0.5rem 0.5rem;
}
.hwgpt-hero-title {
    margin-top: 0.5rem;
    font-size: 1.65rem;
    font-weight: 700;
}
.hwgpt-hero-sub {
    opacity: 0.84;
    max-width: 620px;
    font-size: 0.95rem;
    margin-top: 0.25rem;
}
.hwgpt-user-label {
    text-align: right;
    font-size: 0.78rem;
    opacity: 0.72;
    margin-bottom: 0.15rem;
}
.hwgpt-footer {
    margin-top: 1.5rem;
    padding-top: 0.75rem;
    border-top: 1px solid rgba(148, 163, 184, 0.22);
    font-size: 0.80rem;
    opacity: 0.84;
}
.hwgpt-sb-logo svg {
    width: 38px !important;
    height: 38px !important;
    display: block;
}
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(1) p::before { content: "💬  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(2) p::before { content: "🖥️  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(3) p::before { content: "⚙️  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(4) p::before { content: "🧠  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(5) p::before { content: "💾  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(6) p::before { content: "🎮  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(7) p::before { content: "🔌  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(8) p::before { content: "🛡️  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(9) p::before { content: "🔒  "; }
[data-testid="stSidebar"] [role="radiogroup"] > *:nth-child(10) p::before { content: "ℹ️  "; }
</style>
"""


def get_package_version() -> str:
    """Return actual installed HardwareGPT version from package metadata."""
    try:
        return importlib.metadata.version("hardwaregpt")
    except importlib.metadata.PackageNotFoundError:
        return "0.1.0"

_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]*)\)")
_AUTOLINK_RE = re.compile(r"<(?:https?|ftp|javascript|data|vbscript|file):[^>]+>", re.IGNORECASE)
_RAW_URL_RE = re.compile(r"(?i)\b(?:javascript|data|vbscript):\S+")
_FORBIDDEN_HTML_TAGS = frozenset({"script", "style", "iframe", "svg", "object", "embed", "form"})


class _HTMLStripper(HTMLParser):
    """Structural HTML/SVG/script tokenizer returning harmless extracted text only."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._chunks: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() in _FORBIDDEN_HTML_TAGS:
            self._skip_depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() in _FORBIDDEN_HTML_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        # Self-closing HTML/SVG/img/iframe tags emit nothing.
        return

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._chunks.append(data)

    def get_text(self) -> str:
        return "".join(self._chunks)


def _sanitize_single_line(raw_line: str, *, max_len: int) -> str:
    text = raw_line
    # 1. Strip autolinks BEFORE HTML parsing so <https://...> isn't eaten silently.
    text = _AUTOLINK_RE.sub("[external-link-removed]", text)
    # 2. Neutralize Markdown images ![alt](url) -> plain text marker (prevents external image GETs).
    text = _MD_IMAGE_RE.sub(lambda m: f"[image-removed: {m.group(1) or 'untrusted'}]", text)
    # 3. Neutralize Markdown links [label](url) -> plain label only.
    text = _MD_LINK_RE.sub(lambda m: m.group(1), text)
    # 4. Tokenize and strip any remaining HTML/SVG/script elements.
    stripper = _HTMLStripper()
    try:
        stripper.feed(text)
        stripper.close()
        text = stripper.get_text()
    except Exception:
        text = text.replace("<", "[").replace(">", "]")
    # 5. Strip remaining dangerous URI schemes
    text = _RAW_URL_RE.sub("[blocked-uri]", text)
    return text[:max_len]


def sanitize_ui_text(
    raw: object,
    *,
    max_len: int = 4096,
    preserve_newlines: bool = False,
) -> str:
    """Neutralize HTML, SVG, scripts, autolinks, and remote Markdown images before rendering."""
    if raw is None:
        return ""
    if preserve_newlines:
        text = sanitize_multiline_hardware_string(str(raw), max_len=max_len) or ""
        if not text:
            return ""
        cleaned_lines = [
            _sanitize_single_line(line, max_len=max_len) if line else ""
            for line in text.split("\n")
        ]
        return "\n".join(cleaned_lines)[:max_len]

    text = sanitize_hardware_string(str(raw), max_len=max_len) or ""
    if not text:
        return ""
    return _sanitize_single_line(text, max_len=max_len)


def render_safe_plain_block(st_module: object, text: object, *, max_len: int = 4096) -> None:
    """Render untrusted multiline text strictly as plain literal text inside Streamlit."""
    safe = sanitize_ui_text(text, max_len=max_len, preserve_newlines=True)
    st_module.text(safe or "")  # type: ignore[attr-defined]


STATUS_LABELS: dict[str, tuple[str, str]] = {
    "available": ("Available", "[AVAILABLE]"),
    "answered": ("Answered", "[ANSWERED]"),
    "partial": ("Partial", "[PARTIAL]"),
    "unavailable": ("Unavailable", "[UNAVAILABLE]"),
    "not_inspected": ("Not Inspected", "[NOT INSPECTED]"),
    "historical": ("Historical", "[HISTORICAL]"),
    "stale": ("Stale", "[STALE]"),
    "failed": ("Failed", "[FAILED]"),
    "error": ("Error", "[ERROR]"),
    "refused": ("Refused", "[REFUSED]"),
    "clarification_required": ("Clarification Required", "[CLARIFY]"),
    "online": ("Online", "[ONLINE]"),
    "offline": ("Offline", "[OFFLINE]"),
    "model_unavailable": ("Model Unavailable", "[MODEL UNAVAILABLE]"),
    "unverified": ("Unverified", "[UNVERIFIED]"),
}


def format_status_indicator(status: str) -> str:
    """Return text-first status indicator (never relying on color alone)."""
    _title, badge = STATUS_LABELS.get(status, (status.title(), f"[{status.upper()}]"))
    return badge
