"""Restrictive safe-text rendering, HTML neutralization, and minimal static UI theme."""

from __future__ import annotations

import re
from html.parser import HTMLParser

from hardwaregpt.normalization.normalizer import sanitize_hardware_string

# Minimal static CSS (zero external fonts, CDNs, JS, or interpolated untrusted content).
STATIC_UI_CSS: str = """
<style>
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
</style>
"""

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


def sanitize_ui_text(raw: object, *, max_len: int = 4096) -> str:
    """Neutralize HTML, SVG, scripts, autolinks, and remote Markdown images before rendering."""
    if raw is None:
        return ""
    text = sanitize_hardware_string(str(raw), max_len=max_len) or ""
    if not text:
        return ""

    # 1. Strip autolinks BEFORE HTML parsing so <https://...> isn't eaten as an unknown tag silently.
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
        # Fallback: remove angle brackets completely if malformed HTML cannot be parsed
        text = text.replace("<", "[").replace(">", "]")
    # 5. Strip remaining dangerous URI schemes
    text = _RAW_URL_RE.sub("[blocked-uri]", text)
    return text[:max_len]


def render_safe_plain_block(st_module: object, text: object, *, max_len: int = 4096) -> None:
    """Render untrusted text strictly as plain non-HTML literal text inside Streamlit."""
    safe = sanitize_ui_text(text, max_len=max_len)
    # st.text renders monospace literal text with zero HTML or Markdown interpretation.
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
}


def format_status_indicator(status: str) -> str:
    """Return text-first status indicator (never relying on color alone)."""
    _title, badge = STATUS_LABELS.get(status, (status.title(), f"[{status.upper()}]"))
    return badge
