"""Locally bundled original microchip SVG logo and favicon assets (zero external requests)."""

from __future__ import annotations

import urllib.parse

HARDWAREGPT_LOGO_SVG: str = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" role="img" aria-label="HardwareGPT microchip logo">
  <defs>
    <linearGradient id="hwgpt-core" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="#3B82F6"/>
      <stop offset="100%" stop-color="#1D4ED8"/>
    </linearGradient>
  </defs>
  <rect x="16" y="16" width="32" height="32" rx="6" fill="#161B22" stroke="#3B82F6" stroke-width="2.5"/>
  <rect x="23" y="23" width="18" height="18" rx="3" fill="url(#hwgpt-core)"/>
  <circle cx="32" cy="32" r="3.5" fill="#E6EDF3"/>
  <path d="M24 8v8M32 8v8M40 8v8M24 48v8M32 48v8M40 48v8M8 24h8M8 32h8M8 40h8M48 24h8M48 32h8M48 40h8" stroke="#60A5FA" stroke-width="2.5" stroke-linecap="round"/>
</svg>"""

HARDWAREGPT_FAVICON_DATA_URI: str = (
    "data:image/svg+xml," + urllib.parse.quote(HARDWAREGPT_LOGO_SVG.strip())
)
