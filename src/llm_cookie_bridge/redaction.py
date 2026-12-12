"""Helpers for displaying potentially sensitive values safely."""

from __future__ import annotations

import hashlib


def redact(value: str) -> str:
    """Return a stable identifier without displaying any of the input value."""
    fingerprint = hashlib.sha256(value.encode("utf-8", errors="surrogatepass")).hexdigest()[:16]
    return f"<redacted sha256:{fingerprint}>"
