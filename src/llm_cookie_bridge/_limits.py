"""Limits on decoded provider response bytes, before parsing or buffering."""

MAX_SSE_LINE_BYTES = 1024 * 1024  # Maximum bytes in one SSE or JSONL line.
MAX_STREAM_BYTES = 16 * 1024 * 1024  # Maximum bytes consumed from one stream.
MAX_ERROR_SNIPPET_BYTES = 64 * 1024  # Maximum error body bytes retained.
DEFAULT_MAX_RESPONSE_BYTES = 16 * 1024 * 1024  # Maximum buffered success body.
