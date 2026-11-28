"""Logging with secret redaction: the API key can never end up in a log line."""

from __future__ import annotations

import logging
import os
import re

_KEY_LIKE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}")


class RedactSecretsFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        key = os.getenv("GEMINI_API_KEY", "")
        if key and len(key) > 6:
            msg = msg.replace(key, "***")
        msg = _KEY_LIKE.sub("***", msg)
        record.msg, record.args = msg, ()
        return True


def redact(text: str) -> str:
    key = os.getenv("GEMINI_API_KEY", "")
    if key and len(key) > 6:
        text = text.replace(key, "***")
    return _KEY_LIKE.sub("***", text)


def get_logger(name: str = "reqmind") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        handler.addFilter(RedactSecretsFilter())
        logger.addHandler(handler)
        logger.setLevel(logging.WARNING)
        logger.propagate = False
    return logger
