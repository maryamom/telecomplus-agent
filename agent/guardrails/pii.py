"""PII masking for emails, French and international phone numbers, and IBANs.

Applied before text reaches logs or traces. Plain regexes: no extra dependency, no model call.
"""

import logging
import re
from typing import Any

EMAIL_TAG = "[EMAIL]"
PHONE_TAG = "[PHONE]"
IBAN_TAG = "[IBAN]"

_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")

# Country code, 2 check digits, then 11 to 30 letters or digits, written in groups or not.
_IBAN = re.compile(r"(?<![A-Za-z0-9])[A-Z]{2}\d{2}(?:[ \-]?[A-Z0-9]){11,30}(?![A-Za-z0-9])")

# French numbers: 0X XX XX XX XX, +33 X XX XX XX XX, 0033 X ..., with optional (0) and
# space, dot or dash separators. The first digit after the prefix is 1 to 9.
_PHONE = re.compile(
    r"(?<![\w+])(?:(?:\+|00)33[ .\-]?(?:\(0\)[ .\-]?)?|0)[1-9](?:[ .\-]?\d{2}){4}(?![\w])"
)
# Other international numbers: +CC followed by groups of digits.
_PHONE_INTL = re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .\-]?\(?\d{1,4}\)?){2,5}(?![\w])")


def _intl_phone(match: re.Match[str]) -> str:
    return PHONE_TAG if len(re.sub(r"\D", "", match.group())) >= 8 else match.group()


def mask_pii(text: str) -> str:
    """Return `text` with emails, phone numbers and IBANs replaced by tags.

    Text without PII is returned unchanged.
    """
    text = _IBAN.sub(IBAN_TAG, text)
    text = _EMAIL.sub(EMAIL_TAG, text)
    text = _PHONE.sub(PHONE_TAG, text)
    return _PHONE_INTL.sub(_intl_phone, text)


def mask_data(data: Any) -> Any:
    """Mask every string inside nested dicts, lists and tuples. Other values pass through."""
    if isinstance(data, str):
        return mask_pii(data)
    if isinstance(data, dict):
        return {key: mask_data(value) for key, value in data.items()}
    if isinstance(data, list):
        return [mask_data(item) for item in data]
    if isinstance(data, tuple):
        return tuple(mask_data(item) for item in data)
    return data


def langfuse_mask(*, data: Any, **_: Any) -> Any:
    """Masking function for the Langfuse client: `Langfuse(mask=langfuse_mask)`."""
    return mask_data(data)


class PiiLogFilter(logging.Filter):
    """Logging filter that masks the formatted message of every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.msg = mask_pii(record.getMessage())
        record.args = None
        return True


def install_log_masking(logger: logging.Logger | None = None) -> PiiLogFilter:
    """Attach a `PiiLogFilter` to the handlers of `logger` (root by default) and return it.

    A filter on a handler sees records from every child logger, unlike one on the logger itself.
    """
    target = logger or logging.getLogger()
    pii_filter = PiiLogFilter()
    for handler in target.handlers:
        if not any(isinstance(f, PiiLogFilter) for f in handler.filters):
            handler.addFilter(pii_filter)
    return pii_filter
