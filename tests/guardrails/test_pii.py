import logging

import pytest

from agent.guardrails.pii import (
    PiiLogFilter,
    install_log_masking,
    langfuse_mask,
    mask_data,
    mask_pii,
)


@pytest.mark.parametrize(
    "phone",
    [
        "0612345678",
        "06 12 34 56 78",
        "06.12.34.56.78",
        "06-12-34-56-78",
        "+33 6 12 34 56 78",
        "+33612345678",
        "+33 (0)6 12 34 56 78",
        "0033 6 12 34 56 78",
        "01 42 68 53 00",
    ],
)
def test_french_phone_formats_are_masked(phone: str) -> None:
    assert mask_pii(f"Appelez-moi au {phone} merci") == "Appelez-moi au [PHONE] merci"


@pytest.mark.parametrize(
    "iban",
    [
        "FR7630006000011234567890189",
        "FR76 3000 6000 0112 3456 7890 189",
        "DE89 3704 0044 0532 0130 00",
    ],
)
def test_iban_formats_are_masked(iban: str) -> None:
    assert mask_pii(f"Mon IBAN : {iban}.") == "Mon IBAN : [IBAN]."


def test_email_is_masked() -> None:
    assert mask_pii("écrire à jean.dupont+x@mail.example.fr svp") == "écrire à [EMAIL] svp"


def test_mixed_text() -> None:
    out = mask_pii("a@b.fr, 06 12 34 56 78, FR76 3000 6000 0112 3456 7890 189")
    assert out == "[EMAIL], [PHONE], [IBAN]"


def test_international_phone() -> None:
    assert mask_pii("tel +44 20 7946 0958") == "tel [PHONE]"


@pytest.mark.parametrize(
    "text",
    [
        "Ma facture de 45,90 euros du 12/03/2025",
        "Client C00123, forfait 5G 100 Go",
        "Ticket 20250312123456 ouvert",
        "",
    ],
)
def test_text_without_pii_is_unchanged(text: str) -> None:
    assert mask_pii(text) == text


def test_mask_data_nested() -> None:
    data = {"a": ["x@y.fr", ("0612345678", 3)], "b": {"c": None, "d": 1.5}}
    assert mask_data(data) == {"a": ["[EMAIL]", ("[PHONE]", 3)], "b": {"c": None, "d": 1.5}}


def test_langfuse_mask_accepts_extra_kwargs() -> None:
    assert langfuse_mask(data={"input": "mail a@b.fr"}, other=1) == {"input": "mail [EMAIL]"}


def test_log_filter_masks_message_and_args() -> None:
    record = logging.LogRecord("t", logging.INFO, "f", 1, "mail %s", ("a@b.fr",), None)
    assert PiiLogFilter().filter(record)
    assert record.getMessage() == "mail [EMAIL]"


def test_install_log_masking_is_idempotent() -> None:
    logger = logging.getLogger("pii-test")
    handler = logging.Handler()
    logger.addHandler(handler)
    try:
        install_log_masking(logger)
        install_log_masking(logger)
        assert sum(isinstance(f, PiiLogFilter) for f in handler.filters) == 1
    finally:
        logger.removeHandler(handler)
