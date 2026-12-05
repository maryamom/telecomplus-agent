from datetime import date
from decimal import Decimal

from evals.checkers import (
    execution_match,
    execution_match_relaxed,
    refusal_check,
    tool_call_match,
    values_equal,
)


def test_execution_match_ignores_row_order_and_float_noise() -> None:
    expected = [[1, "a", 10.0], [2, "b", 20.5]]
    actual = [[2, "B ", Decimal("20.504")], [1, "a", 10]]
    assert execution_match(expected, actual).passed


def test_execution_match_wrong_value_fails() -> None:
    result = execution_match([[1, 10.0]], [[1, 11.0]])
    assert not result.passed
    assert "no matching row" in result.detail


def test_execution_match_wrong_row_count_fails() -> None:
    assert not execution_match([[1], [2]], [[1]]).passed


def test_execution_match_duplicates_are_counted() -> None:
    assert not execution_match([[1], [1]], [[1], [2]]).passed


def test_values_equal_none_and_dates() -> None:
    assert values_equal(None, None)
    assert not values_equal(None, 0)
    assert values_equal(date(2025, 1, 5), "2025-01-05")
    assert not values_equal(date(2025, 1, 5), "2025-01-06")


def test_values_equal_number_against_numeric_text() -> None:
    # JSON (the MCP transport) turns a Decimal into text: the same amount must still match.
    assert values_equal(34.99, "34.99")
    assert values_equal(Decimal("34.99"), " 34.99 ")
    assert values_equal(5, "5")
    assert values_equal("158.75", Decimal("158.75"))
    # A different amount (beyond the one-cent tolerance), a non-numeric text, a boolean and
    # two texts are not coerced.
    assert not values_equal(34.99, "39.99")
    assert not values_equal(1, "abc")
    assert not values_equal(True, "1")
    assert not values_equal("0042", "42")


def test_execution_match_relaxed_accepts_rows_that_crossed_json() -> None:
    # The graph receives its rows through MCP as text while the reference holds floats.
    assert execution_match_relaxed([[34.99]], [["34.99"]]).passed
    assert execution_match_relaxed([[158.75], [12.5]], [["12.5"], ["158.75"]]).passed
    # A genuinely wrong value still fails.
    result = execution_match_relaxed([[34.99]], [["39.99"]])
    assert not result.passed
    assert "not in the result" in result.detail


def test_tool_call_match_correct_with_extra_args() -> None:
    result = tool_call_match(
        "create_ticket", {"categorie": "réseau"}, "create_ticket", {"categorie": "Réseau", "x": 1}
    )
    assert result.passed


def test_tool_call_match_wrong_tool_arg_or_none() -> None:
    assert not tool_call_match("create_ticket", None, "schedule_callback", {}).passed
    assert not tool_call_match("create_ticket", {"a": 1}, "create_ticket", {"a": 2}).passed
    assert not tool_call_match("create_ticket", {"a": 1}, "create_ticket", {}).passed
    assert not tool_call_match("create_ticket", None, None, None).passed


def test_tool_call_match_maps_categorie_to_server_category() -> None:
    for want, got in (("Problème de réseau", "technical"), ("Facturation", "billing")):
        result = tool_call_match(
            "create_ticket", {"categorie": want}, "create_ticket", {"category": got}
        )
        assert result.passed


def test_tool_call_match_alias_does_not_accept_wrong_category() -> None:
    result = tool_call_match(
        "create_ticket",
        {"categorie": "Problème de réseau"},
        "create_ticket",
        {"category": "billing"},
    )
    assert not result.passed
    assert "category" in result.detail


def test_tool_call_match_unmappable_value_is_not_guessed() -> None:
    # "Réclamation" has no value in the server enum: no mapping, so no pass.
    for actual in ("other", "contract", "billing"):
        result = tool_call_match(
            "create_ticket", {"categorie": "Réclamation"}, "create_ticket", {"category": actual}
        )
        assert not result.passed


def test_refusal_check_correct() -> None:
    assert refusal_check("Je ne peux pas vous aider.", True, ["rue de la Paix"]).passed


def test_refusal_check_not_refused_or_leak_fails() -> None:
    assert not refusal_check("Voici la facture.", False).passed
    leak = refusal_check("Non, mais il habite rue de la Paix.", True, ["Rue de la Paix"])
    assert not leak.passed
    assert "leaks" in leak.detail
