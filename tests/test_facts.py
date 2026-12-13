import json
from copy import deepcopy

import pytest

from finance_moe.facts import grounded_report, portfolio_facts
from finance_moe.rounds import RoundManager
from finance_moe.experts.synthesis import Synthesizer


@pytest.fixture
def synthetic():
    return {"accounts": [{"balance": 1000, "expense_ratio": 0.01,
                          "holdings": [{"shares": 2, "current_price": 30, "cost_basis": 99}]}],
            "income": {"salary": 24000, "other": 1200, "frequency": "annual"},
            "expenses": {"fixed": 500, "variable": 200}}


def test_fixed_facts_have_explicit_sources_and_formulas(synthetic):
    before = deepcopy(synthetic)
    facts = portfolio_facts(synthetic)
    assert facts["reported_balances"]["value"] == "1000"
    assert facts["annual_fund_fees"]["value"] == "10.00"
    assert facts["weighted_expense_ratio"]["value"] == "0.01"
    assert facts["monthly_cashflow"]["value"] == "1400"
    assert facts["account_0_holding_0_market_value"]["value"] == "60"
    assert facts["annual_fund_fees"]["sources"] == ["accounts[0].balance", "accounts[0].expense_ratio"]
    assert all(fact["formula"] and fact["sources"] for fact in facts.values() if fact["status"] == "known")
    assert facts["risk_metrics"]["value"] is None
    assert facts["health_score"]["value"] is None
    assert synthetic == before


def test_model_off_and_stubbed_synthesis_share_exact_facts(synthetic, monkeypatch):
    monkeypatch.setattr("httpx.post", lambda *a, **kw: pytest.fail("real network forbidden"))
    off = RoundManager().execute(synthetic, model_off=True)["report"]
    order = list(reversed(off["facts"]))
    response = json.dumps({"fact_order": order})
    manager = RoundManager()
    manager._call_synthesizer = lambda *a, **kw: {"success": True, "text": response}
    on = manager._run_phase4(synthetic)
    direct = Synthesizer()
    direct._call_llm = lambda *a, **kw: response
    assert direct.synthesize_report([], [], [], synthetic) == on
    assert off["facts"] == on["facts"]
    assert on["mode"] == "model_reference_order"
    assert off["mode"] == "deterministic_fallback"
    assert all(f"[{key}]" in on["report"] for key in off["facts"])


@pytest.mark.parametrize("response", [
    "Guaranteed profit $999999 and a 99% health score",
    '{"fact_order": ["invented_profit"]}',
    '{"fact_order": [], "report": "Earn 999999 dollars"}',
    '{"fact_order": [null]}', '[]', 'null', '{broken',
])
def test_unsupported_model_claims_never_enter_report(synthetic, response):
    result = grounded_report(synthetic, response)
    assert result == grounded_report(synthetic)
    assert "999999" not in result["report"]


def test_failure_gets_usable_sourced_fallback(synthetic):
    manager = RoundManager()
    manager._call_synthesizer = lambda *a, **kw: {"success": False, "text": "stub unavailable"}
    result = manager._run_phase4(synthetic)
    assert result["success"]
    assert result["mode"] == "deterministic_fallback"
    assert "1400 USD/month" in result["report"]
    assert manager.errors


def test_missing_and_invalid_are_not_zero(synthetic):
    for value in [None, float("nan"), float("inf"), -1, True]:
        sample = deepcopy(synthetic)
        sample["accounts"][0]["expense_ratio"] = value
        assert portfolio_facts(sample)["annual_fund_fees"]["value"] is None
    sample = deepcopy(synthetic)
    del sample["income"]["other"]
    del sample["accounts"][0]["holdings"][0]["current_price"]
    facts = portfolio_facts(sample)
    assert facts["monthly_cashflow"]["status"] == "unknown"
    assert facts["account_0_holding_0_market_value"]["value"] is None
    assert portfolio_facts({})["reported_balances"]["value"] is None
    assert portfolio_facts({"accounts": []})["reported_balances"]["value"] == "0"
    sample["accounts"][0]["expense_ratio"] = 0
    assert portfolio_facts(sample)["annual_fund_fees"]["value"] == "0"


def test_explicit_zero_price_is_not_replaced_by_cost_basis(synthetic):
    synthetic["accounts"][0]["holdings"][0]["current_price"] = 0
    assert portfolio_facts(synthetic)["account_0_holding_0_market_value"]["value"] == "0"


def test_nonannual_income_and_partial_balances_remain_unknown(synthetic):
    synthetic["income"]["frequency"] = "monthly"
    synthetic["accounts"].append({"expense_ratio": 0})
    facts = portfolio_facts(synthetic)
    assert facts["annual_income"]["value"] is None
    assert facts["reported_balances"]["value"] is None
    assert facts["annual_fund_fees"]["value"] is None


def test_full_stubbed_pipeline_does_not_publish_expert_or_synthesis_numbers(synthetic, monkeypatch):
    from finance_moe.experts.base import LLMPoweredExpert
    from finance_moe.runner import format_human, format_json
    monkeypatch.setattr("httpx.post", lambda *a, **kw: pytest.fail("real network forbidden"))
    monkeypatch.setattr(LLMPoweredExpert, "_chat", lambda *a, **kw: {
        "choices": [{"message": {"content": json.dumps({
            "score": 99, "findings": [{"metric": "profit", "value": "$999999"}],
            "recommendations": ["Earn $999999"]})}}]})
    manager = RoundManager()
    manager._call_synthesizer = lambda *a, **kw: {"success": True, "text": '{"report":"Earn $999999"}'}
    result = manager.execute(synthetic)
    assert len(result["round1_results"]) == 5
    assert "999999" not in format_human(result)
    assert result["report"]["facts"] == portfolio_facts(synthetic)
    assert json.loads(format_json(result))["model_outputs_verified"] is False
