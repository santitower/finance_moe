"""Reproducible arithmetic and final rendering; model prose is never a fact."""
from decimal import Decimal, InvalidOperation, localcontext
import json


def _number(value):
    if isinstance(value, bool) or value is None:
        return None
    try:
        number = Decimal(str(value))
        return number if number.is_finite() and number >= 0 else None
    except InvalidOperation:
        return None


def _sum(values):
    return None if any(value is None for value in values) else sum(values, Decimal(0))


def portfolio_facts(portfolio: dict) -> dict:
    """Decimal strings, units and input paths, with explicit unknown propagation.

    Balances are reported input balances, not inferred market valuations. Holdings
    require current_price; historical cost_basis never substitutes for it.
    """
    facts = {}

    def add(key, label, value, unit, sources, formula):
        facts[key] = {"label": label, "value": str(value) if value is not None else None,
                      "unit": unit, "status": "known" if value is not None else "unknown",
                      "sources": sources, "formula": formula}

    # Fixed precision keeps arithmetic independent of a caller's Decimal context.
    with localcontext() as context:
        context.prec = 28
        accounts = portfolio.get("accounts")
        balances, fees, balance_sources, fee_sources = [], [], [], []
        if isinstance(accounts, list):
            for i, account in enumerate(accounts):
                prefix = f"accounts[{i}]"
                balance = _number(account.get("balance"))
                ratio = _number(account.get("expense_ratio"))
                fee = balance * ratio if balance is not None and ratio is not None else None
                balances.append(balance)
                fees.append(fee)
                balance_sources.append(prefix + ".balance")
                fee_sources.extend([prefix + ".balance", prefix + ".expense_ratio"])
                add(f"account_{i}_annual_fee", "Estimated annual fund fee", fee, "USD/year",
                    fee_sources[-2:], "balance * expense_ratio (constant balance assumption)")
                holdings = account.get("holdings", [])
                for j, holding in enumerate(holdings):
                    shares, price = _number(holding.get("shares")), _number(holding.get("current_price"))
                    value = shares * price if shares is not None and price is not None else None
                    add(f"account_{i}_holding_{j}_market_value", "Holding market value", value, "USD",
                        [f"{prefix}.holdings[{j}].shares", f"{prefix}.holdings[{j}].current_price"],
                        "shares * current_price; cost_basis is not a current price")
        total = _sum(balances) if isinstance(accounts, list) else None
        annual_fees = _sum(fees) if isinstance(accounts, list) else None
        add("reported_balances", "Reported account balances", total, "USD",
            balance_sources or ["accounts"], "sum(accounts[*].balance)")
        add("annual_fund_fees", "Estimated annual fund fees", annual_fees, "USD/year",
            fee_sources or ["accounts"], "sum(balance * expense_ratio); constant balances, excludes unprovided fees")
        weighted = annual_fees / total if total is not None and total > 0 and annual_fees is not None else None
        add("weighted_expense_ratio", "Balance-weighted expense ratio", weighted, "ratio",
            fee_sources or ["accounts"], "annual_fund_fees / reported_balances; unknown for zero total")
        income = portfolio.get("income") or {}
        salary, other = _number(income.get("salary")), _number(income.get("other"))
        annual_income = _sum([salary, other]) if income.get("frequency", "annual") == "annual" else None
        add("annual_income", "Reported annual income", annual_income, "USD/year",
            ["income.salary", "income.other", "income.frequency"], "salary + other; annual frequency only")
        expenses = portfolio.get("expenses") or {}
        monthly_expenses = _sum([_number(expenses.get("fixed")), _number(expenses.get("variable"))])
        add("monthly_expenses", "Reported monthly expenses", monthly_expenses, "USD/month",
            ["expenses.fixed", "expenses.variable"], "fixed + variable")
        cashflow = annual_income / 12 - monthly_expenses if annual_income is not None and monthly_expenses is not None else None
        add("monthly_cashflow", "Monthly income less expenses (before unprovided taxes)", cashflow, "USD/month",
            ["income.salary", "income.other", "income.frequency", "expenses.fixed", "expenses.variable"],
            "annual_income / 12 - monthly_expenses; not after-tax savings")
        add("risk_metrics", "Volatility, drawdown and value at risk", None, "unknown",
            ["return_history"], "requires dated return history; not inferred from balances")
        add("health_score", "Overall health score", None, "unknown",
            [], "no deterministic scoring rubric supplied; model scores are not measured facts")
    return facts


def grounded_report(portfolio: dict, response: str | None = None) -> dict:
    """Only accept a complete, unique ordering of known fact IDs from a model.

    Neither free prose nor numeric literals from a response enter the report.
    Every deterministic fact remains visible even if the model fails or omits it.
    """
    facts = portfolio_facts(portfolio)
    order = list(facts)
    mode = "deterministic_fallback"
    try:
        parsed = json.loads(response) if response else None
        if (isinstance(parsed, dict) and set(parsed) == {"fact_order"}
                and isinstance(parsed["fact_order"], list)
                and all(isinstance(key, str) for key in parsed["fact_order"])
                and len(parsed["fact_order"]) == len(facts)
                and set(parsed["fact_order"]) == set(facts)):
            order = parsed["fact_order"]
            mode = "model_reference_order"
    except (ValueError, TypeError):
        pass
    lines = ["Deterministic portfolio facts", "Values reflect supplied inputs, not independently verified prices."]
    for key in order:
        fact = facts[key]
        value = fact["value"] if fact["value"] is not None else "unknown"
        lines.append(f"[{key}] {fact['label']}: {value} {fact['unit']}. "
                     f"Sources: {', '.join(fact['sources']) or 'not provided'}. Formula: {fact['formula']}.")
    lines.append("Review missing inputs before drawing conclusions. Model expert/debate outputs are unverified commentary, not quantitative evidence.")
    return {"report": "\n".join(lines), "success": True, "mode": mode, "facts": facts}
