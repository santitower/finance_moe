# Finance Mixture of Experts

## Reproducible reports

`python run.py data/sample_portfolio.json --no-model` renders deterministic input
facts without opening a network connection. Both this fallback and model-assisted
synthesis use `finance_moe/facts.py`: Decimal values include units, input paths,
and formulas. Missing fee ratios, balances, current prices, or income components
remain unknown. Historical cost basis is never substituted for current price.
Reported balance totals and holding market valuations are separate facts. Cash
flow is before unprovided taxes, not after-tax savings. Fee estimates assume
constant balances and exclude unprovided charges.

The synthesizer may return only a complete ordering of fact IDs. Free prose,
extra values, missing/invalid references and invented scores fall back to the
same deterministic report. No generated quantitative claims are rendered in the
human report. Raw expert/debate outputs in JSON are unverified audit commentary;
they are not the sourced report. Risk metrics without return history and an
overall health score without a deterministic rubric remain unknown. These
synthetic/offline checks do not validate prices, forecasts, or investment advice.

Run `python -m pytest -q` for offline fixtures, including the same fixed inputs
under model-off, stubbed synthesis and unavailable-model paths.

A hybrid expert system: Python-backed quantitative analysis + LLM narrative synthesis, with rule-based consensus.

## Architecture

| Expert | Type | Method |
|--------|------|--------|
| Fee Auditor | Python | Expense ratio analysis, swap spread detection |
| Risk Manager | Python | Volatility, Sharpe, max drawdown, concentration |
| Allocator | Python | Concentration, drift, diversification score |
| Synthesizer | LLM (Qwen3.6-35B) | Narrative summary, priority ranking, action items |

Consensus = quantitative outputs aggregated + LLM explanation of conflicts.

## Quick Start

```bash
cd finance_moe
source .venv/bin/activate
python run.py data/sample_portfolio.json
```

## Design Principles

1. **Quantitative experts use math, not LLMs** — allocation, risk, fees are numerical
2. **LLM only for interpretation** — synthesis, narrative, prioritization
3. **Transparent output** — every expert's full analysis included
4. **Local-first** — Qwen3.6-35B at 127.0.0.1:18434, no cloud APIs
