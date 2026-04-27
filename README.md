# artilea (lana euskaraz)

A single-file backtest of the 60/40 rebalancing front-runner strategy described in [The Unintended Consequences of Rebalancing](https://quantreturns.com/strategy-review/front-running-the-rebalancers/). Uses SPY and TLT via the Alpaca API. No frameworks, no abstractions - one script that fetches data, computes signals, and optionally trades.

## Setup

```sh
uv sync
```

Create a `.env` file:

```
ALPACA_API_KEY=...
ALPACA_SECRET_KEY=...
ALPACA_PAPER=true
```

## Usage

```sh
uv run python strategy.py --backtest     # Historical performance
uv run python strategy.py --diagnose     # Stress tests: drop best days, rolling windows, regime splits
uv run python strategy.py --dry-run      # Compute today's signal without trading
uv run python strategy.py               # Live execution (paper by default)
```

Flags can be combined: `--backtest --diagnose` runs both.

## How it works

The strategy front-runs predictable rebalancing flows from institutional 60/40 portfolios. When equities outperform bonds, these portfolios become overweight stocks and must sell equities / buy bonds to rebalance. The strategy positions ahead of that flow.

Two signals are combined:

- **Threshold signal** - simulates portfolios with varying rebalance thresholds (0-2%), averages the resulting equity weight deviations, normalizes and inverts.
- **Calendar signal** - active during the last 5 trading days of each month, when most institutional rebalancing occurs.

The combined signal determines a long/short weight applied to the SPY-TLT spread.

## Diagnostics

The `--diagnose` flag runs three analyses to separate real edge from noise:

- **Drop best days** - removes the top 5/10/20 return days and recalculates CAGR and Sharpe. Tests whether returns depend on a handful of outliers.
- **Rolling 2-year windows** - Sharpe ratio across overlapping windows, stepped quarterly. Shows whether performance is consistent or regime-dependent.
- **Regime split** - separates trades into four buckets (normal/high-vol crossed with rebal-window/non-rebal) and attributes PnL to each. Isolates actual rebalancing alpha from coincidental directional bets.
