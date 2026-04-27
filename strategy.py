"""
60/40 Rebalancing Front-Runner Strategy

Front-runs institutional 60/40 portfolio rebalancing flows using SPY and TLT.
Based on "The Unintended Consequences of Rebalancing" (Harvey, Mazzoleni, Melone 2025).

Usage:
    uv run python strategy.py              # Live: compute signal and execute trades
    uv run python strategy.py --backtest   # Backtest: print historical performance
    uv run python strategy.py --diagnose   # Stress-test: drop best days, rolling windows, regime splits
    uv run python strategy.py --dry-run    # Compute signal without trading

Environment variables:
    ALPACA_API_KEY      Alpaca API key
    ALPACA_SECRET_KEY   Alpaca secret key
    ALPACA_PAPER        "true" for paper trading (default: "true")
"""

import argparse
import os
import sys
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.trading.client import TradingClient
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.trading.requests import MarketOrderRequest

from dotenv import load_dotenv

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EQUITY_TARGET = 0.60
NORM_CONSTANT = 0.012
DELTA_VALUES = np.arange(0, 0.0225, 0.0025)  # 0% to 2% in 0.25% steps
CALENDAR_WINDOW = 5
MIN_ORDER_NOTIONAL = 50.0  # skip orders smaller than this


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------


def fetch_bars(api_key: str, secret_key: str, years: int = 3) -> pd.DataFrame:
    """Fetch daily bars for SPY and TLT, return DataFrame with returns."""
    client = StockHistoricalDataClient(api_key, secret_key)

    start = datetime.now() - timedelta(days=years * 365 + 60)
    request = StockBarsRequest(
        symbol_or_symbols=["SPY", "TLT"],
        timeframe=TimeFrame.Day,
        start=start,
    )
    bars = client.get_stock_bars(request)
    raw = bars.df

    # raw has multi-index (symbol, timestamp). Pivot to wide format.
    spy = raw.loc["SPY"]["close"].rename("spy_close")
    tlt = raw.loc["TLT"]["close"].rename("tlt_close")

    df = pd.concat([spy, tlt], axis=1).dropna()
    df.index = pd.to_datetime(df.index.date)  # normalize to date only
    df = df[~df.index.duplicated(keep="last")]  # deduplicate dates
    df = df.sort_index()

    df["spy_ret"] = df["spy_close"].pct_change()
    df["tlt_ret"] = df["tlt_close"].pct_change()
    df = df.dropna()

    return df


# ---------------------------------------------------------------------------
# Signal computation
# ---------------------------------------------------------------------------


def simulate_portfolio(spy_ret: np.ndarray, tlt_ret: np.ndarray, delta: float) -> np.ndarray:
    """Simulate a 60/40 portfolio that rebalances when deviation exceeds delta.

    Returns array of equity weight deviations from target (the threshold signal).
    """
    n = len(spy_ret)
    deviations = np.zeros(n)
    w = EQUITY_TARGET

    for i in range(n):
        # Drift the weight based on today's returns
        equity_growth = w * (1 + spy_ret[i])
        bond_growth = (1 - w) * (1 + tlt_ret[i])
        total = equity_growth + bond_growth
        if total > 0:
            w = equity_growth / total

        deviations[i] = w - EQUITY_TARGET

        # Rebalance if deviation exceeds threshold
        if abs(deviations[i]) > delta:
            w = EQUITY_TARGET

    return deviations


def compute_threshold_signal(spy_ret: np.ndarray, tlt_ret: np.ndarray) -> np.ndarray:
    """Average threshold signal across all delta values, then normalize and invert."""
    signals = np.column_stack(
        [simulate_portfolio(spy_ret, tlt_ret, d) for d in DELTA_VALUES]
    )
    avg_signal = signals.mean(axis=1)
    return -avg_signal / NORM_CONSTANT


def compute_calendar_signal(
    spy_ret: np.ndarray, tlt_ret: np.ndarray, dates: pd.DatetimeIndex
) -> np.ndarray:
    """Calendar signal: active only during last 5 trading days of each month."""
    n = len(spy_ret)

    # Simulate 60/40 portfolio with monthly rebalancing on last trading day
    deviations = np.zeros(n)
    w = EQUITY_TARGET

    # Precompute: rank_from_end for each date (0 = last trading day of month)
    date_series = pd.Series(np.arange(n), index=dates)
    year_month = dates.to_period("M")
    groups = date_series.groupby(year_month)
    rank_from_end = groups.cumcount(ascending=False).values

    for i in range(n):
        equity_growth = w * (1 + spy_ret[i])
        bond_growth = (1 - w) * (1 + tlt_ret[i])
        total = equity_growth + bond_growth
        if total > 0:
            w = equity_growth / total

        deviations[i] = w - EQUITY_TARGET

        # Rebalance on last trading day of month
        if rank_from_end[i] == 0:
            w = EQUITY_TARGET

    # Build modified calendar signal
    cal_signal = np.zeros(n)

    # Track the value assigned on the 5th-to-last day of each month
    # (rank_from_end == 4) for use on the last day of the next month
    prev_month_5th_last_value = 0.0
    current_period = None
    current_5th_last_value = 0.0

    for i in range(n):
        period = year_month[i]

        # Detect month boundary
        if current_period is not None and period != current_period:
            prev_month_5th_last_value = current_5th_last_value
            current_5th_last_value = 0.0
        current_period = period

        if rank_from_end[i] == 0:
            # Last trading day: inverse of previous month's 5th-to-last day value
            cal_signal[i] = -prev_month_5th_last_value
        elif 1 <= rank_from_end[i] <= CALENDAR_WINDOW - 1:
            # Days 1-4 from end: assign based on deviation sign
            cal_signal[i] = -1.0 if deviations[i] > 0 else 1.0

            # Record if this is the 5th-to-last day (rank_from_end == 4)
            if rank_from_end[i] == CALENDAR_WINDOW - 1:
                current_5th_last_value = cal_signal[i]
        # else: stays 0

    return cal_signal


def compute_weights(df: pd.DataFrame) -> pd.Series:
    """Combine threshold and calendar signals into a strategy weight."""
    spy_ret = df["spy_ret"].values
    tlt_ret = df["tlt_ret"].values
    dates = df.index

    threshold = compute_threshold_signal(spy_ret, tlt_ret)
    calendar = compute_calendar_signal(spy_ret, tlt_ret, dates)

    weight = threshold + calendar
    return pd.Series(weight, index=dates, name="weight")


# ---------------------------------------------------------------------------
# Backtest
# ---------------------------------------------------------------------------


def backtest(df: pd.DataFrame) -> None:
    """Run backtest and print performance statistics."""
    weights = compute_weights(df)
    spread_ret = df["spy_ret"] - df["tlt_ret"]

    # Strategy return: weight from yesterday applied to today's spread return
    strat_ret = weights.shift(1) * spread_ret
    strat_ret = strat_ret.dropna()

    # Cumulative returns
    cum_ret = (1 + strat_ret).cumprod()

    # Stats
    n_years = len(strat_ret) / 252
    cagr = (cum_ret.iloc[-1] ** (1 / n_years)) - 1
    vol = strat_ret.std() * np.sqrt(252)
    sharpe = (strat_ret.mean() / strat_ret.std()) * np.sqrt(252) if strat_ret.std() > 0 else 0
    skew = strat_ret.skew()

    # Max drawdown
    peak = cum_ret.cummax()
    drawdown = (cum_ret - peak) / peak
    max_dd = drawdown.min()

    # Beta vs SPY
    spy_ret = df["spy_ret"].loc[strat_ret.index]
    cov = np.cov(strat_ret.values, spy_ret.values)
    beta = cov[0, 1] / cov[1, 1] if cov[1, 1] > 0 else 0

    # SPY benchmark stats
    spy_cum = (1 + spy_ret).cumprod()
    spy_cagr = (spy_cum.iloc[-1] ** (1 / n_years)) - 1
    spy_vol = spy_ret.std() * np.sqrt(252)
    spy_sharpe = (spy_ret.mean() / spy_ret.std()) * np.sqrt(252)
    spy_peak = spy_cum.cummax()
    spy_max_dd = ((spy_cum - spy_peak) / spy_peak).min()

    print(f"\n{'Metric':<20} {'Strategy':>14} {'SPY':>14}")
    print("-" * 50)
    print(f"{'Start Date':<20} {str(strat_ret.index[0].date()):>14} {str(strat_ret.index[0].date()):>14}")
    print(f"{'End Date':<20} {str(strat_ret.index[-1].date()):>14} {str(strat_ret.index[-1].date()):>14}")
    print(f"{'Final Value':<20} {'$' + f'{cum_ret.iloc[-1] * 1000:,.2f}':>14} {'$' + f'{spy_cum.iloc[-1] * 1000:,.2f}':>14}")
    print(f"{'CAGR':<20} {cagr:>13.2%} {spy_cagr:>13.2%}")
    print(f"{'Volatility':<20} {vol:>13.2%} {spy_vol:>13.2%}")
    print(f"{'Sharpe Ratio':<20} {sharpe:>14.2f} {spy_sharpe:>14.2f}")
    print(f"{'Max Drawdown':<20} {max_dd:>13.2%} {spy_max_dd:>13.2%}")
    print(f"{'Skew':<20} {skew:>14.2f} {'-':>14}")
    print(f"{'Beta':<20} {beta:>14.2f} {'-':>14}")
    print()


# ---------------------------------------------------------------------------
# Live execution
# ---------------------------------------------------------------------------


def get_target_positions(weight: float, equity: float) -> dict[str, float]:
    """Translate strategy weight into target notional positions."""
    return {
        "SPY": weight * equity,
        "TLT": -weight * equity,
    }


def rebalance(trading_client: TradingClient, targets: dict[str, float]) -> None:
    """Close all positions and open new ones based on targets."""
    # Close everything first
    trading_client.close_all_positions(cancel_orders=True)

    for symbol, notional in targets.items():
        if abs(notional) < MIN_ORDER_NOTIONAL:
            print(f"  {symbol}: skipping (notional ${notional:,.2f} below minimum)")
            continue

        side = OrderSide.BUY if notional > 0 else OrderSide.SELL
        order = MarketOrderRequest(
            symbol=symbol,
            notional=round(abs(notional), 2),
            side=side,
            time_in_force=TimeInForce.DAY,
        )
        result = trading_client.submit_order(order)
        print(f"  {symbol}: {side.name} ${abs(notional):,.2f} (order {result.id})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _strat_returns(df: pd.DataFrame) -> pd.Series:
    """Compute daily strategy returns (weight from yesterday * today's spread)."""
    weights = compute_weights(df)
    spread_ret = df["spy_ret"] - df["tlt_ret"]
    strat_ret = (weights.shift(1) * spread_ret).dropna()
    return strat_ret


def _quick_stats(ret: pd.Series) -> dict:
    """CAGR, Sharpe, vol, max drawdown from a daily return series."""
    if len(ret) < 2:
        return {"cagr": 0, "sharpe": 0, "vol": 0, "max_dd": 0, "n_days": len(ret)}
    cum = (1 + ret).cumprod()
    n_years = len(ret) / 252
    cagr = (cum.iloc[-1] ** (1 / n_years)) - 1 if n_years > 0 else 0
    vol = ret.std() * np.sqrt(252)
    sharpe = (ret.mean() / ret.std()) * np.sqrt(252) if ret.std() > 0 else 0
    peak = cum.cummax()
    max_dd = ((cum - peak) / peak).min()
    return {"cagr": cagr, "sharpe": sharpe, "vol": vol, "max_dd": max_dd, "n_days": len(ret)}


def diagnose_drop_best_days(df: pd.DataFrame) -> None:
    """Remove the best N trading days and see if returns collapse."""
    strat_ret = _strat_returns(df)
    baseline = _quick_stats(strat_ret)

    print(f"\n--- Drop Best Days Analysis ---")
    print(f"{'Variant':<25} {'CAGR':>10} {'Sharpe':>10} {'MaxDD':>10} {'Days':>8}")
    print("-" * 65)
    print(f"{'Baseline':<25} {baseline['cagr']:>9.2%} {baseline['sharpe']:>10.2f} {baseline['max_dd']:>9.2%} {baseline['n_days']:>8}")

    for n in [5, 10, 20]:
        if n >= len(strat_ret):
            continue
        # Drop the n best days
        trimmed = strat_ret.drop(strat_ret.nlargest(n).index)
        stats = _quick_stats(trimmed)
        print(f"{'Drop best ' + str(n) + ' days':<25} {stats['cagr']:>9.2%} {stats['sharpe']:>10.2f} {stats['max_dd']:>9.2%} {stats['n_days']:>8}")

    # Also show what those best days were
    top10 = strat_ret.nlargest(10)
    print(f"\nTop 10 trading days:")
    for date, ret in top10.items():
        print(f"  {date.date()}  {ret:>+8.4%}")


def diagnose_rolling_windows(df: pd.DataFrame) -> None:
    """Rolling 2-year window Sharpe ratios."""
    strat_ret = _strat_returns(df)
    window = 504  # ~2 years of trading days

    if len(strat_ret) < window:
        print(f"\n--- Rolling Window Analysis ---")
        print(f"Not enough data for 2-year windows ({len(strat_ret)} days available, {window} needed)")
        return

    results = []
    for start in range(0, len(strat_ret) - window + 1, 63):  # step ~quarterly
        chunk = strat_ret.iloc[start:start + window]
        stats = _quick_stats(chunk)
        results.append({
            "start": chunk.index[0].date(),
            "end": chunk.index[-1].date(),
            **stats,
        })

    print(f"\n--- Rolling 2-Year Window Analysis ---")
    print(f"{'Window':<25} {'CAGR':>10} {'Sharpe':>10} {'Vol':>10} {'MaxDD':>10}")
    print("-" * 67)
    for r in results:
        label = f"{r['start']} to {r['end']}"
        print(f"{label:<25} {r['cagr']:>9.2%} {r['sharpe']:>10.2f} {r['vol']:>9.2%} {r['max_dd']:>9.2%}")

    sharpes = [r["sharpe"] for r in results]
    print(f"\nSharpe: min={min(sharpes):.2f}  max={max(sharpes):.2f}  "
          f"median={np.median(sharpes):.2f}  std={np.std(sharpes):.2f}")


def diagnose_regime_split(df: pd.DataFrame) -> None:
    """Separate trades by volatility regime: normal rebalancing vs high-vol episodes."""
    strat_ret = _strat_returns(df)

    # Realized vol of SPY over trailing 21 days
    spy_vol_21d = df["spy_ret"].rolling(21).std() * np.sqrt(252)
    spy_vol_21d = spy_vol_21d.loc[strat_ret.index]

    # Also flag month-end / quarter-end windows (last 5 trading days of month)
    date_series = pd.Series(np.arange(len(strat_ret)), index=strat_ret.index)
    year_month = strat_ret.index.to_period("M")
    rank_from_end = date_series.groupby(year_month).cumcount(ascending=False)
    is_rebal_window = rank_from_end <= 4

    # Vol threshold: top quartile = "high vol"
    vol_75 = spy_vol_21d.quantile(0.75)
    is_high_vol = spy_vol_21d > vol_75

    # Four buckets
    buckets = {
        "Normal rebal window": strat_ret[is_rebal_window & ~is_high_vol],
        "High-vol rebal window": strat_ret[is_rebal_window & is_high_vol],
        "Normal non-rebal": strat_ret[~is_rebal_window & ~is_high_vol],
        "High-vol non-rebal": strat_ret[~is_rebal_window & is_high_vol],
    }

    print(f"\n--- Regime Split Analysis ---")
    print(f"High-vol threshold (75th pctl): {vol_75:.1%} annualized SPY vol")
    print(f"{'Regime':<25} {'Days':>8} {'Mean bp/d':>10} {'Sharpe':>10} {'Cum Return':>12}")
    print("-" * 67)

    for label, rets in buckets.items():
        if len(rets) < 2:
            print(f"{label:<25} {len(rets):>8} {'--':>10} {'--':>10} {'--':>12}")
            continue
        cum = (1 + rets).prod() - 1
        mean_bp = rets.mean() * 10000
        sharpe = (rets.mean() / rets.std()) * np.sqrt(252) if rets.std() > 0 else 0
        print(f"{label:<25} {len(rets):>8} {mean_bp:>+9.1f} {sharpe:>10.2f} {cum:>+11.2%}")

    # Also show: what fraction of total PnL comes from each bucket?
    total_pnl = strat_ret.sum()
    print(f"\nPnL attribution (% of total):")
    for label, rets in buckets.items():
        pct = (rets.sum() / total_pnl * 100) if total_pnl != 0 else 0
        print(f"  {label:<25} {pct:>+6.1f}%")


def diagnose(df: pd.DataFrame) -> None:
    """Run all diagnostic analyses."""
    diagnose_drop_best_days(df)
    diagnose_rolling_windows(df)
    diagnose_regime_split(df)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(
        description="60/40 Rebalancing Front-Runner Strategy"
    )
    parser.add_argument("--backtest", action="store_true", help="Run historical backtest")
    parser.add_argument("--diagnose", action="store_true", help="Run diagnostic stress tests")
    parser.add_argument("--dry-run", action="store_true", help="Compute signal without trading")
    args = parser.parse_args()

    api_key = os.environ.get("ALPACA_API_KEY", "")
    secret_key = os.environ.get("ALPACA_SECRET_KEY", "")
    paper = os.environ.get("ALPACA_PAPER", "true").lower() == "true"

    if not api_key or not secret_key:
        print("Error: ALPACA_API_KEY and ALPACA_SECRET_KEY must be set")
        sys.exit(1)

    if args.backtest or args.diagnose:
        print("Fetching historical data...")
        df = fetch_bars(api_key, secret_key, years=18)
        print(f"Loaded {len(df)} trading days ({df.index[0].date()} to {df.index[-1].date()})")
        if args.backtest:
            backtest(df)
        if args.diagnose:
            diagnose(df)
        return

    # Live / dry-run mode
    print("Fetching recent data...")
    df = fetch_bars(api_key, secret_key, years=3)
    print(f"Loaded {len(df)} trading days ({df.index[0].date()} to {df.index[-1].date()})")

    weights = compute_weights(df)
    today_weight = weights.iloc[-1]
    print(f"Today's weight: {today_weight:.4f}")

    if args.dry_run:
        print("Dry run - no trades executed")
        return

    trading_client = TradingClient(api_key, secret_key, paper=paper)
    account = trading_client.get_account()
    equity = float(account.equity)
    print(f"Account equity: ${equity:,.2f}")

    targets = get_target_positions(today_weight, equity)
    print(f"Target positions: SPY=${targets['SPY']:,.2f}, TLT=${targets['TLT']:,.2f}")

    print("Executing trades...")
    rebalance(trading_client, targets)
    print("Done.")


if __name__ == "__main__":
    main()
