"""Pure price math. No I/O, no global state.

Every function takes a pandas Series of closing prices indexed by date and
returns plain Python values (floats as rounded percentages, dates as ISO
strings) so results can go straight into a small tool output. Raw series never
leave this module's callers.

Conventions:
- Prices should be split/dividend-adjusted closes (yfinance auto_adjust=True).
- Periods are calendar-based: "1m" compares the last close with the last close
  on or before the date one month earlier. "1d" is the previous trading close.
- Not enough history -> None, never an exception.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

TRADING_DAYS = 252

PERIODS: dict[str, pd.DateOffset | None] = {
    "1d": None,  # previous trading close
    "1w": pd.DateOffset(weeks=1),
    "1m": pd.DateOffset(months=1),
    "3m": pd.DateOffset(months=3),
    "6m": pd.DateOffset(months=6),
    "ytd": None,  # last close of the previous calendar year
    "1y": pd.DateOffset(years=1),
    "3y": pd.DateOffset(years=3),
    "5y": pd.DateOffset(years=5),
}


def clean(close: pd.Series) -> pd.Series:
    """Drop NaN/non-positive values, sort, dedupe, and index by naive dates.

    yfinance returns exchange-local tz-aware timestamps; stripping the tz (keeping
    wall-clock dates) lets Indian, US and FX series line up by calendar date.
    """
    s = pd.Series(close, dtype="float64").rename(None).dropna()
    s = s[s > 0]
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def _pct(x: float | None) -> float | None:
    if x is None or not math.isfinite(x):
        return None
    return round(x * 100, 2)


def _date(ts: pd.Timestamp | None) -> str | None:
    return None if ts is None else ts.strftime("%Y-%m-%d")


def _start_price(s: pd.Series, period: str) -> float | None:
    """Close at the start of `period`, or None if history doesn't reach back that far."""
    if period not in PERIODS:
        raise ValueError(f"unknown period {period!r}; use one of {list(PERIODS)}")
    if len(s) < 2:
        return None
    last = s.index[-1]
    if period == "1d":
        return float(s.iloc[-2])
    if period == "ytd":
        target = pd.Timestamp(year=last.year - 1, month=12, day=31)
    else:
        target = last - PERIODS[period]
    if target < s.index[0]:
        return None
    return float(s.asof(target))


def window(close: pd.Series, period: str) -> pd.Series | None:
    """The cleaned series from the start of `period` to the end, or None if too short."""
    s = clean(close)
    if _start_price(s, period) is None:
        return None
    if period == "1d":
        return s.iloc[-2:]
    last = s.index[-1]
    if period == "ytd":
        target = pd.Timestamp(year=last.year - 1, month=12, day=31)
    else:
        target = last - PERIODS[period]
    start = s.index[s.index <= target][-1]
    return s.loc[start:]


def period_return(close: pd.Series, period: str) -> float | None:
    """% return over `period` (e.g. 12.34 for +12.34%), or None."""
    s = clean(close)
    start = _start_price(s, period)
    if start is None:
        return None
    return _pct(float(s.iloc[-1]) / start - 1)


def period_returns(
    close: pd.Series, periods: tuple[str, ...] = tuple(PERIODS)
) -> dict[str, float | None]:
    """% return for each period name."""
    return {p: period_return(close, p) for p in periods}


def annualized_volatility(close: pd.Series, window: int = TRADING_DAYS) -> float | None:
    """Annualized std of daily log returns over the last `window` closes, in %."""
    s = clean(close).iloc[-(window + 1) :]
    rets = np.log(s).diff().dropna()
    if len(rets) < 2:
        return None
    return _pct(float(rets.std(ddof=1)) * math.sqrt(TRADING_DAYS))


def max_drawdown(close: pd.Series) -> dict:
    """Worst peak-to-trough fall over the whole series, plus the current drawdown.

    recovered: price later closed at or above the peak that preceded the trough.
    """
    s = clean(close)
    empty = {
        "max_drawdown_pct": None,
        "peak_date": None,
        "trough_date": None,
        "recovered": None,
        "current_drawdown_pct": None,
    }
    if len(s) < 2:
        return empty
    running_max = s.cummax()
    dd = s / running_max - 1
    current = _pct(float(dd.iloc[-1]))
    trough = dd.idxmin()
    if dd.loc[trough] >= 0:
        return {**empty, "max_drawdown_pct": 0.0, "current_drawdown_pct": current}
    peak = s.loc[:trough].idxmax()
    recovered = bool((s.loc[trough:] >= s.loc[peak]).any())
    return {
        "max_drawdown_pct": _pct(float(dd.loc[trough])),
        "peak_date": _date(peak),
        "trough_date": _date(trough),
        "recovered": recovered,
        "current_drawdown_pct": current,
    }


def moving_averages(close: pd.Series, windows: tuple[int, ...] = (50, 200)) -> dict:
    """Simple moving averages of the last closes and the price's % distance from each.

    If both 50 and 200 are available, `trend` reports whether the 50-day is above
    ("50_above_200", often called a golden-cross state) or below the 200-day.
    """
    s = clean(close)
    last = float(s.iloc[-1]) if len(s) else None
    out: dict = {}
    values: dict[int, float] = {}
    for w in windows:
        if len(s) >= w:
            ma = float(s.iloc[-w:].mean())
            values[w] = ma
            out[f"sma_{w}"] = round(ma, 2)
            out[f"pct_from_sma_{w}"] = _pct(last / ma - 1)
        else:
            out[f"sma_{w}"] = None
            out[f"pct_from_sma_{w}"] = None
    if 50 in values and 200 in values:
        out["trend"] = "50_above_200" if values[50] > values[200] else "50_below_200"
    else:
        out["trend"] = None
    return out


def relative_return(stock: pd.Series, bench: pd.Series, period: str) -> dict:
    """Stock vs benchmark % return over `period`, using only dates both traded."""
    a, b = clean(stock), clean(bench)
    common = a.index.intersection(b.index)
    a, b = a.loc[common], b.loc[common]
    sr, br = period_return(a, period), period_return(b, period)
    excess = None if sr is None or br is None else round(sr - br, 2)
    return {"stock_pct": sr, "benchmark_pct": br, "excess_pct": excess}


def cagr(close: pd.Series, years: int) -> float | None:
    """Compound annual growth rate over the last `years`, in %, or None."""
    s = clean(close)
    if len(s) < 2:
        return None
    last = s.index[-1]
    target = last - pd.DateOffset(years=years)
    if target < s.index[0]:
        return None
    start_date = s.index[s.index <= target][-1]
    elapsed = (last - start_date).days / 365.25
    if elapsed <= 0:
        return None
    return _pct((float(s.iloc[-1]) / float(s.loc[start_date])) ** (1 / elapsed) - 1)


def convert_currency(prices: pd.Series, fx_local_per_target: pd.Series) -> pd.Series:
    """Convert prices into another currency.

    fx_local_per_target is how many units of the price's currency buy one unit of
    the target, e.g. yfinance "INR=X" (INR per USD) to turn INR prices into USD.
    FX is forward-filled onto the price dates, since FX and stock holidays differ.
    """
    p, fx = clean(prices), clean(fx_local_per_target)
    fx_on_p = fx.reindex(fx.index.union(p.index)).ffill().reindex(p.index)
    return (p / fx_on_p).dropna()


def fx_adjusted_return(
    prices: pd.Series, fx_local_per_target: pd.Series, period: str
) -> float | None:
    """% return over `period` as seen by an investor in the target currency."""
    return period_return(convert_currency(prices, fx_local_per_target), period)
