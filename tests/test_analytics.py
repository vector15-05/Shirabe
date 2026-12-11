import math

import numpy as np
import pandas as pd
import pytest

from agent import analytics as a


def series(values, start="2024-01-01", freq="B", tz=None) -> pd.Series:
    idx = pd.date_range(start, periods=len(values), freq=freq, tz=tz)
    return pd.Series(values, index=idx, dtype="float64")


def compounding(n: int, daily: float = 0.01, start="2024-01-01") -> pd.Series:
    return series([100 * (1 + daily) ** i for i in range(n)], start=start)


# --- clean -----------------------------------------------------------------


def test_clean_drops_bad_values_sorts_and_strips_tz():
    s = pd.Series(
        [3.0, np.nan, 1.0, -5.0, 2.0, 2.5],
        index=pd.DatetimeIndex(
            ["2024-01-05", "2024-01-04", "2024-01-02", "2024-01-03", "2024-01-03", "2024-01-03"]
        ).tz_localize("Asia/Kolkata"),
    )
    out = a.clean(s)
    assert out.index.tz is None
    assert list(out.index.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03", "2024-01-05"]
    # duplicate dates keep the last valid value
    assert list(out) == [1.0, 2.5, 3.0]


# --- period returns ------------------------------------------------------------


def test_1d_and_1w_on_compounding_series():
    s = compounding(30)
    assert a.period_return(s, "1d") == 1.0
    # business days: one calendar week back is exactly 5 closes back
    assert a.period_return(s, "1w") == round((1.01**5 - 1) * 100, 2)


def test_calendar_period_uses_last_close_on_or_before_target():
    # daily calendar series, 1 Jan -> 15 Mar 2024; 1m back from 15 Mar is 15 Feb
    s = series(range(1, 76), start="2024-01-01", freq="D")
    feb15 = s.loc["2024-02-15"]
    assert a.period_return(s, "1m") == round((75 / feb15 - 1) * 100, 2)
    # remove 15 Feb: falls back to 14 Feb
    s2 = s.drop(pd.Timestamp("2024-02-15"))
    assert a.period_return(s2, "1m") == round((75 / s.loc["2024-02-14"] - 1) * 100, 2)


def test_ytd_uses_previous_year_last_close():
    s = series([100.0, 110.0, 121.0], start="2024-12-30", freq="D")  # 30, 31 Dec, 1 Jan
    assert a.period_return(s, "ytd") == 10.0


def test_insufficient_history_returns_none():
    s = compounding(10)
    assert a.period_return(s, "1y") is None
    assert a.period_return(s, "ytd") is None  # starts in Jan 2024, no 2023 close
    assert a.period_return(series([100.0]), "1d") is None
    rets = a.period_returns(s)
    assert set(rets) == set(a.PERIODS)
    assert rets["1d"] == 1.0 and rets["5y"] is None


def test_unknown_period_raises():
    with pytest.raises(ValueError, match="unknown period"):
        a.period_return(compounding(5), "2w")


# --- volatility ----------------------------------------------------------------


def test_volatility_flat_is_zero_and_constant_growth_is_zero():
    assert a.annualized_volatility(series([100.0] * 30)) == 0.0
    assert a.annualized_volatility(compounding(30)) == 0.0


def test_volatility_matches_formula():
    s = series([100, 102, 99, 101, 105, 103])
    rets = np.log(s).diff().dropna()
    expected = round(rets.std(ddof=1) * math.sqrt(252) * 100, 2)
    assert a.annualized_volatility(s) == expected


def test_volatility_window_and_too_short():
    s = series([100, 200, 100, 101, 102, 103, 104])
    assert a.annualized_volatility(s, window=3) < a.annualized_volatility(s)
    assert a.annualized_volatility(series([100, 101])) is None


# --- drawdown ---------------------------------------------------------------------


def test_drawdown_recovered():
    s = series([100, 90, 80, 100, 120])
    dd = a.max_drawdown(s)
    assert dd["max_drawdown_pct"] == -20.0
    assert dd["peak_date"] == "2024-01-01"
    assert dd["trough_date"] == "2024-01-03"
    assert dd["recovered"] is True
    assert dd["current_drawdown_pct"] == 0.0


def test_drawdown_not_recovered_and_current():
    s = series([100, 150, 90, 120])
    dd = a.max_drawdown(s)
    assert dd["max_drawdown_pct"] == -40.0
    assert dd["peak_date"] == "2024-01-02"
    assert dd["recovered"] is False
    assert dd["current_drawdown_pct"] == -20.0


def test_drawdown_monotonic_rise_and_too_short():
    dd = a.max_drawdown(compounding(10))
    assert dd["max_drawdown_pct"] == 0.0 and dd["peak_date"] is None
    assert a.max_drawdown(series([100.0]))["max_drawdown_pct"] is None


# --- moving averages -------------------------------------------------------------


def test_moving_averages_values_and_trend():
    s = series(range(1, 201))  # 1..200, rising
    ma = a.moving_averages(s)
    assert ma["sma_50"] == 175.5  # mean of 151..200
    assert ma["sma_200"] == 100.5
    assert ma["pct_from_sma_50"] == round((200 / 175.5 - 1) * 100, 2)
    assert ma["trend"] == "50_above_200"
    falling = series(range(200, 0, -1))
    assert a.moving_averages(falling)["trend"] == "50_below_200"


def test_moving_averages_short_history():
    ma = a.moving_averages(series(range(1, 61)))
    assert ma["sma_50"] is not None
    assert ma["sma_200"] is None and ma["trend"] is None


# --- relative return --------------------------------------------------------------


def test_relative_return_uses_common_dates():
    stock = series([100, 110, 121], start="2024-01-01", freq="D")
    bench = series([100, 999, 105], start="2024-01-01", freq="D")
    bench = bench.drop(pd.Timestamp("2024-01-02"))  # bench missing the middle day
    rel = a.relative_return(stock, bench, "1d")
    # on common dates (1 Jan, 3 Jan) the stock went 100 -> 121, bench 100 -> 105
    assert rel == {"stock_pct": 21.0, "benchmark_pct": 5.0, "excess_pct": 16.0}


def test_relative_return_aligns_different_timezones():
    stock = series([100, 110], start="2024-01-01", freq="D", tz="Asia/Kolkata")
    bench = series([100, 105], start="2024-01-01", freq="D", tz="America/New_York")
    assert a.relative_return(stock, bench, "1d")["excess_pct"] == 5.0


def test_relative_return_none_when_short():
    rel = a.relative_return(compounding(5), compounding(5), "1y")
    assert rel == {"stock_pct": None, "benchmark_pct": None, "excess_pct": None}


# --- cagr -------------------------------------------------------------------------


def test_cagr_doubling_in_two_years():
    s = series([100.0, 141.42, 200.0], start="2022-01-01", freq="365D")
    # 2022-01-01 -> 2024-01-01 is 730 days; 3y needs more history
    assert a.cagr(s, 2) == pytest.approx(round((2 ** (365.25 / 730) - 1) * 100, 2))
    assert a.cagr(s, 3) is None


# --- currency ---------------------------------------------------------------------


def test_fx_adjusted_return_with_ffilled_rates():
    # stock +10% in INR; INR weakens from 80 to 88 per USD -> 0% in USD
    prices = series([100.0, 105.0, 110.0], start="2024-01-01", freq="D")
    fx = series([80.0, 88.0], start="2024-01-01", freq="2D")  # no rate on 2 Jan
    usd = a.convert_currency(prices, fx)
    assert usd.iloc[1] == pytest.approx(105 / 80)  # 2 Jan uses 1 Jan rate
    assert a.fx_adjusted_return(prices, fx, "1d") == pytest.approx(
        round((110 / 88) / (105 / 80) * 100 - 100, 2)
    )
    assert a.period_return(usd, "1w") is None
    full = a.period_return(usd.iloc[[0, -1]], "1d")
    assert full == 0.0


# --- window -----------------------------------------------------------------------


def test_window_starts_at_period_start_close():
    s = series(range(1, 76), start="2024-01-01", freq="D")
    w = a.window(s, "1m")
    assert w.index[0] == pd.Timestamp("2024-02-15") and w.index[-1] == s.index[-1]
    assert a.period_return(w, "1m") == a.period_return(s, "1m")
    assert len(a.window(s, "1d")) == 2
    assert a.window(s, "1y") is None
