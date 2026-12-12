---
name: compare-stocks
description: Compare two to five stocks on performance, risk and valuation, including across Indian and US markets.
---
Goal: a fair side-by-side comparison, built only from tool numbers.

Steps:
1. If any name isn't a symbol, search_ticker first.
2. compare_returns with all tickers and the period the user asked for (default 1y). It gives return, volatility, max drawdown, benchmarks, and currency-converted returns when markets differ.
3. get_fundamentals for each stock (P/E, P/B, margins, ROE, debt, dividend yield, market cap).
4. If any of them is on the user's watchlist, search_notes for that ticker to recall their thesis.

Answer format:
- A markdown table: one column per stock; rows for return (period), volatility, max drawdown, P/E, ROE, profit margin, debt/equity, dividend yield, market cap. Write "n/a" for nulls.
- 3-5 bullets: who led and why it might matter (growth vs valuation, risk taken for the return, balance-sheet strength).
- Benchmarks: one line on how each did against its market/sector benchmark.
- Cross-market: compare percentage returns, mention the currency effect from return_in_usd_pct / return_in_inr_pct, and never compare raw prices across currencies.
- If a stock has also_listed_as, mention the other listing once.
- If relevant, one line relating the result to the user's thesis.
- End with "Not financial advice." Don't name a "winner" to buy.
