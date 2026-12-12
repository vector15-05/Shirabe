---
name: weekly-recap
description: Summarize how the user's watchlist did over the past week, with the biggest movers and the news behind them.
---
Goal: a short weekly digest of the user's watchlist, cheap in tool calls.

Steps:
1. get_watchlist with with_prices=true. If the watchlist is empty, say so and suggest adding stocks. Stop.
2. compare_returns with up to 5 watchlist tickers and period "1w" (pick those with the largest absolute day change if there are more than 5, and say which were left out). This gives each stock's week return and the benchmarks.
3. For the biggest gainer and the biggest loser (by 1w return), get_news (limit 3).
4. Optionally search_notes for the biggest mover's ticker to relate the move to the user's thesis.

Answer format:
- Heading: "Week to <as_of date>".
- A table: stock | 1w return | vs benchmark | thesis (short).
- "Biggest movers": the top gainer and top loser, each with 1-2 headline-based possible reasons (source + date).
- "Markets": one line each for Nifty 50 / S&P 500 from the benchmarks, if present.
- "Thesis watch": any mover whose news touches the user's thesis.
- Keep it under ~200 words plus the table. End with "Not financial advice."
