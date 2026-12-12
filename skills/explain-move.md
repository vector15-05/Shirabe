---
name: explain-move
description: Explain why a stock or index moved (today, this week, or over a period), separating market, sector and company-specific causes.
---
Goal: explain a price move without guessing. Separate how much was the whole market, how much the sector, and how much the company.

Steps:
1. get_quote for the stock: the move, its date and whether the market is open.
2. price_stats for the stock: returns over 1w/1m and vs_benchmarks (broad + sector excess returns). This tells you whether the move is market-wide or stock-specific.
3. get_news for the stock (limit 5). Look for earnings, guidance, deals, analyst rating changes, regulation, management news in the last few days.
4. If the stock is on the user's watchlist, call search_notes with the ticker to see their thesis and notes.

Answer format:
- One line: what moved, by how much, as of when (currency + date).
- "Market vs stock": compare with the broad and sector benchmark returns from price_stats. If the benchmarks moved similarly, say the move looks market/sector-driven.
- "Possible reasons": 1-3 bullets from headlines, each naming the source and date. Say "possible" or "reported"; never state a cause as certain.
- If nothing in the news explains it, say so plainly.
- If on the watchlist: one line on whether this news touches their thesis.
- End with "Not financial advice."

Don't: invent catalysts, quote prices not returned by tools, or predict the next move.
