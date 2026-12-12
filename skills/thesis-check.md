---
name: thesis-check
description: Check whether the user's reason for owning or watching a stock still holds, against current data and news.
---
Goal: test the user's own thesis, point by point, against evidence. Be honest in both directions.

Steps:
1. get_watchlist with the ticker: the current thesis, when it was set, and previous theses.
2. search_notes with the ticker (and a short query about the thesis) for related notes.
   If there is no thesis and no notes, say so and ask the user what their reason is. Stop there.
3. Split the thesis into 1-4 concrete claims (e.g. "cheaper than peers on P/E", "margins will expand", "deposit growth will recover").
4. Gather evidence for each claim:
   - valuation or quality claims: get_fundamentals (and compare_returns with a peer if the claim is relative)
   - performance or momentum claims: price_stats
   - business or event claims: get_news
5. Only use numbers from these tools.

Answer format:
- The thesis, quoted, with the date it was set.
- A table: claim | evidence (numbers + dates) | status: supported / weakened / unclear.
- "What changed since you wrote it": 1-3 bullets, including any change in their own notes.
- "What to watch": 1-3 observable signals that would confirm or break the thesis.
- Overall: "still holds", "partly holds" or "under pressure", with one sentence why.
- Never say buy, sell or hold. End with "Not financial advice."
