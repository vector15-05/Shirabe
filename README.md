# Shirabe

A command-line research agent for Indian (NSE/BSE) and US stocks. It answers questions about prices, moves, comparisons and your own investment theses from live market data. All calculations happen in code, never in the model.

Built on Google Gemini (free tier) with a hand-written agent harness. No agent framework, no vector database.

> Analysis only. Not financial advice. It never places trades.

## Features

- Quotes, returns, volatility, drawdowns and benchmark comparisons for NSE, BSE and US stocks and indices
- Company-name lookup, with INR equivalents shown next to USD prices
- A watchlist with a thesis per stock, plus preferences and notes, stored locally in SQLite
- Semantic search over your notes
- Playbooks for explaining a move, comparing stocks, checking a thesis and a weekly recap

## How it's built

| Concept | Implementation | Code |
|---|---|---|
| Harness | Manual tool loop with a step cap, result size limits, errors returned to the model, retries and usage tracking | `agent/harness.py`, `agent/llm.py` |
| Memory | Watchlist, theses, preferences, notes and a market-data cache in SQLite | `agent/memory.py` |
| RAG | Notes embedded once and searched by cosine similarity with numpy | `agent/rag.py` |
| Planning | A cheap model writes a JSON plan each turn, which the main model follows | `agent/planner.py` |
| Context | System prompt built from budgeted, trimmable parts | `agent/context.py` |
| Skills | Markdown playbooks loaded on demand | `agent/skills.py`, `skills/` |

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a Google AI Studio API key. Market data (yfinance, Google News RSS) needs no key.

```bash
uv sync
cp .env.example .env   # add GEMINI_API_KEY and model names
uv run main.py          # chat-style CLI
uv run main.py --tui    # full-screen terminal UI (Textual)
```

The TUI adds a watchlist sidebar with live prices and keyboard shortcuts: Ctrl+R refreshes prices, Ctrl+L clears the chat, Ctrl+B toggles the sidebar and Ctrl+Q quits.

In either interface, type a question, or use one of these commands:

| Command | Does |
|---|---|
| `/watchlist` | shows your watchlist with prices |
| `/notes` | lists or searches your notes |
| `/prefs` | shows your saved preferences |
| `/plan` | shows the plan for the last question |
| `/usage` | shows token and quota use |
| `/trace` | shows the last answer step by step |
| `/reindex` | re-embeds your notes |
| `/clear` | forgets the conversation |
| `/quit` | exits |

## Evaluation

```bash
uv run pytest                                      # offline tests, no API key
uv run python -m evals.run                         # 26 agent cases on frozen market data
uv run python -m evals.retrieval                   # notes search quality
uv run python -m evals.run --ablate planner,skills # compare with concepts switched off
```

Agent evals check tool use, memory writes and absence of advice. They also check that every number in an answer traces back to a tool result.

## Limitations

- yfinance is unofficial and may break or rate-limit.
- Exchange holidays are not modelled.
- Fundamentals for Indian stocks are sometimes incomplete.
