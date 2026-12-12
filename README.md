# Shirabe

A CLI research agent for an Indian (NSE/BSE) and US stock watchlist, built on Gemini. It explains price moves, compares stocks and keeps a journal of your investment theses.

Analysis only. Not financial advice, and it never trades.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # creates .venv with Python 3.12 and all dependencies
cp .env.example .env     # then add your GEMINI_API_KEY and model names
```

## Run

```bash
uv run main.py
```

Ask about any NSE, BSE or US stock, or ask it to keep a watchlist, notes and preferences.
Commands: `/help`, `/watchlist`, `/notes [ticker or question]`, `/prefs`, `/plan`, `/reindex`, `/usage`, `/trace`, `/clear`, `/quit`.
Your watchlist, notes, preferences and a market-data cache live in `data/agent.db`.
Each session's events are logged to `data/traces/<timestamp>.jsonl`.

To check market data without an API key:

```bash
uv run python -m agent.market INFY
```

## Evals

```bash
uv run python -m evals.run              # all cases, real Gemini calls, frozen market data
uv run python -m evals.run --tag memory # a subset
uv run python -m evals.record           # re-record the market snapshot (no API key)
uv run python -m evals.retrieval        # notes search quality: recall@3, MRR (2 embedding calls)
```

Cases live in `evals/cases.yaml`. Each run is checked in code (tools called, symbols
resolved, no unwanted memory writes, every number in the answer traceable to a tool
result) and saved to `evals/results/`.

## Development

```bash
uv run pytest            # offline test suite
uv run ruff check .      # lint
uv run ruff format .     # format
```
