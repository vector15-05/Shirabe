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

Ask about any NSE, BSE or US stock. Commands: `/help`, `/usage`, `/clear`, `/quit`.
Each session's events are logged to `data/traces/<timestamp>.jsonl`.

To check market data without an API key:

```bash
uv run python -m agent.market INFY
```

## Development

```bash
uv run pytest            # offline test suite
uv run ruff check .      # lint
uv run ruff format .     # format
```
