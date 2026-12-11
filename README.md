# Shirabe

A CLI research agent for an Indian (NSE/BSE) and US stock watchlist, built on Gemini. It explains price moves, compares stocks and keeps a journal of your investment theses.

Analysis only. Not financial advice, and it never trades.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv sync                  # creates .venv with Python 3.12 and all dependencies
cp .env.example .env     # then add your GEMINI_API_KEY and model names
```

## Development

```bash
uv run pytest            # offline test suite
uv run ruff check .      # lint
uv run ruff format .     # format
```
