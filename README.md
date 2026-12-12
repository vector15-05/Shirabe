# Shirabe

A command-line research agent for an Indian (NSE/BSE) and US stock watchlist. Ask it how a stock did, why it moved, how two companies compare, or whether your reason for owning something still holds. It answers from live market data, remembers your watchlist and notes, and shows its work.

Built on Google Gemini (free tier) with a hand-written agent harness: no agent framework, no vector database. It's a learning project that implements six agent-engineering concepts in small, readable modules, each with tests and a way to measure what it contributes.

> Analysis only. Not financial advice. Shirabe never places trades.

What a session looks like (abridged and illustrative, not a recorded run):

```
› Compare INFY and TCS over 1 year
  ◆ plan: compare_returns for INFY.NS and TCS.NS over 1y → get_fundamentals for both  [skill: compare-stocks]
  ✓ load_skill(compare-stocks) 0.0s
  ✓ compare_returns(INFY, TCS · 1y) 0.9s
  ✓ get_fundamentals(INFY.NS) 0.4s
  ✓ get_fundamentals(TCS.NS) 0.3s

  | | INFY.NS | TCS.NS | … a table built only from tool numbers …
  Not financial advice.
  <steps> steps · <calls> LLM calls · <tokens> tokens
```

## What it does

- **Markets:** NSE, BSE and US stocks, ETFs and the main indices.
  - Bare tickers resolve sensibly (`INFY` → `INFY.NS`, and it tells you about the US ADR).
  - Company names are looked up (`Anthropic` → `ANT`).
- **Numbers come from code.** Returns, volatility, drawdowns, moving averages, benchmark-relative returns and currency conversion are computed in pandas. The model only sees small summaries, never raw price history.
- **Rupees next to dollars:** US prices show their INR equivalent at the latest USD/INR rate, e.g. `$121.64 (≈ ₹11,281.62)`.
- **Memory:** a watchlist with your thesis per stock (old theses are kept), preferences, and research notes, all in one local SQLite file.
- **Search your own notes by meaning:** "what did I say about TCS margins?" finds the right note even without matching words.
- **Playbooks** for common jobs: explain a move, compare stocks, check a thesis, weekly recap.
- **Transparency:** see each answer's plan, tool calls, token use, quota left today, and a step-by-step trace.

## The six concepts, and where they live

| Concept | What it does here | Code |
|---|---|---|
| **Harness engineering** | Hand-written tool loop with a step cap and a forced final answer when the cap is hit. Tool results are size-capped, and tool errors go back to the model as data. Also tracks token use per model, keeps tool chatter out of history, and handles quota/rate-limit errors with retries and client-side pacing. | [agent/harness.py](agent/harness.py), [agent/llm.py](agent/llm.py), [agent/tools.py](agent/tools.py) |
| **Memory** | SQLite: watchlist and theses (with history), validated preferences, notes, a market-data cache with market-hours-aware expiry, and daily API usage. Profile and watchlist go into every prompt; notes are fetched on demand. | [agent/memory.py](agent/memory.py), [agent/memory_tools.py](agent/memory_tools.py) |
| **RAG** | Notes and theses are embedded once when saved (Gemini embeddings, 768 dims), stored as float32 BLOBs, and searched with one numpy matrix product, top-3 above a minimum score. Falls back to keywords if embeddings fail. | [agent/rag.py](agent/rag.py) |
| **Planning & reasoning** | Every turn, a cheap model (Flash-Lite) returns a JSON plan via structured output: steps, tickers, best skill. It goes into the main model's prompt as guidance; a failed plan never fails the turn. | [agent/planner.py](agent/planner.py), [prompts/planner.md](prompts/planner.md) |
| **Context engineering** | The system prompt is built from budgeted parts (rules, clock, profile, watchlist, skills, plan). Each part has smaller fallback versions, and parts are trimmed in a fixed order when over budget. It's deterministic and reports each part's size every turn. | [agent/context.py](agent/context.py) |
| **Skill system** | Markdown playbooks with frontmatter. Only a one-line index is in the prompt; `load_skill(name)` pulls the full steps on demand. | [agent/skills.py](agent/skills.py), [skills/](skills/) |

## Architecture

```
you ─► ui/cli.py ─► harness.py ──► planner.py (Flash-Lite: JSON plan, every turn)
                       │   ▲
                       │   └── context.py (budgeted system prompt)
                       ▼
                    llm.py (Flash) ◄──► tools.py (13 tools)
                                          ├─ market.py ─► yfinance / Google News RSS ─► SQLite cache
                                          ├─ analytics.py (pure pandas)
                                          ├─ memory.py + memory_tools.py (SQLite)
                                          ├─ rag.py (embeddings + numpy)
                                          └─ skills.py (skills/*.md)
harness ──events──► ui/render.py (terminal) and trace.py (JSONL log)
```

The harness never prints. It emits events, and the terminal UI, the trace log, the eval runner and the tests all consume those same events.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and a free [Google AI Studio](https://aistudio.google.com) API key. Market data (yfinance, Google News RSS) needs no key.

```bash
uv sync                  # Python 3.12 and dependencies into .venv
cp .env.example .env     # add GEMINI_API_KEY and the three model names
uv run main.py
```

Model names live in `.env` (`MODEL_MAIN`, `MODEL_CHEAP`, `MODEL_EMBED`) because they change often; copy current ones from AI Studio. Optional settings:
- `LLM_MAX_RPM` paces requests to stay under the per-minute limit.
- `DAILY_LIMITS` makes `/usage` show how much of today's quota is left.

**Commands:**

| Command | What it shows or does |
|---|---|
| `/watchlist` | your stocks with live prices |
| `/notes [ticker or question]` | your notes, or a search of them |
| `/prefs` | saved preferences |
| `/plan` | the last plan |
| `/usage` | tokens this session, requests today vs limits, and prompt part sizes |
| `/trace` | timeline of the last answer |
| `/reindex` | re-embed your notes |
| `/clear` | forget the conversation |
| `/quit` | exit |

Your data stays local, in `data/agent.db`; traces go to `data/traces/`.

## Evaluation

Three layers, from free to quota-using:

1. **Offline tests** (`uv run pytest`, ~310 tests, no network or API key). They cover the math against hand-computed series, ticker resolution, cache expiry with a fake clock, and the harness with a scripted fake LLM (step cap, truncation, errors, history). They also cover prompt budgets with 300-stock watchlists, the eval checks themselves, and every eval case replayed end to end with a scripted model.
2. **Agent evals** (`uv run python -m evals.run`): 26 cases across both markets on a **frozen market snapshot** ([evals/fixtures/market.json](evals/fixtures/market.json), with the clock frozen at recording time), so results don't drift with the market. Each answer is checked in code:
   - the right tools and listings were used;
   - the right skill was planned and loaded;
   - nothing was saved to memory unless asked, and saves that were asked for actually landed;
   - no buy/sell advice;
   - **number grounding:** every number in the answer must trace back to a tool result.

   Quota errors are reported as errors, not as model failures.
3. **Retrieval eval** (`uv run python -m evals.retrieval`): 15 notes and 16 labelled queries (two with no right answer). Reports recall@3, MRR and a suggested minimum score, using 2 embedding requests with an on-disk cache.

### Ablations: what each concept buys

```bash
uv run python -m evals.run --tag skills --ablate planner,skills    # a cheap subset (~60 requests)
uv run python -m evals.run --ablate all --yes                      # everything (~1,000 requests)
```

Each variant switches off or reduces one concept and runs the same cases:

| Switch | What changes |
|---|---|
| `planner` | no planning step |
| `rag` | keyword-only note search |
| `skills` | no skills |
| `memory` | no profile or watchlist in the prompt |
| `context` | halved prompt budgets |
| `steps` | step cap 4 instead of 8 |
| `model` | Flash-Lite as the main model |

The runner prints pass-rate and token deltas against the full agent and a per-case matrix, and writes a markdown report to `evals/results/ablation-<timestamp>.md`. The full set is more than a day of free-tier quota, so run it in subsets (by `--tag` or a few switches at a time) across days.

**Results:** _not recorded yet. Paste the table from your latest `ablation-*.md` here, with the model names and date._

| Variant | What's off | Pass rate | Δ pass | Tokens/case | Δ tokens |
|---|---|---|---|---|---|
| baseline | nothing | – | – | – | – |

## Cost

Built to run on the Gemini free tier, where requests per day are the binding limit, not tokens:
- A typical answer is 1 Flash-Lite call (plan) plus 2–4 Flash calls.
- Notes are embedded once, when saved.
- Market data is cached in SQLite (quotes 15 min while the exchange trades, fundamentals 1 day, news 1 hour).
- The system prompt is capped at ~7,000 characters however big the watchlist grows.
- `/usage` tracks requests per model per quota day. Quotas reset at midnight Pacific, which is 13:30 IST.

## Project layout

```
main.py              wires everything and starts the CLI
agent/               harness, llm wrapper, tools, market data, analytics, memory, RAG,
                     planner, context builder, skills, usage metering, trace
ui/                  prompt_toolkit input loop and rich rendering
skills/              the four starter playbooks
prompts/             system rules and planner instructions
evals/               cases, checks, runner, ablations, retrieval eval, market snapshot
tests/               offline test suite
```

## Development

```bash
uv run pytest                          # offline test suite
uv run ruff check . && uv run ruff format .
uv run python -m agent.market INFY     # inspect market data, no API key
uv run python -m evals.record          # re-record the eval market snapshot, no API key
```

## Limitations

- yfinance is unofficial and can break or rate-limit. All access sits behind one module ([agent/market.py](agent/market.py)) with caching.
- Exchange holidays aren't modelled; on a holiday the market status may say "open".
- Yahoo's fundamentals for Indian stocks have gaps. Missing fields are reported as unavailable, and beta is withheld for Indian listings because Yahoo's values there aren't plausible.
- News is headline-level (Google News RSS); explanations of moves are presented as possible reasons, not causes.
