import asyncio

from textual.widgets import DataTable, Input, RichLog, Static

from agent.app import build_app
from agent.config import load_settings
from agent.llm import FakeLLM
from agent.market import MarketData
from agent.memory import Memory
from tests.fakes import Clock, FakeFetcher, frame
from ui.logo import GLYPHS, WORD, logo_lines, logo_text, logo_width
from ui.tui import ShirabeTUI

PRICES = {s: frame([100, 101, 102]) for s in ["TCS.NS", "AAPL"]}
PRICES["INR=X"] = frame([90.0, 90.0])
INFOS = {"TCS.NS": {"longName": "Tata Consultancy Services"}, "AAPL": {"longName": "Apple Inc."}}


def make_app(tmp_path, script, watchlist=("TCS",)):
    env = tmp_path / ".env"
    env.write_text(
        f"GEMINI_API_KEY=x\nMODEL_MAIN=fake-flash\nDATA_DIR={tmp_path}\n"
        "PLANNER_ENABLED=false\nRAG_ENABLED=false\n"
    )
    settings = load_settings(env, use_os_env=False)
    clock = Clock()
    memory = Memory(":memory:", now=clock)
    market = MarketData(FakeFetcher(prices=dict(PRICES), infos=INFOS), now=clock, cache=memory)
    shirabe = build_app(settings, llm=FakeLLM(script), market=market, memory=memory)
    for t in watchlist:
        shirabe.registry.execute("add_to_watchlist", {"ticker": t, "thesis": "steady"})
    return shirabe


def log_text(app) -> str:
    return "\n".join(strip.text for strip in app.query_one("#log", RichLog).lines)


def run(coro):
    return asyncio.run(coro)


# --- logo ------------------------------------------------------------------------------------


def test_logo_rows_align_and_spell_the_word():
    lines = logo_lines()
    assert len(lines) == 6 and {len(line) for line in lines} == {logo_width()} == {51}
    assert sum(len(GLYPHS[c][0]) for c in WORD) == 51
    text = logo_text()
    assert "調べ" in text.plain
    # faces are styled differently from the shadow, which is what gives the depth
    styles = {str(span.style) for span in text.spans}
    assert any("bold" in s for s in styles) and "#3b4a6b" in styles


# --- the app ---------------------------------------------------------------------------------


def test_mounts_with_logo_watchlist_and_info(tmp_path):
    shirabe = make_app(tmp_path, [], watchlist=("TCS", "AAPL"))

    async def go():
        app = ShirabeTUI(shirabe)
        async with app.run_test(size=(120, 40)) as pilot:
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.query_one("#logo").display is True
            table = app.query_one("#watchlist", DataTable)
            assert table.row_count == 2
            assert "Watchlist (2)" in str(app.query_one("#sidebar-title", Static).render())
            assert "Ready." in log_text(app) and "fake-flash" in log_text(app)
            assert "model   fake-flash" in str(app.query_one("#info", Static).render())

    run(go())


def test_logo_hidden_on_short_terminals(tmp_path):
    shirabe = make_app(tmp_path, [])

    async def go():
        app = ShirabeTUI(shirabe, refresh_on_mount=False)
        async with app.run_test(size=(100, 24)) as pilot:
            await pilot.pause()
            assert app.query_one("#logo").display is False

    run(go())


def test_question_runs_agent_and_shows_tools_and_answer(tmp_path):
    script = [
        FakeLLM.call(("get_quote", {"ticker": "TCS"}), ("get_quote", {"ticker": "XYZQ"})),
        FakeLLM.reply("**TCS** is at ₹102. Not financial advice."),
    ]
    shirabe = make_app(tmp_path, script)

    async def go():
        app = ShirabeTUI(shirabe, refresh_on_mount=False)
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.click("#prompt")
            await pilot.press(*"how is TCS?")
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            out = log_text(app)
            assert "› how is TCS?" in out
            assert "✓ get_quote(TCS)" in out and "✗ get_quote(XYZQ)" in out
            assert "TCS is at ₹102" in out and "2 steps" in out
            assert app.query_one("#prompt", Input).disabled is False
            assert app.busy is False
            assert len(shirabe.agent.history) == 2

    run(go())


def test_slash_commands_and_quit(tmp_path):
    shirabe = make_app(tmp_path, [])

    async def go():
        app = ShirabeTUI(shirabe, refresh_on_mount=False)
        async with app.run_test(size=(120, 40)) as pilot:
            app.query_one("#prompt", Input).value = "/help"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "/watchlist" in log_text(app) and "/trace" in log_text(app)
            assert "Ctrl+C cancels" not in log_text(app)
            assert "can't be cancelled" in log_text(app)

            app.query_one("#prompt", Input).value = "/watchlist"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert "Watchlist (1)" in log_text(app) and "steady" in log_text(app)

            app.query_one("#prompt", Input).value = "/quit"
            await pilot.press("enter")
            await app.workers.wait_for_complete()
            await pilot.pause()
        assert app.return_code == 0

    run(go())


def test_keybindings(tmp_path):
    shirabe = make_app(tmp_path, [FakeLLM.reply("hi")])

    async def go():
        app = ShirabeTUI(shirabe, refresh_on_mount=False)
        async with app.run_test(size=(120, 40)) as pilot:
            shirabe.agent.run_turn("hello")
            assert len(shirabe.agent.history) == 2
            await pilot.press("ctrl+l")
            assert shirabe.agent.history == []
            await pilot.press("ctrl+b")
            assert app.query_one("#sidebar").display is False
            await pilot.press("ctrl+b")
            assert app.query_one("#sidebar").display is True

    run(go())
