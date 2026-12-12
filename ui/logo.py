"""The 3D "SHIRABE" wordmark.

Block letters in the "ANSI Shadow" style: solid faces drawn with full blocks and
a box-drawing shadow below and to the right. Faces get a top-to-bottom colour
gradient and the shadow a dim tone, which reads as depth in the terminal.
"""

from __future__ import annotations

from rich.text import Text

GLYPHS: dict[str, list[str]] = {
    "S": ["███████╗", "██╔════╝", "███████╗", "╚════██║", "███████║", "╚══════╝"],
    "H": ["██╗  ██╗", "██║  ██║", "███████║", "██╔══██║", "██║  ██║", "╚═╝  ╚═╝"],
    "I": ["██╗", "██║", "██║", "██║", "██║", "╚═╝"],
    "R": ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔══██╗", "██║  ██║", "╚═╝  ╚═╝"],
    "A": [" █████╗ ", "██╔══██╗", "███████║", "██╔══██║", "██║  ██║", "╚═╝  ╚═╝"],
    "B": ["██████╗ ", "██╔══██╗", "██████╔╝", "██╔══██╗", "██████╔╝", "╚═════╝ "],
    "E": ["███████╗", "██╔════╝", "█████╗  ", "██╔══╝  ", "███████╗", "╚══════╝"],
}

WORD = "SHIRABE"
# face colours, top row to bottom row: light teal down to deep blue
GRADIENT = ["#7ee8fa", "#5fd3f3", "#45b8ea", "#3a9ad9", "#3a7bc8", "#3b5fb0"]
SHADOW = "#3b4a6b"
TAGLINE = "調べ  ·  stock research for NSE, BSE and US markets"


def logo_lines(word: str = WORD) -> list[str]:
    rows = len(next(iter(GLYPHS.values())))
    return ["".join(GLYPHS[ch][r] for ch in word) for r in range(rows)]


def logo_text(word: str = WORD, tagline: bool = True) -> Text:
    """The wordmark as styled rich Text."""
    out = Text(no_wrap=True)
    for r, line in enumerate(logo_lines(word)):
        face = GRADIENT[min(r, len(GRADIENT) - 1)]
        for ch in line:
            if ch == "█":
                out.append(ch, style=f"bold {face}")
            elif ch == " ":
                out.append(ch)
            else:
                out.append(ch, style=SHADOW)
        out.append("\n")
    if tagline:
        out.append(TAGLINE, style="italic #8a9bb8")
    else:
        out.rstrip()
    return out


def logo_width(word: str = WORD) -> int:
    return max(len(line) for line in logo_lines(word))
