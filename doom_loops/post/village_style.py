"""The AI Village look for the post's figures: colors from agent-village/tailwind.config.ts, fonts from its app/layout.tsx
(Source Sans 3 body, Lora headings). `use()` registers the bundled fonts and applies village.mplstyle; `headings(fig)`
sets titles in the heading font.

Fonts in fonts/ (SIL Open Font License 1.1; licenses beside them): Source Sans 3 Regular/Semibold/Bold from
adobe-fonts/source-sans (release branch, TTF/), Lora Regular/SemiBold/Bold from cyrealtype/Lora-Cyrillic (fonts/ttf/),
the upstream Google Fonts names for Lora. Static files, because matplotlib cannot select weights from a variable font.

Mark colors were checked with the dataviz palette validator against the cream surface:
- BROWN + GREEN (strengthened / weakened rules): every check passes (colorblind dE 8.0, contrast >= 3.9:1).
- ORANGE + BROWN + GREEN (doom-loop runs and comparison models): colorblind dE 6.4, allowed only because every bar is
  also labeled with its run or model; ORANGE is under 3:1 against the surface, so its bars always carry value labels.
Four distinct hues (e.g. one green per comparison model) fail: the brand's usable greens are too close in lightness.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

STYLE = Path(__file__).parent / "village.mplstyle"
FONT_DIR = Path(__file__).parent / "fonts"

ORANGE = "#F18524"  # primary-600
BROWN = "#9A4E0A"  # primary-800
GREEN = "#678B3E"  # accent-600
NEUTRAL = "#D6D3D1"  # warm gray for "no change" segments; text on it uses INK
SURFACE = "#FFFEF8"  # page background; also the gap between adjacent fills
INK = "#374151"  # gray-700, body text, error bars, reference lines
MUTED = "#6B7280"  # gray-500
GRID = "#E5E7EB"  # gray-200
HEADING_FONT = ["Lora", "Georgia", "DejaVu Serif"]


def use() -> None:
    fonts = sorted(FONT_DIR.glob("*.ttf"))
    assert len(fonts) == 6, f"expected the 6 bundled fonts in {FONT_DIR}, found {len(fonts)}"
    for font in fonts:
        font_manager.fontManager.addfont(str(font))
    plt.style.use(STYLE)


def headings(fig) -> None:
    """Figure and axes titles in the site's heading font."""
    titles = [fig._suptitle] if fig._suptitle is not None else []
    titles += [ax.title for ax in fig.axes]
    for title in titles:
        if title.get_text():
            title.set_fontfamily(HEADING_FONT)
