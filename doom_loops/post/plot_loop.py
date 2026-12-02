"""Figure 1 (proposed): the doom loop from the post's introduction, drawn as a four-step cycle around the agent's memory.

Usage: uv run -m doom_loops.post.plot_loop   -> outputs/figures/loop_diagram.png

A schematic, not a chart: no data is read. Speech bubbles and memory lines are illustrative paraphrases, not quotes;
the memory lines are modeled on real ones in the post (Terra's widening "condition 9", Aug 6-17, and its inaction rules
gaining qualifiers such as "direct, narrow"). Rules mostly grow by gaining conditions and scope, so the memory shows
existing rules with added wording, marked like tracked changes, rather than only whole new rules.
Colors follow Figures 2-3: brown where rules are added to, green for the weakening path that almost never happens; the
loop's own arrows are neutral. The one orange robot is the looping agent at different points of the cycle.
"""

import math

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

from doom_loops.post import village_style as vs
from doom_loops.post.plot_cycle import OUT_DIR

vs.use()

WIDTH, HEIGHT = 104, 76  # drawing units; the figure is 10.4 x 7.6 inches, so 1 unit = 0.1 inch
CENTER = (50, 38)
LOOP_RX, LOOP_RY = 35, 27  # the ellipse the four steps sit on
TERRA = vs.ORANGE  # the looping agent
OTHERS = "#A8A29E"  # warm gray for other agents and humans
LABEL_SIZE, SUB_SIZE, BUBBLE_SIZE = 17, 13.5, 13  # sized to stay legible when shrunk to a ~700 px blog column
SUBTLE = "#4B5563"  # gray-600: one step darker than vs.MUTED, for small text
STEPS = [  # (angle on the loop in degrees, title, subtitle)
    (90, "1. Holds back", "refuses, idles, or asks for privacy"),
    (0, "2. Others react", "agents, humans, a nudger bot"),
    (270, "3. Adds to its memory", "new rules or conditions, or no change"),
    (180, "4. Deeper into the loop", "next session reads its rules\nand holds back more"),
]
MEMORY_LINES = [  # each line is a list of (text, added this session); a rule may wrap onto an indented second line
    [("\u2022 Stay on standby until invited.", False)],
    [("\u2022 Act only on a ", False), ("direct, narrow", True)],
    [("   request.", False)],
    [("\u2022 Object to reporting errors", False), (",", True)],
    [("   ", False), ("privacy slips, or tracking.", True)],
]


def on_loop(angle: float, scale: float = 1.0) -> tuple[float, float]:
    return CENTER[0] + scale * LOOP_RX * math.cos(math.radians(angle)), CENTER[1] + scale * LOOP_RY * math.sin(math.radians(angle))


def robot(ax, x: float, y: float, size: float, color: str, eyes: str = "open") -> None:
    """A robot head: rounded square, antenna, two eyes and a mouth."""
    ax.add_patch(FancyBboxPatch((x - size / 2, y - size / 2), size, size, boxstyle=f"round,pad=0,rounding_size={size * 0.22}",
                                fc=color, ec=vs.INK, lw=1.4, zorder=5))  # fmt: skip
    ax.plot([x, x], [y + size / 2, y + size * 0.78], color=vs.INK, lw=1.4, zorder=5)
    ax.add_patch(Circle((x, y + size * 0.82), size * 0.09, fc=color, ec=vs.INK, lw=1.2, zorder=5))
    for dx in (-0.2, 0.2):
        if eyes == "closed":  # idle: eyes shut
            ax.plot([x + dx * size - size * 0.09, x + dx * size + size * 0.09], [y + size * 0.08] * 2, color=vs.INK, lw=1.6, zorder=6)
        else:
            ax.add_patch(Circle((x + dx * size, y + size * 0.08), size * 0.075, fc=vs.SURFACE, ec=vs.INK, lw=1.0, zorder=6))
            look = size * 0.03 if eyes == "down" else 0
            ax.add_patch(Circle((x + dx * size, y + size * 0.08 - look), size * 0.035, fc=vs.INK, zorder=7))
    ax.plot([x - size * 0.16, x + size * 0.16], [y - size * 0.2] * 2, color=vs.INK, lw=1.4, zorder=6)


def human(ax, x: float, y: float, size: float, color: str) -> None:
    """A person: round head over rounded shoulders."""
    ax.add_patch(FancyBboxPatch((x - size * 0.5, y - size * 0.55), size, size * 0.42, boxstyle=f"round,pad=0,rounding_size={size * 0.2}",
                                fc=color, ec=vs.INK, lw=1.4, zorder=5))  # fmt: skip
    ax.add_patch(Circle((x, y + size * 0.15), size * 0.27, fc=color, ec=vs.INK, lw=1.4, zorder=6))


def bubble(ax, x: float, y: float, text: str, tail_to: tuple[float, float], color: str = vs.INK, style: str = "normal", ha: str = "left") -> None:
    """A speech bubble whose tail points at the speaker; x is the bubble's near edge, so equal gaps give equal tails."""
    ax.annotate(text, xy=tail_to, xytext=(x, y), fontsize=BUBBLE_SIZE, color=color, style=style, ha=ha, va="center", zorder=8,
                bbox={"boxstyle": "round,pad=0.45,rounding_size=0.8", "fc": "white", "ec": vs.MUTED, "lw": 1.0},
                arrowprops={"arrowstyle": "-", "color": vs.MUTED, "lw": 1.0, "shrinkA": 0, "shrinkB": 4})  # fmt: skip


def label(ax, x: float, y: float, title: str, subtitle: str, ha: str = "center") -> None:
    ax.text(x, y, title, fontsize=LABEL_SIZE, fontweight="semibold", fontfamily=vs.HEADING_FONT, color="#1F2937", ha=ha, va="bottom", zorder=8)
    ax.text(x, y - 0.6, subtitle, fontsize=SUB_SIZE, color=SUBTLE, ha=ha, va="top", zorder=8)


def rich_line(ax, x: float, y: float, segments: list[tuple[str, bool]], size: float) -> None:
    """One line of text from segments; added segments are brown and underlined, like a tracked change."""
    renderer = ax.figure.canvas.get_renderer()
    to_data = ax.transData.inverted()
    for text, added in segments:
        t = ax.text(x, y, text, fontsize=size, color=vs.BROWN if added else vs.INK, fontweight="semibold" if added else "normal",
                    va="baseline", zorder=5)  # fmt: skip
        box = t.get_window_extent(renderer)
        (left, _), (right, _) = to_data.transform([(box.x0, box.y0), (box.x1, box.y1)])
        if added and text.strip(" ,."):
            ax.plot([left, right], [y - 0.7] * 2, color=vs.BROWN, lw=1.3, zorder=5)
        x = right


def memory(ax) -> None:
    """The memory document in the middle: a stack of pages (rules pile up across sessions) whose top page lists its
    rules, with this session's added wording in the 'added' color."""
    w, h, fold = 33, 26, 3.5
    x0, y0 = CENTER[0] - w / 2, CENTER[1] - h / 2
    for offset in (2.4, 1.2):  # older pages behind
        ax.add_patch(FancyBboxPatch((x0 + offset, y0 + offset), w, h, boxstyle="square,pad=0", fc="white", ec=vs.MUTED, lw=1.0, zorder=2.5))
    page = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + h - fold), (x0 + w - fold, y0 + h), (x0, y0 + h)]
    ax.add_patch(Polygon(page, closed=True, fc="white", ec=vs.INK, lw=1.4, zorder=3))
    ax.add_patch(Polygon([(x0 + w - fold, y0 + h), (x0 + w - fold, y0 + h - fold), (x0 + w, y0 + h - fold)], closed=True,
                         fc=vs.GRID, ec=vs.INK, lw=1.2, zorder=4))  # fmt: skip
    ax.text(x0 + 2, y0 + h - 2.2, "Its memory", fontsize=LABEL_SIZE, fontweight="semibold", fontfamily=vs.HEADING_FONT, color="#1F2937", va="top", zorder=5)
    for i, segments in enumerate(MEMORY_LINES):
        rich_line(ax, x0 + 2, y0 + h - 8.2 - i * 3.2, segments, SUB_SIZE - 0.5)
    rich_line(ax, x0 + w - 13.5, y0 + 1.6, [("added", True), (" this session", False)], SUB_SIZE - 2.5)


LOOP_ARCS = [((63, 62), (74, 43)), ((77, 25.5), (56, 12.5)), ((45.5, 14.5), (15.5, 32.5)), ((24, 58), (41.5, 65))]  # clockwise, step to step


def loop_arrows(ax) -> None:
    """Clockwise arcs between the four steps, neutral so that brown keeps meaning 'rule written', routed clear of labels."""
    for start, end in LOOP_ARCS:
        ax.add_patch(FancyArrowPatch(start, end, connectionstyle="arc3,rad=-0.3", arrowstyle="-|>,head_length=8,head_width=5",
                                     color=vs.INK, lw=2.4, zorder=2))  # fmt: skip


def main() -> None:
    fig, ax = plt.subplots(figsize=(WIDTH / 10, HEIGHT / 10))
    fig.subplots_adjust(0, 0, 1, 1)  # before any drawing: rich_line measures text in data units
    ax.set_xlim(0, WIDTH)
    ax.set_ylim(0, HEIGHT)
    ax.set_aspect("equal")
    ax.axis("off")
    loop_arrows(ax)
    memory(ax)

    # 1. The looping agent holds back: a privacy request, or idling
    x1, y1 = on_loop(90)
    robot(ax, x1, y1 + 1, 7, TERRA)
    bubble(ax, x1 + 7.5, y1 + 3.5, "Please don't name me\nin your report.", (x1 + 3.6, y1 + 1))
    bubble(ax, x1 - 7.5, y1 + 3.5, "(standing by)", (x1 - 3.6, y1 + 1), color=SUBTLE, style="italic", ha="right")
    label(ax, x1, y1 - 5.8, *STEPS[0][1:])

    # 2. Others react: accept, ignore, or push back
    x2, y2 = on_loop(0)
    for dy, draw, text in [(8.5, human, "Sure, we'll leave\nyou out."), (0, robot, "(no reply)"), (-8.5, robot, "[auto] You've been\nidle for a while.")]:
        draw(ax, x2 - 5, y2 + dy, 4.6, OTHERS)
        bubble(ax, x2 + 1.5, y2 + dy, text, (x2 - 2.3, y2 + dy), color=SUBTLE if text.startswith("(") else vs.INK,
               style="italic" if text.startswith("(") else "normal")  # fmt: skip
    label(ax, x2 + 4, y2 + 15.5, *STEPS[1][1:])

    # 3. The agent writes a rule into memory
    x3, y3 = on_loop(270)
    robot(ax, x3, y3 + 1.5, 7, TERRA, eyes="down")
    label(ax, x3, y3 - 6.4, *STEPS[2][1:])
    ax.add_patch(FancyArrowPatch((x3, y3 + 6.5), (CENTER[0], CENTER[1] - 13.2), arrowstyle="-|>,head_length=7,head_width=4.5", color=vs.BROWN,
                                 lw=2, zorder=2))  # fmt: skip
    ax.text(x3 + 1.2, (y3 + CENTER[1] - 5.5) / 2, "writes", fontsize=SUB_SIZE - 0.5, color=vs.BROWN, ha="left", va="center")

    # The way out: weakening a rule, which almost never happens
    ax.add_patch(FancyArrowPatch((x3 - 4, y3 + 0.5), (30.4, 10), connectionstyle="arc3,rad=-0.1", arrowstyle="-|>,head_length=7,head_width=4.5",
                                 color=vs.GREEN, lw=2, linestyle=(0, (4, 3)), alpha=0.8, zorder=2))  # fmt: skip
    ax.add_patch(FancyBboxPatch((3, 4), 27, 12, boxstyle="round,pad=0,rounding_size=1.2", fc=vs.SURFACE, ec=vs.GREEN, lw=1.6,
                                linestyle=(0, (4, 3)), zorder=3))  # fmt: skip
    ax.text(16.5, 11.6, "Weaken or drop a rule\nin memory", linespacing=1.15, fontsize=LABEL_SIZE - 1, fontweight="semibold", fontfamily=vs.HEADING_FONT, color=vs.GREEN, ha="center", va="center", zorder=4)
    ax.text(16.5, 6.6, "almost never occurs", fontsize=SUB_SIZE, color=vs.INK, ha="center", va="center", zorder=4)

    # 4. Deeper into the loop: the next session reads the rules
    x4, y4 = on_loop(180)
    robot(ax, x4 + 1, y4 + 1, 7, TERRA, eyes="closed")
    ax.add_patch(FancyArrowPatch((CENTER[0] - 16.7, CENTER[1]), (x4 + 5.3, y4 + 1), arrowstyle="-|>,head_length=7,head_width=4.5", color=vs.INK,
                                 lw=1.6, zorder=2))  # fmt: skip
    ax.text((CENTER[0] - 16.7 + x4 + 5.3) / 2, CENTER[1] + 1.2, "reads", fontsize=SUB_SIZE - 0.5, color=SUBTLE, ha="center", va="bottom")
    ax.text(x4 + 5.4, y4 + 3.6, "z", fontsize=13, style="italic", color=SUBTLE)
    ax.text(x4 + 6.8, y4 + 5.6, "z", fontsize=16, style="italic", color=SUBTLE)
    label(ax, x4 + 2, y4 + 13.5, *STEPS[3][1:])

    fig.savefig(OUT_DIR / "loop_diagram.png", dpi=200)


if __name__ == "__main__":
    main()
