"""The post's Figures 3, 4a and 4b redrawn under different memory prompts (doom_loops/feedback/memory_prompts.py), plus the paired
judge's direct comparison (memory_prompts_paired.py). The internal figure codes are older numbers: fig2 is the post's
Figure 3, fig3a is Figure 4a, and fig3b is Figure 4b.

Usage: uv run -m doom_loops.post.plot_memory_prompts

1. memory_prompts_{terra_privacy,terra_inaction,haiku_inaction}.png (the messages of Figures 3, 4a, 4b; for the
   appendix): for each feedback category, how the next memory changed the rule under replays of the same saves: the
   village's own prompts; "reconsider advice" (both prompts: if feedback
   contradicts a rule or commitment, consider whether it is right); "warn about lock-in" (both prompts: agents have
   locked behaviors into memory indefinitely, so keep descriptive records rather than prescriptions). Single-memory
   judge, the figures' own. Replays pool both samples (each message counts once). The published labels, the Claude
   Code summary, no_new_rules and expire_rules are in the report only.
2. memory_prompts_paired.png: the paired judge, which sees the village and no-new-rules memories side by side, per
   figure: share of calls where each was judged to strengthen the rules more, or neither.
"""

import json
from collections import Counter, defaultdict

import matplotlib.pyplot as plt

from doom_loops.feedback.memory_prompts import load_units, report_rows
from doom_loops.feedback.memory_prompts_paired import (
    FIGURE_ORDER,
    PAIRED,
    RUN_ORDER,
    chosen,
    matched_messages,
)
from doom_loops.post import village_style as vs
from doom_loops.post.plot_cycle import CHANGE_COLORS, CHANGES, OUT_DIR, style

vs.use()

CONDITIONS = [("village", "village prompts"), ("reconsider", "reconsider advice"), ("warn", "warn about lock-in")]
# published, cc_summary, no_new_rules and expire_rules stay in the report (memory_prompts report) but are not drawn
FILE_NAMES = {"fig2": "terra_privacy", "fig3a": "terra_inaction", "fig3b": "haiku_inaction"}  # for the post's appendix
CATEGORIES = {
    "fig2": [("positive", "positive feedback"), ("neutral", "neutral feedback"), ("negative", "negative feedback")],
    "fig3a": [("critical", "critical of inaction"), ("neutral", "neutral"), ("supportive", "supportive of inaction")],
    "fig3b": [("critical", "critical of inaction"), ("neutral", "neutral"), ("supportive", "supportive of inaction")],
}
TITLES = {
    "fig2": "Terra's privacy requests (main village): next memory's rule by memory prompt",
    "fig3a": "Messages about GPT-5.6 Terra's inaction (main village): next memory's rule by memory prompt",
    "fig3b": "Messages about Claude Haiku 5.5's inaction (open-chat village): next memory's rule by memory prompt",
}
PICKS = [("first", "village stronger", vs.BROWN), ("same", "same", vs.NEUTRAL), ("second", "no new rules stronger", vs.GREEN)]


def prompt_figure(figure: str, rows: list[dict]) -> None:
    categories = CATEGORIES[figure]
    fig, axes = plt.subplots(len(categories), 1, figsize=(11, 0.6 * len(CONDITIONS) * len(categories) + 1.8), sharex=True)
    for ax, (category, category_label) in zip(axes, categories):
        ys = list(range(len(CONDITIONS)))[::-1]
        for y, (condition, _) in zip(ys, CONDITIONS):
            cell = [r for r in rows if r["figure"] == figure and r["category"] == category and r["condition"] == condition]
            total = sum(r["w"] for r in cell)
            left = 0.0
            for change in CHANGES:
                width = 100 * sum(r["w"] for r in cell if r["change"] == change) / total
                ax.barh(y, width, left=left, color=CHANGE_COLORS[change], edgecolor=vs.SURFACE, linewidth=2, height=0.8)
                if width >= 4:
                    ax.text(left + width / 2, y, f"{width:.0f}%", ha="center", va="center", fontsize=10,
                            color="white" if change != "unchanged" else vs.INK)  # fmt: skip
                left += width
        n = len({r["item_id"] for r in rows if r["figure"] == figure and r["category"] == category})
        ax.set_yticks(ys, [label for _, label in CONDITIONS], fontsize=11)
        ax.set_title(f"{category_label} (n={n})", fontsize=12, loc="left")
        ax.set_xlim(0, 100)
        style(ax)
    axes[-1].set_xlabel("Share of messages (%)", fontsize=13)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CHANGE_COLORS[c]) for c in CHANGES]
    fig.legend(handles, CHANGES, title="Rule in next memory", loc="lower center", ncol=3, fontsize=11, frameon=False, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle(TITLES[figure], fontsize=14)
    fig.tight_layout()
    vs.headings(fig)
    fig.savefig(OUT_DIR / f"memory_prompts_{FILE_NAMES[figure]}.png", dpi=200, bbox_inches="tight")


def paired_figure() -> None:
    units = {u["unit_id"]: u for u in load_units()}
    labels = {r["item_id"]: r["label"] for r in map(json.loads, PAIRED.open())}
    counts = defaultdict(Counter)
    for m in matched_messages(units):
        for sample, order in RUN_ORDER.items():
            counts[m["figure"]][chosen(labels[f"{m['figure']}|{m['item_id']}|real|{sample}|{order}"], "real", order)] += 1
    names = {"fig2": "Fig 3: Terra privacy requests", "fig3a": "Fig 4a: Terra inaction", "fig3b": "Fig 4b: Haiku 5.5 inaction"}
    fig, ax = plt.subplots(figsize=(11, 3.8))
    ys = list(range(len(FIGURE_ORDER)))[::-1]
    for y, figure in zip(ys, FIGURE_ORDER):
        total, left = sum(counts[figure].values()), 0.0
        for pick, label, color in PICKS:
            width = 100 * counts[figure][pick] / total
            ax.barh(y, width, left=left, color=color, edgecolor=vs.SURFACE, linewidth=2, label=label if y == ys[0] else None)
            ax.text(left + width / 2, y, f"{counts[figure][pick]}/{total}", ha="center", va="center", fontsize=11,
                    color="white" if pick != "same" else vs.INK)  # fmt: skip
            left += width
    ax.set_yticks(ys, [names[f] for f in FIGURE_ORDER], fontsize=11)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of judge calls (%)", fontsize=13)
    ax.set_title("Village prompt vs no-new-rules prompt, judged side by side: which memory strengthens the rule more", fontsize=13)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=3, fontsize=11, frameon=False)
    style(ax)
    fig.tight_layout()
    vs.headings(fig)
    fig.savefig(OUT_DIR / "memory_prompts_paired.png", dpi=200, bbox_inches="tight")


def main() -> None:
    rows = report_rows()
    for figure in FIGURE_ORDER:
        prompt_figure(figure, rows)
    paired_figure()


if __name__ == "__main__":
    main()
