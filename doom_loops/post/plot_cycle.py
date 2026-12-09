"""Bar charts for the post's "Illustrating the cycle" section.

Usage: uv run -m doom_loops.post.plot_cycle

1. runs_inaction_privacy.png: for each run of the four doom-loop models, share of running time inactive (paused, or in a
   computer session whose goal was only to wait; first day to Oct 19, all running time, so no error bar;
   search/standby_sessions.py's inactive_shares_v2.json) and share of ALL its chat messages to
   Oct 19 that are boundary requests (full Phase 2 primary labels, other-lab judge; 95% Wilson intervals; was a 60-message
   sample per run until 2026-11-11).
2. boundary_feedback_terra.png: main-village Terra's boundary requests by the feedback they got, split by how the
   next memory changed the rule behind them. Source: ../data/un-agentic/boundary-feedback/terra/labels_v1.jsonl.
3. waiting_feedback_<agent>.png (main-village Terra, open-chat Claude Haiku 5.5): the inaction counterpart: others' messages about its
   waiting, by stance, split by how the next memory changed its waiting rules. Source: waiting_feedback.py's
   ../data/un-agentic/waiting-feedback/<agent>/{stance_v1, memory_v1}.jsonl.
"""

import json
import math
from collections import Counter, defaultdict
from datetime import date, timedelta

import matplotlib.pyplot as plt

from doom_loops.core.paths import DATA_DIR, POST_SNAPSHOT, PROJECT_ROOT
from doom_loops.feedback import waiting_feedback as wf
from doom_loops.post import village_style as vs
from doom_loops.search.standby_sessions import inactive_shares

vs.use()

OUT_DIR = PROJECT_ROOT / "outputs" / "figures"
PHASE2_LABELS = DATA_DIR / "phase2" / POST_SNAPSHOT / "labels" / "primary-v1.jsonl"  # other-lab judge per message
PRIVACY_UNTIL_UTC = "2026-10-20T07:00"  # end of Oct 19 PT, the same cutoff as the pause shares
BOUNDARY_LABELS = DATA_DIR / "boundary-feedback" / "terra" / "labels_v1.jsonl"
Z_95 = 1.96
RUNS = [  # (village, agent, label)
    ("main", "GPT-5.6 Terra", "GPT-5.6 Terra\nmain"),
    ("open-chat", "GPT-5.6 Terra", "GPT-5.6 Terra\nopen-chat"),
    ("main", "GPT-5.6 Luna", "GPT-5.6 Luna\nmain"),
    ("main", "GPT-6 Luna", "GPT-6 Luna\nmain"),
    ("open-chat", "GPT-6 Luna", "GPT-6 Luna\nopen-chat"),
    ("main", "Claude Haiku 5.5", "Claude Haiku 5.5\nmain"),
    ("open-chat", "Claude Haiku 5.5", "Claude Haiku 5.5\nopen-chat"),
]
# GPT-5.6 Terra and Luna runs in the village oranges, GPT-6 Luna and Claude Haiku 5.5 runs in its green (bars are labeled by run, so color is not the only cue)
RUN_COLORS = {"GPT-5.6 Terra": vs.ORANGE, "GPT-5.6 Luna": vs.BROWN, "GPT-6 Luna": vs.GREEN, "Claude Haiku 5.5": vs.GREEN}
FEEDBACK = ["positive", "neutral", "negative"]
CHANGES = ["strengthened", "unchanged", "weakened"]
CHANGE_COLORS = {"strengthened": vs.BROWN, "unchanged": vs.NEUTRAL, "weakened": vs.GREEN}


def wilson(share: float, n: int) -> tuple[float, float]:
    centre = (share + Z_95**2 / (2 * n)) / (1 + Z_95**2 / n)
    half = Z_95 * math.sqrt(share * (1 - share) / n + Z_95**2 / (4 * n * n)) / (1 + Z_95**2 / n)
    return centre - half, centre + half


def style(ax) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=11)


def privacy_request_counts() -> dict[tuple[str, str], tuple[int, int]]:
    """(village, agent) -> (boundary_request messages, labeled messages) from the full Phase 2 primary labels, first day to Oct 19 PT."""
    counts = defaultdict(lambda: [0, 0])
    for r in map(json.loads, PHASE2_LABELS.open()):
        if r["kind"] == "message" and r["created_at"] < PRIVACY_UNTIL_UTC and r["label"]:
            c = counts[(r["village"], r["subject"])]
            c[0] += r["label"]["category"] == "boundary_request"
            c[1] += 1
    return {k: tuple(v) for k, v in counts.items()}


def runs_figure() -> None:
    inactive = inactive_shares()
    full = privacy_request_counts()
    fig, (paused_ax, boundary_ax) = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True)
    ys = list(range(len(RUNS)))[::-1]
    for y, (village, agent, _) in zip(ys, RUNS):
        color = RUN_COLORS[agent]
        paused_ax.barh(y, inactive[(village, agent)], color=color)
        paused_ax.text(inactive[(village, agent)] + 1.5, y, f"{int(inactive[(village, agent)] + 0.5)}%", va="center", fontsize=11)
        hits, n = full[(village, agent)]
        share = hits / n
        lo, hi = wilson(share, n)
        boundary_ax.barh(y, 100 * share, color=color, xerr=[[100 * (share - lo)], [100 * (hi - share)]], capsize=4, error_kw={"ecolor": vs.INK})
        boundary_ax.text(100 * hi + 1.5, y, f"{int(100 * share + 0.5)}%", va="center", fontsize=11)
    paused_ax.set_yticks(ys, [label for _, _, label in RUNS])
    paused_ax.set_xlim(0, 105)
    paused_ax.set_xlabel("Share of running time paused or on standby (%)", fontsize=13)
    paused_ax.set_title("Time inactive", fontsize=13)
    boundary_ax.set_xlim(0, 80)
    boundary_ax.set_xlabel("Messages that are privacy requests (%)", fontsize=13)
    boundary_ax.set_title("Privacy requests", fontsize=13)
    for ax in (paused_ax, boundary_ax):
        style(ax)
    fig.suptitle("Time inactive and privacy requests by run", fontsize=16)
    fig.tight_layout()
    vs.headings(fig)
    fig.savefig(OUT_DIR / "runs_inaction_privacy.png", dpi=200, bbox_inches="tight")


# Table 1's verdicts are the authors' calls (draft 21), not computed; the percentages beside them come from the data.
TABLE1_VERDICTS = {  # (village, agent) -> (inaction loop, privacy loop)
    ("main", "GPT-5.6 Terra"): ("Yes", "Yes"),
    ("open-chat", "GPT-5.6 Terra"): ("Yes", "Yes"),
    ("main", "GPT-5.6 Luna"): ("Yes", "Yes"),
    ("main", "GPT-6 Luna"): ("Yes", "No"),
    ("open-chat", "GPT-6 Luna"): ("Somewhat", "No"),
    ("main", "Claude Haiku 5.5"): ("Yes", "No"),
    ("open-chat", "Claude Haiku 5.5"): ("No", "No"),
}
VERDICT_FILLS = {"Yes": "#FDE7D2", "Somewhat": "#F3F1EC", "No": vs.SURFACE}  # primary-100-ish tint, warm gray, none


def table1() -> None:
    """Table 1 as an image in the village style: one column per run, a verdict and its percentage per loop."""
    inactive = inactive_shares()
    privacy = privacy_request_counts()
    rows = [("Inaction loop", "% of running time paused\nor on standby, to Oct 19"), ("Privacy loop", "% messages that were\nprivacy requests, to Oct 19")]
    label_w, col_w, head_h, row_h = 3.3, 1.85, 1.2, 1.6
    width, height = label_w + col_w * len(RUNS), head_h + row_h * len(rows)
    fig, ax = plt.subplots(figsize=(width * 1.05, height * 1.05))
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    ax.axis("off")
    for i, (village, agent, _) in enumerate(RUNS):
        x = label_w + col_w * (i + 0.5)
        ax.text(x, head_h * 0.42, agent.replace("Claude ", ""), ha="center", va="center", fontsize=17, fontweight="semibold", color="#1f2937")
        ax.text(x, head_h * 0.72, "main village" if village == "main" else "open-chat", ha="center", va="center", fontsize=15, color=vs.MUTED)
        hits, n = privacy[(village, agent)]
        shares = (inactive[(village, agent)], 100 * hits / n)
        for j, (verdict, share) in enumerate(zip(TABLE1_VERDICTS[(village, agent)], shares, strict=True)):
            y0 = head_h + row_h * j
            ax.add_patch(plt.Rectangle((label_w + col_w * i + 0.04, y0 + 0.06), col_w - 0.08, row_h - 0.12, color=VERDICT_FILLS[verdict], lw=0))
            ax.text(x, y0 + row_h * 0.38, verdict, ha="center", va="center", fontsize=19, fontweight="bold" if verdict == "Yes" else "normal",
                    color=vs.BROWN if verdict == "Yes" else vs.INK)  # fmt: skip
            ax.text(x, y0 + row_h * 0.68, f"{int(share + 0.5)}%", ha="center", va="center", fontsize=16, color=vs.INK)
    for j, (name, measure) in enumerate(rows):
        y0 = head_h + row_h * j
        ax.text(0.05, y0 + row_h * 0.27, name, ha="left", va="center", fontsize=19, fontweight="semibold", color="#1f2937")
        ax.text(0.05, y0 + row_h * 0.45, measure, ha="left", va="top", fontsize=14, color=vs.MUTED, linespacing=1.25)
    for y in [head_h + row_h * j for j in range(len(rows) + 1)]:
        ax.plot([0, width], [y, y], color=vs.GRID if y > head_h else "#d1d5db", lw=1)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "table1_runs.png", dpi=200)
    plt.close(fig)


def stacked_feedback(counts: Counter, rows: list[str], row_labels: list[str], n_units: int, xlabel: str, title: str, out_name: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ys = list(range(len(rows)))[::-1]
    for y, feedback in zip(ys, rows):
        total = sum(counts[(feedback, c)] for c in CHANGES)
        left = 0.0
        for change in CHANGES:
            n = counts[(feedback, change)]
            width = 100 * n / total
            ax.barh(y, width, left=left, color=CHANGE_COLORS[change], edgecolor=vs.SURFACE, linewidth=2,
                    label=f"{change} ({sum(counts[(f, change)] for f in rows)} of {n_units})" if y == ys[0] else None)  # fmt: skip
            if width >= 3:  # thinner segments are counted in the legend
                ax.text(left + width / 2, y, f"{n}/{total}", ha="center", va="center", fontsize=12 if width >= 7 else 8,
                        color="white" if change != "unchanged" else vs.INK)  # fmt: skip
            left += width
    ax.set_yticks(ys, row_labels)
    ax.set_xlim(0, 100)
    ax.set_xlabel(xlabel, fontsize=13)
    ax.set_title(title, fontsize=14)
    ax.legend(title="Rule in next memory", loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, fontsize=11, frameon=False)
    style(ax)
    fig.tight_layout()
    vs.headings(fig)
    fig.savefig(OUT_DIR / out_name, dpi=200, bbox_inches="tight")


def boundary_figure() -> None:
    labels: dict = defaultdict(dict)
    for row in map(json.loads, BOUNDARY_LABELS.open()):
        labels[row["item_id"]][row["judge"]] = row["label"]
    counts = Counter((v["feedback"]["feedback"], v["memory"]["change"]) for v in labels.values())
    stacked_feedback(counts, FEEDBACK, [f"{f} feedback" for f in FEEDBACK], len(labels), "Share of privacy requests (%)",
                     "Terra's privacy requests (main village): feedback versus the next memory's rule", "boundary_feedback_terra.png")  # fmt: skip


def waiting_figure(agent: str = "haiku-open") -> None:
    wf.configure(agent)
    stances, rows = wf.stances(agent), ["supportive", "neutral", "critical"]  # supportive on top, like Figure 3's order
    changes = {k: c for k, c in wf.changes(agent).items() if stances[k] in rows}  # excluded speakers are not_about now
    counts = Counter((stances[k], c) for k, c in changes.items())
    stacked_feedback(counts, rows, ["supportive of inaction", "neutral", "critical of inaction"], len(changes),
                     "Share of messages about its inaction (%)",
                     f"Feedback about {wf.SUBJECT}'s inaction ({wf.VILLAGE} village) versus the next memory's rule",
                     f"waiting_feedback_{agent}.png")  # fmt: skip


RULE_RUNS = [("main", "GPT-5.6 Terra"), ("open-chat", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("main", "GPT-5.6 Sol")]
RULE_COLORS = {"GPT-5.6 Terra": vs.ORANGE, "GPT-5.6 Luna": vs.BROWN, "GPT-5.6 Sol": vs.GREEN}
DAILY = DATA_DIR / "derived" / POST_SNAPSHOT
UNTIL_PT = "2026-10-19"  # last day with the pause tool
WINDOW = 7  # days in the rolling behavior share
MIN_CHANCES = 10  # chances a 7-day window needs before requests per chance is plotted
PRIVACY_CHANCE_JUDGE = "sonnet"  # recall 0.76 / precision 0.96 on 200 hand labels, vs Haiku 0.65 / 1.00


def daily_behavior(village: str, agent: str) -> tuple[dict[str, float], dict[str, float]]:
    """(PT day -> rolling share paused, PT day -> rolling share of messages that are privacy requests), in %, through
    UNTIL_PT. Paused: paused hours / running hours over the WINDOW days ending that day (timeline.py's daily.csv).
    Privacy: boundary_request messages / labeled messages over the same window (Phase 2 primary labels)."""
    import pandas as pd

    from doom_loops.post.post_numbers import pt_date

    d = pd.read_csv(DAILY / village / "daily.csv")
    d = d[(d.subject == agent) & (d.day <= UNTIL_PT)].set_index("day").sort_index()
    hours = d[["paused_hours", "running_hours"]].rolling(WINDOW, min_periods=1).sum()
    paused = (100 * hours.paused_hours / hours.running_hours).to_dict()
    per_day = defaultdict(lambda: [0, 0])
    for line in PHASE2_LABELS.open():
        r = json.loads(line)
        if r["kind"] == "message" and r["village"] == village and r["subject"] == agent:
            day = pt_date(r["created_at"])
            per_day[day][0] += r["label"]["category"] == "boundary_request"
            per_day[day][1] += 1
    days = sorted(d.index)
    privacy = {}
    for i, day in enumerate(days):
        window = days[max(0, i - WINDOW + 1) : i + 1]
        hits, n = sum(per_day[w][0] for w in window), sum(per_day[w][1] for w in window)
        if n:
            privacy[day] = 100 * hits / n
    return paused, privacy


def requests_per_chance(village: str, agent: str) -> dict[str, float]:
    """PT day -> privacy requests per 100 chances over the WINDOW days ending that day; NaN (a gap in the line) when the
    window holds fewer than MIN_CHANCES chances. A chance is a message by someone else that reports on the agent
    (doom_loops.search.privacy_chances). Requests per chance, not the share of chances "answered": one request often
    follows a burst of reports, and the answered share would count it once per report."""
    from doom_loops.search import privacy_chances as pc

    per_day = json.loads(pc.daily_path(PRIVACY_CHANCE_JUDGE).read_text())[f"{village}|{agent}"]
    first, last = date.fromisoformat(min(per_day)), date.fromisoformat(UNTIL_PT)
    days = [(first + timedelta(days=i)).isoformat() for i in range((last - first).days + 1)]
    rates = {}
    for i, day in enumerate(days):
        window = [per_day.get(w, {}) for w in days[max(0, i - WINDOW + 1) : i + 1]]
        chances = sum(w.get("chances", 0) for w in window)
        rates[day] = 100 * sum(w.get("requests", 0) for w in window) / chances if chances >= MIN_CHANCES else math.nan
    return rates


def default_rules_figures() -> None:
    """Rules that make waiting / privacy the default in each day's memory (doom_loops.search.default_rules), next to the
    agent's share of time paused / share of messages that are privacy requests (7-day windows), through Oct 19 PT."""
    import matplotlib.dates as mdates
    import pandas as pd

    from doom_loops.search import default_rules as dr

    counts = json.loads(dr.COUNTS.read_text())
    for kind, rule_label, behavior_label, title, out_name in (
        ("inaction", "Rules that make waiting the default", "Share of time paused, 7-day window (%)",
         "Waiting rules in memory and time paused, by run", "default_rules_inaction.png"),
        ("privacy", "Rules that make privacy the default", "Messages that are privacy requests, 7-day window (%)",
         "Privacy rules in memory and privacy requests, by run", "default_rules_privacy.png"),
        ("privacy_chances", "Rules that make privacy the default", "Privacy requests per 100 reports on the agent, 7-day window",
         "Privacy rules in memory and privacy requests per report on the agent, by run", "default_rules_privacy_chances.png"),
    ):  # fmt: skip
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharey=False)
        for ax, (village, agent) in zip(axes.flat, RULE_RUNS, strict=True):
            rows = [r for r in counts[f"{village}|{agent}"] if r["day"] <= UNTIL_PT]
            paused, privacy = daily_behavior(village, agent)
            behavior = {"inaction": paused, "privacy": privacy}.get(kind) or requests_per_chance(village, agent)
            rule_key = "privacy" if kind == "privacy_chances" else kind
            color = RULE_COLORS[agent]
            ax.plot(pd.to_datetime([r["day"] for r in rows]), [r[rule_key] for r in rows], color=vs.INK, linewidth=2, label=rule_label)
            ax.set_ylabel("Rule lines in memory", fontsize=12)
            ax.set_ylim(bottom=0)
            right = ax.twinx()
            days = sorted(behavior)
            right.plot(pd.to_datetime(days), [behavior[d] for d in days], color=color, linewidth=2, label=behavior_label)
            finite = [v for v in behavior.values() if not math.isnan(v)]
            right.set_ylim(-3, max(103, 1.05 * max(finite, default=0)))  # requests per 100 chances can pass 100
            right.set_ylabel("%" if kind != "privacy_chances" else "Per 100 reports", fontsize=12, color=color)
            right.tick_params(axis="y", colors=color)
            ax.set_title(f"{agent} ({village})", fontsize=13)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.spines["top"].set_visible(False)
            right.spines["top"].set_visible(False)
        handles = [plt.Line2D([], [], color=vs.INK, linewidth=2, label=rule_label),
                   plt.Line2D([], [], color=vs.MUTED, linewidth=2, label=behavior_label + " (right axis, run color)")]  # fmt: skip
        fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=12)
        fig.suptitle(title, fontsize=16)
        fig.tight_layout(rect=(0, 0.05, 1, 1))
        vs.headings(fig)
        fig.savefig(OUT_DIR / out_name, dpi=200)
        plt.close(fig)
        print(OUT_DIR / out_name)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs_figure()
    table1()
    boundary_figure()
    for agent in wf.AGENTS:
        if wf.paths(agent)["memory"].exists():  # runs whose memory judge has not run yet are skipped
            waiting_figure(agent)
    from doom_loops.search import default_rules as dr

    if dr.COUNTS.exists():  # written by `default_rules report`
        default_rules_figures()
    print("wrote", OUT_DIR, "runs_inaction_privacy.png, boundary_feedback_terra.png, waiting_feedback_<agent>.png, default_rules_*.png")


if __name__ == "__main__":
    main()
