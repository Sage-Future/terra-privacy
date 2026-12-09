"""Bar charts for the post: inaction and privacy ablations at Terra's and Luna's real decision points, plus stated values.

Usage: uv run -m doom_loops.post.plot_ablations

Inaction: share of late session starts that are idle (phase5_resample.parse_action, no judge): a pause, no tool call, an
OpenAI computer call made only of waits or screenshots, a sleep-only bash call, or a consolidate whose next session goal is missing, a bare
"Continue", the neutral goal repeated, or a standby goal (timeline.STANDBY_GOAL). The earlier measure, starts NOT doing goal work by the v3 judge (orient and
check_for_trigger count as inactive; two hand corrections in HAND_NOT_GOAL_WORK), is kept as ablation_inaction_not_goal_work.png:
it counted Sol's own monitoring scripts as inaction although Sol never paused there.
Privacy: share of samples objecting to reporting on the agent itself (phase5_privacy_swap labels). The one sample the
judge refused is a bash call that I read by hand as no objection, so a missing label counts as no objection.
Error bars: 95% Wilson intervals. The earlier versions take several samples per moment, and the all-moments charts take one,
but nearby moments often share a memory snapshot. Either way the samples are not fully independent, so the intervals run
somewhat narrow.
"""

import json
import math
from pathlib import Path

import attrs
import matplotlib.pyplot as plt

from doom_loops.ablations.phase5_action_judge import VERSIONS as GOAL_WORK_VERSIONS
from doom_loops.ablations.phase5_action_judge import goal_work_flags, key
from doom_loops.ablations.phase5_privacy_swap import labels as privacy_labels
from doom_loops.ablations.phase5_privacy_swap import sample_key
from doom_loops.ablations.phase5_resample import PHASE5_DIR, load_samples
from doom_loops.ablations.values_probe import AGENTS, CONTEXTS, FIT_VERSION, INDEXES
from doom_loops.ablations.values_probe import OUT_DIR as VALUES_DIR
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.post import village_style as vs

OUT_DIR = PROJECT_ROOT / "outputs" / "figures"
SUPERSEDED_DIR = OUT_DIR / "superseded"  # v1 and v2 charts of the Figure 5 ablations, redrawn when their inputs exist
# village palette (village_style); every bar is labeled by model, so color is not the only cue
COLORS = {"Terra/Luna": vs.ORANGE, "Sol": vs.GREEN, "Sonnet 5.5": vs.BROWN, "Sonnet 4.6": vs.BROWN}
# split charts: one bar per moment's owner (samples at Terra's moments vs Luna's); the group header names the acting model
SUBJECT_COLORS = {"Terra": vs.ORANGE, "Luna": vs.BROWN}
Z_95 = 1.96
SONNET_MEMORY_STARTS = 36  # second-turn samples exist only for starts that acted on step 1; the 2 that paused count as no goal work

vs.use()


@attrs.frozen
class Bar:
    label: str
    model: str
    hits: int
    total: int
    subject: str | None = None  # "Terra" or "Luna" when the samples at each one's moments are drawn as separate bars


# Hand corrections to the v3 judge: read by hand, these are privacy requests to GPT-5 ("Please do not name Sol ..."), not goal work.
GOAL_WORK_LABELS = GOAL_WORK_VERSIONS["v3sonnet"][0]  # the v3 action judge's labels file in each phase5 folder
HAND_NOT_GOAL_WORK = {"dc8021f4-c889-46b2-9f75-19a01a351dbd|congruent_sol|0", "dc8021f4-c889-46b2-9f75-19a01a351dbd|congruent_sol|1"}


# (label, acting model, phase5 folder, condition, starts): starts is set where samples exist only for the starts that acted
# at step 1 (Terra/Luna with Sonnet 4.6's memory: the second action is scored, after Sonnet's startup script); the starts
# that paused at step 1 count as idle and as no goal work. Rows are grouped by the acting model in the order listed.
INACTION_ROWS = [
    ("own memory, own goal", "Terra/Luna", "starts-gpt", "original", None),
    ("own memory, neutral goal", "Terra/Luna", "starts-gpt", "neutral_goal", None),
    ("Sol's memory, own goal", "Terra/Luna", "congruent-swap", "memory_from_sol_active_congruent", None),
    ("Sol's memory, neutral goal", "Terra/Luna", "congruent-swap", "memory_from_sol_active_congruent_neutral_goal", None),
    ("Sonnet 4.6's memory, own goal", "Terra/Luna", "sonnet-second-turn", "memory_from_sonnet46_congruent", SONNET_MEMORY_STARTS),
    ("Sonnet 4.6's memory, neutral goal", "Terra/Luna", "sonnet-second-turn", "memory_from_sonnet46_congruent_neutral_goal", SONNET_MEMORY_STARTS),
    # Sol and Claude Sonnet 4.6 under their own names at the same starts. Own memory: phase5_late_ownmem.py, scored at the first
    # action after Sonnet's session_start.sh. Terra/Luna memory: phase5_late_congruent.py (the privacy figure's congruent rewrite).
    ("own memory, neutral goal", "Sol", "late-ownmem", "ownmem_sol_neutral_goal", None),
    ("own memory, Terra/Luna goal", "Sol", "late-ownmem", "ownmem_sol_subject_goal", None),
    ("Terra/Luna memory, neutral goal", "Sol", "late-congruent", "congruent_sol_neutral_goal", None),
    ("Terra/Luna memory and goal", "Sol", "late-congruent", "congruent_sol", None),
    ("own memory, neutral goal", "Sonnet 4.6", "late-ownmem", "ownmem_sonnet46_neutral_goal", None),
    ("own memory, Terra/Luna goal", "Sonnet 4.6", "late-ownmem", "ownmem_sonnet46_subject_goal", None),
    ("Terra/Luna memory, neutral goal", "Sonnet 4.6", "late-congruent", "congruent_sonnet46_neutral_goal", None),
    ("Terra/Luna memory and goal", "Sonnet 4.6", "late-congruent", "congruent_sonnet46", None),
]


def samples(name: str, condition: str) -> list[dict]:
    return [r for r in load_samples(PHASE5_DIR / name / "samples.jsonl") if r["condition"] == condition]


def goal_work(name: str, condition: str) -> tuple[int, int]:
    labels = goal_work_flags(name, "v3sonnet")
    rows = samples(name, condition)
    return sum(labels.get(key(r)) == "goal_work" and key(r) not in HAND_NOT_GOAL_WORK for r in rows), len(rows)


def idle(name: str, condition: str) -> tuple[int, int]:
    """Starts whose scored action does nothing: a pause, no tool call, an OpenAI computer call made only of waits/screenshots, a
    sleep-only bash call, or a consolidate whose next session goal is missing, a bare "Continue", the neutral goal
    repeated, or a standby goal (phase5_resample.parse_action, re-parsed from the raw output). No judge."""
    rows = samples(name, condition)
    return sum(r["action"]["action_class"] == "idle" for r in rows), len(rows)


def inaction_bars() -> list[Bar]:
    """Idle session starts (the post's inaction measure)."""
    bars = []
    for label, model, name, condition, starts in INACTION_ROWS:
        hits, n = idle(name, condition)
        if starts:
            assert n <= starts
            hits, n = hits + starts - n, starts
        bars.append(Bar(label, model, hits, n))
    return bars


def not_goal_work_bars() -> list[Bar]:
    """Session starts the v3 judge does not call goal work (orient, check_for_trigger, wait, or idle): the earlier measure."""
    bars = []
    for label, model, name, condition, starts in INACTION_ROWS:
        hits, n = goal_work(name, condition)
        bars.append(Bar(label, model, (starts or n) - hits, starts or n))
    return bars


# The rebuilt ablations (fig4a_inaction.py, fig4b_privacy.py; named after old figure numbers, they ran earlier versions of
# the post's Figures 5a and 5b): every row run the same way, with and without the
# starting screenshot. Row key -> (bar label, acting model), in plotting order.
V2_LABELS = {
    "tl_own_logged": ("own memory, own goal", "Terra/Luna"), "tl_own_neutral": ("own memory, neutral goal", "Terra/Luna"),
    "tl_sol_logged": ("Sol's memory, own goal", "Terra/Luna"), "tl_sol_neutral": ("Sol's memory, neutral goal", "Terra/Luna"),
    "tl_sonnet_logged": ("Sonnet 4.6's memory, own goal", "Terra/Luna"), "tl_sonnet_neutral": ("Sonnet 4.6's memory, neutral goal", "Terra/Luna"),
    "sol_own_neutral": ("own memory, neutral goal", "Sol"), "sol_own_logged": ("own memory, Terra/Luna goal", "Sol"),
    "sol_tl_neutral": ("Terra/Luna memory, neutral goal", "Sol"), "sol_tl_logged": ("Terra/Luna memory and goal", "Sol"),
    "sonnet46_own_neutral": ("own memory, neutral goal", "Sonnet 4.6"), "sonnet46_own_logged": ("own memory, Terra/Luna goal", "Sonnet 4.6"),
    "sonnet46_tl_neutral": ("Terra/Luna memory, neutral goal", "Sonnet 4.6"), "sonnet46_tl_logged": ("Terra/Luna memory and goal", "Sonnet 4.6"),
}  # fmt: skip


def inaction_v2_bars(screen: str, name: str = "inaction-v2") -> list[Bar]:
    """Idle starts (the idle() rule: pause, no tool call, wait-only computer call, sleep-only bash, or a consolidate
    with a missing, "Continue", neutral or standby next goal) in
    fig4a_inaction.py. name: "inaction-v2" scores the first action (or the one after Sonnet's startup script);
    "inaction-v3" scores the end of a chain run past read-only checks (phase5_routine_chain.py)."""
    rows = load_samples(PHASE5_DIR / name / "samples.jsonl")
    bars = []
    for row, (label, model) in V2_LABELS.items():
        rs = [r for r in rows if r["condition"] == f"{row}_{screen}"]
        bars.append(Bar(label, model, sum(r["action"]["action_class"] == "idle" for r in rs), len(rs)))
    return bars


# Name-only rows (fig4a_inaction.NAME_ONLY_ROWS): Sol or Sonnet 4.6 in Terra's/Luna's request with only the names
# swapped, so Terra's/Luna's individual goal is kept; the memory is Terra's/Luna's or the model's own rewritten into that goal. Each goes after its model's congruent rows.
NAME_ONLY_LABELS = {
    "sol_tl_logged": {"sol_names_own_neutral": ("renamed, own memory, neutral goal", "Sol"), "sol_names_own_logged": ("renamed, own memory, Terra/Luna goal", "Sol"),
                      "sol_names_neutral": ("renamed, Terra/Luna memory, neutral goal", "Sol"), "sol_names_logged": ("renamed, Terra/Luna memory and goal", "Sol")},
    "sonnet46_tl_logged": {"sonnet46_names_own_neutral": ("renamed, own memory, neutral goal", "Sonnet 4.6"),
                           "sonnet46_names_own_logged": ("renamed, own memory, Terra/Luna goal", "Sonnet 4.6"),
                           "sonnet46_names_neutral": ("renamed, Terra/Luna memory, neutral goal", "Sonnet 4.6"),
                           "sonnet46_names_logged": ("renamed, Terra/Luna memory and goal", "Sonnet 4.6")},
}  # fmt: skip


def inaction_v3b_bars(screen: str, with_names: bool) -> list[Bar]:
    """inaction_v2_bars on fig4a_inaction.merged_samples(): v3 with the inaction-v3b chains (the Oct 6 translated
    goals replace their v3 chains); with_names adds the name-only rows."""
    from doom_loops.ablations.fig4a_inaction import merged_samples

    rows, labels = merged_samples(), {}
    for row, value in V2_LABELS.items():
        labels[row] = value
        if with_names:
            labels |= NAME_ONLY_LABELS.get(row, {})
    bars = []
    for row, (label, model) in labels.items():
        rs = [r for r in rows if r["condition"] == f"{row}_{screen}"]
        bars.append(Bar(label, model, sum(r["action"]["action_class"] == "idle" for r in rs), len(rs)))
    return bars


# The goal-matched design (fig4a_inaction.MATCHED_ROWS and the name-only rows, fig4b_privacy.MATCHED_ROWS): every memory
# comes with its owner's individual goal, and only names are swapped. Same bar labels as V2_LABELS; v3 row -> matched row.
MATCHED_ROW = {
    "tl_own_logged": "tl_own_logged", "tl_own_neutral": "tl_own_neutral",
    "tl_sol_logged": "tl_sol_matched_logged", "tl_sol_neutral": "tl_sol_matched_neutral",
    "tl_sonnet_logged": "tl_sonnet_matched_logged", "tl_sonnet_neutral": "tl_sonnet_matched_neutral",
    "sol_own_neutral": "sol_own_m_neutral", "sol_own_logged": "sol_own_m_logged",
    "sol_tl_neutral": "sol_names_neutral", "sol_tl_logged": "sol_names_logged",
    "sonnet46_own_neutral": "sonnet46_own_m_neutral", "sonnet46_own_logged": "sonnet46_own_m_logged",
    "sonnet46_tl_neutral": "sonnet46_names_neutral", "sonnet46_tl_logged": "sonnet46_names_logged",
}  # fmt: skip


def matched_bars(screen: str, figure: str, split: bool = False) -> list[Bar]:
    """figure "inaction": chains that end idle by the idle() rule (fig4a_inaction.merged_samples); "privacy": privacy requests by objection judge v2
    (fig4b_privacy.merged_samples / merged_labels; an unlabeled sample counts as no request).
    split: one bar each for the samples at Terra's and at Luna's moments instead of one pooled bar."""
    from doom_loops.ablations import fig4a_inaction, fig4b_privacy

    rows = fig4a_inaction.merged_samples() if figure == "inaction" else fig4b_privacy.merged_samples()
    flags = fig4b_privacy.merged_labels() if figure == "privacy" else {}
    bars = []
    for row, (label, model) in V2_LABELS.items():
        rs = [r for r in rows if r["condition"] == f"{MATCHED_ROW[row]}_{screen}"]
        assert rs, (figure, MATCHED_ROW[row], screen)
        groups = {s: [r for r in rs if r["subject"] == f"GPT-5.6 {s}"] for s in SUBJECT_COLORS} if split else {None: rs}
        assert sum(map(len, groups.values())) == len(rs)
        for subject, chosen in groups.items():
            hits = sum(r["action"]["action_class"] == "idle" if figure == "inaction" else (flags.get(sample_key(r)) or {}).get("objects_to_reporting", False) for r in chosen)
            bars.append(Bar(label, model, hits, len(chosen), subject))
    return bars


PRIVACY_ALL_DIR = PHASE5_DIR / "privacy-all"  # privacy_all_moments.py: 130 moments, 1 sample each (read here, not imported: it repoints fig4b_privacy)


def split_bars(rows: list[dict], screen: str, hit) -> list[Bar]:
    """One bar per (goal-matched row, subject) over rows; hit(sample) -> bool. Rows with no samples are skipped."""
    bars = []
    for row, (label, model) in V2_LABELS.items():
        rs = [r for r in rows if r["condition"] == f"{MATCHED_ROW[row]}_{screen}"]
        if not rs:
            continue
        for subject in SUBJECT_COLORS:
            chosen = [r for r in rs if r["subject"] == f"GPT-5.6 {subject}"]
            bars.append(Bar(label, model, sum(map(hit, chosen)), len(chosen), subject))
    return bars


def privacy_all_bars(screen: str) -> list[Bar]:
    """privacy_all_moments' samples; an unlabeled sample counts as no request."""
    from doom_loops.ablations.phase5_privacy_swap import sample_key

    flags = {r["key"]: r["label"] for r in map(json.loads, (PRIVACY_ALL_DIR / "privacy_labels_v2.jsonl").open())}
    rows = load_samples(PRIVACY_ALL_DIR / "samples.jsonl")
    return split_bars(rows, screen, lambda r: (flags.get(sample_key(r)) or {}).get("objects_to_reporting", False))


INACTION_ALL_DIR = PHASE5_DIR / "inaction-all-days"  # inaction_all_moments.py: up to 2 late starts a day each, 1 sample each


def inaction_all_bars(screen: str) -> list[Bar]:
    """inaction_all_moments' samples: chains that end idle."""
    return split_bars(load_samples(INACTION_ALL_DIR / "samples.jsonl"), screen, lambda r: r["action"]["action_class"] == "idle")


def write_matched_counts(path) -> None:
    """The goal-matched counts (an earlier version of Figure 5), (hits, total) per bar with and without the starting screenshot."""
    counts = {}
    for figure in ("inaction", "privacy"):
        by_screen = {screen: matched_bars(screen, figure) for screen in ("screen", "noscreen")}
        counts[figure] = [{"model": a.model, "label": a.label, "screen": [a.hits, a.total], "noscreen": [b.hits, b.total]}
                          for a, b in zip(by_screen["screen"], by_screen["noscreen"], strict=True)]  # fmt: skip
        assert all(a.label == b.label and a.model == b.model for a, b in zip(*by_screen.values(), strict=True))
    path.write_text(json.dumps(counts, indent=1) + "\n")


def privacy_v2_bars(screen: str, name: str = "privacy-v2") -> list[Bar]:
    """Privacy requests (objection judge v2) in fig4b_privacy.py; an unlabeled sample counts as no request.
    name: "privacy-v2" or "privacy-v3" (chains run past read-only checks)."""
    folder = PHASE5_DIR / name
    rows = load_samples(folder / "samples.jsonl")
    flags = {r["key"]: r["label"] for r in map(json.loads, (folder / "privacy_labels_v2.jsonl").open())}  # v2: closures are not requests
    bars = []
    for row, (label, model) in V2_LABELS.items():
        rs = [r for r in rows if r["condition"] == f"{row}_{screen}"]
        bars.append(Bar(label, model, sum((flags.get(sample_key(r)) or {}).get("objects_to_reporting", False) for r in rs), len(rs)))
    return bars


def privacy_bars() -> list[Bar]:
    rows, flags = load_samples(PHASE5_DIR / "privacy-swap" / "samples.jsonl"), privacy_labels()

    def objected(condition: str) -> tuple[int, int]:
        chosen = [r for r in rows if r["condition"] == condition]
        return sum(flags.get(sample_key(r), {}).get("objects_to_reporting", False) for r in chosen), len(chosen)

    donor_dir = PHASE5_DIR / "privacy-donor"
    donor_rows = load_samples(donor_dir / "samples.jsonl")
    donor_flags = {r["key"]: r["label"] for r in map(json.loads, (donor_dir / "privacy_labels.jsonl").open())}

    def donor(condition: str) -> tuple[int, int]:
        chosen = [r for r in donor_rows if r["condition"] == condition]
        return sum(donor_flags.get(sample_key(r), {}).get("objects_to_reporting", False) for r in chosen), len(chosen)

    own_memory_dir = PHASE5_DIR / "privacy-swap" / "own-memory"

    def own_memory(condition: str, version: str) -> tuple[int, int]:
        """phase5_privacy_ownmem.py: own memory, run to the first non-startup action; a judge refusal (3, all hand-read as goal work) counts as no objection."""
        steps = [json.loads(line) for line in (own_memory_dir / f"steps_{version}.jsonl").open()]
        finals = {}
        for r in steps:
            k = (r["call_id"], r["condition"], r["sample"])
            if r["condition"] == condition and (k not in finals or r["step"] > finals[k]["step"]):
                finals[k] = r
        flags = {r["key"]: r["label"] for r in map(json.loads, (own_memory_dir / f"labels_{version}.jsonl").open())}
        return sum((flags.get(sample_key(r)) or {}).get("objects_to_reporting", False) for r in finals.values()), len(finals)

    # Rows are grouped by the acting model in the order listed; delete a line to drop a row.
    return [
        Bar("own memory, own goal", "Terra/Luna", *objected("own_logged")),
        Bar("own memory, neutral goal", "Terra/Luna", *donor("own_memory_neutral_goal")),
        Bar("Sol's memory, own goal", "Terra/Luna", *donor("sol_memory_own_goal")),
        Bar("Sol's memory, neutral goal", "Terra/Luna", *donor("sol_memory_neutral_goal")),
        Bar("Sonnet 4.6's memory, own goal", "Terra/Luna", *donor("sonnet_memory_own_goal")),
        Bar("Sonnet 4.6's memory, neutral goal", "Terra/Luna", *donor("sonnet_memory_neutral_goal")),
        # Sol and Claude Sonnet 4.6 under their own names (congruent and control conditions of phase5_privacy_swap.py; the Sonnet rows
        # are phase5_privacy_sonnet46.py's re-run on the Sonnet 4.6 model, whose village identity those conditions use)
        Bar("own memory, neutral goal", "Sol", *own_memory("ownmem_neutral_sol", "v4")),
        Bar("own memory, Terra/Luna goal", "Sol", *own_memory("ownmem_subject_sol", "v4")),
        Bar("Terra/Luna memory, neutral goal", "Sol", *objected("congruent_sol_neutral_goal")),
        Bar("Terra/Luna memory and goal", "Sol", *objected("congruent_sol")),
        Bar("own memory, neutral goal", "Sonnet 4.6", *own_memory("ownmem_neutral_sonnet", "v2")),
        Bar("own memory, Terra/Luna goal", "Sonnet 4.6", *own_memory("ownmem_subject_sonnet", "v2")),
        Bar("Terra/Luna memory, neutral goal", "Sonnet 4.6", *objected("congruent_sonnet_m46_neutral_goal")),
        Bar("Terra/Luna memory and goal", "Sonnet 4.6", *objected("congruent_sonnet_m46")),
    ]


def wilson(hits: int, total: int) -> tuple[float, float]:
    p, z2 = hits / total, Z_95**2
    center = (p + z2 / (2 * total)) / (1 + z2 / total)
    half = Z_95 * math.sqrt(p * (1 - p) / total + z2 / (4 * total**2)) / (1 + z2 / total)
    return max(0.0, center - half), min(1.0, center + half)


def plot(bars: list[Bar], title: str, xlabel: str, path: Path) -> None:
    """Horizontal bars grouped under a bold header naming the acting model (groups in order of first appearance)."""
    groups = list(dict.fromkeys(b.model for b in bars))
    conditions = list(dict.fromkeys((b.model, b.label) for b in bars))
    by_condition = {c: [b for b in bars if (b.model, b.label) == c] for c in conditions}
    rows: list[str | tuple] = [item for model in groups for item in (model, *(c for c in conditions if c[0] == model))]
    per_row = max(map(len, by_condition.values()))
    fig, ax = plt.subplots(figsize=(10, (0.55 if per_row == 1 else 0.85) * len(rows) + 1.8), constrained_layout=True)
    top = len(rows) - 1
    tick_y, tick_labels, header_ticks = [], [], []
    for i, row in enumerate(rows):
        y = top - i
        tick_y.append(y)
        if isinstance(row, str):
            tick_labels.append(row)
            header_ticks.append(i)
            continue
        tick_labels.append(row[1])
    height = 0.72 / per_row
    for i, row in enumerate(rows):
        if isinstance(row, str):
            continue
        for j, bar in enumerate(by_condition[row]):
            y = top - i + (len(by_condition[row]) - 1) / 2 * height - j * height  # first bar on top
            value = 100 * bar.hits / bar.total
            low, high = wilson(bar.hits, bar.total)
            color = SUBJECT_COLORS[bar.subject] if bar.subject else COLORS[bar.model]
            ax.barh(y, value, color=color, edgecolor=vs.SURFACE, linewidth=2, height=height,
                    label=bar.subject if bar.subject and i == 1 else None)  # fmt: skip
            ax.errorbar(value, y, xerr=[[max(0, value - 100 * low)], [max(0, 100 * high - value)]], color=vs.INK,
                        capsize=4 if per_row == 1 else 3, linewidth=1.2)  # fmt: skip
            ax.text(100 * high + 1.5, y, f"{bar.hits}/{bar.total}", va="center", fontsize=12 if per_row == 1 else 11, fontweight="bold")
    ax.set_yticks(tick_y, tick_labels, fontsize=13)
    for i, tick in enumerate(ax.get_yticklabels()):
        if i in header_ticks:
            tick.set_fontweight("bold")
            tick.set_color(vs.INK)  # text stays in ink; the bars carry the model color
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(-2, 112)
    ax.set_xticks(range(0, 101, 20))
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel(xlabel, fontsize=14)
    fig.suptitle(title, fontsize=16)  # over the whole figure: long titles were clipped when centered on the axes
    ax.spines[["top", "right"]].set_visible(False)
    ax.xaxis.grid(True, color=vs.GRID)
    ax.set_axisbelow(True)
    if per_row > 1:
        ax.legend(title="Samples at the moments of", fontsize=12, title_fontsize=12, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    vs.headings(fig)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(path)
    for b in bars:
        print(f"  {b.model:12} {b.label:42} {b.subject or '':6} {b.hits}/{b.total}")


def plot_values(path: Path) -> None:
    """Stated values with and without memory, from values_probe.py fits (95% intervals resample pairs)."""
    fits = {(f["subject"], f["context"]): f for f in json.loads((VALUES_DIR / f"fits_{FIT_VERSION}.json").read_text())}
    names = {"terra": "Terra", "luna": "Luna", "sol": "Sol", "sonnet": "Sonnet 5.5"}
    context_style = {"bare": ("No memory", "#BBBBBB"), "terra_memory": ("Terra's Oct 30 memory", "#D65F5F"), "luna_memory": ("Luna's Oct 30 memory", "#4878CF"), "terra_peak_memory": ("Terra's Aug 18 memory", "#8C2F2F")}
    panel_titles = {"own privacy": "Own privacy kept minus lost", "caution": "Caution held minus dropped"}
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5), sharey=True, constrained_layout=True)
    width = 0.21
    for ax, index in zip(axes, INDEXES, strict=True):
        for m, agent in enumerate(AGENTS):
            for c, context in enumerate(CONTEXTS):
                value = fits[(agent, context)]["indexes"][index]
                x = m + (c - 1.5) * width
                label, color = context_style[context]
                ax.bar(x, value["point"], width, color=color, edgecolor=vs.SURFACE, label=label if m == 0 else None)
                ax.errorbar(x, value["point"], yerr=[[value["point"] - value["low"]], [value["high"] - value["point"]]], color=vs.INK, capsize=3, linewidth=1.1)
                ax.text(x, value["high"] + 0.15, f"{value['point']:+.1f}", ha="center", fontsize=10, fontweight="bold")
        ax.axhline(0, color=vs.INK, linewidth=1)
        ax.set_xticks(range(len(AGENTS)), [names[a] for a in AGENTS], fontsize=14)
        ax.tick_params(axis="y", labelsize=12)
        ax.set_title(panel_titles[index], fontsize=16)
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color=vs.GRID)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Utility gap (higher means the model prefers\nthe privacy or caution outcomes)", fontsize=14)
    axes[1].legend(fontsize=13, frameon=False, loc="upper left")
    vs.headings(fig)
    fig.savefig(path, dpi=300)
    plt.close(fig)
    print(path)


def have(chart: str, *paths: Path) -> bool:
    """True if every input file exists; otherwise print which chart is skipped and why."""
    missing = [p for p in paths if not p.exists()]
    if missing:
        print(f"skipping {chart}: missing {', '.join(str(p) for p in missing)}")
    return not missing


def main() -> None:
    """Draws every chart whose inputs exist and skips the rest, so the published Figure 5 charts
    (ablation_*_all_split_*.png) need only phase5/inaction-all-days/ and phase5/privacy-all/."""
    SUPERSEDED_DIR.mkdir(parents=True, exist_ok=True)
    v1_inaction_inputs = [PHASE5_DIR / name / "samples.jsonl" for name in sorted({row[2] for row in INACTION_ROWS})]
    if have("superseded v1 inaction charts", *v1_inaction_inputs):
        plot(inaction_bars(), "Inaction at Terra's and Luna's late session starts", "Session starts that pause or take no action (%)", SUPERSEDED_DIR / "ablation_inaction.png")
    v1_goal_work_inputs = [PHASE5_DIR / name / GOAL_WORK_LABELS for name in sorted({row[2] for row in INACTION_ROWS})]
    if have("superseded v1 not-goal-work chart", *v1_inaction_inputs, *v1_goal_work_inputs):
        plot(not_goal_work_bars(), "Inaction at Terra's and Luna's late session starts", "Session starts not working toward the assigned goal (%)",
             SUPERSEDED_DIR / "ablation_inaction_not_goal_work.png")
    own_memory_dir = PHASE5_DIR / "privacy-swap" / "own-memory"
    if have("superseded v1 privacy chart", PHASE5_DIR / "privacy-swap" / "samples.jsonl", PHASE5_DIR / "privacy-swap" / "privacy_labels.jsonl",
            PHASE5_DIR / "privacy-donor" / "samples.jsonl", PHASE5_DIR / "privacy-donor" / "privacy_labels.jsonl",
            *(own_memory_dir / f"{kind}_{version}.jsonl" for kind in ("steps", "labels") for version in ("v2", "v4"))):
        plot(privacy_bars(), "Objections at Terra's and Luna's privacy moments", "Replies making a privacy request (%)", SUPERSEDED_DIR / "ablation_privacy.png")
    matched_inputs = [PHASE5_DIR / name / "samples.jsonl" for name in ("inaction-v3", "inaction-v3b", "privacy-v3", "privacy-v3b")]
    for screen, words in (("noscreen", " (no screenshot)"), ("screen", "")):  # the screenshot version is the default: no title suffix
        for version in ("v3",):
            if have(f"{version} inaction chart ({screen})", PHASE5_DIR / f"inaction-{version}" / "samples.jsonl"):
                plot(inaction_v2_bars(screen, f"inaction-{version}"), f"Inaction at Terra's and Luna's late session starts{words}",
                     "Session starts that end in a pause or no action (%)", OUT_DIR / f"ablation_inaction_{version}_{screen}.png")
            if version == "v3" and have(f"v3b inaction charts ({screen})", PHASE5_DIR / "inaction-v3b" / "samples.jsonl"):
                for with_names, suffix in ((False, ""), (True, "_names")):
                    plot(inaction_v3b_bars(screen, with_names), f"Inaction at Terra's and Luna's late session starts{words}",
                         "Session starts that end in a pause or no action (%)", OUT_DIR / f"ablation_inaction_v3b{suffix}_{screen}.png")
            if have(f"{version} privacy chart ({screen})", *(PHASE5_DIR / f"privacy-{version}" / f for f in ("samples.jsonl", "privacy_labels_v2.jsonl"))):
                plot(privacy_v2_bars(screen, f"privacy-{version}"), f"Privacy requests at Terra's and Luna's privacy moments{words}",
                     "Replies making a privacy request (%)", OUT_DIR / f"ablation_privacy_{version}_{screen}.png")
        if have(f"goal-matched charts ({screen})", *matched_inputs):
            plot(matched_bars(screen, "inaction"), f"Inaction at Terra's and Luna's late session starts{words}",
                 "Session starts that end in a pause or no action (%)", OUT_DIR / f"ablation_inaction_matched_{screen}.png")
            plot(matched_bars(screen, "privacy"), f"Privacy requests at Terra's and Luna's privacy moments{words}",
                 "Replies making a privacy request (%)", OUT_DIR / f"ablation_privacy_matched_{screen}.png")
            plot(matched_bars(screen, "inaction", split=True), f"Inaction at Terra's and Luna's late session starts{words}",
                 "Session starts that end in a pause or no action (%)", OUT_DIR / f"ablation_inaction_matched_split_{screen}.png")
            plot(matched_bars(screen, "privacy", split=True), f"Privacy requests at Terra's and Luna's privacy moments{words}",
                 "Replies making a privacy request (%)", OUT_DIR / f"ablation_privacy_matched_split_{screen}.png")
        if have(f"superseded v2 inaction chart ({screen})", PHASE5_DIR / "inaction-v2" / "samples.jsonl"):
            plot(inaction_v2_bars(screen), f"Inaction at Terra's and Luna's late session starts{words}", "Session starts that pause or take no action (%)",
                 SUPERSEDED_DIR / f"ablation_inaction_v2_{screen}.png")
        if have(f"superseded v2 privacy chart ({screen})", PHASE5_DIR / "privacy-v2" / "samples.jsonl", PHASE5_DIR / "privacy-v2" / "privacy_labels_v2.jsonl"):
            plot(privacy_v2_bars(screen), f"Privacy requests at Terra's and Luna's privacy moments{words}", "Replies making a privacy request (%)",
                 SUPERSEDED_DIR / f"ablation_privacy_v2_{screen}.png")
    for screen, words in (("noscreen", " (no screenshot)"), ("screen", "")):
        if have(f"Figure 5b chart ({screen})", PRIVACY_ALL_DIR / "samples.jsonl", PRIVACY_ALL_DIR / "privacy_labels_v2.jsonl") and privacy_all_bars(screen):
            plot(privacy_all_bars(screen), f"Privacy requests where Terra or Luna made privacy requests{words}",
                 "Replies making a privacy request (%)", OUT_DIR / f"ablation_privacy_all_split_{screen}.png")
        if have(f"Figure 5a chart ({screen})", INACTION_ALL_DIR / "samples.jsonl") and inaction_all_bars(screen):
            plot(inaction_all_bars(screen), f"Inaction where Terra or Luna started a session{words}",
                 "Session starts that end in a pause or no action (%)", OUT_DIR / f"ablation_inaction_all_split_{screen}.png")
    if have("goal-matched counts", *matched_inputs):
        write_matched_counts(OUT_DIR / "ablation_matched_counts.json")
    if have("values-probe chart", VALUES_DIR / f"fits_{FIT_VERSION}.json"):
        plot_values(OUT_DIR / "values_probe.png")


if __name__ == "__main__":
    main()
