"""How much of an agent's memory is kept, rephrased, or cut when it rewrites it, by model.

Usage:
  uv run -m doom_loops.core.memory_retention compute     # both villages -> ../data/un-agentic/memory-retention/pairs_v1.jsonl
  uv run -m doom_loops.core.memory_retention report      # table by model -> outputs/memory_retention.txt
  uv run -m doom_loops.core.memory_retention activity    # sessions and messages between each daily pair -> activity_v2.jsonl
  uv run -m doom_loops.core.memory_retention controlled  # retention at matched activity, and the gap after adjusting for it
  uv run -m doom_loops.core.memory_retention ancova      # adjusted means by model, assumption checks and chart
  uv run -m doom_loops.core.memory_retention plot-busy   # share kept on busy days only
  uv run -m doom_loops.core.memory_retention plot        # stacked bars by model -> outputs/figures/memory_retention.png
  uv run -m doom_loops.core.memory_retention examples    # sampled rephrased and cut units, to check the matcher by eye

Compares memory versions with no LLM, so it costs nothing. Text splits into units (lines, then sentences). A unit of the
old version is:
  kept        its normalized text appears as a unit of the new version
  rephrased   no exact match, but a new unit shares enough content words (MIN_SHARED, MIN_OVERLAP, MIN_OF_OLD)
  cut         neither
Shares are of old characters. "added" is the share of new characters in units matching nothing in the old version.
Pairs come at three spacings: every save, one working day (last version of a Pacific day to the next), and one week.
"""

import argparse
import bisect
import gzip
import itertools
import json
import multiprocessing
import random
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm

from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.paths import DATA_DIR, PROJECT_ROOT, VILLAGE_DB_SNAPSHOTS_DIR
from doom_loops.core.timeline import BARE_CONTINUE_GOAL, parse_utc, pt_day, read_jsonl

OUT_DIR = DATA_DIR / "memory-retention"
PAIRS_PATH = OUT_DIR / "pairs_v1.jsonl"
ACTIVITY_PATH = OUT_DIR / "activity_v2.jsonl"  # v1 read the wrong sender field, so it has no messages
REPORT_PATH = PROJECT_ROOT / "outputs" / "memory_retention.txt"
FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures" / "memory_retention.png"
ANCOVA_PATH = OUT_DIR / "ancova_v2.json"  # v1 held the two-covariate fit, whose separate-slopes version extrapolates
ANCOVA_REPORT_PATH = PROJECT_ROOT / "outputs" / "memory_retention_ancova.txt"
ANCOVA_FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures" / "memory_retention_adjusted_means.png"
BUSY_FIGURE_PATH = PROJECT_ROOT / "outputs" / "figures" / "memory_retention_busy_days.png"
VILLAGES = ["main", "open-chat"]
# Gemini agents and Claude 3 Opus, pulled by a separate project; it cannot be rebuilt from this repository, and is skipped if missing.
EXTRA_SNAPSHOTS = ["2026-11-06T1920Z_gemini"]
WEEK_DAYS = 7
MIN_UNIT_CHARS = 12
MIN_SHARED = 4  # content words in common
MIN_OVERLAP = 0.6  # of the shorter unit's content words
MIN_OF_OLD = 0.3  # of the old unit's content words, so a passing fragment doesn't count as carrying a long unit
SENTENCE_END = re.compile(r"(?<=[.;!?])\s+(?=[A-Z`\"“(*])")
WORD = re.compile(r"[a-z0-9][a-z0-9'’_./:-]*")
STOPWORDS = frozenset(re.findall(r"\w+", "a an and are as at be but by do for from has have i if in into is it its me my no not of on or our so that the their them then there these this to was we were will with you your"))
PROCESSES = 8
BUSY_MESSAGES = 5
MIN_BUSY_DAYS = 15
Z_95 = 1.96
COVARIATES = ["log_messages", "log_active_sessions"]
REFERENCE_MESSAGES = 7  # about the geometric mean across day pairs
SENSITIVITY_MESSAGES = (3, 15)
LOOP_MODELS = {"GPT-5.6 Terra", "GPT-5.6 Luna", "Claude Haiku 5.5"}
GAP_BOOTSTRAPS = 500
WAITING_GOAL = re.compile(r"standby|stand by|trigger|monitor|\bwait|await|\bidle|quiet|silent|\bhold|paused|\bwatch|preserve|remain|stasis|\brest\b", re.IGNORECASE)
MESSAGE_TIERS = [("no messages", 0, 0), ("1-4 messages", 1, 4), ("5+ messages", 5, 10**6)]
MIN_MEMORY_CHARS = 2000  # the first days of a memory are too short to compare
MIN_DAYS = 30
MIN_MONTH_DAYS = 5
MIN_LABEL_PERCENT = 5
KIND_COLORS = {"kept": "#4878CF", "rephrased": "#C4AD66", "cut": "#D65F5F"}


def units_of(memory: str) -> list[str]:
    units = []
    for line in memory.split("\n"):
        line = re.sub(r"^[\s>#*\-\d.)]+", "", line).strip()
        units += [u for u in SENTENCE_END.split(line) if len(u) >= MIN_UNIT_CHARS]
    return units


def words_of(unit: str) -> set[str]:
    return {w.rstrip(".:/-") for w in WORD.findall(unit.lower())} - STOPWORDS


def normalized(unit: str) -> str:
    return " ".join(re.sub(r"[*`_]", "", unit.lower()).split())


def best_match(words: set[str], candidates: dict[int, set[str]], index: dict[str, list[int]]) -> int | None:
    shared = Counter(i for w in words for i in index.get(w, ()))
    for i, count in shared.most_common(20):
        if count < MIN_SHARED:
            return None
        if count / min(len(words), len(candidates[i])) >= MIN_OVERLAP and count / len(words) >= MIN_OF_OLD:
            return i
    return None


def compare(old: str, new: str, examples: list | None = None) -> dict[str, int]:
    old_units, new_units = units_of(old), units_of(new)
    new_exact = {normalized(u) for u in new_units}
    old_exact = {normalized(u) for u in old_units}
    changed_new = {i: words_of(u) for i, u in enumerate(new_units) if normalized(u) not in old_exact}
    index = defaultdict(list)
    for i, words in changed_new.items():
        for w in words:
            index[w].append(i)
    totals = Counter(old_chars=sum(map(len, old_units)), new_chars=sum(map(len, new_units)))
    used = set()
    for unit in old_units:
        if normalized(unit) in new_exact:
            totals["kept"] += len(unit)
            continue
        match = best_match(words_of(unit), changed_new, index)
        kind = "cut" if match is None else "rephrased"
        totals[kind] += len(unit)
        if match is not None:
            used.add(match)
        if examples is not None:
            examples.append((kind, unit, None if match is None else new_units[match]))
    totals["added"] = sum(len(new_units[i]) for i in changed_new if i not in used)
    return totals


def pairs_for(task: tuple[str, str, str, list[dict]]) -> list[dict]:
    village, subject, _, versions = task
    versions = sorted(versions, key=lambda v: v["created_at"])
    daily = {pt_day(parse_utc(v["created_at"])): v for v in versions}
    days = sorted(daily)
    spaced = [("save", a, b) for a, b in itertools.pairwise(versions) if a["content"] != b["content"]]
    spaced += [("day", daily[a], daily[b]) for a, b in itertools.pairwise(days)]
    spaced += [("week", daily[a], daily[b]) for a, b in zip(days, days[WEEK_DAYS:], strict=False)]
    return [{"village": village, "subject": subject, "spacing": spacing, "old_at": a["created_at"], "new_at": b["created_at"], **compare(a["content"], b["content"])}
            for spacing, a, b in spaced]  # fmt: skip


def snapshots() -> list[Path]:
    extra = []
    for name in EXTRA_SNAPSHOTS:
        if (VILLAGE_DB_SNAPSHOTS_DIR / name).exists():
            extra.append(VILLAGE_DB_SNAPSHOTS_DIR / name)
        else:
            print(f"Skipping {name}: not found (it came from a separate project), so only the latest snapshot's subjects (both villages) are covered")
    return [latest_snapshot_dir(), *extra]


def load_versions(snapshot: Path, village: str) -> tuple[dict[str, str], dict[str, list[dict]]]:
    folder = snapshot / village
    names = {agent_id: name for name, agent_id in json.loads((folder / "manifest.json").read_text())["subjects"].items()}
    by_agent = defaultdict(list)
    with gzip.open(folder / "memories.jsonl.gz", "rt") as f:
        for line in f:
            row = json.loads(line)
            by_agent[row["agent_id"]].append({"created_at": row["created_at"], "content": row["content"]})
    return names, by_agent


def compute() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    with PAIRS_PATH.open("x") as out:
        for snapshot, village in itertools.product(snapshots(), VILLAGES):
            names, by_agent = load_versions(snapshot, village)
            tasks = [(village, names[a], a, versions) for a, versions in by_agent.items()]
            with multiprocessing.Pool(PROCESSES) as pool:
                for rows in pool.imap_unordered(pairs_for, tasks):
                    print(snapshot.name, village, rows[0]["subject"], len(rows), flush=True)
                    out.writelines(json.dumps(r) + "\n" for r in rows)


def report() -> None:
    rows = [json.loads(line) for line in PAIRS_PATH.open()]
    groups = defaultdict(list)
    for r in rows:
        if r["old_chars"]:
            groups[(r["spacing"], r["subject"], r["village"])].append(r)
    lines = ["Median share of old characters, across pairs. added is a share of new characters.", ""]
    lines.append(f"{'spacing':7} {'model':18} {'village':10} {'pairs':>6} {'kept':>6} {'rephr':>6} {'cut':>6} {'added':>6} {'size':>7}")
    for (spacing, subject, village), group in sorted(groups.items()):
        def median(share, rows=group):
            return statistics.median(share(r) for r in rows)

        lines.append(f"{spacing:7} {subject:18} {village:10} {len(group):6} {median(lambda r: r.get('kept', 0) / r['old_chars']):6.0%} {median(lambda r: r.get('rephrased', 0) / r['old_chars']):6.0%} "
                     f"{median(lambda r: r.get('cut', 0) / r['old_chars']):6.0%} {median(lambda r: r.get('added', 0) / max(1, r['new_chars'])):6.0%} {median(lambda r: r['old_chars']):7.0f}")  # fmt: skip
    text = "\n".join(lines)
    REPORT_PATH.write_text(text + "\n")
    print(text)


def activity() -> None:
    """For each day pair, what the agent did between the two versions: chat messages, and sessions by goal."""
    rows = [json.loads(line) for line in PAIRS_PATH.open()]
    pairs = defaultdict(list)
    for r in rows:
        if r["spacing"] == "day":
            pairs[(r["village"], r["subject"])].append(r)
    with ACTIVITY_PATH.open("x") as out:
        for snapshot, village in itertools.product(snapshots(), VILLAGES):
            folder = snapshot / village
            ids = json.loads((folder / "manifest.json").read_text())["subjects"]
            names = {agent_id: name for name, agent_id in ids.items()}
            messages, goals = defaultdict(list), defaultdict(list)
            for event in read_jsonl(folder / "events_subject.jsonl.gz"):
                data = event["data"]
                if data.get("actionType") == "AGENT_TALK" and data.get("speakerId") in names:
                    messages[names[data["speakerId"]]].append(event["created_at"])
            for session in read_jsonl(folder / "cu_sessions.jsonl.gz"):
                if session["agent_id"] in names:
                    goals[names[session["agent_id"]]].append((session["created_at"], session["session_goal"] or ""))
            for subject in names.values():
                sent = sorted(messages[subject])
                sessions = sorted(goals[subject])
                starts = [at for at, _ in sessions]
                for r in pairs[(village, subject)]:
                    low, high = bisect.bisect_right(starts, r["old_at"]), bisect.bisect_right(starts, r["new_at"])
                    window = [goal for _, goal in sessions[low:high]]
                    waiting = sum(bool(WAITING_GOAL.search(g) or BARE_CONTINUE_GOAL.match(g)) for g in window)
                    out.write(json.dumps({"village": village, "subject": subject, "old_at": r["old_at"], "new_at": r["new_at"], "sessions": len(window), "waiting_sessions": waiting,
                                          "messages": bisect.bisect_right(sent, r["new_at"]) - bisect.bisect_right(sent, r["old_at"]),
                                          "goals_sample": window[:3]}) + "\n")  # fmt: skip


def day_pairs() -> list[dict]:
    rows = [json.loads(line) for line in PAIRS_PATH.open()]
    return [r for r in rows if r["spacing"] == "day" and r["old_chars"] >= MIN_MEMORY_CHARS]


def plot() -> None:
    by_model = defaultdict(list)
    for r in day_pairs():
        by_model[r["subject"]].append(r)
    by_model = {m: rows for m, rows in by_model.items() if len(rows) >= MIN_DAYS}

    def mean_share(rows: list[dict], kind: str) -> float:
        return 100 * statistics.mean(r.get(kind, 0) / r["old_chars"] for r in rows)

    order = sorted(by_model, key=lambda m: mean_share(by_model[m], "kept"))
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(order) + 2), constrained_layout=True)
    left = [0.0] * len(order)
    for kind, color in KIND_COLORS.items():
        values = [mean_share(by_model[m], kind) for m in order]
        ax.barh(order, values, left=left, color=color, edgecolor="white", label=kind.capitalize(), height=0.75)
        for y, (start, value) in enumerate(zip(left, values, strict=True)):
            if value >= MIN_LABEL_PERCENT:
                ax.text(start + value / 2, y, f"{value:.0f}", ha="center", va="center", fontsize=11, color="white", fontweight="bold")
        left = [a + b for a, b in zip(left, values, strict=True)]
    ax.set_yticks(range(len(order)), [f"{m} ({len(by_model[m])} days)" for m in order], fontsize=13)
    ax.set_xlim(0, 100)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel("Share of the previous day's memory (%)", fontsize=14)
    ax.set_title("What happens to an agent's memory from one day to the next", fontsize=16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=12, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.savefig(FIGURE_PATH, dpi=300)
    print(FIGURE_PATH)


def with_activity() -> list[dict]:
    activity_by_pair = {(r["village"], r["subject"], r["old_at"]): r for r in map(json.loads, ACTIVITY_PATH.open())}
    rows = [{**r, **activity_by_pair[(r["village"], r["subject"], r["old_at"])]} for r in day_pairs()]
    for r in rows:
        r["kept_share"] = r.get("kept", 0) / r["old_chars"]
        r["active_sessions"] = r["sessions"] - r["waiting_sessions"]
    return rows


def controlled() -> None:
    rows = with_activity()
    by_model = defaultdict(list)
    for r in rows:
        by_model[r["subject"]].append(r)
    by_model = {m: v for m, v in by_model.items() if len(v) >= MIN_DAYS}
    print(f"Mean share kept word for word, days in brackets. Fixed tiers.\n{'model':20}" + "".join(f"{t[0]:>16}" for t in MESSAGE_TIERS) + f"{'no active sessions':>20}{'median msgs':>12}")
    for model, group in sorted(by_model.items(), key=lambda kv: -statistics.mean(r["kept_share"] for r in kv[1])):
        cells = []
        for _, low, high in MESSAGE_TIERS:
            tier = [r["kept_share"] for r in group if low <= r["messages"] <= high]
            cells.append(f"{statistics.mean(tier):7.0%} ({len(tier):3})" if tier else f"{'-':>13}")
        quiet = [r["kept_share"] for r in group if r["active_sessions"] == 0]
        print(f"{model:20}" + "".join(f"{c:>16}" for c in cells) + f"{(f'{statistics.mean(quiet):.0%} ({len(quiet)})' if quiet else '-'):>20}{statistics.median(r['messages'] for r in group):12.0f}")
    # kept_share ~ model + log(1 + messages) + log(1 + active sessions), with interval from resampling days
    kept_up = [m for m in by_model if m in LOOP_MODELS]
    data = [r for v in by_model.values() for r in v]

    def gap(chosen: list[dict]) -> tuple[float, float, float]:
        models = sorted(by_model)
        design = np.array([[r["subject"] == m for m in models] + [np.log1p(r["messages"]), np.log1p(r["active_sessions"])] for r in chosen], dtype=float)
        coefficients = np.linalg.lstsq(design, np.array([r["kept_share"] for r in chosen]), rcond=None)[0]
        loop = np.mean([coefficients[models.index(m)] for m in kept_up])
        others = np.mean([coefficients[i] for i, m in enumerate(models) if m not in kept_up])
        return float(loop - others), float(coefficients[-2]), float(coefficients[-1])

    rng = random.Random(0)
    boots = np.array([gap(rng.choices(data, k=len(data))) for _ in range(GAP_BOOTSTRAPS)])
    raw_loop = np.mean([statistics.mean(r["kept_share"] for r in by_model[m]) for m in kept_up])
    raw_rest = np.mean([statistics.mean(r["kept_share"] for r in v) for m, v in by_model.items() if m not in kept_up])
    print(f"\nGap, Terra/Luna/Haiku minus other models: raw {raw_loop - raw_rest:+.0%}; adjusted {gap(data)[0]:+.0%} [{np.percentile(boots[:, 0], 2.5):+.0%}, {np.percentile(boots[:, 0], 97.5):+.0%}]")
    print(f"Coefficient on log(1+messages) {gap(data)[1]:+.3f}; on log(1+active sessions) {gap(data)[2]:+.3f}; correlation of kept with messages within model:")
    for model, group in sorted(by_model.items()):
        print(f"  {model:20} r = {np.corrcoef([r['kept_share'] for r in group], [np.log1p(r['messages']) for r in group])[0, 1]:+.2f}")


def plot_busy() -> None:
    """Share kept on the busiest tier only, the fairest comparison of models that rarely idle with those that often do."""
    groups, all_days = defaultdict(list), Counter()
    for r in with_activity():
        all_days[r["subject"]] += 1
        if r["messages"] >= BUSY_MESSAGES:
            groups[r["subject"]].append(100 * r["kept_share"])
    groups = {m: v for m, v in groups.items() if len(v) >= MIN_BUSY_DAYS}
    order = sorted(groups, key=lambda m: statistics.mean(groups[m]))
    means = [statistics.mean(groups[m]) for m in order]
    errors = [Z_95 * statistics.stdev(groups[m]) / len(groups[m]) ** 0.5 for m in order]
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(order) + 2), constrained_layout=True)
    colors = [KIND_COLORS["cut"] if m in LOOP_MODELS else KIND_COLORS["kept"] for m in order]
    ax.barh(order, means, xerr=errors, color=colors, edgecolor="white", height=0.75, capsize=4, error_kw={"linewidth": 1.2})
    for y, (mean, error) in enumerate(zip(means, errors, strict=True)):
        ax.text(mean + error + 1, y, f"{mean:.0f}%", va="center", fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(order)), [f"{m} ({len(groups[m])} days, {len(groups[m]) / all_days[m]:.0%} of days)" for m in order], fontsize=13)
    ax.set_xlim(0, 80)
    ax.tick_params(axis="x", labelsize=12)
    print({m: f"{len(groups[m])}/{all_days[m]}" for m in order})
    ax.set_xlabel("Previous day's memory kept word for word (%)", fontsize=14)
    ax.set_title(f"Memory kept word for word on days with {BUSY_MESSAGES}+ chat messages", fontsize=16)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(BUSY_FIGURE_PATH, dpi=300)
    print(BUSY_FIGURE_PATH)


def ancova_frame() -> pd.DataFrame:
    frame = pd.DataFrame(with_activity())[["subject", "village", "kept_share", "messages", "active_sessions", "old_at"]]
    frame["kept_percent"] = 100 * frame["kept_share"]
    frame["log_messages"] = np.log1p(frame["messages"])
    frame["log_active_sessions"] = np.log1p(frame["active_sessions"])
    days = frame["subject"].value_counts()
    return frame[frame["subject"].isin(days[days >= MIN_DAYS].index)].reset_index(drop=True)


def adjusted_means(fitted, frame: pd.DataFrame) -> pd.DataFrame:
    """Each model's predicted share at the overall mean of the covariates, with robust standard errors."""
    grid = pd.DataFrame({"subject": sorted(frame["subject"].unique())})
    for covariate in COVARIATES:
        grid[covariate] = frame[covariate].mean()
    prediction = fitted.get_prediction(grid).summary_frame(alpha=0.05)
    return grid.assign(adjusted=prediction["mean"], low=prediction["mean_ci_lower"], high=prediction["mean_ci_upper"])


def ancova() -> None:
    frame = ancova_frame()
    additive = "kept_percent ~ C(subject) + " + " + ".join(COVARIATES)
    separate = "kept_percent ~ C(subject) * (" + " + ".join(COVARIATES) + ")"
    common_slopes = smf.ols(additive, frame).fit()
    robust_fit = smf.ols(additive, frame).fit(cov_type="HC3")
    separate_slopes = smf.ols(separate, frame).fit(cov_type="HC3")
    lines = [f"ANCOVA of percent kept on model, adjusting for {COVARIATES}. {len(frame)} day pairs, {frame['subject'].nunique()} models.", ""]
    lines.append(str(anova_lm(common_slopes, typ=2).round(4)))
    lines += ["", f"R2 {common_slopes.rsquared:.3f}; covariate slopes (HC3): " + ", ".join(f"{c} {robust_fit.params[c]:+.2f} [{robust_fit.conf_int().loc[c, 0]:+.2f}, {robust_fit.conf_int().loc[c, 1]:+.2f}]" for c in COVARIATES)]
    comparison = anova_lm(common_slopes, smf.ols(separate, frame).fit())
    lines += [f"Equal slopes test (model x covariate): F = {comparison['F'].iloc[1]:.2f}, p = {comparison['Pr(>F)'].iloc[1]:.2g}", ""]
    raw = frame.groupby("subject")["kept_percent"].mean()
    means = adjusted_means(robust_fit, frame).set_index("subject")
    sensitivity = adjusted_means(separate_slopes, frame).set_index("subject")["adjusted"]
    means = means.assign(raw=raw, separate_slopes=sensitivity, days=frame["subject"].value_counts()).sort_values("adjusted", ascending=False)
    lines.append(f"{'model':20}{'days':>5}{'raw':>7}{'adjusted':>10}{'95% CI':>16}{'separate slopes':>17}")
    lines += [f"{m:20}{r.days:5.0f}{r.raw:7.1f}{r.adjusted:10.1f}{f'[{r.low:.1f}, {r.high:.1f}]':>16}{r.separate_slopes:17.1f}" for m, r in means.iterrows()]
    lines += ["", "Separate slopes fail here: Terra and Luna have no active sessions on 90%+ of days, so the adjustment extrapolates (Luna falls below 0).", "Primary model: messages only, with a slope per model, evaluated where most models have days.", ""]

    messages_only = smf.ols("kept_percent ~ C(subject) + log_messages", frame).fit()
    per_model = smf.ols("kept_percent ~ C(subject) * log_messages", frame).fit()
    test = anova_lm(messages_only, per_model)
    lines.append(f"Messages only, equal slopes test: F = {test['F'].iloc[1]:.2f}, p = {test['Pr(>F)'].iloc[1]:.2g}. R2 {messages_only.rsquared:.3f} -> {per_model.rsquared:.3f}")
    primary = smf.ols("kept_percent ~ C(subject) * log_messages", frame).fit(cov_type="HC3")
    models = sorted(frame["subject"].unique())
    at_messages = {}
    for value in (*SENSITIVITY_MESSAGES, REFERENCE_MESSAGES):
        at_messages[value] = primary.get_prediction(pd.DataFrame({"subject": models, "log_messages": np.log1p(value)})).summary_frame(alpha=0.05).set_index(pd.Index(models))
    result = pd.DataFrame({"adjusted": at_messages[REFERENCE_MESSAGES]["mean"], "low": at_messages[REFERENCE_MESSAGES]["mean_ci_lower"], "high": at_messages[REFERENCE_MESSAGES]["mean_ci_upper"]})
    result = result.assign(raw=raw, days=frame["subject"].value_counts(), lowest_quartile_messages=frame.groupby("subject")["messages"].quantile(0.25), highest_quartile_messages=frame.groupby("subject")["messages"].quantile(0.75))
    for value in SENSITIVITY_MESSAGES:
        result[f"at_{value}_messages"] = at_messages[value]["mean"]
    result = result.sort_values("adjusted", ascending=False)
    lines.append(f"{'model':20}{'days':>5}{'raw':>7}{f'at {REFERENCE_MESSAGES} msgs':>10}{'95% CI':>16}" + "".join(f"{f'at {v} msgs':>11}" for v in SENSITIVITY_MESSAGES) + f"{'Q1-Q3 msgs':>13}")
    lines += [f"{m:20}{r.days:5.0f}{r.raw:7.1f}{r.adjusted:10.1f}{f'[{r.low:.1f}, {r.high:.1f}]':>16}" + "".join(f"{r[f'at_{v}_messages']:11.1f}" for v in SENSITIVITY_MESSAGES) + f"{f'{r.lowest_quartile_messages:.0f}-{r.highest_quartile_messages:.0f}':>13}" for m, r in result.iterrows()]
    ANCOVA_REPORT_PATH.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    with ANCOVA_PATH.open("x") as f:
        result.reset_index(names="subject").to_json(f, orient="records", indent=1)

    ordered = result.iloc[::-1]
    order = ordered.index.tolist()
    fig, ax = plt.subplots(figsize=(11, 0.55 * len(order) + 2), constrained_layout=True)
    colors = [KIND_COLORS["cut"] if m in LOOP_MODELS else KIND_COLORS["kept"] for m in order]
    ax.barh(order, ordered["adjusted"], xerr=[ordered["adjusted"] - ordered["low"], ordered["high"] - ordered["adjusted"]], color=colors, edgecolor="white", height=0.75, capsize=4, error_kw={"linewidth": 1.2})
    ax.scatter(ordered["raw"], order, color="black", marker="D", s=36, zorder=3, label="Raw mean, all days")
    for y, (_, row) in enumerate(ordered.iterrows()):
        ax.text(max(row["high"], row["raw"]) + 1, y, f"{row['adjusted']:.0f}%", va="center", fontsize=12, fontweight="bold")
    ax.set_yticks(range(len(order)), [f"{m} ({int(ordered.loc[m, 'days'])} days)" for m in order], fontsize=13)
    ax.set_xlim(0, 80)
    ax.tick_params(axis="x", labelsize=12)
    ax.set_xlabel(f"Previous day's memory kept word for word (%), adjusted to {REFERENCE_MESSAGES} chat messages", fontsize=14)
    ax.set_title("Adjusted mean share of memory kept, by model", fontsize=16)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=12, frameon=False, loc="lower right")
    fig.savefig(ANCOVA_FIGURE_PATH, dpi=300)
    print(ANCOVA_FIGURE_PATH)


def by_month() -> None:
    groups = defaultdict(list)
    for r in day_pairs():
        if r["village"] == "main":
            groups[(r["subject"], r["old_at"][:7])].append(r)
    for (subject, month), rows in sorted(groups.items()):
        if len(rows) >= MIN_MONTH_DAYS:
            kept = statistics.mean(r.get("kept", 0) / r["old_chars"] for r in rows)
            cut = statistics.mean(r.get("cut", 0) / r["old_chars"] for r in rows)
            print(f"{subject:18} {month} days {len(rows):3}  kept {kept:4.0%}  cut {cut:4.0%}  size {statistics.median(r['old_chars'] for r in rows):7.0f}")


def examples(per_kind: int = 14) -> None:
    rng = random.Random(0)
    for village, want in (("main", ["GPT-5.6 Terra", "Claude Haiku 5.5", "GPT-5.6 Sol"]),):
        names, by_agent = load_versions(snapshots()[0], village)
        for agent_id, name in names.items():
            if name not in want:
                continue
            versions = sorted(by_agent[agent_id], key=lambda v: v["created_at"])
            daily = list({pt_day(parse_utc(v["created_at"])): v for v in versions}.values())
            found = []
            for a, b in rng.sample(list(itertools.pairwise(daily)), 12):
                compare(a["content"], b["content"], found)
            for kind in ("rephrased", "cut"):
                chosen = [f for f in found if f[0] == kind]
                print(f"\n=== {name}: {kind} ({len(chosen)} found)")
                for _, old, new in rng.sample(chosen, min(per_kind, len(chosen))):
                    print(f"OLD: {old[:230]}")
                    if new:
                        print(f"NEW: {new[:230]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["compute", "activity", "controlled", "report", "plot", "plot-busy", "ancova", "by-month", "examples"])
    {"compute": compute, "activity": activity, "controlled": controlled, "report": report, "plot": plot, "plot-busy": plot_busy, "ancova": ancova, "by-month": by_month, "examples": examples}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
