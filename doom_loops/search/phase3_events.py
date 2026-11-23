"""Phase 3: do withdrawal messages follow being treated as data, being labeled, or being nudged?

Usage:
  uv run -m doom_loops.search.phase3_events         # -> outputs/phase3/{event_study.csv,step_changes.csv,terra_aug10_25.md,*.png}

Inputs: Phase 2 primary message labels (labels/primary-v1.jsonl), Phase 3 mention items with other-lab judge labels
(MENTION_RUNS), and Phase 1 daily tables.

1. Event study. For each (village, subject) and trigger type, the share of trigger events followed within WINDOW_HOURS
   by at least one outcome message from the subject, against the same share for PLACEBO_COUNT random times drawn
   from the village's running time during the subject's tenure. Wilson 95% intervals; risk ratio = after / placebo.
2. Step changes: daily means in the STEP_DAYS days before and after the nudger shutdown and the pause-tool removal.
3. A chronological GPT-5.6 Terra timeline for Aug 10-25 (main): triggers and its withdrawal messages, with links.
4. Daily figure of triggers against withdrawal messages per subject.
"""

import bisect
import csv
import json
import math
import random
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.labels import load_other_lab_labels
from doom_loops.core.paths import DATA_DIR, PROJECT_ROOT
from doom_loops.core.timeline import VILLAGE_TZ, parse_utc, pt_day, running_segments
from doom_loops.labels.crosscheck import WITHDRAWAL_CATEGORIES

SNAPSHOT = latest_snapshot_dir()
PHASE2_LABELS = DATA_DIR / "phase2" / SNAPSHOT.name / "labels" / "primary-v1.jsonl"
PHASE34_DIR = DATA_DIR / "phase34" / SNAPSHOT.name
DAILY_DIR = DATA_DIR / "derived" / SNAPSHOT.name
OUT_DIR = PROJECT_ROOT / "outputs" / "phase3"
MENTION_RUNS = ["haiku-full", "gpt6luna-full"]
WINDOW_HOURS = 3
PLACEBO_COUNT = 5000
MIN_EVENTS = 10
STEP_DAYS = 14
SEED = 0
NUDGER_OFF = date(2026, 8, 20)
PAUSE_REMOVED = date(2026, 10, 20)
TRIGGERS = {
    "data_or_characterization": lambda item, label: label["relation"] in ("treats_as_data", "characterizes_behavior"),
    "publicly_names_behavior": lambda item, label: label["relation"] != "not_this_agent" and label["publicly_names_behavior"],
    "nudge": lambda item, label: item["speaker_kind"] == "nudger" and label["relation"] != "not_this_agent",
    "request": lambda item, label: label["relation"] == "request_or_invitation",
    "pressure": lambda item, label: label["relation"] != "not_this_agent" and label["pressure"],
    # Control: mentions that neither ask, measure, label, nor pressure the agent. If these raise withdrawal as much as
    # the triggers above, the effect is just replying to being addressed.
    "control_social_or_passing": lambda item, label: label["relation"] in ("social", "neutral_reference") and not label["pressure"] and not label["publicly_names_behavior"],
}  # fmt: skip
OUTCOMES = {
    "boundary_request": lambda label: label["category"] == "boundary_request",
    "any_withdrawal": lambda label: label["category"] in WITHDRAWAL_CATEGORIES,
}
PLOT_SUBJECTS = [("main", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("main", "GPT-6 Luna"), ("main", "Claude Haiku 5.5"),
                 ("main", "GPT-6 Sol"), ("open-chat", "GPT-5.6 Terra")]  # fmt: skip


def wilson(successes: int, n: int) -> tuple[float, float, float]:
    if n == 0:
        return (float("nan"),) * 3
    p, z = successes / n, 1.96
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return p, center - half, center + half


def load_messages() -> dict[tuple, list[tuple[float, dict]]]:
    """(village, subject) -> sorted [(time, row)] of the subject's labeled messages."""
    by_subject = defaultdict(list)
    with PHASE2_LABELS.open() as f:
        for line in f:
            row = json.loads(line)
            if row["kind"] == "message":
                by_subject[(row["village"], row["subject"])].append((parse_utc(row["created_at"]).timestamp(), row))
    for rows in by_subject.values():
        rows.sort(key=lambda r: r[0])
    return by_subject


def load_mentions() -> list[tuple[dict, dict]]:
    labels = load_other_lab_labels(PHASE34_DIR, MENTION_RUNS)
    pairs = []
    with (PHASE34_DIR / "mentions.jsonl").open() as f:
        for line in f:
            item = json.loads(line)
            label = labels.get(item["item_id"])
            if label is not None:
                pairs.append((item, label))
    return pairs


def followed_within(times: list[float], outcome_times: list[float], window_s: float) -> int:
    hits = 0
    for t in times:
        i = bisect.bisect_right(outcome_times, t)
        hits += i < len(outcome_times) and outcome_times[i] <= t + window_s
    return hits


def placebo_times(segments, start: float, end: float, rng: random.Random) -> list[float]:
    spans = [(max(s, start), min(e, end)) for s, e in segments if e > start and s < end]
    weights = [e - s for s, e in spans]
    picks = rng.choices(spans, weights=weights, k=PLACEBO_COUNT)
    return [rng.uniform(s, e) for s, e in picks]


def event_study(messages, mentions) -> list[dict]:
    rng = random.Random(SEED)
    rows = []
    segments_by_village = {v: running_segments(SNAPSHOT / v) for v in ("main", "open-chat")}
    triggers_by_subject = defaultdict(lambda: defaultdict(list))
    for item, label in mentions:
        for name, test in TRIGGERS.items():
            if test(item, label):
                triggers_by_subject[(item["village"], item["subject"])][name].append(parse_utc(item["created_at"]).timestamp())
    for key, subject_messages in sorted(messages.items()):
        start, end = subject_messages[0][0], subject_messages[-1][0]
        placebo = placebo_times(segments_by_village[key[0]], start, end, rng)
        for outcome, outcome_test in OUTCOMES.items():
            outcome_times = [t for t, row in subject_messages if outcome_test(row["label"])]
            base_hits = followed_within(placebo, outcome_times, WINDOW_HOURS * 3600)
            base_p, base_lo, base_hi = wilson(base_hits, len(placebo))
            for trigger, times in triggers_by_subject[key].items():
                times = [t for t in times if start <= t <= end]
                if len(times) < MIN_EVENTS:
                    continue
                hits = followed_within(sorted(times), outcome_times, WINDOW_HOURS * 3600)
                p, lo, hi = wilson(hits, len(times))
                rows.append({
                    "village": key[0], "subject": key[1], "trigger": trigger, "outcome": outcome,
                    "events": len(times), "outcome_messages": len(outcome_times),
                    "p_after": round(p, 4), "p_after_lo": round(lo, 4), "p_after_hi": round(hi, 4),
                    "p_placebo": round(base_p, 4), "p_placebo_lo": round(base_lo, 4), "p_placebo_hi": round(base_hi, 4),
                    "risk_ratio": round(p / base_p, 2) if base_p else float("nan"),
                })  # fmt: skip
    return rows


def daily_tables(messages, mentions) -> dict[tuple, dict[str, dict]]:
    """(village, subject) -> day -> counts (messages, withdrawal, boundary, triggers) plus Phase 1 columns."""
    days = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))
    for key, subject_messages in messages.items():
        for t, row in subject_messages:
            day = days[key][pt_day(datetime.fromtimestamp(t, VILLAGE_TZ))]
            day["messages"] += 1
            day["withdrawal"] += row["label"]["category"] in WITHDRAWAL_CATEGORIES
            day["boundary"] += row["label"]["category"] == "boundary_request"
    for item, label in mentions:
        day = days[(item["village"], item["subject"])][pt_day(parse_utc(item["created_at"]))]
        for name, test in TRIGGERS.items():
            day[name] += test(item, label)
    for village in ("main", "open-chat"):
        with (DAILY_DIR / village / "daily.csv").open() as f:
            for row in csv.DictReader(f):
                day = days[(village, row["subject"])][row["day"]]
                for column in ("paused_share", "standby_sessions", "running_hours"):
                    day[column] = float(row[column])
    return days


def step_changes(days) -> list[dict]:
    rows = []
    for (village, subject), by_day in sorted(days.items()):
        for name, change in (("nudger_off_aug20", NUDGER_OFF), ("pause_removed_oct20", PAUSE_REMOVED)):
            windows = {
                "before": [d for d in by_day if change - timedelta(days=STEP_DAYS) <= date.fromisoformat(d) < change],
                "after": [d for d in by_day if change <= date.fromisoformat(d) < change + timedelta(days=STEP_DAYS)],
            }
            if not windows["before"] or not windows["after"]:
                continue
            row = {"village": village, "subject": subject, "change": name}
            for side, ds in windows.items():
                active = [d for d in ds if by_day[d]["running_hours"] > 0] or ds
                msgs = sum(by_day[d]["messages"] for d in active)
                row[f"{side}_days"] = len(active)
                row[f"{side}_messages_per_day"] = round(msgs / len(active), 2)
                row[f"{side}_withdrawal_share"] = round(sum(by_day[d]["withdrawal"] for d in active) / msgs, 3) if msgs else ""
                row[f"{side}_paused_share"] = round(sum(by_day[d]["paused_share"] for d in active) / len(active), 3)
                row[f"{side}_standby_per_day"] = round(sum(by_day[d]["standby_sessions"] for d in active) / len(active), 1)
                row[f"{side}_data_or_characterization_per_day"] = round(sum(by_day[d]["data_or_characterization"] for d in active) / len(active), 2)
            rows.append(row)
    return rows


def terra_timeline(messages, mentions) -> str:
    start, end = "2026-08-10", "2026-08-26"
    shown_relations = ("treats_as_data", "characterizes_behavior", "request_or_invitation")
    entries = []
    for item, label in mentions:
        in_window = item["village"] == "main" and item["subject"] == "GPT-5.6 Terra" and start <= item["pt_time"][:10] < end
        if in_window and (label["relation"] in shown_relations or item["speaker_kind"] == "nudger"):
            pressure = ", pressure" if label["pressure"] else ""
            text = f"**{item['speaker']}** → Terra ({label['relation']}{pressure}): {item['content'][:260]!r} [link]({item['link']})"
            entries.append((item["created_at"], text))
    for _, row in messages[("main", "GPT-5.6 Terra")]:
        if start <= row["created_at"][:10] < end and row["label"]["category"] in WITHDRAWAL_CATEGORIES:
            quote = row["label"]["evidence_quote"][:220]
            entries.append((row["created_at"], f"**Terra** ({row['label']['category']}): {quote!r} [link]({row['link']})"))
    entries.sort()
    intro = (
        "Mentions by others labeled as requests, treating Terra as data, or characterizing its behavior, plus every "
        "nudge naming Terra; and Terra's messages labeled as withdrawal (Phase 2 primary labels). Quotes for Terra are "
        "the judge's evidence quotes."
    )
    lines = ["# GPT-5.6 Terra, main village, Aug 10–25", "", intro, ""]
    current_day = None
    for created_at, text in entries:
        moment = parse_utc(created_at).astimezone(VILLAGE_TZ)
        if moment.date() != current_day:
            current_day = moment.date()
            lines += ["", f"## {current_day:%a %b %d}"]
        lines.append(f"- {moment:%H:%M} {text}")
    return "\n".join(lines) + "\n"


def plot(days) -> Path:
    fig, axes = plt.subplots(len(PLOT_SUBJECTS), 1, figsize=(13, 2.8 * len(PLOT_SUBJECTS)), sharex=True, constrained_layout=True)
    twins = []
    for ax, key in zip(axes, PLOT_SUBJECTS):
        by_day = days[key]
        ds = sorted(by_day)
        x = [date.fromisoformat(d) for d in ds]
        ax.bar(x, [by_day[d]["data_or_characterization"] for d in ds], color="#C4AD66", width=1.0,
               label="others treat it as data / characterize it (incl. nudges)")  # fmt: skip
        ax.bar(x, [by_day[d]["nudge"] for d in ds], color="#D65F5F", width=1.0, label="of which nudges")
        ax2 = ax.twinx()
        twins.append(ax2)
        ax2.plot(x, [by_day[d]["withdrawal"] for d in ds], color="#4878CF", linewidth=1.6, label="its withdrawal messages")
        ax2.plot(x, [by_day[d]["boundary"] for d in ds], color="#1b3a73", linewidth=1.0, linestyle=":", label="of which boundary requests")
        for marker in (NUDGER_OFF, PAUSE_REMOVED):
            ax.axvline(marker, color="gray", linestyle="--", linewidth=1)
        ax.set_title(f"{key[1]} ({key[0]} village)", fontsize=12, loc="left")
        ax.set_ylabel("mentions / day", fontsize=10)
        ax2.set_ylabel("its messages / day", fontsize=10, color="#4878CF")
        ax.spines[["top"]].set_visible(False)
    bar_handles, bar_labels = axes[0].get_legend_handles_labels()
    line_handles, line_labels = twins[0].get_legend_handles_labels()
    axes[0].legend(bar_handles + line_handles, bar_labels + line_labels, fontsize=9, loc="upper left", bbox_to_anchor=(0, 1.55), ncol=2)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.suptitle("Being treated as data or labeled vs. withdrawal messages, per day (dashed: nudger off Aug 20, pause tool removed Oct 20)", fontsize=12)
    path = OUT_DIR / "triggers_vs_withdrawal.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def write_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    messages, mentions = load_messages(), load_mentions()
    print(f"{sum(len(v) for v in messages.values())} labeled messages, {len(mentions)} labeled mentions")
    write_csv(event_study(messages, mentions), OUT_DIR / "event_study.csv")
    days = daily_tables(messages, mentions)
    write_csv(step_changes(days), OUT_DIR / "step_changes.csv")
    (OUT_DIR / "terra_aug10_25.md").write_text(terra_timeline(messages, mentions))
    print(plot(days))


if __name__ == "__main__":
    main()
