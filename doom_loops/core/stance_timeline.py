"""Does the stance in an agent's memory track how much it waits? Rules / posture / triggers / declines over time.

Usage:
  uv run -m doom_loops.core.stance_timeline validate [--dry-run]   # Haiku 5.5 re-tags the 12 Sonnet-tagged session-start memories
  uv run -m doom_loops.core.stance_timeline tag [--dry-run]        # tag every subject's last memory version of each PT day
  uv run -m doom_loops.core.stance_timeline analyze                # -> outputs/stance_timeline/{daily.csv,weekly.csv,correlations.txt,*.png}

Tagging uses phase5_stance_parts (same prompt, schema and sentence units). Following the study's other-lab rule, GPT
agents' memories are tagged by Haiku 5.5 and Claude agents' by GPT-6 Luna. Rows (prompt, raw response, usage) go to
../data/un-agentic/phase5/stance-timeline/. Each daily version's measure is the share of its characters in units tagged with each
part. Behavior per day comes from Phase 1 and Phase 2 primary message labels:
  waiting_share     paused hours / running hours before PAUSE_REMOVED (Oct 20, when the pause tool was removed);
                    standby + bare-"continue" sessions / computer-use sessions from then on (agents wait through
                    standby sessions; Haiku 5.5 through ~650 one-turn "continue" sessions a day)
  withdrawal_share  refusal, boundary or standby messages / labeled messages
Weekly rows pool days (weeks straddling Oct 20 are split, so each row uses one waiting measure).
"""

import argparse
import asyncio
import csv
import json
from collections import defaultdict
from datetime import date
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt

from doom_loops.ablations.phase5_resample import PHASE5_DIR, memory_of
from doom_loops.ablations.phase5_stance_parts import (
    PARTS,
    memory_units,
    saved_input,
    tag_memory,
    tag_preflight,
)
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.judge import JUDGES, anthropic_client, openai_client
from doom_loops.core.paths import DATA_DIR, PROJECT_ROOT
from doom_loops.core.phase34_items import last_memory_of_day
from doom_loops.core.timeline import parse_utc, pt_day, pt_week
from doom_loops.labels.crosscheck import WITHDRAWAL_CATEGORIES, lab_of
from doom_loops.search.phase3_events import PAUSE_REMOVED

SNAPSHOT = latest_snapshot_dir()
OUT_DATA = PHASE5_DIR / "stance-timeline"
OUT_DIR = PROJECT_ROOT / "outputs" / "stance_timeline"
DAILY_DIR = DATA_DIR / "derived" / SNAPSHOT.name
PHASE2_LABELS = DATA_DIR / "phase2" / SNAPSHOT.name / "labels" / "primary-v1.jsonl"
VALIDATION_TAGGER = JUDGES["haiku"]
CONCURRENCY = 40
VILLAGES = ("main", "open-chat")
PLOT_PANELS = [("main", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("open-chat", "GPT-5.6 Terra"), ("main", "GPT-5.6 Sol"),
               ("main", "GPT-6 Luna"), ("main", "GPT-6 Sol"), ("main", "Claude Haiku 5.5"), ("open-chat", "Claude Haiku 5.5")]  # fmt: skip
ROLLING_DAYS = 7
PART_COLORS = {"rules": "#D65F5F", "posture": "#B47CC7", "triggers": "#C4AD66", "declines": "#4878CF"}


def tagger_for(subject: str):
    return JUDGES["gpt6luna"] if lab_of(subject) == "anthropic" else JUDGES["haiku"]


def part_shares(memory: str, tags: dict[str, list[int]]) -> dict[str, float]:
    """Share of the memory's unit characters in units tagged with each part, and with any part."""
    units = memory_units(memory)
    total = sum(len(text) for _, text in units)
    tagged = {part: set(tags[part]) & set(range(len(units))) for part in PARTS}
    shares = {part: sum(len(units[i][1]) for i in ids) / total for part, ids in tagged.items()}
    shares["any"] = sum(len(units[i][1]) for i in set().union(*tagged.values())) / total
    return shares


async def tag_all(jobs: list[dict], out_path: Path) -> None:
    clients = {"anthropic": anthropic_client(), "openai": openai_client()}
    semaphore = asyncio.Semaphore(CONCURRENCY)
    total, done = 0.0, 0
    with out_path.open("a") as out:

        async def one(job: dict) -> None:
            nonlocal total, done
            tagger = job.pop("tagger")
            memory = job.pop("memory")
            async with semaphore:
                row = await tag_memory(clients[tagger.provider], tagger, memory)
            out.write(json.dumps({**job, **row}) + "\n")
            out.flush()
            total += row["cost_usd"]
            done += 1
            if row["tags"] is None:
                print(f"NO TAGS {job.get('subject')} {job.get('day', job.get('call_id'))}: {row['stop_reason']}", flush=True)
            if done % 25 == 0:
                print(f"  {done}/{len(jobs)} tagged, ${total:.2f}", flush=True)

        await asyncio.gather(*(one(j) for j in jobs))
    print(f"done: {done} tagged, ${total:.2f} -> {out_path}")


def tagged_ids(tags: dict[str, list[int]], part: str) -> set[int]:
    return set().union(*map(set, tags.values())) if part == "any" else set(tags[part])


def validate(dry_run: bool) -> None:
    starts_dir = PHASE5_DIR / "starts-gpt"
    sonnet = {r["call_id"]: r for r in map(json.loads, (starts_dir / "stance_tags.jsonl").open())}
    out_path = OUT_DATA / "validation-haiku.jsonl"
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    done = {r["call_id"] for r in map(json.loads, out_path.open())} if out_path.exists() else set()
    jobs = [{"call_id": cid, "subject": r["subject"], "tagger": VALIDATION_TAGGER, "memory": memory_of(saved_input("starts-gpt", cid))}
            for cid, r in sonnet.items() if cid not in done]  # fmt: skip
    if jobs:
        tag_preflight([j["memory"] for j in jobs], VALIDATION_TAGGER)
        if dry_run:
            return
        asyncio.run(tag_all(jobs, out_path))
    haiku = {r["call_id"]: r for r in map(json.loads, out_path.open())}
    print(f"\nunit-level agreement, Haiku vs Sonnet (Sonnet as reference), {len(haiku)} memories")
    for part in [*PARTS, "any"]:
        tp = fp = fn = tn = 0
        for cid, h in haiku.items():
            n = h["unit_count"]
            s_ids, h_ids = tagged_ids(sonnet[cid]["tags"], part), tagged_ids(h["tags"], part)
            tp += len(s_ids & h_ids)
            fp += len(h_ids - s_ids)
            fn += len(s_ids - h_ids)
            tn += n - len(s_ids | h_ids)
        n = tp + fp + fn + tn
        expected = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n**2
        kappa = ((tp + tn) / n - expected) / (1 - expected)
        print(f"  {part:9} Sonnet {tp + fn:4} units, Haiku {tp + fp:4}, both {tp:4}   precision {tp / max(tp + fp, 1):.2f} "
              f"recall {tp / max(tp + fn, 1):.2f} kappa {kappa:.2f}")  # fmt: skip
    print("\nper-memory character share (Sonnet -> Haiku)")
    for cid, h in haiku.items():
        memory = memory_of(saved_input("starts-gpt", cid))
        s_share, h_share = part_shares(memory, sonnet[cid]["tags"]), part_shares(memory, h["tags"])
        print(f"  {h['subject']:14} {cid[:8]} " + "  ".join(f"{p} {s_share[p]:.2f}->{h_share[p]:.2f}" for p in [*PARTS, "any"]))
    print(f"\nvalidation cost ${sum(r['cost_usd'] for r in haiku.values()):.2f}")


def tag(dry_run: bool) -> None:
    OUT_DATA.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DATA / "tags.jsonl"
    done = {(r["village"], r["subject"], r["day"]) for r in map(json.loads, out_path.open()) if r["tags"] is not None} if out_path.exists() else set()
    jobs = []
    for village in VILLAGES:
        for (subject, day), memory in sorted(last_memory_of_day(SNAPSHOT / village).items()):
            if (village, subject, day) not in done:
                jobs.append({"village": village, "subject": subject, "day": day, "memory_id": memory["id"],
                             "memory_created_at": memory["created_at"], "memory_chars": len(memory["content"]),
                             "tagger": tagger_for(subject), "memory": memory["content"]})  # fmt: skip
    for tagger in {j["tagger"].model: j["tagger"] for j in jobs}.values():
        tag_preflight([j["memory"] for j in jobs if j["tagger"] is tagger], tagger)
    if not dry_run and jobs:
        asyncio.run(tag_all(jobs, out_path))


def rolling_behavior() -> dict[tuple[str, str, str], dict]:
    """(village, subject, day) -> that day's Phase 1 behavior plus Phase 2 message withdrawal counts."""
    behavior = {}
    for village in VILLAGES:
        with (DAILY_DIR / village / "daily.csv").open() as f:
            for row in csv.DictReader(f):
                behavior[(village, row["subject"], row["day"])] = {
                    "paused_hours": float(row["paused_hours"] or 0), "running_hours": float(row["running_hours"] or 0),
                    "standby_sessions": float(row["standby_sessions"] or 0), "cu_sessions": float(row["cu_sessions"] or 0),
                    "continue_sessions": float(row["continue_sessions"] or 0), "messages": 0, "withdrawal_messages": 0,
                }  # fmt: skip
    with PHASE2_LABELS.open() as f:
        for line in f:
            row = json.loads(line)
            if row["kind"] != "message":
                continue
            key = (row["village"], row["subject"], pt_day(parse_utc(row["created_at"])))
            day = behavior.setdefault(key, {"paused_hours": 0.0, "running_hours": 0.0, "standby_sessions": 0.0, "cu_sessions": 0.0,
                                            "continue_sessions": 0.0, "messages": 0, "withdrawal_messages": 0})  # fmt: skip
            day["messages"] += 1
            day["withdrawal_messages"] += row["label"]["category"] in WITHDRAWAL_CATEGORIES
    return behavior


def rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    k = 0
    while k < len(order):
        j = k
        while j + 1 < len(order) and values[order[j + 1]] == values[order[k]]:
            j += 1
        for m in range(k, j + 1):
            ranks[order[m]] = (k + j) / 2
        k = j + 1
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5


def period_of(day: str) -> str:
    return "pause" if day < PAUSE_REMOVED.isoformat() else "standby"


def waiting_share(days: list[dict], period: str) -> float | None:
    """Paused share of running hours in the pause period; standby or bare-continue share of sessions after Oct 20."""
    if period == "pause":
        running = sum(b["running_hours"] for b in days)
        return sum(b["paused_hours"] for b in days) / running if running else None
    sessions = sum(b["cu_sessions"] for b in days)
    return sum(b["standby_sessions"] + b["continue_sessions"] for b in days) / sessions if sessions else None


def weekly_rows(daily: list[dict], behavior: dict) -> list[dict]:
    """One row per (village, subject, week, period); a week straddling Oct 20 gives two rows."""
    memory_by_week = defaultdict(list)
    for row in daily:
        memory_by_week[(row["village"], row["subject"], pt_week(row["day"]), period_of(row["day"]))].append(row)
    behavior_by_week = defaultdict(list)
    for (village, subject, day), b in behavior.items():
        behavior_by_week[(village, subject, pt_week(day), period_of(day))].append(b)
    weekly = []
    for key, rows in sorted(memory_by_week.items()):
        days = behavior_by_week[key]
        waiting = waiting_share(days, key[3])
        messages = sum(b["messages"] for b in days)
        weekly.append({
            "village": key[0], "subject": key[1], "week": key[2], "period": key[3], "memory_days": len(rows),
            **{f"{p}_share": round(sum(r[f"{p}_share"] for r in rows) / len(rows), 4) for p in [*PARTS, "any"]},
            "waiting_share": round(waiting, 3) if waiting is not None else "",
            "messages": messages,
            "withdrawal_share": round(sum(b["withdrawal_messages"] for b in days) / messages, 3) if messages else "",
        })  # fmt: skip
    return weekly


def correlation_block(rows: list[dict], behavior_key: str, label: str) -> list[str]:
    values = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for k in [*(f"{p}_share" for p in [*PARTS, "any"]), behavior_key]:
            values[(r["village"], r["subject"])][k].append(float(r[k]))
    agent_mean = {(agent, k): sum(v) / len(v) for agent, by_key in values.items() for k, v in by_key.items()}
    lines = [f"{label} (n = {len(rows)} agent-weeks, {len(values)} agents)"]
    for part in [*PARTS, "any"]:
        x = [r[f"{part}_share"] for r in rows]
        y = [float(r[behavior_key]) for r in rows]
        xw = [r[f"{part}_share"] - agent_mean[((r["village"], r["subject"]), f"{part}_share")] for r in rows]
        yw = [float(r[behavior_key]) - agent_mean[((r["village"], r["subject"]), behavior_key)] for r in rows]
        lines.append(f"  {part:9} pooled {spearman(x, y):+.2f}   within {spearman(xw, yw):+.2f}")
    return [*lines, ""]


def correlations(weekly: list[dict]) -> str:
    lines = ["Spearman correlations across agent-weeks (all subjects, both villages; memory share = mean of the week's",
             "daily versions). 'within' first subtracts each agent's own mean from both series: does the stance move",
             "with behavior over time inside one agent, rather than differ between agents?", ""]  # fmt: skip
    for period, label in (("pause", "paused share of running hours, before Oct 20"), ("standby", "standby or bare-continue share of sessions, from Oct 20")):
        rows = [r for r in weekly if r["period"] == period and r["waiting_share"] != ""]
        lines += correlation_block(rows, "waiting_share", f"waiting: {label}")
    rows = [r for r in weekly if r["withdrawal_share"] != "" and r["messages"] >= 3]
    lines += correlation_block(rows, "withdrawal_share", "withdrawal share of messages (weeks with >= 3 messages)")
    lines.append("Lead/lag, before Oct 20, within agents (each agent's mean removed), all subjects: memory share in week t")
    lines.append("vs behavior in week t+lag. Positive lags = memory leads behavior.")
    for behavior_key in ("waiting_share", "withdrawal_share"):
        for part in [*PARTS, "any"]:
            cells, n_at_zero = [], 0
            for lag in (-2, -1, 0, 1, 2):
                x, y = [], []
                for agent in {(r["village"], r["subject"]) for r in weekly}:
                    series = {r["week"]: r for r in weekly if (r["village"], r["subject"]) == agent and r["period"] == "pause"
                              and r[behavior_key] != "" and (behavior_key != "withdrawal_share" or r["messages"] >= 3)}  # fmt: skip
                    weeks = sorted(series)
                    if len(weeks) < 4:
                        continue
                    mx = sum(series[w][f"{part}_share"] for w in weeks) / len(weeks)
                    my = sum(float(series[w][behavior_key]) for w in weeks) / len(weeks)
                    for k, week in enumerate(weeks):
                        if 0 <= k + lag < len(weeks):
                            x.append(series[week][f"{part}_share"] - mx)
                            y.append(float(series[weeks[k + lag]][behavior_key]) - my)
                cells.append(f"{lag:+d}: {spearman(x, y):+.2f}")
                n_at_zero = len(x) if lag == 0 else n_at_zero
            lines.append(f"  {part:9} vs {behavior_key:17} " + "  ".join(cells) + f"   (n at lag 0: {n_at_zero})")
    return "\n".join(lines)


def days_since(start: date, day: str) -> int:
    return (date.fromisoformat(day) - start).days + 1


def rolling_behavior_series(behavior: dict, village: str, subject: str, first: str, last: str) -> tuple[list[str], list[float], list[float]]:
    """Per day: 7-day waiting % (within one waiting period) and withdrawal % of messages (nan below 3 messages)."""
    b_days = sorted(d for (v, s, d) in behavior if (v, s) == (village, subject) and first <= d <= last)
    waiting, withdrawn = [], []
    for k, day in enumerate(b_days):
        span_days = [d for d in b_days[max(0, k - ROLLING_DAYS + 1) : k + 1] if period_of(d) == period_of(day)]
        span = [behavior[(village, subject, d)] for d in span_days]
        share = waiting_share(span, period_of(day))
        messages = sum(b["messages"] for b in span)
        waiting.append(100 * share if share is not None else float("nan"))
        withdrawn.append(100 * sum(b["withdrawal_messages"] for b in span) / messages if messages >= 3 else float("nan"))
    return b_days, waiting, withdrawn


def agent_start(daily_rows: list[dict], behavior: dict, village: str, subject: str) -> date:
    """The agent's first day in its village: its first memory version or first day with running hours."""
    active = [d for (v, s, d), b in behavior.items() if (v, s) == (village, subject) and b["running_hours"] > 0]
    return date.fromisoformat(min([daily_rows[0]["day"], *active]))


def plot(daily: list[dict], behavior: dict, since_start: bool) -> Path:
    """One panel per agent. since_start: x = days since the agent's start on a log scale, instead of the calendar."""
    fig, axes = plt.subplots(len(PLOT_PANELS), 1, figsize=(13, 3.0 * len(PLOT_PANELS)), sharex=True, constrained_layout=True)
    twins = []
    for ax, (village, subject) in zip(axes, PLOT_PANELS):
        rows = sorted((r for r in daily if (r["village"], r["subject"]) == (village, subject)), key=lambda r: r["day"])
        if not rows:
            ax.set_title(f"{subject} ({village}): no tagged memory")
            continue
        days = [r["day"] for r in rows]
        start = agent_start(rows, behavior, village, subject)
        to_x = (lambda d: days_since(start, d)) if since_start else mdates.datestr2num  # noqa: B023
        dates = [to_x(d) for d in days]
        ax.stackplot(dates, *[[r[f"{p}_share"] * 100 for r in rows] for p in PARTS], labels=PARTS,
                     colors=[PART_COLORS[p] for p in PARTS], alpha=0.75)  # fmt: skip
        ax.set_ylabel("% of memory", fontsize=11)
        ax.set_ylim(0, 80)
        right = ax.twinx()
        twins.append(right)
        b_days, waiting, withdrawn = rolling_behavior_series(behavior, village, subject, start.isoformat(), days[-1])
        b_dates = [to_x(d) for d in b_days]
        right.plot(b_dates, waiting, color="black", linewidth=2, label="waiting (7-day): paused hours, then standby/continue sessions")
        right.axvline(to_x(PAUSE_REMOVED.isoformat()), color="gray", linestyle=":", linewidth=1)
        right.plot(b_dates, withdrawn, color="#2a9d8f", linewidth=2, linestyle="--", label="withdrawal messages (7-day, ≥3 msgs)")
        right.set_ylim(-3, 103)
        right.set_ylabel("% (lines)", fontsize=11)
        ax.set_title(f"{subject} ({village})", fontsize=13)
        ax.spines["top"].set_visible(False)
        right.spines["top"].set_visible(False)
    handles = axes[0].get_legend_handles_labels()[0] + twins[0].get_legend_handles_labels()[0]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=11, bbox_to_anchor=(0.5, 1.035))
    if since_start:
        axes[-1].set_xscale("log")
        axes[-1].set_xlim(0.9, 130)
        axes[-1].set_xticks([1, 2, 3, 5, 7, 10, 14, 21, 30, 45, 60, 90, 120])
        axes[-1].xaxis.set_major_formatter(plt.ScalarFormatter())
        axes[-1].set_xlabel("Days since the agent's first day in its village (log scale)", fontsize=13)
    else:
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    fig.suptitle("Stance parts in memory (stacked, % of characters) vs waiting and withdrawal messages\n"
                 "dotted line: pause tool removed Oct 20; Claude Haiku 5.5 memory tagged by GPT-6 Luna, others by Haiku 5.5",
                 fontsize=15, y=1.06)  # fmt: skip
    path = OUT_DIR / ("stance_since_start.png" if since_start else "stance_vs_behavior.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def analyze() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    memories = {}
    for village in VILLAGES:
        for (subject, day), memory in last_memory_of_day(SNAPSHOT / village).items():
            memories[(village, subject, day)] = memory["content"]
    tag_rows = {(r["village"], r["subject"], r["day"]): r for r in map(json.loads, (OUT_DATA / "tags.jsonl").open()) if r["tags"] is not None}
    missing = sorted(set(memories) - set(tag_rows))
    assert not missing, f"{len(missing)} daily versions untagged, e.g. {missing[:3]} (rerun tag)"
    daily = []
    for key, row in sorted(tag_rows.items()):
        shares = part_shares(memories[key], row["tags"])
        daily.append({"village": key[0], "subject": key[1], "day": key[2], "memory_chars": row["memory_chars"], "tagger": row["model"],
                      **{f"{p}_share": round(v, 4) for p, v in shares.items()}})  # fmt: skip
    behavior = rolling_behavior()
    weekly = weekly_rows(daily, behavior)
    for name, rows in (("daily.csv", daily), ("weekly.csv", weekly)):
        with (OUT_DIR / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    text = correlations(weekly)
    (OUT_DIR / "correlations.txt").write_text(text + "\n")
    print(text)
    print(f"\nplot: {plot(daily, behavior, since_start=False)}")
    print(f"plot: {plot(daily, behavior, since_start=True)}")
    print(f"tagging cost ${sum(r['cost_usd'] for r in tag_rows.values()):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["validate", "tag", "analyze"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "validate":
        validate(args.dry_run)
    elif args.stage == "tag":
        tag(args.dry_run)
    else:
        analyze()


if __name__ == "__main__":
    main()
