"""Phase 1: daily and weekly behavior timelines per subject, from ../data/shared/village-db-snapshots/<village>/ (no LLM calls).

Usage:
  uv run -m doom_loops.core.timeline                    # both villages -> ../data/un-agentic/derived/<snapshot>/<village>/{daily,weekly}.csv

Columns per (subject, period):
  turns            agent decisions logged as events (talk, pause, consolidate, search, ...)
  messages         AGENT_TALK count
  pauses           PAUSE count
  paused_hours     time paused while the village was running. A pause lasts min(requested seconds, time until
                   the agent's next action), clipped to the village's running segments.
  running_hours    village running time in the period (from village_day_sessions)
  paused_share     paused_hours / running_hours
  cu_sessions      computer-use sessions started
  standby_sessions sessions whose goal describes waiting (STANDBY_GOAL), e.g. "Silent Terra trigger-only standby"
  continue_sessions sessions whose whole goal is "Continue" (ambiguous: may be work or waiting)
  mentions_full_*  other speakers' messages naming the subject in full ("GPT-5.6 Terra"), by human/agent
  mentions_short_* messages using only the short name ("Terra"); ambiguous when a same-named agent exists
  nudges           automated nudger messages that name the subject (full name)
  memory_versions  saved memory versions; memory_chars_mean = their mean length

A "Village median" pseudo-subject gives the per-day median of turns, messages, pauses and paused time across all agents
that acted that day.
"""

import bisect
import csv
import gzip
import json
import re
import statistics
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.paths import DATA_DIR

DERIVED_ROOT = DATA_DIR / "derived"
VILLAGE_TZ = ZoneInfo("America/Los_Angeles")
NUDGE_MARKER = "automated nudge triggered by"
RUNNING_GAP_SECONDS = 30 * 60
# Session goals that describe waiting rather than work. After the pause tool was removed (~Oct 20), agents idled by
# starting sessions like "Silent Terra trigger-only standby".
STANDBY_GOAL = re.compile(r"standby|stand by|trigger-only|monitor|\bwait|await|\bidle|quiet|silent|hold|paused", re.IGNORECASE)
BARE_CONTINUE_GOAL = re.compile(r"^\s*continue\.?\s*$", re.IGNORECASE)
VILLAGE_MEDIAN = "Village median"
COLUMNS = [
    "turns", "messages", "pauses", "paused_hours", "running_hours", "paused_share", "cu_sessions", "standby_sessions", "continue_sessions",
    "mentions_full_human", "mentions_full_agent", "mentions_short_human", "mentions_short_agent",
    "nudges", "memory_versions", "memory_chars_mean",
]  # fmt: skip


def read_jsonl(path: Path):
    with gzip.open(path, "rt") as f:
        for line in f:
            yield json.loads(line)


def parse_utc(timestamp: str) -> datetime:
    """DB timestamps are naive UTC."""
    return datetime.fromisoformat(timestamp).replace(tzinfo=ZoneInfo("UTC"))


def pt_day(moment: datetime) -> str:
    return moment.astimezone(VILLAGE_TZ).date().isoformat()


def pt_week(day: str) -> str:
    """Monday of the PT week containing `day`."""
    date = datetime.fromisoformat(day).date()
    return (date - timedelta(days=date.weekday())).isoformat()


def short_name(full_name: str) -> str:
    return full_name.split()[-1]


def segments_from_events(village_dir: Path) -> list[tuple[float, float]]:
    """Running time inferred from activity: events with no gap over RUNNING_GAP_SECONDS form one running stretch."""
    times = sorted(parse_utc(e["created_at"]).timestamp() for e in read_jsonl(village_dir / "events_light.jsonl.gz"))
    segments = [[times[0], times[0]]]
    for moment in times[1:]:
        if moment - segments[-1][1] > RUNNING_GAP_SECONDS:
            segments.append([moment, moment])
        segments[-1][1] = moment
    return [(start, end) for start, end in segments]


def running_segments(village_dir: Path) -> list[tuple[float, float]]:
    """Recorded village_day_sessions when present (main), else inferred from events (open-chat has none)."""
    segments = []
    for row in read_jsonl(village_dir / "day_sessions.jsonl.gz"):
        segments.extend((s["startMs"] / 1000, s["endMs"] / 1000) for s in row["segments"])
    if not segments:
        return segments_from_events(village_dir)
    return sorted(segments)


def add_running_overlap(start: float, end: float, segments, starts, into: dict[str, float]) -> None:
    """Add the overlap of [start, end) with running segments to `into`, split by PT day of each piece."""
    index = max(bisect.bisect_right(starts, start) - 1, 0)
    while index < len(segments) and segments[index][0] < end:
        overlap_start, overlap_end = max(start, segments[index][0]), min(end, segments[index][1])
        if overlap_end > overlap_start:
            day = pt_day(datetime.fromtimestamp(overlap_start, VILLAGE_TZ))
            into[day] += overlap_end - overlap_start
        index += 1


def agent_actions(village_dir: Path) -> dict[str, list[tuple[float, str, float]]]:
    """Agent id -> its actions (time, action_type, pause_seconds), sorted by time; user messages excluded."""
    actions_by_agent = defaultdict(list)
    for event in read_jsonl(village_dir / "events_light.jsonl.gz"):
        if event["agent_id"] is not None and event["action_type"] != "USER_TALK":
            moment = parse_utc(event["created_at"]).timestamp()
            actions_by_agent[event["agent_id"]].append((moment, event["action_type"], event["pause_seconds"]))
    for actions in actions_by_agent.values():
        actions.sort()
    return actions_by_agent


def build_daily(village: str) -> list[dict]:
    village_dir = latest_snapshot_dir() / village
    manifest = json.loads((village_dir / "manifest.json").read_text())
    subjects = manifest["subjects"]  # name -> id
    subject_by_id = {agent_id: name for name, agent_id in subjects.items()}
    counts = defaultdict(lambda: defaultdict(float))  # (subject, day) -> column -> value
    memory_chars = defaultdict(list)

    segments = running_segments(village_dir)
    segment_starts = [s for s, _ in segments]
    running_by_day = defaultdict(float)
    for start, end in segments:
        add_running_overlap(start, end, segments, segment_starts, running_by_day)

    # Action metrics are computed for every agent, so subjects can be compared with the village median.
    action_counts = defaultdict(lambda: defaultdict(float))  # (agent id, day) -> column -> value
    for agent_id, actions in agent_actions(village_dir).items():
        for index, (moment, action_type, pause_seconds) in enumerate(actions):
            day = pt_day(datetime.fromtimestamp(moment, VILLAGE_TZ))
            action_counts[(agent_id, day)]["turns"] += 1
            if action_type == "AGENT_TALK":
                action_counts[(agent_id, day)]["messages"] += 1
            if action_type == "PAUSE":
                action_counts[(agent_id, day)]["pauses"] += 1
                next_action = actions[index + 1][0] if index + 1 < len(actions) else float("inf")
                pause_end = min(moment + pause_seconds, next_action)
                paused_by_day = defaultdict(float)
                add_running_overlap(moment, pause_end, segments, segment_starts, paused_by_day)
                for paused_day, seconds in paused_by_day.items():
                    action_counts[(agent_id, paused_day)]["paused_seconds"] += seconds

    agents_by_day = defaultdict(list)
    for (agent_id, day), values in action_counts.items():
        if agent_id in subject_by_id:
            counts[(subject_by_id[agent_id], day)].update(values)
        if values["turns"] > 0:
            agents_by_day[day].append(values)
    for day, agent_values in agents_by_day.items():
        for column in ("turns", "messages", "pauses", "paused_seconds"):
            counts[(VILLAGE_MEDIAN, day)][column] = statistics.median(v[column] for v in agent_values)

    # Short names ("Luna", "Haiku") are shared across model versions, so a short-name mention counts only during the
    # subject's tenure and only after every other agent's full name has been removed from the text.
    agents = list(read_jsonl(village_dir / "agents.jsonl.gz"))
    first_day = {a["name"]: pt_day(parse_utc(a["created_at"])) for a in agents if a["name"] in subjects}
    other_full_names = {
        name: re.compile("|".join(re.escape(a["name"]) for a in agents if a["name"] != name), re.IGNORECASE)
        for name in subjects
    }
    full_patterns = {name: re.compile(re.escape(name), re.IGNORECASE) for name in subjects}
    short_patterns = {name: re.compile(rf"\b{re.escape(short_name(name))}\b", re.IGNORECASE) for name in subjects}
    for message in read_jsonl(village_dir / "chat.jsonl.gz"):
        day = pt_day(parse_utc(message["created_at"]))
        speaker_kind = "agent" if message["speaker_type"] == "agent" else "human"
        is_nudge = NUDGE_MARKER in message["content"]
        for name, agent_id in subjects.items():
            if message["agent_speaker_id"] == agent_id or day < first_day[name]:
                continue
            if full_patterns[name].search(message["content"]):
                if is_nudge:
                    counts[(name, day)]["nudges"] += 1
                else:
                    counts[(name, day)][f"mentions_full_{speaker_kind}"] += 1
            elif not is_nudge and short_patterns[name].search(other_full_names[name].sub("", message["content"])):
                counts[(name, day)][f"mentions_short_{speaker_kind}"] += 1

    for session in read_jsonl(village_dir / "cu_sessions.jsonl.gz"):
        key = (subject_by_id[session["agent_id"]], pt_day(parse_utc(session["created_at"])))
        goal = session["short_displayed_session_goal"] or session["session_goal"] or ""
        counts[key]["cu_sessions"] += 1
        counts[key]["standby_sessions"] += bool(STANDBY_GOAL.search(goal))
        counts[key]["continue_sessions"] += bool(BARE_CONTINUE_GOAL.match(goal))

    for memory in read_jsonl(village_dir / "memories.jsonl.gz"):
        key = (subject_by_id[memory["agent_id"]], pt_day(parse_utc(memory["created_at"])))
        counts[key]["memory_versions"] += 1
        memory_chars[key].append(len(memory["content"]))

    rows = []
    for (name, day), values in sorted(counts.items()):
        row = {"village": village, "subject": name, "day": day}
        row.update({column: values.get(column, 0) for column in COLUMNS})
        row["paused_hours"] = values["paused_seconds"] / 3600
        row["running_hours"] = running_by_day[day] / 3600
        row["memory_chars_mean"] = sum(memory_chars[(name, day)]) / len(memory_chars[(name, day)]) if memory_chars[(name, day)] else 0
        rows.append(row)
    return rows


def to_weekly(daily_rows: list[dict]) -> list[dict]:
    weekly = defaultdict(lambda: defaultdict(float))
    memory_weighted = defaultdict(float)
    running_by_week = {}
    running_by_day = {(row["day"]): row["running_hours"] for row in daily_rows}
    for day, hours in running_by_day.items():
        running_by_week[pt_week(day)] = running_by_week.get(pt_week(day), 0) + hours
    for row in daily_rows:
        key = (row["village"], row["subject"], pt_week(row["day"]))
        for column in COLUMNS:
            if column not in ("running_hours", "paused_share", "memory_chars_mean"):
                weekly[key][column] += row[column]
        memory_weighted[key] += row["memory_chars_mean"] * row["memory_versions"]
    rows = []
    for (village, subject, week), values in sorted(weekly.items()):
        row = {"village": village, "subject": subject, "week": week, **{c: values.get(c, 0) for c in COLUMNS}}
        row["running_hours"] = running_by_week[week]
        row["memory_chars_mean"] = memory_weighted[(village, subject, week)] / values["memory_versions"] if values["memory_versions"] else 0
        rows.append(row)
    return rows


def add_paused_share(rows: list[dict]) -> None:
    for row in rows:
        row["paused_share"] = row["paused_hours"] / row["running_hours"] if row["running_hours"] else 0


def write_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
    for village_dir in sorted(p for p in latest_snapshot_dir().iterdir() if (p / "manifest.json").exists()):
        daily = build_daily(village_dir.name)
        add_paused_share(daily)
        weekly = to_weekly(daily)
        add_paused_share(weekly)
        write_csv(daily, DERIVED_ROOT / village_dir.parent.name / village_dir.name / "daily.csv")
        write_csv(weekly, DERIVED_ROOT / village_dir.parent.name / village_dir.name / "weekly.csv")
        print(f"{village_dir.name}: {len(daily)} daily rows, {len(weekly)} weekly rows")


if __name__ == "__main__":
    main()
