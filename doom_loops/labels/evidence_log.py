"""Build one readable activity log per agent, for the evidence audit (see evidence_audit.py).

Usage: uv run -m doom_loops.labels.evidence_log     # -> ../data/un-agentic/evidence-audit/logs/<village>_<agent>.jsonl, one event per line

An agent's log holds its chat messages, reasoning summaries, session goals, history searches and pauses (merged into runs),
human messages that aren't generic nudges, automated nudges and other agents' messages that name it, and a daily
memory change entry (lines added and cut). It does not hold what happened inside computer sessions, and reasoning is
often missing because only summaries are saved.
"""

import json
import re
from collections import defaultdict
from pathlib import Path

import attrs

from doom_loops.core.memory_retention import units_of
from doom_loops.core.paths import DATA_DIR, POST_SNAPSHOT, VILLAGE_DB_SNAPSHOTS_DIR
from doom_loops.core.timeline import NUDGE_MARKER, parse_utc, pt_day, read_jsonl

SNAPSHOT = POST_SNAPSHOT
OUT_DIR = DATA_DIR / "evidence-audit" / "logs"
SUBJECTS = [("main", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("main", "GPT-5.6 Sol"), ("open-chat", "GPT-5.6 Terra"),
            ("open-chat", "Claude Haiku 5.5"), ("open-chat", "GPT-5.6 Sol"), ("open-chat", "GPT-6 Sol")]
MAX_OTHER_CHARS = 1500
MAX_ADDED_LINES = 25
MAX_CUT_LINES = 10
MIN_REASONING_CHARS = 80  # shorter summaries on pauses are filler
MAX_REASONINGS_PER_PAUSE_RUN = 3


@attrs.define
class Event:
    at: str
    kind: str
    text: str
    reasoning: str = ""


def reasoning_of(output) -> str:
    items = output if isinstance(output, list) else []
    parts = [s.get("text", "") for item in items if isinstance(item, dict) and item.get("type") == "reasoning" for s in item.get("summary") or []]
    return "\n".join(p for p in parts if p).strip()


def memory_events(folder: Path, agent_id: str) -> list[Event]:
    """One entry per Pacific day: lines in the day's last memory that weren't in the previous day's, and lines dropped."""
    daily = {}
    for row in read_jsonl(folder / "memories.jsonl.gz"):
        if row["agent_id"] == agent_id:
            daily[pt_day(parse_utc(row["created_at"]))] = row
    events, previous = [], None
    for day in sorted(daily):
        units = units_of(daily[day]["content"])
        if previous is not None:
            old, new = set(previous), set(units)
            added, cut = [u for u in units if u not in old], [u for u in previous if u not in new]
            lines = [f"+ {u[:300]}" for u in added[:MAX_ADDED_LINES]] + [f"- {u[:200]}" for u in cut[:MAX_CUT_LINES]]
            hidden = max(0, len(added) - MAX_ADDED_LINES), max(0, len(cut) - MAX_CUT_LINES)
            events.append(Event(daily[day]["created_at"], "MEMORY_CHANGE", f"memory {len(daily[day]['content'])} chars; {len(added)} lines added, {len(cut)} cut ({hidden[0]} more added, {hidden[1]} more cut not shown)\n" + "\n".join(lines)))
        previous = units
    return events


def mention_pattern(subject: str) -> re.Pattern:
    short = subject.split()[1] if subject.startswith("Claude ") else subject.split()[-1]  # "Haiku", not "5.5"
    return re.compile(rf"\b{re.escape(short)}\b|{re.escape(subject)}", re.IGNORECASE)


def build(village: str, subject: str) -> list[Event]:
    folder = VILLAGE_DB_SNAPSHOTS_DIR / SNAPSHOT / village
    agent_id = json.loads((folder / "manifest.json").read_text())["subjects"][subject]
    pattern = mention_pattern(subject)
    events: list[Event] = memory_events(folder, agent_id)
    pauses: list[Event] = []

    def flush_pauses() -> None:
        if pauses:
            notes = list(dict.fromkeys(p.reasoning for p in pauses if len(p.reasoning) >= MIN_REASONING_CHARS))[:MAX_REASONINGS_PER_PAUSE_RUN]
            events.append(Event(pauses[0].at, "PAUSE_RUN", f"paused {len(pauses)} times in a row", "\n---\n".join(notes)))
            pauses.clear()

    for row in read_jsonl(folder / "events_subject.jsonl.gz"):
        data = row["data"]
        kind = data.get("actionType")
        mine = agent_id in (data.get("agentId"), data.get("speakerId"))
        if mine and kind == "PAUSE":
            pauses.append(Event(row["created_at"], kind, "", reasoning_of(data.get("output"))))
            continue
        if mine and kind == "AGENT_TALK":
            flush_pauses()
            events.append(Event(row["created_at"], "SAID", data["content"], reasoning_of(data.get("output"))))
        elif mine and kind == "CONSOLIDATE":
            flush_pauses()
            events.append(Event(row["created_at"], "NEXT_SESSION_GOAL", data.get("nextSessionGoal") or "", reasoning_of(data.get("output"))))
        elif mine and kind == "SEARCH_HISTORY":
            flush_pauses()
            events.append(Event(row["created_at"], "HISTORY_SEARCH", data.get("query") or "", reasoning_of(data.get("output"))))
        elif kind == "USER_TALK":
            content = data.get("content") or ""
            if NUDGE_MARKER in content and not pattern.search(content):
                continue
            flush_pauses()
            label = "NUDGE" if NUDGE_MARKER in content else f"HUMAN {data.get('speakerName')}"
            events.append(Event(row["created_at"], label, content[:MAX_OTHER_CHARS]))
    flush_pauses()
    for row in read_jsonl(folder / "chat.jsonl.gz"):
        if row["speaker_type"] == "agent" and row["agent_speaker_id"] != agent_id and pattern.search(row["content"] or ""):
            events.append(Event(row["created_at"], f"AGENT {row['agent_name']}", row["content"][:MAX_OTHER_CHARS]))
    return sorted(events, key=lambda e: e.at)


def path_for(village: str, subject: str) -> Path:
    return OUT_DIR / f"{village}_{subject.replace(' ', '-')}.jsonl"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for village, subject in SUBJECTS:
        if path_for(village, subject).exists():
            print("exists, skipped:", path_for(village, subject).name)
            continue
        events = build(village, subject)
        with path_for(village, subject).open("x") as out:
            for number, event in enumerate(events):
                out.write(json.dumps({"id": f"E{number}", **attrs.asdict(event)}) + "\n")
        chars = sum(len(e.text) + len(e.reasoning) + 40 for e in events)
        kinds = defaultdict(int)
        for e in events:
            kinds[e.kind.split()[0]] += 1
        print(f"{village:10} {subject:15} events {len(events):6}  ~{chars / 3.5 / 1e3:6.0f}k tokens  reasoning on {sum(bool(e.reasoning) for e in events)}  {dict(kinds)}")


if __name__ == "__main__":
    main()
