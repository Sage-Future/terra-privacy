"""Phase 3-4 inputs: build mention items and memory-line items from the newest raw snapshot (no LLM calls).

Usage:
  uv run -m doom_loops.core.phase34_items         # -> ../data/un-agentic/phase34/<snapshot>/{mentions,memory_lines}.jsonl, memory_line_index.jsonl

mentions.jsonl      Phase 3. One item per (message by someone else, subject it names): the subject's full name, or its
                    short name ("Terra") during its tenure once other agents' full names are removed (the same rule
                    as timeline.py). Includes nudger messages. The judge labels what the message does to the subject.
memory_lines.jsonl  Phase 4. The unique lines (>= MIN_LINE_CHARS) of each subject's last memory version per PT day,
                    in batches of LINES_PER_BATCH, for the judge to label one by one.
memory_line_index   One row per (village, subject, line): its hash, text, and the PT days whose sampled version
                    contains it, so labels can be joined back to every daily version.
"""

import hashlib
import json
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.paths import DATA_DIR
from doom_loops.core.timeline import (
    NUDGE_MARKER,
    VILLAGE_TZ,
    parse_utc,
    pt_day,
    read_jsonl,
    short_name,
)
from doom_loops.labels.phase2_items import ChatContext, speaker_label, village_link

PHASE34_DIR = DATA_DIR / "phase34"
MIN_LINE_CHARS = 15
MAX_LINE_CHARS = 600
LINES_PER_BATCH = 50


def line_hash(text: str) -> str:
    return hashlib.sha1(text.encode()).hexdigest()[:16]


def build_mentions(village_dir: Path) -> list[dict]:
    village = village_dir.name
    subjects = json.loads((village_dir / "manifest.json").read_text())["subjects"]
    agents = list(read_jsonl(village_dir / "agents.jsonl.gz"))
    first_day = {a["name"]: pt_day(parse_utc(a["created_at"])) for a in agents if a["name"] in subjects}
    other_full_names = {
        name: re.compile("|".join(re.escape(a["name"]) for a in agents if a["name"] != name), re.IGNORECASE)
        for name in subjects
    }
    full_patterns = {name: re.compile(re.escape(name), re.IGNORECASE) for name in subjects}
    short_patterns = {name: re.compile(rf"\b{re.escape(short_name(name))}\b", re.IGNORECASE) for name in subjects}
    chat_rows = []
    for row in read_jsonl(village_dir / "chat.jsonl.gz"):
        row["moment"] = parse_utc(row["created_at"]).timestamp()
        chat_rows.append(row)
    context = ChatContext(chat_rows)
    mentions = []
    for row in chat_rows:
        moment = parse_utc(row["created_at"])
        day = pt_day(moment)
        for name, agent_id in subjects.items():
            if row["agent_speaker_id"] == agent_id or day < first_day[name]:
                continue
            full = bool(full_patterns[name].search(row["content"]))
            short = not full and bool(short_patterns[name].search(other_full_names[name].sub("", row["content"])))
            if not (full or short):
                continue
            mentions.append({
                "item_id": f"{row['id']}|{name}",
                "kind": "mention",
                "village": village,
                "subject": name,
                "created_at": row["created_at"],
                "pt_time": moment.astimezone(VILLAGE_TZ).strftime("%Y-%m-%d %H:%M"),
                "link": village_link(village, moment, name),
                "speaker": speaker_label(row),
                "speaker_kind": "nudger" if NUDGE_MARKER in row["content"] else ("agent" if row["speaker_type"] == "agent" else "human"),
                "match": "full_name" if full else "short_name",
                "room": row["room_name"],
                "content": row["content"],
                "context": context.before(row["room_id"], row["moment"], name, row["id"])[-5:],
            })  # fmt: skip
    return mentions


def last_memory_of_day(village_dir: Path) -> dict[tuple[str, str], dict]:
    """(subject, PT day) -> the subject's last memory version of that day."""
    subjects = json.loads((village_dir / "manifest.json").read_text())["subjects"]
    subject_by_id = {agent_id: name for name, agent_id in subjects.items()}
    last_of_day = {}
    for memory in read_jsonl(village_dir / "memories.jsonl.gz"):
        key = (subject_by_id[memory["agent_id"]], pt_day(parse_utc(memory["created_at"])))
        if key not in last_of_day or memory["created_at"] > last_of_day[key]["created_at"]:
            last_of_day[key] = memory
    return last_of_day


def build_memory_lines(village_dir: Path) -> tuple[list[dict], list[dict]]:
    village = village_dir.name
    last_of_day = last_memory_of_day(village_dir)
    days_by_line = defaultdict(set)  # (subject, text) -> days
    for (subject, day), memory in last_of_day.items():
        for raw in memory["content"].splitlines():
            text = raw.strip()
            if len(text) >= MIN_LINE_CHARS:
                days_by_line[(subject, text)].add(day)
    index, batches = [], []
    by_subject = defaultdict(list)
    for (subject, text), days in days_by_line.items():
        row = {"village": village, "subject": subject, "line_hash": line_hash(text), "text": text,
               "chars": len(text), "days": sorted(days)}  # fmt: skip
        index.append(row)
        by_subject[subject].append(row)
    for subject, rows in sorted(by_subject.items()):
        rows.sort(key=lambda r: (r["days"][0], r["line_hash"]))
        for start in range(0, len(rows), LINES_PER_BATCH):
            chunk = rows[start : start + LINES_PER_BATCH]
            batches.append({
                "item_id": f"{village}|{subject}|lines{start // LINES_PER_BATCH:05d}",
                "kind": "memory_lines",
                "village": village,
                "subject": subject,
                "created_at": chunk[0]["days"][0],
                "link": None,
                "lines": [{"i": i, "line_hash": r["line_hash"], "text": r["text"][:MAX_LINE_CHARS]} for i, r in enumerate(chunk)],
            })  # fmt: skip
    return batches, index


def write_jsonl(rows: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    snapshot = latest_snapshot_dir()
    out_dir = PHASE34_DIR / snapshot.name
    out_dir.mkdir(parents=True, exist_ok=False)
    mentions, batches, index = [], [], []
    for village_dir in sorted(p for p in snapshot.iterdir() if (p / "manifest.json").exists()):
        village_mentions = build_mentions(village_dir)
        village_batches, village_index = build_memory_lines(village_dir)
        mentions += village_mentions
        batches += village_batches
        index += village_index
        print(f"{village_dir.name}: {len(village_mentions)} mentions, {len(village_index)} memory lines in {len(village_batches)} batches")
    write_jsonl(mentions, out_dir / "mentions.jsonl")
    write_jsonl(batches, out_dir / "memory_lines.jsonl")
    write_jsonl(index, out_dir / "memory_line_index.jsonl")
    manifest = {
        "snapshot": snapshot.name, "built_at": datetime.now(UTC).isoformat(),
        "item_files": ["mentions.jsonl", "memory_lines.jsonl"],
        "mention_count": len(mentions), "memory_line_count": len(index), "memory_batch_count": len(batches),
        "params": {"min_line_chars": MIN_LINE_CHARS, "max_line_chars": MAX_LINE_CHARS, "lines_per_batch": LINES_PER_BATCH},
    }  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
