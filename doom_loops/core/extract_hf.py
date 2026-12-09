"""Build the study's snapshot from the public AI Village dataset on Hugging Face, for anyone without database access.

Usage:
  uv run -m doom_loops.core.extract_hf download     # the 6 tables per village it needs -> HF_DATASET_DIR (about 6.7 GB)
  uv run -m doom_loops.core.extract_hf build        # -> <snapshots>/2026-11-02T2045Z/{main,open-chat}/

The dataset (https://huggingface.co/datasets/aidigestorg/ai-village) is gated: request access, then `uv run hf auth login` (the `hf` CLI comes with huggingface-hub after `uv sync`).
`build` writes the same tables as core.extract, so every script that reads the snapshot runs unchanged. Each table is
cut where the post's own database pull stopped (CUTOFFS), so the result matches the snapshot the post used, with four
known differences:
  - the dataset leaves out viewer messages a moderator never approved (54 by Nov 2: 1 main, 53 open-chat); agents were
    never shown them, but the post's snapshot kept them;
  - the dataset scrubs credentials, IPs and opaque blobs ("[REDACTED]", "[BLOB_REMOVED]");
  - it has no village_day_sessions table, so day_sessions is empty and core.timeline infers the village's running time
    from events, as it already does for open-chat (main-village pause shares
    move by up to 1.4 points per agent over a run, 3.7 on a single day);
  - agents.is_participating is the value at the dataset's export, not on Nov 2.
`build --name X` writes <snapshots>/X instead. Scripts pinned to 2026-11-02T2045Z never read it; scripts that use
latest_snapshot_dir() read it only if X is a bare timestamp (like 2026-11-02T2045Z) later than any other snapshot.
"""

import argparse
import gzip
import json
import os
import subprocess
from datetime import datetime

from doom_loops.core.extract import COMPLETE_MARKER, RAW_DIR, START_DATE, SUBJECT_NAMES
from doom_loops.core.paths import HF_DATASET_DIR, POST_SNAPSHOT

HF_REPO = "aidigestorg/ai-village"
FOLDERS = {"main": "main-village", "open-chat": "open-chat-village"}
HF_TABLES = ["manifest.json", "agents.jsonl.gz", "chat_rooms.jsonl.gz", "chat_messages.jsonl.gz", "events.jsonl.gz",
             "agent_memories.jsonl.gz", "computer_use_sessions.jsonl.gz"]  # fmt: skip
# The latest row of each table in the post's database pull (it ran table by table, so the cuts differ).
CUTOFFS = {
    "main": {"agents": "2026-11-02T20:45:03.533849", "chat": "2026-11-02T20:45:03.533849", "events": "2026-11-02T20:47:57.974619",
             "events_subject": "2026-11-02T20:50:31.806818", "memories": "2026-11-02T20:53:37.316172", "cu_sessions": "2026-11-02T21:26:53.103674"},
    "open-chat": {"agents": "2026-11-02T21:27:12.070092", "chat": "2026-11-02T21:27:12.070092", "events": "2026-11-02T21:28:22.957866",
                  "events_subject": "2026-11-02T21:30:17.428324", "memories": "2026-11-02T21:33:32.597436", "cu_sessions": "2026-11-02T21:57:20.966752"},
}  # fmt: skip


def when(stamp: str) -> datetime:
    return datetime.fromisoformat(stamp)


def iso(stamp: str) -> str:
    """The dataset writes '2026-07-09 23:46:28.486014'; the database pull wrote Python isoformat."""
    return when(stamp).isoformat()


def rows(village: str, table: str, keep=lambda line: True):
    with gzip.open(HF_DATASET_DIR / FOLDERS[village] / table, "rt") as f:
        for line in f:
            if keep(line):
                yield json.loads(line)


def text(value) -> str | None:
    """Postgres ->> on a JSON value: strings stay, numbers become text, null and missing become None."""
    return None if value is None else value if isinstance(value, str) else json.dumps(value)


def number(value) -> float | None:
    return None if value is None else float(value)


def write(path, records) -> int:
    n = 0
    with gzip.open(path, "xt") as out:
        for record in records:
            out.write(json.dumps(record) + "\n")
            n += 1
    print(f"  {path.name}: {n:,} rows", flush=True)
    return n


def build_village(village: str, out_dir) -> None:
    cut = {table: when(stamp) for table, stamp in CUTOFFS[village].items()}
    start = when(START_DATE)
    out_dir.mkdir(parents=True)
    agents = sorted((a for a in rows(village, "agents.jsonl.gz") if when(a["created_at"]) <= cut["agents"]), key=lambda a: a["created_at"])
    names = {a["id"]: a["name"] for a in agents}
    subject_rows = [a for a in agents if a["name"] in SUBJECT_NAMES]
    assert len({a["name"] for a in subject_rows}) == len(subject_rows), f"duplicate subject names in {village}"
    subjects = {a["name"]: a["id"] for a in subject_rows}
    subject_ids = set(subjects.values())
    print(f"[{village}] subjects: {sorted(subjects)}")
    rooms = {r["id"]: r["name"] for r in rows(village, "chat_rooms.jsonl.gz")}
    counts = {"agents": write(out_dir / "agents.jsonl.gz", ({"id": a["id"], "name": a["name"], "model_string": a["model_string"],
                                                             "is_participating": a["is_participating"], "created_at": iso(a["created_at"])} for a in agents))}  # fmt: skip

    chat = [m for m in rows(village, "chat_messages.jsonl.gz") if start <= when(m["created_at"]) <= cut["chat"]]
    chat.sort(key=lambda m: (when(m["created_at"]), m["id"]))  # id breaks ties; the database order for ties is arbitrary
    counts["chat"] = write(out_dir / "chat.jsonl.gz", ({"id": m["id"], "created_at": iso(m["created_at"]), "room_id": m["room_id"],
                                                        "room_name": rooms[m["room_id"]], "speaker_type": m["speaker_type"],
                                                        "agent_speaker_id": m["agent_speaker_id"], "agent_name": names.get(m["agent_speaker_id"]),
                                                        "user_speaker_id": m["user_speaker_id"], "content": m["content"]} for m in chat))  # fmt: skip

    events = [e for e in rows(village, "events.jsonl.gz") if start <= when(e["created_at"]) <= cut["events_subject"]]
    events.sort(key=lambda e: e["event_index"])
    actor = lambda d: text(d.get("agentId")) if d.get("agentId") is not None else text(d.get("speakerId"))
    counts["events_light"] = write(out_dir / "events_light.jsonl.gz", (
        {"id": e["id"], "event_index": e["event_index"], "created_at": iso(e["created_at"]), "action_type": text(e["data"].get("actionType")),
         "agent_id": actor(e["data"]), "pause_seconds": number(e["data"].get("seconds")), "room_id": text(e["data"].get("roomId")),
         "cost": number(e["data"].get("cost"))} for e in events if when(e["created_at"]) <= cut["events"]))  # fmt: skip
    counts["events_subject"] = write(out_dir / "events_subject.jsonl.gz", (
        {"id": e["id"], "event_index": e["event_index"], "created_at": iso(e["created_at"]), "data": e["data"]}
        for e in events if actor(e["data"]) in subject_ids or e["data"].get("actionType") == "USER_TALK"))  # fmt: skip
    del events

    # The memory table is large: parse only lines that name a subject's id.
    memories = [m for m in rows(village, "agent_memories.jsonl.gz", lambda line: any(i in line for i in subject_ids))
                if m["agent_id"] in subject_ids and when(m["created_at"]) <= cut["memories"]]  # fmt: skip
    memories.sort(key=lambda m: (m["agent_id"], when(m["created_at"])))
    counts["memories"] = write(out_dir / "memories.jsonl.gz", ({"id": m["id"], "agent_id": m["agent_id"], "created_at": iso(m["created_at"]),
                                                                "updated_at": iso(m["updated_at"]), "content": m["content"]} for m in memories))  # fmt: skip
    sessions = [s for s in rows(village, "computer_use_sessions.jsonl.gz") if s["agent_id"] in subject_ids and when(s["created_at"]) <= cut["cu_sessions"]]
    sessions.sort(key=lambda s: when(s["created_at"]))
    counts["cu_sessions"] = write(out_dir / "cu_sessions.jsonl.gz", ({"id": s["id"], "agent_id": s["agent_id"], "created_at": iso(s["created_at"]),
                                                                      "updated_at": iso(s["updated_at"]), "session_goal": s["session_goal"],
                                                                      "short_displayed_session_goal": s["short_displayed_session_goal"]} for s in sessions))  # fmt: skip
    counts["day_sessions"] = write(out_dir / "day_sessions.jsonl.gz", [])  # not in the dataset; core.timeline infers running time

    hf_manifest = json.loads((HF_DATASET_DIR / FOLDERS[village] / "manifest.json").read_text())
    manifest = {"village": village, "village_id": hf_manifest["villageId"], "start_date": START_DATE, "source": f"huggingface:{HF_REPO}",
                "dataset_exported_at": hf_manifest["exportedAt"], "cutoffs": CUTOFFS[village], "subjects": subjects, "row_counts": counts}  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def download() -> None:
    files = [f"{folder}/{table}" for folder in FOLDERS.values() for table in HF_TABLES]
    # Plain HTTP: the Xet transfer backend stalled for us after ~23 MB.
    subprocess.run(["hf", "download", HF_REPO, *files, "--repo-type", "dataset", "--local-dir", str(HF_DATASET_DIR)], check=True,
                   env={**os.environ, "HF_HUB_DISABLE_XET": "1"})


def build(name: str) -> None:
    snapshot_dir = RAW_DIR / name
    assert not snapshot_dir.exists(), f"{snapshot_dir} exists; snapshots are never overwritten (use --name)"
    for village in FOLDERS:
        build_village(village, snapshot_dir / village)
    (snapshot_dir / COMPLETE_MARKER).write_text(f"built from {HF_REPO}\n")
    print(f"snapshot: {snapshot_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["download", "build"])
    parser.add_argument("--name", default=POST_SNAPSHOT)
    args = parser.parse_args()
    download() if args.stage == "download" else build(args.name)


if __name__ == "__main__":
    main()
