"""Phase 0: pull the data for the un-agentic study from the live village DB into ../data/shared/village-db-snapshots/<snapshot>/<village>/.

Each run writes a new snapshot folder named by its start time (UTC), so earlier extracts are never overwritten.
Analysis scripts read the newest snapshot (`latest_snapshot_dir`).

Usage:
  uv run -m doom_loops.core.extract                    # both villages
  uv run -m doom_loops.core.extract --village main

Per village it writes gzipped JSONL plus manifest.json (queries, row counts, extraction time):
  agents            every agent in the village
  chat              every chat message since START_DATE (all speakers, for mention counts)
  events_light      every agent action since START_DATE, without model output (village baselines)
  events_subject    full event rows (incl. model output) for subject agents, plus all USER_TALK events (nudges)
  memories          every saved memory version of each subject
  cu_sessions       subjects' computer-use sessions (goals)
  day_sessions      when the village was running, per PT day
"""

import argparse
import gzip
import json
import re
import time
from datetime import UTC, datetime
from pathlib import Path

from doom_loops.core.db import VILLAGE_IDS, connect
from doom_loops.core.paths import VILLAGE_DB_SNAPSHOTS_DIR

START_DATE = "2026-07-01"
FULL_SNAPSHOT_NAME = re.compile(r"\d{4}-\d{2}-\d{2}T\d{4}Z")
RAW_DIR = VILLAGE_DB_SNAPSHOTS_DIR
SUBJECT_NAMES = [
    "GPT-5.6 Terra",
    "GPT-5.6 Luna",
    "GPT-6 Luna",
    "Claude Haiku 5.5",
    "GPT-5.6 Sol",
    "GPT-6.1 Terra",
    "GPT-6 Sol",
]
SERVER_CURSOR_BATCH = 2000
COMPLETE_MARKER = "COMPLETE"

TABLE_QUERIES = {
    "agents": """
        SELECT id, name, model_string, is_participating, created_at
        FROM agents WHERE village_id = %(village_id)s ORDER BY created_at""",
    "chat": """
        SELECT cm.id, cm.created_at, cm.room_id, cr.name AS room_name, cm.speaker_type,
               cm.agent_speaker_id, a.name AS agent_name, cm.user_speaker_id, cm.content
        FROM chat_messages cm
        JOIN chat_rooms cr ON cr.id = cm.room_id
        LEFT JOIN agents a ON a.id = cm.agent_speaker_id
        WHERE cr.village_id = %(village_id)s AND cm.created_at >= %(start)s
        ORDER BY cm.created_at""",
    "events_light": """
        SELECT id, event_index, created_at, data->>'actionType' AS action_type,
               COALESCE(data->>'agentId', data->>'speakerId') AS agent_id,
               (data->>'seconds')::float AS pause_seconds, data->>'roomId' AS room_id,
               (data->>'cost')::float AS cost
        FROM events WHERE village_id = %(village_id)s AND created_at >= %(start)s
        ORDER BY event_index""",
    "events_subject": """
        SELECT id, event_index, created_at, data
        FROM events
        WHERE village_id = %(village_id)s AND created_at >= %(start)s
          AND (COALESCE(data->>'agentId', data->>'speakerId') = ANY(%(subject_ids)s)
               OR data->>'actionType' = 'USER_TALK')
        ORDER BY event_index""",
    "memories": """
        SELECT id, agent_id, created_at, updated_at, content
        FROM agent_memories WHERE agent_id::text = ANY(%(subject_ids)s) ORDER BY agent_id, created_at""",
    "cu_sessions": """
        SELECT id, agent_id, created_at, updated_at, session_goal, short_displayed_session_goal
        FROM computer_use_sessions
        WHERE village_id = %(village_id)s AND agent_id::text = ANY(%(subject_ids)s) ORDER BY created_at""",
    "day_sessions": """
        SELECT date, segments, total_ms, manual_override_reason
        FROM village_day_sessions WHERE village_id = %(village_id)s AND date >= %(start)s ORDER BY date""",
}


def json_default(value):
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def dump_query(connection, table_name, query, params, out_dir: Path) -> int:
    started = time.time()
    path = out_dir / f"{table_name}.jsonl.gz"
    row_count = 0
    with connection.cursor(name=f"extract_{table_name}") as cursor, gzip.open(path, "wt") as out:
        cursor.itersize = SERVER_CURSOR_BATCH
        cursor.execute(query, params)
        for row in cursor:
            out.write(json.dumps(row, default=json_default) + "\n")
            row_count += 1
            if row_count % 50_000 == 0:
                print(f"  {table_name}: {row_count:,} rows ({time.time() - started:.0f}s)", flush=True)
    print(f"  {table_name}: {row_count:,} rows, {path.stat().st_size / 1e6:.1f} MB, {time.time() - started:.0f}s", flush=True)
    return row_count


def latest_snapshot_dir() -> Path:
    """Newest complete pull from this script. Other projects add suffixed snapshots to the shared folder, with other agents and tables, so those are skipped."""
    complete = [snapshot for snapshot in sorted(RAW_DIR.iterdir()) if FULL_SNAPSHOT_NAME.fullmatch(snapshot.name) and (snapshot / "COMPLETE").exists()]
    assert complete, f"no complete snapshot under {RAW_DIR}"
    return complete[-1]


def extract_village(village: str, snapshot_dir: Path) -> None:
    village_id = VILLAGE_IDS[village]
    out_dir = snapshot_dir / village
    out_dir.mkdir(parents=True)
    # Server-side cursors need a transaction, so this connection is not autocommit.
    with connect() as connection:
        connection.autocommit = False
        agent_rows = connection.execute(
            "SELECT id::text, name FROM agents WHERE village_id = %s AND name = ANY(%s)", (village_id, SUBJECT_NAMES)
        ).fetchall()
        subjects = {row["name"]: row["id"] for row in agent_rows}
        names_seen = [row["name"] for row in agent_rows]
        assert len(names_seen) == len(set(names_seen)), f"duplicate subject names in {village}: {names_seen}"
        print(f"[{village}] subjects found: {sorted(subjects)}; missing: {sorted(set(SUBJECT_NAMES) - set(subjects))}")
        params = {"village_id": village_id, "start": START_DATE, "subject_ids": list(subjects.values())}
        row_counts = {}
        for table_name, query in TABLE_QUERIES.items():
            row_counts[table_name] = dump_query(connection, table_name, query, params, out_dir)
        connection.commit()

    manifest = {
        "village": village,
        "village_id": village_id,
        "start_date": START_DATE,
        "extracted_at": datetime.now(UTC).isoformat(),
        "subjects": subjects,
        "row_counts": row_counts,
        "queries": {name: " ".join(query.split()) for name, query in TABLE_QUERIES.items()},
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--village", choices=sorted(VILLAGE_IDS), action="append")
    args = parser.parse_args()
    snapshot_dir = RAW_DIR / datetime.now(UTC).strftime("%Y-%m-%dT%H%MZ")
    print(f"snapshot: {snapshot_dir}")
    for village in args.village or sorted(VILLAGE_IDS):
        extract_village(village, snapshot_dir)
    (snapshot_dir / COMPLETE_MARKER).write_text(datetime.now(UTC).isoformat())


if __name__ == "__main__":
    main()
