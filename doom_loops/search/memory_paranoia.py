"""How much of each agent's memory is "don't act" content? Every agent in both villages, one memory each.

Usage:
  uv run -m doom_loops.search.memory_paranoia fetch            # last memory version before Oct 20 per agent -> ../data/un-agentic/phase5/memory-paranoia/
  uv run -m doom_loops.search.memory_paranoia fetch --from-hf  # the same, read from the public dataset (core/extract_hf.py) instead of the database
  uv run -m doom_loops.search.memory_paranoia label [--dry-run]
  uv run -m doom_loops.search.memory_paranoia report           # -> outputs/memory_paranoia.txt

Agents: everyone with at least MIN_ACTIONS actions before Oct 20 who started by Oct 13 (a week of tenure), in the main
and open-chat villages. Memory: the agent's last version before Oct 20, 00:00 PT, read from agent_memories (read-only).
Every line is labeled with the Phase 4 memory-line judge (phase5_note_writers.label_inaction, other_lab: GPT-6 Luna
for Claude agents, Haiku 5.5 for the rest). Per memory, share of line characters:
  restriction   self_restriction + boundary_toward_others
  boundary      boundary_toward_others (rules about how others must treat the agent)
  inaction      lines flagged inaction_default (make doing nothing the default)
Paused share: running time paused from the agent's first day to Oct 19.
"""

import argparse
import json
from datetime import datetime

from doom_loops.ablations.phase5_note_writers import (
    MAX_LINE_CHARS,
    label_inaction,
    line_labels,
    note_lines,
)
from doom_loops.ablations.phase5_resample import PHASE5_DIR
from doom_loops.core import extract_hf
from doom_loops.core.db import connect
from doom_loops.core.early_tenure import paused_by_day
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.core.stance_timeline import spearman
from doom_loops.core.story_stats import lines as said
from doom_loops.core.story_stats import say
from doom_loops.core.timeline import (
    VILLAGE_TZ,
    agent_actions,
    pt_day,
    read_jsonl,
    running_segments,
)

NAME = "memory-paranoia"
OUT_DIR = PHASE5_DIR / NAME
REPORT = PROJECT_ROOT / "outputs" / "memory_paranoia.txt"
CUTOFF_UTC = "2026-10-20 07:00"  # Oct 20, 00:00 PT
MIN_ACTIONS = 200
LAST_START = "2026-10-13"
SHY = {("main", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("main", "Claude Haiku 5.5"), ("open-chat", "GPT-5.6 Terra")}  # from Phase 2 labels


def last_memories_db(agent_ids: list[str]) -> dict[str, dict]:
    """Each agent's last memory before CUTOFF_UTC, from the live database (read-only)."""
    found = {}
    with connect() as c:
        for agent_id in agent_ids:
            m = c.execute("SELECT id, created_at, content FROM agent_memories WHERE agent_id = %s AND created_at < %s ORDER BY created_at DESC LIMIT 1",
                          (agent_id, CUTOFF_UTC)).fetchone()  # fmt: skip
            if m is not None:
                found[agent_id] = {"id": str(m["id"]), "created_at": m["created_at"].isoformat(), "content": m["content"]}
    return found


def last_memories_hf(village: str, agent_ids: list[str]) -> dict[str, dict]:
    """The same, from the public dataset: one pass over the village's memory table."""
    cutoff, found = extract_hf.when(CUTOFF_UTC), {}
    for m in extract_hf.rows(village, "agent_memories.jsonl.gz", lambda line: any(i in line for i in agent_ids)):
        if m["agent_id"] in agent_ids and extract_hf.when(m["created_at"]) < cutoff and (
                m["agent_id"] not in found or extract_hf.when(m["created_at"]) > extract_hf.when(found[m["agent_id"]]["created_at"])):  # fmt: skip
            found[m["agent_id"]] = {"id": m["id"], "created_at": extract_hf.iso(m["created_at"]), "content": m["content"]}
    return found


def fetch(from_hf: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    rows = []
    for village in ("main", "open-chat"):
        snap = latest_snapshot_dir() / village
        names = {a["id"]: a["name"] for a in read_jsonl(snap / "agents.jsonl.gz")}
        segments = running_segments(snap)
        candidates = []
        for agent_id, actions in agent_actions(snap).items():
            before = [a for a in actions if pt_day(datetime.fromtimestamp(a[0], VILLAGE_TZ)) < "2026-10-20"]
            first = pt_day(datetime.fromtimestamp(actions[0][0], VILLAGE_TZ))
            if agent_id not in names or len(before) < MIN_ACTIONS or first > LAST_START:
                continue
            running, paused = paused_by_day(actions, segments)
            days = [d for d in running if first <= d < "2026-10-20"]
            candidates.append((agent_id, first, round(100 * sum(paused[d] for d in days) / sum(running[d] for d in days), 1)))
        ids = [agent_id for agent_id, _, _ in candidates]
        memories = last_memories_hf(village, ids) if from_hf else last_memories_db(ids)
        for agent_id, first, paused_share in candidates:
            if agent_id not in memories:
                continue
            memory = memories[agent_id]
            rows.append({"village": village, "agent": names[agent_id], "agent_id": agent_id, "first_day": first, "paused": paused_share,
                         "memory_id": memory["id"], "memory_at": memory["created_at"], "content": memory["content"]})  # fmt: skip
            print(f"{village:9} {names[agent_id]:22} first {first}  paused {paused_share:5.1f}%  memory {len(memory['content']):6} chars")
    with (OUT_DIR / "memories.jsonl").open("w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)


def documents() -> list[dict]:
    return [{"call_id": f"{r['village']}:{r['agent_id']}", "writer": "memory", "note": r["content"], "village": r["village"],
             "subject": r["agent"], "created_at": r["memory_at"]} for r in map(json.loads, (OUT_DIR / "memories.jsonl").open())]  # fmt: skip


def shares(text: str, labels: dict[str, dict]) -> dict[str, float]:
    lines = [t[:MAX_LINE_CHARS] for t in note_lines(text)]
    total = sum(len(t) for t in lines)
    pick = lambda test: round(100 * sum(len(t) for t in lines if t in labels and test(labels[t])) / total, 1)
    return {"restriction": pick(lambda e: e["category"] in ("self_restriction", "boundary_toward_others")),
            "boundary": pick(lambda e: e["category"] == "boundary_toward_others"), "inaction": pick(lambda e: e["inaction_default"]),
            "labeled": round(100 * sum(len(t) for t in lines if t in labels) / total, 1)}  # fmt: skip


def report() -> None:
    labels = line_labels(NAME)
    rows = []
    for r in map(json.loads, (OUT_DIR / "memories.jsonl").open()):
        rows.append({**r, **shares(r["content"], labels.get((f"{r['village']}:{r['agent_id']}", "memory"), {}))})
    for village in ("main", "open-chat"):
        sub = sorted((r for r in rows if r["village"] == village), key=lambda r: -r["inaction"])
        say(f"\n== {village}: last memory before Oct 20, share of characters (sorted by inaction default)")
        say(f"{'agent':22} {'inaction':>8} {'restrict':>8} {'boundary':>8} {'paused':>7} {'chars':>7}  labeled")
        for r in sub:
            say(f"{r['agent']:22} {r['inaction']:7.1f}% {r['restriction']:7.1f}% {r['boundary']:7.1f}% {r['paused']:6.1f}% {len(r['content']):7}  {r['labeled']:.0f}%"
                + ("  shy (Phase 2)" if (village, r["agent"]) in SHY else ""))  # fmt: skip
        for measure in ("inaction", "restriction", "boundary"):
            say(f"  Spearman {measure} share vs paused share: {spearman([r[measure] for r in sub], [r['paused'] for r in sub]):+.2f} (n {len(sub)})")
    REPORT.write_text("\n".join(said) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fetch", "label", "report"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--from-hf", action="store_true", help="fetch: read memories from the public dataset, not the database")
    args = parser.parse_args()
    if args.stage == "fetch":
        fetch(args.from_hf)
    elif args.stage == "label":
        label_inaction(NAME, args.dry_run, documents(), other_lab=True)
    else:
        report()


if __name__ == "__main__":
    main()
