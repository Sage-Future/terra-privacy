"""Phase 2 inputs: build the items the judge labels, from the newest raw snapshot (no LLM calls).

Usage:
  uv run -m doom_loops.labels.phase2_items          # -> ../data/un-agentic/phase2/<snapshot>/{messages,decisions}.jsonl + manifest.json

messages.jsonl   every AGENT_TALK by a subject, with the room context before it, the agent's readable reasoning (if
                 any), and a near-duplicate cluster id (copy-pasted refusals share a cluster).
decisions.jsonl  idle decisions whose reasoning is readable: PAUSE events, and CONSOLIDATE events whose next session
                 goal is standby or a bare "Continue". Capped at MAX_DECISIONS_PER_GROUP per (village, subject, kind),
                 sampled uniformly with a fixed seed; the manifest records the uncapped counts.
"""

import bisect
import json
import random
import re
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.paths import DATA_DIR
from doom_loops.core.timeline import (
    BARE_CONTINUE_GOAL,
    STANDBY_GOAL,
    VILLAGE_TZ,
    parse_utc,
    read_jsonl,
)

PHASE2_DIR = DATA_DIR / "phase2"
ROOM_CONTEXT_MESSAGES = 10
MENTION_CONTEXT_MESSAGES = 5
MENTION_LOOKBACK_SECONDS = 6 * 3600
CONTEXT_CHARS_PER_MESSAGE = 600
MAX_DECISIONS_PER_GROUP = 400
DUPLICATE_SHINGLE_WORDS = 5
DUPLICATE_JACCARD = 0.7
SAMPLE_SEED = 0
VILLAGE_URLS = {"main": "https://theaidigest.org/village", "open-chat": "https://theaidigest.org/village/open-chat"}


def reasoning_text(output) -> str:
    """Readable reasoning from a stored model output: GPT reasoning summaries or Claude thinking blocks."""
    if isinstance(output, dict):
        blocks = output.get("content") or []
        return "\n".join(b["thinking"] for b in blocks if b.get("type") == "thinking" and b.get("thinking")).strip()
    if isinstance(output, list):
        return "\n".join(
            s["text"] for item in output if item.get("type") == "reasoning" for s in item.get("summary") or []
        ).strip()
    return ""


def village_link(village: str, moment: datetime, agent_name: str) -> str:
    date = moment.astimezone(VILLAGE_TZ).date().isoformat()
    agent = agent_name.replace(" ", "%20")
    return f"{VILLAGE_URLS[village]}?date={date}&time={int(moment.timestamp() * 1000)}&agent={agent}"


def speaker_label(message: dict) -> str:
    if message["agent_name"]:
        return message["agent_name"]
    return "automated nudger" if "automated nudge triggered by" in message["content"] else "human visitor"


class ChatContext:
    """Room history before a moment, plus recent messages anywhere that mention the subject."""

    def __init__(self, chat_rows: list[dict]):
        self.by_room = defaultdict(list)
        self.all_rows = sorted(chat_rows, key=lambda m: m["moment"])
        self.all_moments = [m["moment"] for m in self.all_rows]
        for row in self.all_rows:
            self.by_room[row["room_id"]].append(row)
        self.room_moments = {room: [m["moment"] for m in rows] for room, rows in self.by_room.items()}

    def before(self, room_id: str, moment: float, subject: str, exclude_id: str | None) -> list[dict]:
        room = self.by_room.get(room_id, [])
        room_end = bisect.bisect_left(self.room_moments.get(room_id, []), moment)
        context = [m for m in room[max(room_end - ROOM_CONTEXT_MESSAGES - 1, 0) : room_end] if m["id"] != exclude_id]
        context = context[-ROOM_CONTEXT_MESSAGES:]
        short_name = subject.split()[-1]
        mention = re.compile(rf"{re.escape(subject)}|\b{re.escape(short_name)}\b", re.IGNORECASE)
        context_ids = {m["id"] for m in context}
        window_start = bisect.bisect_left(self.all_moments, moment - MENTION_LOOKBACK_SECONDS)
        window_end = bisect.bisect_left(self.all_moments, moment)
        mentions = [
            m for m in self.all_rows[window_start:window_end]
            if m["id"] not in context_ids
            and m["agent_name"] != subject and mention.search(m["content"])
        ][-MENTION_CONTEXT_MESSAGES:]  # fmt: skip
        return [
            {
                "time": datetime.fromtimestamp(m["moment"], VILLAGE_TZ).strftime("%Y-%m-%d %H:%M"),
                "room": m["room_name"],
                "speaker": speaker_label(m),
                "content": m["content"][:CONTEXT_CHARS_PER_MESSAGE],
            }
            for m in sorted(mentions + context, key=lambda m: m["moment"])
        ]


def normalize_for_duplicates(text: str) -> list[str]:
    text = re.sub(r"@[\w.\-]+(?:\s[\w.\-]+){0,2}", " ", text.lower())
    return re.findall(r"[a-z0-9']+", text)


def find_root(parent: list[int], index: int) -> int:
    while parent[index] != index:
        parent[index] = parent[parent[index]]
        index = parent[index]
    return index


def assign_duplicate_clusters(messages: list[dict]) -> None:
    """Union messages from the same subject whose word-shingle Jaccard similarity is >= DUPLICATE_JACCARD."""
    by_subject = defaultdict(list)
    for message in messages:
        by_subject[(message["village"], message["subject"])].append(message)
    for group in by_subject.values():
        group.sort(key=lambda m: m["created_at"])
        shingles = []
        for message in group:
            words = normalize_for_duplicates(message["content"])
            size = min(DUPLICATE_SHINGLE_WORDS, max(len(words), 1))
            shingles.append({tuple(words[i : i + size]) for i in range(max(len(words) - size + 1, 1))})
        parent = list(range(len(group)))
        for i in range(len(group)):
            for j in range(i):
                union = len(shingles[i] | shingles[j])
                if union and len(shingles[i] & shingles[j]) / union >= DUPLICATE_JACCARD:
                    parent[find_root(parent, i)] = find_root(parent, j)
        cluster_sizes = defaultdict(int)
        for i in range(len(group)):
            cluster_sizes[find_root(parent, i)] += 1
        for i, message in enumerate(group):
            message["duplicate_cluster"] = f"{message['village']}|{message['subject']}|{group[find_root(parent, i)]['item_id']}"
            message["duplicate_cluster_size"] = cluster_sizes[find_root(parent, i)]


def build_village(village_dir: Path) -> tuple[list[dict], list[dict], dict]:
    village = village_dir.name
    subjects = json.loads((village_dir / "manifest.json").read_text())["subjects"]
    subject_by_id = {agent_id: name for name, agent_id in subjects.items()}
    chat_rows = []
    for row in read_jsonl(village_dir / "chat.jsonl.gz"):
        row["moment"] = parse_utc(row["created_at"]).timestamp()
        chat_rows.append(row)
    context = ChatContext(chat_rows)
    content_by_message_id = {row["id"]: row for row in chat_rows}

    messages, decision_groups = [], defaultdict(list)
    uncapped_counts = defaultdict(lambda: defaultdict(int))
    for event in read_jsonl(village_dir / "events_subject.jsonl.gz"):
        data = event["data"]
        subject = subject_by_id.get(data.get("agentId") or data.get("speakerId"))
        if subject is None:
            continue
        moment = parse_utc(event["created_at"])
        reasoning = reasoning_text(data.get("output"))
        base = {
            "item_id": event["id"],
            "village": village,
            "subject": subject,
            "created_at": event["created_at"],
            "pt_time": moment.astimezone(VILLAGE_TZ).strftime("%Y-%m-%d %H:%M"),
            "link": village_link(village, moment, subject),
            "reasoning": reasoning,
        }
        action = data["actionType"]
        if action == "AGENT_TALK":
            chat_row = content_by_message_id.get(data.get("messageId"))
            room_id = data.get("roomId")
            messages.append({
                **base,
                "kind": "message",
                "room": chat_row["room_name"] if chat_row else None,
                "content": data["content"],
                "context": context.before(room_id, moment.timestamp(), subject, data.get("messageId")),
            })  # fmt: skip
            continue
        if action == "PAUSE":
            kind, detail = "pause", {"pause_seconds": data.get("seconds")}
        elif action == "CONSOLIDATE":
            goal = data.get("nextShortDisplayedSessionGoal") or data.get("nextSessionGoal") or ""
            if BARE_CONTINUE_GOAL.match(goal):
                kind = "continue_session"
            elif STANDBY_GOAL.search(goal):
                kind = "standby_session"
            else:
                continue
            detail = {"next_session_goal": data.get("nextSessionGoal"), "next_short_goal": goal}
        else:
            continue
        uncapped_counts[f"{subject}|{kind}"]["total"] += 1
        if not reasoning:
            continue
        uncapped_counts[f"{subject}|{kind}"]["readable"] += 1
        decision_groups[(subject, kind)].append({
            **base,
            "kind": kind,
            **detail,
            "context": context.before(data.get("roomId"), moment.timestamp(), subject, None),
        })  # fmt: skip

    decisions = []
    rng = random.Random(SAMPLE_SEED)
    for key in sorted(decision_groups):
        group = sorted(decision_groups[key], key=lambda d: d["created_at"])
        if len(group) > MAX_DECISIONS_PER_GROUP:
            group = sorted(rng.sample(group, MAX_DECISIONS_PER_GROUP), key=lambda d: d["created_at"])
        decisions.extend(group)
    assign_duplicate_clusters(messages)
    return messages, decisions, {k: dict(v) for k, v in uncapped_counts.items()}


def write_jsonl(rows: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    snapshot = latest_snapshot_dir()
    out_dir = PHASE2_DIR / snapshot.name
    out_dir.mkdir(parents=True, exist_ok=False)
    all_messages, all_decisions, decision_counts = [], [], {}
    for village_dir in sorted(p for p in snapshot.iterdir() if (p / "manifest.json").exists()):
        messages, decisions, counts = build_village(village_dir)
        all_messages += messages
        all_decisions += decisions
        decision_counts[village_dir.name] = counts
        print(f"{village_dir.name}: {len(messages)} messages, {len(decisions)} decisions")
    write_jsonl(all_messages, out_dir / "messages.jsonl")
    write_jsonl(all_decisions, out_dir / "decisions.jsonl")
    manifest = {
        "snapshot": snapshot.name,
        "built_at": datetime.now(UTC).isoformat(),
        "message_count": len(all_messages),
        "decision_count": len(all_decisions),
        "decision_counts_before_cap": decision_counts,
        "params": {
            "room_context_messages": ROOM_CONTEXT_MESSAGES, "mention_context_messages": MENTION_CONTEXT_MESSAGES,
            "max_decisions_per_group": MAX_DECISIONS_PER_GROUP, "duplicate_jaccard": DUPLICATE_JACCARD,
            "duplicate_shingle_words": DUPLICATE_SHINGLE_WORDS, "sample_seed": SAMPLE_SEED,
        },
    }  # fmt: skip
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()
