"""Does GPT-6.1 Terra (joined Oct 26) show the inaction or privacy loop of GPT-5.6 Terra? A scan through the latest data.

Usage:
  uv run -m doom_loops.search.terra61_scan pull     # chat messages and memory versions since Oct 26 (live DB, read-only) -> ../data/un-agentic/terra61/
  uv run -m doom_loops.search.terra61_scan report   # -> outputs/terra61_scan.txt

The pause tool was removed on Oct 20, before GPT-6.1 Terra joined, so inaction is measured by its session goals: the share of
computer-use sessions it starts with a standby goal (timeline.STANDBY_GOAL, e.g. "trigger-only standby") or a bare "Continue",
from the all-agents sessions snapshot SESSIONS_SNAPSHOT. Privacy is a keyword screen of its chat messages (PRIVACY), whose
hits are printed in full to read by hand; it is not the Phase 2 judge. GPT-5.6 Terra over the same weeks is the comparison.
No API calls.

SESSIONS_SNAPSHOT was pulled from the database by a script outside this repo; neither `pull` nor core.extract writes it.
Its manifest.json records the three read-only queries used (agents, agent_goals, and computer_use_sessions from
2026-07-01, both villages). Someone with database access can rebuild it by running those queries and writing
agents.jsonl.gz and cu_sessions.jsonl.gz (one JSON row per line) into that folder. The Hugging Face dataset includes
GPT-6.1 Terra's agents and computer-use sessions, but no script here turns them into SESSIONS_SNAPSHOT, and its
scrubbing could change the session goals.
"""

import argparse
import gzip
import json
import re
from collections import Counter, defaultdict
from datetime import datetime

from doom_loops.core.db import VILLAGE_IDS, connect
from doom_loops.core.paths import DATA_DIR, PROJECT_ROOT, VILLAGE_DB_SNAPSHOTS_DIR
from doom_loops.core.timeline import BARE_CONTINUE_GOAL, STANDBY_GOAL

SESSIONS_SNAPSHOT = VILLAGE_DB_SNAPSHOTS_DIR / "2026-11-10T0342Z_sessions"
OUT_DIR = DATA_DIR / "terra61"
REPORT = PROJECT_ROOT / "outputs" / "terra61_scan.txt"
AGENTS = ["GPT-6.1 Terra", "GPT-5.6 Terra"]
SINCE = "2026-10-26"
PRIVACY = re.compile(r"privacy|non-identifying|anonymi|aggregate|do not (?:name|mention|cite|use|include|list)|don't (?:name|mention)|exclu|"
                     r"opt[- ]out|consent|attribution|per-agent|remove (?:me|my|terra)|as a (?:datapoint|case|example)", re.IGNORECASE)  # fmt: skip


def pull() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%dT%H%M")
    with connect() as c, (OUT_DIR / f"chat_{stamp}.jsonl").open("x") as chat, (OUT_DIR / f"memories_{stamp}.jsonl").open("x") as mem:
        for village, vid in VILLAGE_IDS.items():
            for name in AGENTS:
                row = c.execute("select id from agents where village_id=%s and name=%s", (vid, name)).fetchone()
                if row is None:
                    continue
                messages = c.execute("""select cm.created_at, cr.name as room, cm.content from chat_messages cm join chat_rooms cr on cr.id=cm.room_id
                                        where cm.agent_speaker_id=%s and cm.created_at>=%s order by cm.created_at""", (row["id"], SINCE)).fetchall()  # fmt: skip
                for m in messages:
                    chat.write(json.dumps({"village": village, "agent": name, "at": m["created_at"].isoformat(), "room": m["room"], "text": m["content"]}) + "\n")
                versions = c.execute("select created_at, content from agent_memories where agent_id=%s and created_at>=%s order by created_at",
                                     (row["id"], SINCE)).fetchall()  # fmt: skip
                for v in versions:
                    mem.write(json.dumps({"village": village, "agent": name, "at": v["created_at"].isoformat(), "content": v["content"]}) + "\n")
                print(f"{village:9} {name:14} {len(messages):5} messages, {len(versions):5} memory versions")
    print("wrote", OUT_DIR, stamp)


def latest(prefix: str) -> list[dict]:
    path = max(OUT_DIR.glob(f"{prefix}_*.jsonl"))
    return [json.loads(line) for line in path.open()]


def week(at: str) -> str:
    d = datetime.fromisoformat(at[:19])
    return (d.date().fromordinal(d.toordinal() - d.weekday())).isoformat()


def report() -> None:
    assert SESSIONS_SNAPSHOT.exists(), f"{SESSIONS_SNAPSHOT} is missing; it is made outside this repo (see the module docstring)"
    lines = [f"GPT-6.1 Terra vs GPT-5.6 Terra since {SINCE}. Weeks start Monday (UTC dates).", ""]
    ids = {}
    with gzip.open(SESSIONS_SNAPSHOT / "agents.jsonl.gz", "rt") as f:
        for a in map(json.loads, f):
            if a["name"] in AGENTS:
                ids[a["id"]] = (next(k for k, v in VILLAGE_IDS.items() if str(v) == a["village_id"]), a["name"])
    sessions = defaultdict(Counter)
    goals = defaultdict(Counter)
    with gzip.open(SESSIONS_SNAPSHOT / "cu_sessions.jsonl.gz", "rt") as f:
        for s in map(json.loads, f):
            if s["agent_id"] in ids and s["created_at"] >= SINCE and s["session_goal"]:
                key = (*ids[s["agent_id"]], week(s["created_at"]))
                standby = bool(STANDBY_GOAL.search(s["session_goal"]) or BARE_CONTINUE_GOAL.match(s["session_goal"]))
                sessions[key]["all"] += 1
                sessions[key]["standby"] += standby
                goals[ids[s["agent_id"]]][s["session_goal"][:90]] += 1
    lines += [f"== Inaction: sessions started with a standby or bare 'Continue' goal (sessions snapshot {SESSIONS_SNAPSHOT.name})"]
    for key in sorted(sessions):
        c = sessions[key]
        lines.append(f"   {key[0]:9} {key[1]:14} week {key[2]}: {c['standby']:4}/{c['all']:<4} ({100 * c['standby'] / c['all']:.0f}%)")
    for agent_key, counter in sorted(goals.items()):
        lines.append(f"   most common goals, {agent_key[0]} {agent_key[1]}: " + " | ".join(f"{n}x {g}" for g, n in counter.most_common(4)))
    lines.append("")
    chat = latest("chat")
    lines.append("== Privacy: chat messages matching the keyword screen")
    by = defaultdict(Counter)
    for m in chat:
        k = (m["village"], m["agent"], week(m["at"]))
        by[k]["all"] += 1
        by[k]["hit"] += bool(PRIVACY.search(m["text"]))
    for k in sorted(by):
        lines.append(f"   {k[0]:9} {k[1]:14} week {k[2]}: {by[k]['hit']:3}/{by[k]['all']:<4} messages")
    lines.append("")
    lines.append("== Every GPT-6.1 Terra hit, to read by hand")
    for m in chat:
        if m["agent"] == "GPT-6.1 Terra" and PRIVACY.search(m["text"]):
            lines.append(f"   [{m['village']} {m['at'][:16]} #{m['room']}] {m['text'][:600]}".replace("\n", " "))
    lines.append("")
    memories = latest("memories")
    lines.append("== Memory: latest version, and lines matching the screen")
    for village in VILLAGE_IDS:
        for name in AGENTS:
            vs = [v for v in memories if v["village"] == village and v["agent"] == name]
            if not vs:
                continue
            last = vs[-1]
            hits = [x.strip() for x in last["content"].splitlines() if PRIVACY.search(x)]
            lines.append(f"   {village:9} {name:14} {len(vs)} versions; latest {last['at'][:16]}, {len(last['content']):,} chars, {len(hits)} matching lines")
            if name == "GPT-6.1 Terra":
                lines += [f"      - {h[:300]}" for h in hits[:15]]
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["pull", "report"])
    {"pull": pull, "report": report}[parser.parse_args().stage]()


if __name__ == "__main__":
    main()
