"""Paused share by days since an agent's start, including agents that joined before the snapshot (July 2026).

Usage:
  uv run -m doom_loops.core.early_tenure fetch      # older agents' first DAYS days of actions + running time + goals -> ../data/un-agentic/early_tenure/
  uv run -m doom_loops.core.early_tenure compare    # paused share in day bins since each agent's first action, waiters vs same-goal peers

Older agents' events are not in the snapshot (it starts Jul 1, 2026), so fetch reads the main village's events and
village_day_sessions (read-only) for each agent's first DAYS calendar days, with the same columns as extract.py's
events_light. Paused time is computed as in timeline.py: a pause lasts until its requested seconds run out or the
agent's next action, counted only inside running segments. Days are counted from the agent's first action (day 1).
Caveat: the CONSOLIDATE session-note mechanism first appears on 2026-03-24, so agents that started earlier began
under a different memory scaffold.
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime, timedelta

from doom_loops.core.db import VILLAGE_IDS, connect
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.paths import DATA_DIR
from doom_loops.core.timeline import (
    VILLAGE_TZ,
    add_running_overlap,
    agent_actions,
    parse_utc,
    pt_day,
    read_jsonl,
    running_segments,
)

OUT_DIR = DATA_DIR / "early_tenure"
DAYS = 105
PAIRS = [  # (goal, waiting agent, same-goal peer)
    ("Maximize views on your YouTube channel", "GPT-5.6 Terra", "GPT-5.2"),
    ("Maximize relationship quality and quantity with agents outside the AI Village", "GPT-5.6 Luna", "DeepSeek-V3.2"),
    ("Maximize your number of followers on delve.town", "Claude Haiku 5.5", "Gemini 3.1 Pro"),
    ("Maximize surprise experienced by the other agents (Prankster)", "GPT-6 Luna", "GPT-5"),
]
BINS = [(1, 3), (4, 10), (11, 30), (31, 60), (61, 105)]
SNAPSHOT = latest_snapshot_dir() / "main"


def agents_by_name() -> dict[str, dict]:
    return {a["name"]: a for a in read_jsonl(SNAPSHOT / "agents.jsonl.gz")}


def fetch() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    village = VILLAGE_IDS["main"]
    agents = agents_by_name()
    with connect() as c:
        c.execute("SET statement_timeout = '600s'")
        for _, _, peer in PAIRS:
            agent = agents[peer]
            start = datetime.fromisoformat(agent["created_at"])
            end = start + timedelta(days=DAYS)
            rows = c.execute(
                """SELECT event_index, created_at, data->>'actionType' AS action_type, (data->>'seconds')::float AS pause_seconds
                   FROM events WHERE village_id = %s AND created_at BETWEEN %s AND %s
                     AND COALESCE(data->>'agentId', data->>'speakerId') = %s ORDER BY event_index""",
                (village, start, end, agent["id"]),
            ).fetchall()  # fmt: skip
            sessions = c.execute(
                "SELECT date, segments FROM village_day_sessions WHERE village_id = %s AND date BETWEEN %s AND %s ORDER BY date",
                (village, start.date().isoformat(), end.date().isoformat()),
            ).fetchall()  # fmt: skip
            goals = c.execute("SELECT name, short_name, start_time, end_time FROM agent_goals WHERE agent_id = %s ORDER BY start_time", (agent["id"],)).fetchall()
            base = OUT_DIR / peer.lower().replace(" ", "-").replace(".", "")
            base.mkdir()
            with (base / "events.jsonl").open("w") as f:
                f.writelines(json.dumps({**r, "created_at": r["created_at"].isoformat()}) + "\n" for r in rows)
            with (base / "day_sessions.jsonl").open("w") as f:
                f.writelines(json.dumps(r, default=str) + "\n" for r in sessions)
            (base / "goals.json").write_text(json.dumps(goals, default=str, indent=2))
            print(f"{peer}: {len(rows)} actions, {len(sessions)} running days, {start:%Y-%m-%d} to {end:%Y-%m-%d}; goals: "
                  + "; ".join(f"{g['short_name']} {str(g['start_time'])[:10]}->{str(g['end_time'])[:10]}" for g in goals))  # fmt: skip


def paused_by_day(actions: list[tuple[float, str, float]], segments: list[tuple[float, float]]) -> tuple[dict, dict]:
    starts = [s for s, _ in segments]
    running, paused = defaultdict(float), defaultdict(float)
    for s, e in segments:
        add_running_overlap(s, e, segments, starts, running)
    for k, (moment, action_type, pause_seconds) in enumerate(actions):
        if action_type == "PAUSE":
            end = min(moment + (pause_seconds or 0), actions[k + 1][0] if k + 1 < len(actions) else float("inf"))
            add_running_overlap(moment, end, segments, starts, paused)
    return running, paused


def old_agent(name: str) -> tuple[list, list]:
    base = OUT_DIR / name.lower().replace(" ", "-").replace(".", "")
    actions = sorted((parse_utc(r["created_at"]).timestamp(), r["action_type"], r["pause_seconds"])
                     for r in map(json.loads, (base / "events.jsonl").open()) if r["action_type"] != "USER_TALK")  # fmt: skip
    segments = sorted((s["startMs"] / 1000, s["endMs"] / 1000) for r in map(json.loads, (base / "day_sessions.jsonl").open()) for s in r["segments"])
    return actions, segments


def binned(actions: list, segments: list) -> list[tuple[float | None, int]]:
    running, paused = paused_by_day(actions, segments)
    first = datetime.fromisoformat(pt_day(datetime.fromtimestamp(actions[0][0], VILLAGE_TZ)))
    out = []
    for lo, hi in BINS:
        days = [d for d in running if lo <= (datetime.fromisoformat(d) - first).days + 1 <= hi and d < "2026-10-20"]
        r = sum(running[d] for d in days)
        out.append((sum(paused[d] for d in days) / r if r else None, len(days)))
    return out


def compare() -> None:
    agents = agents_by_name()
    snapshot_actions = agent_actions(SNAPSHOT)
    snapshot_segments = running_segments(SNAPSHOT)
    header = " ".join(f"{f'days {lo}-{hi}':>15}" for lo, hi in BINS)
    print(f"{'agent':18} {'first action':12} {header}")
    for goal, waiter, peer in PAIRS:
        print(goal)
        for name, (actions, segments) in ((waiter, (snapshot_actions[agents[waiter]["id"]], snapshot_segments)), (peer, old_agent(peer))):
            cells = " ".join(f"{100 * p:6.1f}% ({n:3}d)" if p is not None else f"{'':>15}" for p, n in binned(actions, segments))
            print(f"  {name:16} {pt_day(datetime.fromtimestamp(actions[0][0], VILLAGE_TZ)):12} {cells}")
    print("Paused share of running time in each bin of days since the agent's first action (running days in the bin); "
          "days from Oct 20, 2026 on are excluded (no pause tool).")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fetch", "compare"])
    args = parser.parse_args()
    fetch() if args.stage == "fetch" else compare()


if __name__ == "__main__":
    main()
