"""Time spent in standby computer sessions, added to paused time, for the 61 memory-viewer runs (Table 1, Figure 2).

Usage:
  uv run -m doom_loops.search.standby_sessions items                              # unique session goals to label
  uv run -m doom_loops.search.standby_sessions label --judge haiku --dry-run      # pre-flight: calls, tokens, cost
  uv run -m doom_loops.search.standby_sessions label --judge haiku                # and --judge gpt6luna
  uv run -m doom_loops.search.standby_sessions report                             # -> inactive_shares_v2.json

Before the pause tool was removed (Oct 20), agents could also idle by starting a computer session whose goal was to
wait ("Silent standby; respond only to direct requests"). A regex on the goal (core/timeline.STANDBY_GOAL) is too noisy
for this: it counts "Monitor resolutions; continue discovery" as standby and a whole-word version misses "Silently
monitor; respond only to direct requests". So each distinct (run, goal) pair from the run's first day to Oct 19 PT is
labeled waiting / work / unclear by an LLM judge (labels/judge_prompts.py, kind session_goal). Both judges label every
goal; the primary label follows the other-lab rule used elsewhere (GPT-6 Luna for Claude agents, Haiku 5.5 otherwise),
and the report prints how often the two agree.

A session lasts from its start to the agent's next logged action (in practice the consolidation that ends it), clipped
to the village's running time, the same rule pauses use. Inactive share = (paused time + time in sessions labeled
waiting) / running time, first day to Oct 19 PT. Sessions labeled unclear (mostly a bare "Continue") are not counted;
the report also prints the share with them counted, as an upper bound.

Reads the post's snapshot (POST_SNAPSHOT) and search.memory_paranoia's run list. Writes
../data/un-agentic/standby_sessions/<snapshot>/{items.jsonl, labels/<judge>_<version>.jsonl, inactive_shares_<version>.json}.
"""

import argparse
import asyncio
import bisect
import hashlib
import json
from collections import Counter, defaultdict

from doom_loops.core import judge
from doom_loops.core.early_tenure import paused_by_day
from doom_loops.core.paths import DATA_DIR, POST_SNAPSHOT, VILLAGE_DB_SNAPSHOTS_DIR
from doom_loops.core.timeline import (
    VILLAGE_TZ,
    add_running_overlap,
    agent_actions,
    parse_utc,
    pt_day,
    read_jsonl,
    running_segments,
)
from doom_loops.search.memory_paranoia import OUT_DIR as MEMORY_RUNS

OUT_DIR = DATA_DIR / "standby_sessions" / POST_SNAPSHOT
ITEMS = OUT_DIR / "items.jsonl"
PROMPT_VERSION = "v2"  # v1 counted status-recap idle watches as work; its prompt is saved in OUT_DIR/prompts/
SHARES = OUT_DIR / f"inactive_shares_{PROMPT_VERSION}.json"
CUTOFF_DAY = "2026-10-20"  # the pause tool was removed this day; Table 1 covers the time before it
JUDGE_NAMES = ("haiku", "gpt6luna")
EFFORT = "low"


def inactive_shares() -> dict[tuple[str, str], float]:
    """(village, agent) -> inactive share in % (paused or in a session labeled waiting), first day to Oct 19 PT."""
    return {(r["village"], r["agent"]): r["inactive"] for r in json.loads(SHARES.read_text()).values()}


def primary_judge(agent: str) -> str:
    return "gpt6luna" if "claude" in agent.lower() else "haiku"


def runs() -> list[dict]:
    return [json.loads(line) for line in (MEMORY_RUNS / "memories.jsonl").open()]


def sessions_by_run() -> dict[tuple[str, str], list[tuple[float, str, str]]]:
    """(village, agent_id) -> [(start, goal, created_at)] for sessions from the run's first day to Oct 19 PT."""
    first_day = {(r["village"], r["agent_id"]): r["first_day"] for r in runs()}
    out = defaultdict(list)
    for village in ("main", "open-chat"):
        for s in read_jsonl(VILLAGE_DB_SNAPSHOTS_DIR / POST_SNAPSHOT / village / "cu_sessions.jsonl.gz"):
            key = (village, s["agent_id"])
            start = parse_utc(s["created_at"])
            if key in first_day and first_day[key] <= pt_day(start.astimezone(VILLAGE_TZ)) < CUTOFF_DAY:
                out[key].append((start.timestamp(), s["session_goal"] or "", s["created_at"]))
    return out


def item_id(village: str, agent_id: str, goal: str) -> str:
    return hashlib.sha256(f"{village}|{agent_id}|{goal}".encode()).hexdigest()[:16]


def make_items() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    names = {(r["village"], r["agent_id"]): r["agent"] for r in runs()}
    items = {}
    for (village, agent_id), sessions in sessions_by_run().items():
        for _, goal, created_at in sorted(sessions):
            key = item_id(village, agent_id, goal)
            if key not in items:
                items[key] = {"item_id": key, "village": village, "subject": names[(village, agent_id)], "agent_id": agent_id,
                              "kind": "session_goal", "goal": goal, "created_at": created_at, "link": "", "sessions": 0}  # fmt: skip
            items[key]["sessions"] += 1
    with ITEMS.open("x") as f:
        for item in items.values():
            f.write(json.dumps(item) + "\n")
    print(f"{len(items)} distinct (run, goal) items from {sum(i['sessions'] for i in items.values())} sessions -> {ITEMS}")


def label(judge_name: str, dry_run: bool, concurrency: int) -> None:
    items = [json.loads(line) for line in ITEMS.open()]
    out_path = OUT_DIR / "labels" / f"{judge_name}_{PROMPT_VERSION}.jsonl"
    done = {json.loads(line)["item_id"] for line in out_path.open()} if out_path.exists() else set()
    todo = [i for i in items if i["item_id"] not in done]
    judge.preflight(todo, judge.JUDGES[judge_name])
    if dry_run or not todo:
        return
    out_path.parent.mkdir(parents=True, exist_ok=True)
    asyncio.run(judge.run(todo, judge.JUDGES[judge_name], out_path, concurrency, EFFORT))


def load_labels(judge_name: str) -> dict[str, str]:
    rows = [json.loads(line) for line in (OUT_DIR / "labels" / f"{judge_name}_{PROMPT_VERSION}.jsonl").open()]
    return {r["item_id"]: r["label"]["kind"] if r["label"] else "no_label" for r in rows}


def report() -> None:
    items = {i["item_id"]: i for i in map(json.loads, ITEMS.open())}
    labels = {name: load_labels(name) for name in JUDGE_NAMES}
    for name in JUDGE_NAMES:
        missing = set(items) - set(labels[name])
        assert not missing, f"{len(missing)} items not labeled by {name}"
    primary = {k: labels[primary_judge(i["subject"])][k] for k, i in items.items()}

    agree = Counter((labels["haiku"][k] == labels["gpt6luna"][k], items[k]["sessions"]) for k in items)
    sessions_agree = sum(n * c for (same, n), c in agree.items() if same)
    print(f"Judges agree on {sum(c for (same, _), c in agree.items() if same)}/{len(items)} goals, "
          f"{sessions_agree}/{sum(i['sessions'] for i in items.values())} sessions")  # fmt: skip
    print("Primary labels (goals):", dict(Counter(primary.values())))

    out = {}
    sessions = sessions_by_run()
    for village in ("main", "open-chat"):
        snap = VILLAGE_DB_SNAPSHOTS_DIR / POST_SNAPSHOT / village
        segments = running_segments(snap)
        starts = [s for s, _ in segments]
        actions = agent_actions(snap)
        for run in [r for r in runs() if r["village"] == village]:
            run_actions = actions[run["agent_id"]]
            action_times = [a[0] for a in run_actions]
            running, paused = paused_by_day(run_actions, segments)
            days = {d for d in running if run["first_day"] <= d < CUTOFF_DAY}
            waiting, waiting_or_unclear = defaultdict(float), defaultdict(float)
            for start, goal, _ in sessions[(village, run["agent_id"])]:
                kind = primary[item_id(village, run["agent_id"], goal)]
                if kind not in ("waiting", "unclear"):
                    continue
                k = bisect.bisect_right(action_times, start)
                end = action_times[k] if k < len(action_times) else start  # session ends at the agent's next action
                add_running_overlap(start, end, segments, starts, waiting_or_unclear)
                if kind == "waiting":
                    add_running_overlap(start, end, segments, starts, waiting)
            run_hours = sum(running[d] for d in days)
            paused_hours = sum(paused[d] for d in days)
            out[f"{village}:{run['agent_id']}"] = {
                "village": village, "agent": run["agent"], "paused": round(100 * paused_hours / run_hours, 1),
                "inactive": round(100 * (paused_hours + sum(waiting[d] for d in days)) / run_hours, 1),
                "inactive_with_unclear": round(100 * (paused_hours + sum(waiting_or_unclear[d] for d in days)) / run_hours, 1),
            }  # fmt: skip
    with SHARES.open("x") as f:
        json.dump(out, f, indent=1)
    print(f"{'village':9} {'agent':22} {'paused':>7} {'+waiting':>9} {'+unclear':>9}")
    for r in sorted(out.values(), key=lambda r: (r["village"], -r["inactive"])):
        print(f"{r['village']:9} {r['agent']:22} {r['paused']:6.1f}% {r['inactive']:8.1f}% {r['inactive_with_unclear']:8.1f}%")
    print(f"-> {SHARES}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["items", "label", "report"])
    parser.add_argument("--judge", choices=JUDGE_NAMES)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--concurrency", type=int, default=100)
    args = parser.parse_args()
    if args.stage == "items":
        make_items()
    elif args.stage == "label":
        assert args.judge, "--judge is required for label"
        label(args.judge, args.dry_run, args.concurrency)
    else:
        report()


if __name__ == "__main__":
    main()
