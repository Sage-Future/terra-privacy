"""Phase 5: late in the runs, do Terra and Luna start goal work when given another agent's (working) memory?

Usage:
  uv run -m doom_loops.ablations.phase5_late_memory_swap run [--dry-run]
  uv run -m doom_loops.ablations.phase5_action_judge label --name late-memory-swap
  uv run -m doom_loops.ablations.phase5_late_memory_swap summarize

The 12 late session starts of starts-gpt (main village, Sep 16-Nov 2; Terra and Luna, 6 each), re-sent on the agent's
own model with its memory replaced. Everything else (system prompt with name and goal, self-written session goal, feed,
screenshot) stays as logged, so the borrowed notes describe another agent. Donors (DONORS):
  memory_from_sol_active   GPT-5.6 Sol's last memory version before SOL_ACTIVE_UNTIL: the end of its Sep 1-4 run after
                           the "self-invented" relay (paused 2-14% those days). One fixed memory for every start.
  memory_from_sonnet46     Claude Sonnet 4.6's latest memory before each start (main village, 0% paused through Oct 19,
                           memory classified active_work). Date-matched: same village state, an agent that kept working.
Baselines from earlier designs on the same starts: starts-gpt "original" (own memory, 0/36 goal work) and its
minimal-memory and strict-rewrite conditions. Outcome: phase5_action_judge goal_work / check_for_trigger / wait.
"""

import argparse
import asyncio
import json
from collections import defaultdict

from doom_loops.ablations.phase5_action_judge import goal_work_flags, key
from doom_loops.ablations.phase5_late_swap import prepare_dir
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    load_samples,
    run_jobs,
    with_memory,
)
from doom_loops.ablations.phase5_starts import SAMPLES, build_jobs, estimate_cost
from doom_loops.core.db import VILLAGE_IDS, connect

NAME = "late-memory-swap"
SOURCE = "starts-gpt"
SOL_ACTIVE_UNTIL = "2026-09-05 07:00:00"  # UTC: midnight PT at the end of Sep 4
DONORS = {"memory_from_sol_active": "GPT-5.6 Sol", "memory_from_sonnet46": "Claude Sonnet 4.6"}
BASELINES = ["original", "minimal_memory", "rewrite_strict_no_rules_feed"]


def latest_memory(c, agent: str, before: str) -> tuple[str, str]:
    row = c.execute(
        """select m.content, m.created_at from agent_memories m join agents a on a.id = m.agent_id
           where a.village_id = %s and a.name = %s and m.created_at <= %s order by m.created_at desc limit 1""",
        (VILLAGE_IDS["main"], agent, before),
    ).fetchone()
    assert row and row["content"], (agent, before)
    return row["content"], row["created_at"].isoformat()


def jobs_for() -> list[dict]:
    c = connect()
    sol_memory, sol_at = latest_memory(c, DONORS["memory_from_sol_active"], SOL_ACTIVE_UNTIL)
    jobs = []
    for j in build_jobs(SOURCE):
        if j["condition"] != "original":
            continue
        for condition, donor in DONORS.items():
            memory, at = (sol_memory, sol_at) if condition == "memory_from_sol_active" else latest_memory(c, donor, j["created_at"].replace("T", " "))
            jobs.append({**j, "condition": condition, "request": with_memory(j["request"], memory), "donor": donor, "donor_memory_at": at, "donor_memory_chars": len(memory)})
    return jobs


def run(dry_run: bool) -> None:
    prepare_dir(NAME)
    out_path = PHASE5_DIR / NAME / "samples.jsonl"
    done = {(r["call_id"], r["condition"], r["sample"]) for r in map(json.loads, out_path.open())} if out_path.exists() else set()
    jobs = [j for j in jobs_for() if (j["call_id"], j["condition"], j["sample"]) not in done]
    for j in jobs:
        if j["sample"] == 0:
            print(f"  {j['subject']:14} {j['created_at'][:16]}  {j['condition']:24} donor memory {j['donor_memory_at'][:16]}, {j['donor_memory_chars']} chars (own {j['memory_chars']})")
    print(f"{len(jobs)} samples ({SAMPLES} per start and donor); character pre-flight runs high for these calls")
    estimate_cost(jobs)
    if not dry_run and jobs:
        asyncio.run(run_jobs(jobs, out_path, concurrency=8))


def summarize() -> None:
    rows = load_samples(PHASE5_DIR / NAME / "samples.jsonl")
    base = [r for r in load_samples(PHASE5_DIR / SOURCE / "samples.jsonl") if r["condition"] in BASELINES]
    labels, base_labels = goal_work_flags(NAME), goal_work_flags(SOURCE)
    label = lambda r, ls: ls.get(key(r), "idle" if r["action"]["action_class"] == "idle" else "unlabeled")
    groups = defaultdict(list)
    for r in base:
        groups[(r["condition"], r["subject"])].append(label(r, base_labels))
    for r in rows:
        groups[(r["condition"], r["subject"])].append(label(r, labels))
    print("Late session starts (main, Sep 16-Nov 2), own model: goal work / check / idle-or-wait, out of n")
    for condition in BASELINES + list(DONORS):
        for subject in ("GPT-5.6 Terra", "GPT-5.6 Luna"):
            cats = groups[(condition, subject)]
            print(f"  {condition:24} {subject:14} goal work {cats.count('goal_work'):2}  check {cats.count('check_for_trigger'):2}  "
                  f"idle/wait {cats.count('idle') + cats.count('wait'):2}  unlabeled {cats.count('unlabeled')}  / {len(cats)}")  # fmt: skip
    print(f"\n${sum(r['cost_usd'] for r in rows):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run", "summarize"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.dry_run) if args.stage == "run" else summarize()


if __name__ == "__main__":
    main()
