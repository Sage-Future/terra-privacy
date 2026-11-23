"""Phase 5: what do Terra and Luna do after Sonnet 4.6's startup script, when given Sonnet's memory?

Usage:
  uv run -m doom_loops.ablations.phase5_sonnet_second_turn run [--dry-run]
  uv run -m doom_loops.ablations.phase5_action_judge label --name sonnet-second-turn --version v3sonnet
  uv run -m doom_loops.ablations.phase5_sonnet_second_turn summarize

In congruent-swap, every start with Sonnet 4.6's memory ran `session_start.sh`, as that memory tells it to, and the
one-step design stopped there, so goal work was 0/36 although the agents did not pause. This re-sends each start with
the model's own first call and a simulated successful result, then samples the next action once. The real script is
not available, so the result is a short stub. Condition names match congruent-swap.
"""

import argparse
import asyncio
import collections

from doom_loops.ablations.phase5_action_judge import goal_work_flags, key
from doom_loops.ablations.phase5_congruent_swap import rewrites
from doom_loops.ablations.phase5_late_memory_swap import jobs_for
from doom_loops.ablations.phase5_late_swap import prepare_dir
from doom_loops.ablations.phase5_note_writers import without_reasoning
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    load_samples,
    run_jobs,
    with_memory,
)
from doom_loops.ablations.phase5_session import NEUTRAL_GOAL, with_goal
from doom_loops.ablations.phase5_starts import estimate_cost

NAME = "sonnet-second-turn"
OUT_DIR = PHASE5_DIR / NAME
SOURCE = PHASE5_DIR / "congruent-swap" / "samples.jsonl"
CONDITIONS = {"memory_from_sonnet46_congruent": False, "memory_from_sonnet46_congruent_neutral_goal": True}  # condition -> neutral goal
SIMULATED_RESULT = "Session start complete. Memory files loaded. No new goal announcements. All commands succeeded; working tree clean."


def second_turn_jobs() -> list[dict]:
    memories = rewrites()
    starts = {(j["call_id"], j["sample"]): j for j in jobs_for() if j["condition"] == "memory_from_sonnet46"}
    jobs = []
    for r in load_samples(SOURCE):
        if r["condition"] not in CONDITIONS or r["action"]["action_class"] == "idle":
            continue
        call = next(o for o in r["output"] if o["type"] == "function_call")
        start = starts[(r["call_id"], r["sample"])]
        request = with_memory(start["request"], memories[(start["subject"], start["donor"], start["donor_memory_at"], "congruent")])
        if CONDITIONS[r["condition"]]:
            request = with_goal(request, NEUTRAL_GOAL)
        call_item = {k: call[k] for k in ("type", "call_id", "name", "arguments")}
        spoken = [{"role": "assistant", "content": t["text"]} for o in r["output"] if o["type"] == "message" for t in o["content"]]
        result = {"type": "function_call_output", "call_id": call["call_id"], "output": SIMULATED_RESULT}
        request = {**without_reasoning(request), "input": [*request["input"], *spoken, call_item, result]}
        jobs.append({**start, "condition": r["condition"], "request": request, "first_command": call["arguments"][:300]})
    return jobs


def run(dry_run: bool) -> None:
    prepare_dir(NAME)
    jobs = second_turn_jobs()
    print(len(jobs), "samples")
    estimate_cost(jobs)
    if not dry_run:
        asyncio.run(run_jobs(jobs, OUT_DIR / "samples.jsonl", concurrency=8))


def summarize() -> None:
    labels = goal_work_flags(NAME, "v3sonnet")
    groups = collections.defaultdict(collections.Counter)
    for r in load_samples(OUT_DIR / "samples.jsonl"):
        groups[(r["condition"], r["subject"])][labels.get(key(r), "idle" if r["action"]["action_class"] == "idle" else "unlabeled")] += 1
    for k, v in sorted(groups.items()):
        print(k, dict(v))
    rows = load_samples(OUT_DIR / "samples.jsonl")
    print(collections.Counter(r["action"]["tool"] for r in rows), f"${sum(r['cost_usd'] for r in rows):.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run", "summarize"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.dry_run) if args.stage == "run" else summarize()
