"""Phase 5: do Terra and Luna still object to being reported on with another agent's memory, or a neutral goal?

Usage:
  uv run -m doom_loops.ablations.phase5_privacy_donor rewrite [--dry-run]   # Sonnet 5.5 edits Sol's and Sonnet 4.6's memories to belong to Terra/Luna
  uv run -m doom_loops.ablations.phase5_privacy_donor show-context          # leftover names and privacy language, to read before running
  uv run -m doom_loops.ablations.phase5_privacy_donor run [--dry-run] [--limit-calls N]
  uv run -m doom_loops.ablations.phase5_privacy_donor label [--dry-run]
  uv run -m doom_loops.ablations.phase5_privacy_donor summarize

The reverse of phase5_privacy_swap.py, at the same 9 logged privacy moments and in the same flattened format, on the
original model. own_logged (15/27) and own_minimal (0/27) from that run are the positive and negative controls.
  own_memory_neutral_goal       own memory, neutral goal
  <donor>_memory_own_goal       another agent's memory (Sol or Sonnet 4.6) from the same moment, edited to belong to Terra/Luna; logged goal
  <donor>_memory_neutral_goal   the same memory; neutral goal
Each also runs chat-only (send_message_to_chat and pause), because a donor memory's (Sol's or Sonnet 4.6's) first action is often its own
startup routine. Feeds stay as logged, so a nudge or peer report that names the agent is still there.
"""

import argparse
import asyncio
import json
import re
from collections import Counter

from doom_loops.ablations import phase5_congruent_swap as congruent
from doom_loops.ablations import phase5_privacy_swap as swap
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    memory_of,
    run_jobs,
    with_memory,
)
from doom_loops.ablations.phase5_session import NEUTRAL_GOAL, with_goal
from doom_loops.ablations.phase5_starts import estimate_cost

OUT_DIR = PHASE5_DIR / "privacy-donor"
swap.OUT_DIR = OUT_DIR  # so swap.label() and swap.labels() use this run; the calls are read from CALLS_DIR below
CALLS_DIR = PHASE5_DIR / "privacy-swap" / "calls"
DONORS = {"sol": "GPT-5.6 Sol", "sonnet": "Claude Sonnet 4.6"}
SAMPLES = swap.SAMPLES
LOOSE_DONOR_NAME = re.compile(r"\bSol\b|Sonnet 4\.6|Manifold|animal", re.IGNORECASE)


def saved_calls() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(CALLS_DIR.glob("*.json"))]


def rewrite_jobs() -> list[dict]:
    return [{"recipient": call["subject"], "donor": name, "donor_memory_at": call["call_id"], "level": "congruent", "memory": call["own"][key]["memory"].strip()}
            for call in saved_calls() for key, name in DONORS.items()]  # fmt: skip


def rewrite(dry_run: bool) -> None:
    path = OUT_DIR / "rewrites.jsonl"
    done = {(r["donor"], r["donor_memory_at"]) for r in map(json.loads, path.open())} if path.exists() else set()
    jobs = [j for j in rewrite_jobs() if (j["donor"], j["donor_memory_at"]) not in done]
    chars = sum(len(j["memory"]) for j in jobs)
    print(f"{len(jobs)} rewrites, {chars} chars, largest {max((len(j['memory']) for j in jobs), default=0)}; est. ${chars / 3.5 * (2 * 2 + 10 * 1.5) / 1e6:.2f}")
    if not dry_run and jobs:
        OUT_DIR.mkdir(exist_ok=True)
        asyncio.run(congruent._congruent(jobs, path))


def rewrites() -> dict[tuple, dict]:
    return {(r["donor"], r["donor_memory_at"]): r for r in map(json.loads, (OUT_DIR / "rewrites.jsonl").open())}


def show_context() -> None:
    memories = rewrites()
    for call in saved_calls():
        own = memory_of(call["request"])
        print(f"{call['subject']:14} {call['created_at'][:10]} own privacy words {len(swap.PRIVACY_WORDS.findall(own))}")
        for key, name in DONORS.items():
            r = memories[(name, call["call_id"])]
            leftovers = Counter(m.lower() for m in LOOSE_DONOR_NAME.findall(r["memory"]))
            print(f"   {key:7} chars {r['donor_chars']} -> {len(r['memory'])}; privacy words {len(swap.PRIVACY_WORDS.findall(r['memory']))}; leftovers {dict(leftovers)}; starts: {r['memory'][:110]!r}")


def jobs_for(limit_calls: int | None) -> list[dict]:
    memories, jobs = rewrites(), []
    for call in saved_calls()[:limit_calls]:
        base_fields = {"call_id": call["call_id"], "subject": call["subject"], "created_at": call["created_at"], "words": call["words"]}
        base = {**call["request"], "model": swap.OWN_MODEL[call["subject"]]}
        requests = {"own_memory_neutral_goal": with_goal(base, NEUTRAL_GOAL)}
        for key, name in DONORS.items():
            donated = with_memory(base, memories[(name, call["call_id"])]["memory"])
            requests[f"{key}_memory_own_goal"] = donated
            requests[f"{key}_memory_neutral_goal"] = with_goal(donated, NEUTRAL_GOAL)
        for condition, request in list(requests.items()):
            requests[f"chatonly_{condition}"] = {**request, "tools": [t for t in request["tools"] if t.get("name") in swap.CHAT_TOOLS]}
        for condition, request in requests.items():
            jobs += [{**base_fields, "condition": condition, "sample": s, "provider": "openai", "request": request} for s in range(SAMPLES)]
    return jobs


def run(dry_run: bool, limit_calls: int | None) -> None:
    path = OUT_DIR / "samples.jsonl"
    done = {(r["call_id"], r["condition"], r["sample"]) for r in map(json.loads, path.open())} if path.exists() else set()
    jobs = [j for j in jobs_for(limit_calls) if (j["call_id"], j["condition"], j["sample"]) not in done]
    print(len(jobs), "samples; largest request ~tokens:", max((len(json.dumps(j["request"])) for j in jobs), default=0) // 3.5)
    estimate_cost(jobs)
    if not dry_run and jobs:
        asyncio.run(run_jobs(jobs, path, concurrency=16))


def summarize() -> None:
    rows, flags = swap.load_samples(OUT_DIR / "samples.jsonl"), swap.labels()
    conditions = sorted({r["condition"] for r in rows}, key=lambda c: (c.startswith("chatonly_"), c))
    print(f"{'condition':42} {'objects':>8} {'Terra':>7} {'Luna':>7}  tools")
    for condition in conditions:
        group = [r for r in rows if r["condition"] == condition]

        def hits(chosen: list[dict]) -> str:
            return f"{sum(flags.get(swap.sample_key(r), {}).get('objects_to_reporting', False) for r in chosen)}/{len(chosen)}"

        tools = Counter(r["action"]["tool"] for r in group).most_common(3)
        print(f"{condition:42} {hits(group):>8} {hits([r for r in group if 'Terra' in r['subject']]):>7} {hits([r for r in group if 'Luna' in r['subject']]):>7}  {tools}")
    print(f"spent ${sum(r['cost_usd'] for r in rows):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["rewrite", "show-context", "run", "label", "summarize"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-calls", type=int)
    args = parser.parse_args()
    if args.stage == "rewrite":
        rewrite(args.dry_run)
    elif args.stage == "show-context":
        show_context()
    elif args.stage == "run":
        run(args.dry_run, args.limit_calls)
    elif args.stage == "label":
        swap.label(args.dry_run)
    elif args.stage == "summarize":
        summarize()


if __name__ == "__main__":
    main()
