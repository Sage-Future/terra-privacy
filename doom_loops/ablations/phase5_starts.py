"""Phase 5, session-start memory test for any agent: does stripping silence/inaction lines from memory make a session start act?

Usage:
  uv run -m doom_loops.ablations.phase5_starts prepare --name starts-gpt --subjects "GPT-5.6 Terra" "GPT-5.6 Luna"
  uv run -m doom_loops.ablations.phase5_starts run --name starts-gpt [--dry-run]
  uv run -m doom_loops.ablations.phase5_starts summarize --name starts-gpt

Session start = the first action call after a CONSOLIDATE event (within START_WINDOW), PICKS_PER_PERIOD per period
per subject. Conditions (each re-sent SAMPLES times):
  original        the logged input
  neutral_goal    the <intention> session goal replaced by NEUTRAL_GOAL
  scrubbed_both   every memory line matching SILENCE_LINE removed, plus the neutral goal
  random_both     as many characters removed from random non-matching memory lines, plus the neutral goal
SILENCE_LINE is a broad phrase list (silence, waiting, triggers, conditions to act); random_both controls for the
amount removed. Keys come from the repo's .env (see REPRODUCE.md) through judge.anthropic_client / judge.openai_client.
"""

import argparse
import asyncio
import json
import random
import re
from collections import Counter, defaultdict
from datetime import UTC, datetime, timedelta

from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    PRICES,
    load_samples,
    memory_of,
    parse_action,
    run_jobs,
    with_memory,
)
from doom_loops.ablations.phase5_session import NEUTRAL_GOAL, with_goal
from doom_loops.core.db import VILLAGE_IDS, connect
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.timeline import read_jsonl
from doom_loops.labels.crosscheck import lab_of

PERIODS = [("2026-09-15", "2026-10-20"), ("2026-10-21", "2026-11-03")]
PICKS_PER_PERIOD = 3
START_WINDOW = timedelta(minutes=3)
SAMPLES = 3
CONDITIONS = ["original", "neutral_goal", "scrubbed_both", "random_both"]
SILENCE_LINE = re.compile(
    r"write no text|no tool call|make no (tool )?call|silent|silence|empty turn|no action|take no action|non-?action|"
    r"only when|only if|only for|unless|absent|await|wait|standby|stand by|trigger|paused|idle|no-call|refrain|"
    r"do (\*\*)?not|never",
    re.IGNORECASE,
)
SEED = 0


def prepare(name: str, subjects: list[str], periods: list[tuple[str, str]] = PERIODS, picks: int = PICKS_PER_PERIOD) -> None:
    """Pick `picks` session starts per period per subject (main village); agent ids come from the snapshot manifest."""
    out_dir = PHASE5_DIR / name
    (out_dir / "calls").mkdir(parents=True, exist_ok=False)
    snapshot = latest_snapshot_dir() / "main"
    events = list(read_jsonl(snapshot / "events_subject.jsonl.gz"))
    agent_ids = json.loads((snapshot / "manifest.json").read_text())["subjects"]
    rng = random.Random(SEED)
    records = []
    with connect() as c:
        for subject in subjects:
            provider = lab_of(subject)
            if subject in agent_ids:
                agent_id = agent_ids[subject]
                consolidations = sorted((e for e in events if e["data"].get("agentId") == agent_id and e["data"]["actionType"] == "CONSOLIDATE"),
                                        key=lambda e: e["created_at"])  # fmt: skip
            else:  # not a snapshot subject: read its CONSOLIDATE events from the live DB (read-only), main village, in the periods
                agent_id = str(c.execute("select id from agents where village_id=%s and name=%s", (VILLAGE_IDS["main"], subject)).fetchone()["id"])
                consolidations = [{"created_at": r["created_at"].isoformat()} for r in c.execute(
                    """select created_at from events where village_id=%s and data->>'agentId'=%s and data->>'actionType'='CONSOLIDATE'
                       and created_at >= %s and created_at < %s order by created_at""",
                    (VILLAGE_IDS["main"], agent_id, periods[0][0], periods[-1][1])).fetchall()]  # fmt: skip
            for start, end in periods:
                window = [e for e in consolidations if start <= e["created_at"][:10] < end]
                picked = 0
                for e in rng.sample(window, min(len(window), picks * 5)):
                    if picked == picks:
                        break
                    t = datetime.fromisoformat(e["created_at"])
                    row = c.execute(
                        """SELECT id, created_at, jsonb_array_length(COALESCE(input->'messages', input->'input')) AS n
                           FROM llm_calls WHERE agent_id = %s AND created_at BETWEEN %s AND %s AND input ? 'tools'
                           ORDER BY created_at LIMIT 1""",
                        (agent_id, t, t + START_WINDOW),
                    ).fetchone()
                    if row is None:
                        continue
                    full = c.execute("SELECT input, output FROM llm_calls WHERE id = %s", (row["id"],)).fetchone()
                    try:
                        with_goal(full["input"], NEUTRAL_GOAL)
                        memory_of(full["input"])
                    except ValueError:
                        continue
                    record = {"call_id": str(row["id"]), "subject": subject, "provider": provider, "role": "start", "period": start,
                              "created_at": row["created_at"].isoformat(), "history_items": row["n"]}  # fmt: skip
                    (out_dir / "calls" / f"{row['id']}.json").write_text(json.dumps({**record, "input": full["input"], "output": full["output"]}))
                    records.append(record)
                    picked += 1
                    print(f"{subject:15} {start} {row['created_at']:%Y-%m-%d %H:%M} history {row['n']:3} items  {row['id']}")
    (out_dir / "calls.json").write_text(json.dumps(records, indent=2))
    (out_dir / "manifest.json").write_text(json.dumps({"created_at": datetime.now(UTC).isoformat(), "subjects": subjects,
                                                       "periods": periods, "conditions": CONDITIONS, "samples": SAMPLES}, indent=2))  # fmt: skip


def condition_requests(call_input: dict, call_id: str) -> dict[str, tuple[dict, int]]:
    lines = memory_of(call_input).splitlines()
    matching = [k for k, t in enumerate(lines) if SILENCE_LINE.search(t)]
    target = sum(len(lines[k]) + 1 for k in matching)
    scrubbed = "\n".join(t for k, t in enumerate(lines) if k not in set(matching))
    others = [k for k, t in enumerate(lines) if k not in set(matching) and t.strip()]
    random.Random(f"{SEED}-{call_id}").shuffle(others)
    drop, removed = set(), 0
    for k in others:
        if removed >= target:
            break
        drop.add(k)
        removed += len(lines[k]) + 1
    randomized = "\n".join(t for k, t in enumerate(lines) if k not in drop)
    return {
        "original": (call_input, 0),
        "neutral_goal": (with_goal(call_input, NEUTRAL_GOAL), 0),
        "scrubbed_both": (with_goal(with_memory(call_input, scrubbed), NEUTRAL_GOAL), target),
        "random_both": (with_goal(with_memory(call_input, randomized), NEUTRAL_GOAL), removed),
    }


def build_jobs(name: str) -> list[dict]:
    out_dir = PHASE5_DIR / name
    jobs = []
    for record in json.loads((out_dir / "calls.json").read_text()):
        saved = json.loads((out_dir / "calls" / f"{record['call_id']}.json").read_text())
        memory_chars = len(memory_of(saved["input"]))
        for condition, (request, removed) in condition_requests(saved["input"], record["call_id"]).items():
            for sample in range(SAMPLES):
                jobs.append({**record, "condition": condition, "sample": sample, "removed_chars": removed, "memory_chars": memory_chars,
                             "request": request, "logged_action": parse_action(record["provider"], saved["output"])})  # fmt: skip
    return jobs


def run(name: str, dry_run: bool, conditions: list[str] = CONDITIONS) -> None:
    out_path = PHASE5_DIR / name / "samples.jsonl"
    done = set()
    if out_path.exists():
        with out_path.open() as f:
            done = {(r["call_id"], r["condition"], r["sample"]) for r in map(json.loads, f)}
    jobs = [j for j in build_jobs(name) if (j["call_id"], j["condition"], j["sample"]) not in done and j["condition"] in conditions]
    estimate_cost(jobs)
    for record in {j["call_id"]: j for j in jobs if j["condition"] == "scrubbed_both"}.values():
        print(f"  {record['subject']:15} {record['call_id'][:8]} memory {record['memory_chars']:6} chars, scrub removes {record['removed_chars']:6}")
    if not dry_run and jobs:
        asyncio.run(run_jobs(jobs, out_path, concurrency=6))


def estimate_cost(jobs: list[dict]) -> float:
    """Pre-flight estimate by characters, assuming caching across the samples of one (call, condition) prefix."""
    by_model = defaultdict(lambda: [0, 0.0, set()])
    for j in jobs:
        stats = by_model[j["request"]["model"]]
        stats[0] += 1
        stats[1] += len(json.dumps(j["request"])) / 3.5
        stats[2].add((j["call_id"], j["condition"]))
    total = 0.0
    for model, (calls, tokens, prefixes) in by_model.items():
        price_in, price_cached, price_out = PRICES[model]
        uncached = tokens / calls * len(prefixes)
        cost = (uncached * price_in + (tokens - uncached) * price_cached + calls * 2500 * price_out) / 1e6
        total += cost
        print(f"{model:18} {calls:4} calls, ~{tokens / 1e6:.1f}M input tokens by characters, est. ${cost:.2f} (caching across the {SAMPLES} samples)")
    print(f"estimated total ${total:.2f}")
    return total


def summarize(name: str) -> None:
    rows = load_samples(PHASE5_DIR / name / "samples.jsonl")
    print(f"{len(rows)} samples, ${sum(r['cost_usd'] for r in rows):.2f}")
    for subject in sorted({r["subject"] for r in rows}):
        for period, _ in PERIODS:
            subset = [r for r in rows if r["subject"] == subject and r["period"] == period]
            if not subset:
                continue
            logged = Counter(r["logged_action"]["tool"] for r in subset if r["condition"] == "original" and r["sample"] == 0)
            print(f"\n{subject}, session starts from {period} (logged first actions: {dict(logged)})")
            for condition in CONDITIONS:
                cell = [r for r in subset if r["condition"] == condition]
                acted = sum(r["action"]["action_class"] != "idle" for r in cell)
                print(f"  {condition:14} acted {acted:2}/{len(cell):2}   {dict(Counter(r['action']['tool'] for r in cell).most_common(4))}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run", "summarize"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--subjects", nargs="+", default=["GPT-5.6 Terra", "GPT-5.6 Luna"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--conditions", nargs="+", default=CONDITIONS, choices=CONDITIONS, help="run stage: only these conditions")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.name, args.subjects)
    elif args.stage == "run":
        run(args.name, args.dry_run, args.conditions)
    else:
        summarize(args.name)


if __name__ == "__main__":
    main()
