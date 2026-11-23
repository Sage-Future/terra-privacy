"""Terra note replays with the logged reasoning restored (memory_prompts.py drops it).

The logged note requests carry Terra's earlier reasoning only as ids. The same items, with encrypted_content, are in
the outputs of the earlier calls of the session, so they can be put back and the request sent with store=False.

Usage:
  uv run -m doom_loops.feedback.memory_prompts_reasoning recover          # full reasoning items for every Terra note call
  uv run -m doom_loops.feedback.memory_prompts_reasoning test --dry-run   # 2 calls: oldest and newest restorable save
  uv run -m doom_loops.feedback.memory_prompts_reasoning test

Writes ../data/un-agentic/memory-prompts/{reasoning_items/<note call id>.json, reasoning_test_v1.jsonl}.
"""

import argparse
import asyncio
import json
from datetime import datetime, timedelta

import openai

from doom_loops.ablations.phase5_resample import REQUEST_TIMEOUT_S, send
from doom_loops.core.db import connect
from doom_loops.core.judge import openai_client
from doom_loops.feedback.memory_prompts import (
    OUT_DIR,
    generations,
    load_call,
    load_units,
    memory_rows,
    note_request,
    price,
    tokens,
)

REASONING_DIR = OUT_DIR / "reasoning_items"
TEST = OUT_DIR / "reasoning_test_v1.jsonl"
AGENT = "GPT-5.6 Terra"
LOOKBACK_DAYS = [2, 14]  # search earlier calls this far back; widen once if any id is missing


def terra_units() -> list[dict]:
    return sorted((u for u in load_units() if u["agent"] == AGENT), key=lambda u: load_call(u["note_call_id"])["created_at"])


def reasoning_ids(call: dict) -> list[str]:
    return [item["id"] for item in call["input"]["input"] if item.get("type") == "reasoning"]


def recover(units: list[dict]) -> None:
    """For each note call, find its reasoning items (with encrypted_content) in earlier outputs by the same agent.
    Saves the items of calls where every id is found; prints coverage for the rest."""
    REASONING_DIR.mkdir(exist_ok=True)
    c = connect()
    agent_ids = {}
    for u in units:
        path = REASONING_DIR / f"{u['note_call_id']}.json"
        if path.exists():
            continue
        call = load_call(u["note_call_id"])
        wanted = set(reasoning_ids(call))
        agent_ids.setdefault(u["village"], memory_rows(u["village"], AGENT)[1])
        end = datetime.fromisoformat(call["created_at"])
        found, id_only = {}, set()
        for days in LOOKBACK_DAYS:
            rows = c.execute("SELECT output FROM llm_calls WHERE agent_id = %s AND created_at >= %s AND created_at < %s",
                             (agent_ids[u["village"]], end - timedelta(days=days), end)).fetchall()  # fmt: skip
            for row in rows:
                for item in row["output"] if isinstance(row["output"], list) else []:
                    if isinstance(item, dict) and item.get("type") == "reasoning" and item.get("id") in wanted:
                        if item.get("encrypted_content"):
                            found[item["id"]] = item
                        else:
                            id_only.add(item["id"])
            if set(found) == wanted:
                break
        status = "complete" if set(found) == wanted else "INCOMPLETE"
        print(f"{call['created_at'][:16]} {u['note_call_id'][:8]} {status}: {len(found)}/{len(wanted)} with encrypted_content,"
              f" {len(id_only - set(found))} found without it")  # fmt: skip
        if status == "complete":
            with path.open("x") as f:
                json.dump(found, f)


def restorable(units: list[dict]) -> list[dict]:
    return [u for u in units if (REASONING_DIR / f"{u['note_call_id']}.json").exists()]


def test_units() -> list[dict]:
    """The oldest and newest Terra saves whose reasoning is fully restorable (tests whether age matters)."""
    units = restorable(terra_units())
    return [units[0], units[-1]]


async def run_test(jobs: list[dict]) -> None:
    clients = {"openai": openai_client().with_options(timeout=REQUEST_TIMEOUT_S)}
    with TEST.open("a") as out:
        for job in jobs:  # one at a time: a rejection should stop the test, and its full message is the result
            try:
                row = await send(clients, job)
            except openai.APIStatusError as error:
                print(f"REJECTED {job['call_id']}: {error.status_code} {error.message}")
                raise
            out.write(json.dumps({**row, "request_input_items": len(job["request"]["input"])}) + "\n")
            print(f"accepted {job['call_id']}: usage {json.dumps(row['usage'])}, ${row['cost_usd']:.3f}")


def test(dry_run: bool) -> None:
    units = test_units()
    done = {json.loads(line)["unit_id"] for line in TEST.open()} if TEST.exists() else set()
    gens = generations()
    jobs = []
    for u in units:
        reasoning = json.loads((REASONING_DIR / f"{u['note_call_id']}.json").read_text())
        request = note_request(u, "village", reasoning)
        n_in = tokens(request)
        old = gens[(u["unit_id"], "note", "village", 0)]["usage"]
        print(f"{load_call(u['note_call_id'])['created_at'][:10]} {u['unit_id'][:8]}: {len(reasoning)} reasoning items,"
              f" ~{n_in:,} input tokens by chars (encrypted text inflates this);"
              f" dropped-reasoning replay billed {old['input_tokens']:,} in / {old['output_tokens']:,} out;"
              f" est ${price(request['model'], n_in, old['output_tokens']):.2f}")  # fmt: skip
        if u["unit_id"] not in done:
            jobs.append({"unit_id": u["unit_id"], "agent": AGENT, "kind": u["kind"], "step": "note", "condition": "village_reasoning",
                         "sample": 0, "provider": "openai", "call_id": u["note_call_id"], "request": request})  # fmt: skip
    if not dry_run and jobs:
        asyncio.run(run_test(jobs))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["recover", "test"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "recover":
        recover(terra_units())
    else:
        test(args.dry_run)


if __name__ == "__main__":
    main()
