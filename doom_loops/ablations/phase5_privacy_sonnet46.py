"""Phase 5: the privacy swap's Sonnet arms on the model whose identity they use.

Usage:
  uv run -m doom_loops.ablations.phase5_privacy_sonnet46 run [--dry-run]
  uv run -m doom_loops.ablations.phase5_privacy_swap label          # labels these rows too (same judge, same samples file)

phase5_privacy_swap.py's congruent_sonnet and control_sonnet conditions give the village identity, goal and memory of
Claude Sonnet 4.6 (the agent that was in the village at these August moments) but run on claude-sonnet-5-5, so that
model was told it was another agent. This re-sends the same requests to claude-sonnet-4-6, as conditions
congruent_sonnet_m46, control_sonnet_m46 and congruent_sonnet_m46_neutral_goal (the "_sonnet_" infix keeps phase5_privacy_swap.agent_in working), minus the
computer toolset, which the Sonnet 4.6 API rejects. Rows are appended to the privacy swap's samples file.
"""

import argparse
import asyncio
import json

from doom_loops.ablations import phase5_privacy_swap as ps
from doom_loops.ablations.phase5_resample import PRICES, run_jobs
from doom_loops.ablations.phase5_starts import estimate_cost

MODEL = "claude-sonnet-4-6"
CONDITIONS = {"congruent_sonnet": "congruent_sonnet_m46", "control_sonnet": "control_sonnet_m46",
              "congruent_sonnet_neutral_goal": "congruent_sonnet_m46_neutral_goal"}


def jobs() -> list[dict]:
    out = []
    for j in ps.jobs_for():
        if j["condition"] not in CONDITIONS:
            continue
        request = {**j["request"], "model": MODEL, "tools": [t for t in j["request"]["tools"] if not str(t.get("type", "")).startswith("computer")]}
        out.append({**j, "condition": CONDITIONS[j["condition"]], "request": request})
    return out


def run(dry_run: bool) -> None:
    assert MODEL in PRICES
    path = ps.OUT_DIR / "samples.jsonl"
    done = {(r["call_id"], r["condition"], r["sample"]) for r in map(json.loads, path.open())}
    todo = [j for j in jobs() if (j["call_id"], j["condition"], j["sample"]) not in done]
    print(len(todo), "samples")
    estimate_cost(todo)
    if not dry_run and todo:
        asyncio.run(run_jobs(todo, path, concurrency=8))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run"])
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args().dry_run)


if __name__ == "__main__":
    main()
