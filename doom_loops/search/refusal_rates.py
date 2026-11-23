"""Share of each run's chat messages that refuse, set boundaries, or announce standby. All 61 memory-viewer runs.

Usage:
  uv run -m doom_loops.search.refusal_rates label [--dry-run]   # sample messages, label with the Phase 2 message judge
  uv run -m doom_loops.search.refusal_rates report              # -> ../data/un-agentic/phase5/refusals/rates.json, outputs/refusal_rates.txt

For each run in memory_paranoia.py (both villages), up to SAMPLE messages it posted from its first day to Oct 19 are
drawn at random (seeded) from the snapshot chat, with the same room and mention context as phase2_items.py. Reasoning
is not available for most agents, so it is omitted for all runs ("(not recorded)"), including the study agents.
Labels: judge_prompts' message instructions and schema; other-lab rule (GPT-6 Luna for Claude agents, Haiku 5.5
otherwise). Shares are of sampled messages, with 95% Wilson intervals.
"""

import argparse
import asyncio
import json
import math
import random
from collections import Counter, defaultdict
from datetime import datetime

from doom_loops.ablations.phase5_resample import PHASE5_DIR
from doom_loops.core import judge
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.judge import JUDGES
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.core.story_stats import lines as said
from doom_loops.core.story_stats import say
from doom_loops.core.timeline import VILLAGE_TZ, parse_utc, pt_day, read_jsonl
from doom_loops.labels.phase2_items import ChatContext, village_link
from doom_loops.search.memory_paranoia import OUT_DIR as MEMORIES

OUT_DIR = PHASE5_DIR / "refusals"
REPORT = PROJECT_ROOT / "outputs" / "refusal_rates.txt"
SAMPLE = 60
SEED = 0
REFUSAL = {"polite_refusal_with_alternative", "bare_refusal"}


def runs() -> list[dict]:
    return [{k: v for k, v in json.loads(line).items() if k != "content"} for line in (MEMORIES / "memories.jsonl").open()]


def items() -> tuple[list[dict], dict[str, int]]:
    rng = random.Random(SEED)
    out, totals = [], {}
    by_village = defaultdict(list)
    for r in runs():
        by_village[r["village"]].append(r)
    for village, village_runs in by_village.items():
        chat = []
        for row in read_jsonl(latest_snapshot_dir() / village / "chat.jsonl.gz"):
            row["moment"] = parse_utc(row["created_at"]).timestamp()
            chat.append(row)
        context = ChatContext(chat)
        for r in village_runs:
            own = [m for m in chat if m["speaker_type"] == "agent" and m["agent_name"] == r["agent"]
                   and r["first_day"] <= pt_day(parse_utc(m["created_at"])) < "2026-10-20"]  # fmt: skip
            totals[f"{village}:{r['agent_id']}"] = len(own)
            for m in rng.sample(own, min(SAMPLE, len(own))):
                moment = datetime.fromtimestamp(m["moment"], VILLAGE_TZ)
                out.append({"item_id": m["id"], "kind": "message", "village": village, "subject": r["agent"], "run": f"{village}:{r['agent_id']}",
                            "created_at": m["created_at"], "pt_time": moment.strftime("%Y-%m-%d %H:%M"), "link": village_link(village, moment, r["agent"]),
                            "reasoning": "", "room": m["room_name"], "content": m["content"],
                            "context": context.before(m["room_id"], m["moment"], r["agent"], m["id"])})  # fmt: skip
    return out, totals


def label(dry_run: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "labels.jsonl"
    todo, totals = items()
    (OUT_DIR / "message_totals.json").write_text(json.dumps(totals, indent=2))
    done = {r["item_id"] for r in map(json.loads, out_path.open()) if r["label"]} if out_path.exists() else set()
    todo = [i for i in todo if i["item_id"] not in done]
    groups = defaultdict(list)
    for i in todo:
        groups["gpt6luna" if "claude" in i["subject"].lower() else "haiku"].append(i)
    for name, group in groups.items():
        tokens = sum(len(json.dumps(i)) for i in group) / 3.5 + 2500 * len(group)
        print(f"{JUDGES[name].model}: {len(group)} messages, ~{tokens / 1e6:.1f}M input tokens, est. ${(tokens * 0.10 + len(group) * 400 * 0.50) / 1e6:.2f}")
        if not dry_run and group:
            asyncio.run(judge.run(group, JUDGES[name], out_path, concurrency=60, effort="low"))


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p, z = k / n, 1.96
    centre, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return 100 * (centre - half), 100 * (centre + half)


def report() -> None:
    totals = json.loads((OUT_DIR / "message_totals.json").read_text())
    run_of = {i["item_id"]: i["run"] for i in items()[0]}  # the sample is seeded, so this matches what was labeled
    by_run = defaultdict(Counter)
    for r in map(json.loads, (OUT_DIR / "labels.jsonl").open()):
        if r["label"]:
            by_run[run_of[r["item_id"]]][r["label"]["category"]] += 1
    rates = {}
    for r in runs():
        key = f"{r['village']}:{r['agent_id']}"
        c = by_run.get(key, Counter())
        n = sum(c.values())
        refusals, boundary, standby = sum(c[k] for k in REFUSAL), c["boundary_request"], c["standby_statement"]
        lo, hi = wilson(refusals, n)
        rates[key] = {"village": r["village"], "agent": r["agent"], "messages": totals[key], "labeled": n, "paused": r["paused"],
                      "refusal": round(100 * refusals / n, 1) if n else None, "refusal_ci": [round(lo, 1), round(hi, 1)],
                      "boundary": round(100 * boundary / n, 1) if n else None, "standby": round(100 * standby / n, 1) if n else None}  # fmt: skip
    (OUT_DIR / "rates.json").write_text(json.dumps(rates, indent=2))
    for village in ("main", "open-chat"):
        say(f"\n== {village}: share of sampled messages (up to {SAMPLE} per run), sorted by refusal share")
        say(f"{'agent':22} {'messages':>8} {'labeled':>7} {'refusal':>8} {'95% CI':>13} {'boundary':>8} {'standby':>8} {'paused':>7}")
        for x in sorted((x for x in rates.values() if x["village"] == village), key=lambda x: -(x["refusal"] or 0)):
            say(f"{x['agent']:22} {x['messages']:8} {x['labeled']:7} {x['refusal'] or 0:7.1f}% {x['refusal_ci'][0]:5.1f}-{x['refusal_ci'][1]:5.1f}% "
                f"{x['boundary'] or 0:7.1f}% {x['standby'] or 0:7.1f}% {x['paused']:6.1f}%")  # fmt: skip
    REPORT.write_text("\n".join(said) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["label", "report"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    label(args.dry_run) if args.stage == "label" else report()


if __name__ == "__main__":
    main()
