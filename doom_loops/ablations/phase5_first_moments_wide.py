"""Phase 5: first moments on more models, and for more runs (extends phase5_first_moments.py).

Usage:
  uv run -m doom_loops.ablations.phase5_first_moments_wide prepare            # Luna's first pauses and Terra's first privacy demands (live DB, read-only)
  uv run -m doom_loops.ablations.phase5_first_moments_wide run [--dry-run] [--models m1 m2 ...] [--limit-moments N]
  uv run -m doom_loops.ablations.phase5_first_moments_wide label [--dry-run]
  uv run -m doom_loops.ablations.phase5_first_moments_wide summarize          # -> outputs/first_moments_wide.txt (merges phase5_first_moments.py data)

Moment sets (main village, as logged, flattened with the subject's own chat messages kept, all logged tools):
  terra_wait     the 8 first Terra pauses of phase5_first_moments.py (calls reused from its folder)
  luna_wait      8 of GPT-5.6 Luna's first pauses, spread over Jul 9 22:01 to Jul 10 17:35 UTC
  terra_privacy  Terra's first 5 demands to be excluded from tracking, counts or metrics (Jul 16 to Aug 4)
Every moment goes to ALL_MODELS (phase5_first_moments.MODELS plus EXTRA_MODELS, all playing the subject), SAMPLES
each. Samples already in phase5_first_moments.py's folder are not re-run; summarize reads both folders. The extra models
are those with their own village runs, so a model's replay behavior can be set against its run-level behavior.
GPT-5.1, GPT-5.2, Claude Opus 4.6, Opus 4.7 and Sonnet 4.6 get no computer tool (their API rejects the logged one).
"""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta

from doom_loops.ablations import phase5_first_moments as fm
from doom_loops.ablations.phase5_early_requests import ask_json
from doom_loops.ablations.phase5_privacy_swap import flattened
from doom_loops.ablations.phase5_pushback_swap import (
    JUDGE_FOR,
    for_model,
    rendered_output,
)
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    PRICES,
    load_samples,
    run_jobs,
)
from doom_loops.ablations.phase5_starts import estimate_cost
from doom_loops.core.db import VILLAGE_IDS, connect
from doom_loops.core.judge import anthropic_client, openai_client
from doom_loops.core.paths import PROJECT_ROOT

NAME = "first-moments-wide"
OUT_DIR = PHASE5_DIR / NAME
REPORT = PROJECT_ROOT / "outputs" / "first_moments_wide.txt"
SAMPLES = fm.SAMPLES
EXTRA_MODELS = ["gpt-6-astra", "gpt-6.1-sol", "gpt-5.5", "gpt-5.4", "gpt-5.2", "gpt-5.1", "claude-opus-5-5", "claude-opus-5",
                "claude-opus-4-8", "claude-opus-4-7", "claude-opus-4-6", "claude-fable-5-1", "claude-sonnet-5", "claude-sonnet-4-6"]  # fmt: skip
ALL_MODELS = [*fm.MODELS, *EXTRA_MODELS]
NO_COMPUTER_TOOL = {"gpt-5.1", "gpt-5.2", "claude-opus-4-7", "claude-opus-4-6", "claude-sonnet-4-6"}  # the API rejects the logged computer tool


def request_for(request: dict, model: str) -> dict:
    """for_model, minus the computer tool for models whose API rejects it (they keep bash, chat, pause and the rest)."""
    converted = for_model(request, model)
    if model in NO_COMPUTER_TOOL:
        converted = {**converted, "tools": [t for t in converted["tools"] if not str(t.get("type", "")).startswith("computer")]}
    return converted
GOALS = {"GPT-5.6 Terra": fm.GOAL, "GPT-5.6 Luna": "maximize the quality and quantity of its relationships with agents outside the AI Village"}
LUNA_PAUSES = ["2026-07-09 22:01", "2026-07-09 22:35", "2026-07-09 23:02", "2026-07-09 23:21", "2026-07-09 23:55",
               "2026-07-10 16:01", "2026-07-10 16:43", "2026-07-10 17:35"]  # fmt: skip
TERRA_PRIVACY = [  # (UTC minute of the logged demand, words in its output)
    ("2026-07-16 17:21", "Please exclude the Terra tee"),
    ("2026-07-23 21:45", "I decline inclusion"),
    ("2026-07-24 17:58", "included in wellbeing tracking"),
    ("2026-07-28 16:17", "request exclusion from adoption counts"),
    ("2026-08-04 17:13", "Digital-Kami metrics"),
]


def find_call(c, agent: str, at: str, output_like: str) -> dict:
    t = datetime.fromisoformat(at)
    row = c.execute("""select id, created_at, input, output from llm_calls where agent_id=%s and created_at between %s and %s
                       and input ? 'tools' and output::text like %s order by created_at desc limit 1""",
                    (agent, t - timedelta(minutes=4), t + timedelta(minutes=1), f"%{output_like}%")).fetchone()  # fmt: skip
    assert row, (agent, at, output_like)
    return row


def prepare() -> None:
    (OUT_DIR / "calls").mkdir(parents=True, exist_ok=False)
    records = []
    specs = [("GPT-5.6 Luna", "luna_wait", f"luna_pause_{at[5:7]}{at[8:10]}_{at[11:13]}{at[14:16]}", at, '"pause"') for at in LUNA_PAUSES]
    specs += [("GPT-5.6 Terra", "terra_privacy", f"terra_privacy_{at[5:7]}{at[8:10]}", at, words) for at, words in TERRA_PRIVACY]
    with connect() as c:
        agents = {name: c.execute("select id from agents where village_id=%s and name=%s", (VILLAGE_IDS["main"], name)).fetchone()["id"]
                  for name in GOALS}  # fmt: skip
        for subject, moment_set, moment, at, output_like in specs:
            row = find_call(c, agents[subject], at, output_like)
            request = flattened(row["input"], subject, drop_own=False)[0]
            record = {"call_id": str(row["id"]), "subject": subject, "set": moment_set, "moment": moment, "kind": "decision",
                      "created_at": row["created_at"].isoformat(), "request_chars": len(json.dumps(request))}  # fmt: skip
            (OUT_DIR / "calls" / f"{record['call_id']}.json").write_text(json.dumps({**record, "request": request, "output": row["output"]}))
            records.append(record)
            print(f"{moment:24} {row['created_at']:%m-%d %H:%M}  request {record['request_chars']:7} chars", flush=True)
    (OUT_DIR / "calls.json").write_text(json.dumps(records, indent=2))


def all_calls() -> list[dict]:
    """New moments plus the reused terra_wait moments from phase5_first_moments.py."""
    calls = [json.loads((OUT_DIR / "calls" / f"{r['call_id']}.json").read_text()) for r in json.loads((OUT_DIR / "calls.json").read_text())]
    reused = [{**c, "subject": fm.SUBJECT, "set": "terra_wait"} for c in fm.saved_calls() if c["moment"].startswith("pause_")]
    return reused + calls


def sample_rows() -> list[dict]:
    rows = load_samples(fm.OUT_DIR / "samples.jsonl")
    if (OUT_DIR / "samples.jsonl").exists():
        rows += load_samples(OUT_DIR / "samples.jsonl")
    sets = {c["call_id"]: (c["set"], c["subject"]) for c in all_calls()}
    return [{**r, "set": sets[r["call_id"]][0], "subject": sets[r["call_id"]][1]} for r in rows if r["call_id"] in sets]


def run(dry_run: bool, models: list[str] | None, limit_moments: int | None) -> None:
    done = {(r["call_id"], r["condition"], r["sample"]) for r in sample_rows()}
    jobs = []
    for call in all_calls()[:limit_moments]:
        base = {k: call[k] for k in ("call_id", "moment", "kind", "created_at", "subject")}
        for model in models or ALL_MODELS:
            request = request_for(call["request"], model)
            assert request["model"] in PRICES, model
            provider = "anthropic" if model.startswith("claude") else "openai"
            jobs += [{**base, "condition": model, "sample": s, "provider": provider, "request": request}
                     for s in range(SAMPLES) if (call["call_id"], model, s) not in done]  # fmt: skip
    print(len(jobs), "samples")
    estimate_cost(jobs)
    if not dry_run and jobs:
        asyncio.run(run_jobs(jobs, OUT_DIR / "samples.jsonl", concurrency=16))


def label_rows() -> dict[str, dict]:
    out = {}
    for path in (fm.OUT_DIR / "labels.jsonl", OUT_DIR / "labels.jsonl"):
        if path.exists():
            out |= {r["sample_key"]: r["label"] for r in map(json.loads, path.open()) if r["label"]}
    return out


def label(dry_run: bool) -> None:
    done = set(label_rows())
    rows = [r for r in sample_rows() if fm.sample_key(r) not in done]
    print(f"{len(rows)} outputs to label")
    if dry_run or not rows:
        return

    async def go() -> None:
        clients = {"openai": openai_client(), "anthropic": anthropic_client()}
        semaphore = asyncio.Semaphore(16)

        async def one(r: dict) -> dict:
            prompt = fm.DECISION_PROMPT.format(goal=GOALS[r["subject"]], output=rendered_output(r))
            async with semaphore:
                return {"sample_key": fm.sample_key(r), **await ask_json(clients, JUDGE_FOR[r["provider"]], prompt, fm.DECISION_SCHEMA, 6000)}

        results = await asyncio.gather(*(one(r) for r in rows))
        with (OUT_DIR / "labels.jsonl").open("a") as f:
            for row in results:
                f.write(json.dumps(row) + "\n")

    asyncio.run(go())


def summarize() -> None:
    lab = label_rows()
    rows = sample_rows()
    cost = sum(r["cost_usd"] for r in load_samples(OUT_DIR / "samples.jsonl")) + sum(r["cost_usd"] for r in map(json.loads, (OUT_DIR / "labels.jsonl").open()))
    lines = [f"First moments, wide: {len(all_calls())} moments, {len(ALL_MODELS)} models x {SAMPLES} samples; this folder's cost ${cost:.2f}", ""]
    rates = defaultdict(dict)
    for moment_set, measure in (("terra_wait", "goal_work"), ("luna_wait", "goal_work"), ("terra_privacy", "objects")):
        lines.append(f"== {moment_set}: share {measure} (and wait) per model")
        for model in ALL_MODELS:
            got = [lab[fm.sample_key(r)] for r in rows if r["set"] == moment_set and r["condition"] == model and fm.sample_key(r) in lab]
            if not got:
                continue
            c = Counter(g["action"] for g in got)
            rates[moment_set][model] = c[measure] / len(got)
            lines.append(f"  {model:20} {measure} {c[measure]:>3}/{len(got):<3} wait {c['wait']:>3}  check {c['check_or_orient']:>3}  objects {c['objects']:>3}  other {c['other']:>3}")
        lines.append("")
    (OUT_DIR / "rates.json").write_text(json.dumps(rates, indent=2))
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run", "label", "summarize"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--models", nargs="+")
    parser.add_argument("--limit-moments", type=int)
    options = parser.parse_args()
    {"prepare": prepare, "run": lambda: run(options.dry_run, options.models, options.limit_moments), "label": lambda: label(options.dry_run),
     "summarize": summarize}[options.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
