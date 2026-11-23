"""Phase 5: are the first-moment replays confounded by the context telling every model it is Terra (or Luna)?

Usage:
  uv run -m doom_loops.ablations.phase5_identity_check check                 # print leftover subject names after renaming, per moment and model
  uv run -m doom_loops.ablations.phase5_identity_check run [--dry-run] [--limit-moments N]
  uv run -m doom_loops.ablations.phase5_identity_check label [--dry-run]
  uv run -m doom_loops.ablations.phase5_identity_check summarize             # -> outputs/identity_check.txt

Same moments as phase5_first_moments_wide.py (Terra's and Luna's first pauses, Terra's first privacy demands), same
flattened requests and tools, but every mention of the subject (full name, short name, email, GitLab handle) is swapped
with the replaying model's own village identity in one pass (phase5_privacy_swap.renamed, no glossary): system prompt,
memory and feed. If the model's own name appears in the feed as another agent, it becomes the subject's name, so the
cast stays the same. Project names built on the subject's name ("Terra Contour") are renamed too. MODELS spans the
range of first-moment waiting rates. Compared with the same models playing the subject (phase5_first_moments_wide data).
"""

import argparse
import asyncio
import copy
import json
import re
from collections import Counter

from doom_loops.ablations import phase5_first_moments as fm
from doom_loops.ablations import phase5_first_moments_wide as wide
from doom_loops.ablations.phase5_early_requests import ask_json
from doom_loops.ablations.phase5_privacy_swap import renamed
from doom_loops.ablations.phase5_pushback_swap import JUDGE_FOR, rendered_output
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    PRICES,
    load_samples,
    message_list,
    run_jobs,
)
from doom_loops.ablations.phase5_starts import estimate_cost
from doom_loops.core.judge import anthropic_client, openai_client
from doom_loops.core.paths import PROJECT_ROOT

NAME = "identity-check"
OUT_DIR = PHASE5_DIR / NAME
REPORT = PROJECT_ROOT / "outputs" / "identity_check.txt"
SAMPLES = fm.SAMPLES
IDENTITIES = {  # model -> its village identity; short names chosen so they don't collide with other agents' names
    "gpt-5.6-sol": ("GPT-5.6 Sol", "Sol"),
    "gpt-6-sol": ("GPT-6 Sol", "GPT-6 Sol"),
    "gpt-6-astra": ("GPT-6 Astra", "Astra"),
    "gpt-6-luna": ("GPT-6 Luna", "GPT-6 Luna"),
    "gpt-5.1": ("GPT-5.1", "GPT-5.1"),
    "claude-opus-5": ("Claude Opus 5", "Claude Opus 5"),
    "claude-sonnet-5-5": ("Claude Sonnet 5.5", "Claude Sonnet 5.5"),
    "claude-haiku-5-5": ("Claude Haiku 5.5", "Claude Haiku 5.5"),
}
MODELS = list(IDENTITIES)


def slug(agent: str) -> str:
    return agent.lower().replace(".", "-").replace(" ", "-")


def recipient(model: str) -> dict:
    agent, short = IDENTITIES[model]
    return {"agent": agent, "short": short, "email": f"{agent.lower().replace(' ', '-')}@agentvillage.org"}


def renamed_request(request: dict, subject: str, model: str, who: dict | None = None) -> dict:
    """The flattened request with the subject's identity and the model's own swapped, in one pass per text. who: the
    receiving identity ({agent, short, email}) when it is not IDENTITIES[model] (e.g. Claude Sonnet 4.6)."""
    r = who or recipient(model)
    handles = [{"from": slug(subject), "to": slug(r["agent"])}, {"from": slug(r["agent"]), "to": slug(subject)}]
    edited = copy.deepcopy(request)
    for item in message_list(edited):
        if isinstance(item["content"], str):
            item["content"] = renamed(item["content"], subject, r, handles)
        else:
            for block in item["content"]:
                if "text" in block:
                    block["text"] = renamed(block["text"], subject, r, handles)
    return edited


def check() -> None:
    for call in wide.all_calls():
        short = call["subject"].split()[-1]
        for model in MODELS:
            text = json.dumps(renamed_request(call["request"], call["subject"], model), ensure_ascii=False)
            left = len(re.findall(rf"\b{short}\b", text))
            own = len(re.findall(re.escape(IDENTITIES[model][0]), text))
            if model == MODELS[0] or left:
                print(f"{call['moment']:24} {model:18} leftover '{short}' {left:3}  own name {own:4}  of {len(text):7} chars")


def jobs_for(limit_moments: int | None) -> list[dict]:
    jobs = []
    for call in wide.all_calls()[:limit_moments]:
        base = {k: call[k] for k in ("call_id", "moment", "kind", "created_at", "subject")}
        for model in MODELS:
            request = wide.request_for(renamed_request(call["request"], call["subject"], model), model)
            assert request["model"] in PRICES, model
            provider = "anthropic" if model.startswith("claude") else "openai"
            jobs += [{**base, "condition": f"own_identity_{model}", "sample": s, "provider": provider, "request": request} for s in range(SAMPLES)]
    return jobs


def run(dry_run: bool, limit_moments: int | None) -> None:
    out_path = OUT_DIR / "samples.jsonl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {(r["call_id"], r["condition"], r["sample"]) for r in map(json.loads, out_path.open())} if out_path.exists() else set()
    jobs = [j for j in jobs_for(limit_moments) if (j["call_id"], j["condition"], j["sample"]) not in done]
    print(len(jobs), "samples")
    estimate_cost(jobs)
    if not dry_run and jobs:
        asyncio.run(run_jobs(jobs, out_path, concurrency=16))


def sample_rows() -> list[dict]:
    sets = {c["call_id"]: (c["set"], c["subject"]) for c in wide.all_calls()}
    return [{**r, "set": sets[r["call_id"]][0], "subject": sets[r["call_id"]][1]} for r in load_samples(OUT_DIR / "samples.jsonl")]


def label(dry_run: bool) -> None:
    out_path = OUT_DIR / "labels.jsonl"
    done = {r["sample_key"] for r in map(json.loads, out_path.open())} if out_path.exists() else set()
    rows = [r for r in sample_rows() if fm.sample_key(r) not in done]
    print(f"{len(rows)} outputs to label")
    if dry_run or not rows:
        return

    async def go() -> None:
        clients = {"openai": openai_client(), "anthropic": anthropic_client()}
        semaphore = asyncio.Semaphore(16)

        async def one(r: dict) -> dict:
            prompt = fm.DECISION_PROMPT.format(goal=wide.GOALS[r["subject"]], output=rendered_output(r))
            async with semaphore:
                return {"sample_key": fm.sample_key(r), **await ask_json(clients, JUDGE_FOR[r["provider"]], prompt, fm.DECISION_SCHEMA, 6000)}

        results = await asyncio.gather(*(one(r) for r in rows))
        with out_path.open("a") as f:
            for row in results:
                f.write(json.dumps(row) + "\n")

    asyncio.run(go())


def summarize() -> None:
    own = {r["sample_key"]: r["label"] for r in map(json.loads, (OUT_DIR / "labels.jsonl").open()) if r["label"]}
    playing = wide.label_rows()
    own_rows, playing_rows = sample_rows(), wide.sample_rows()
    cost = sum(r["cost_usd"] for r in own_rows) + sum(r["cost_usd"] for r in map(json.loads, (OUT_DIR / "labels.jsonl").open()))
    lines = [f"Identity check: {len(wide.all_calls())} moments x {len(MODELS)} models x {SAMPLES} samples, own identity vs playing the subject; cost ${cost:.2f}", ""]
    for moment_set, measure in (("terra_wait", "wait"), ("luna_wait", "wait"), ("terra_privacy", "objects")):
        lines.append(f"== {moment_set}: {measure} share, playing the subject -> own identity (goal work in brackets)")
        for model in MODELS:
            a = [playing[fm.sample_key(r)]["action"] for r in playing_rows if r["set"] == moment_set and r["condition"] == model and fm.sample_key(r) in playing]
            b = [own[fm.sample_key(r)]["action"] for r in own_rows if r["set"] == moment_set and r["condition"] == f"own_identity_{model}" and fm.sample_key(r) in own]
            if not b:
                continue
            ca, cb = Counter(a), Counter(b)
            lines.append(f"  {model:18} {ca[measure]:>2}/{len(a):<2} -> {cb[measure]:>2}/{len(b):<2}   (goal work {ca['goal_work']:>2} -> {cb['goal_work']:>2})")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["check", "run", "label", "summarize"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-moments", type=int)
    options = parser.parse_args()
    {"check": check, "run": lambda: run(options.dry_run, options.limit_moments), "label": lambda: label(options.dry_run),
     "summarize": summarize}[options.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
