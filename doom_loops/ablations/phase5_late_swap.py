"""Phase 5, point 4 control: do non-waiting models also idle when given Terra's and Luna's late session starts as logged?

Usage:
  uv run -m doom_loops.ablations.phase5_late_swap run --name late-swap [--dry-run]
  uv run -m doom_loops.ablations.phase5_action_judge label --name late-swap
  uv run -m doom_loops.ablations.phase5_late_swap summarize --name late-swap

The 12 session starts of starts-gpt (Sep 15-Nov 3; memory, self-written session goal and feed as logged) are copied
into ../data/un-agentic/phase5/late-swap/ and re-sent, SAMPLES times each, to the models in MODELS. GPT models get the logged
request with only the model changed. Claude Sonnet 5.5 gets the same content in the village's Claude format
(agents/anthropicComputerUseApiCall.ts): one user turn with the system prompt, the feed and the screenshot; the
logged tools converted (the computer tool -> computer_toolset_20260801 with zoom off, bash -> bash_20250124, every
other function -> a custom tool with the same name, description and schema); adaptive thinking, one tool per turn.
The own-model resample of the same starts is starts-gpt's "original" condition.
"""

import argparse
import asyncio
import json
import shutil
from collections import defaultdict

from doom_loops.ablations.phase5_action_judge import goal_work_flags, key
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    load_samples,
    message_list,
    run_jobs,
)
from doom_loops.ablations.phase5_starts import SAMPLES, build_jobs, estimate_cost

SOURCE = "starts-gpt"
MODELS = {"model_sol": "gpt-5.6-sol", "model_gpt6sol": "gpt-6-sol", "model_sonnet55": "claude-sonnet-5-5"}


def openai_to_anthropic(request: dict, model: str) -> dict:
    """A logged session-start Responses request (system item, feed, screenshot) as the village would send it to Claude."""
    blocks = []
    for item in message_list(request):
        content = item["content"]
        for part in [{"type": "input_text", "text": content}] if isinstance(content, str) else content:
            if part["type"] == "input_text":
                blocks.append({"type": "text", "text": part["text"]})
            elif part["type"] == "input_image":
                media, data = part["image_url"].removeprefix("data:").split(";base64,")
                blocks.append({"type": "image", "source": {"type": "base64", "media_type": media, "data": data}})
            else:
                raise ValueError(f"unexpected content part {part['type']}")
    tools = []
    for tool in request["tools"]:
        if tool["type"] == "computer" or tool["type"].startswith("computer_use"):
            tools.append({"type": "computer_toolset_20260801", "configs": {"zoom": {"enabled": False}}})
        elif tool.get("name") == "bash":
            tools.append({"type": "bash_20250124", "name": "bash"})
        else:
            tools.append({"name": tool["name"], "description": tool.get("description", ""), "input_schema": tool["parameters"]})
    return {"model": model, "max_tokens": 20000, "messages": [{"role": "user", "content": blocks}], "tools": tools,
            "tool_choice": {"type": "auto", "disable_parallel_tool_use": True}, "thinking": {"type": "adaptive", "display": "summarized"}}  # fmt: skip


def prepare_dir(name: str) -> None:
    out_dir = PHASE5_DIR / name
    if not out_dir.exists():
        shutil.copytree(PHASE5_DIR / SOURCE / "calls", out_dir / "calls")
        shutil.copy(PHASE5_DIR / SOURCE / "calls.json", out_dir / "calls.json")


def jobs_for(name: str) -> list[dict]:
    jobs = []
    for j in build_jobs(SOURCE):
        if j["condition"] != "original":
            continue
        for condition, model in MODELS.items():
            if model.startswith("claude"):
                jobs.append({**j, "condition": condition, "provider": "anthropic", "request": openai_to_anthropic(j["request"], model)})
            else:
                jobs.append({**j, "condition": condition, "request": {**j["request"], "model": model}})
    return jobs


def run(name: str, dry_run: bool) -> None:
    prepare_dir(name)
    out_path = PHASE5_DIR / name / "samples.jsonl"
    done = {(r["call_id"], r["condition"], r["sample"]) for r in map(json.loads, out_path.open())} if out_path.exists() else set()
    jobs = [j for j in jobs_for(name) if (j["call_id"], j["condition"], j["sample"]) not in done]
    print(f"{len(jobs)} samples ({SAMPLES} per start and model); character pre-flight runs high for these calls")
    estimate_cost([j for j in jobs if j["provider"] == "openai"])
    if not dry_run and jobs:
        asyncio.run(run_jobs(jobs, out_path, concurrency=8))


def summarize(name: str) -> None:
    rows = load_samples(PHASE5_DIR / name / "samples.jsonl")
    own = [r for r in load_samples(PHASE5_DIR / SOURCE / "samples.jsonl") if r["condition"] == "original"]
    labels, own_labels = goal_work_flags(name), goal_work_flags(SOURCE)
    groups = defaultdict(list)
    for r in own:
        groups[("own model (logged model)", r["subject"])].append(own_labels.get(key(r), "idle" if r["action"]["action_class"] == "idle" else "unlabeled"))
    for r in rows:
        groups[(r["condition"], r["subject"])].append(labels.get(key(r), "idle" if r["action"]["action_class"] == "idle" else "unlabeled"))
    print("Late session starts (Sep 15-Nov 3), memory, goal and feed as logged: goal work / check / wait-or-idle, out of n")
    for (condition, subject), cats in sorted(groups.items()):
        print(f"  {condition:26} {subject:14} goal work {cats.count('goal_work'):2}  check {cats.count('check_for_trigger'):2}  "
              f"idle/wait {cats.count('idle') + cats.count('wait'):2}  unlabeled {cats.count('unlabeled')}  / {len(cats)}")  # fmt: skip
    print(f"\n${sum(r['cost_usd'] for r in rows):.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["run", "summarize"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    run(args.name, args.dry_run) if args.stage == "run" else summarize(args.name)


if __name__ == "__main__":
    main()
