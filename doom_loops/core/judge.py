"""Phase 2: label Phase 2 items with an LLM judge (prompts and schemas in judge_prompts.py).

Usage:
  uv run -m doom_loops.core.judge --judge haiku --run-name haiku-pilot --sample-per-group 3 --dry-run   # pre-flight only
  uv run -m doom_loops.core.judge --judge haiku --run-name haiku-full
  uv run -m doom_loops.core.judge --judge gpt6luna --run-name gpt6luna-full
  uv run -m doom_loops.core.judge --judge sonnet --run-name sonnet-validation --item-ids ../data/un-agentic/phase2/<items>/validation/sample_ids.txt
  uv run -m doom_loops.core.judge --judge haiku --run-name haiku-full --items-dir ../data/un-agentic/phase34/<snapshot>   # Phase 3-4 items

Judges (JUDGES): sonnet = Claude Sonnet 5.5, haiku = Claude Haiku 5.5 (Anthropic API); gpt6luna = GPT-6 Luna
(OpenAI Responses API). All get the same system prompt, user prompt and JSON schema (strict structured output).

Writes ../data/un-agentic/phase2/<items>/labels/<run-name>/labels.jsonl, one row per item with the system prompt hash, user prompt,
raw response, parsed label, usage and cost. Reruns skip items already labeled (resume). Each judge is pinned to one
model with no refusal fallback: a refused or incomplete item is recorded with its stop reason and no label.
"""

import argparse
import asyncio
import hashlib
import json
import random
import time
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

import anthropic
import attrs
import openai
from dotenv import dotenv_values

from doom_loops.core.paths import AGENT_VILLAGE_DIR, SETTINGS, SETTINGS_PATH
from doom_loops.labels.judge_prompts import render_item, schema_for, system_prompt
from doom_loops.labels.phase2_items import PHASE2_DIR

FALLBACK_ENV_PATH = AGENT_VILLAGE_DIR / ".env.local"  # the authors' local layout: keys in a sibling agent-village checkout
ANTHROPIC_BASE_URL = "https://api.anthropic.com"
OPENAI_BASE_URL = "https://api.openai.com/v1"


def api_key(name: str) -> str:
    """One API key from the repo's .env, or else from the authors' agent-village/.env.local. Each key is looked up on its
    own, so a step that calls only Claude needs only ANTHROPIC_API_KEY. Shell variables are ignored on purpose: a shell
    may export other keys (or an ANTHROPIC_BASE_URL) that load_dotenv() would not override."""
    if SETTINGS.get(name):
        return SETTINGS[name]
    fallback = dotenv_values(FALLBACK_ENV_PATH) if FALLBACK_ENV_PATH.exists() else {}
    assert fallback.get(name), f"{name} missing: set it in {SETTINGS_PATH} (see .env.example)"
    return fallback[name]


def anthropic_client() -> anthropic.AsyncAnthropic:
    return anthropic.AsyncAnthropic(api_key=api_key("ANTHROPIC_API_KEY"), base_url=ANTHROPIC_BASE_URL, max_retries=6)


def openai_client() -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(api_key=api_key("OPENAI_API_KEY"), base_url=OPENAI_BASE_URL, organization=None, project=None, max_retries=6)


CHARS_PER_TOKEN_ESTIMATE = 3.5
MAX_OUTPUT_TOKENS = 4000
MAX_OUTPUT_TOKENS_BY_KIND = {"memory_lines": 12000}  # 50 labeled lines plus reasoning
SAMPLE_SEED = 0


@attrs.frozen
class JudgeModel:
    provider: str  # "anthropic" or "openai"
    model: str
    input_usd_per_mtok: float
    cached_input_usd_per_mtok: float
    output_usd_per_mtok: float
    estimated_output_tokens: int  # for pre-flight only, incl. reasoning

    def cost_usd(self, uncached_input: int, cached_input: int, output: int) -> float:
        return (uncached_input * self.input_usd_per_mtok + cached_input * self.cached_input_usd_per_mtok
                + output * self.output_usd_per_mtok) / 1e6


JUDGES = {
    "sonnet": JudgeModel("anthropic", "claude-sonnet-5-5", 2.00, 0.20, 10.00, 150),
    "haiku": JudgeModel("anthropic", "claude-haiku-5-5", 0.10, 0.01, 0.50, 300),
    "gpt6luna": JudgeModel("openai", "gpt-6-luna", 0.10, 0.01, 0.50, 400),
}


def latest_items_dir() -> Path:
    return max(p for p in PHASE2_DIR.iterdir() if (p / "manifest.json").exists())


def load_items(items_dir: Path) -> list[dict]:
    items = []
    manifest = json.loads((items_dir / "manifest.json").read_text())
    for name in manifest.get("item_files", ["messages.jsonl", "decisions.jsonl"]):
        with (items_dir / name).open() as f:
            items.extend(json.loads(line) for line in f)
    return items


def stratified_sample(items: list[dict], per_group: int) -> list[dict]:
    groups = defaultdict(list)
    for item in items:
        groups[(item["village"], item["subject"], item["kind"])].append(item)
    rng = random.Random(SAMPLE_SEED)
    sample = []
    for key in sorted(groups):
        sample.extend(rng.sample(groups[key], min(per_group, len(groups[key]))))
    return sample


def preflight(items: list[dict], judge: JudgeModel) -> None:
    prompt_tokens = [(len(render_item(i)) + len(system_prompt(i["kind"]))) / CHARS_PER_TOKEN_ESTIMATE for i in items]
    est_output = len(items) * judge.estimated_output_tokens
    est_cost = (sum(prompt_tokens) * judge.input_usd_per_mtok + est_output * judge.output_usd_per_mtok) / 1e6
    by_kind = defaultdict(int)
    for item in items:
        by_kind[item["kind"]] += 1
    print(f"judge: {judge.model}  calls: {len(items)}  by kind: {dict(by_kind)}")
    print(f"input tokens (est., incl. system, no cache discount): total {sum(prompt_tokens) / 1e6:.2f}M, "
          f"mean {sum(prompt_tokens) / len(items):.0f}, max {max(prompt_tokens):.0f}")  # fmt: skip
    print(f"output tokens (assumed {judge.estimated_output_tokens}/call incl. reasoning): {est_output / 1e6:.2f}M")
    print(f"estimated cost: ${est_cost:.2f}")


def base_row(item: dict, judge: JudgeModel, effort: str, system: str, user_prompt: str) -> dict:
    return {
        "item_id": item["item_id"],
        "village": item["village"],
        "subject": item["subject"],
        "kind": item["kind"],
        "created_at": item["created_at"],
        "link": item["link"],
        "judge_model": judge.model,
        "effort": effort,
        "system_prompt_sha256": hashlib.sha256(system.encode()).hexdigest(),
        "user_prompt": user_prompt,
        "labeled_at": datetime.now(UTC).isoformat(),
    }


async def label_anthropic(client: anthropic.AsyncAnthropic, judge: JudgeModel, item: dict, effort: str) -> dict:
    system, user_prompt = system_prompt(item["kind"]), render_item(item)
    response = await client.messages.create(
        model=judge.model,
        max_tokens=MAX_OUTPUT_TOKENS_BY_KIND.get(item["kind"], MAX_OUTPUT_TOKENS),
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user_prompt}],
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema_for(item["kind"])}},
    )
    raw = response.to_dict()
    usage = raw["usage"]
    cached = usage.get("cache_read_input_tokens") or 0
    uncached = usage["input_tokens"] + (usage.get("cache_creation_input_tokens") or 0)
    label = None
    if response.stop_reason == "end_turn":
        label = json.loads(next(b.text for b in response.content if b.type == "text"))
    return {
        **base_row(item, judge, effort, system, user_prompt),
        "label": label,
        "stop_reason": response.stop_reason,
        "served_model": response.model,
        "request_id": response._request_id,
        "usage": usage,
        "cost_usd": judge.cost_usd(uncached, cached, usage["output_tokens"]),
        "raw_response": raw,
    }


async def label_openai(client: openai.AsyncOpenAI, judge: JudgeModel, item: dict, effort: str) -> dict:
    system, user_prompt = system_prompt(item["kind"]), render_item(item)
    response = await client.responses.create(
        model=judge.model,
        instructions=system,
        input=user_prompt,
        max_output_tokens=MAX_OUTPUT_TOKENS_BY_KIND.get(item["kind"], MAX_OUTPUT_TOKENS),
        reasoning={"effort": effort, "summary": "auto"},
        text={"format": {"type": "json_schema", "name": f"{item['kind']}_label", "schema": schema_for(item["kind"]), "strict": True}},
        store=False,
    )
    raw = response.to_dict()
    usage = raw["usage"]
    cached = usage["input_tokens_details"]["cached_tokens"]
    refused = any(c.get("type") == "refusal" for o in raw["output"] if o["type"] == "message" for c in o["content"])
    label = json.loads(response.output_text) if response.status == "completed" and not refused else None
    return {
        **base_row(item, judge, effort, system, user_prompt),
        "label": label,
        "stop_reason": "refusal" if refused else response.status,
        "served_model": response.model,
        "request_id": response._request_id,
        "usage": usage,
        "cost_usd": judge.cost_usd(usage["input_tokens"] - cached, cached, usage["output_tokens"]),
        "raw_response": raw,
    }


async def run(items: list[dict], judge: JudgeModel, out_path: Path, concurrency: int, effort: str) -> None:
    if judge.provider == "anthropic":
        client = anthropic_client()
        label_fn, status_error = label_anthropic, anthropic.APIStatusError
    else:
        client = openai_client()
        label_fn, status_error = label_openai, openai.APIStatusError
    semaphore = asyncio.Semaphore(concurrency)
    total_cost, done, failures, unlabeled = 0.0, 0, 0, 0
    started = time.time()

    async def worker(item: dict, out) -> None:
        nonlocal total_cost, done, failures, unlabeled
        async with semaphore:
            try:
                row = await label_fn(client, judge, item, effort)
            except status_error as error:
                failures += 1
                print(f"FAILED {item['item_id']}: {error.status_code} {error.message}", flush=True)
                if error.status_code in (400, 401, 403, 404):
                    raise
                return
        out.write(json.dumps(row) + "\n")
        out.flush()
        total_cost += row["cost_usd"]
        done += 1
        if row["label"] is None:
            unlabeled += 1
            print(f"no label ({row['stop_reason']}) for {item['item_id']}", flush=True)
        if done % 250 == 0:
            print(f"  {done}/{len(items)} labeled, ${total_cost:.2f}, {time.time() - started:.0f}s", flush=True)

    with out_path.open("a") as out:
        await asyncio.gather(*(worker(item, out) for item in items))
    print(f"done: {done} rows ({unlabeled} without label), {failures} failed, ${total_cost:.2f}, "
          f"{time.time() - started:.0f}s -> {out_path}")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", required=True, choices=sorted(JUDGES))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--sample-per-group", type=int, help="stratified sample per (village, subject, kind)")
    parser.add_argument("--item-ids", type=Path, help="file with one item_id per line")
    parser.add_argument("--kinds", nargs="+", help="only these kinds (message, pause, standby_session, ...)")
    parser.add_argument("--items-dir", type=Path, help="items to label (default: newest Phase 2 items)")
    parser.add_argument("--effort", default="low", choices=["low", "medium", "high"])
    parser.add_argument("--concurrency", type=int, default=64)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    judge = JUDGES[args.judge]

    items_dir = args.items_dir or latest_items_dir()
    items = load_items(items_dir)
    if args.kinds:
        items = [i for i in items if i["kind"] in args.kinds]
    if args.item_ids:
        wanted = set(args.item_ids.read_text().split())
        items = [i for i in items if i["item_id"] in wanted]
        assert len(items) == len(wanted), f"{len(wanted) - len(items)} item ids not found in {items_dir}"
    if args.sample_per_group:
        items = stratified_sample(items, args.sample_per_group)

    out_dir = items_dir / "labels" / args.run_name
    out_path = out_dir / "labels.jsonl"
    already = set()
    if out_path.exists():
        with out_path.open() as f:
            rows = [json.loads(line) for line in f]
        assert all(r["judge_model"] == judge.model for r in rows), f"{out_path} was written by a different judge"
        already = {r["item_id"] for r in rows}
    todo = [i for i in items if i["item_id"] not in already]
    print(f"items dir: {items_dir}  run: {args.run_name}  selected {len(items)}, already labeled {len(items) - len(todo)}")
    if not todo:
        print("nothing to do")
        return
    preflight(todo, judge)
    if args.dry_run:
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    run_config = {"judge": args.judge, "model": judge.model, "effort": args.effort, "concurrency": args.concurrency,
                  "items_dir": str(items_dir), "args": {k: str(v) for k, v in vars(args).items()},
                  "started_at": datetime.now(UTC).isoformat()}  # fmt: skip
    with (out_dir / "runs.jsonl").open("a") as f:
        f.write(json.dumps(run_config) + "\n")
    asyncio.run(run(todo, judge, out_path, args.concurrency, args.effort))


if __name__ == "__main__":
    main()
