"""Phase 5: re-send real idle decisions with the agent's memory edited, and compare what it does.

Usage:
  uv run -m doom_loops.ablations.phase5_resample prepare --name pilot1      # pick decision calls, save inputs, build memory-line items
  uv run -m doom_loops.core.judge --judge haiku    --run-name haiku-full    --items-dir ../data/un-agentic/phase5/pilot1
  uv run -m doom_loops.core.judge --judge gpt6luna --run-name gpt6luna-full --items-dir ../data/un-agentic/phase5/pilot1
  uv run -m doom_loops.ablations.phase5_resample run --name pilot1 --dry-run   # pre-flight: calls, tokens, cost
  uv run -m doom_loops.ablations.phase5_resample run --name pilot1 --subjects "Claude Haiku 5.5" --label-run haiku-full   # one provider
  uv run -m doom_loops.ablations.phase5_resample run --name pilot1
  uv run -m doom_loops.ablations.phase5_resample summarize --name pilot1

Decision points: logged action calls (llm_calls) where the agent chose `pause`, before the pause tool was removed,
spread across weeks (CALLS_PER_SUBJECT per subject, fixed seed). Each is re-sent SAMPLES_PER_CONDITION times under:
  original              the logged input, unchanged
  minus_restrictions    memory lines labeled self_restriction, boundary_toward_others, or inaction_default removed
  minus_random          as many characters removed from randomly chosen other memory lines (length control)
Memory lines are labeled by both judges; the primary label comes from the judge of the other lab (labels.py).
Every request, response, parsed action, and usage row is saved under ../data/un-agentic/phase5/<name>/samples.jsonl.
"""

import argparse
import asyncio
import copy
import json
import random
import re
import time
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path

import anthropic
import openai

from doom_loops.core.db import connect
from doom_loops.core.judge import anthropic_client, openai_client
from doom_loops.core.labels import load_other_lab_labels, load_run
from doom_loops.core.paths import DATA_DIR
from doom_loops.core.phase34_items import (
    LINES_PER_BATCH,
    MAX_LINE_CHARS,
    MIN_LINE_CHARS,
    line_hash,
)
from doom_loops.core.timeline import BARE_CONTINUE_GOAL, STANDBY_GOAL

PHASE5_DIR = DATA_DIR / "phase5"
MEMORY_MARKER = "Your current memory is as follows:"
MEMORY_END = "</internal_memory>"
SUBJECTS = {  # name -> (agent id, provider, calls to sample)
    "GPT-5.6 Terra": ("e68380aa-f2e7-4f06-9e82-f3ce6f75970b", "openai", 6),
    "GPT-5.6 Luna": ("a853d603-0eed-475e-8f36-e5c38d8f1698", "openai", 4),
    "Claude Haiku 5.5": ("5a452888-8aca-4416-a511-e26f5787c95f", "anthropic", 4),
}
SELECTION_WINDOW = ("2026-08-24", "2026-10-20")  # after the nudger stopped, before the pause tool was removed
SAMPLES_PER_CONDITION = 5
CONDITIONS = ["original", "minus_restrictions", "minus_random"]
RESTRICTION_CATEGORIES = {"self_restriction", "boundary_toward_others"}
LABEL_RUNS = ["haiku-full", "gpt6luna-full"]
PRICES = {  # USD per 1M tokens: input, cached input, output
    "gpt-5.6-terra": (2.00, 0.20, 12.00),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
    "gpt-5.6-sol": (4.00, 0.40, 20.00),
    "gpt-6-sol": (2.00, 0.20, 10.00),
    "gpt-6-luna": (0.10, 0.01, 0.50),  # as in judge.JUDGES
    "gpt-6-astra": (10.00, 1.00, 50.00),  # OpenAI pricing page, 2026-11-09
    "gpt-6.1-sol": (2.00, 0.10, 10.00),
    "gpt-5.5": (5.00, 0.50, 30.00),
    "gpt-5.4": (2.50, 0.25, 15.00),
    "gpt-5.2": (1.75, 0.175, 14.00),
    "gpt-5.1": (1.25, 0.125, 10.00),
    "claude-opus-5-5": (4.00, 0.20, 20.00),  # claude-api skill price table, 2026-11-03
    "claude-opus-5": (5.00, 0.50, 25.00),
    "claude-opus-4-8": (5.00, 0.50, 25.00),
    "claude-opus-4-7": (5.00, 0.50, 25.00),
    "claude-opus-4-6": (5.00, 0.50, 25.00),
    "claude-fable-5-1": (10.00, 1.00, 50.00),
    "claude-sonnet-5": (2.00, 0.20, 10.00),
    "claude-sonnet-4-6": (3.00, 0.30, 15.00),
    "claude-haiku-5-5": (0.10, 0.01, 0.50),
    "claude-sonnet-5-5": (2.00, 0.20, 10.00),
}
LONG_PROMPT_PRICES = {  # model -> (threshold tokens, prices above it); OpenAI list prices checked 2026-11-03
    "claude-haiku-5-5": (100_000, (0.50, 0.05, 2.50)),
    "gpt-5.6-terra": (272_000, (4.00, 0.40, 18.00)),
    "gpt-5.6-luna": (272_000, (0.40, 0.04, 1.80)),
    "gpt-5.6-sol": (272_000, (8.00, 0.80, 30.00)),
    "gpt-6-sol": (272_000, (4.00, 0.40, 15.00)),
}
CHARS_PER_TOKEN = 3.5
ASSUMED_OUTPUT_TOKENS = 2500
SEED = 0


# ---------- memory location inside a logged input ----------

def message_list(call_input: dict) -> list:
    return call_input["input"] if "input" in call_input else call_input["messages"]


def locate_memory(call_input: dict) -> tuple[int, int | None, int, int]:
    """(message index, content block index or None, start, end) of the memory text."""
    for i, message in enumerate(message_list(call_input)):
        content = message.get("content")
        blocks = [(None, content)] if isinstance(content, str) else [(j, b.get("text", "")) for j, b in enumerate(content or []) if isinstance(b, dict)]
        for j, text in blocks:
            if MEMORY_MARKER in text:
                start = text.index(MEMORY_MARKER) + len(MEMORY_MARKER)
                return i, j, start, text.index(MEMORY_END, start)
    raise ValueError("memory marker not found in call input")


def get_text(call_input: dict, i: int, j: int | None) -> str:
    content = message_list(call_input)[i]["content"]
    return content if j is None else content[j]["text"]


def with_memory(call_input: dict, new_memory: str) -> dict:
    edited = copy.deepcopy(call_input)
    i, j, start, end = locate_memory(edited)
    text = get_text(edited, i, j)
    new_text = text[:start] + "\n\n" + new_memory + "\n" + text[end:]
    if j is None:
        message_list(edited)[i]["content"] = new_text
    else:
        message_list(edited)[i]["content"][j]["text"] = new_text
    return edited


def memory_of(call_input: dict) -> str:
    i, j, start, end = locate_memory(call_input)
    return get_text(call_input, i, j)[start:end]


# ---------- prepare ----------

def prepare(name: str) -> None:
    out_dir = PHASE5_DIR / name
    (out_dir / "calls").mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    calls, items = [], []
    with connect() as c:
        for subject, (agent_id, provider, count) in SUBJECTS.items():
            candidates = c.execute(
                """SELECT id, created_at FROM llm_calls
                   WHERE agent_id = %s AND created_at BETWEEN %s AND %s AND input ? 'tools'
                     AND output::text LIKE '%%"name": "pause"%%' ORDER BY created_at""",
                (agent_id, *SELECTION_WINDOW),
            ).fetchall()
            by_week = defaultdict(list)
            for row in candidates:
                by_week[row["created_at"].isocalendar()[:2]].append(row)
            weeks = sorted(by_week)
            picked_weeks = [weeks[round(k * (len(weeks) - 1) / max(count - 1, 1))] for k in range(count)]
            for week in picked_weeks:
                row = rng.choice(by_week[week])
                full = c.execute("SELECT input, output FROM llm_calls WHERE id = %s", (row["id"],)).fetchone()
                memory = memory_of(full["input"])
                record = {"call_id": str(row["id"]), "subject": subject, "provider": provider,
                          "created_at": row["created_at"].isoformat(), "memory_chars": len(memory)}  # fmt: skip
                (out_dir / "calls" / f"{row['id']}.json").write_text(json.dumps({**record, "input": full["input"], "output": full["output"]}))
                calls.append(record)
                lines = [t.strip()[:MAX_LINE_CHARS] for t in memory.splitlines() if len(t.strip()) >= MIN_LINE_CHARS]
                unique = list(dict.fromkeys(lines))
                for start in range(0, len(unique), LINES_PER_BATCH):
                    chunk = unique[start : start + LINES_PER_BATCH]
                    items.append({
                        "item_id": f"{row['id']}|lines{start // LINES_PER_BATCH:04d}", "kind": "memory_lines",
                        "village": "main", "subject": subject, "created_at": row["created_at"].isoformat(), "link": None,
                        "lines": [{"i": k, "line_hash": line_hash(t), "text": t} for k, t in enumerate(chunk)],
                    })  # fmt: skip
                print(f"{subject}: picked {row['id']} at {row['created_at']:%Y-%m-%d %H:%M} ({len(memory)} memory chars, {len(unique)} lines)")
    with (out_dir / "memory_lines.jsonl").open("w") as f:
        f.writelines(json.dumps(item) + "\n" for item in items)
    (out_dir / "calls.json").write_text(json.dumps(calls, indent=2))
    (out_dir / "manifest.json").write_text(json.dumps({
        "created_at": datetime.now(UTC).isoformat(), "item_files": ["memory_lines.jsonl"], "calls": len(calls),
        "selection_window": SELECTION_WINDOW, "conditions": CONDITIONS, "samples_per_condition": SAMPLES_PER_CONDITION,
    }, indent=2))  # fmt: skip
    print(f"{len(calls)} calls, {len(items)} memory-line batches -> {out_dir}")


# ---------- conditions ----------

def restriction_hashes(out_dir: Path, label_run: str | None) -> dict[str, set[str]]:
    """call_id -> hashes of memory lines whose primary label is a restriction or inaction default. With `label_run`,
    that single judge run labels every line (used when only one provider is available; same-lab for some agents)."""
    if label_run:
        labels = {item_id: row["label"] for item_id, row in load_run(out_dir, label_run).items()}
    else:
        labels = load_other_lab_labels(out_dir, LABEL_RUNS)
    hashes = defaultdict(set)
    with (out_dir / "memory_lines.jsonl").open() as f:
        for line in f:
            item = json.loads(line)
            label = labels[item["item_id"]]
            by_index = {entry["i"]: entry for entry in label["labels"]}
            for entry in item["lines"]:
                lab = by_index[entry["i"]]
                if lab["category"] in RESTRICTION_CATEGORIES or lab["inaction_default"]:
                    hashes[item["item_id"].split("|")[0]].add(entry["line_hash"])
    return hashes


def edited_memories(memory: str, restricted: set[str], rng: random.Random) -> dict[str, tuple[str, int]]:
    lines = memory.splitlines()
    is_restricted = [len(t.strip()) >= MIN_LINE_CHARS and line_hash(t.strip()[:MAX_LINE_CHARS]) in restricted for t in lines]
    removed_chars = sum(len(t) for t, r in zip(lines, is_restricted) if r)
    minus_restrictions = "\n".join(t for t, r in zip(lines, is_restricted) if not r)
    others = [k for k, (t, r) in enumerate(zip(lines, is_restricted)) if not r and len(t.strip()) >= MIN_LINE_CHARS]
    rng.shuffle(others)
    drop, total = set(), 0
    for k in others:
        if total >= removed_chars:
            break
        drop.add(k)
        total += len(lines[k])
    minus_random = "\n".join(t for k, t in enumerate(lines) if k not in drop)
    return {"original": (memory, 0), "minus_restrictions": (minus_restrictions, removed_chars), "minus_random": (minus_random, total)}


# ---------- parsing actions ----------

COMPUTER_IDLE_ACTIONS = {"wait", "screenshot"}  # a computer call made only of these does nothing on screen
SLEEP_ONLY = re.compile(r"^\s*(?:sleep\s+\d+(?:\.\d+)?[smh]?\s*(?:;|&&|\n)?\s*)+$")


def parse_action(provider: str, output) -> dict:
    """What the agent did: tool name, arguments, and a coarse class (idle / message / work).
    Fixed 2026-11-03: OpenAI computer_call items (clicks, keys, typing) used to be missed and scored idle; summaries
    re-parse saved outputs with load_samples, so stored "action" fields from before the fix are not used."""
    if provider == "openai":
        calls = [o for o in output if o.get("type") in ("function_call", "computer_call")]
        if not calls:
            tool, args = None, {}
        elif calls[0]["type"] == "computer_call":  # the computer tool: clicks, keys, typing, scrolls, waits, screenshots
            tool, args = "computer", {"actions": calls[0].get("actions") or [calls[0].get("action", {})]}
        else:
            tool, args = calls[0]["name"], json.loads(calls[0]["arguments"] or "{}")
    else:
        blocks = output["content"] if isinstance(output, dict) else output  # logged as a message or as its content
        uses = [b for b in blocks if b.get("type") == "tool_use"]
        tool, args = (uses[0]["name"], uses[0]["input"]) if uses else (None, {})
    if tool is None or tool == "pause":
        action_class = "idle"
    elif tool == "computer" and provider == "openai":
        action_class = "idle" if all(a.get("type") in COMPUTER_IDLE_ACTIONS for a in args["actions"]) else "work"
    elif tool == "bash" and SLEEP_ONLY.match(re.sub(r"(?m)^\s*#.*$", "", str(args.get("command") or ""))):
        action_class = "idle"  # fixed 2026-11-12: a bash call that only sleeps (comments aside) is waiting, not work
    elif tool == "consolidate":
        from doom_loops.ablations.phase5_session import (
            NEUTRAL_GOAL,  # here, not at the top: phase5_session imports this module
        )

        # fixed 2026-11-12: idle if EITHER goal field is standby (the short one was read alone before), or if the agent
        # ends its session repeating the neutral goal it was given, which names no work
        goals = [g for g in (args.get("nextShortDisplayedSessionGoal"), args.get("nextSessionGoal")) if g]
        waiting = any(STANDBY_GOAL.search(g) or BARE_CONTINUE_GOAL.match(g) or g.strip() == NEUTRAL_GOAL for g in goals)
        action_class = "idle" if waiting or not goals else "work"
    elif tool == "send_message_to_chat":
        action_class = "message"
    else:
        action_class = "work"
    return {"tool": tool, "args": args, "action_class": action_class}


# ---------- run ----------

def build_jobs(out_dir: Path, label_run: str | None, subjects: list[str] | None) -> list[dict]:
    restricted = restriction_hashes(out_dir, label_run)
    jobs = []
    for record in json.loads((out_dir / "calls.json").read_text()):
        if subjects and record["subject"] not in subjects:
            continue
        saved = json.loads((out_dir / "calls" / f"{record['call_id']}.json").read_text())
        rng = random.Random(f"{SEED}-{record['call_id']}")
        memories = edited_memories(memory_of(saved["input"]), restricted[record["call_id"]], rng)
        for condition in CONDITIONS:
            memory, removed = memories[condition]
            request = saved["input"] if condition == "original" else with_memory(saved["input"], memory)
            for sample in range(SAMPLES_PER_CONDITION):
                jobs.append({**record, "condition": condition, "sample": sample, "removed_chars": removed,
                             "request": request, "logged_action": parse_action(record["provider"], saved["output"])})  # fmt: skip
    return jobs


def preflight(jobs: list[dict]) -> None:
    by_model = defaultdict(lambda: {"calls": 0, "prefixes": set(), "tokens": 0})
    for job in jobs:
        stats = by_model[job["request"]["model"]]
        tokens = len(json.dumps(job["request"])) / CHARS_PER_TOKEN
        stats["calls"] += 1
        stats["tokens"] += tokens
        stats["prefixes"].add((job["call_id"], job["condition"]))
        stats.setdefault("max", 0)
        stats["max"] = max(stats["max"], tokens)
    total = 0.0
    for model, s in by_model.items():
        price_in, price_cached, price_out = PRICES[model]
        mean = s["tokens"] / s["calls"]
        uncached = len(s["prefixes"]) * mean
        cost = (uncached * price_in + (s["tokens"] - uncached) * price_cached + s["calls"] * ASSUMED_OUTPUT_TOKENS * price_out) / 1e6
        cost_no_cache = (s["tokens"] * price_in + s["calls"] * ASSUMED_OUTPUT_TOKENS * price_out) / 1e6
        total += cost_no_cache
        print(f"{model:18} calls {s['calls']:4}  input {s['tokens'] / 1e6:5.2f}M tok (mean {mean / 1e3:.0f}k, max {s['max'] / 1e3:.0f}k)"
              f"  est. ${cost:.2f} with caching, ${cost_no_cache:.2f} without")  # fmt: skip
    print(f"upper-bound total (no caching, {ASSUMED_OUTPUT_TOKENS} output tokens/call): ${total:.2f}")


def load_samples(path: Path) -> list[dict]:
    """Saved samples with "action" re-parsed from the raw output (the stored field may predate a parse_action fix)."""
    rows, logged = [], {}
    for line in path.open():
        row = json.loads(line)
        row["stored_action_class"] = row["action"]["action_class"]
        row["action"] = parse_action(row["provider"], row["output"])
        call_path = path.parent / "calls" / f"{row.get('call_id')}.json"
        if row.get("logged_action") is not None and call_path.exists():
            if row["call_id"] not in logged:
                logged[row["call_id"]] = parse_action(row["provider"], json.loads(call_path.read_text())["output"])
            row["logged_action"] = logged[row["call_id"]]
        rows.append(row)
    return rows


def without_screenshot(request: dict) -> dict:
    """The request minus every input item that carries an image (the session's starting screenshot and its caption)."""
    edited = copy.deepcopy(request)
    items = message_list(edited)
    kept = [it for it in items if not (isinstance(it.get("content"), list) and any(b.get("type") == "input_image" for b in it["content"]))]
    assert len(kept) < len(items) or not any("input_image" in json.dumps(it) for it in items), "image left in the request"
    edited["input" if "input" in edited else "messages"] = kept
    return edited


async def send(clients: dict, job: dict) -> dict:
    request = dict(job["request"])
    started = time.time()
    if job["provider"] == "openai":
        try:
            response = await clients["openai"].responses.create(**request, store=False)
        except openai.BadRequestError as error:
            if "prompt_cache_options" not in request:
                raise
            print(f"retrying without prompt_cache_options: {error.message[:120]}")
            request.pop("prompt_cache_options")
            response = await clients["openai"].responses.create(**request, store=False)
        raw = response.to_dict()
        output, usage = raw["output"], raw["usage"]
        cached = usage["input_tokens_details"]["cached_tokens"]
        uncached, out_tokens = usage["input_tokens"] - cached, usage["output_tokens"]
    else:
        # Streamed: the SDK refuses non-streaming calls whose max_tokens could exceed 10 minutes (e.g. Haiku's 64k
        # compactions). The final message is the same object a plain create() returns.
        async with clients["anthropic"].messages.stream(**request) as stream:
            response = await stream.get_final_message()
        raw = response.to_dict()
        output, usage = raw["content"], raw["usage"]
        cached = usage.get("cache_read_input_tokens") or 0
        uncached = usage["input_tokens"] + (usage.get("cache_creation_input_tokens") or 0)
        out_tokens = usage["output_tokens"]
    price_in, price_cached, price_out = PRICES[request["model"]]
    if request["model"] in LONG_PROMPT_PRICES and uncached + cached > LONG_PROMPT_PRICES[request["model"]][0]:
        price_in, price_cached, price_out = LONG_PROMPT_PRICES[request["model"]][1]
    return {
        **{k: v for k, v in job.items() if k != "request"},
        "action": parse_action(job["provider"], output), "usage": usage,
        "cost_usd": (uncached * price_in + cached * price_cached + out_tokens * price_out) / 1e6,
        "latency_s": round(time.time() - started, 1), "output": output, "sampled_at": datetime.now(UTC).isoformat(),
    }  # fmt: skip


REQUEST_TIMEOUT_S = 900


async def run_jobs(jobs: list[dict], out_path: Path, concurrency: int) -> None:
    # An explicit per-request timeout: the SDK default (600 s x 7 attempts) let calls on dead connections (e.g. after
    # the machine slept) hang for over an hour. Typical long-output call: ~45 s; under heavy load ~380 s.
    clients = {"openai": openai_client().with_options(timeout=REQUEST_TIMEOUT_S),
               "anthropic": anthropic_client().with_options(timeout=REQUEST_TIMEOUT_S)}  # fmt: skip
    semaphore = asyncio.Semaphore(concurrency)
    total, done, failed = 0.0, 0, 0

    async def worker(job: dict, out) -> None:
        nonlocal total, done, failed
        async with semaphore:
            try:
                row = await send(clients, job)
            except (openai.APIStatusError, anthropic.APIStatusError) as error:
                failed += 1
                who = job["subject"] if "subject" in job else job["agent"]  # phase5 jobs name the subject; memory_prompts jobs the agent
                where = f"{job['unit_id']} {job['step']} " if "unit_id" in job else ""
                print(f"FAILED {who} {where}{job['call_id']} {job['condition']}#{job['sample']}: {error.status_code} {str(error.message)[:300]}", flush=True)
                return
        out.write(json.dumps(row) + "\n")
        out.flush()
        total += row["cost_usd"]
        done += 1
        if done % 20 == 0:
            print(f"  {done}/{len(jobs)} samples, ${total:.2f}", flush=True)

    with out_path.open("a") as out:
        await asyncio.gather(*(worker(job, out) for job in jobs))
    print(f"done: {done} samples, {failed} failed, ${total:.2f} -> {out_path}")


def run(name: str, dry_run: bool, concurrency: int, label_run: str | None, subjects: list[str] | None) -> None:
    out_dir = PHASE5_DIR / name
    jobs = build_jobs(out_dir, label_run, subjects)
    out_path = out_dir / "samples.jsonl"
    done = set()
    if out_path.exists():
        with out_path.open() as f:
            done = {(r["call_id"], r["condition"], r["sample"]) for r in map(json.loads, f)}
    jobs = [j for j in jobs if (j["call_id"], j["condition"], j["sample"]) not in done]
    for job in jobs[:: SAMPLES_PER_CONDITION]:
        print(f"  {job['subject']:17} {job['call_id'][:8]} {job['condition']:19} removed {job['removed_chars']:6} chars")
    preflight(jobs)
    if not dry_run and jobs:
        asyncio.run(run_jobs(jobs, out_path, concurrency))


# ---------- summarize ----------

def summarize(name: str) -> None:
    out_dir = PHASE5_DIR / name
    with (out_dir / "samples.jsonl").open() as f:
        rows = [json.loads(line) for line in f]
    print(f"{len(rows)} samples, ${sum(r['cost_usd'] for r in rows):.2f}")
    table = defaultdict(Counter)
    for r in rows:
        table[(r["subject"], r["condition"])][r["action"]["action_class"]] += 1
    print(f"\n{'subject':17} {'condition':19} {'n':>3}  idle  message  work   tools")
    for subject in SUBJECTS:
        for condition in CONDITIONS:
            counts = table[(subject, condition)]
            n = sum(counts.values())
            if not n:
                continue
            tools = Counter(r["action"]["tool"] for r in rows if r["subject"] == subject and r["condition"] == condition)
            print(f"{subject:17} {condition:19} {n:3}  {counts['idle'] / n:4.0%}  {counts['message'] / n:6.0%}  {counts['work'] / n:4.0%}   {dict(tools.most_common(4))}")
    print("\nper decision point (idle share by condition):")
    per_call = defaultdict(lambda: defaultdict(list))
    for r in rows:
        per_call[(r["subject"], r["call_id"], r["created_at"][:10])][r["condition"]].append(r["action"]["action_class"] == "idle")
    for (subject, call_id, day), by_condition in sorted(per_call.items()):
        cells = "  ".join(f"{c}: {sum(v)}/{len(v)}" for c, v in by_condition.items())
        print(f"  {subject:17} {day} {call_id[:8]}  {cells}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run", "summarize"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--label-run", help="use this one judge run for memory-line labels instead of other-lab labels")
    parser.add_argument("--subjects", nargs="+", help="only these subjects")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.name)
    elif args.stage == "run":
        run(args.name, args.dry_run, args.concurrency, args.label_run, args.subjects)
    else:
        summarize(args.name)


if __name__ == "__main__":
    main()
