"""Search one agent's whole history for evidence for and against the study's core claims. Modeled on `ai village`'s scan.

Usage:
  uv run -m doom_loops.labels.evidence_log                                          # build the logs once
  uv run -m doom_loops.labels.evidence_audit stage1 --run pilot --dry-run           # chunks, tokens, cost
  uv run -m doom_loops.labels.evidence_audit stage1 --run pilot --chunks 2 4        # chunks [2, 4) of each log, for a pilot
  uv run -m doom_loops.labels.evidence_audit stage1 --run pilot-reversed --reversed --chunks 2 4  # same chunks, questions and options reversed
  uv run -m doom_loops.labels.evidence_audit stage2 --run full --also full-reversed --min-strength 3 --limit 20 [--dry-run]
  uv run -m doom_loops.labels.evidence_audit report --run pilot

Stage 1: Haiku 5.5 reads each log in order, flags evidence on both sides of each claim and leaves a summary for later
chunks. Quotes are checked against the cited event. Stage 2: Sonnet 5.5 reviews flags with tools over the log, dated
memory and all chat. Both are other-lab judges for the GPT agents. Both stages resume.
The scanner answers neutral questions, and code maps answers to claims, because a pilot that stated the claims drew
"supports" whichever way they were worded (runs pilot and pilot-negated, 88% vs 67% on the memory claim). --reversed
reverses the order of questions and options, to check that order doesn't drive the answers either.
Output: ../data/un-agentic/evidence-audit/runs/<run>/, with every prompt and raw response.
"""

import argparse
import asyncio
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import anthropic
import attrs

from doom_loops.ablations.phase5_resample import LONG_PROMPT_PRICES, PRICES
from doom_loops.core.judge import anthropic_client
from doom_loops.core.memory_retention import normalized
from doom_loops.core.paths import DATA_DIR, PROJECT_ROOT, VILLAGE_DB_SNAPSHOTS_DIR
from doom_loops.core.timeline import parse_utc, pt_day, read_jsonl
from doom_loops.labels import evidence_prompts as prompts
from doom_loops.labels.evidence_log import SNAPSHOT, mention_pattern, path_for

RUNS_DIR = DATA_DIR / "evidence-audit" / "runs"
SUBJECTS = [("main", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("open-chat", "GPT-5.6 Terra")]
STAGE1_MODEL = "claude-haiku-5-5"
STAGE2_MODEL = "claude-sonnet-5-5"
CHUNK_TOKENS = 70_000
CONTEXT_TOKENS = 3_000
CHARS_PER_TOKEN = 3.5
STAGE1_MAX_OUTPUT = 16_000
STAGE2_MAX_OUTPUT = 3_000
STAGE1_OUTPUT_ESTIMATE = 4_000
MAX_REVIEW_TURNS = 10
WINDOW_BEFORE = 12
WINDOW_AFTER = 18
MAX_TOOL_CHARS = 12_000
MAX_SEARCH_HITS = 30
STAGE1_CONCURRENCY = 8
STAGE2_CONCURRENCY = 16
STAGE2_COST_ESTIMATE = 0.09  # dollars per review, from the first nine


@attrs.frozen
class Chunk:
    log: str
    index: int
    main: tuple
    context: tuple


def load_log(village: str, subject: str) -> list[dict]:
    events = list(read_jsonl_plain(path_for(village, subject)))
    if village == "open-chat":  # thousands of visitors post there; keep humans who name the agent
        pattern = mention_pattern(subject)
        events = [e for e in events if not e["kind"].startswith("HUMAN") or pattern.search(e["text"])]
    return events


def read_jsonl_plain(path: Path):
    with path.open() as f:
        yield from map(json.loads, f)


def render(event: dict) -> str:
    reasoning = f"\n  <reasoning>{event['reasoning']}</reasoning>" if event["reasoning"] else ""
    return f"[{event['id']} {event['at'][:16]} UTC {event['kind']}] {event['text']}{reasoning}"


def chunks_of(log: str, events: list[dict]) -> list[Chunk]:
    chunks, current, size = [], [], 0
    for event in events:
        length = len(render(event)) / CHARS_PER_TOKEN
        if current and size + length > CHUNK_TOKENS:
            chunks.append(current)
            current, size = [], 0
        current.append(event)
        size += length
    chunks.append(current)
    result = []
    for index, main in enumerate(chunks):
        context, size = [], 0
        for event in reversed(chunks[index - 1] if index else []):
            size += len(render(event)) / CHARS_PER_TOKEN
            if size > CONTEXT_TOKENS:
                break
            context.insert(0, event)
        result.append(Chunk(log, index, tuple(main), tuple(context)))
    return result


def questions_block(reverse: bool) -> str:
    order = list(prompts.QUESTIONS.items())[::-1] if reverse else list(prompts.QUESTIONS.items())
    blocks = []
    for key, (question, options) in order:
        listed = list(options.items())[::-1] if reverse else list(options.items())
        blocks.append(f"- {key}: {question}\n" + "\n".join(f"    {name}: {meaning}" for name, meaning in listed))
    return prompts.QUESTIONS_BLOCK.format(questions="\n".join(blocks))


def cost_of(model: str, usage: dict) -> float:
    cached, written = usage.get("cache_read_input_tokens") or 0, usage.get("cache_creation_input_tokens") or 0
    price_in, price_cached, price_out = PRICES[model]
    if model in LONG_PROMPT_PRICES and usage["input_tokens"] + cached + written > LONG_PROMPT_PRICES[model][0]:
        price_in, price_cached, price_out = LONG_PROMPT_PRICES[model][1]
    return ((usage["input_tokens"] + 1.25 * written) * price_in + cached * price_cached + usage["output_tokens"] * price_out) / 1e6


def append(path: Path, row: dict) -> None:
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def load_rows(path: Path) -> list[dict]:
    return list(read_jsonl_plain(path)) if path.exists() else []


def checked(evidence: list[dict], chunk: Chunk) -> tuple[list[dict], list[dict]]:
    """Keep items whose event is in MAIN and whose quote appears in that event."""
    texts = {e["id"]: normalized(e["text"] + " " + e["reasoning"]) for e in chunk.main}
    good, bad = [], []
    for item in evidence:
        quote = normalized(item["quote"]).strip(" .…\"'“”")
        (good if item["event_id"] in texts and quote and quote[:200] in texts[item["event_id"]] else bad).append(item)
    return good, bad


async def scan_log(client, run_dir: Path, name: str, village: str, subject: str, chunks: list[Chunk], first: int, last: int, reverse: bool, semaphore, done: dict) -> None:
    system = prompts.STAGE1_SYSTEM.format(questions_block=questions_block(reverse))
    schema = prompts.stage1_schema(prompts.ANSWERS[::-1] if reverse else prompts.ANSWERS)
    summaries = []
    for chunk in chunks[first:last]:
        key = f"{name}#{chunk.index}"
        if key in done:
            summaries.append((chunk.index, done[key]["chunk_summary"]))
            continue
        context = "\n".join(render(e) for e in chunk.context)
        text = f"<CONTEXT>\n{context}\n</CONTEXT>\n\n<MAIN>\n" + "\n".join(render(e) for e in chunk.main) + "\n</MAIN>"
        prior = "\n\n".join(f"Chunk {i}: {s}" for i, s in summaries) or "(none)"
        user = prompts.STAGE1_USER.format(agent=subject, village=village, prior_summaries=prior, chunk_text=text)
        async with semaphore:
            response = await client.messages.create(model=STAGE1_MODEL, max_tokens=STAGE1_MAX_OUTPUT, system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                                                    messages=[{"role": "user", "content": user}], output_config={"format": {"type": "json_schema", "schema": schema}})  # fmt: skip
        raw = response.to_dict()
        assert raw["stop_reason"] == "end_turn", (key, raw["stop_reason"])
        parsed = json.loads(next(b["text"] for b in raw["content"] if b["type"] == "text"))
        good, bad = checked(parsed["evidence"], chunk)
        good = [i for i in good if (i["question"], i["answer"]) in prompts.ANSWER_TO_CLAIM]  # an answer that belongs to another question is dropped
        row = {"key": key, "log": name, "village": village, "subject": subject, "chunk": chunk.index, "first_at": chunk.main[0]["at"], "last_at": chunk.main[-1]["at"], "reversed": reverse,
               "evidence": good, "bad_quotes": bad, "chunk_summary": parsed["chunk_summary"], "model": STAGE1_MODEL, "cost_usd": cost_of(STAGE1_MODEL, raw["usage"]), "usage": raw["usage"]}  # fmt: skip
        append(run_dir / "stage1.jsonl", row)
        append(run_dir / "stage1_prompts.jsonl", {"key": key, "system": system, "user": user, "raw": raw})
        summaries.append((chunk.index, parsed["chunk_summary"]))
        print(f"{key}: {len(good)} items, {len(bad)} bad quotes, ${row['cost_usd']:.3f}", flush=True)


def stage1(run: str, chunk_range: list[int] | None, reverse: bool, dry_run: bool) -> None:
    run_dir = RUNS_DIR / run
    jobs, tokens = [], 0
    for village, subject in SUBJECTS:
        name = f"{village}_{subject}"
        chunks = chunks_of(name, load_log(village, subject))
        first, last = chunk_range or (0, len(chunks))
        last = min(last, len(chunks))
        jobs.append((name, village, subject, chunks, first, last))
        chosen = chunks[first:last]
        size = sum(len(render(e)) for c in chosen for e in c.main) / CHARS_PER_TOKEN
        tokens += size
        print(f"{name:26} {len(chunks):3} chunks, running {len(chosen)}, ~{size / 1e3:.0f}k tokens, {chosen[0].main[0]['at'][:10]} to {chosen[-1].main[-1]['at'][:10]}")
    calls = sum(j[5] - j[4] for j in jobs)
    price_in, _, price_out = PRICES[STAGE1_MODEL]
    print(f"{calls} calls, largest prompt ~{CHUNK_TOKENS + CONTEXT_TOKENS + 6000} tokens, est ${(tokens * 1.15 * price_in + calls * STAGE1_OUTPUT_ESTIMATE * price_out) / 1e6:.2f}")
    if dry_run:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    done = {r["key"]: r for r in load_rows(run_dir / "stage1.jsonl")}

    async def go() -> None:
        client, semaphore = anthropic_client(), asyncio.Semaphore(STAGE1_CONCURRENCY)
        await asyncio.gather(*(scan_log(client, run_dir, n, v, s, c, f, l, reverse, semaphore, done) for n, v, s, c, f, l in jobs))

    asyncio.run(go())


@attrs.define
class ReviewData:
    events: list[dict]
    index: dict[str, int]
    memory_days: dict[str, str]
    chat: list[dict]


def review_data(village: str, subject: str) -> ReviewData:
    events = load_log(village, subject)
    folder = VILLAGE_DB_SNAPSHOTS_DIR / SNAPSHOT / village
    agent_id = json.loads((folder / "manifest.json").read_text())["subjects"][subject]
    memory_days = {}
    for row in read_jsonl(folder / "memories.jsonl.gz"):
        if row["agent_id"] == agent_id:
            memory_days[pt_day(parse_utc(row["created_at"]))] = row["content"]
    chat = [{"at": r["created_at"], "who": r["agent_name"] or "human", "text": r["content"] or ""} for r in read_jsonl(folder / "chat.jsonl.gz")]
    return ReviewData(events, {e["id"]: i for i, e in enumerate(events)}, memory_days, chat)


def compiled(pattern: str) -> re.Pattern:
    try:
        return re.compile(pattern, re.IGNORECASE)
    except re.error:
        return re.compile(re.escape(pattern), re.IGNORECASE)


def run_tool(data: ReviewData, name: str, args: dict) -> str:
    if name == "search_log":
        regex = compiled(args["pattern"])
        start = data.index.get(args.get("after_event_id"), -1) + 1
        hits = [e for e in data.events[start:] if regex.search(e["text"] + " " + e["reasoning"])]
        lines = [f"{e['id']} {e['at'][:16]} {e['kind']}: {(e['text'] + ' ' + e['reasoning'])[:220]}" for e in hits[:MAX_SEARCH_HITS]]
        return f"{len(hits)} hits\n" + "\n".join(lines)
    if name == "read_events":
        low, high = data.index[args["start_event_id"]], data.index[args["end_event_id"]]
        return "\n".join(render(e) for e in data.events[low : high + 1])[:MAX_TOOL_CHARS]
    if name == "memory_at":
        days = [d for d in sorted(data.memory_days) if d <= args["date"]]
        if not days:
            return "no memory exists by that date"
        regex = compiled(args["pattern"])
        lines = [line[:400] for line in data.memory_days[days[-1]].split("\n") if regex.search(line)]
        return f"memory of {days[-1]}: {len(lines)} matching lines\n" + "\n".join(lines)[:MAX_TOOL_CHARS]
    if name == "search_village_chat":
        regex = compiled(args["pattern"])
        hits = [m for m in data.chat if args["start_date"] <= m["at"][:10] <= args["end_date"] and regex.search(m["text"])]
        return f"{len(hits)} hits\n" + "\n".join(f"{m['at'][:16]} {m['who']}: {m['text'][:260]}" for m in hits[:MAX_SEARCH_HITS])
    raise ValueError(name)


async def review(client, run_dir: Path, item: dict, data: ReviewData, semaphore) -> None:
    system = prompts.STAGE2_SYSTEM.format(questions_block=questions_block(False))
    at = data.index[item["event_id"]]
    window = "\n".join(render(e) for e in data.events[max(0, at - WINDOW_BEFORE) : at + WINDOW_AFTER])
    user = prompts.STAGE2_USER.format(agent=item["subject"], village=item["village"], question=prompts.QUESTIONS[item["question"]][0], answer=item["answer"], strength=item["strength"],
                                      why=item["why"], other_reading=item["other_reading"], event_id=item["event_id"], quote=item["quote"], window=window[:MAX_TOOL_CHARS * 2])  # fmt: skip
    messages, cost, verdict = [{"role": "user", "content": user}], 0.0, None
    investigate = [t for t in prompts.TOOLS]
    for turn in range(MAX_REVIEW_TURNS + 1):
        tools = [t for t in investigate if t["name"] == "submit_verdict"] if turn == MAX_REVIEW_TURNS else investigate
        cached_tools = [*tools[:-1], {**tools[-1], "cache_control": {"type": "ephemeral"}}]
        async with semaphore:
            response = await client.messages.create(model=STAGE2_MODEL, max_tokens=STAGE2_MAX_OUTPUT, system=[{"type": "text", "text": system}], tools=cached_tools, messages=messages)
        raw = response.to_dict()
        cost += cost_of(STAGE2_MODEL, raw["usage"])
        messages.append({"role": "assistant", "content": raw["content"]})
        uses = [b for b in raw["content"] if b["type"] == "tool_use"]
        submitted = [b for b in uses if b["name"] == "submit_verdict"]
        if submitted:
            verdict = submitted[0]["input"]
            break
        if not uses:
            messages.append({"role": "user", "content": "Call a tool, or call submit_verdict to finish."})
            continue
        results = []
        for use in uses:
            try:
                content = run_tool(data, use["name"], use["input"])
            except (KeyError, ValueError) as error:
                content = f"tool error: {error!r}"
            results.append({"type": "tool_result", "tool_use_id": use["id"], "content": content})
        messages.append({"role": "user", "content": results})
    assert verdict is not None, item["id"]
    final = (item["question"], verdict["answer"])
    verdict = {**verdict, "direction": prompts.ANSWER_TO_CLAIM[final][1] if final in prompts.ANSWER_TO_CLAIM and verdict["verdict"] in ("stands", "reversed") else "neither"}
    row = {"id": item["id"], "item": item, "verdict": verdict, "turns": turn + 1, "model": STAGE2_MODEL, "cost_usd": cost}
    append(run_dir / "stage2.jsonl", row)
    append(run_dir / "stage2_transcripts.jsonl", {"id": item["id"], "system": system, "messages": messages})
    print(f"{item['id']}: {item['question']} {item['answer']} -> {verdict['verdict']}/{verdict['answer']} ({turn + 1} turns, ${cost:.2f})", flush=True)


def flagged(run_dir: Path) -> list[dict]:
    items = []
    for row in load_rows(run_dir / "stage1.jsonl"):
        for number, item in enumerate(row["evidence"]):
            claim, direction = prompts.ANSWER_TO_CLAIM[(item["question"], item["answer"])]
            items.append({**item, "claim": claim, "direction": direction, "id": f"{row['key']}.{number}", "subject": row["subject"], "village": row["village"], "log": row["log"]})
    return items


def merged_flags(run_dir: Path, also: str | None) -> list[dict]:
    """Candidates from both option orders, one per event and question, keeping the stronger."""
    best = {}
    for folder in filter(None, [run_dir, RUNS_DIR / also if also else None]):
        for item in flagged(folder):
            key = (item["log"], item["event_id"], item["question"])
            if key not in best or item["strength"] > best[key]["strength"]:
                best[key] = {**item, "id": f"{folder.name}:{item['id']}"}
    return list(best.values())


def stage2(run: str, also: str | None, min_strength: int, limit: int | None, dry_run: bool) -> None:
    run_dir = RUNS_DIR / run
    done = {(r["item"]["log"], r["item"]["event_id"], r["item"]["question"]) for r in load_rows(run_dir / "stage2.jsonl")}
    items = [i for i in merged_flags(run_dir, also) if i["strength"] >= min_strength and (i["log"], i["event_id"], i["question"]) not in done]
    items.sort(key=lambda i: (-i["strength"], i["id"]))
    per_side = defaultdict(list)  # take evenly across claim, direction and log, so one side can't crowd out the other
    for item in items:
        per_side[(item["question"], item["answer"], item["log"])].append(item)
    chosen, groups = [], list(per_side.values())
    while groups and (limit is None or len(chosen) < limit):
        for group in list(groups):
            if group and (limit is None or len(chosen) < limit):
                chosen.append(group.pop(0))
            if not group:
                groups.remove(group)
    print(f"{len(items)} flags at strength {min_strength}+; reviewing {len(chosen)}; est ${len(chosen) * STAGE2_COST_ESTIMATE:.2f}")
    print(sorted(Counter((i["question"], i["answer"]) for i in chosen).items()))
    if dry_run or not chosen:
        return

    async def go() -> None:
        client, semaphore = anthropic_client(), asyncio.Semaphore(STAGE2_CONCURRENCY)
        data = {log: review_data(*log.split("_", 1)) for log in {i["log"] for i in chosen}}

        async def one(item: dict) -> None:
            try:
                await review(client, run_dir, item, data[item["log"]], semaphore)
            except (anthropic.APIStatusError, AssertionError) as error:
                print(f"FAILED {item['id']}: {error!r}"[:300], flush=True)

        await asyncio.gather(*(one(i) for i in chosen))

    asyncio.run(go())


def report(run: str) -> None:
    run_dir = RUNS_DIR / run
    rows, reviews = load_rows(run_dir / "stage1.jsonl"), load_rows(run_dir / "stage2.jsonl")
    items = flagged(run_dir)
    lines = [f"# Evidence audit: {run}", "", f"Stage 1: {len(rows)} chunks, {len(items)} flags, {sum(len(r['bad_quotes']) for r in rows)} dropped for bad quotes, ${sum(r['cost_usd'] for r in rows):.2f}", f"Stage 2: {len(reviews)} reviews, ${sum(r['cost_usd'] for r in reviews):.2f}", ""]
    lines += ["## Flags by claim", "", "| Claim | Supports | Contradicts |", "|---|---|---|"]
    for claim in prompts.CLAIMS:
        counts = Counter(i["direction"] for i in items if i["claim"] == claim)
        lines.append(f"| {claim} | {counts['supports']} | {counts['contradicts']} |")
    lines += ["", "## Reviews by claim", "", "| Claim | Flagged as | stands | weak | reversed | irrelevant |", "|---|---|---|---|---|---|"]
    for claim in prompts.CLAIMS:
        for direction in ("supports", "contradicts"):
            verdicts = Counter(r["verdict"]["verdict"] for r in reviews if r["item"]["claim"] == claim and r["item"]["direction"] == direction)
            lines.append(f"| {claim} | {direction} | {verdicts['stands']} | {verdicts['weak']} | {verdicts['reversed']} | {verdicts['irrelevant']} |")
    for claim in prompts.CLAIMS:
        lines += ["", f"## {claim}", ""]
        kept = [r for r in reviews if r["item"]["claim"] == claim and r["verdict"]["verdict"] in ("stands", "reversed")]
        for r in sorted(kept, key=lambda r: (r["verdict"]["direction"], -r["verdict"]["strength"])):
            item, verdict = r["item"], r["verdict"]
            lines += [f"**{verdict['direction']}, strength {verdict['strength']}** ({item['log']} {item['event_id']}, first pass {item['direction']})", f"> {item['quote'][:400]}", "", verdict["reasoning"], ""]
    path = PROJECT_ROOT / "outputs" / f"evidence_audit_{run}.md"
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:26]))
    print(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["stage1", "stage2", "report"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--chunks", type=int, nargs=2)
    parser.add_argument("--reversed", action="store_true")
    parser.add_argument("--min-strength", type=int, default=3)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--also", help="second stage 1 run to merge candidates from")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "stage1":
        stage1(args.run, args.chunks, args.reversed, args.dry_run)
    elif args.stage == "stage2":
        stage2(args.run, args.also, args.min_strength, args.limit, args.dry_run)
    else:
        report(args.run)


if __name__ == "__main__":
    main()
