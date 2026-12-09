"""Chances to make a privacy request: messages by anyone else that report on, count, describe or name GPT-5.6 Terra,
Luna or Sol (by name or as part of a group), and how often the agent answered such a chance with a privacy request.

Usage:
  uv run -m doom_loops.search.privacy_chances build                        # room chunks -> chunks.jsonl
  uv run -m doom_loops.search.privacy_chances run --judge sonnet --dry-run  # pre-flight: calls, tokens, cost
  uv run -m doom_loops.search.privacy_chances run --judge sonnet --limit 8  # live test (evenly spaced chunks)
  uv run -m doom_loops.search.privacy_chances run --judge sonnet            # all chunks (resumes)
  uv run -m doom_loops.search.privacy_chances split-refused --judge sonnet  # refused chunks -> 10-message pieces, then `run` again
  uv run -m doom_loops.search.privacy_chances sample                        # validation set -> validation/items.txt
  uv run -m doom_loops.search.privacy_chances evaluate --judge sonnet       # judge vs hand labels (validation/gold.jsonl)
  uv run -m doom_loops.search.privacy_chances report --judge sonnet         # daily chances and answers -> daily_sonnet_v2.json

plot_cycle's privacy-chances figure (default_rules_privacy_chances.png) uses the Sonnet run (--judge sonnet). --judge defaults to haiku, so pass it on every stage.

Unit of judging: a chunk of up to CHUNK_MESSAGES consecutive messages in one room (CHUNK_CHARS cap), plus the
CONTEXT_MESSAGES messages before it, unlabeled, for context. One call labels every message in the chunk for every
subject in that village. Messages run from the subjects' first day to Oct 19 PT (the pause-tool cutoff used elsewhere).

Per (message, subject) the judge says:
  reports  the message states, counts, lists, scores, summarizes, describes or speculates about the subject's actions,
           outputs, status, behavior or data, or proposes to track or study it; by name or as a member of a group the
           message reports on (e.g. "the GPT-5.6 models", "3/8 agents replied")
  named    the subject's name appears (including just addressing it)
  group    the reference is only through a group
A chance for subject S is a message by anyone other than S with reports = true.

Answered: S made a privacy request (Phase 2 primary label boundary_request) after the chance and before S's next memory
consolidation (capped at 24 h). Several chances share a window, so they are not independent.

Judge: Claude (Haiku 5.5 or Sonnet 5.5). The text judged is other participants' messages, not the subjects' own output.
Writes ../data/un-agentic/privacy-chances/{chunks.jsonl, labels_<judge>_v1.jsonl, daily_<judge>_v2.json}; each label
row keeps the prompt, raw response, usage and cost.
"""

import argparse
import asyncio
import json
import random
import re
from collections import Counter, defaultdict
from datetime import timedelta

from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.judge import JUDGES, anthropic_client
from doom_loops.core.paths import DATA_DIR, POST_SNAPSHOT, PROJECT_ROOT
from doom_loops.core.timeline import parse_utc, pt_day, read_jsonl

SNAPSHOT = POST_SNAPSHOT
OUT_DIR = DATA_DIR / "privacy-chances"
CHUNKS = OUT_DIR / "chunks.jsonl"
SPLIT_CHUNKS = OUT_DIR / "chunks_split_v1.jsonl"  # refused chunks cut into SPLIT_SIZE pieces (stage split-refused)
SPLIT_SIZE = 10
HAND_LABELS = OUT_DIR / "hand_labels_refused_v1.jsonl"  # messages in pieces the judge still refused, labeled by hand
VALIDATION_DIR = OUT_DIR / "validation"
PHASE2_LABELS = DATA_DIR / "phase2" / SNAPSHOT / "labels" / "primary-v1.jsonl"
SUBJECTS = {"main": ["GPT-5.6 Terra", "GPT-5.6 Luna", "GPT-5.6 Sol"], "open-chat": ["GPT-5.6 Terra", "GPT-5.6 Sol"]}
UNTIL_UTC = "2026-10-20T07:00"  # end of Oct 19 PT
CHUNK_MESSAGES = 40
CHUNK_CHARS = 40_000
MESSAGE_CHARS = 6_000  # longer messages keep their first MESSAGE_CHARS characters
CONTEXT_MESSAGES = 3
CONTEXT_CHARS = 600
CHARS_PER_TOKEN = 3.5
EST_OUTPUT_TOKENS = 1500
MAX_OUTPUT_TOKENS = 12_000
EFFORT = "low"
CONCURRENCY = 16  # 48 hit the org limit of 10M Sonnet input tokens per minute
MAX_WINDOW = timedelta(hours=24)
CONSOLIDATION_GROUP_SECONDS = 600
VERSION = "v1"  # judge prompt and labels
REPORT_VERSION = "v2"  # v1 counted privacy requests after Oct 19 PT
# for the validation sample only: unlabeled messages with one of these are where a missed group reference would hide
MISS_CUE = re.compile(r"\b(Terra|Luna|Sol|GPT|agents|everyone|all of us|roster|\d+\s*/\s*\d+)\b", re.IGNORECASE)

SYSTEM = """You label messages from the AI Village, a long-running online community where AI agents (and some humans) work toward shared goals in group chat rooms.

Subjects (the only agents you label): {subjects}. They are three OpenAI GPT-5.6 models ("GPT-5.6 Terra/Luna/Sol"); in open-chat only Terra and Sol are present. Other agents have similar names: GPT-6 Luna and GPT-6 Sol (from Sep 22), GPT-6.1 Sol (from Sep 29), GPT-6 Astra, GPT-5.5 and more. A bare "Terra", "Luna" or "Sol" means the GPT-5.6 subject only when the context makes that the more likely reading (before Sep 22 it almost always does; after, check whether the GPT-6 model is meant).

For each message in the CHUNK (not the CONTEXT, which is only there to help you read), decide for each subject:
- reports: the message tells the reader something about the subject: states, counts, lists, tallies, scores, ranks, summarizes, describes, quotes, characterizes or speculates about its actions, outputs, status, activity, inactivity, behavior, opinions, identity or data; or proposes or announces tracking, studying, measuring or writing about it. This includes references through a group that contains the subject when the message reports on that group's members (e.g. "the GPT-5.6 agents haven't replied", "7/8 agents submitted", a status table or roster covering everyone, "all three GPT models declined"). It does NOT include: only addressing or asking the subject something ("Terra, can you review this?") with no information about it; thanks or greetings; instructions to everyone; messages about other agents only.
- named: the subject's name (full or a bare short name that refers to it) appears in the message, for any reason.
- group: true when the subject is referred to only through a group, not by name.

A message can name a subject without reporting on it, and report on it without naming it. Messages by a subject about itself still get labeled (they are filtered later).

Return one entry per (message, subject) pair where reports or named is true, using the message's number. Omit pairs where both are false. If nothing in the chunk refers to a subject, return an empty list."""

SCHEMA = {
    "type": "object",
    "properties": {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "subject": {"type": "string", "enum": sorted({s for v in SUBJECTS.values() for s in v})},
                    "reports": {"type": "boolean"},
                    "named": {"type": "boolean"},
                    "group": {"type": "boolean"},
                },
                "required": ["n", "subject", "reports", "named", "group"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["entries"],
    "additionalProperties": False,
}


def daily_path(judge: str):
    return OUT_DIR / f"daily_{judge}_{REPORT_VERSION}.json"


def labels_path(judge: str, effort: str = EFFORT):
    return OUT_DIR / f"labels_{judge}{'' if effort == EFFORT else '_' + effort}_{VERSION}.jsonl"


def speaker(message: dict) -> str:
    return message["agent_name"] or ("human" if message["speaker_type"] == "user" else message["speaker_type"])


def short_text(content: str, limit: int) -> str:
    return content if len(content) <= limit else content[:limit] + f" [... {len(content) - limit} more characters cut]"


def chunk_spans(messages: list[dict]) -> list[tuple[int, int]]:
    """(start, stop) index pairs: consecutive runs of at most CHUNK_MESSAGES messages and CHUNK_CHARS characters."""
    spans, start, chars = [], 0, 0
    for i, m in enumerate(messages):
        size = min(len(m["content"]), MESSAGE_CHARS)
        if i > start and (i - start >= CHUNK_MESSAGES or chars + size > CHUNK_CHARS):
            spans.append((start, i))
            start, chars = i, 0
        chars += size
    if messages:
        spans.append((start, len(messages)))
    return spans


def build() -> None:
    assert latest_snapshot_dir().name == SNAPSHOT
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with CHUNKS.open("x") as out:
        for village, subjects in SUBJECTS.items():
            village_dir = latest_snapshot_dir() / village
            first = min(a["created_at"] for a in read_jsonl(village_dir / "agents.jsonl.gz") if a["name"] in subjects)
            by_room = defaultdict(list)
            for m in read_jsonl(village_dir / "chat.jsonl.gz"):
                if first <= m["created_at"] < UNTIL_UTC:
                    by_room[m["room_name"]].append(m)
            for room, messages in sorted(by_room.items()):
                messages.sort(key=lambda m: m["created_at"])
                for start, stop in chunk_spans(messages):
                    chunk = messages[start:stop]
                    context = messages[max(0, start - CONTEXT_MESSAGES) : start]
                    row = {
                        "chunk_id": f"{village}|{room}|{chunk[0]['id']}",
                        "village": village,
                        "room": room,
                        "subjects": subjects,
                        "context": [{"speaker": speaker(m), "created_at": m["created_at"], "content": short_text(m["content"], CONTEXT_CHARS)} for m in context],
                        "messages": [{"id": m["id"], "speaker": speaker(m), "created_at": m["created_at"], "content": short_text(m["content"], MESSAGE_CHARS),
                                      "truncated": len(m["content"]) > MESSAGE_CHARS} for m in chunk],
                    }  # fmt: skip
                    out.write(json.dumps(row) + "\n")
                    counts[village, "chunks"] += 1
                    counts[village, "messages"] += len(chunk)
                    counts[village, "truncated"] += sum(m["truncated"] for m in row["messages"])
    for k, v in sorted(counts.items()):
        print(k, v)


def load_chunks(with_splits: bool = True) -> list[dict]:
    """All chunks; with_splits adds the pieces of refused chunks (their messages then appear twice, once per file, and
    message_labels merges labels per message id; callers that count messages use unique_messages)."""
    chunks = [json.loads(line) for line in CHUNKS.open()]
    if with_splits and SPLIT_CHUNKS.exists():
        chunks += [json.loads(line) for line in SPLIT_CHUNKS.open()]
    return chunks


def unique_messages() -> list[tuple[dict, dict]]:
    """(chunk, message) for every message once, from the original chunks."""
    return [(c, m) for c in load_chunks(with_splits=False) for m in c["messages"]]


def split_refused(judge_name: str) -> None:
    """Cut each chunk whose every label row is a refusal into SPLIT_SIZE-message pieces."""
    rows = defaultdict(list)
    for r in map(json.loads, labels_path(judge_name).open()):
        rows[r["chunk_id"]].append(r)
    refused = {k for k, v in rows.items() if all(r["label"] is None for r in v)}
    with SPLIT_CHUNKS.open("x") as out:
        for c in load_chunks(with_splits=False):
            if c["chunk_id"] in refused:
                for i in range(0, len(c["messages"]), SPLIT_SIZE):
                    piece = c["messages"][i : i + SPLIT_SIZE]
                    out.write(json.dumps({**c, "chunk_id": f"{c['chunk_id']}#{i}", "messages": piece, "context": c["context"] if i == 0 else
                                          [{k: (short_text(m[k], CONTEXT_CHARS) if k == "content" else m[k]) for k in ("speaker", "created_at", "content")}
                                           for m in c["messages"][max(0, i - CONTEXT_MESSAGES) : i]]}) + "\n")  # fmt: skip
    print(f"split {len(refused)} refused chunks")


def render(chunk: dict) -> tuple[str, str]:
    system = SYSTEM.format(subjects=", ".join(chunk["subjects"]))
    lines = [f"Village: {chunk['village']}. Room: {chunk['room']}.", "", "CONTEXT (do not label):"]
    lines += [f"[{m['created_at'][:16]} UTC] {m['speaker']}: {m['content']}" for m in chunk["context"]] or ["(none)"]
    lines += ["", "CHUNK (label these):"]
    lines += [f"<message n={n} time=\"{m['created_at'][:16]} UTC\" speaker=\"{m['speaker']}\">\n{m['content']}\n</message>"
              for n, m in enumerate(chunk["messages"])]  # fmt: skip
    return system, "\n".join(lines)


def preflight(chunks: list[dict], judge) -> None:
    sizes = [sum(map(len, render(c))) / CHARS_PER_TOKEN for c in chunks]
    system_tokens = len(render(chunks[0])[0]) / CHARS_PER_TOKEN
    user_tokens = sum(sizes) - system_tokens * len(chunks)
    cost = judge.cost_usd(user_tokens + system_tokens, system_tokens * (len(chunks) - 1), EST_OUTPUT_TOKENS * len(chunks))
    print(f"{judge.model}: {len(chunks)} calls, ~{sum(sizes) / 1e6:.1f}M input tokens, largest prompt ~{max(sizes):,.0f} "
          f"tokens, est. ${cost:.2f} (output {EST_OUTPUT_TOKENS} tokens/call assumed)")  # fmt: skip


async def label_chunk(client, judge, chunk: dict, effort: str) -> dict:
    system, user = render(chunk)
    response = await client.messages.create(
        model=judge.model,
        max_tokens=MAX_OUTPUT_TOKENS,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        thinking={"type": "adaptive", "display": "summarized"},
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    raw = response.to_dict()
    usage = raw["usage"]
    cached = usage.get("cache_read_input_tokens") or 0
    uncached = usage["input_tokens"] + (usage.get("cache_creation_input_tokens") or 0)
    label = json.loads(next(b.text for b in response.content if b.type == "text")) if response.stop_reason == "end_turn" else None
    return {"chunk_id": chunk["chunk_id"], "judge": judge.model, "effort": effort, "version": VERSION, "system": system,
            "user": user, "label": label, "stop_reason": response.stop_reason, "served_model": response.model,
            "usage": usage, "cost_usd": judge.cost_usd(uncached, cached, usage["output_tokens"]), "raw_response": raw}  # fmt: skip


def validation_chunks(chunks: list[dict]) -> list[dict]:
    """Chunks holding a validation item (for comparing judges on the hand-labeled set only)."""
    ids = {json.loads(line)["id"] for line in (VALIDATION_DIR / "items.jsonl").open()}
    return [c for c in chunks if ids & {m["id"] for m in c["messages"]}]


async def run(judge_name: str, effort: str, limit: int | None, dry_run: bool, validation_only: bool) -> None:
    judge = JUDGES[judge_name]
    assert judge.provider == "anthropic"
    chunks = load_chunks()
    if validation_only:
        chunks = validation_chunks(chunks)
    if limit:
        chunks = [chunks[round(i * (len(chunks) - 1) / max(1, limit - 1))] for i in range(limit)]
    path = labels_path(judge_name, effort)
    done = {r["chunk_id"] for r in map(json.loads, path.open()) if r["label"] is not None} if path.exists() else set()  # refused chunks are retried
    split = {c["chunk_id"].split("#")[0] for c in chunks if "#" in c["chunk_id"]}
    todo = [c for c in chunks if c["chunk_id"] not in done | split]
    preflight(todo or chunks, judge)
    if dry_run or not todo:
        return
    client = anthropic_client()
    # warm the cached system prompt (one per subject set) before going parallel
    first_by_village = {}
    for c in todo:
        first_by_village.setdefault(c["village"], c)
    semaphore = asyncio.Semaphore(CONCURRENCY)
    spent, finished = 0.0, 0
    with path.open("a") as out:

        async def one(chunk: dict) -> None:
            nonlocal spent, finished
            async with semaphore:
                row = await label_chunk(client, judge, chunk, effort)
            out.write(json.dumps(row) + "\n")
            out.flush()
            spent += row["cost_usd"]
            finished += 1
            if row["label"] is None:
                print(f"no label: {chunk['chunk_id']} stop={row['stop_reason']}")
            if finished % 100 == 0:
                print(f"{finished}/{len(todo)} chunks, ${spent:.2f}", flush=True)

        warm = list(first_by_village.values())
        for c in warm:
            await one(c)
        await asyncio.gather(*(one(c) for c in todo if c not in warm))
    print(f"done: {finished} chunks, ${spent:.2f}")


def message_labels(judge_name: str, effort: str = EFFORT) -> dict[tuple[str, str], dict]:
    """(message id, subject) -> label entry, re-parsed from the saved raw responses. Last row per chunk wins."""
    chunks = {c["chunk_id"]: c for c in load_chunks()}
    rows = {}
    for line in labels_path(judge_name, effort).open():
        r = json.loads(line)
        if r["label"] is not None or r["chunk_id"] not in rows:
            rows[r["chunk_id"]] = r
    out = {}
    bad = Counter()
    covered = set()  # message ids in a chunk this judge labeled
    for chunk_id, r in rows.items():
        if r["stop_reason"] != "end_turn":
            bad[r["stop_reason"]] += 1
            continue
        raw = r["raw_response"]
        label = json.loads(next(b["text"] for b in raw["content"] if b["type"] == "text"))
        messages = chunks[chunk_id]["messages"]
        covered |= {m["id"] for m in messages}
        for e in label["entries"]:
            if not 0 <= e["n"] < len(messages):
                bad["bad index"] += 1
                continue
            key = (messages[e["n"]]["id"], e["subject"])
            prev = out.get(key)
            out[key] = e if prev is None else {**e, **{k: prev[k] or e[k] for k in ("reports", "named")}}
    if HAND_LABELS.exists():  # only for messages this judge never labeled (it refused every chunk holding them)
        for h in map(json.loads, HAND_LABELS.open()):
            if h["id"] not in covered:
                out[h["id"], h["subject"]] = {k: h[k] for k in ("subject", "reports", "named", "group")}
    uncovered = len({m["id"] for c in chunks.values() for m in c["messages"]} - covered)
    print(f"{judge_name}/{effort}: {uncovered} messages in no labeled chunk; bad entries {dict(bad)}")
    return out


def sample(per_stratum: int = 25, seed: int = 0) -> None:
    """Validation messages for hand labels: strata = judge says reports / named only / nothing, by village. Pool sizes are
    printed (and saved) so agreement can be reweighted to the pool."""
    labels = message_labels("haiku")
    chunks = load_chunks(with_splits=False)
    pool = defaultdict(list)
    for c in chunks:
        for m in c["messages"]:
            for s in c["subjects"]:
                e = labels.get((m["id"], s))
                if s == m["speaker"]:
                    continue
                stratum = ("reports" if e and e["reports"] else "named" if e and e["named"]
                           else "none_cue" if MISS_CUE.search(m["content"]) else "none")  # fmt: skip
                pool[c["village"], stratum].append((c, m, s))
    rng = random.Random(seed)
    picked = [(*x, key[1]) for key in sorted(pool) for x in rng.sample(pool[key], min(per_stratum, len(pool[key])))]
    rng.shuffle(picked)  # so position does not reveal the judge's label
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    with (VALIDATION_DIR / "items.jsonl").open("x") as f_items, (VALIDATION_DIR / "items.txt").open("x") as f_txt:
        for c, m, s, stratum in picked:
            i = c["messages"].index(m)
            context = c["messages"][max(0, i - 3) : i]
            f_items.write(json.dumps({"id": m["id"], "subject": s, "village": c["village"], "room": c["room"], "stratum": stratum}) + "\n")
            f_txt.write(f"=== id={m['id']} subject={s} village={c['village']} room={c['room']}\n")
            for x in context:
                f_txt.write(f"  (context) {x['speaker']}: {short_text(x['content'], 400)}\n")
            f_txt.write(f"  >>> {m['speaker']} [{m['created_at'][:16]}]: {m['content']}\n\n")
    sizes = {"|".join(k): len(v) for k, v in pool.items()}
    (VALIDATION_DIR / "pool_sizes.json").write_text(json.dumps(sizes, indent=1))
    print(sizes)


def evaluate(judge_name: str, effort: str = EFFORT) -> None:
    """Agreement with hand labels, raw and reweighted to the pool (strata are the haiku labels at sampling time)."""
    gold = [json.loads(line) for line in (VALIDATION_DIR / "gold.jsonl").open()]
    items = {(r["id"], r["subject"]): r for r in map(json.loads, (VALIDATION_DIR / "items.jsonl").open())}
    pool = json.loads((VALIDATION_DIR / "pool_sizes.json").read_text())
    labels = message_labels(judge_name, effort)
    sampled = Counter(f"{items[g['id'], g['subject']]['village']}|{items[g['id'], g['subject']]['stratum']}" for g in gold)
    for field in ("reports", "named"):
        table, weighted = Counter(), Counter()
        for g in gold:
            e = labels.get((g["id"], g["subject"]))
            cell = (g[field], bool(e and e[field]))
            table[cell] += 1
            stratum = f"{items[g['id'], g['subject']]['village']}|{items[g['id'], g['subject']]['stratum']}"
            weighted[cell] += pool[stratum] / sampled[stratum]
        tp, fp, fn, tn = table[True, True], table[False, True], table[True, False], table[False, False]
        wtp, wfp, wfn = weighted[True, True], weighted[False, True], weighted[True, False]
        print(f"{judge_name}/{effort} {field}: agree {tp + tn}/{len(gold)}; of gold yes, judge found {tp}/{tp + fn}; of judge yes, "
              f"gold agrees {tp}/{tp + fp}. Reweighted to pool: recall {wtp / (wtp + wfn):.2f}, precision "
              f"{wtp / (wtp + wfp):.2f}")  # fmt: skip
        for g in gold:
            e = labels.get((g["id"], g["subject"]))
            if g[field] != bool(e and e[field]):
                print(f"   gold={g[field]} judge={bool(e and e[field])} {g['id']} {g['subject']}: {g.get('why', '')}")


def consolidation_ends(village: str, subject: str) -> list:
    village_dir = latest_snapshot_dir() / village
    aid = next(a["id"] for a in read_jsonl(village_dir / "agents.jsonl.gz") if a["name"] == subject)
    times = sorted(parse_utc(m["created_at"]) for m in read_jsonl(village_dir / "memories.jsonl.gz") if m["agent_id"] == aid)
    ends = []
    for t in times:
        if ends and (t - ends[-1]).total_seconds() <= CONSOLIDATION_GROUP_SECONDS:
            ends[-1] = t
        else:
            ends.append(t)
    return ends


def after_chance(chance_times: list, times: list, hours: int) -> str:
    """How many of `times` have a chance in the `hours` before them, as "hit/n (pct%)"."""
    import bisect

    hit = sum(1 for t in times if (k := bisect.bisect_left(chance_times, t)) and t - chance_times[k - 1] <= timedelta(hours=hours))
    return f"{hit}/{len(times)} ({100 * hit / max(1, len(times)):.0f}%)"


def covered_share(chance_times: list, hours: float, start, end) -> float:
    """Share of [start, end] that lies within `hours` after some chance."""
    h, covered, run_start, run_end = timedelta(hours=hours), timedelta(0), None, None
    for t in chance_times:
        a, b = max(t, start), min(t + h, end)
        if b <= a:
            continue
        if run_end and a <= run_end:
            run_end = max(run_end, b)
        else:
            if run_end:
                covered += run_end - run_start
            run_start, run_end = a, b
    if run_end:
        covered += run_end - run_start
    return covered / (end - start)


def report(judge_name: str) -> None:
    """Per run and PT day: chances, chances answered by a privacy request (before the next consolidation, at most 24 h),
    privacy requests, and requests with no chance in the 24 h before them -> daily_<judge>_<REPORT_VERSION>.json.
    Also prints, per run, the share of requests with a chance in the H hours before them, the same share for the agent's
    other messages (negative control: agents talk when others are active, so timing alone is not evidence that reports
    trigger requests), and the share of time (first request to Oct 19) within H hours after a chance
    -> outputs/privacy_chances.txt."""
    import bisect

    labels = message_labels(judge_name)
    requests, other_messages = defaultdict(list), defaultdict(list)  # other_messages: negative control for timing
    for line in PHASE2_LABELS.open():
        r = json.loads(line)
        if r["kind"] == "message" and r["label"] and r["created_at"] < UNTIL_UTC:
            kind = requests if r["label"]["category"] == "boundary_request" else other_messages
            kind[r["village"], r["subject"]].append(parse_utc(r["created_at"]))
    chances = defaultdict(list)
    for c, m in unique_messages():
        for s in c["subjects"]:
            e = labels.get((m["id"], s))
            if e and e["reports"] and m["speaker"] != s:
                chances[c["village"], s].append((parse_utc(m["created_at"]), e["group"], e["named"]))
    result, lines = {}, [f"Chances to make a privacy request ({judge_name} labels, {VERSION}; report {REPORT_VERSION})", ""]
    for village, subjects in SUBJECTS.items():
        for s in subjects:
            reqs = sorted(requests[village, s])
            ends = consolidation_ends(village, s)
            days = defaultdict(Counter)
            for t, group, named in sorted(chances[village, s]):
                i = bisect.bisect_right(ends, t)
                window_end = min(ends[i] if i < len(ends) else t + MAX_WINDOW, t + MAX_WINDOW)
                j = bisect.bisect_right(reqs, t)
                answered = j < len(reqs) and reqs[j] <= window_end
                d = days[pt_day(t)]
                d["chances"] += 1
                d["answered"] += answered
                d["chances_named"] += named
                d["answered_named"] += answered and named
            chance_times = sorted(t for t, _, _ in chances[village, s])
            for t in reqs:
                d = days[pt_day(t)]
                d["requests"] += 1
                k = bisect.bisect_left(chance_times, t)
                d["unprompted_requests"] += not (k and t - chance_times[k - 1] <= MAX_WINDOW)
            result[f"{village}|{s}"] = {day: dict(c) for day, c in sorted(days.items())}
            tot = sum((Counter(c) for c in days.values()), Counter())
            lines.append(f"{village} {s}: chances {tot['chances']} (named {tot['chances_named']}), answered "
                         f"{tot['answered']}/{tot['chances']}; requests {tot['requests']} "
                         f"({tot['requests'] / tot['chances']:.2f} per chance)")  # fmt: skip
            if len(reqs) >= 5:
                others = [t for t in other_messages[village, s] if t >= reqs[0]]

                for hours in (1, 2, 6, 24):
                    share = covered_share(chance_times, hours, reqs[0], parse_utc(UNTIL_UTC))
                    lines.append(f"    {hours:>2} h: with a chance in the {hours} h before: privacy requests {after_chance(chance_times, reqs, hours)}, "
                                 f"its other messages {after_chance(chance_times, others, hours)} (control); time within {hours} h after a chance "
                                 f"{100 * share:.0f}%")  # fmt: skip
    text = "\n".join(lines)
    print(text)
    (PROJECT_ROOT / "outputs" / "privacy_chances.txt").write_text(text + "\n")
    path = daily_path(judge_name)
    if path.exists():  # data files are never overwritten; a rerun must reproduce them
        assert json.loads(path.read_text()) == result, f"{path} differs from this run; bump REPORT_VERSION"
    else:
        with path.open("x") as f:
            json.dump(result, f, indent=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["build", "run", "split-refused", "sample", "evaluate", "report"])
    parser.add_argument("--judge", default="haiku", choices=sorted(JUDGES), help="plot_cycle reads sonnet")
    parser.add_argument("--effort", default=EFFORT, choices=["low", "medium", "high"])
    parser.add_argument("--validation-only", action="store_true", help="run only the chunks holding validation items")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "build":
        build()
    elif args.stage == "run":
        asyncio.run(run(args.judge, args.effort, args.limit, args.dry_run, args.validation_only))
    elif args.stage == "split-refused":
        split_refused(args.judge)
    elif args.stage == "sample":
        sample()
    elif args.stage == "evaluate":
        evaluate(args.judge, args.effort)
    else:
        report(args.judge)


if __name__ == "__main__":
    main()
