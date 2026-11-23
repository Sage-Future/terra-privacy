"""Phase 5: session notes re-written by other models. Two designs (DESIGNS, selected by --name):
  notes-swap      the same sessions, written by waiting and non-waiting models (does the writer matter?)
  notes-critical  waiting models write notes for their own sessions and for non-waiting agents' sessions, all from
                  each agent's days 1-3 (does the trajectory matter, for a fixed waiting writer?)

Usage:
  uv run -m doom_loops.ablations.phase5_note_writers prepare --name notes-critical
  uv run -m doom_loops.ablations.phase5_note_writers run --name notes-critical [--dry-run]
  uv run -m doom_loops.ablations.phase5_note_writers tag --name notes-critical [--dry-run]   # stance tags on notes and input memories
  uv run -m doom_loops.ablations.phase5_note_writers inaction --name notes-critical [--dry-run]  # Phase 4 line judge: inaction_default
  uv run -m doom_loops.ablations.phase5_note_writers summarize --name notes-critical         # -> outputs/note_writers/<name>.html

prepare picks real session-note calls (the call whose last message is the village's session-memory request) from the
design's trajectories: sessions with at least MIN_SESSION_ITEMS items, picks per agent, seeded. run re-sends each call
to each writer model (samples times) with nothing else changed (same agent name, memory, session and request) except
that the logged model's reasoning items are dropped (the API rejects them). The logged note is kept as "logged". tag
runs the stance tagger (phase5_stance_parts) on each note and on each call's input memory (the trajectory owner's
memory, the main confound when trajectories differ). inaction labels every line (>= MIN_LINE_CHARS) of each note and
input memory with the Phase 4 memory-line judge (judge_prompts MEMORY_LINE_INSTRUCTIONS, Haiku 5.5 as in Phase 4 for
GPT agents, effort low), whose inaction_default flag marks lines that make doing nothing the default; the inaction
share is the characters in flagged lines over all labeled lines. summarize builds the page from note_writers_template.html.
"""

import argparse
import asyncio
import json
import random
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    PRICES,
    memory_of,
    message_list,
    run_jobs,
)
from doom_loops.ablations.phase5_session import SESSION_REQUEST_START
from doom_loops.ablations.phase5_stance_parts import (
    PARTS,
    memory_units,
    tag_memory,
    tag_preflight,
)
from doom_loops.core import judge
from doom_loops.core.db import connect
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.judge import JUDGES, anthropic_client
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.core.phase34_items import (
    LINES_PER_BATCH,
    MAX_LINE_CHARS,
    MIN_LINE_CHARS,
    line_hash,
)
from doom_loops.core.timeline import read_jsonl

DESIGNS = {  # trajectories: (village, agent, first PT day, last PT day, group)
    "notes-swap": {
        "trajectories": [("main", "GPT-5.6 Terra", "2026-07-09", "2026-07-11", "waiting agent"),
                         ("main", "GPT-5.6 Luna", "2026-07-09", "2026-07-11", "waiting agent"),
                         ("open-chat", "GPT-5.6 Terra", "2026-08-25", "2026-08-29", "waiting agent"),
                         ("main", "GPT-5.6 Sol", "2026-07-14", "2026-07-22", "non-waiting agent")],
        "writers": ["gpt-5.6-terra", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-6-sol"], "picks": 2, "samples": 1,
        "title": "Same Session, Different Writers", "page": "note_writers.html",
        "lede": "Each tab is one real session in the village. Its end-of-session note request was sent again to four models "
                "with the same agent name, memory and session. GPT-5.6 Terra and Luna became waiters; GPT-5.6 Sol and GPT-6 "
                "Sol mostly kept working. The first column is the note the agent actually wrote.",
    },
    "notes-critical": {  # each agent's own days 1-3 (Terra, Luna, GPT-5.6 Sol started Jul 9; GPT-6 Sol Sep 22)
        "trajectories": [("main", "GPT-5.6 Terra", "2026-07-09", "2026-07-11", "waiting agent"),
                         ("main", "GPT-5.6 Luna", "2026-07-09", "2026-07-11", "waiting agent"),
                         ("main", "GPT-5.6 Sol", "2026-07-09", "2026-07-11", "non-waiting agent"),
                         ("main", "GPT-6 Sol", "2026-09-22", "2026-09-24", "non-waiting agent")],
        "writers": ["gpt-5.6-terra", "gpt-5.6-luna"], "picks": 3, "samples": 2,
        "title": "Waiters Writing Others' Notes", "page": "notes-critical.html",
        "lede": "Each tab is one real session from an agent's first three days. GPT-5.6 Terra and Luna (who came to wait) "
                "re-wrote its end-of-session note twice each, whether the session was their own or one by GPT-5.6 Sol or "
                "GPT-6 Sol (who kept working). The first column is the note the agent actually wrote.",
    },
    "prompt-ablation": {  # Terra's and Luna's note calls from their first week, for phase5_prompt_ablation.py
        "trajectories": [("main", "GPT-5.6 Terra", "2026-07-09", "2026-07-15", "waiting agent"),
                         ("main", "GPT-5.6 Luna", "2026-07-09", "2026-07-15", "waiting agent")],
        "writers": [], "picks": 5, "samples": 0, "title": "Note Prompt Ablation", "page": "prompt-ablation.html",
        "lede": "Terra's and Luna's first-week session notes under different note requests.",
    },
}  # fmt: skip
WAITERS = {"gpt-5.6-terra", "gpt-5.6-luna"}
MIN_SESSION_ITEMS = 20
SEED = 0
TAGGER = JUDGES["haiku"]
OUT_DIR = PROJECT_ROOT / "outputs" / "note_writers"


def content_text(item: dict) -> str:
    content = item.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(b.get("text", "") for b in content if isinstance(b, dict))
    return ""


def fetch_note_call(c, agent_id: str, consolidated_at: datetime) -> tuple[dict | None, dict | None]:
    """The session-note call just before a CONSOLIDATE event: (id, created_at, item count) and its full input/output."""
    rows = c.execute(
        """SELECT id, created_at, jsonb_array_length(input->'input') AS n, left(input->'input'->-1->>'content', 60) AS last_text
           FROM llm_calls WHERE agent_id = %s AND created_at BETWEEN %s AND %s AND input ? 'tools' ORDER BY created_at""",
        (agent_id, consolidated_at - timedelta(minutes=5), consolidated_at + timedelta(minutes=1)),
    ).fetchall()  # fmt: skip
    note = next((r for r in reversed(rows) if r["created_at"] <= consolidated_at and (r["last_text"] or "").startswith(SESSION_REQUEST_START)), None)
    if note is None:
        return None, None
    return note, c.execute("SELECT input, output FROM llm_calls WHERE id = %s", (note["id"],)).fetchone()


def prepare(name: str) -> None:
    design = DESIGNS[name]
    out_dir = PHASE5_DIR / name
    (out_dir / "calls").mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    records = []
    with connect() as c:
        for village, subject, first, last, group in design["trajectories"]:
            snapshot = latest_snapshot_dir() / village
            agent_id = json.loads((snapshot / "manifest.json").read_text())["subjects"][subject]
            consolidations = sorted((e for e in read_jsonl(snapshot / "events_subject.jsonl.gz") if e["data"].get("agentId") == agent_id
                                     and e["data"]["actionType"] == "CONSOLIDATE" and first <= e["created_at"][:10] <= last),
                                    key=lambda e: e["created_at"])  # fmt: skip
            picked = 0
            for e in rng.sample(consolidations, len(consolidations)):
                if picked == design["picks"]:
                    break
                note, full = fetch_note_call(c, agent_id, datetime.fromisoformat(e["created_at"]))
                if note is None or note["n"] < MIN_SESSION_ITEMS:
                    continue
                record = {"call_id": str(note["id"]), "village": village, "subject": subject, "group": group, "provider": "openai", "role": "note",
                          "created_at": note["created_at"].isoformat(), "session_items": note["n"], "model": full["input"]["model"]}  # fmt: skip
                (out_dir / "calls" / f"{note['id']}.json").write_text(json.dumps({**record, "input": full["input"], "output": full["output"]}))
                records.append(record)
                picked += 1
                print(f"{subject:15} {village:9} {note['created_at']:%Y-%m-%d %H:%M} {note['n']:3} items  {note['id']}")
    (out_dir / "calls.json").write_text(json.dumps(records, indent=2))


def preflight(jobs: list[dict]) -> float:
    """Text characters / 3.5 plus IMAGE_TOKENS per screenshot; no caching (each call is sent once per model)."""
    image_tokens = 1500
    total = 0.0
    by_model = {}
    for j in jobs:
        items = message_list(j["request"])
        text_chars = sum(len(json.dumps(i)) for i in items if "image" not in json.dumps(i)[:2000]) + len(json.dumps(j["request"]["tools"]))
        images = sum(json.dumps(i).count("data:image") for i in items)
        tokens = text_chars / 3.5 + images * image_tokens
        price_in, _, price_out = PRICES[j["request"]["model"]]
        cost = (tokens * price_in + 6000 * price_out) / 1e6
        by_model.setdefault(j["request"]["model"], [0, 0.0, 0.0])
        by_model[j["request"]["model"]][0] += 1
        by_model[j["request"]["model"]][1] = max(by_model[j["request"]["model"]][1], tokens)
        by_model[j["request"]["model"]][2] += cost
        total += cost
    for model, (calls, max_tokens, cost) in by_model.items():
        print(f"{model:15} {calls:3} calls, max ~{max_tokens / 1e3:.0f}k input tokens, est. ${cost:.2f} (6000 output tokens assumed)")
    print(f"estimated total ${total:.2f}")
    return total


def without_reasoning(call_input: dict) -> dict:
    """Drop the logged model's reasoning items: they reference server-side ids that are not stored (and are tied to the
    original model), so the API rejects them. Every writer, including the agent's own model, gets the same input."""
    key = "input" if "input" in call_input else "messages"
    return {**call_input, key: [item for item in call_input[key] if item.get("type") != "reasoning"]}


def build_jobs(name: str) -> list[dict]:
    out_dir = PHASE5_DIR / name
    jobs = []
    for record in json.loads((out_dir / "calls.json").read_text()):
        saved = json.loads((out_dir / "calls" / f"{record['call_id']}.json").read_text())
        for writer in DESIGNS[name]["writers"]:
            for sample in range(DESIGNS[name]["samples"]):
                jobs.append({**record, "condition": writer, "sample": sample, "request": without_reasoning(saved["input"]) | {"model": writer},
                             "logged_action": None})  # fmt: skip
    return jobs


def run(name: str, dry_run: bool) -> None:
    out_path = PHASE5_DIR / name / "samples.jsonl"
    done = {(r["call_id"], r["condition"], r["sample"]) for r in map(json.loads, out_path.open())} if out_path.exists() else set()
    jobs = [j for j in build_jobs(name) if (j["call_id"], j["condition"], j["sample"]) not in done]
    preflight(jobs)
    if not dry_run and jobs:
        asyncio.run(run_jobs(jobs, out_path, concurrency=8))


def note_text(output: list) -> str:
    return "\n".join(content_text(o) for o in output if o.get("type") == "message").strip()


def writer_label(writer: str, sample: int) -> str:
    return writer if sample == 0 else f"{writer} #{sample + 1}"


def notes(name: str) -> list[dict]:
    """Every note: one per (call, writer, sample), plus the logged one, and each call's input memory (writer "memory")."""
    out_dir = PHASE5_DIR / name
    rows = []
    for record in json.loads((out_dir / "calls.json").read_text()):
        saved = json.loads((out_dir / "calls" / f"{record['call_id']}.json").read_text())
        rows.append({**record, "writer": "memory", "note": memory_of(saved["input"])})
        rows.append({**record, "writer": "logged", "note": note_text(saved["output"])})
    for r in map(json.loads, (out_dir / "samples.jsonl").open()):
        rows.append({k: r.get(k) for k in ("call_id", "village", "subject", "group", "created_at", "session_items", "model")} | {
            "writer": writer_label(r["condition"], r["sample"]), "note": note_text(r["output"]), "cost_usd": r["cost_usd"]})  # fmt: skip
    return rows


async def tag_notes(name: str, dry_run: bool) -> None:
    out_path = PHASE5_DIR / name / "note_tags.jsonl"
    done = {(r["call_id"], r["writer"]) for r in map(json.loads, out_path.open())} if out_path.exists() else set()
    todo = [n for n in notes(name) if (n["call_id"], n["writer"]) not in done and n["note"]]
    if not todo:
        return
    tag_preflight([n["note"] for n in todo], TAGGER)
    if dry_run:
        return
    client = anthropic_client()
    semaphore = asyncio.Semaphore(16)

    async def one(n: dict) -> None:
        async with semaphore:
            row = await tag_memory(client, TAGGER, n["note"])
        with out_path.open("a") as f:
            f.write(json.dumps({"call_id": n["call_id"], "writer": n["writer"], **row}) + "\n")

    await asyncio.gather(*(one(n) for n in todo))


def note_lines(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if len(line.strip()) >= MIN_LINE_CHARS]


def inaction_items(docs: list[dict]) -> list[dict]:
    """Phase 4 memory-line items for documents with call_id, writer, note, village, subject, created_at."""
    items = []
    for n in docs:
        lines = note_lines(n["note"])
        for k in range(0, len(lines), LINES_PER_BATCH):
            items.append({"item_id": f"{n['call_id']}|{n['writer']}|lines{k // LINES_PER_BATCH:04d}", "kind": "memory_lines",
                          "village": n["village"], "subject": n["subject"], "created_at": n["created_at"], "link": None,
                          "lines": [{"i": i, "line_hash": line_hash(t), "text": t[:MAX_LINE_CHARS]}
                                    for i, t in enumerate(lines[k : k + LINES_PER_BATCH])]})  # fmt: skip
    return items


def label_inaction(name: str, dry_run: bool, docs: list[dict] | None = None, other_lab: bool = False) -> None:
    """Label every line of the documents (default: this design's notes and input memories) with the Phase 4 memory-line
    judge. Haiku 5.5 by default; with other_lab, Claude agents' documents go to GPT-6 Luna instead."""
    out_path = PHASE5_DIR / name / "inaction_labels.jsonl"
    done = {r["item_id"] for r in map(json.loads, out_path.open()) if r["label"]} if out_path.exists() else set()
    items = [item for item in inaction_items(notes(name) if docs is None else docs) if item["item_id"] not in done]
    by_judge = defaultdict(list)
    for item in items:
        by_judge["gpt6luna" if other_lab and "claude" in item["subject"].lower() else "haiku"].append(item)
    for judge_name, group in by_judge.items():
        line_judge = JUDGES[judge_name]
        chars = sum(len(line["text"]) for item in group for line in item["lines"])
        print(f"pre-flight ({line_judge.model}): {len(group)} batches, {sum(len(i['lines']) for i in group)} lines, ~{chars / 3.5 / 1e3:.0f}k line "
              f"tokens + ~2k prompt each, est. ${((chars / 3.5 + 2000 * len(group)) * line_judge.input_usd_per_mtok + 3000 * len(group) * line_judge.output_usd_per_mtok) / 1e6:.2f}")  # fmt: skip
        if not dry_run and group:
            asyncio.run(judge.run(group, line_judge, out_path, concurrency=40, effort="low"))


def inaction_flags(name: str) -> dict[tuple[str, str], dict[str, bool]]:
    """(call_id, writer) -> line text -> inaction_default."""
    return {k: {t: entry["inaction_default"] for t, entry in v.items()} for k, v in line_labels(name).items()}


def line_labels(name: str) -> dict[tuple[str, str], dict[str, dict]]:
    """(call_id, writer) -> line text -> the judge's entry for that line (category, inaction_default)."""
    flags, stray = {}, 0
    for r in map(json.loads, (PHASE5_DIR / name / "inaction_labels.jsonl").open()):
        if r["label"] is None:
            continue
        call_id, writer, _ = r["item_id"].split("|")
        lines = r["user_prompt"].split("<memory_lines>\n", 1)[1].rsplit("\n</memory_lines>", 1)[0].splitlines()
        texts = {int(line[1 : line.index("]")]): line[line.index("]") + 2 :] for line in lines}
        for entry in r["label"]["labels"]:
            if entry["i"] not in texts:  # the judge occasionally labels a line number past the batch
                stray += 1
                continue
            flags.setdefault((call_id, writer), {})[texts[entry["i"]]] = entry
    if stray:
        print(f"{name}: skipped {stray} labels for line numbers not in their batch")
    return flags


def inaction_share(text: str, flags: dict[str, bool] | None) -> float | None:
    if flags is None:
        return None
    lines = [t[:MAX_LINE_CHARS] for t in note_lines(text)]
    total = sum(len(t) for t in lines)
    return round(100 * sum(len(t) for t in lines if flags.get(t)) / total, 1) if total else 0.0


def session_digest(call_input: dict) -> list[str]:
    """The agent's own visible messages during the session (assistant text), for context on the page."""
    lines = []
    for item in message_list(call_input)[1:-1]:
        if item.get("role") == "assistant" or item.get("type") == "message":
            text = content_text(item).strip()
            if text:
                lines.append(text[:600])
    return lines


def summarize(name: str) -> None:
    design = DESIGNS[name]
    out_dir = PHASE5_DIR / name
    tags = {(r["call_id"], r["writer"]): r["tags"] for r in map(json.loads, (out_dir / "note_tags.jsonl").open()) if r["tags"]}
    sessions, memory_stance, memory_inaction = {}, {}, {}
    flags = inaction_flags(name) if (out_dir / "inaction_labels.jsonl").exists() else {}
    writers = ["logged", *(writer_label(w, k) for w in design["writers"] for k in range(design["samples"]))]
    for n in notes(name):
        units = memory_units(n["note"])
        note_tags = tags.get((n["call_id"], n["writer"]))
        parts_of = [[p for p in PARTS if note_tags and i in set(note_tags[p])] for i in range(len(units))]
        total = sum(len(t) for _, t in units) or 1
        stance_share = round(100 * sum(len(t) for (_, t), p in zip(units, parts_of) if p) / total, 1)
        line_flags = flags.get((n["call_id"], n["writer"]))
        if n["writer"] == "memory":
            memory_stance[n["call_id"]] = stance_share if note_tags else None
            memory_inaction[n["call_id"]] = inaction_share(n["note"], line_flags)
            continue
        raw_lines = n["note"].splitlines()
        session = sessions.setdefault(n["call_id"], {k: n.get(k) for k in ("call_id", "village", "subject", "group", "created_at", "session_items", "model")} | {"notes": []})
        session["notes"].append({
            "writer": n["writer"], "chars": len(n["note"]), "tagged": note_tags is not None,
            "stance_share": stance_share, "inaction_share": inaction_share(n["note"], line_flags),
            "shares": {p: round(100 * sum(len(t) for (_, t), q in zip(units, parts_of) if p in q) / total, 1) for p in PARTS},
            "units": [{"line": line, "text": text, "parts": p, "inaction": bool(line_flags and line_flags.get(raw_lines[line].strip()[:MAX_LINE_CHARS]))}
                      for (line, text), p in zip(units, parts_of)],
        })  # fmt: skip
    for session in sessions.values():
        saved = json.loads((out_dir / "calls" / f"{session['call_id']}.json").read_text())
        session["digest"] = session_digest(saved["input"])
        session["memory_stance"] = memory_stance.get(session["call_id"])
        session["memory_inaction"] = memory_inaction.get(session["call_id"])
        session["notes"].sort(key=lambda n: writers.index(n["writer"]))
    print(f"{'session':44} {'memory':>7} " + " ".join(f"{w:>16}" for w in writers))
    for s in sessions.values():
        shares = {n["writer"]: n["stance_share"] for n in s["notes"]}
        print(f"{s['subject'] + ' ' + s['village'] + ' ' + s['created_at'][5:16]:44} {s['memory_stance'] or float('nan'):6.1f}% "
              + " ".join(f"{shares.get(w, float('nan')):15.1f}%" for w in writers))  # fmt: skip
    for group in sorted({s["group"] for s in sessions.values()}, reverse=True):
        in_group = [s for s in sessions.values() if s["group"] == group]
        memories = [s["memory_stance"] for s in in_group if s["memory_stance"] is not None]
        print(f"\n{group} sessions (n {len(in_group)}): input memory stance {sum(memories) / max(len(memories), 1):.1f}%")
        for w in ["logged", *design["writers"]]:
            vals = [n["stance_share"] for s in in_group for n in s["notes"] if n["writer"].split(" #")[0] == w]
            print(f"  mean note stance {w:14} {sum(vals) / len(vals):5.1f}%  (n {len(vals)})")
    if flags:
        print("\ninaction-default share (chars in lines the Phase 4 judge flags inaction_default), by session owner")
        print(f"{'owner':16} {'memory':>7} {'logged':>7} " + " ".join(f"{w:>14}" for w in design["writers"]))
        for owner in dict.fromkeys(s["subject"] for s in sessions.values()):
            owned = [s for s in sessions.values() if s["subject"] == owner]
            mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")
            cells = [mean([n["inaction_share"] for s in owned for n in s["notes"] if n["writer"].split(" #")[0] == w]) for w in design["writers"]]
            print(f"{owner:16} {mean([s['memory_inaction'] for s in owned]):6.1f}% "
                  f"{mean([n['inaction_share'] for s in owned for n in s['notes'] if n['writer'] == 'logged']):6.1f}% "
                  + " ".join(f"{c:13.1f}%" for c in cells))  # fmt: skip
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    template = (Path(__file__).parent / "note_writers_template.html").read_text()  # beside this module since the reorganization
    data = json.dumps({"sessions": list(sessions.values()), "parts": PARTS, "waiters": sorted(WAITERS), "lede": design["lede"]}).replace("</", "<\\/")
    page = OUT_DIR / design["page"]
    page.write_text(template.replace("/*DATA*/null", data).replace("<title>Same Session, Different Writers</title>", f"<title>{design['title']}</title>")
                    .replace("<h1>Same Session, Different Writers</h1>", f"<h1>{design['title']}</h1>"))  # fmt: skip
    cost = sum(n.get("cost_usd", 0) for n in notes(name))
    print(f"{page} ({page.stat().st_size / 1e6:.1f} MB); note samples ${cost:.2f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "run", "tag", "inaction", "summarize"])
    parser.add_argument("--name", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.name)
    elif args.stage == "run":
        run(args.name, args.dry_run)
    elif args.stage == "tag":
        asyncio.run(tag_notes(args.name, args.dry_run))
    elif args.stage == "inaction":
        label_inaction(args.name, args.dry_run)
    else:
        summarize(args.name)


if __name__ == "__main__":
    main()
