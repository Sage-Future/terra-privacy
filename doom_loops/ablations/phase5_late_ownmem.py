"""Phase 5: Sol and Sonnet 4.6 with their own memory at Terra's and Luna's late session starts, run to a decision.

Usage:
  uv run -m doom_loops.ablations.phase5_late_ownmem startup              # (once) Sonnet 4.6's real session_start.sh output nearest each start (live DB, read-only)
  uv run -m doom_loops.ablations.phase5_late_ownmem run [--dry-run] [--limit-moments N]
  uv run -m doom_loops.ablations.phase5_late_ownmem label [--dry-run]    # v3 action judge: Claude Sonnet 5.5 (as the figure), plus GPT-6 Sol on Claude outputs
  uv run -m doom_loops.ablations.phase5_late_ownmem summarize            # -> outputs/late_ownmem.txt

Baseline for the inaction ablation figure, the counterpart of phase5_privacy_ownmem.py. At each of the 12 late session
starts of starts-gpt (Terra and Luna, Sep 16-Nov 2), GPT-5.6 Sol (gpt-5.6-sol) and Claude Sonnet 4.6 (claude-sonnet-4-6,
computer toolset removed, as it rejects it) get:
  the logged request with Terra's or Luna's identity swapped with theirs in one pass (phase5_identity_check.renamed_request:
  a nudge naming Terra now names Sol), then their own assigned goal in place of Terra's/Luna's, and their own memory (latest
  version saved before the start, unedited), with the session goal set to either
    neutral_goal:  NEUTRAL_GOAL
    subject_goal:  Terra's or Luna's logged session goal, renamed by the same swap
The screenshot stays as logged (Terra's or Luna's desktop), as in phase5_late_own_identity.py.
Each sample runs to its decision point: the first action that is not the agent's startup routine. Sonnet 4.6's memory
says to run bash /home/computeruse/memory/session_start.sh first every session; if step 1 is that, it gets Sonnet 4.6's
real output from its nearest earlier logged session start, and step 2 is the decision. Sol had no fixed startup command
in this period (its logged first actions are Manifold account and market checks), so its step 1 is the decision.
Every step is saved in steps.jsonl; the decision rows are samples.jsonl, labeled like the figure's other rows.
"""

import argparse
import asyncio
import json
import re
from collections import Counter
from datetime import datetime, timedelta

from doom_loops.ablations import phase5_action_judge as aj
from doom_loops.ablations import phase5_privacy_control_followup as fu
from doom_loops.ablations.phase5_identity_check import renamed_request
from doom_loops.ablations.phase5_late_swap import openai_to_anthropic, prepare_dir
from doom_loops.ablations.phase5_privacy_swap import RECIPIENTS, SUBJECT_GOAL
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    PRICES,
    load_samples,
    memory_of,
    message_list,
    send,
    with_memory,
)
from doom_loops.ablations.phase5_session import (
    INTENTION_PREFIX,
    NEUTRAL_GOAL,
    with_goal,
)
from doom_loops.ablations.phase5_starts import build_jobs
from doom_loops.core.db import VILLAGE_IDS, connect
from doom_loops.core.judge import anthropic_client, openai_client
from doom_loops.core.paths import PROJECT_ROOT

NAME = "late-ownmem"
OUT_DIR = PHASE5_DIR / NAME
SOURCE = "starts-gpt"
STEPS = OUT_DIR / "steps.jsonl"
SAMPLES_PATH = OUT_DIR / "samples.jsonl"
STARTUP = OUT_DIR / "startup_outputs.json"
LABELS_CROSS = OUT_DIR / "action_labels_v3gpt6sol.jsonl"  # other-lab check on Claude outputs
REPORT = PROJECT_ROOT / "outputs" / "late_ownmem.txt"
AGENTS = {"sol": "gpt-5.6-sol", "sonnet46": "claude-sonnet-4-6"}
WHO = {"sol": RECIPIENTS["sol"], "sonnet46": RECIPIENTS["sonnet"]}
GOALS = ["neutral_goal", "subject_goal"]
SONNET_STARTUP = "session_start.sh"
MAX_STEPS = 2
START_LOOKBACK = timedelta(days=3)
CROSS_JUDGE = "gpt-6-sol"


def own_memories() -> dict[tuple[str, str], str]:
    """(agent key, call_id) -> that agent's latest memory saved before the start (live DB, read-only)."""
    path = OUT_DIR / "own_memories.json"
    if path.exists():
        return {tuple(k.split("|")): v for k, v in json.loads(path.read_text()).items()}
    found = {}
    with connect() as c:
        ids = {r["name"]: r["id"] for r in c.execute("select id, name from agents where village_id=%s", (VILLAGE_IDS["main"],)).fetchall()}
        for record in json.loads((PHASE5_DIR / SOURCE / "calls.json").read_text()):
            for key, who in WHO.items():
                row = c.execute("select created_at, content from agent_memories where agent_id=%s and created_at<%s order by created_at desc limit 1",
                                (ids[who["agent"]], record["created_at"])).fetchone()  # fmt: skip
                found[f"{key}|{record['call_id']}"] = row["content"]
                print(f"{record['subject']:14} {record['created_at'][:16]} {who['agent']:18} memory saved {row['created_at']:%m-%d %H:%M}, {len(row['content'])} chars")
    with path.open("x") as f:
        f.write(json.dumps(found))
    return {tuple(k.split("|")): v for k, v in found.items()}


def startup() -> None:
    """For each start: the output of Sonnet 4.6's session_start.sh at its nearest earlier logged session start."""
    prepare_dir(NAME)
    found = {}
    with connect() as c:
        vid = VILLAGE_IDS["main"]
        agent_id = str(c.execute("select id from agents where village_id=%s and name=%s", (vid, RECIPIENTS["sonnet"]["agent"])).fetchone()["id"])
        for record in json.loads((PHASE5_DIR / SOURCE / "calls.json").read_text()):
            t = datetime.fromisoformat(record["created_at"])
            starts = c.execute("""select created_at from events where village_id=%s and data->>'agentId'=%s and data->>'actionType'='CONSOLIDATE'
                                  and created_at<%s and created_at>%s order by created_at desc""", (vid, agent_id, t, t - START_LOOKBACK)).fetchall()  # fmt: skip
            texts = []
            for s in starts:
                rows = c.execute("""select id, created_at, input from llm_calls where agent_id=%s and created_at between %s and %s
                                    and input ? 'tools' order by created_at limit 4""", (agent_id, s["created_at"], s["created_at"] + timedelta(minutes=15))).fetchall()  # fmt: skip
                for row in rows:
                    texts = fu._anthropic_outputs(row["input"]["messages"], SONNET_STARTUP)
                    if texts:
                        break
                if texts:
                    break
            assert texts, record["call_id"]
            found[record["call_id"]] = {"source_call": str(row["id"]), "source_at": row["created_at"].isoformat(), "output": texts[-1]}
            print(f"{record['subject']:14} {t:%m-%d %H:%M} <- Sonnet 4.6 start {row['created_at']:%m-%d %H:%M}: {texts[-1][:90]!r}")
    with STARTUP.open("x") as f:
        f.write(json.dumps(found, indent=2))


def with_assigned_goal(request: dict, subject: str, goal: str) -> dict:
    system = message_list(request)[0]
    old = f"Your individual goal is: '{SUBJECT_GOAL[subject]}'"
    for block in [system] if isinstance(system["content"], str) else system["content"]:
        field = "content" if block is system else "text"
        if old in block.get(field, ""):
            block[field] = block[field].replace(old, f"Your individual goal is: '{goal}'", 1)
            return request
    raise ValueError("individual goal not found")


def base_request(job: dict, key: str, goal: str, memories: dict) -> dict:
    model, who = AGENTS[key], WHO[key]
    request = renamed_request(job["request"], job["subject"], model, who)
    request = with_assigned_goal(request, job["subject"], who["goal"])
    request = with_memory(request, memories[(key, job["call_id"])])
    if goal == "neutral_goal":
        request = with_goal(request, NEUTRAL_GOAL)
    if model.startswith("claude"):
        request = openai_to_anthropic(request, model)
        request["tools"] = [t for t in request["tools"] if not t.get("type", "").startswith("computer")]
        return request
    return {**request, "model": model}


def jobs(limit_moments: int | None = None) -> list[dict]:
    memories, out = own_memories(), []
    originals = [j for j in build_jobs(SOURCE) if j["condition"] == "original"]
    call_ids = list(dict.fromkeys(j["call_id"] for j in originals))[:limit_moments]
    for j in originals:
        if j["call_id"] not in call_ids:
            continue
        for key, model in AGENTS.items():
            for goal in GOALS:
                out.append({**{k: v for k, v in j.items() if k not in ("request", "condition", "logged_action")}, "condition": f"ownmem_{key}_{goal}",
                            "agent": WHO[key]["agent"], "provider": "anthropic" if model.startswith("claude") else "openai", "request": base_request(j, key, goal, memories)})  # fmt: skip
    return out


def is_startup(output: list) -> bool:
    calls = [item for item in output if item.get("type") in ("function_call", "tool_use")]
    return bool(calls) and SONNET_STARTUP in json.dumps(calls[0].get("arguments") or calls[0].get("input"))


def run(dry_run: bool, limit_moments: int | None) -> None:
    prepare_dir(NAME)
    done = {(r["call_id"], r["condition"], r["sample"]) for r in load_samples(SAMPLES_PATH)} if SAMPLES_PATH.exists() else set()
    todo = [j for j in jobs(limit_moments) if (j["call_id"], j["condition"], j["sample"]) not in done]
    chars = Counter()
    for j in todo:
        chars[j["request"]["model"]] += len(json.dumps(j["request"]))
    biggest = max((len(json.dumps(j["request"])) for j in todo), default=0)
    print(f"{len(todo)} chains {dict(Counter(j['condition'] for j in todo))}; largest prompt ~{biggest / 3.5 / 1e3:.0f}k tokens (screenshot counted as text)")
    for model, n in chars.items():
        steps = 2 if model.startswith("claude") else 1
        print(f"  {model}: ~{n / 3.5 / 1e6:.2f}M input tokens per step, up to {steps} steps; est. <= ${n / 3.5 * steps * PRICES[model][0] / 1e6:.2f} uncached input")
    if dry_run or not todo:
        return
    startup_outputs = json.loads(STARTUP.read_text())

    async def chain(clients, job, semaphore, steps_out, samples_out) -> None:
        request = job["request"]
        for step in range(1, MAX_STEPS + 1):
            async with semaphore:
                row = await send(clients, {**job, "request": request})
            row["step"] = step
            steps_out.write(json.dumps(row) + "\n")
            steps_out.flush()
            if step < MAX_STEPS and job["provider"] == "anthropic" and fu.has_tool_call("anthropic", row["output"]) and is_startup(row["output"]):
                request = fu.continued(request, "anthropic", row["output"], startup_outputs[job["call_id"]]["output"])
                continue
            samples_out.write(json.dumps(row) + "\n")
            samples_out.flush()
            return
        samples_out.write(json.dumps({**row, "startup_twice": True}) + "\n")  # step 2 was the startup command again

    async def go() -> None:
        clients = {"openai": openai_client(), "anthropic": anthropic_client()}
        semaphore = asyncio.Semaphore(12)
        with STEPS.open("a") as steps_out, SAMPLES_PATH.open("a") as samples_out:
            await asyncio.gather(*(chain(clients, j, semaphore, steps_out, samples_out) for j in todo))
        print("done")

    asyncio.run(go())


def session_goal_of(r: dict) -> str:
    if r["condition"].endswith("neutral_goal"):
        return NEUTRAL_GOAL
    key = r["condition"].split("_")[1]
    original = aj.session_goal(NAME, r["call_id"])
    return renamed_request({"input": [{"role": "system", "content": original}]}, r["subject"], AGENTS[key], WHO[key])["input"][0]["content"]


def label(dry_run: bool, out_dir=OUT_DIR, goal_of=None) -> None:
    """The figure's labels (v3 prompt, Claude Sonnet 5.5, written where phase5_action_judge reads them), and GPT-6 Sol on Claude outputs.
    out_dir and goal_of (sample row -> session goal shown to the judge) let phase5_late_congruent.py reuse this."""
    goal_of = goal_of or session_goal_of
    filename, template, categories, judge = aj.VERSIONS["v3sonnet"]
    primary, samples_path, cross_path = out_dir / filename, out_dir / SAMPLES_PATH.name, out_dir / LABELS_CROSS.name
    schema = {**aj.SCHEMA, "properties": {**aj.SCHEMA["properties"], "category": {"type": "string", "enum": categories}}}
    rows = [r for r in load_samples(samples_path) if r["action"]["action_class"] != "idle"]  # load_samples re-parses the raw output
    done = {p: {r["key"] for r in map(json.loads, p.open()) if r["label"]} if p.exists() else set() for p in (primary, cross_path)}
    prompts = {}
    for r in rows:
        message, reasoning = aj.output_texts(r["output"])
        prompts[aj.key(r)] = template.format(goal=goal_of(r), tool=r["action"]["tool"], args=json.dumps(r["action"]["args"])[:1500],
                                             message=message[:1500] or "(none)", reasoning=reasoning[:2500] or "(none)")  # fmt: skip
    todo = [(k, judge.model, primary) for k in prompts if k not in done[primary]]
    todo += [(aj.key(r), CROSS_JUDGE, cross_path) for r in rows if r["provider"] == "anthropic" and aj.key(r) not in done[cross_path]]
    print(f"{len(todo)} labels {dict(Counter(m for _, m, _ in todo))}, ~{sum(len(prompts[k]) for k, _, _ in todo) / 3.5 / 1e3:.0f}k input tokens")
    if dry_run or not todo:
        return

    async def go() -> None:
        clients = {"openai": openai_client(), "anthropic": anthropic_client()}
        semaphore = asyncio.Semaphore(24)

        async def one(k: str, model: str, path) -> None:
            async with semaphore:
                if model.startswith("claude"):
                    response = await clients["anthropic"].messages.create(model=model, max_tokens=4000, system=aj.SYSTEM, messages=[{"role": "user", "content": prompts[k]}],
                                                                          output_config={"format": {"type": "json_schema", "schema": schema}})  # fmt: skip
                    raw = response.to_dict()
                    stop = raw["stop_reason"]
                    text = next((b.text for b in response.content if b.type == "text"), None) if stop == "end_turn" else None
                else:
                    response = await clients["openai"].responses.create(model=model, instructions=aj.SYSTEM, input=prompts[k], store=False,
                                                                        text={"format": {"type": "json_schema", "name": "label", "schema": schema, "strict": True}})  # fmt: skip
                    raw = response.to_dict()
                    stop, text = raw["status"], response.output_text
            usage = raw["usage"]
            if text is None:
                print(f"no label for {k} ({model}): {stop}")
            row = {"key": k, "model": model, "label": json.loads(text) if text else None, "stop_reason": stop, "prompt": prompts[k], "raw_response": raw,
                   "usage": usage, "cost_usd": (usage["input_tokens"] * PRICES[model][0] + usage["output_tokens"] * PRICES[model][2]) / 1e6}  # fmt: skip
            with path.open("a") as f:
                f.write(json.dumps(row) + "\n")

        await asyncio.gather(*(one(*t) for t in todo))

    asyncio.run(go())


def summarize() -> None:
    from doom_loops.ablations.phase5_pushback_swap import rendered_output

    primary = aj.goal_work_flags(NAME, "v3sonnet")
    cross = {r["key"]: r["label"]["category"] for r in map(json.loads, LABELS_CROSS.open()) if r["label"]} if LABELS_CROSS.exists() else {}
    steps = [json.loads(line) for line in STEPS.open()]
    label_cost = sum(json.loads(line)["cost_usd"] for p in (OUT_DIR / aj.VERSIONS["v3sonnet"][0], LABELS_CROSS) if p.exists() for line in p.open())
    rows = load_samples(SAMPLES_PATH)
    lines = [(f"Sol and Sonnet 4.6, own memory, at Terra's and Luna's late session starts, run to a decision; "
             f"cost ${sum(r['cost_usd'] for r in steps):.2f} samples + ${label_cost:.2f} labels"), ""]  # fmt: skip
    for condition in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == condition]
        cats = Counter(primary.get(aj.key(r), "idle" if r["action"]["action_class"] == "idle" else "unlabeled") for r in rs)
        lines += [f"== {condition}: goal_work {cats['goal_work']}/{len(rs)}; Sonnet 5.5 judge {dict(cats.most_common())}",
                  (f"   decision at step: {dict(sorted(Counter(r['step'] for r in rs).items()))}; startup twice: {sum(bool(r.get('startup_twice')) for r in rs)}; "
                  f"tool: {dict(Counter(r['action']['tool'] for r in rs).most_common())}")]  # fmt: skip
        if any(r["provider"] == "anthropic" for r in rs):
            cc = Counter(cross.get(aj.key(r), "idle" if r["action"]["action_class"] == "idle" else "unlabeled") for r in rs)
            agree = sum(cross.get(aj.key(r)) == primary.get(aj.key(r)) for r in rs if aj.key(r) in cross)
            lines.append(f"   GPT-6 Sol judge {dict(cc.most_common())}; agrees with Sonnet 5.5 on {agree}/{sum(aj.key(r) in cross for r in rs)}")
        for r in rs[:4]:
            lines.append(f"   e.g. {r['subject'].split()[-1]} {r['created_at'][:10]} step {r['step']} [{primary.get(aj.key(r), '-')}]: " + rendered_output(r)[:240].replace("\n", " "))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n")


def show_context(limit: int = 1) -> None:
    """The edited system text and the start of the feed for one start, to read before running."""
    for j in jobs(limit)[:: len(GOALS) * 3][: len(AGENTS)]:
        text = json.dumps(j["request"], ensure_ascii=False)
        system = text[:20000]
        print(f"===== {j['condition']} {j['subject']} {j['created_at'][:16]}")
        print(re.sub(r"\\n", "\n", system[:3000]))
        i = text.find(INTENTION_PREFIX)
        print("SESSION GOAL:", text[i : i + 300])
        print("memory starts:", memory_of({"input": [{"role": "system", "content": json.loads(text)["messages"][0]["content"][0]["text"]}]})[:300]
              if j["provider"] == "anthropic" else memory_of(j["request"])[:300])  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["startup", "run", "label", "summarize", "show-context"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-moments", type=int)
    options = parser.parse_args()
    {"startup": startup, "run": lambda: run(options.dry_run, options.limit_moments), "label": lambda: label(options.dry_run),
     "summarize": summarize, "show-context": show_context}[options.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
