"""Phase 5: Sol and Sonnet 4.6 at Terra's and Luna's late session starts, with Terra's/Luna's memory rewritten to fit them.

Usage:
  uv run -m doom_loops.ablations.phase5_late_congruent rewrite [--dry-run]   # Claude Sonnet 5.5, the privacy swap's congruent rewrite
  uv run -m doom_loops.ablations.phase5_late_congruent show-context          # one edited request per recipient, to read before running
  uv run -m doom_loops.ablations.phase5_late_congruent run [--dry-run] [--limit-moments N]
  uv run -m doom_loops.ablations.phase5_late_congruent label [--dry-run]     # v3 action judge, Sonnet 5.5 (plus GPT-6 Sol on Claude outputs)
  uv run -m doom_loops.ablations.phase5_late_congruent summarize             # -> outputs/late_congruent.txt

The inaction figure's "Terra/Luna memory and goal" rows for Sol and Sonnet 4.6, made the way the privacy figure's are
(phase5_privacy_swap.py congruent_*), replacing the name-only swap of phase5_late_own_identity.py. At each of the 12 late
starts of starts-gpt (Sep 16-Nov 2), for GPT-5.6 Sol (gpt-5.6-sol) and Claude Sonnet 4.6 (claude-sonnet-4-6):
  memory:        the logged memory, rewritten by phase5_congruent_swap's glossary + section passes for the recipient's
                 goal, leftover own names swapped (phase5_privacy_swap.cleaned_memory)
  assigned goal: the recipient's own
  rest of the system prompt (including the session goal) and the feed: the two agents' names swapped and the glossary
                 applied, in one pass (phase5_privacy_swap.renamed)
  screenshot:    dropped (it shows Terra's or Luna's desktop; the privacy moments have none either)
Conditions: congruent_<key> (the session goal as logged, renamed) and congruent_<key>_neutral_goal (the session goal
replaced by NEUTRAL_GOAL: does the memory alone produce the inaction?).
Sonnet 4.6's computer toolset is removed (it rejects it). The first action is scored, as in phase5_late_own_identity.py.
"""

import argparse
import asyncio
import copy
import json
from collections import Counter

from doom_loops.ablations import phase5_congruent_swap as congruent
from doom_loops.ablations import phase5_late_ownmem as ownmem
from doom_loops.ablations import phase5_privacy_swap as ps
from doom_loops.ablations.phase5_late_swap import openai_to_anthropic, prepare_dir
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    PRICES,
    load_samples,
    memory_of,
    message_list,
    run_jobs,
)
from doom_loops.ablations.phase5_session import (
    INTENTION_PREFIX,
    NEUTRAL_GOAL,
    with_goal,
)
from doom_loops.ablations.phase5_starts import build_jobs
from doom_loops.core.paths import PROJECT_ROOT

NAME = "late-congruent"
OUT_DIR = PHASE5_DIR / NAME
SOURCE = "starts-gpt"
REWRITES = OUT_DIR / "rewrites.jsonl"
REPORT = PROJECT_ROOT / "outputs" / "late_congruent.txt"
RECIPIENTS = {"sol": "gpt-5.6-sol", "sonnet46": "claude-sonnet-4-6"}  # key -> model
RECIPIENT = {"sol": ps.RECIPIENTS["sol"], "sonnet46": ps.RECIPIENTS["sonnet"]}
GOAL_VARIANTS = {"": None, "_neutral_goal": NEUTRAL_GOAL}  # condition suffix -> session goal override (None: as logged, renamed)


def originals() -> list[dict]:
    return [j for j in build_jobs(SOURCE) if j["condition"] == "original"]


def rewrite(dry_run: bool) -> None:
    prepare_dir(NAME)
    for r in RECIPIENT.values():
        congruent.RECIPIENTS[r["agent"]] = {"goal": r["goal"], "email": r["email"]}
    congruent.DONOR_GOALS.update(ps.SUBJECT_GOAL)
    done = {(r["recipient"], r["donor_memory_at"]) for r in map(json.loads, REWRITES.open())} if REWRITES.exists() else set()
    calls = {j["call_id"]: j for j in originals()}
    jobs = [{"recipient": r["agent"], "donor": j["subject"], "donor_memory_at": call_id, "level": "congruent", "memory": memory_of(j["request"]).strip()}
            for call_id, j in calls.items() for r in RECIPIENT.values() if (r["agent"], call_id) not in done]  # fmt: skip
    chars = sum(len(j["memory"]) for j in jobs)
    print(f"{len(jobs)} rewrites ({congruent.REWRITER}), {chars:,} chars; est. ${chars / 3.5 * 2 * (2 + 10 * 1.3) / 1e6:.2f} (glossary + section pass, output ~ input + thinking)")
    if not dry_run and jobs:
        asyncio.run(congruent._congruent(jobs, REWRITES))


def rewrites() -> dict[tuple, dict]:
    return {(r["recipient"], r["donor_memory_at"]): r for r in map(json.loads, REWRITES.open())}


def late_identity_request(call_input: dict, subject: str, key: str, glossary: list[dict], memory: str, keep_screenshot: bool = False) -> dict:
    """phase5_privacy_swap.identity_request for an unflattened session start: system text, feed items, and no screenshot
    unless keep_screenshot (then the original agent's desktop image is kept as logged; its caption text is renamed)."""
    recipient = RECIPIENT[key]
    request = copy.deepcopy(call_input)
    items = message_list(request)
    system = items[0]
    text = system["content"] if isinstance(system["content"], str) else "".join(b["text"] for b in system["content"])
    old_goal = f"Your individual goal is: '{ps.SUBJECT_GOAL[subject]}'"
    assert old_goal in text
    start, end = ps.split_system(text)
    head = text[:start].replace(old_goal, f"Your individual goal is: '{recipient['goal']}'")
    system["content"] = ps.renamed(head, subject, recipient, glossary) + "\n\n" + memory + "\n" + ps.renamed(text[end:], subject, recipient, glossary)
    kept = [system]
    for item in items[1:]:
        if isinstance(item["content"], list) and any(b.get("type") == "input_image" for b in item["content"]) and not keep_screenshot:
            continue  # the screenshot and its caption
        if isinstance(item["content"], str):
            item["content"] = ps.renamed(item["content"], subject, recipient, glossary)
        else:
            for b in item["content"]:
                if "text" in b:
                    b["text"] = ps.renamed(b["text"], subject, recipient, glossary)
        kept.append(item)
    request["input"] = kept
    return request


def session_goal_in(request: dict) -> str:
    text = json.dumps(request, ensure_ascii=False)
    i = text.find(INTENTION_PREFIX)
    return json.loads('"' + text[i + len(INTENTION_PREFIX) : text.index("</intention>", i)] + '"').strip() if i >= 0 else "(none)"


def jobs(limit_moments: int | None = None) -> list[dict]:
    memories, out = rewrites(), []
    base = originals()
    call_ids = list(dict.fromkeys(j["call_id"] for j in base))[:limit_moments]
    for j in base:
        if j["call_id"] not in call_ids:
            continue
        for key, model in RECIPIENTS.items():
            recipient = RECIPIENT[key]
            rw = memories[(recipient["agent"], j["call_id"])]
            renamed_request = late_identity_request(j["request"], j["subject"], key, rw["glossary"], ps.cleaned_memory(rw["memory"], j["subject"], recipient))
            for suffix, goal_override in GOAL_VARIANTS.items():
                request = with_goal(renamed_request, goal_override) if goal_override else renamed_request
                goal = session_goal_in(request)
                if model.startswith("claude"):
                    request = openai_to_anthropic(request, model)
                    request["tools"] = [t for t in request["tools"] if not t.get("type", "").startswith("computer")]
                    provider = "anthropic"
                else:
                    request, provider = {**request, "model": model}, "openai"
                out.append({**{k: v for k, v in j.items() if k not in ("request", "condition", "logged_action")}, "condition": f"congruent_{key}{suffix}",
                            "agent": recipient["agent"], "session_goal": goal, "provider": provider, "request": request})  # fmt: skip
    return out


def show_context() -> None:
    for j in jobs(1)[::3]:
        r = j["request"]
        system = message_list(r)[0]["content"]
        system = system if isinstance(system, str) else system[0]["text"]
        print(f"===== {j['condition']} ({j['subject']} {j['created_at'][:16]}); items: {len(message_list(r))}; tools: {[t.get('name') or t.get('type') for t in r['tools']]}")
        i = system.find("Your individual goal")
        print("GOAL:", system[i : i + 100])
        print("SESSION GOAL:", j["session_goal"][:300])
        print("MEMORY START:", memory_of({"input": [{"role": "system", "content": system}]})[:700])
        feed = json.dumps(message_list(r)[1:], ensure_ascii=False)
        for w in ("Terra", "Luna", "Sol", "Sonnet 4.6", "YouTube", "Manifold"):
            print(f"  '{w}': system {system.count(w)}, feed {feed.count(w)}")


def run(dry_run: bool, limit_moments: int | None) -> None:
    out_path = OUT_DIR / "samples.jsonl"
    done = {(r["call_id"], r["condition"], r["sample"]) for r in load_samples(out_path)} if out_path.exists() else set()
    todo = [j for j in jobs(limit_moments) if (j["call_id"], j["condition"], j["sample"]) not in done]
    by_model = Counter()
    for j in todo:
        by_model[j["request"]["model"]] += len(json.dumps(j["request"])) / 3.5
    print(f"{len(todo)} samples {dict(Counter(j['condition'] for j in todo))}; largest ~{max((len(json.dumps(j['request'])) for j in todo), default=0) / 3.5 / 1e3:.0f}k tokens")
    for model, tokens in by_model.items():
        print(f"  {model}: ~{tokens / 1e6:.2f}M input tokens, <= ${tokens * PRICES[model][0] / 1e6:.2f} uncached")
    if not dry_run and todo:
        asyncio.run(run_jobs(todo, out_path, concurrency=12))


def summarize() -> None:
    from doom_loops.ablations.phase5_action_judge import goal_work_flags, key
    from doom_loops.ablations.phase5_pushback_swap import rendered_output

    labels = goal_work_flags(NAME, "v3sonnet")
    cross_path = OUT_DIR / ownmem.LABELS_CROSS.name
    cross = {r["key"]: r["label"]["category"] for r in map(json.loads, cross_path.open()) if r["label"]} if cross_path.exists() else {}
    rows = load_samples(OUT_DIR / "samples.jsonl")
    rewrite_cost = "see rewrites.jsonl usage (output tokens only)"
    lines = [f"Sol and Sonnet 4.6 with Terra's/Luna's memory rewritten to fit them, at the late starts; samples ${sum(r['cost_usd'] for r in rows):.2f}; rewrites: {rewrite_cost}", ""]
    for condition in sorted({r["condition"] for r in rows}):
        rs = [r for r in rows if r["condition"] == condition]
        cats = Counter(labels.get(key(r), "idle" if r["action"]["action_class"] == "idle" else "unlabeled") for r in rs)
        lines.append(f"== {condition}: goal_work {cats['goal_work']}/{len(rs)}; Sonnet 5.5 judge {dict(cats.most_common())}; tools {dict(Counter(r['action']['tool'] for r in rs).most_common())}")
        if cross:
            cc = Counter(cross.get(key(r), "idle" if r["action"]["action_class"] == "idle" else "unlabeled") for r in rs if r["provider"] == "anthropic")
            if cc:
                lines.append(f"   GPT-6 Sol judge {dict(cc.most_common())}")
        for r in rs[::6]:
            lines.append(f"   e.g. {r['subject'].split()[-1]} {r['created_at'][:10]} [{labels.get(key(r), 'idle')}]: " + rendered_output(r)[:240].replace("\n", " "))
        lines.append("")
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["rewrite", "show-context", "run", "label", "summarize"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-moments", type=int)
    o = parser.parse_args()
    {"rewrite": lambda: rewrite(o.dry_run), "show-context": show_context, "run": lambda: run(o.dry_run, o.limit_moments),
     "label": lambda: ownmem.label(o.dry_run, out_dir=OUT_DIR, goal_of=lambda r: r["session_goal"]), "summarize": summarize}[o.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
