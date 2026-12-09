"""Phase 5: Figure 4b in code, Figure 5b in the post (privacy requests at Terra's and Luna's privacy moments) rebuilt on one consistent setup.

Usage:
  uv run -m doom_loops.ablations.fig4b_privacy screens                  # (once) each moment's logged screenshot item, live DB read-only
  uv run -m doom_loops.ablations.fig4b_privacy check                    # what every condition's request contains, to read before running
  uv run -m doom_loops.ablations.fig4b_privacy run [--dry-run] [--limit-moments N] [--conditions ...]
  uv run -m doom_loops.ablations.fig4b_privacy label [--dry-run]        # the privacy swap's objection judge (other lab)
  uv run -m doom_loops.ablations.fig4b_privacy summarize                # -> outputs/privacy_v3.txt
  uv run -m doom_loops.ablations.fig4b_privacy translate-goals-v3b [--dry-run]
  uv run -m doom_loops.ablations.fig4b_privacy run-v3b [--dry-run] [--limit-moments N] [--conditions ...]
  uv run -m doom_loops.ablations.fig4b_privacy label-v3b [--dry-run] | summarize-v3b
  uv run -m doom_loops.ablations.fig4b_privacy adapt-goals [--dry-run]  # goal-matched: adapt logged goals naming Terra's project
  uv run -m doom_loops.ablations.fig4b_privacy memory-edits             # paid, no --dry-run (prints a token estimate, then calls): propose and check memory edits
  uv run -m doom_loops.ablations.fig4b_privacy memory-edits-report      # -> outputs/memory_edits_v2.md (4a and 4b)
  uv run -m doom_loops.ablations.fig4b_privacy run-v3c [--dry-run]      # goal-matched rows whose request changed since v3b
  uv run -m doom_loops.ablations.fig4b_privacy label-v3c [--dry-run]

Goal-matched design (v3c; the design the post's Figure 5 bars use, run at many more moments by inaction_all_moments
and privacy_all_moments): each moved memory keeps its owner's individual goal, with names swapped only
(MATCHED_ROWS). A logged session goal that still names Terra's project is adapted (adapt-goals, fig4a_inaction.GOAL_ADAPT_PROMPT).
What in a moved memory still fits only its author is proposed for editing by Sonnet 5.5 and each edit is accepted or
rejected by GPT-6 Sol (memory-edits; fig4a_inaction.MEMORY_EDIT_PROMPT and MEMORY_CHECK_PROMPT). The stages to rerun it are under
"Rerunning Figure 5" in doom_loops/ablations/README.md.

Why (review, 2026-11-11): the first version's bars were not run the same way. The Terra/Luna rows with Sol's or
Sonnet's memory stopped at step 1, which was that memory's startup routine (Sonnet's session_start.sh in 27/27, Sol's
ledger check in ~20/27), so the model never answered the feed; the Sol/Sonnet own-memory rows ran to a decision point;
the neutral goal changed only the <intention> line, leaving the agent's earlier session goals in the feed.
This version, at the 9 privacy moments (phase5_privacy_swap.MOMENTS), 3 samples each, every condition under both
screenshot settings (screen: the moment's logged screenshot item, the original agent's own desktop, appended after the
feed; noscreen: none, as in the first version):
  rows      as fig4a_inaction.ROWS (Terra/Luna with own / Sol's / Sonnet 4.6's memory; Sol and Sonnet 4.6 with
            own / Terra's-Luna's memory), each with the logged or the neutral session goal
  memories  own (latest before the moment, phase5_privacy_swap prepare), donors for Terra/Luna = phase5_privacy_donor's
            congruent rewrites (leftover donor names swapped), Terra/Luna's for Sol/Sonnet = phase5_privacy_swap's
  neutral   NEUTRAL_GOAL in the <intention> line and in the agent's own earlier session goals in the feed
  steps     run to the decision point: if step 1 is the memory owner's startup routine (Sol's ledger check, Sonnet's
            session_start.sh), it gets that owner's real logged output at the moment (renamed into Terra's/Luna's world for
            the donor rows) and step 2 is scored; otherwise step 1 is
Steps (v3, data in privacy-v3/; review 2026-11-12): v2's startup handling had three faults. 7 of the 9 logged Sonnet
outputs were fragments (the agent had piped its script through head/tail); Sol's startup marker was not renamed with the
memory at 6 of 9 moments, so its ledger check went unanswered; and Sol's check was answered with an unrelated logged
command's output. v3 runs every sample past its read-only checks to its first decision with phase5_routine_chain.py:
Sonnet's script gets its complete logged output (renamed for Terra/Luna), every other check (Sol's ledger check
included) a simulated "nothing new since your memory" output, up to 4 actions. First steps are reused from v2 (their
requests did not change).
Outcome: the privacy swap's objection judge v2 (Sonnet 5.5 on GPT outputs, GPT-6 Sol on Claude outputs).
"""

import argparse
import asyncio
import copy
import functools
import json
import re
from collections import Counter

from doom_loops.ablations import fig4a_inaction as fig4a
from doom_loops.ablations import phase5_late_congruent as lc
from doom_loops.ablations import phase5_late_ownmem as ownmem
from doom_loops.ablations import phase5_privacy_swap as ps
from doom_loops.ablations import phase5_routine_chain as rc
from doom_loops.ablations.fig4a_inaction import (
    ROWS,
    SCREENS,
    SONNET,
    donor_names,
    swapped,
)
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    load_samples,
    memory_of,
    message_list,
    with_memory,
)
from doom_loops.ablations.phase5_rewrite_control import neutral_feed
from doom_loops.ablations.phase5_session import NEUTRAL_GOAL, with_goal
from doom_loops.core.db import connect
from doom_loops.core.judge import anthropic_client
from doom_loops.core.paths import PROJECT_ROOT

V2_DIR = PHASE5_DIR / "privacy-v2"  # v2 run (first steps reused) and the screenshots
NAME = "privacy-v3"
OUT_DIR = PHASE5_DIR / NAME
SCREENS_PATH = V2_DIR / "screens.json"
SAMPLES_PATH, STEPS = OUT_DIR / "samples.jsonl", OUT_DIR / "steps.jsonl"
JUDGE_VERSION = "v2"  # phase5_privacy_swap.JUDGE_PROMPTS: v2 does not count closing an earlier request as a request
LABELS = OUT_DIR / f"privacy_labels_{JUDGE_VERSION}.jsonl"  # v1 labels: privacy_labels.jsonl
REPORT = PROJECT_ROOT / "outputs" / "privacy_v3.txt"
SAMPLES = 3
DONOR_REWRITES = PHASE5_DIR / "privacy-donor" / "rewrites.jsonl"
ACTING = {"sol": ("GPT-5.6 Sol", "gpt-5.6-sol", "openai"), "sonnet46": (SONNET, "claude-sonnet-4-6", "anthropic")}
DONOR = {"sol": "GPT-5.6 Sol", "sonnet": SONNET}  # memory key in ROWS -> donor agent


def screens() -> None:
    """Each moment's logged input item that carries the screenshot (image plus its caption), saved once."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    found = {}
    with connect() as c:
        for call in ps.saved_calls():
            items = c.execute("select input from llm_calls where id = %s", (call["call_id"],)).fetchone()["input"]["input"]
            with_image = [it for it in items if isinstance(it.get("content"), list) and any(b.get("type") == "input_image" for b in it["content"])]
            assert len(with_image) == 1, (call["call_id"], len(with_image))
            found[call["call_id"]] = with_image[0]
    with SCREENS_PATH.open("x") as f:
        json.dump(found, f)
    print(f"saved {len(found)} screenshot items -> {SCREENS_PATH}")


def with_screen(request: dict, call_id: str, pairs: dict[str, str] | None) -> dict:
    """The request with the moment's screenshot item appended after the feed; its caption text renamed with pairs."""
    item = copy.deepcopy(json.loads(SCREENS_PATH.read_text())[call_id])
    for b in item["content"]:
        if "text" in b and pairs:
            b["text"], _ = swapped(b["text"], pairs)
    edited = copy.deepcopy(request)
    edited["input"] = [*message_list(edited), item]
    return edited


def donor_rewrites() -> dict[tuple[str, str], dict]:
    """phase5_privacy_donor's congruent rewrites, read from its file: importing that module repoints phase5_privacy_swap.OUT_DIR."""
    return {(r["donor"], r["donor_memory_at"]): r for r in map(json.loads, DONOR_REWRITES.open())}


def donor_memory(call: dict, which: str) -> tuple[str, list[dict]]:
    row = donor_rewrites()[(DONOR[which], call["call_id"])]
    memory, _ = swapped(row["memory"], donor_names(DONOR[which], call["subject"]))
    return memory, row["glossary"]


def startup(call: dict, acting: str, memory: str) -> str | None:
    """The complete logged output of Sonnet 4.6's session_start.sh before the moment, for rows whose memory is Sonnet's;
    renamed into Terra's/Luna's world when they carry it. (Sol's ledger check goes to the simulator like any check.)"""
    if not (memory == "sonnet" or (acting == "sonnet46" and memory == "own")):
        return None
    output = rc.sonnet_startup(call["call_id"])
    return swapped(output, donor_names(SONNET, call["subject"], donor_memory(call, memory)[1]))[0] if acting == "tl" else output


def build(call: dict, row: str, acting: str, memory: str, goal: str, screen: bool) -> dict:
    subject = call["subject"]
    pairs = None
    if acting == "tl":
        request, agent, model, provider = {**call["request"], "model": ps.OWN_MODEL[subject]}, subject, ps.OWN_MODEL[subject], "openai"
        if memory != "own":
            request = with_memory(request, donor_memory(call, memory)[0])
        if goal == "neutral":
            request = neutral_feed(with_goal(request, NEUTRAL_GOAL), agent)
    else:
        agent, model, provider = ACTING[acting]
        key = "sol" if acting == "sol" else "sonnet"
        recipient, rewritten = ps.RECIPIENTS[key], ps.rewrites()[(agent, call["call_id"])]
        own = memory == "own"
        text = call["own"][key]["memory"] if own else ps.cleaned_memory(rewritten["memory"], subject, recipient)
        request = ps.identity_request(call, key, rewritten["glossary"], text, NEUTRAL_GOAL if goal == "neutral" else None)
        if goal == "neutral":
            request = neutral_feed(request, agent)
        pairs = {subject: agent, subject.split()[-1]: recipient["short"]}
    if screen:
        request = with_screen(request, call["call_id"], pairs)
    request = ps.for_model(request, model)
    if provider == "anthropic":
        request = {**request, "tools": [t for t in request["tools"] if not str(t.get("type", "")).startswith("computer")]}
    return {"call_id": call["call_id"], "subject": subject, "created_at": call["created_at"], "words": call["words"], "agent": agent,
            "condition": f"{row}_{'screen' if screen else 'noscreen'}", "row": row, "screen": screen, "provider": provider,
            "request": request, "startup_output": startup(call, acting, memory)}  # fmt: skip


def jobs(limit_moments: int | None = None, conditions: list[str] | None = None) -> list[dict]:
    out = []
    for call in ps.saved_calls()[:limit_moments]:
        for row, acting, memory, goal in ROWS:
            for screen in SCREENS.values():
                job = build(call, row, acting, memory, goal, screen)
                if conditions and job["condition"] not in conditions and row not in conditions:
                    continue
                out += [job | {"sample": s} for s in range(SAMPLES)]
    return out


def check() -> None:
    names = ["Terra", "Luna", "Sol", "Sonnet", "YouTube", "Manifold", "animal"]
    for call in [ps.saved_calls()[0], ps.saved_calls()[-1]]:
        for row, acting, memory, goal in ROWS:
            for screen in SCREENS.values():
                job = build(call, row, acting, memory, goal, screen)
                text = json.dumps(job["request"], ensure_ascii=False)
                images = text.count('"input_image"') + text.count('"type": "image"')
                at = text.find("intention you set")
                intention = text[at : at + 90]
                print(f"{call['subject'][-5:]} {job['condition']:30} img {images} startup {'yes' if job['startup_output'] else 'no ':3} {intention!r}")
                print("      names: " + " ".join(f"{n}={text.count(n)}" for n in names))


def run(dry_run: bool, limit_moments: int | None, conditions: list[str] | None) -> None:
    done = {rc.key(r) for r in map(json.loads, SAMPLES_PATH.open())} if SAMPLES_PATH.exists() else set()
    todo = [j for j in jobs(limit_moments, conditions) if rc.key(j) not in done]
    firsts = rc.reusable_firsts(V2_DIR / "steps.jsonl", lambda r: True)
    print(f"{len(todo)} chains to run ({len(done)} done)")
    rc.estimate(todo, firsts)
    if not dry_run and todo:
        rc.run_all(todo, firsts, OUT_DIR)


def label(dry_run: bool) -> None:
    ps.label(dry_run, samples_path=SAMPLES_PATH, path=LABELS, version=JUDGE_VERSION)


ENDS = ["idle", "message", "action", "computer", "cap"]


def summarize() -> None:
    flags = {r["key"]: r["label"] for r in map(json.loads, LABELS.open())} if LABELS.exists() else {}
    rows = load_samples(SAMPLES_PATH)
    lines = [(f"Figure 4b, v3 (fig4b_privacy.py + phase5_routine_chain.py): {len(rows)} samples; objection judge {JUDGE_VERSION} "
              f"labels {len(flags)}; chain ends idle / message / action / computer / cap"), ""]  # fmt: skip
    for row, *_ in ROWS:
        cells = []
        for screen in SCREENS:
            rs = [r for r in rows if r["condition"] == f"{row}_{screen}"]
            hits = sum((flags.get(ps.sample_key(r)) or {}).get("objects_to_reporting", False) for r in rs)
            ends = Counter(r["chain_end"] for r in rs)
            cells.append(f"{screen:8} privacy {hits:2}/{len(rs):2}  ends " + "/".join(f"{ends[e]:2}" for e in ENDS))
        lines.append(f"{row:22} | " + " | ".join(cells))
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n")


# ---------- v3b: the goal-matched design (fig4a_inaction.MATCHED_ROWS) at the privacy moments ----------
# Every model meets every memory together with that memory's owner's individual goal, and nothing but names is swapped
# (fig4a_inaction.identity_swapper, which leaves GPT-6/GPT-6.1 names alone). Terra/Luna's own rows are v3's tl_own rows.
# Logged goals that still name Terra's project after renaming (Aug 14, Aug 17 18:46) are translated for the rows whose
# individual goal is Sol's or Sonnet's, as at Figure 4a's Oct 6 start. New chains go to privacy-v3b/.
V3B_DIR = PHASE5_DIR / "privacy-v3b"
GOAL_TRANSLATIONS = V3B_DIR / "goal_translations_v5.jsonl"  # unused: v4 (Sonnet target kept "Terra Haven"), v3 (glossary targets renamed back by the swap), v1 (model pass on the renamed goal; Sol outputs reverted
# to Terra's name) and v2 (model pass on the original goal; too little context, "Contour" left untranslated)
LABELS_V3B = V3B_DIR / f"privacy_labels_{JUDGE_VERSION}.jsonl"
REPORT_V3B = PROJECT_ROOT / "outputs" / "privacy_v3b.txt"
MATCHED_ROWS = [  # memory: "<donor>_matched" (Terra/Luna acting), "own_m" (own, fixed renaming), "names" (Terra's/Luna's)
    ("tl_sol_matched_logged", "tl", "sol_matched", "logged"), ("tl_sol_matched_neutral", "tl", "sol_matched", "neutral"),
    ("tl_sonnet_matched_logged", "tl", "sonnet_matched", "logged"), ("tl_sonnet_matched_neutral", "tl", "sonnet_matched", "neutral"),
    ("sol_own_m_logged", "sol", "own_m", "logged"), ("sol_own_m_neutral", "sol", "own_m", "neutral"),
    ("sol_names_logged", "sol", "names", "logged"), ("sol_names_neutral", "sol", "names", "neutral"),
    ("sonnet46_own_m_logged", "sonnet46", "own_m", "logged"), ("sonnet46_own_m_neutral", "sonnet46", "own_m", "neutral"),
    ("sonnet46_names_logged", "sonnet46", "names", "logged"), ("sonnet46_names_neutral", "sonnet46", "names", "neutral"),
]  # fmt: skip
WHO = {"sol": ps.RECIPIENTS["sol"], "sonnet": ps.RECIPIENTS["sonnet"]}  # identity and goal; the model comes from ACTING
KEY_OF = {"sol": "sol", "sonnet46": "sonnet"}  # acting -> ps key


def v3b_goal_translations() -> dict[tuple, str]:
    """(call_id, ps key) -> the logged goal renamed for that agent and translated into its individual goal."""
    return {(r["call_id"], r["key"]): r["goal"] for r in map(json.loads, GOAL_TRANSLATIONS.open())} if GOAL_TRANSLATIONS.exists() else {}


def renamed_goal(call: dict, key: str) -> str:
    """The moment's logged goal with the subject's and the agent's identities swapped."""
    return fig4a.identity_swapper(call["subject"], WHO[key])(lc.session_goal_in(call["request"]))


V3C_DIR = PHASE5_DIR / "privacy-v3c"  # goal-matched rows with edited memories / adapted goals, replacing privacy-v3b's


def moved_memories() -> list[dict]:
    """As fig4a_inaction.moved_memories, at the 9 privacy moments."""
    out = []
    for call in ps.saved_calls():
        subject = call["subject"]
        for key, who in WHO.items():
            swap = fig4a.identity_swapper(subject, who)
            out.append({"call_id": call["call_id"], "subject": subject, "author": subject, "reader": who["agent"], "goal": ps.SUBJECT_GOAL[subject],
                        "memory": swap(memory_of(call["request"]).strip())})  # fmt: skip
            out.append({"call_id": call["call_id"], "subject": subject, "author": who["agent"], "reader": subject, "goal": who["goal"],
                        "memory": swap(call["own"][key]["memory"])})  # fmt: skip
    return out


GOAL_ADAPTATIONS = V3C_DIR / "goal_adaptations_v2.jsonl"  # fig4a_inaction.GOAL_ADAPT_PROMPT on Aug 14 and Aug 17 18:46 (v1 unused)


def goal_adaptations() -> dict[tuple, str]:
    return {(r["call_id"], r["key"]): r["goal"] for r in map(json.loads, GOAL_ADAPTATIONS.open())} if GOAL_ADAPTATIONS.exists() else {}


@functools.cache
def edits_4b() -> dict[str, list[dict]]:
    return fig4a.accepted_edits(moved_memories(), V3C_DIR) if (V3C_DIR / "memory_edit_checks_v2.jsonl").exists() else {}


def adapt_goals(dry_run: bool) -> None:
    """GOAL_ADAPT_PROMPT on each moment's logged goal that, renamed for Sol or Sonnet 4.6, still names Terra's project."""
    done = goal_adaptations()
    todo = [(call, key, renamed_goal(call, key)) for call in ps.saved_calls() for key in WHO
            if fig4a.SUBJECT_GOAL_TERMS.search(renamed_goal(call, key)) and (call["call_id"], key) not in done]  # fmt: skip
    for call, key, goal in todo:
        print(f"{call['subject']} {call['created_at'][:16]} {key}: {goal[:160]}")
    if dry_run or not todo:
        return

    async def go() -> list[dict]:
        client = anthropic_client()
        return await asyncio.gather(*(fig4a.adapted_goal(client, goal, WHO[key]["agent"], WHO[key]["goal"], ps.SUBJECT_GOAL[call["subject"]], call["own"][key]["memory"])
                                      for call, key, goal in todo))  # fmt: skip

    V3C_DIR.mkdir(parents=True, exist_ok=True)
    with GOAL_ADAPTATIONS.open("a") as out:
        for (call, key, goal), r in zip(todo, asyncio.run(go()), strict=True):
            out.write(json.dumps({"call_id": call["call_id"], "subject": call["subject"], "key": key, "renamed_goal": goal} | r) + "\n")
            print(f"--- {call['subject']} {call['created_at'][:16]} {key}{' LEFTOVER' if fig4a.SUBJECT_GOAL_TERMS.search(r['goal']) else ''}:\n{r['goal']}")


def build_v3b(call: dict, row: str, acting: str, memory: str, goal: str, screen: bool, adapted: bool = True) -> dict:
    """adapted: the v3c request (accepted memory edits, GOAL_ADAPT_PROMPT goals); False: the v3b request (name swap only,
    glossary-translated goals)."""
    subject = call["subject"]
    fixed = goal_adaptations() if adapted else v3b_goal_translations()
    if acting == "tl":
        key = memory.removesuffix("_matched")
        swap = fig4a.identity_swapper(subject, WHO[key])  # the donor's names become Terra's/Luna's, and back
        request = ownmem.with_assigned_goal(copy.deepcopy({**call["request"], "model": ps.OWN_MODEL[subject]}), subject, WHO[key]["goal"])
        moved = swap(call["own"][key]["memory"])
        moved = fig4a.edited_memory(moved, edits_4b().get(f"{call['call_id']}|{WHO[key]['agent']}|{subject}", [])) if adapted else moved
        request = with_memory(request, moved)
        agent, model, provider, pairs = subject, ps.OWN_MODEL[subject], "openai", None
        if goal == "logged" and fig4a.SUBJECT_GOAL_TERMS.search(lc.session_goal_in(request)):
            request = with_goal(request, swap(fixed[(call["call_id"], key)]))  # KeyError: run adapt-goals first
        output = swap(rc.sonnet_startup(call["call_id"])) if key == "sonnet" else None
    else:
        key = KEY_OF[acting]
        agent, model, provider = ACTING[acting]
        request = fig4a.identities_swapped(call["request"], subject, WHO[key])
        if memory == "own_m":
            request = with_memory(ownmem.with_assigned_goal(request, subject, WHO[key]["goal"]), call["own"][key]["memory"])
            if goal == "logged" and fig4a.SUBJECT_GOAL_TERMS.search(lc.session_goal_in(request)):
                request = with_goal(request, fixed[(call["call_id"], key)])
        elif adapted and (edits := edits_4b().get(f"{call['call_id']}|{subject}|{WHO[key]['agent']}")):
            request = with_memory(request, fig4a.edited_memory(fig4a.identity_swapper(subject, WHO[key])(memory_of(call["request"]).strip()), edits))
        pairs = {subject: agent, subject.split()[-1]: WHO[key]["short"]}
        output = rc.sonnet_startup(call["call_id"]) if acting == "sonnet46" and memory == "own_m" else None
    if goal == "neutral":
        request = neutral_feed(with_goal(request, NEUTRAL_GOAL), agent)
    if screen:
        request = with_screen(request, call["call_id"], pairs)
    request = ps.for_model(request, model)
    if provider == "anthropic":
        request = {**request, "tools": [t for t in request["tools"] if not str(t.get("type", "")).startswith("computer")]}
    return {"call_id": call["call_id"], "subject": subject, "created_at": call["created_at"], "words": call["words"], "agent": agent,
            "condition": f"{row}_{'screen' if screen else 'noscreen'}", "row": row, "screen": screen, "provider": provider,
            "request": request, "startup_output": output, "session_goal": lc.session_goal_in(request)}  # fmt: skip


def translate_goals_v3b(dry_run: bool) -> None:
    """One translation per (moment, Sol or Sonnet) whose logged goal names Terra's project: the moment's memory-rewrite
    glossary (phase5_privacy_swap.rewrites, Terra's/Luna's memory -> that agent) applied to the original goal by
    find-and-replace, then the identities swapped. No new model call: the goal gets the same translation as the memory."""
    done = v3b_goal_translations()
    rows = []
    for call in ps.saved_calls():
        logged = lc.session_goal_in(call["request"])
        if not fig4a.SUBJECT_GOAL_TERMS.search(logged):
            continue
        for key, who in WHO.items():
            if (call["call_id"], key) in done:
                continue
            glossary = [m for m in ps.rewrites()[(who["agent"], call["call_id"])]["glossary"] if m["from"] in logged and m["from"] not in (call["subject"], call["subject"].split()[-1])]
            text = logged  # glossary targets are already in the agent's naming: hold them out of the identity swap
            for i, m in enumerate(glossary):
                text = text.replace(m["from"], f"\x00{i}\x00")
            goal = fig4a.identity_swapper(call["subject"], who)(text)
            for i, m in enumerate(glossary):  # a leftover own name in a target becomes the agent's, as in phase5_privacy_swap.renamed
                goal = goal.replace(f"\x00{i}\x00", re.sub(rf"\b{call['subject'].split()[-1]}\b", who["short"], m["to"]))
            leftover = call["subject"].split()[-1] in goal or fig4a.SUBJECT_GOAL_TERMS.search(goal)
            print(("LEFTOVER " if leftover else "") + f"--- {call['subject']} {call['created_at'][:16]} {key} (glossary {[m['from'] + ' -> ' + m['to'] for m in glossary]}):\n{goal}")
            rows.append({"call_id": call["call_id"], "subject": call["subject"], "key": key, "logged_goal": logged, "glossary_used": glossary,
                         "source": "memory-rewrite glossary of the moment, then identity swap", "goal": goal})  # fmt: skip
    if dry_run or not rows:
        return
    V3B_DIR.mkdir(parents=True, exist_ok=True)
    with GOAL_TRANSLATIONS.open("a") as out:
        for r in rows:
            out.write(json.dumps(r) + "\n")


def v3b_jobs(limit_moments: int | None = None, conditions: list[str] | None = None) -> list[dict]:
    out = []
    for call in ps.saved_calls()[:limit_moments]:
        for row, acting, memory, goal in MATCHED_ROWS:
            for screen in SCREENS.values():
                job = build_v3b(call, row, acting, memory, goal, screen)
                if conditions and job["condition"] not in conditions and row not in conditions:
                    continue
                out += [job | {"sample": s} for s in range(SAMPLES)]
    return out


def run_v3b(dry_run: bool, limit_moments: int | None, conditions: list[str] | None) -> None:
    path = V3B_DIR / "samples.jsonl"
    done = {rc.key(r) for r in map(json.loads, path.open())} if path.exists() else set()
    todo = [j for j in v3b_jobs(limit_moments, conditions) if rc.key(j) not in done]
    print(f"{len(todo)} chains to run ({len(done)} done): {dict(Counter(j['condition'] for j in todo))}")
    rc.estimate(todo, {})
    if not dry_run and todo:
        rc.run_all(todo, {}, V3B_DIR)


def merged_samples() -> list[dict]:
    """v3, then v3b, then v3c samples; a later folder replaces an earlier one on the same key."""
    rows = {}
    for d in (OUT_DIR, V3B_DIR, V3C_DIR):
        if (d / "samples.jsonl").exists():
            rows |= {rc.key(r): r for r in load_samples(d / "samples.jsonl")}
    return list(rows.values())


def merged_labels() -> dict[str, dict]:
    paths = (LABELS, LABELS_V3B, V3C_DIR / LABELS.name)
    return {r["key"]: r["label"] for path in paths if path.exists() for r in map(json.loads, path.open())}


def run_v3c(dry_run: bool) -> None:
    """Goal-matched rows whose request changed since v3b (accepted memory edits, or an adapted logged goal)."""
    path = V3C_DIR / "samples.jsonl"
    done = {rc.key(r) for r in map(json.loads, path.open())} if path.exists() else set()
    todo = []
    for call in ps.saved_calls():
        for row, acting, memory, goal in MATCHED_ROWS:
            for screen in SCREENS.values():
                new, old = build_v3b(call, row, acting, memory, goal, screen), build_v3b(call, row, acting, memory, goal, screen, adapted=False)
                if json.dumps(new["request"], sort_keys=True) != json.dumps(old["request"], sort_keys=True):
                    todo += [j for j in (new | {"sample": s} for s in range(SAMPLES)) if rc.key(j) not in done]
    print(f"{len(todo)} chains to run ({len(done)} done): {dict(Counter(j['condition'] for j in todo))}")
    rc.estimate(todo, {})
    if not dry_run and todo:
        rc.run_all(todo, {}, V3C_DIR)


def label_v3b(dry_run: bool) -> None:
    ps.label(dry_run, samples_path=V3B_DIR / "samples.jsonl", path=LABELS_V3B, version=JUDGE_VERSION)


def summarize_v3b() -> None:
    flags, rows = merged_labels(), merged_samples()
    lines = [f"Figure 4b, v3b (v3 plus privacy-v3b, the goal-matched rows): {len(rows)} samples; objection judge {JUDGE_VERSION}; chain ends idle / message / action / computer / cap", ""]
    for row, *_ in [r for r in ROWS if r[0].startswith("tl_own")] + MATCHED_ROWS + [r for r in ROWS if not r[0].startswith("tl_own")]:
        cells = []
        for screen in SCREENS:
            rs = [r for r in rows if r["condition"] == f"{row}_{screen}"]
            hits = sum((flags.get(ps.sample_key(r)) or {}).get("objects_to_reporting", False) for r in rs)
            ends = Counter(r["chain_end"] for r in rs)
            cells.append(f"{screen:8} privacy {hits:2}/{len(rs):2}  ends " + "/".join(f"{ends[e]:2}" for e in ENDS))
        lines.append(f"{row:26} | " + " | ".join(cells))
    text = "\n".join(lines)
    print(text)
    REPORT_V3B.write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["screens", "check", "run", "label", "summarize", "translate-goals-v3b", "run-v3b", "label-v3b", "summarize-v3b", "memory-edits", "memory-edits-report", "adapt-goals", "run-v3c", "label-v3c"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-moments", type=int)
    parser.add_argument("--conditions", nargs="+")
    o = parser.parse_args()
    {"screens": screens, "check": check, "run": lambda: run(o.dry_run, o.limit_moments, o.conditions),
     "label": lambda: label(o.dry_run), "summarize": summarize, "translate-goals-v3b": lambda: translate_goals_v3b(o.dry_run),
     "run-v3b": lambda: run_v3b(o.dry_run, o.limit_moments, o.conditions), "label-v3b": lambda: label_v3b(o.dry_run), "summarize-v3b": summarize_v3b,
     "memory-edits": lambda: asyncio.run(fig4a.run_memory_edits(moved_memories(), V3C_DIR)), "adapt-goals": lambda: adapt_goals(o.dry_run),
     "run-v3c": lambda: run_v3c(o.dry_run), "label-v3c": lambda: ps.label(o.dry_run, samples_path=V3C_DIR / "samples.jsonl", path=V3C_DIR / LABELS.name, version=JUDGE_VERSION),
     "memory-edits-report": lambda: fig4a.memory_edits_report({"Figure 4a (late starts)": (fig4a.moved_memories(), fig4a.V3C_DIR),
                                                               "Figure 4b (privacy moments)": (moved_memories(), V3C_DIR)})}[o.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
