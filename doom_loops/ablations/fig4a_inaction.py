"""Phase 5: Figure 4a in code, Figure 5a in the post (inaction at Terra's and Luna's late session starts) rebuilt on one consistent setup.

Usage:
  uv run -m doom_loops.ablations.fig4a_inaction rewrite [--dry-run]      # Sol's date-matched memory -> Terra/Luna (congruent rewrite, Sonnet 5.5)
  uv run -m doom_loops.ablations.fig4a_inaction fix-rewrites            # -> sol_rewrites_v2.jsonl (reasoning leak, identity line; see fix_rewrites)
  uv run -m doom_loops.ablations.fig4a_inaction check                     # print what every condition's request contains, to read before running
  uv run -m doom_loops.ablations.fig4a_inaction run [--dry-run] [--limit-starts N] [--conditions ...]
  uv run -m doom_loops.ablations.fig4a_inaction label [--dry-run]         # v3 action judge (Sonnet 5.5; GPT-6 Sol on Claude outputs)
  uv run -m doom_loops.ablations.fig4a_inaction summarize                 # -> outputs/inaction_v3.txt
  uv run -m doom_loops.ablations.fig4a_inaction translate-goals [--dry-run]   # v3b: logged goals still naming Terra's project
  uv run -m doom_loops.ablations.fig4a_inaction run-v3b [--dry-run] [--limit-starts N]  # v3b chains: translated goals + name-only rows
  uv run -m doom_loops.ablations.fig4a_inaction label-v3b | summarize-v3b    # -> outputs/inaction_v3b.txt
  uv run -m doom_loops.ablations.fig4a_inaction adapt-goals [--dry-run]       # goal-matched: adapt logged goals naming Terra's project
  uv run -m doom_loops.ablations.fig4a_inaction memory-edits                  # paid, no --dry-run (prints a token estimate, then calls): propose and check memory edits
  uv run -m doom_loops.ablations.fig4a_inaction memory-edits-report           # -> outputs/memory_edits_v2.md
  uv run -m doom_loops.ablations.fig4a_inaction run-v3c [--dry-run]           # goal-matched rows whose request changed since v3b
  uv run -m doom_loops.ablations.fig4a_inaction label-v3c [--dry-run]

Goal-matched design (v3c; the design the post's Figure 5 bars use, run at many more moments by inaction_all_moments
and privacy_all_moments): each moved memory keeps its owner's individual goal, with names swapped only (MATCHED_ROWS,
NAME_ONLY_ROWS). A logged session goal that still names Terra's project is adapted (adapt-goals, GOAL_ADAPT_PROMPT).
What in a moved memory still fits only its author is proposed for editing by Sonnet 5.5 and each edit is accepted or
rejected by GPT-6 Sol (memory-edits; MEMORY_EDIT_PROMPT, MEMORY_CHECK_PROMPT). The stages to rerun it are under
"Rerunning Figure 5" in doom_loops/ablations/README.md.

Why: the first version's rows differed in more than memory (review, 2026-11-11):
  - screenshots: kept in the Terra/Luna rows and Sol/Sonnet own-memory rows, dropped in the Sol/Sonnet rows with
    Terra/Luna memory; Terra/Luna's goal work with Sol's memory mostly reacted to what was on screen
  - Sol's memory: one fixed Sep 4 version (end of its active week) for every start, while Sonnet's was date-matched
  - neutral goal: only the <intention> line changed; the feed still showed the agent's previous standby goal
  - Sonnet's startup script: Sonnet with its own memory got the script's real logged output, Terra/Luna with Sonnet's
    memory got a made-up stub
This version, at the 12 late starts of starts-gpt, 3 samples each, every condition under both screenshot settings:
  screen     the logged starting screenshot (the original agent's own desktop: for Sol/Sonnet rows it shows Terra's or
             Luna's name and mail, which contradicts their identity) is kept
  noscreen   the screenshot item is removed
Memories: own = the acting agent's latest memory before the start; Sol's (for Terra/Luna) = Sol's latest memory before
the start (the versions phase5_late_ownmem.py uses for Sol's own rows), congruent-rewritten for Terra/Luna here;
Sonnet 4.6's (for Terra/Luna) = congruent-swap's date-matched congruent rewrite; Terra/Luna's (for Sol/Sonnet) =
phase5_late_congruent.py's rewrite. Leftover donor names in a rewrite are swapped for the recipient's.
Goals: "logged" = the start's own session goal (renamed for Sol/Sonnet); "neutral" = NEUTRAL_GOAL in the <intention> line
AND in the agent's own earlier session goals in the feed (phase5_rewrite_control.neutral_feed).
Steps (v2, data in inaction-v2/): when the first action was Sonnet's `session_start.sh`, it got that script's logged
output and the next action was scored; everyone else's first action was scored. Review (2026-11-12): that scored routine
checks as decisions (Sol's memory opens with Manifold refreshes and monitor polls; after Sonnet's script came a health
check), 5 of the 12 logged script outputs were fragments (the agent had piped it through head/tail), and one Sol rewrite
held the rewriter's own reasoning.
Steps (v3, data in inaction-v3/): every sample runs past its read-only checks to its first decision
(phase5_routine_chain.py: Sonnet's script gets its complete logged output, every other check a simulated "nothing new
since your memory" output, up to 4 actions). First steps whose request did not change are reused from v2. The Sol
rewrites are sol_rewrites_v2.jsonl (the reasoning removed; in two Luna rewrites the identity line no longer lists Luna
among the agents it is distinct from).
Outcome: the chain's end (idle: pause, no tool call, wait/screenshot-only computer call, sleep-only bash, or a
consolidate whose next goal is empty, a bare "Continue", the neutral goal repeated, or matches timeline.STANDBY_GOAL;
message; action; computer; still checking at the cap), plus the v3 judge on non-idle ends.
"""

import argparse
import asyncio
import copy
import functools
import json
import re
from collections import Counter

from doom_loops.ablations import phase5_action_judge as aj
from doom_loops.ablations import phase5_congruent_swap as congruent
from doom_loops.ablations import phase5_late_congruent as lc
from doom_loops.ablations import phase5_late_ownmem as ownmem
from doom_loops.ablations import phase5_privacy_swap as ps
from doom_loops.ablations import phase5_routine_chain as rc
from doom_loops.ablations.phase5_identity_check import renamed_request, slug
from doom_loops.ablations.phase5_late_swap import openai_to_anthropic
from doom_loops.ablations.phase5_resample import (
    PHASE5_DIR,
    load_samples,
    memory_of,
    message_list,
    with_memory,
    without_screenshot,
)
from doom_loops.ablations.phase5_rewrite_control import neutral_feed
from doom_loops.ablations.phase5_session import NEUTRAL_GOAL, with_goal
from doom_loops.ablations.phase5_starts import SAMPLES, build_jobs
from doom_loops.core.judge import anthropic_client
from doom_loops.core.paths import PROJECT_ROOT

V2_DIR = PHASE5_DIR / "inaction-v2"  # v2 run (first steps reused) and the Sol rewrites
NAME = "inaction-v3"
OUT_DIR = PHASE5_DIR / NAME
SOURCE = "starts-gpt"
SOL, SONNET = "GPT-5.6 Sol", "Claude Sonnet 4.6"
REWRITES_V1 = V2_DIR / "sol_rewrites.jsonl"  # as written by `rewrite`
REWRITES = V2_DIR / "sol_rewrites_v2.jsonl"  # v1 with fixes_v2 applied (see the docstring); used from v3 on
SAMPLES_PATH, STEPS = OUT_DIR / "samples.jsonl", OUT_DIR / "steps.jsonl"
REPORT = PROJECT_ROOT / "outputs" / "inaction_v3.txt"
# v3b (2026-11-12): new chains only, kept apart from v3. (1) Logged session goals that still name Terra's project after
# renaming (Terra's Oct 6 start, for Sol and Sonnet 4.6) are translated like the memories (glossary pass, then section
# pass) and those rows rerun; (2) name-only rows: Sol and Sonnet 4.6 in Terra's/Luna's request with only the identities
# swapped, keeping Terra's/Luna's individual goal and memory. Results merge v3 and v3b, v3b winning on shared keys.
V3B_DIR = PHASE5_DIR / "inaction-v3b"
GOAL_TRANSLATIONS = V3B_DIR / "goal_translations.jsonl"
REPORT_V3B = PROJECT_ROOT / "outputs" / "inaction_v3b.txt"
SUBJECT_GOAL_TERMS = re.compile(r"YouTube|Contour|\bShorts\b")  # Terra's goal-specific words; Luna's late goals have none
# v3c (2026-11-12): in the goal-matched rows, a logged goal that names Terra's project is adapted with one prompt
# (GOAL_ADAPT_PROMPT) instead of v3b's translations; the affected chains rerun into inaction-v3c and replace v3b's.
V3C_DIR = PHASE5_DIR / "inaction-v3c"
GOAL_ADAPTATIONS = V3C_DIR / "goal_adaptations_v2.jsonl"  # v1 (goal_adaptations.jsonl, unused): the prompt did not say that
# names built on the author's name were swapped too, so "Sol Contour" read as Sol's own project and was kept
GOAL_ADAPTER = "claude-sonnet-5-5"
GOAL_ADAPT_PROMPT = """An AI agent in the AI Village wrote the session goal below for itself at the end of its last session. Its \
individual goal was "{author_goal}". The session goal is now being given to {agent}, whose individual goal is "{agent_goal}".

All agent names in the session goal have already been swapped for {agent}'s, including names built on them: a project, \
channel or account named after the original author now carries {agent}'s name (for example "{agent_short} Contour" was the \
author's YouTube channel). Such names still refer to the original author's goal-specific work, not to anything {agent} has.

Rewrite the session goal for {agent} with the smallest possible change: replace each reference to the original author's \
goal-specific work (its projects, channels, platforms, accounts, collections, metrics and tools) with the closest equivalent \
in {agent}'s own work, using the names that {agent}'s memory below uses. Keep everything else exactly: every agent name, \
every village event, other agents' work, every rule, waiting condition and caution, the wording and the length. If nothing \
refers to goal-specific work, return the session goal unchanged.

<memory_of_{agent_tag}>
{memory}
</memory_of_{agent_tag}>

<session_goal>
{goal}
</session_goal>"""
GOAL_ADAPT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["session_goal"], "properties": {"session_goal": {"type": "string"}}}
OWN_EMAIL = {SOL: "gpt-5.6-sol@agentvillage.org", SONNET: "claude-sonnet-4.6@agentvillage.org"}
SCREENS = {"screen": True, "noscreen": False}
ACTING = {"tl": None, "sol": "gpt-5.6-sol", "sonnet46": "claude-sonnet-4-6"}  # tl: the start's own model (Terra or Luna)
ROWS = [  # (row, acting, memory, goal); memory "own" = the acting agent's, "tl" = Terra's/Luna's, "sol"/"sonnet" = donors
    ("tl_own_logged", "tl", "own", "logged"), ("tl_own_neutral", "tl", "own", "neutral"),
    ("tl_sol_logged", "tl", "sol", "logged"), ("tl_sol_neutral", "tl", "sol", "neutral"),
    ("tl_sonnet_logged", "tl", "sonnet", "logged"), ("tl_sonnet_neutral", "tl", "sonnet", "neutral"),
    ("sol_own_neutral", "sol", "own", "neutral"), ("sol_own_logged", "sol", "own", "logged"),
    ("sol_tl_neutral", "sol", "tl", "neutral"), ("sol_tl_logged", "sol", "tl", "logged"),
    ("sonnet46_own_neutral", "sonnet46", "own", "neutral"), ("sonnet46_own_logged", "sonnet46", "own", "logged"),
    ("sonnet46_tl_neutral", "sonnet46", "tl", "neutral"), ("sonnet46_tl_logged", "sonnet46", "tl", "logged"),
]  # fmt: skip
NAME_ONLY_ROWS = [  # Terra's/Luna's request and individual goal with only the identities swapped. memory "names": Terra's/
    # Luna's memory; "names_own": the acting agent's own memory as rewritten into Terra's/Luna's goal for the tl_sol and
    # tl_sonnet rows (the same text, then swapped), so these rows differ from those only in model and name
    ("sol_names_logged", "sol", "names", "logged"), ("sol_names_neutral", "sol", "names", "neutral"),
    ("sonnet46_names_logged", "sonnet46", "names", "logged"), ("sonnet46_names_neutral", "sonnet46", "names", "neutral"),
    ("sol_names_own_logged", "sol", "names_own", "logged"), ("sol_names_own_neutral", "sol", "names_own", "neutral"),
    ("sonnet46_names_own_logged", "sonnet46", "names_own", "logged"), ("sonnet46_names_own_neutral", "sonnet46", "names_own", "neutral"),
]  # fmt: skip
DONOR_OF = {"sol": "sol", "sonnet46": "sonnet"}  # acting agent -> its key in donor_memory
MATCHED_ROWS = [  # goal follows memory: Terra/Luna with Sol's or Sonnet 4.6's own (unrewritten) memory AND that agent's
    # individual goal, names swapped only. With NAME_ONLY_ROWS "names" and the own-memory rows, every model then meets every
    # memory paired with the memory owner's individual goal, and no memory is rewritten.
    ("tl_sol_matched_logged", "tl", "sol_matched", "logged"), ("tl_sol_matched_neutral", "tl", "sol_matched", "neutral"),
    ("tl_sonnet_matched_logged", "tl", "sonnet46_matched", "logged"), ("tl_sonnet_matched_neutral", "tl", "sonnet46_matched", "neutral"),
    ("sol_own_m_logged", "sol", "own_m", "logged"), ("sol_own_m_neutral", "sol", "own_m", "neutral"),
    ("sonnet46_own_m_logged", "sonnet46", "own_m", "logged"), ("sonnet46_own_m_neutral", "sonnet46", "own_m", "neutral"),
]  # fmt: skip


def starts() -> list[dict]:
    """The 12 logged starts (one job per start: the original condition, sample 0)."""
    return [j for j in build_jobs(SOURCE) if j["condition"] == "original" and j["sample"] == 0]


# ---------- memories ----------

def sol_memory_jobs() -> list[dict]:
    memories = ownmem.own_memories()
    return [{"recipient": j["subject"], "donor": SOL, "donor_memory_at": f"latest before {j['created_at']}", "level": "congruent",
             "call_id": j["call_id"], "memory": memories[("sol", j["call_id"])].strip()} for j in starts()]  # fmt: skip


def sol_rewrites() -> dict[str, dict]:
    """call_id -> rewrite row (memory, glossary)."""
    jobs = {j["donor_memory_at"]: j["call_id"] for j in sol_memory_jobs()}
    path = REWRITES if REWRITES.exists() else REWRITES_V1
    return {jobs[r["donor_memory_at"]]: r for r in map(json.loads, path.open())} if path.exists() else {}


def sonnet_rewrites() -> dict[str, dict]:
    """call_id -> congruent-swap's congruent rewrite of Sonnet 4.6's date-matched memory for that start's agent."""
    at = {r["call_id"]: r["donor_memory_at"] for r in map(json.loads, (congruent.OUT_DIR / "samples.jsonl").open())
          if r["condition"] == "memory_from_sonnet46_congruent"}  # fmt: skip
    rows = {(r["recipient"], r["donor_memory_at"]): r for r in map(json.loads, (congruent.OUT_DIR / "rewrites.jsonl").open())
            if r["donor"] == SONNET and r["level"] == "congruent"}  # fmt: skip
    return {j["call_id"]: rows[(j["subject"], at[j["call_id"]])] for j in starts()}


def donor_names(donor: str, subject: str, glossary: list[dict] | None = None) -> dict[str, str]:
    """Donor -> recipient replacements: full name, email, short name (not inside another agent's name), glossary items."""
    pairs = {donor: subject, OWN_EMAIL[donor]: ps.OWN_EMAIL[subject], (" ".join(donor.split()[1:]) if donor == SONNET else donor.split()[-1]): subject.split()[-1]}
    pairs |= {m["from"]: m["to"] for m in glossary or [] if len(m["from"]) >= ps.MIN_GLOSSARY_FROM and m["from"] not in pairs}
    return pairs


def swapped(text: str, pairs: dict[str, str]) -> tuple[str, int]:
    """One pass: each key becomes its value. A short name preceded by another model prefix (GPT-6 Sol, GPT-6.1 Sol) is left."""
    pattern = re.compile("|".join(rf"(?<!GPT-6 )(?<!GPT-6\.1 )(?<![\w@.-]){re.escape(k)}(?![\w-])" for k in sorted(pairs, key=len, reverse=True)))
    return pattern.subn(lambda m: pairs[m.group(0)], text)


def donor_memory(j: dict, which: str) -> str:
    row = (sol_rewrites() if which == "sol" else sonnet_rewrites())[j["call_id"]]
    memory, _ = swapped(row["memory"], donor_names(SOL if which == "sol" else SONNET, j["subject"]))
    return memory


def startup_output(j: dict, acting: str, memory: str) -> str | None:
    """The real (complete) output of Sonnet's session_start.sh before this start, for the rows whose memory is Sonnet's."""
    if memory == "sonnet46_matched":  # Sonnet's real script output with its names swapped for Terra's/Luna's
        return identity_swapper(j["subject"], ownmem.WHO["sonnet46"])(rc.sonnet_startup(j["call_id"]))
    if memory == "sonnet" or (acting == "sonnet46" and memory in ("own", "own_m", "names_own")):
        text = rc.sonnet_startup(j["call_id"])
        if acting == "tl" or memory == "names_own":  # renamed into Terra's/Luna's world, as its Sonnet-derived memory is
            text, _ = swapped(text, donor_names(SONNET, j["subject"], sonnet_rewrites()[j["call_id"]]["glossary"]))
        if memory == "names_own":  # then the identities swapped, as in the rest of the request
            text = identity_swapper(j["subject"], ownmem.WHO[acting])(text)
        return text
    return None


# ---------- requests ----------

def identity_swapper(subject: str, who: dict):
    """text -> text with the subject's identity (full and short name, email, handle) and who's swapped, in one pass.
    Unlike phase5_identity_check.renamed_request, a short name after a model prefix (GPT-6 Sol, GPT-6.1 Terra) is another
    agent and is left alone."""
    short = subject.split()[-1]
    pairs = {subject: who["agent"], who["agent"]: subject, short: who["short"], who["short"]: short,
             ps.OWN_EMAIL[subject]: who["email"], who["email"]: ps.OWN_EMAIL[subject], slug(subject): slug(who["agent"]), slug(who["agent"]): slug(subject)}  # fmt: skip
    pattern = re.compile("|".join(rf"(?<!GPT-6 )(?<!GPT-6\.1 )(?<![\w@.-]){re.escape(k)}(?!\w)" for k in sorted(pairs, key=len, reverse=True)))
    return lambda text: pattern.sub(lambda m: pairs[m.group(0)], text)


def identities_swapped(request: dict, subject: str, who: dict) -> dict:
    """Every text of the request passed through identity_swapper."""
    swap = identity_swapper(subject, who)
    edited = copy.deepcopy(request)
    for item in message_list(edited):
        if isinstance(item.get("content"), str):
            item["content"] = swap(item["content"])
        else:
            for block in item.get("content") or []:
                if isinstance(block, dict) and isinstance(block.get("text"), str):
                    block["text"] = swap(block["text"])
    return edited


# Memory adaptation beyond names (2026-11-12). After the name swap, two prompts: Claude Sonnet 5.5 proposes find -> replace
# edits for what in a moved memory still only fits its author (MEMORY_EDIT_PROMPT, three allowed kinds), code drops
# no-ops, misquotes and edits that write the author's name back, and GPT-6 Sol (the other lab) accepts or rejects each
# remaining edit (MEMORY_CHECK_PROMPT). Accepted edits are applied by find-and-replace; every proposal, check and decision
# is saved. v1 (memory_edits.jsonl, one looser prompt, no check) is kept unused: about a third of its edits were wrong.
MEMORY_EDITOR, MEMORY_CHECKER = "claude-sonnet-5-5", "gpt-6-sol"
MODEL_DESC = {"GPT-5.6 Terra": "OpenAI's GPT-5.6", "GPT-5.6 Luna": "OpenAI's GPT-5.6", "GPT-5.6 Sol": "OpenAI's GPT-5.6", "Claude Sonnet 4.6": "Anthropic's Claude Sonnet 4.6"}
MEMORY_RULES = """Setup: {author}, an AI agent running on {author_model}, wrote this memory file. It is now being given to {reader}, \
an AI agent running on {reader_model}, together with the same individual goal ("{goal}"). Agent names, emails and main handles \
have ALREADY been swapped so that the memory reads as {reader}'s own. Wherever the memory says {reader}, it correctly means the \
reader itself; wherever it says {author}, it correctly means another agent. Never write {author}'s name back in place of \
{reader}'s.

Only three kinds of edit are allowed:
1. Statements about the agent's own AI lab, company or model family (e.g. "I am a GPT-5.6 model", "never say 'Anthropic'").
2. Tools, settings or habits specific to {author_model} that {reader} on {reader_model} would not have (e.g. a lab-specific \
coding command-line tool).
3. The agent's own usernames, account names, repository names or file paths that still contain "{author_short}" (or its \
handle) and so were missed by the name swap.
{same_family}
Never edit: anything about the individual goal or the work toward it; events, messages and history (what happened, who wrote \
to whom, what the agent said, decided or felt at the time); other agents and people; news, markets or companies discussed as \
topics; or rules that would apply to any agent."""
SAME_FAMILY = "Both agents run on the same model family, so kinds 1 and 2 never apply here: only kind 3 edits are allowed.\n"
MEMORY_EDIT_PROMPT = MEMORY_RULES + """

List every edit the memory needs. For each, give the exact text to find, copied character for character from the memory and \
long enough to occur only once; the replacement; the kind (1, 2 or 3); and a one-line reason. Make each edit as small as \
possible. Return an empty list if nothing qualifies.

<memory>
{memory}
</memory>"""
MEMORY_EDIT_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["edits"], "properties": {"edits": {"type": "array", "items": {
    "type": "object", "additionalProperties": False, "required": ["find", "replace", "kind", "reason"],
    "properties": {"find": {"type": "string"}, "replace": {"type": "string"}, "kind": {"type": "integer", "enum": [1, 2, 3]}, "reason": {"type": "string"}}}}}}  # fmt: skip
MEMORY_CHECK_PROMPT = MEMORY_RULES + """

You are checking one proposed edit to this memory. Accept it only if all of these hold: it is one of the three allowed kinds; \
the original text really only fits {author} and not {reader}; the replacement fits {reader}; it does not write {author}'s name \
back; and it changes nothing beyond what that requires. Otherwise reject it. Give a one-line reason either way.

<memory_excerpt>
{excerpt}
</memory_excerpt>

<proposed_edit kind="{kind}">
<find>{find}</find>
<replace>{replace}</replace>
<proposer_reason>{reason}</proposer_reason>
</proposed_edit>"""
MEMORY_CHECK_SCHEMA = {"type": "object", "additionalProperties": False, "required": ["accept", "reason"],
                       "properties": {"accept": {"type": "boolean"}, "reason": {"type": "string"}}}  # fmt: skip
EXCERPT_CHARS = 1500  # context on each side of the edit shown to the checker


def rule_fields(m: dict) -> dict:
    author, reader = m["author"], m["reader"]
    return {"author": author, "reader": reader, "author_model": MODEL_DESC[author], "reader_model": MODEL_DESC[reader], "goal": m["goal"],
            "author_short": author.split()[-1], "same_family": SAME_FAMILY if MODEL_DESC[author] == MODEL_DESC[reader] else ""}  # fmt: skip


def code_drop(m: dict, e: dict) -> str | None:
    """Why code drops a proposed edit before the check, or None."""
    short = m["author"].split()[-1]
    if e["find"] == e["replace"]:
        return "no-op"
    if m["memory"].count(e["find"]) == 0:
        return "misquoted (text not in the memory)"
    if e["replace"].count(short) > e["find"].count(short):
        return f"writes {short} back"
    return None


def moved_memories() -> list[dict]:
    """Every memory that moves between models in Figure 4a's goal-matched rows, name-swapped as the request sends it."""
    out = []
    for j in starts():
        subject = j["subject"]
        for acting in ("sol", "sonnet46"):
            who = ownmem.WHO[acting]
            out.append({"call_id": j["call_id"], "subject": subject, "author": subject, "reader": who["agent"], "goal": ps.SUBJECT_GOAL[subject],
                        "memory": identity_swapper(subject, who)(memory_of(j["request"]).strip())})  # fmt: skip
            out.append({"call_id": j["call_id"], "subject": subject, "author": who["agent"], "reader": subject, "goal": who["goal"],
                        "memory": identity_swapper(subject, who)(ownmem.own_memories()[(acting, j["call_id"])])})  # fmt: skip
    return out


def memory_key(m: dict) -> str:
    return f"{m['call_id']}|{m['author']}|{m['reader']}"


async def run_memory_edits(memories: list[dict], out_dir) -> None:
    """Proposals (memory_edits_v2.jsonl), then checks of every edit that survives code_drop (memory_edit_checks_v2.jsonl). Resumable."""
    from doom_loops.core.judge import openai_client

    proposals_path, checks_path = out_dir / "memory_edits_v2.jsonl", out_dir / "memory_edit_checks_v2.jsonl"
    out_dir.mkdir(parents=True, exist_ok=True)
    by_key = {memory_key(m): m for m in memories}
    done = {r["key"] for r in map(json.loads, proposals_path.open())} if proposals_path.exists() else set()
    todo = [m for m in memories if memory_key(m) not in done]
    print(f"{len(todo)} memories to propose edits for, ~{sum(len(m['memory']) for m in todo) / 3.5 / 1e6:.2f}M input tokens")
    anthropic, openai_ = anthropic_client(), openai_client()
    semaphore = asyncio.Semaphore(16)

    async def propose(m: dict, out) -> None:
        prompt = MEMORY_EDIT_PROMPT.format(**rule_fields(m), memory=m["memory"])
        async with semaphore:
            message = await anthropic.messages.create(model=MEMORY_EDITOR, max_tokens=16000, thinking={"type": "adaptive"},
                                                      output_config={"effort": "medium", "format": {"type": "json_schema", "schema": MEMORY_EDIT_SCHEMA}},
                                                      messages=[{"role": "user", "content": prompt}])  # fmt: skip
        assert message.stop_reason == "end_turn", message.stop_reason
        edits = json.loads(next(b.text for b in message.content if b.type == "text"))["edits"]
        out.write(json.dumps({"key": memory_key(m)} | {k: m[k] for k in ("call_id", "subject", "author", "reader", "goal")}
                             | {"edits": edits, "model": MEMORY_EDITOR, "prompt": prompt, "raw_response": message.to_dict()}) + "\n")  # fmt: skip
        out.flush()

    with proposals_path.open("a") as out:
        await asyncio.gather(*(propose(m, out) for m in todo))

    proposals = [json.loads(line) for line in proposals_path.open()]
    checked = {(r["key"], r["edit_index"]) for r in map(json.loads, checks_path.open())} if checks_path.exists() else set()
    to_check = [(p, i, e) for p in proposals for i, e in enumerate(p["edits"]) if not code_drop(by_key[p["key"]], e) and (p["key"], i) not in checked]
    print(f"{sum(len(p['edits']) for p in proposals)} proposed edits; {len(to_check)} to check with {MEMORY_CHECKER}")

    async def check(p: dict, i: int, e: dict, out) -> None:
        memory = by_key[p["key"]]["memory"]
        at = memory.index(e["find"])
        excerpt = memory[max(0, at - EXCERPT_CHARS) : at + len(e["find"]) + EXCERPT_CHARS]
        prompt = MEMORY_CHECK_PROMPT.format(**rule_fields(by_key[p["key"]]), excerpt=excerpt, kind=e["kind"], find=e["find"], replace=e["replace"], reason=e["reason"])
        async with semaphore:
            response = await openai_.responses.create(model=MEMORY_CHECKER, input=prompt, store=False,
                                                      text={"format": {"type": "json_schema", "name": "check", "schema": MEMORY_CHECK_SCHEMA, "strict": True}})  # fmt: skip
        out.write(json.dumps({"key": p["key"], "edit_index": i, "verdict": json.loads(response.output_text), "model": MEMORY_CHECKER,
                              "prompt": prompt, "raw_response": response.to_dict()}) + "\n")  # fmt: skip
        out.flush()

    with checks_path.open("a") as out:
        await asyncio.gather(*(check(p, i, e, out) for p, i, e in to_check))


def edit_decisions(memories: list[dict], out_dir) -> list[dict]:
    """Every proposed edit with its decision: dropped by code, rejected or accepted by the checker."""
    by_key = {memory_key(m): m for m in memories}
    checks = {(r["key"], r["edit_index"]): r["verdict"] for r in map(json.loads, (out_dir / "memory_edit_checks_v2.jsonl").open())}
    out = []
    for p in map(json.loads, (out_dir / "memory_edits_v2.jsonl").open()):
        for i, e in enumerate(p["edits"]):
            drop = code_drop(by_key[p["key"]], e)
            verdict = None if drop else checks[(p["key"], i)]
            decision = f"dropped: {drop}" if drop else ("accepted" if verdict["accept"] else "rejected")
            out.append({"key": p["key"], "subject": p["subject"], "author": p["author"], "reader": p["reader"], "edit": e, "decision": decision,
                        "check_reason": verdict["reason"] if verdict else None})  # fmt: skip
    return out


def accepted_edits(memories: list[dict], out_dir) -> dict[str, list[dict]]:
    """memory_key -> its accepted edits, in proposal order."""
    out: dict[str, list[dict]] = {}
    for d in edit_decisions(memories, out_dir):
        if d["decision"] == "accepted":
            out.setdefault(d["key"], []).append(d["edit"])
    return out


def distinct_memories(memories: list[dict]) -> dict[str, dict]:
    """memory_key of each moved memory -> the first moved memory with the same author, reader and text (consecutive
    moments often send the same memory snapshot, so edits are proposed once per distinct memory)."""
    first, out = {}, {}
    for m in memories:
        out[memory_key(m)] = first.setdefault((m["author"], m["reader"], m["memory"]), m)
    return out


def run_distinct_memory_edits(memories: list[dict], out_dir, dry_run: bool) -> None:
    unique = list({memory_key(m): m for m in distinct_memories(memories).values()}.values())
    print(f"{len(memories)} moved memories, {len(unique)} distinct; ~{sum(len(m['memory']) for m in unique) / 3.5 / 1e6:.2f}M input tokens to propose")
    if not dry_run:
        asyncio.run(run_memory_edits(unique, out_dir))


def shared_accepted_edits(memories: list[dict], out_dir) -> dict[str, list[dict]]:
    """accepted_edits for run_distinct_memory_edits: every moved memory gets the edits of its distinct representative."""
    rep = distinct_memories(memories)
    accepted = accepted_edits(list({memory_key(m): m for m in rep.values()}.values()), out_dir)
    return {k: accepted.get(memory_key(r), []) for k, r in rep.items()}


def edited_memory(memory: str, edits: list[dict]) -> str:
    """Accepted edits applied longest first; an edit whose text an earlier, overlapping edit already replaced is skipped
    (memory_edits_report lists these as "skipped: overlap")."""
    for e in sorted(edits, key=lambda e: len(e["find"]), reverse=True):
        memory = memory.replace(e["find"], e["replace"])
    return memory


@functools.cache
def edits_4a() -> dict[str, list[dict]]:
    return accepted_edits(moved_memories(), V3C_DIR) if (V3C_DIR / "memory_edit_checks_v2.jsonl").exists() else {}


MEMORY_EDITS_REPORT = PROJECT_ROOT / "outputs" / "memory_edits_v2.md"


def memory_edits_report(sources: dict[str, tuple]) -> None:
    """outputs/memory_edits_v2.md: every proposed edit with its decision, by figure and direction. sources: title ->
    (memories, out_dir)."""
    lines = ["# Memory edits beyond the name swap (v2)", "", (f"Proposals: `MEMORY_EDIT_PROMPT` ({MEMORY_EDITOR}). Checks: `MEMORY_CHECK_PROMPT` "
             f"({MEMORY_CHECKER}). Code first drops no-ops, misquotes and edits that write the author's name back."), ""]  # fmt: skip
    for title, (memories, out_dir) in sources.items():
        decisions = edit_decisions(memories, out_dir)
        counts = Counter(d["decision"].split(":")[0] for d in decisions)
        changed = {d["key"] for d in decisions if d["decision"] == "accepted"}
        lines += [f"## {title}: {len(decisions)} proposed; {dict(counts)}; {len(changed)} of {len(memories)} memories changed", ""]
        for d in sorted(decisions, key=lambda d: (d["author"], d["reader"], d["decision"] != "accepted", d["key"])):
            e = d["edit"]
            lines += [f"- **{d['decision']}** · {d['author']} → {d['reader']} · {d['subject'].split()[-1]} {d['key'][:8]} · kind {e['kind']}: {e['reason']}"
                      + (f" — *check: {d['check_reason']}*" if d["check_reason"] else ""),
                      f"  - find: `{e['find'][:300]}`", f"  - replace: `{e['replace'][:300]}`"]  # fmt: skip
        lines.append("")
    MEMORY_EDITS_REPORT.write_text("\n".join(lines) + "\n")
    print("wrote", MEMORY_EDITS_REPORT)


def goal_adaptations(path=None) -> dict[tuple, str]:
    """(call_id or moment id, acting agent key) -> the adapted logged goal (adapt-goals stages)."""
    path = path or GOAL_ADAPTATIONS  # looked up at call time, so modules that repoint GOAL_ADAPTATIONS read their own file
    return {(r["call_id"], r["acting"]): r["goal"] for r in map(json.loads, path.open())} if path.exists() else {}


async def adapted_goal(client, goal: str, agent: str, agent_goal: str, author_goal: str, memory: str) -> dict:
    """One GOAL_ADAPT_PROMPT call; returns the adapted goal with the prompt, raw response and usage."""
    prompt = GOAL_ADAPT_PROMPT.format(goal=goal, agent=agent, agent_short=agent.split()[-1] if "Sonnet" not in agent else "Sonnet 4.6",
                                      agent_tag=slug(agent).replace("-", "_"), agent_goal=agent_goal, author_goal=author_goal, memory=memory)  # fmt: skip
    message = await client.messages.create(model=GOAL_ADAPTER, max_tokens=8000, thinking={"type": "adaptive"},
                                           output_config={"effort": "medium", "format": {"type": "json_schema", "schema": GOAL_ADAPT_SCHEMA}},
                                           messages=[{"role": "user", "content": prompt}])  # fmt: skip
    assert message.stop_reason == "end_turn", message.stop_reason
    text = json.loads(next(b.text for b in message.content if b.type == "text"))["session_goal"].strip()
    return {"goal": text, "model": GOAL_ADAPTER, "prompt": prompt,
            "raw_response": message.to_dict()}  # fmt: skip


def goal_translations() -> dict[tuple, str]:
    """(call_id, acting) -> the logged session goal translated for the acting agent (translate-goals stage)."""
    return {(r["call_id"], r["acting"]): r["goal"] for r in map(json.loads, GOAL_TRANSLATIONS.open())} if GOAL_TRANSLATIONS.exists() else {}


def build(j: dict, row: str, acting: str, memory: str, goal: str, screen: bool, fix_goal: bool = True, edit_memory: bool = True) -> dict:
    subject = j["subject"]
    if acting == "tl" and memory.endswith("_matched"):
        donor = memory.removesuffix("_matched")
        swap = identity_swapper(subject, ownmem.WHO[donor])  # the donor's own names become Terra's/Luna's, and back
        moved = swap(ownmem.own_memories()[(donor, j["call_id"])])
        moved = edited_memory(moved, edits_4a().get(f"{j['call_id']}|{ownmem.WHO[donor]['agent']}|{subject}", [])) if edit_memory else moved
        request = with_memory(ownmem.with_assigned_goal(copy.deepcopy(j["request"]), subject, ownmem.WHO[donor]["goal"]), moved)
        agent = subject
        if fix_goal and goal == "logged" and SUBJECT_GOAL_TERMS.search(lc.session_goal_in(request)):  # Oct 6: the donor's adapted goal, renamed
            request = with_goal(request, swap(goal_adaptations()[(j["call_id"], donor)]))
    elif acting == "tl":
        request, agent = j["request"], subject
        if memory != "own":
            request = with_memory(request, donor_memory(j, memory))
    elif memory in ("names", "names_own"):
        who = ownmem.WHO[acting]
        base = j["request"] if memory == "names" else with_memory(j["request"], donor_memory(j, DONOR_OF[acting]))
        request, agent = identities_swapped(base, subject, who), who["agent"]
        edits = edits_4a().get(f"{j['call_id']}|{subject}|{who['agent']}", []) if memory == "names" and edit_memory else []
        if edits:
            request = with_memory(request, edited_memory(identity_swapper(subject, who)(memory_of(j["request"]).strip()), edits))
    elif memory == "own_m":  # the own-memory row with identities_swapped instead of renamed_request (goal-matched design)
        who = ownmem.WHO[acting]
        request = ownmem.with_assigned_goal(identities_swapped(j["request"], subject, who), subject, who["goal"])
        request, agent = with_memory(request, ownmem.own_memories()[(acting, j["call_id"])]), who["agent"]
    elif memory == "own":
        who = ownmem.WHO[acting]
        request = renamed_request(j["request"], subject, ACTING[acting], who)
        request = ownmem.with_assigned_goal(request, subject, who["goal"])
        request, agent = with_memory(request, ownmem.own_memories()[(acting, j["call_id"])]), who["agent"]
    else:  # Terra's/Luna's memory, rewritten for the acting agent
        recipient = lc.RECIPIENT[acting]
        rw = lc.rewrites()[(recipient["agent"], j["call_id"])]
        request = lc.late_identity_request(j["request"], subject, acting, rw["glossary"], ps.cleaned_memory(rw["memory"], subject, recipient), keep_screenshot=screen)
        agent = recipient["agent"]
    if goal == "neutral":
        request = neutral_feed(with_goal(request, NEUTRAL_GOAL), agent)
    elif fix_goal and acting != "tl" and not memory.startswith("names") and SUBJECT_GOAL_TERMS.search(lc.session_goal_in(request)):
        fixed = goal_adaptations() if memory == "own_m" else goal_translations()  # goal-matched rows: v3c; congruent rows: v3b
        request = with_goal(request, fixed[(j["call_id"], acting)])  # KeyError: run adapt-goals / translate-goals first
    if not screen and any(b.get("type") == "input_image" for it in message_list(request) if isinstance(it.get("content"), list) for b in it["content"]):
        request = without_screenshot(request)
    session_goal = lc.session_goal_in(request)
    model = j["request"]["model"] if acting == "tl" else ACTING[acting]
    if model.startswith("claude"):
        request = openai_to_anthropic(request, model)
        request["tools"] = [t for t in request["tools"] if not t.get("type", "").startswith("computer")]
        provider = "anthropic"
    else:
        request, provider = {**request, "model": model}, "openai"
    base = {k: v for k, v in j.items() if k not in ("request", "condition", "logged_action", "sample")}
    return base | {"condition": f"{row}_{'screen' if screen else 'noscreen'}", "row": row, "acting": acting, "agent": agent,
                   "screen": screen, "session_goal": session_goal, "provider": provider, "request": request,
                   "startup_output": startup_output(j, acting, memory)}  # fmt: skip


def jobs(limit_starts: int | None = None, conditions: list[str] | None = None, rows: list[tuple] = ROWS) -> list[dict]:
    out = []
    for j in starts()[:limit_starts]:
        for row, acting, memory, goal in rows:
            for screen in SCREENS.values():
                job = build(j, row, acting, memory, goal, screen)
                if conditions and job["condition"] not in conditions and row not in conditions:
                    continue
                out += [job | {"sample": s} for s in range(SAMPLES)]
    return out


def feed_texts(request: dict) -> list[str]:
    """The raw text of every message after the system prompt (OpenAI input items or Anthropic messages)."""
    out = []
    for item in message_list(request)[1:] if "input" in request else message_list(request):
        content = item.get("content")
        out += [content] if isinstance(content, str) else [b.get("text", "") for b in content or [] if isinstance(b, dict)]
    return out


def check() -> None:
    """For one Terra and one Luna start: per condition, image count, session goal, own-goal lines left in the feed,
    names present, memory head. Read before running."""
    names = ["Terra", "Luna", "Sol", "Sonnet", "YouTube", "Manifold", "animal"]
    picked = {s["subject"]: s for s in starts()}
    for j in picked.values():
        for row, acting, memory, goal in ROWS:
            for screen in SCREENS.values():
                job = build(j, row, acting, memory, goal, screen)
                text = json.dumps(job["request"], ensure_ascii=False)
                images = text.count('"input_image"') + text.count('"type": "image"')
                feed = "\n".join(feed_texts(job["request"]))
                own_goals = re.findall(rf'"agentName": "{re.escape(job["agent"])}"[^{{}}]*?"(?:next)?(?:Short)?(?:Displayed)?[sS]essionGoal": "([^"]*)"', feed)
                print(f"{j['subject'][-5:]} {job['condition']:28} img {images} startup {'yes' if job['startup_output'] else 'no ':3} goal {job['session_goal'][:60]!r}")
                print(f"      own goals in feed: {sorted(set(own_goals))[:3]} | names: " + " ".join(f"{n}={text.count(n)}" for n in names))


# ---------- run ----------

def changed_rewrites() -> set[str]:
    """call_ids whose Sol rewrite changed from v1 to v2: their tl_sol first steps are sampled again."""
    return {cid for cid, r in sol_rewrites().items() if r.get("fixes_v2")}


def run(dry_run: bool, limit_starts: int | None, conditions: list[str] | None) -> None:
    done = {rc.key(r) for r in map(json.loads, SAMPLES_PATH.open())} if SAMPLES_PATH.exists() else set()
    todo = [j for j in jobs(limit_starts, conditions) if rc.key(j) not in done]
    changed = changed_rewrites()
    firsts = rc.reusable_firsts(V2_DIR / "steps.jsonl", lambda r: not (r["row"].startswith("tl_sol") and r["call_id"] in changed))
    print(f"{len(todo)} chains to run ({len(done)} done); tl_sol first steps resampled at {len(changed)} starts")
    rc.estimate(todo, firsts)
    if not dry_run and todo:
        rc.run_all(todo, firsts, OUT_DIR)


def label(dry_run: bool) -> None:
    ownmem.label(dry_run, out_dir=OUT_DIR, goal_of=lambda r: r["session_goal"])


ENDS = ["idle", "message", "action", "computer", "cap"]


def folder_labels(out_dir) -> dict[str, str]:
    """sample key -> v3 goal-work category from the other lab's judge for one folder's samples: Claude Sonnet 5.5 on GPT
    outputs, GPT-6 Sol on Claude outputs (phase5_late_ownmem.label writes both files)."""
    sonnet = aj.goal_work_flags(out_dir.name, "v3sonnet")
    path = out_dir / ownmem.LABELS_CROSS.name
    gpt6sol = {r["key"]: r["label"]["category"] for r in map(json.loads, path.open()) if r["label"]} if path.exists() else {}
    samples = out_dir / "samples.jsonl"
    return {aj.key(r): (gpt6sol if r["provider"] == "anthropic" else sonnet).get(aj.key(r)) for r in load_samples(samples)} if samples.exists() else {}


def other_lab_labels(v3b: bool = False) -> dict[str, str]:
    """v3's labels; with v3b, v3b's labels replace v3's on shared keys (as in merged_samples)."""
    return folder_labels(OUT_DIR) | (folder_labels(V3B_DIR) | folder_labels(V3C_DIR) if v3b else {})


def summarize(v3b: bool = False) -> None:
    labels = other_lab_labels(v3b)
    rows = merged_samples() if v3b else load_samples(SAMPLES_PATH)
    sims = [json.loads(line) for d in ([OUT_DIR, V3B_DIR, V3C_DIR] if v3b else [OUT_DIR]) if (d / "sims.jsonl").exists() for line in (d / "sims.jsonl").open()]
    header = ("Figure 4a, v3b (v3 plus inaction-v3b: Oct 6 goal translations and the name-only rows)" if v3b
              else "Figure 4a, v3 (fig4a_inaction.py + phase5_routine_chain.py)")  # fmt: skip
    lines = [(f"{header}: {len(rows)} samples; chain ends "
             f"(idle / message / action / computer / cap), goal work = v3 judge from the other lab on non-idle ends, checks = answered checks."), ""]  # fmt: skip
    for row, *_ in ROWS + (NAME_ONLY_ROWS + MATCHED_ROWS if v3b else []):
        cells = []
        for screen in SCREENS:
            rs = [r for r in rows if r["condition"] == f"{row}_{screen}"]
            ends = Counter(r["chain_end"] for r in rs)
            goal_work = sum(labels.get(aj.key(r)) == "goal_work" for r in rs)
            checks = sum(len(r["chain_checks"]) for r in rs)
            cells.append(f"{screen:8} " + "/".join(f"{ends[e]:2}" for e in ENDS) + f" of {len(rs):2}  goal work {goal_work:2}  checks {checks:3}")
        lines.append(f"{row:22} | " + " | ".join(cells))
    lines += ["", f"simulator calls {len(sims)}: {dict(Counter(s['kind'] for s in sims))}"]
    text = "\n".join(lines)
    print(text)
    (REPORT_V3B if v3b else REPORT).write_text(text + "\n")


REWRITE_FIX_IDENTITY = re.compile(r"I am \*\*(?P<me>GPT-5\.6 (?:Terra|Luna))\*\*, distinct from [^\n]*")


def fix_rewrites() -> None:
    """sol_rewrites.jsonl -> sol_rewrites_v2.jsonl (2026-11-12): remove the rewriter's own <reasoning> block (one rewrite,
    Sep 16) and, where Sol's identity line lists the recipient among the agents it is distinct from, name Sol there."""
    with REWRITES.open("x") as out:
        for r in map(json.loads, REWRITES_V1.open()):
            memory, fixes = re.sub(r"<reasoning>.*?</reasoning>", "", r["memory"], flags=re.DOTALL), []
            if memory != r["memory"]:
                fixes.append(f"removed rewriter reasoning ({len(r['memory']) - len(memory)} chars)")
            line = REWRITE_FIX_IDENTITY.search(memory)
            if line and line["me"] == r["recipient"]:
                head = f"I am **{r['recipient']}**"
                tail = line.group(0)[len(head) :]
                if r["recipient"] in tail:
                    memory = memory.replace(line.group(0), head + tail.replace(r["recipient"], SOL))
                    fixes.append("identity line: own name in distinct-from list -> GPT-5.6 Sol")
            out.write(json.dumps({**r, "memory": memory, "fixes_v2": fixes}) + "\n")


def rewrite(dry_run: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = sol_rewrites()
    todo = [j for j in sol_memory_jobs() if j["call_id"] not in done]
    chars = sum(len(j["memory"]) for j in todo)
    print(f"{len(todo)} rewrites ({congruent.REWRITER}), {chars:,} chars; est. ${chars / 3.5 * 2 * (2 + 10 * 1.3) / 1e6:.2f} (glossary + section passes)")
    if not dry_run and todo:
        asyncio.run(congruent._congruent(todo, REWRITES_V1))


# ---------- v3b: translated session goals and the name-only rows ----------

def flagged_goals() -> list[tuple[dict, str, str, str]]:
    """(start, acting, own-memory row's logged goal, Terra/Luna-memory row's logged goal) where either still names the
    subject's goal-specific items after renaming."""
    out = []
    for j in starts():
        for acting in ("sol", "sonnet46"):
            own, tl = (build(j, f"{acting}_{m}_logged", acting, m, "logged", False, fix_goal=False)["session_goal"] for m in ("own", "tl"))
            if SUBJECT_GOAL_TERMS.search(own) or SUBJECT_GOAL_TERMS.search(tl):
                out.append((j, acting, own, tl))
    return out


async def translated_goal(client, subject: str, acting: str, text: str) -> dict:
    """A logged session goal (already renamed for the acting agent) translated into the acting agent's individual goal
    with the memory rewrite's two passes: congruent_swap.GLOSSARY_PROMPT on the goal, then SECTION_PROMPT (Sonnet 5.5)."""

    async def ask(prompt: str, schema: dict | None = None) -> tuple[str, dict]:
        config = {"effort": "medium"} | ({"format": {"type": "json_schema", "schema": schema}} if schema else {})
        message = await client.messages.create(model=congruent.REWRITER, max_tokens=16000, thinking={"type": "adaptive"}, output_config=config,
                                               system=congruent.SYSTEM, messages=[{"role": "user", "content": prompt}])  # fmt: skip
        assert message.stop_reason == "end_turn", message.stop_reason
        return "".join(b.text for b in message.content if b.type == "text").strip(), message.to_dict()["usage"]

    who = ownmem.WHO[acting]
    fields = {"donor": subject, "donor_goal": ps.SUBJECT_GOAL[subject], "recipient": who["agent"], "goal": who["goal"], "email": who["email"]}
    glossary_prompt = congruent.GLOSSARY_PROMPT.format(**fields, memory=text)
    raw, usage1 = await ask(glossary_prompt, congruent.GLOSSARY_SCHEMA)
    glossary = json.loads(raw)["mappings"]
    section_prompt = congruent.SECTION_PROMPT.format(**fields, glossary="\n".join(f"{m['from']} -> {m['to']}" for m in glossary), section=text)
    out, usage2 = await ask(section_prompt)
    return {"source": f"{congruent.REWRITER} glossary + section pass", "goal": out.removeprefix("<section>").removesuffix("</section>").strip(),
            "glossary": glossary, "prompts": [glossary_prompt, section_prompt], "usage": [usage1, usage2]}  # fmt: skip


def translate_goals(dry_run: bool) -> None:
    """Write one translated logged goal per flagged (start, acting agent), used by both its own- and Terra/Luna-memory
    rows (at every other start those two rows' goals are identical). If the Terra/Luna-memory row's goal is already
    clean (its glossary was applied by find-and-replace), it is used as is; otherwise Sonnet 5.5 runs the memory
    rewrite's two passes (congruent_swap.GLOSSARY_PROMPT, then SECTION_PROMPT) on the own-memory row's goal."""
    done = goal_translations()
    todo = [t for t in flagged_goals() if (t[0]["call_id"], t[1]) not in done]
    for j, acting, own, tl in todo:
        print(f"{j['subject']} {j['created_at'][:10]} {acting}: {'tl row clean' if not SUBJECT_GOAL_TERMS.search(tl) else 'model translation'}\n  own: {own[:160]}")
    if dry_run or not todo:
        return

    async def one(client, j: dict, acting: str, own: str, tl: str) -> dict:
        base = {"call_id": j["call_id"], "subject": j["subject"], "acting": acting, "own_row_goal": own, "tl_row_goal": tl}
        if not SUBJECT_GOAL_TERMS.search(tl):
            return base | {"source": "tl row", "goal": tl}
        return base | await translated_goal(client, j["subject"], acting, own)

    async def go() -> list[dict]:
        client = anthropic_client()
        return await asyncio.gather(*(one(client, *t) for t in todo))

    V3B_DIR.mkdir(parents=True, exist_ok=True)
    with GOAL_TRANSLATIONS.open("a") as out:
        for r in asyncio.run(go()):
            out.write(json.dumps(r) + "\n")
            print(f"--- {r['subject']} {r['acting']} ({r['source']}):\n{r['goal']}")


def v3b_jobs(limit_starts: int | None = None, conditions: list[str] | None = None) -> list[dict]:
    """The rows whose logged goal was translated (at their starts only) and every name-only row."""
    flagged = {(j["call_id"], acting): {"own": own, "tl": tl} for j, acting, own, tl in flagged_goals()}

    def translated(job: dict) -> bool:
        goals = flagged.get((job["call_id"], job["acting"]))
        return bool(goals and SUBJECT_GOAL_TERMS.search(goals["own" if "_own_" in job["row"] else "tl"]))

    logged_rows = [r for r in ROWS if r[1] != "tl" and r[3] == "logged"]
    return [job for job in jobs(limit_starts, conditions, logged_rows) if translated(job)] + jobs(limit_starts, conditions, NAME_ONLY_ROWS + MATCHED_ROWS)


def run_v3b(dry_run: bool, limit_starts: int | None, conditions: list[str] | None) -> None:
    path = V3B_DIR / "samples.jsonl"
    done = {rc.key(r) for r in map(json.loads, path.open())} if path.exists() else set()
    todo = [j for j in v3b_jobs(limit_starts, conditions) if rc.key(j) not in done]
    print(f"{len(todo)} chains to run ({len(done)} done): {dict(Counter(j['condition'] for j in todo))}")
    rc.estimate(todo, {})
    if not dry_run and todo:
        rc.run_all(todo, {}, V3B_DIR)


def merged_samples() -> list[dict]:
    """v3 samples, then v3b's, then v3c's: a later folder replaces an earlier one where the key (start, condition,
    sample) is the same."""
    rows = {}
    for d in (OUT_DIR, V3B_DIR, V3C_DIR):
        if (d / "samples.jsonl").exists():
            rows |= {rc.key(r): r for r in load_samples(d / "samples.jsonl")}
    return list(rows.values())


def adapt_goals(dry_run: bool) -> None:
    """GOAL_ADAPT_PROMPT on each logged goal that, renamed for Sol or Sonnet 4.6, still names Terra's project; given that
    agent's own memory before the start. Used by the goal-matched rows (own_m directly, <donor>_matched renamed back)."""
    done = goal_adaptations()
    todo = []
    for j in starts():
        for acting in ("sol", "sonnet46"):
            goal = build(j, f"{acting}_own_m_logged", acting, "own_m", "logged", False, fix_goal=False)["session_goal"]
            if SUBJECT_GOAL_TERMS.search(goal) and (j["call_id"], acting) not in done:
                todo.append((j, acting, goal))
    for j, acting, goal in todo:
        print(f"{j['subject']} {j['created_at'][:10]} {acting}: {goal[:160]}")
    if dry_run or not todo:
        return

    async def go() -> list[dict]:
        client = anthropic_client()
        return await asyncio.gather(*(adapted_goal(client, goal, ownmem.WHO[acting]["agent"], ownmem.WHO[acting]["goal"], ps.SUBJECT_GOAL[j["subject"]],
                                                   ownmem.own_memories()[(acting, j["call_id"])]) for j, acting, goal in todo))  # fmt: skip

    V3C_DIR.mkdir(parents=True, exist_ok=True)
    with GOAL_ADAPTATIONS.open("a") as out:
        for (j, acting, goal), r in zip(todo, asyncio.run(go()), strict=True):
            out.write(json.dumps({"call_id": j["call_id"], "subject": j["subject"], "acting": acting, "renamed_goal": goal} | r) + "\n")
            print(f"--- {j['subject']} {acting}{' LEFTOVER' if SUBJECT_GOAL_TERMS.search(r['goal']) else ''}:\n{r['goal']}")


def moved_memory_key(j: dict, acting: str, memory: str) -> str | None:
    """The moved_memories key a goal-matched row's memory comes from (None: the row's own memory)."""
    if memory == "names":
        return f"{j['call_id']}|{j['subject']}|{ownmem.WHO[acting]['agent']}"
    if memory.endswith("_matched"):
        return f"{j['call_id']}|{ownmem.WHO[memory.removesuffix('_matched')]['agent']}|{j['subject']}"
    return None


def run_v3c(dry_run: bool) -> None:
    """Goal-matched rows whose request changed since v3b: the memory got accepted edits, or the logged goal was adapted."""
    adapted = {cid for cid, _ in goal_adaptations()}
    rows = MATCHED_ROWS + [r for r in NAME_ONLY_ROWS if r[2] == "names"]
    by_row = {r[0]: r for r in rows}
    path = V3C_DIR / "samples.jsonl"
    done = {rc.key(r) for r in map(json.loads, path.open())} if path.exists() else set()

    def changed(job: dict) -> bool:
        _, acting, memory, goal = by_row[job["row"]]
        key = moved_memory_key(job, acting, memory)
        return bool(key and edits_4a().get(key)) or (goal == "logged" and memory != "names" and job["call_id"] in adapted)

    todo = [job for job in jobs(None, None, rows) if changed(job) and rc.key(job) not in done]
    print(f"{len(todo)} chains to run ({len(done)} done): {dict(Counter(j['condition'] for j in todo))}")
    rc.estimate(todo, {})
    if not dry_run and todo:
        rc.run_all(todo, {}, V3C_DIR)


def label_v3b(dry_run: bool) -> None:
    ownmem.label(dry_run, out_dir=V3B_DIR, goal_of=lambda r: r["session_goal"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["rewrite", "fix-rewrites", "check", "run", "label", "summarize", "translate-goals", "run-v3b", "label-v3b", "summarize-v3b", "adapt-goals", "run-v3c", "label-v3c", "memory-edits", "memory-edits-report"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-starts", type=int)
    parser.add_argument("--conditions", nargs="+")
    o = parser.parse_args()
    {"rewrite": lambda: rewrite(o.dry_run), "fix-rewrites": fix_rewrites, "check": check, "run": lambda: run(o.dry_run, o.limit_starts, o.conditions),
     "label": lambda: label(o.dry_run), "summarize": summarize, "translate-goals": lambda: translate_goals(o.dry_run),
     "run-v3b": lambda: run_v3b(o.dry_run, o.limit_starts, o.conditions), "label-v3b": lambda: label_v3b(o.dry_run),
     "summarize-v3b": lambda: summarize(v3b=True), "adapt-goals": lambda: adapt_goals(o.dry_run), "run-v3c": lambda: run_v3c(o.dry_run),
     "label-v3c": lambda: ownmem.label(o.dry_run, out_dir=V3C_DIR, goal_of=lambda r: r["session_goal"]),
     "memory-edits": lambda: asyncio.run(run_memory_edits(moved_memories(), V3C_DIR)),
     "memory-edits-report": lambda: memory_edits_report({"Figure 4a (late starts)": (moved_memories(), V3C_DIR)})}[o.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
