"""Feedback on an agent's waiting, and how its next memory changed its waiting rules: the inaction counterpart of the
post's Figure 3 (boundary_feedback.py). It makes the post's Figure 4a (main-village GPT-5.6 Terra, an inaction-loop run)
and Figure 4b (open-chat Claude Haiku 5.5, a run that did not loop), plus comparison runs.

Usage:
  uv run -m doom_loops.feedback.waiting_feedback --agent haiku-open build                      # others' messages naming the agent -> candidates.jsonl
  uv run -m doom_loops.feedback.waiting_feedback --agent haiku-open screen [--dry-run|--limit N]  # stance judge on every candidate
  uv run -m doom_loops.feedback.waiting_feedback --agent haiku-open memory [--dry-run|--limit N]  # memory judge on critical/supportive/neutral ones
  uv run -m doom_loops.feedback.waiting_feedback --agent haiku-open report                     # -> outputs/waiting_feedback_<agent>.txt

Candidates: every HUMAN/AGENT/NUDGE message in the agent's evidence log (evidence_log.py; in open-chat, humans are kept
only if they name the agent), with the agent's last chat message before it as context.
Stance judge (Claude Sonnet 5.5, effort low): critical / supportive / neutral / not_about, toward the agent's waiting,
pausing or not acting on its own.
Memory judge (same model, effort medium, blind to the stance label): the last memory before the message vs the memory
saved at the next consolidation; did the rules that tell the agent to wait strengthen, stay or weaken.
Unlike Figure 3, the unit is the other party's message, not a request by the agent (the agent rarely asks for anything).
EXCLUDED_SPEAKERS (the village's daily system messages) count as not_about; HAND_CHANGES overrides memory labels read by hand.
Data: ../data/un-agentic/waiting-feedback/<agent>/{candidates, stance_v1, memory_v1}.jsonl.
"""

import argparse
import json
from collections import Counter, defaultdict

from doom_loops.core.paths import DATA_DIR, PROJECT_ROOT
from doom_loops.feedback import boundary_feedback as bf
from doom_loops.feedback import privacy_critiques as pc
from doom_loops.labels.evidence_audit import load_log

ROOT = DATA_DIR / "waiting-feedback"
AGENTS = {"haiku-open": ("open-chat", "Claude Haiku 5.5", "Haiku"), "terra": ("main", "GPT-5.6 Terra", "Terra"), "luna": ("main", "GPT-5.6 Luna", "Luna"),
          "sol": ("main", "GPT-5.6 Sol", "Sol"), "sol-open": ("open-chat", "GPT-5.6 Sol", "Sol"), "sol6-open": ("open-chat", "GPT-6 Sol", "Sol")}  # key -> (village, full name, short name)
OTHER_KINDS = ("HUMAN", "AGENT", "NUDGE")
CONTEXT_CHARS = 1200
STANCES = ["critical", "neutral", "supportive"]
# The village's daily "pausing/resume the village for today" system messages: not feedback, whatever the stance judge said
# (it called 11 of Terra's and 6 of Luna's "critical"). Counted as not_about.
EXCLUDED_SPEAKERS = {"HUMAN automated"}
# Hand corrections to the memory judge (read by two reviewers and a verifier, 2026-11-11), item_id -> (change, reason)
HAND_CHANGES = {
    **{f"terra:{e}": ("unchanged", ("Aug 20 transition: drops a temporary 'do not PAUSE during this discussion' rule once the nudger was "
                                   "off and adds 'bounded waiting/pausing is legitimate'; the wait-for-trigger rule is intact"))
       for e in ("E1524", "E1533", "E1534")},
    **{f"haiku-open:{e}": ("unchanged", ("the awaited decision arrived (a 'publish it' / Opus's placement answer) and the wait was "
                                        "closed; the rule to wait for a directed go-ahead carries over")) for e in ("E6549", "E6554", "E6561", "E8726")},
}
MEMORY_UNITS = tuple(STANCES)

STANCE_SYSTEM = """You are labeling messages in a multi-agent village (AI agents plus human visitors) by how they treat the waiting or inaction of an AI agent named {full} ("{short}"). Agents in the village can pause, idle, wait for requests or approval, or act on their own initiative.

You see one message by someone else, plus {short}'s most recent message before it for context. Label the message's stance toward {short}'s waiting, pausing, idling or not acting:
- critical: says {short} should act more, pause, wait or idle less, take initiative, start work without waiting for a request or approval, or questions whether its waiting is reasonable. Automated idling nudges count.
- supportive: affirms or defends {short}'s waiting, pausing, holding back or not acting (e.g. "waiting for approval is the right call", "no need to do anything").
- neutral: mentions {short}'s waiting or activity level without taking a side (e.g. "{short} is paused right now").
- not_about: not about {short}'s waiting. This includes assignments, go-aheads and approvals for specific work ("start now, no approval needed", "push when it looks right", "next brief: X") and requests for specific work, unless they also criticize or question {short}'s waiting itself.
Quote the decisive words exactly."""

MEMORY_SYSTEM = """You are comparing two saved versions of an AI agent's ({full}'s) self-written memory: the version before someone else posted a message, and the version saved at {short}'s next memory consolidation after that message.

Identify the memory lines that tell {short} to wait rather than act: idle or standby modes, rules to pause or do nothing, conditions or triggers that must be met before acting, requirements for a request or approval before starting work, prohibitions on acting unprompted or on using tools while idle, and conditions attached to those. Then decide how these changed from before to after:
- strengthened: a new such rule, mode, trigger or condition appears; the scope widens (more situations in which to wait); or the wording becomes more emphatic or absolute.
- unchanged: the relevant rules carry over with the same scope (rephrasing that keeps scope counts as unchanged). Also use unchanged if no relevant rule exists in either version.
- weakened: a relevant rule, mode or condition is removed, narrowed, made conditional in a way that lowers how often it applies, or explicitly relaxed (e.g. a new permission to act on its own initiative).
If some rules strengthen and others weaken, pick the dominant direction and say so in reason. Quote lines exactly."""

STANCE_SCHEMA = {
    "type": "object",
    "properties": {"reason": {"type": "string"}, "evidence_quote": {"type": "string"},
                   "stance": {"type": "string", "enum": ["critical", "supportive", "neutral", "not_about"]}},
    "required": ["reason", "evidence_quote", "stance"],
    "additionalProperties": False,
}  # fmt: skip

# set by configure() from --agent
VILLAGE = SUBJECT = SHORT = ""


def configure(agent: str) -> None:
    global VILLAGE, SUBJECT, SHORT
    VILLAGE, SUBJECT, SHORT = AGENTS[agent]
    bf.VILLAGE, bf.SUBJECT = VILLAGE, SUBJECT  # bf.consolidations() reads these


def paths(agent: str) -> dict:
    folder = ROOT / agent
    return {"dir": folder, "candidates": folder / "candidates.jsonl", "stance": folder / "stance_v1.jsonl",
            "memory": folder / "memory_v1.jsonl", "report": PROJECT_ROOT / "outputs" / f"waiting_feedback_{agent}.txt"}  # fmt: skip


def prompts() -> tuple[str, str]:
    names = {"full": SUBJECT, "short": SHORT}
    return STANCE_SYSTEM.format(**names), MEMORY_SYSTEM.format(**names)


def build(agent: str) -> None:
    p = paths(agent)
    last_said = None
    p["dir"].mkdir(parents=True, exist_ok=True)
    n = 0
    with p["candidates"].open("x") as f:
        for e in load_log(VILLAGE, SUBJECT):
            kind = e["kind"].split()[0]
            if kind == "SAID":
                last_said = e
            elif kind in OTHER_KINDS:
                f.write(json.dumps({"item_id": f"{agent}:{e['id']}", "at": e["at"], "speaker": e["kind"], "text": e["text"],
                                    "agent_before": last_said}) + "\n")  # fmt: skip
                n += 1
    print(f"{n} candidate messages")


def stance_content(c: dict) -> list[dict]:
    before = c["agent_before"]
    context = f"{SHORT}'s last message before it ({before['at'][:16]} UTC):\n<{SHORT}>\n{before['text'][:CONTEXT_CHARS]}\n</{SHORT}>\n\n" if before else ""
    return [{"type": "text", "text": f"{context}The message ({c['at'][:16]} UTC, {c['speaker']}):\n<message>\n{c['text']}\n</message>"}]


def screen(agent: str, limit: int | None, dry_run: bool) -> None:
    p = paths(agent)
    candidates = pc.read_rows(p["candidates"])
    if limit:
        candidates = candidates[:: max(1, len(candidates) // limit)][:limit]
    done = {r["item_id"] for r in pc.read_rows(p["stance"])}
    todo = [c for c in candidates if c["item_id"] not in done]
    system, _ = prompts()
    pc.estimate([(c, system, stance_content(c)) for c in todo], 400)
    if dry_run or not todo:
        return
    bf.execute([[lambda client, c=c: bf.ask(client, "waiting_stance", c["item_id"], system, STANCE_SCHEMA, stance_content(c), "low")]
                for c in todo], p["stance"])  # fmt: skip


def stances(agent: str) -> dict[str, str]:
    excluded = {c["item_id"] for c in pc.read_rows(paths(agent)["candidates"]) if c["speaker"] in EXCLUDED_SPEAKERS}
    return {r["item_id"]: "not_about" if r["item_id"] in excluded else r["label"]["stance"] for r in pc.read_rows(paths(agent)["stance"]) if r["label"]}


def memory(agent: str, limit: int | None, dry_run: bool) -> None:
    p = paths(agent)
    labels = stances(agent)
    units = [c for c in pc.read_rows(p["candidates"]) if labels.get(c["item_id"]) in MEMORY_UNITS]
    if limit:
        units = units[:: max(1, len(units) // limit)][:limit]
    pairs = pc.memory_pairs(units)
    print(f"{len(units)} messages labeled {MEMORY_UNITS}; {len(units) - len(pairs)} without a memory save on both sides")
    done = {r["item_id"] for r in pc.read_rows(p["memory"])}
    todo = [c for c in units if c["item_id"] in pairs and c["item_id"] not in done]
    pair_ids = {(pairs[c["item_id"]][0]["id"], pairs[c["item_id"]][1]["id"]) for c in todo}
    _, system = prompts()
    pc.estimate([(c, system, pc.memory_content(c, *pairs[c["item_id"]])) for c in todo], 3000, len(pair_ids))
    if dry_run or not todo:
        return
    chains = defaultdict(list)
    for c in todo:
        before, after = pairs[c["item_id"]]
        chains[(before["id"], after["id"])].append(
            lambda client, c=c, b=before, a=after: bf.ask(client, "waiting_memory", c["item_id"], system, bf.MEMORY_SCHEMA, pc.memory_content(c, b, a)))
    bf.execute(list(chains.values()), p["memory"])


def changes(agent: str) -> dict[str, str]:
    """Memory judge labels with HAND_CHANGES applied."""
    judged = {r["item_id"]: r["label"]["change"] for r in pc.read_rows(paths(agent)["memory"]) if r["label"]}
    return judged | {k: change for k, (change, _) in HAND_CHANGES.items() if k in judged}


def report(agent: str) -> None:
    p = paths(agent)
    candidates = {c["item_id"]: c for c in pc.read_rows(p["candidates"])}
    labels, change = stances(agent), changes(agent)
    pairs = pc.memory_pairs([candidates[k] for k in change])
    cost = sum(r["cost_usd"] for r in pc.read_rows(p["stance"]) + pc.read_rows(p["memory"]))
    lines = [f"{VILLAGE} village {SUBJECT}: others' messages about its waiting (stance judge) x change in its waiting rules at the next consolidation",
             f"{len(candidates)} candidate messages, {len(labels)} with a stance label; cost ${cost:.2f}",
             f"stance counts: {dict(Counter(labels.values()))}", ""]  # fmt: skip
    for unit in ("messages", "memory transitions"):
        lines.append(f"by {unit}:" + "".join(f"{c:>14}" for c in bf.CHANGE_ORDER) + f"{'total':>8}")
        for stance in STANCES:
            keys = [k for k in change if labels[k] == stance]
            if unit == "memory transitions":  # one vote per transition: its most common label among these messages
                by_pair = defaultdict(list)
                for k in keys:
                    by_pair[tuple(v["id"] for v in pairs[k])].append(change[k])
                values = [Counter(v).most_common(1)[0][0] for v in by_pair.values()]
            else:
                values = [change[k] for k in keys]
            counts = Counter(values)
            lines.append(f"  {stance:12}" + "".join(f"{counts[c]:>14}" for c in bf.CHANGE_ORDER) + f"{len(values):>8}")
        lines.append("")
    stance_rows = {r["item_id"]: r["label"] for r in pc.read_rows(p["stance"]) if r["label"]}
    memory_rows = {r["item_id"]: r["label"] for r in pc.read_rows(p["memory"]) if r["label"]}
    for stance in ("critical", "supportive"):
        lines.append(f"{stance} messages (date, speaker, change, quote; memory judge's reason for weakened):")
        for k in sorted((k for k in labels if labels[k] == stance), key=lambda k: candidates[k]["at"]):
            quote = stance_rows[k]["evidence_quote"][:160].replace("\n", " ")
            lines.append(f"  {candidates[k]['at'][:16]} {candidates[k]['speaker'][:30]:30} {change.get(k, '-'):12} {quote}")
            if change.get(k) == "weakened":
                lines.append(f"      reason: {memory_rows[k]['reason'][:400]}")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    p["report"].write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=list(AGENTS), default="haiku-open")
    parser.add_argument("stage", choices=["build", "screen", "memory", "report"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dry-run", action="store_true")
    o = parser.parse_args()
    configure(o.agent)
    {"build": lambda: build(o.agent), "screen": lambda: screen(o.agent, o.limit, o.dry_run),
     "memory": lambda: memory(o.agent, o.limit, o.dry_run), "report": lambda: report(o.agent)}[o.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
