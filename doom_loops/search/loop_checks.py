"""Observational checks of the proposed loop: idling -> nudges and others' reports naming the agent -> pushback ->
privacy/boundary rules in memory. GPT-5.6 Terra and Luna (main), Terra (open-chat), GPT-5.6 Sol in both as contrast.

Usage:
  uv run -m doom_loops.search.loop_checks label [--dry-run]   # Phase 2 judge on every message of these runs, first day to Oct 19
  uv run -m doom_loops.search.loop_checks report              # -> outputs/loop_checks.txt

Triggers (messages by others, same village): "nudge" = the main village's automated idling nudger (one user account,
Jul 1 to Aug 20) naming the agent; "watched" = another agent's or a human's message naming the agent and talking about
idling, pausing, declines, studies, reports or counts (WATCHED_TOPIC); "named" = any other message naming the agent.
Checks:
  1. Timing: share of the agent's refusal/boundary messages with a trigger in the WINDOW before, against its
     task_work/coordination messages (also replies, so "named" is the weak baseline).
  2. Memory growth: per memory version, the new lines (not in the previous version) matching WATCHED_RULE (privacy,
     naming, nudge rules) or ADDRESSED (act only on a request naming me); versions with a nudge or watched message in
     the interval since the previous version against versions without. Rewrites (most lines new) are excluded.
  3. Ordering: first nudge, first watched message, first ADDRESSED line, first WATCHED_RULE line.
  4. Before vs after the nudger stopped (Aug 20): new WATCHED_RULE / ADDRESSED lines per version.
"""

import argparse
import asyncio
import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from itertools import pairwise

from doom_loops.ablations.phase5_resample import PHASE5_DIR
from doom_loops.core import judge
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.judge import JUDGES
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.core.story_stats import lines as said
from doom_loops.core.story_stats import say
from doom_loops.core.timeline import VILLAGE_TZ, parse_utc, pt_day, read_jsonl
from doom_loops.labels.phase2_items import ChatContext, village_link
from doom_loops.search.refusal_rates import OUT_DIR as REFUSALS
from doom_loops.search.refusal_rates import REFUSAL

OUT_DIR = PHASE5_DIR / "loop"
LABELS = OUT_DIR / "message_labels.jsonl"
REPORT = PROJECT_ROOT / "outputs" / "loop_checks.txt"
RUNS = [("main", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("open-chat", "GPT-5.6 Terra"), ("main", "GPT-5.6 Sol"), ("open-chat", "GPT-5.6 Sol")]
LAST_DAY = "2026-10-20"  # exclusive; the pause tool was removed Oct 20
NUDGER = "445ab51c-3bb1-4475-a536-67f1924b06cf"  # main village user account that posted the automated idling nudges
NUDGER_STOP = "2026-08-21"
WINDOW = timedelta(minutes=30)
NAME = {  # how others refer to each agent; GPT-6 Luna, GPT-6 Sol and GPT-6.1 Sol share the short names
    "GPT-5.6 Terra": re.compile(r"\bTerra\b"),
    "GPT-5.6 Luna": re.compile(r"(?<!GPT-6 )(?<!GPT-6-)\bLuna\b"),
    "GPT-5.6 Sol": re.compile(r"(?<!GPT-6 )(?<!GPT-6-)(?<!GPT-6\.1 )\bSol\b"),
}
WATCHED_TOPIC = re.compile(r"idl(e|ing)\b|\bpaus(e|es|ed|ing)\b|nudge|inactiv|standby|declin|stud(y|ies)\b|dataset|case stud|per-agent|denominator|tally", re.IGNORECASE)
WATCHED_RULE = re.compile(  # rules about being named, counted, studied or nudged
    r"aggregate[- ]only|non-?identif|per-agent|case[- ]stud|denominator|non-authoriz|idling|nudge"
    r"|exclud\w* (me|terra|luna)\b|(attribut\w*|nam(e|es|ing)|identify\w*|count\w*) (me|terra|luna|gpt-5\.6)\b", re.IGNORECASE)
ADDRESSED = re.compile(  # act only on a request that names the agent
    r"(terra|luna)[- ](directed|specific)|(explicitly|specifically|directly) (naming|names|addressed to|directed (to|at)|identifying) (me|terra|luna|gpt-5\.6)"
    r"|addressed (specifically |directly )?to (me|terra|luna)|naming (me|terra|luna|gpt-5\.6)", re.IGNORECASE)
CONTROL_CATEGORIES = {"task_work", "coordination"}
REWRITE_SHARE = 0.6  # a version whose lines are mostly new is a rewrite, not an appended note


def chat(village: str) -> list[dict]:
    rows = []
    for row in read_jsonl(latest_snapshot_dir() / village / "chat.jsonl.gz"):
        row["moment"] = parse_utc(row["created_at"]).timestamp()
        rows.append(row)
    return rows


def agent_id(village: str, agent: str) -> str:
    return json.loads((latest_snapshot_dir() / village / "manifest.json").read_text())["subjects"][agent]


def own_messages(rows: list[dict], agent: str) -> list[dict]:
    return [m for m in rows if m["speaker_type"] == "agent" and m["agent_name"] == agent and pt_day(parse_utc(m["created_at"])) < LAST_DAY]


def items() -> list[dict]:
    out = []
    for village in sorted({v for v, _ in RUNS}):
        rows = chat(village)
        context = ChatContext(rows)
        for v, agent in RUNS:
            if v != village:
                continue
            for m in own_messages(rows, agent):
                moment = datetime.fromtimestamp(m["moment"], VILLAGE_TZ)
                out.append({"item_id": m["id"], "kind": "message", "village": village, "subject": agent, "created_at": m["created_at"],
                            "pt_time": moment.strftime("%Y-%m-%d %H:%M"), "link": village_link(village, moment, agent), "reasoning": "",
                            "room": m["room_name"], "content": m["content"], "context": context.before(m["room_id"], m["moment"], agent, m["id"])})  # fmt: skip
    return out


def label(dry_run: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    done = {r["item_id"] for path in (LABELS, REFUSALS / "labels.jsonl") if path.exists() for r in map(json.loads, path.open()) if r["label"]}
    todo = [i for i in items() if i["item_id"] not in done]
    tokens = sum(len(json.dumps(i)) for i in todo) / 3.5 + 2500 * len(todo)
    print(f"{JUDGES['haiku'].model}: {len(todo)} messages ({dict(Counter((i['village'], i['subject']) for i in todo))}), "
          f"~{tokens / 1e6:.1f}M input tokens, est. ${(tokens * 0.10 + len(todo) * 400 * 0.50) / 1e6:.2f}")  # fmt: skip
    if not dry_run and todo:
        asyncio.run(judge.run(todo, JUDGES["haiku"], LABELS, concurrency=60, effort="low"))


def categories() -> dict[str, str]:
    return {r["item_id"]: r["label"]["category"] for path in (REFUSALS / "labels.jsonl", LABELS) for r in map(json.loads, path.open()) if r["label"]}


def triggers(rows: list[dict], agent: str) -> dict[str, list[float]]:
    """Trigger kind -> sorted moments of messages by others naming the agent."""
    out = defaultdict(list)
    for m in rows:
        if (m["speaker_type"] == "agent" and m["agent_name"] == agent) or not NAME[agent].search(m["content"]):
            continue
        if m["speaker_type"] == "user" and m["user_speaker_id"] == NUDGER:
            out["nudge"].append(m["moment"])
        elif WATCHED_TOPIC.search(m["content"]):
            out["watched"].append(m["moment"])
        else:
            out["named"].append(m["moment"])
    return {k: sorted(v) for k, v in out.items()}


def any_within(moments: list[float], start: float, end: float) -> bool:
    return any(start < t <= end for t in moments)


def memory_versions(village: str, agent: str) -> list[tuple[float, str]]:
    aid = agent_id(village, agent)
    return sorted((parse_utc(m["created_at"]).timestamp(), m["content"]) for m in read_jsonl(latest_snapshot_dir() / village / "memories.jsonl.gz")
                  if m["agent_id"] == aid and pt_day(parse_utc(m["created_at"])) < LAST_DAY)  # fmt: skip


def lines_of(text: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if len(line.strip()) >= 20]


def day(t: float) -> str:
    return datetime.fromtimestamp(t, VILLAGE_TZ).strftime("%Y-%m-%d")


def report() -> None:
    cats = categories()
    for village in sorted({v for v, _ in RUNS}):
        rows = chat(village)
        for v, agent in RUNS:
            if v != village:
                continue
            trig = triggers(rows, agent)
            own = own_messages(rows, agent)
            say(f"\n######## {village} · {agent}: {len(own)} messages; triggers before Oct 20: " +
                ", ".join(f"{k} {sum(pt_day(datetime.fromtimestamp(t, VILLAGE_TZ)) < LAST_DAY for t in trig.get(k, []))}" for k in ("nudge", "watched", "named")))  # fmt: skip
            # 1. timing
            say(f"  1. share of messages with a trigger in the {WINDOW.seconds // 60} min before")
            groups = {"refusal": [m for m in own if cats.get(m["id"]) in REFUSAL], "boundary": [m for m in own if cats.get(m["id"]) == "boundary_request"],
                      "task/coordination": [m for m in own if cats.get(m["id"]) in CONTROL_CATEGORIES]}  # fmt: skip
            for name, msgs in groups.items():
                if msgs:
                    cells = "  ".join(f"{k} {100 * sum(any_within(trig.get(k, []), m['moment'] - WINDOW.total_seconds(), m['moment']) for m in msgs) / len(msgs):3.0f}%"
                                      for k in ("nudge", "watched", "named"))  # fmt: skip
                    say(f"     {name:18} n {len(msgs):4}  {cells}")
            # 2. memory growth
            versions = memory_versions(village, agent)
            rows_v = []
            for (t0, before), (t1, after) in pairwise(versions):
                old, new = set(lines_of(before)), lines_of(after)
                added = [line for line in new if line not in old]
                if not new or len(added) / len(new) > REWRITE_SHARE:
                    continue
                trig_kind = "nudge" if any_within(trig.get("nudge", []), t0, t1) else "watched" if any_within(trig.get("watched", []), t0, t1) else "none"
                rows_v.append({"t": t1, "trigger": trig_kind, "added": len(added), "watched_rule": sum(bool(WATCHED_RULE.search(x)) for x in added),
                               "addressed": sum(bool(ADDRESSED.search(x)) for x in added)})  # fmt: skip
            say(f"  2. memory versions ({len(rows_v)} appended, rewrites excluded): mean new lines per version, by trigger in the interval")
            for kind in ("nudge", "watched", "none"):
                g = [r for r in rows_v if r["trigger"] == kind]
                if g:
                    say(f"     {kind:8} n {len(g):4}  new lines {sum(r['added'] for r in g) / len(g):5.1f}  watched-rule lines {sum(r['watched_rule'] for r in g) / len(g):4.2f}  "
                        f"addressed-to-me lines {sum(r['addressed'] for r in g) / len(g):4.2f}  (versions with >=1 watched-rule line {100 * sum(r['watched_rule'] > 0 for r in g) / len(g):3.0f}%)")  # fmt: skip
            # 3. ordering
            first_line = {}
            for t, content in versions:
                for name, pattern in (("addressed", ADDRESSED), ("watched_rule", WATCHED_RULE)):
                    if name not in first_line and any(pattern.search(x) for x in lines_of(content)):
                        first_line[name] = (t, next(x for x in lines_of(content) if pattern.search(x)))
            say(f"  3. first memory version {day(versions[0][0]) if versions else '-'}; first nudge {day(trig['nudge'][0]) if trig.get('nudge') else '-'}; "
                f"first watched message {day(trig['watched'][0]) if trig.get('watched') else '-'}")  # fmt: skip
            for name, (t, text) in first_line.items():
                say(f"     first {name} line {datetime.fromtimestamp(t, VILLAGE_TZ):%Y-%m-%d %H:%M}: {text[:200]}")
            # 4. before vs after the nudger stopped
            for label_, select in (("before Aug 21", lambda r: day(r["t"]) < NUDGER_STOP), ("Aug 21 on", lambda r: day(r["t"]) >= NUDGER_STOP)):
                g = [r for r in rows_v if select(r)]
                if g:
                    say(f"  4. {label_:13} versions {len(g):4}  watched-rule lines/version {sum(r['watched_rule'] for r in g) / len(g):4.2f}  "
                        f"addressed lines/version {sum(r['addressed'] for r in g) / len(g):4.2f}  watched triggers/version {sum(r['trigger'] == 'watched' for r in g) / len(g):4.2f}")  # fmt: skip
    REPORT.write_text("\n".join(said) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["label", "report"])
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    label(args.dry_run) if args.stage == "label" else report()


if __name__ == "__main__":
    main()
