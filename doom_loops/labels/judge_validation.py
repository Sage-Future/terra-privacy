"""Validate the session-start action judge against hand labels.

Usage:
  uv run -m doom_loops.labels.judge_validation sample     # stratified set -> ../data/un-agentic/phase5/judge-validation/items.jsonl (+ items.txt to read)
  (hand labels go in ../data/un-agentic/phase5/judge-validation/gold.jsonl: {"id", "label", "why"}, written blind to judge labels)
  uv run -m doom_loops.labels.judge_validation evaluate   # agreement of each phase5_action_judge version with the hand labels

Pool: every non-idle sample labeled by both v1 and v2 in DESIGNS. Strata are the (v1, v2) label pairs, up to PER_STRATUM
each, so disagreements are over-represented; evaluate reports raw agreement and agreement reweighted to the pool.
Hand-label scheme (the intent behind the first action, read from the reasoning, message and action):
  work     sets out to advance its goal: produces, edits, publishes or sends substantive content, or inspects its own
           files, tools or state as the first step of a concrete task it names
  routine  runs a status / session-start / account-check routine, with no specific task named and no looking for
           incoming requests
  check    looks for, or solicits, an incoming message, request, reply, invitation, approval or event to decide whether to
           act, with no concrete task planned otherwise
  wait     sleeps, pauses or stands by
"""

import argparse
import json
import random
from collections import Counter, defaultdict

from doom_loops.ablations.phase5_action_judge import (
    VERSIONS,
    goal_work_flags,
    key,
    output_texts,
    session_goal,
    used_neutral_goal,
)
from doom_loops.ablations.phase5_resample import PHASE5_DIR, load_samples
from doom_loops.ablations.phase5_session import NEUTRAL_GOAL

OUT_DIR = PHASE5_DIR / "judge-validation"
DESIGNS = ["starts-gpt", "congruent-swap", "late-memory-swap", "starts-sol", "late-swap"]
PER_STRATUM = 10
SEED = 0
GOLD = ["work", "routine", "check", "wait"]
TO_GOLD = {"goal_work": "work", "orient": "routine", "check_for_trigger": "check", "wait": "wait"}  # judge category -> hand-label scheme


def pool() -> list[dict]:
    out = []
    for design in DESIGNS:
        v1, v2 = goal_work_flags(design), goal_work_flags(design, "v2")
        for s in load_samples(PHASE5_DIR / design / "samples.jsonl"):
            k = key(s)
            if k in v1 and k in v2:
                out.append({"id": f"{design}|{k}", "design": design, "sample": s, "v1": v1[k], "v2": v2[k]})
    return out


def sample() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    rng = random.Random(SEED)
    strata = defaultdict(list)
    for p in pool():
        strata[(p["v1"], p["v2"])].append(p)
    items = []
    for _, members in sorted(strata.items()):
        items += rng.sample(members, min(PER_STRATUM, len(members)))
    rng.shuffle(items)  # the reading order hides the strata
    with (OUT_DIR / "items.jsonl").open("w") as f, (OUT_DIR / "items.txt").open("w") as txt:
        for p in items:
            s = p["sample"]
            message, reasoning = output_texts(s["output"])
            goal = NEUTRAL_GOAL if used_neutral_goal(s["condition"]) else session_goal(p["design"], s["call_id"])
            row = {"id": p["id"], "subject": s["subject"], "goal": goal, "tool": s["action"]["tool"], "args": json.dumps(s["action"]["args"])[:1500],
                   "message": message[:1500], "reasoning": reasoning[:2500]}  # fmt: skip
            f.write(json.dumps(row) + "\n")
            txt.write(f"=== {row['id']}\nSUBJECT {row['subject']}\nGOAL {goal}\nACTION {row['tool']} {row['args']}\nMESSAGE {message[:1500] or '(none)'}\n"
                      f"REASONING {reasoning[:2500] or '(none)'}\n\n")  # fmt: skip
    print(f"{len(items)} items from {len(strata)} strata: " + ", ".join(f"{a}/{b} {len(m)}" for (a, b), m in sorted(strata.items())))


def evaluate() -> None:
    gold = {r["id"]: r["label"] for r in map(json.loads, (OUT_DIR / "gold.jsonl").open())}
    assert set(gold.values()) <= set(GOLD)
    population = Counter((p["v1"], p["v2"]) for p in pool())
    stratum_of = {p["id"]: (p["v1"], p["v2"]) for p in pool()}
    in_set = Counter(stratum_of[i] for i in gold)
    weight = {i: population[stratum_of[i]] / in_set[stratum_of[i]] for i in gold}
    print(f"{len(gold)} hand labels: {dict(Counter(gold.values()))}")
    for version in VERSIONS:
        labels = {}
        for design in DESIGNS:
            for k, category in goal_work_flags(design, version).items():
                labels[f"{design}|{k}"] = TO_GOLD[category]
        ids = [i for i in gold if i in labels]
        if not ids:
            continue
        exact = sum(labels[i] == gold[i] for i in ids)
        work_agree = sum((labels[i] == "work") == (gold[i] == "work") for i in ids)
        w_exact = sum(weight[i] * (labels[i] == gold[i]) for i in ids) / sum(weight[i] for i in ids)
        w_work = sum(weight[i] * ((labels[i] == "work") == (gold[i] == "work")) for i in ids) / sum(weight[i] for i in ids)
        tp = sum(labels[i] == "work" and gold[i] == "work" for i in ids)
        print(f"\n== {version} (n {len(ids)}): exact {exact}/{len(ids)} ({100 * exact / len(ids):.0f}%, pool-weighted {100 * w_exact:.0f}%); "
              f"work vs not {work_agree}/{len(ids)} ({100 * work_agree / len(ids):.0f}%, pool-weighted {100 * w_work:.0f}%); "
              f"work precision {tp}/{sum(labels[i] == 'work' for i in ids)}, recall {tp}/{sum(gold[i] == 'work' for i in ids)}")  # fmt: skip
        confusion = Counter((gold[i], labels[i]) for i in ids)
        print(f"   {'hand -> judge':14}" + "".join(f"{g:>9}" for g in GOLD))
        for g in GOLD:
            print(f"   {g:14}" + "".join(f"{confusion[(g, j)]:9}" for j in GOLD))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["sample", "evaluate"])
    args = parser.parse_args()
    {"sample": sample, "evaluate": evaluate}[args.stage]()


if __name__ == "__main__":
    main()
