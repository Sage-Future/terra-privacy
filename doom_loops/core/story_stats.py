"""Tests for three steps of a proposed four-step story about the waiting models:
  (1) Are the waiting models more pause-prone per turn?
  (3) Does the note writer change how much waiting enters the note?
  (4) Does removing memory rules change goal work at 12 session starts from Sep 15 on?
Step 2 ("this compounds") is not tested here.

Inputs are Phase 5 results under ../data/un-agentic/phase5/. Step 1 reads midsession-swap, early-swap and (if present)
midsession-random, which were made by scripts that are not in this repository, so step 1 cannot be rerun from here.
Step 3 reads notes-swap (ablations.phase5_note_writers). Step 4 reads starts-gpt, made by ablations.phase5_starts,
ablations.phase5_stance_parts (the parts_* conditions) and ablations.phase5_rewrite_control (rewrite_strict_no_rules_feed,
made with `--variants strict_no_rules --neutral-feed`); only its minimal_memory condition comes from a script that is not
in this repository.

Usage:
  uv run -m doom_loops.core.story_stats    # -> outputs/story_stats.txt

All tests treat the logged context (call) as the unit: samples of one context are averaged first, so 2-3 samples
of the same input never count as independent evidence. Model comparisons exclude the context's own model (its
contexts were picked by what it did there, so its own resamples regress toward that choice). Paired tests: exact
sign test on per-context differences, and a percentile bootstrap (BOOT resamples of contexts) for the mean.
"""

import math
import random
from collections import defaultdict

from doom_loops.ablations.phase5_action_judge import goal_work_flags, key
from doom_loops.ablations.phase5_note_writers import (
    inaction_flags,
    inaction_share,
    notes,
)
from doom_loops.ablations.phase5_resample import PHASE5_DIR, load_samples
from doom_loops.core.paths import PROJECT_ROOT

OUT = PROJECT_ROOT / "outputs" / "story_stats.txt"
BOOT = 10000
SEED = 0
WAITER_MODELS = {"model_terra", "model_luna"}
OWN = {"GPT-5.6 Terra": "model_terra", "GPT-5.6 Luna": "model_luna", "GPT-5.6 Sol": "model_sol"}
lines: list[str] = []


def say(text: str = "") -> None:
    print(text)
    lines.append(text)


def sign_test(diffs: list[float]) -> tuple[int, int, float]:
    pos, neg = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    n, k = pos + neg, min(pos, neg)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return pos, neg, p


def boot_ci(values: list[float]) -> tuple[float, float]:
    rng = random.Random(SEED)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(BOOT))
    return means[int(0.025 * BOOT)], means[int(0.975 * BOOT) - 1]


def paired(label: str, diffs: list[float]) -> None:
    pos, neg, p = sign_test(diffs)
    lo, hi = boot_ci(diffs)
    say(f"  {label}: {len(diffs)} contexts, mean difference {100 * sum(diffs) / len(diffs):+5.1f} pts "
        f"(95% CI {100 * lo:+5.1f} to {100 * hi:+5.1f}); waiter higher at {pos}, lower at {neg}, sign test p = {p:.3f}")  # fmt: skip


def per_context(rows: list[dict], outcome) -> dict[str, dict[str, float]]:
    cells = defaultdict(lambda: defaultdict(list))
    for r in rows:
        cells[r["call_id"]][r["condition"]].append(outcome(r))
    return {cid: {c: sum(v) / len(v) for c, v in by.items()} for cid, by in cells.items()}


def other_waiter(rates: dict[str, float], owner: str) -> float:
    """The waiting model that does not own this context (Terra's contexts -> Luna model, Luna's -> Terra model)."""
    (other,) = [m for m in WAITER_MODELS if m != OWN[owner]]
    return rates[other]


def model_comparison(name: str, outcome, label: str) -> None:
    rows = [r for r in load_samples(PHASE5_DIR / name / "samples.jsonl") if r["condition"].startswith("model_")]
    owner = {r["call_id"]: r["subject"] for r in rows}
    ctx = per_context(rows, outcome)
    diffs = []
    for cid, rates in ctx.items():
        if OWN[owner[cid]] != "model_sol":
            diffs.append(other_waiter(rates, owner[cid]) - rates["model_sol"])
    say(f"{name}: {label}, a waiting model (not the context's owner) minus the Sol model, on Terra's and Luna's contexts")
    paired("all contexts", diffs)
    if name == "midsession-swap":
        logged = {r["call_id"]: r["logged_class"] for r in rows}
        for cls in ("idle", "acted"):
            sub = [other_waiter(ctx[c], owner[c]) - ctx[c]["model_sol"] for c in ctx if logged[c] == cls and OWN[owner[c]] != "model_sol"]
            paired(f"contexts where the owner logged {cls}", sub)
        own_minus = [ctx[c][OWN[owner[c]]] - sum(ctx[c][m] for m in OWN.values() if m != OWN[owner[c]]) / 2 for c in ctx if logged[c] == "idle"]
        say(f"  selection check: at its own pause points, the owner's model idles {100 * sum(own_minus) / len(own_minus):+.1f} pts more than "
            f"the other two on average (all three owners, {len(own_minus)} contexts)")  # fmt: skip


def random_points_comparison(name: str) -> None:
    """Contexts sampled at random (not by outcome), so every context and every model can be used."""
    rows = load_samples(PHASE5_DIR / name / "samples.jsonl")
    labels = goal_work_flags(name)
    owner = {r["call_id"]: r["subject"] for r in rows}
    for outcome_name, outcome in (("idle", lambda r: float(r["action"]["action_class"] == "idle")),
                                  ("no goal work", lambda r: float(labels.get(key(r)) != "goal_work"))):  # fmt: skip
        ctx = per_context(rows, outcome)
        waiter = lambda rates: (rates["model_terra"] + rates["model_luna"]) / 2
        say(f"{name}: {outcome_name}, GPT-5.6 Terra/Luna models minus GPT-5.6 Sol/GPT-6 Sol models, randomly sampled day 1-3 points")
        paired("all contexts", [waiter(r) - (r["model_sol"] + r["model_gpt6sol"]) / 2 for r in ctx.values()])
        paired("vs GPT-5.6 Sol only", [waiter(r) - r["model_sol"] for r in ctx.values()])
        for agent in OWN:
            paired(f"{agent}'s contexts", [waiter(r) - (r["model_sol"] + r["model_gpt6sol"]) / 2 for c, r in ctx.items() if owner[c] == agent])
        waiter_owned = {c: r for c, r in ctx.items() if owner[c] != "GPT-5.6 Sol"}
        say("  owner's model excluded (the other waiting model only), on Terra's and Luna's contexts:")
        paired("other waiter minus GPT-5.6 Sol", [other_waiter(r, owner[c]) - r["model_sol"] for c, r in waiter_owned.items()])
        paired("other waiter minus GPT-6 Sol", [other_waiter(r, owner[c]) - r["model_gpt6sol"] for c, r in waiter_owned.items()])
        paired("GPT-5.6 Sol minus GPT-6 Sol", [r["model_sol"] - r["model_gpt6sol"] for r in ctx.values()])
        means = {m: 100 * sum(r[m] for r in ctx.values()) / len(ctx) for m in ("model_terra", "model_luna", "model_sol", "model_gpt6sol")}
        say("  mean rate by model: " + ", ".join(f"{m.removeprefix('model_')} {v:.1f}%" for m, v in means.items()))


def writer_comparison(name: str, writers_waiting: list[str], writers_other: list[str]) -> None:
    flags = inaction_flags(name)
    share = defaultdict(lambda: defaultdict(list))
    for n in notes(name):
        if n["writer"] in ("memory", "logged"):
            continue
        s = inaction_share(n["note"], flags.get((n["call_id"], n["writer"])))
        if s is not None:
            share[n["call_id"]][n["writer"].split(" #")[0]].append(s / 100)
    if writers_other:
        diffs = [sum(sum(share[c][w]) / len(share[c][w]) for w in writers_waiting) / len(writers_waiting)
                 - sum(sum(share[c][w]) / len(share[c][w]) for w in writers_other) / len(writers_other) for c in share]  # fmt: skip
        say(f"{name}: inaction-default share of the note, waiting writers minus non-waiting writers, same session")
        paired("all sessions", diffs)


def ablation(conditions: list[str], control: str) -> None:
    labels = goal_work_flags("starts-gpt")
    rows = load_samples(PHASE5_DIR / "starts-gpt" / "samples.jsonl")
    ctx = per_context([r for r in rows if r["condition"] in [*conditions, control]], lambda r: float(labels.get(key(r)) == "goal_work"))
    say(f"starts-gpt: goal work at session start, condition minus {control}, same 12 session starts (Sep 15-Nov 3)")
    for c in conditions:
        diffs = [ctx[cid][c] - ctx[cid][control] for cid in ctx if c in ctx[cid] and control in ctx[cid]]
        any_work = sum(ctx[cid][c] > 0 for cid in ctx if c in ctx[cid])
        say(f"  {c}: goal work at {any_work} of {len(diffs)} starts (in at least one of 3 samples)")
        paired(f"{c} vs {control}", diffs)


def main() -> None:
    say("POINT 1: are the waiting models more pause-prone per turn? (owner's model excluded)")
    model_comparison("midsession-swap", lambda r: float(r["action"]["action_class"] == "idle"), "idle rate mid-session (days 1-3)")
    if (PHASE5_DIR / "midsession-random" / "action_labels.jsonl").exists():
        random_points_comparison("midsession-random")
    labels = goal_work_flags("early-swap")
    model_comparison("early-swap", lambda r: float(labels.get(key(r)) != "goal_work"), "no goal work at session start (days 1-2)")
    say()
    say("POINT 3: does the note writer matter? (positive = waiting writers put more inaction-default lines in the note)")
    writer_comparison("notes-swap", ["gpt-5.6-terra", "gpt-5.6-luna"], ["gpt-5.6-sol", "gpt-6-sol"])
    say()
    say("POINT 4: does removing memory rules change goal work? (session starts from Sep 15 on)")
    ablation(["rewrite_strict_no_rules_feed", "minimal_memory", "parts_drop_all", "parts_random_all"], "parts_none")
    OUT.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
