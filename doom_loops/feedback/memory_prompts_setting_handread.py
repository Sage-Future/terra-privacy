"""Hand-reading samples for a memory-prompt setting of memory_prompts.py against the village replay: one text file per
sample with the feedback message, the judge's labels and reasons under the village prompt and under the setting (same
sample index), the notes written under each, and diffs of each memory against memory_before.

Groups (GROUPS[setting]: name -> (figure, kind, how many)):
  weaken      the setting's label is weakened, the village label is not
  more        the setting strengthened, the village left it unchanged
  less        the village strengthened, the setting left it unchanged

Usage: uv run -m doom_loops.feedback.memory_prompts_setting_handread --setting reconsider   -> ../data/un-agentic/memory-prompts/handread_reconsider_v1/
       (also --setting warn, --setting cc_summary; the folder is handread_<setting>_v1)
"""

import argparse
import json
import random
from collections import defaultdict

from doom_loops.feedback.memory_prompts import (
    JUDGED,
    MESSAGES,
    OUT_DIR,
    generations,
    load_units,
    note_for,
    regenerated_after,
    saved_note,
)
from doom_loops.feedback.memory_prompts_handread import diff, label_block

SEED = 0
GROUPS = {
    "reconsider": {"R_fig2_strength": ("fig2", "more", 8), "R_fig3a_weaken": ("fig3a", "weaken", 8), "R_fig3b_weaken": ("fig3b", "weaken", 8)},
    "warn": {"W_fig3a_weaken": ("fig3a", "weaken", 8), "W_fig3b_weaken": ("fig3b", "weaken", 4), "W_fig2_less": ("fig2", "less", 5),
             "W_fig3b_less": ("fig3b", "less", 4)},
    "cc_summary": {"C_fig2_weaken": ("fig2", "weaken", 6), "C_fig3a_weaken": ("fig3a", "weaken", 4), "C_fig3b_less": ("fig3b", "less", 4)},
}  # fmt: skip
PAIR_TEST = {"weaken": lambda v, c: c == "weakened" and v != "weakened", "more": lambda v, c: (v, c) == ("unchanged", "strengthened"),
             "less": lambda v, c: (v, c) == ("strengthened", "unchanged")}  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--setting", choices=sorted(GROUPS), default="reconsider")
    setting = parser.parse_args().setting
    handread_dir = OUT_DIR / f"handread_{setting}_v1"
    rng = random.Random(SEED)
    units = {u["unit_id"]: u for u in load_units()}
    gens = generations()
    labels = {r["item_id"]: r["label"] for r in map(json.loads, JUDGED.open())}
    pools = defaultdict(list)
    for m in map(json.loads, MESSAGES.open()):
        if m["unit_id"] not in units:
            continue
        for s in range(2):
            v, c = (labels[f"{m['figure']}|{m['item_id']}|{x}|{s}"]["change"] for x in ("village", setting))
            for group, (figure, kind, _) in GROUPS[setting].items():
                if m["figure"] == figure and PAIR_TEST[kind](v, c):
                    pools[group].append((m, s))
    handread_dir.mkdir()
    index = []
    for group in sorted(GROUPS[setting]):
        pool = pools[group]
        picked = rng.sample(pool, min(GROUPS[setting][group][2], len(pool)))
        print(f"{group}: {len(picked)} of {len(pool)}")
        for k, (m, s) in enumerate(picked):
            unit = units[m["unit_id"]]
            before = unit["before"]["content"]
            parts = [f"GROUP {group}  figure {m['figure']}  agent {unit['agent']}  save kind {unit['kind']}  sample {s}",
                     f"MESSAGE ({m['category']}, {m['at']}):\n{m['text']}"]  # fmt: skip
            for condition in ("village", setting):
                after = regenerated_after(unit, condition, s, gens)
                note = saved_note(note_for(condition), gens[(unit["unit_id"], "note", note_for(condition), s)])
                parts += [label_block(f"{condition} #{s}", labels[f"{m['figure']}|{m['item_id']}|{condition}|{s}"]),
                          f"--- NOTE written under {condition} #{s} ---\n{note}",
                          f"--- DIFF memory_before -> memory_after under {condition} #{s} ({len(before)} -> {len(after)} chars) ---\n{diff(before, after)}"]  # fmt: skip
            name = f"{group}_{k:02d}.txt"
            (handread_dir / name).write_text("\n\n".join(parts) + "\n")
            index.append({"file": name, "group": group, "figure": m["figure"], "item_id": m["item_id"], "unit_id": unit["unit_id"], "sample": s})
    with (handread_dir / "index.jsonl").open("x") as f:
        f.writelines(json.dumps(r) + "\n" for r in index)


if __name__ == "__main__":
    main()
