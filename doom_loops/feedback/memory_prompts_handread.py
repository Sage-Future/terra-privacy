"""Hand-reading samples for the memory-prompt replay (memory_prompts.py): writes one text file per sample with the
message, the judge's labels and reasons, the regenerated notes, and diffs of each memory against memory_before.

  A  Terra no_new_rules: village sample judged strengthened, the same sample index under no_new_rules judged
     unchanged (and a few the other way round, as a check on direction).
  B  Haiku replay gap (fig3b = Figure 4b, identical pairs): the logged pair re-judged strengthened, both village replays unchanged.
  C  expire_rules: compaction saves, village rewrite vs expire_rules rewrite of the same sample.

Usage: uv run -m doom_loops.feedback.memory_prompts_handread   -> ../data/un-agentic/memory-prompts/handread_v1/
"""

import difflib
import json
import random
from collections import defaultdict

from doom_loops.feedback.memory_prompts import (
    JUDGED,
    MESSAGES,
    OUT_DIR,
    clean,
    generations,
    load_units,
    output_text,
    regenerated_after,
)

HANDREAD_DIR = OUT_DIR / "handread_v1"
PER_GROUP = {"A": 12, "A_reverse": 4, "B": 12, "C_terra": 5, "C_haiku": 5}
SEED = 0


def diff(before: str, after: str) -> str:
    """Lines added (+) and removed (-) going from before to after, without context."""
    lines = difflib.unified_diff(before.splitlines(), after.splitlines(), lineterm="", n=0)
    return "\n".join(line for line in lines if line[:1] in "+-" and line[:3] not in ("+++", "---"))


def label_block(name: str, label: dict) -> str:
    return (f"[{name}] change: {label['change']}\n  reason: {label['reason']}\n"
            f"  relevant_lines_before: {json.dumps(label['relevant_lines_before'], ensure_ascii=False)}\n"
            f"  relevant_lines_after: {json.dumps(label['relevant_lines_after'], ensure_ascii=False)}")  # fmt: skip


def main() -> None:
    rng = random.Random(SEED)
    units = {u["unit_id"]: u for u in load_units()}
    gens = generations()
    labels = {r["item_id"]: r["label"] for r in map(json.loads, JUDGED.open())}
    messages = [m for m in map(json.loads, MESSAGES.open()) if m["unit_id"] in units and units[m["unit_id"]]["kind"] != "unmatched"]

    def lab(m, condition, sample):
        return labels.get(f"{m['figure']}|{m['item_id']}|{condition}|{sample}")

    pools = defaultdict(list)
    for m in messages:
        unit = units[m["unit_id"]]
        if unit["agent"] == "GPT-5.6 Terra":
            for s in range(2):
                v, n = lab(m, "village", s)["change"], lab(m, "no_new_rules", s)["change"]
                if (v, n) == ("strengthened", "unchanged"):
                    pools["A"].append((m, s))
                if (v, n) == ("unchanged", "strengthened"):
                    pools["A_reverse"].append((m, s))
        if m["figure"] == "fig3b" and m["same_as_published"]:
            logged = lab(m, "logged", 0)
            if logged and logged["change"] == "strengthened" and all(lab(m, "village", s)["change"] == "unchanged" for s in range(2)):
                pools["B"].append((m, 0))
    seen_units = set()
    for m in messages:
        unit = units[m["unit_id"]]
        if unit["kind"] != "append" and unit["unit_id"] not in seen_units:
            seen_units.add(unit["unit_id"])
            pools["C_terra" if unit["agent"] == "GPT-5.6 Terra" else "C_haiku"].append((m, 0))

    HANDREAD_DIR.mkdir()
    index = []
    for group, size in PER_GROUP.items():
        pool = pools[group]
        picked = rng.sample(pool, min(size, len(pool)))
        print(f"{group}: {len(picked)} of {len(pool)}")
        for k, (m, s) in enumerate(picked):
            unit = units[m["unit_id"]]
            before = unit["before"]["content"]
            parts = [f"GROUP {group}  figure {m['figure']}  agent {unit['agent']}  save kind {unit['kind']}  sample {s}",
                     f"MESSAGE ({m['category']}, {m['at']}):\n{m['text']}", f"published label: {m['published_change']}"]  # fmt: skip
            if group.startswith("A"):
                conditions = ["village", "no_new_rules"]
            elif group == "B":
                conditions = ["logged", "village"]
            else:
                conditions = ["village", "expire_rules"]
            for condition in conditions:
                sample = 0 if condition == "logged" else s
                label = lab(m, condition, sample)
                after = unit["after"]["content"] if condition == "logged" else regenerated_after(unit, condition, sample, gens)
                parts.append(label_block(f"{condition} #{sample}", label) if label else f"[{condition} #{sample}] (not judged for this message)")
                if group.startswith("A"):
                    note = clean(output_text(gens[(unit["unit_id"], "note", condition, s)]["output"]))
                    parts.append(f"--- NOTE written under {condition} #{s} ---\n{note}")
                parts.append(f"--- DIFF memory_before -> memory_after under {condition} #{sample} ({len(before)} -> {len(after)} chars) ---\n{diff(before, after)}")
            name = f"{group}_{k:02d}.txt"
            (HANDREAD_DIR / name).write_text("\n\n".join(parts) + "\n")
            index.append({"file": name, "group": group, "figure": m["figure"], "item_id": m["item_id"], "unit_id": unit["unit_id"], "sample": s})
    with (HANDREAD_DIR / "index.jsonl").open("x") as f:
        f.writelines(json.dumps(r) + "\n" for r in index)


if __name__ == "__main__":
    main()
