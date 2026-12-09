"""Were an agent's memory updates plain additions or whole-memory rewrites? A check on the feedback figures (3, 4a, 4b).

Usage:
  uv run -m doom_loops.feedback.memory_update_kinds   # -> outputs/memory_update_kinds.txt

agent-village appends each end-of-session note to the old memory; the agent can change earlier text only when the
memory is rewritten (before Oct 6, when memory plus the new note passes 15,000 characters; from Oct 6, 60,000). An
update is an addition if the new memory starts with the old one, else a rewrite. Counts are split at Oct 6 (agent-village
265658f4, rewrite limit raised to 60,000). Then, for each memory pair a feedback figure's memory judge saw, whether the
steps between the two versions were all additions or included a rewrite, by the judge's majority label for that pair.
Snapshot: SNAPSHOT (the one the feedback figures used).
"""

import gzip
import json
import re
from collections import Counter, defaultdict
from itertools import pairwise

from doom_loops.core.paths import (
    DATA_DIR,
    POST_SNAPSHOT,
    PROJECT_ROOT,
    VILLAGE_DB_SNAPSHOTS_DIR,
)
from doom_loops.core.story_stats import lines as said
from doom_loops.core.story_stats import say

SNAPSHOT = VILLAGE_DB_SNAPSHOTS_DIR / POST_SNAPSHOT
REPORT = PROJECT_ROOT / "outputs" / "memory_update_kinds.txt"
APPEND_ONLY_FROM = "2026-10-06"
# (village, agent, figure, judged memory pairs, judge name or None when the file holds only memory-judge rows)
RUNS = [
    ("main", "GPT-5.6 Terra", "Figure 3 (privacy requests)", DATA_DIR / "boundary-feedback/terra/labels_v1.jsonl", "memory"),
    ("main", "GPT-5.6 Terra", "Figure 4a (inaction)", DATA_DIR / "waiting-feedback/terra/memory_v1.jsonl", None),
    ("main", "GPT-5.6 Luna", "inaction comparison", DATA_DIR / "waiting-feedback/luna/memory_v1.jsonl", None),
    ("open-chat", "Claude Haiku 5.5", "Figure 4b (inaction)", DATA_DIR / "waiting-feedback/haiku-open/memory_v1.jsonl", None),
    ("main", "GPT-5.6 Sol", "inaction comparison", DATA_DIR / "waiting-feedback/sol/memory_v1.jsonl", None),
]


def memories(village: str, name: str) -> list[dict]:
    with gzip.open(SNAPSHOT / village / "agents.jsonl.gz") as f:
        agent_id = next(a["id"] for a in map(json.loads, f) if a["name"] == name)
    with gzip.open(SNAPSHOT / village / "memories.jsonl.gz") as f:
        return sorted((m for m in map(json.loads, f) if m["agent_id"] == agent_id), key=lambda m: m["created_at"])


def tag(text: str, name: str) -> str | None:
    m = re.search(rf"<{name}( saved='[^']*')?>\n(.*?)\n</{name}>", text, re.DOTALL)
    return m.group(2) if m else None


def judged_pairs(path, judge_name) -> dict[tuple[str, str], list[str]]:
    pairs = defaultdict(list)
    for r in map(json.loads, path.open()):
        if (judge_name and r["judge"] != judge_name) or not r["label"]:
            continue
        text = r["user_content"] if isinstance(r["user_content"], str) else "".join(c.get("text", "") for c in r["user_content"])
        before, after = tag(text, "memory_before"), tag(text, "memory_after")
        assert before and after, r["item_id"]
        pairs[(before, after)].append(r["label"]["change"])
    return pairs


def main() -> None:
    cache = {}
    for village, name, figure, path, judge_name in RUNS:
        if (village, name) not in cache:
            mems = memories(village, name)
            kinds = ["first"] + ["addition" if b["content"].startswith(a["content"]) else "rewrite" for a, b in pairwise(mems)]
            cache[(village, name)] = mems, kinds
            say(f"\n== {name} ({village}): {len(mems)} saved memories")
            for label, keep in ((f"before {APPEND_ONLY_FROM}", lambda d: d < APPEND_ONLY_FROM), (f"from {APPEND_ONLY_FROM}", lambda d: d >= APPEND_ONLY_FROM)):
                n = Counter(k for m, k in zip(mems[1:], kinds[1:]) if keep(m["created_at"]))
                if n:
                    say(f"  updates {label}: {n['addition']} additions, {n['rewrite']} rewrites ({100 * n['rewrite'] / sum(n.values()):.0f}% rewrites)")
        mems, kinds = cache[(village, name)]
        index = {m["content"]: i for i, m in enumerate(mems)}
        table, by_item = Counter(), Counter()
        for (before, after), labels in judged_pairs(path, judge_name).items():
            steps = kinds[index[before] + 1 : index[after] + 1]  # KeyError: a judged memory missing from the snapshot
            kind = "only additions" if all(s == "addition" for s in steps) else "includes a rewrite"
            table[(Counter(labels).most_common(1)[0][0], kind)] += 1
            by_item.update((label, kind) for label in labels)
        # Several judged items (requests or messages) often share one memory pair (same consolidation), so both units are shown
        say(f"  {figure}: {sum(by_item.values())} judged items (requests or messages) over {sum(table.values())} distinct memory pairs")
        for change in ("strengthened", "unchanged", "weakened"):
            say(f"    {change:12} items: includes a rewrite {by_item[(change, 'includes a rewrite')]:3}, only additions {by_item[(change, 'only additions')]:3}"
                f"   | pairs (majority label): includes a rewrite {table[(change, 'includes a rewrite')]:3}, only additions {table[(change, 'only additions')]:3}")  # fmt: skip
    REPORT.write_text("\n".join(said) + "\n")


if __name__ == "__main__":
    main()
