"""Check that every quoted line of a post draft can be found in the village data.

Usage: uv run -m doom_loops.post.verify_quotes <draft.md>

Corpus: all chat and every memory line in the snapshot (both villages), the evidence logs' messages and reasoning
summaries for main-village Terra, Luna and Sol and open-chat Terra, and the newest GPT-6.1 Terra memory pull. Each draft
line of 25+ characters (before the appendix prompts) is split at ellipses; it is OK only if every piece of 15+
characters appears in the corpus after normalizing quotes, whitespace, case and markdown escapes. Lines marked "--" are
either not quotes or not found: read them.

What it does not check: who said a quote or when, or that the pieces of one quote come from the same message or memory
line. The corpus is joined into one text, and memory lines are deduplicated into an unordered set, so a match can span
two unrelated texts. Lines starting with #, |, !, ** or [^ are skipped. A line whose ellipsis pieces are all under 15
characters is reported OK without being checked.
"""

import argparse
import gzip
import json
import re
from pathlib import Path

from doom_loops.core.paths import DATA_DIR, POST_SNAPSHOT, VILLAGE_DB_SNAPSHOTS_DIR
from doom_loops.labels.evidence_audit import load_log

SNAPSHOT = VILLAGE_DB_SNAPSHOTS_DIR / POST_SNAPSHOT
LOGGED_AGENTS = [("main", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("main", "GPT-5.6 Sol"), ("open-chat", "GPT-5.6 Terra")]
APPENDIX_PROMPTS = "## Judge and rewrite prompts"


def norm(s: str) -> str:
    s = s.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("\\", "").replace("*", "").replace("`", "")
    return re.sub(r"\s+", " ", s).strip().lower()


def jsonl_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt") as f:
        return [json.loads(line) for line in f]


def corpus() -> str:
    parts = []
    for village in ("main", "open-chat"):
        parts += [m["content"] or "" for m in jsonl_gz(SNAPSHOT / village / "chat.jsonl.gz")]
        parts += list({line for m in jsonl_gz(SNAPSHOT / village / "memories.jsonl.gz") for line in m["content"].splitlines()})
    for village, agent in LOGGED_AGENTS:
        parts += [e["text"] + "\n" + e["reasoning"] for e in load_log(village, agent)]
    for path in sorted((DATA_DIR / "terra61").glob("memories_*.jsonl"))[-1:]:
        with path.open() as f:
            parts += [line for r in map(json.loads, f) for line in r["content"].splitlines()]
    return norm("\n".join(parts))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("draft", type=Path)
    draft = parser.parse_args().draft.read_text().split(APPENDIX_PROMPTS)[0]
    text = corpus()
    for i, line in enumerate(draft.splitlines(), 1):
        t = re.sub(r"^>\s*|^\[(Terra|Luna)\]\s*|^\d+\\?\.\s*", "", line.strip())
        if len(t) < 25 or t.startswith(("#", "|", "!", "**", "[^")):
            continue
        pieces = [p for p in re.split(r"…|\.\.\.", t) if len(p.strip()) >= 15]
        ok = all(norm(p).strip(" .") in text for p in pieces)
        print(("OK  " if ok else "--  ") + f"{i}: {t[:110]}")


if __name__ == "__main__":
    main()
