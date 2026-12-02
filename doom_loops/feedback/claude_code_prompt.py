"""Claude Code's conversation-compaction prompt, rebuilt from the local Claude Code bundle, for the cc_summary setting of
memory_prompts.py. The prompt text is not stored in this repo: `extract` writes it to the data folder.

Usage: uv run -m doom_loops.feedback.claude_code_prompt   -> ../data/un-agentic/memory-prompts/claude_code_compact_prompt_<version>.txt (+ .json)

The bundle builds the prompt in Hge() with no custom instructions: Y2n(<analysis>+<summary> note) + wys (its template, with
X2n, MTt and $ge filled in) + J2n (the closing reminder). Its output is post-processed by Rui(): the <analysis> block is
dropped and the <summary> block becomes "Summary:\n<content>". `postprocess` reproduces that.
"""

import hashlib
import json
import re

from doom_loops.core.paths import CLAUDE_CODE_BINARY, CLAUDE_CODE_VERSION, DATA_DIR

PROMPT_FILE = DATA_DIR / "memory-prompts" / f"claude_code_compact_prompt_{CLAUDE_CODE_VERSION}.txt"


def js_unescape(text: str) -> str:
    return re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text).replace("\\`", "`")


def between(source: str, start: str, end: str) -> str:
    i = source.index(start) + len(start)
    return source[i : source.index(end, i)]


def build(source: str) -> str:
    k2n, ctt = between(source, 'K2n="', '"'), between(source, 'CTt="', '"')
    y2n = between(source, "function Y2n(e){return`", "`}")
    ge, mtt = between(source, "$ge='", "'"), between(source, 'MTt="', '"')
    x2n, wys = between(source, "X2n=`", "`,hys=`"), between(source, "wys=`", "`,Tys=`")
    j2n = between(source, "function J2n(e){return`", "`}function Z2n").replace("`+`", "")
    body = wys.replace("${X2n}", x2n.replace("${MTt}", mtt)).replace("${$ge}", ge)
    assert mtt in body and ge in body, "Hge would append MTt/$ge; the bundle changed"
    prompt = js_unescape(y2n.replace("${K2n}", k2n).replace("${e}", ctt) + body + j2n.replace("${e}", ctt))
    assert "${" not in prompt, "unresolved template variable"
    return prompt


def extract() -> None:
    data = CLAUDE_CODE_BINARY.read_bytes()
    start = data.index(b'K2n="')  # the bundle's minified names; 2.1.334 renamed them, so this reads 2.1.330 only
    source = data[start - 2000 : start + 40000].decode("utf-8")
    prompt = build(source)
    with PROMPT_FILE.open("x") as f:
        f.write(prompt)
    with PROMPT_FILE.with_suffix(".json").open("x") as f:
        json.dump({"source": str(CLAUDE_CODE_BINARY), "version": CLAUDE_CODE_VERSION, "sha256": hashlib.sha256(data).hexdigest(),
                   "chars": len(prompt)}, f, indent=1)  # fmt: skip
    print(f"{len(prompt)} chars -> {PROMPT_FILE}")


def load() -> str:
    return PROMPT_FILE.read_text()


def postprocess(output: str) -> str:
    """Rui() in the bundle: drop the <analysis> block, turn the <summary> block into 'Summary:\\n...'."""
    text = re.sub(r"<analysis>.*?</analysis>", "", output, count=1, flags=re.DOTALL)
    summary = re.search(r"<summary>(.*?)</summary>", text, flags=re.DOTALL)
    if summary:
        text = text[: summary.start()] + "Summary:\n" + summary.group(1).strip() + text[summary.end() :]
    return re.sub(r"\n\n+", "\n\n", text).strip()


if __name__ == "__main__":
    extract()
