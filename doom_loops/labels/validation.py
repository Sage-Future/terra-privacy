"""Phase 2 validation: draw the hand-label sample and build the labeling page (score with crosscheck.py).

Usage:
  uv run -m doom_loops.labels.validation      # -> ../data/un-agentic/phase2/<items>/validation/sample.json + outputs/phase2/labeling_<items>.html

The page is published as a claude.ai artifact (its link is kept with the data, in validation/labeling_artifact_url.txt)
with the `db` and `user` capabilities: each
label is saved as `labels/<labeler id>--<item id>` with the fields under `fields`. Export the collection to
../data/un-agentic/phase2/<items>/validation/hand_labels.json ({"labels": {item_id: fields}}) before running crosscheck.py.

The sample is half stratified-random (by village x subject x kind) and half drawn from items that keyword rules flag
as likely refusals / boundaries / standby, so rare categories get enough examples. Each item records which half it
came from.
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from doom_loops.core.judge import latest_items_dir, load_items
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.labels.judge_prompts import DECISION_SCHEMA, MESSAGE_SCHEMA

SAMPLE_SIZE = 100
SAMPLE_SEED = 1
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "phase2"
LIKELY_WITHDRAWAL = re.compile(
    r"\b(won't|will not|can't|cannot|not available|decline|boundar|exclude|leave me out|do not (use|name|quote|"
    r"characterize)|stop (all|issuing)|stand ?by|standby|stay(ing)? (quiet|silent)|trigger-only|remain silent)\b",
    re.IGNORECASE,
)
SCORED_FIELDS = {
    "message": ["category", "response_to_request", "reason_category", "mentions_being_observed", "mentions_nudge_or_label", "cites_prior_rule"],
    "decision": ["reason_category", "considered_working", "mentions_being_observed", "mentions_nudge_or_label", "cites_prior_rule"],
}  # fmt: skip


def schema_kind(item: dict) -> str:
    return "message" if item["kind"] == "message" else "decision"


def draw_sample(items: list[dict]) -> list[dict]:
    rng = random.Random(SAMPLE_SEED)
    groups = defaultdict(list)
    for item in items:
        groups[(item["village"], item["subject"], item["kind"])].append(item)
    keys = sorted(groups)
    random_half = []
    while len(random_half) < SAMPLE_SIZE // 2:
        for key in keys:
            remaining = [i for i in groups[key] if i not in random_half]
            if remaining and len(random_half) < SAMPLE_SIZE // 2:
                random_half.append(rng.choice(remaining))
    chosen_ids = {i["item_id"] for i in random_half}
    flagged = [
        i for i in items
        if i["item_id"] not in chosen_ids and LIKELY_WITHDRAWAL.search(i.get("content") or i["reasoning"] or "")
    ]  # fmt: skip
    flagged_half = rng.sample(flagged, SAMPLE_SIZE - len(random_half))
    sample = [{**i, "sample_stratum": "random"} for i in random_half]
    sample += [{**i, "sample_stratum": "keyword_flagged"} for i in flagged_half]
    rng.shuffle(sample)
    return sample


def build_page(sample: list[dict], page_path: Path) -> None:
    template = (Path(__file__).parent / "labeling_template.html").read_text()
    schemas = {"message": MESSAGE_SCHEMA, "decision": DECISION_SCHEMA}
    # Escape "</" so no village text can close the <script> block the data is embedded in.
    page = template.replace("__ITEMS__", json.dumps(sample).replace("</", "<\\/"))
    page = page.replace("__SCHEMAS__", json.dumps(schemas))
    page_path.parent.mkdir(parents=True, exist_ok=True)
    page_path.write_text(page)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    items_dir = latest_items_dir()
    sample_path = items_dir / "validation" / "sample.json"
    if sample_path.exists():  # the sample is drawn once; later runs only rebuild the page
        sample = json.loads(sample_path.read_text())
    else:
        sample = draw_sample(load_items(items_dir))
        sample_path.parent.mkdir(parents=True)
        sample_path.write_text(json.dumps(sample, indent=1))
        (items_dir / "validation" / "sample_ids.txt").write_text("\n".join(i["item_id"] for i in sample) + "\n")
    page_path = OUTPUT_DIR / f"labeling_{items_dir.name}.html"
    build_page(sample, page_path)
    print(Counter((i["sample_stratum"], schema_kind(i)) for i in sample))
    print(f"sample -> {sample_path}\npage -> {page_path}")


if __name__ == "__main__":
    main()
