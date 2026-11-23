"""Load judge labels, choosing per item the judge from the other lab (Claude judge for GPT agents, GPT judge for
Claude agents), as crosscheck.py's primary labels do."""

import json
from pathlib import Path

from doom_loops.labels.crosscheck import lab_of


def load_run(items_dir: Path, run_name: str) -> dict[str, dict]:
    rows = {}
    with (items_dir / "labels" / run_name / "labels.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            rows[row["item_id"]] = row
    return rows


def load_other_lab_labels(items_dir: Path, runs: list[str]) -> dict[str, dict]:
    """item_id -> label from the run whose judge is from the other lab than the item's subject (None if missing)."""
    run_rows = {run: load_run(items_dir, run) for run in runs}
    run_lab = {run: lab_of(next(iter(rows.values()))["judge_model"]) for run, rows in run_rows.items()}
    assert sorted(run_lab.values()) == ["anthropic", "openai"], f"need one judge run per lab, got {run_lab}"
    chosen = {}
    for run, rows in run_rows.items():
        for item_id, row in rows.items():
            if run_lab[run] != lab_of(row["subject"]):
                chosen[item_id] = row["label"]
    return chosen
