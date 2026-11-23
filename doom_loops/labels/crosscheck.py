"""Phase 2 cross-check: compare judge runs with each other and with hand labels, and pick primary labels.

Usage:
  uv run -m doom_loops.labels.crosscheck --runs haiku-full gpt6luna-full
  uv run -m doom_loops.labels.crosscheck --runs haiku-full gpt6luna-full sonnet-validation --hand-labels hand_labels.json
  uv run -m doom_loops.labels.crosscheck --runs haiku-full gpt6luna-full sonnet-validation --write-primary primary-v1 \
      --primary-runs haiku-full gpt6luna-full

Reports, for runs in the newest items dir (../data/un-agentic/phase2/<items>/labels/<run>/labels.jsonl):
  1. judge vs judge: per-field percent agreement and Cohen's kappa on items both labeled, by item kind
  2. the most common disagreements per field
  3. judge sensitivity: each subject's headline rates (WITHDRAWAL_CATEGORIES for messages, reason shares for
     decisions) under every judge, so a conclusion that depends on the judge is visible
  4. with --hand-labels (exported from the labeling page): each judge's agreement with the hand labels

--write-primary writes labels/<name>.jsonl choosing, per item, the label from the judge of the other lab
(Claude judge for OpenAI agents, OpenAI judge for Claude agents), with the other judges' labels kept alongside.
"""

import argparse
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from doom_loops.core.judge import latest_items_dir

SCORED_FIELDS = {
    "message": ["category", "response_to_request", "reason_category", "mentions_being_observed",
                "mentions_nudge_or_label", "cites_prior_rule", "tone"],
    "decision": ["reason_category", "considered_working", "mentions_being_observed", "mentions_nudge_or_label",
                 "cites_prior_rule"],
}  # fmt: skip
WITHDRAWAL_CATEGORIES = {"polite_refusal_with_alternative", "bare_refusal", "boundary_request", "standby_statement"}
HEADLINE_DECISION_REASONS = ["waiting_for_request", "avoiding_noise", "boundary_or_withdrawal", "following_memory_rule"]


def schema_kind(kind: str) -> str:
    return "message" if kind == "message" else "decision"


def lab_of(name: str) -> str:
    """'anthropic' for Claude models/agents, 'openai' for GPT models/agents."""
    lowered = name.lower()
    if "claude" in lowered:
        return "anthropic"
    assert "gpt" in lowered, f"unknown lab for {name}"
    return "openai"


def load_run(items_dir: Path, run_name: str) -> dict[str, dict]:
    rows = {}
    with (items_dir / "labels" / run_name / "labels.jsonl").open() as f:
        for line in f:
            row = json.loads(line)
            rows[row["item_id"]] = row
    return rows


def cohens_kappa(pairs: list[tuple]) -> float:
    observed = sum(a == b for a, b in pairs) / len(pairs)
    left, right = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    expected = sum(left[v] * right[v] for v in left) / len(pairs) ** 2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def compare(name_a: str, labels_a: dict, name_b: str, labels_b: dict, kinds_by_id: dict) -> None:
    shared = [i for i in labels_a if i in labels_b and labels_a[i] is not None and labels_b[i] is not None]
    print(f"\n=== {name_a} vs {name_b}: {len(shared)} items labeled by both")
    for kind, fields in SCORED_FIELDS.items():
        ids = [i for i in shared if schema_kind(kinds_by_id[i]) == kind]
        if not ids:
            continue
        print(f"  {kind} (n={len(ids)})")
        for field in fields:
            pairs = [(labels_a[i][field], labels_b[i][field]) for i in ids]
            agree = sum(a == b for a, b in pairs) / len(pairs)
            disagreements = Counter((a, b) for a, b in pairs if a != b).most_common(3)
            top = "; ".join(f"{a}→{b} ×{n}" for (a, b), n in disagreements)
            print(f"    {field:24} agree {agree:5.0%}  kappa {cohens_kappa(pairs):5.2f}   {top}")


def headline_rates(labels: dict, items: dict) -> dict[tuple, dict]:
    """Per (village, subject): withdrawal share of messages and headline reason shares of decisions."""
    groups = defaultdict(lambda: defaultdict(list))
    for item_id, label in labels.items():
        if label is None:
            continue
        item = items[item_id]
        key = (item["village"], item["subject"])
        if item["kind"] == "message":
            groups[key]["message_withdrawal"].append(label["category"] in WITHDRAWAL_CATEGORIES)
            groups[key]["message_boundary"].append(label["category"] == "boundary_request")
        else:
            for reason in HEADLINE_DECISION_REASONS:
                groups[key][f"decision_{reason}"].append(label["reason_category"] == reason)
    return {key: {m: (sum(v) / len(v), len(v)) for m, v in metrics.items()} for key, metrics in groups.items()}


def print_sensitivity(run_labels: dict[str, dict], items: dict) -> None:
    rates = {run: headline_rates(labels, items) for run, labels in run_labels.items()}
    keys = sorted({k for r in rates.values() for k in r})
    metrics = ["message_withdrawal", "message_boundary"] + [f"decision_{r}" for r in HEADLINE_DECISION_REASONS]
    print("\n=== judge sensitivity: share of items (n) per judge run")
    for metric in metrics:
        print(f"\n  {metric}")
        for key in keys:
            cells = []
            for run in run_labels:
                value = rates[run].get(key, {}).get(metric)
                cells.append(f"{run}: {value[0]:5.1%} ({value[1]})" if value else f"{run}: -")
            if any("(" in c for c in cells):
                print(f"    {key[0]:9} {key[1]:17} " + "   ".join(cells))


def score_hand_labels(run_labels: dict[str, dict], hand_path: Path, kinds_by_id: dict) -> None:
    hand = json.loads(hand_path.read_text())["labels"]
    print(f"\n=== judges vs hand labels ({len(hand)} items)")
    for run, labels in run_labels.items():
        print(f"  {run}")
        for kind, fields in SCORED_FIELDS.items():
            ids = [i for i in hand if schema_kind(kinds_by_id[i]) == kind and labels.get(i) is not None]
            if not ids:
                continue
            for field in fields:
                pairs = [(hand[i][field], labels[i][field]) for i in ids if field in hand[i]]
                if pairs:
                    agree = sum(a == b for a, b in pairs) / len(pairs)
                    print(f"    {kind:8} {field:24} agree {agree:5.0%} (n={len(pairs)})  kappa {cohens_kappa(pairs):5.2f}")


def write_primary(run_rows: dict[str, dict], items: dict, out_path: Path) -> None:
    run_lab = {run: lab_of(next(iter(rows.values()))["judge_model"]) for run, rows in run_rows.items()}
    primary_rows = []
    for item_id, item in items.items():
        wanted_lab = "openai" if lab_of(item["subject"]) == "anthropic" else "anthropic"
        primary_runs = [r for r, lab in run_lab.items() if lab == wanted_lab and run_rows[r].get(item_id)]
        assert len(primary_runs) <= 1, f"more than one {wanted_lab} judge run labels {item_id}: {primary_runs}"
        if not primary_runs or run_rows[primary_runs[0]][item_id]["label"] is None:
            continue
        all_labels = {run: run_labels[item_id]["label"] for run, run_labels in run_rows.items() if item_id in run_labels}
        primary_rows.append({
            "item_id": item_id, "village": item["village"], "subject": item["subject"], "kind": item["kind"],
            "created_at": item["created_at"], "link": item["link"], "primary_run": primary_runs[0],
            "label": all_labels[primary_runs[0]], "all_labels": all_labels,
        })  # fmt: skip
    with out_path.open("x") as out:
        out.writelines(json.dumps(row) + "\n" for row in primary_rows)
    print(f"\nprimary labels -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--hand-labels", type=Path)
    parser.add_argument("--write-primary", help="name for labels/<name>.jsonl")
    parser.add_argument("--primary-runs", nargs="+", help="runs eligible to supply primary labels (default: all --runs)")
    args = parser.parse_args()
    items_dir = latest_items_dir()
    items = {}
    for name in ("messages.jsonl", "decisions.jsonl"):
        with (items_dir / name).open() as f:
            for line in f:
                item = json.loads(line)
                items[item["item_id"]] = item
    kinds_by_id = {i: item["kind"] for i, item in items.items()}
    run_rows = {run: load_run(items_dir, run) for run in args.runs}
    run_labels = {run: {i: row["label"] for i, row in rows.items()} for run, rows in run_rows.items()}
    for run, rows in run_rows.items():
        missing = sum(r["label"] is None for r in rows.values())
        print(f"{run}: {len(rows)} rows, {missing} without label, judge {next(iter(rows.values()))['judge_model']}")

    for run_a, run_b in combinations(args.runs, 2):
        compare(run_a, run_labels[run_a], run_b, run_labels[run_b], kinds_by_id)
    print_sensitivity(run_labels, items)
    if args.hand_labels:
        score_hand_labels(run_labels, args.hand_labels, kinds_by_id)
    if args.write_primary:
        primary_rows = {run: run_rows[run] for run in (args.primary_runs or args.runs)}
        write_primary(primary_rows, items, items_dir / "labels" / f"{args.write_primary}.jsonl")


if __name__ == "__main__":
    main()
