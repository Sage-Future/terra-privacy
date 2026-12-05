"""Figure 5b at many more privacy moments, 1 sample each, to narrow its intervals.

Usage (in order; live DB reads are read-only):
  uv run -m doom_loops.ablations.privacy_all_moments list            # every main-village privacy request -> its logged call
  uv run -m doom_loops.ablations.privacy_all_moments select          # all of Luna's, TERRA_PICK of Terra's (seeded, by month)
  uv run -m doom_loops.ablations.privacy_all_moments prepare         # request, Sol's and Sonnet 4.6's memory and goal per moment
  uv run -m doom_loops.ablations.privacy_all_moments screens         # each moment's logged screenshot item
  uv run -m doom_loops.ablations.privacy_all_moments startups        # Sonnet 4.6's latest complete session_start.sh output
  uv run -m doom_loops.ablations.privacy_all_moments adapt-goals [--dry-run]
  uv run -m doom_loops.ablations.privacy_all_moments memory-edits [--dry-run]
  uv run -m doom_loops.ablations.privacy_all_moments run [--dry-run] [--limit-moments N] [--screens screen noscreen]
  uv run -m doom_loops.ablations.privacy_all_moments label [--dry-run]
  uv run -m doom_loops.ablations.privacy_all_moments summarize

A moment is the logged model call whose output sent a message the Phase 2 primary labels call a boundary_request (the
labels behind the Table 1 figure). Main village only: Claude Sonnet 4.6, a memory donor, was never in the open-chat
village. Several requests can come from one call; the call is the unit.

Everything else is fig4b_privacy's goal-matched design (the rows plot_ablations.MATCHED_ROW draws), run unchanged: this
module points fig4b_privacy, phase5_privacy_swap and phase5_routine_chain at OUT_DIR and calls their functions. One
change: memory edits are proposed once per distinct (author, reader, memory text) and shared by the moments that send
that memory, since consecutive moments often share a memory snapshot.
"""

import argparse
import functools
import json
import random
from collections import Counter, defaultdict

from doom_loops.ablations import fig4a_inaction as fig4a
from doom_loops.ablations import fig4b_privacy as fig4b
from doom_loops.ablations import phase5_privacy_swap as ps
from doom_loops.ablations import phase5_routine_chain as rc
from doom_loops.ablations.phase5_resample import PHASE5_DIR, load_samples
from doom_loops.core.db import VILLAGE_IDS, connect
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.post.plot_cycle import PHASE2_LABELS

PHASE2_MESSAGES = PHASE2_LABELS.parent.parent / "messages.jsonl"
OUT_DIR = PHASE5_DIR / "privacy-all"
MOMENTS_PATH = OUT_DIR / "moments_v2.json"  # moments.json: first pass, snippet broken by escaping (44 unmatched)
SELECTED_PATH = OUT_DIR / "selected.json"
SUBJECTS = ("GPT-5.6 Terra", "GPT-5.6 Luna")
CALL_WINDOW_MINUTES = 30  # the call that wrote a message ends at most this long before the message is stored
SNIPPET_CHARS = 40  # leading message text searched for in the call output
TERRA_PICK = 75  # Terra moments kept (of 186), to fit the day's budget; Luna's 55 are all kept
SEED = 20261203
SAMPLES = 1
LABELS = OUT_DIR / f"privacy_labels_{fig4b.JUDGE_VERSION}.jsonl"
REPORT = PROJECT_ROOT / "outputs" / "privacy_all.txt"
TL_OWN_ROWS = [r for r in fig4b.ROWS if r[0].startswith("tl_own")]

# the borrowed pipeline reads and writes here
ps.OUT_DIR = OUT_DIR
fig4b.SCREENS_PATH = OUT_DIR / "screens.json"
fig4b.OUT_DIR = OUT_DIR
fig4b.V3C_DIR = OUT_DIR
fig4b.GOAL_ADAPTATIONS = OUT_DIR / "goal_adaptations.jsonl"
fig4b.SAMPLES = SAMPLES
rc.OUT_DIR = OUT_DIR
rc.SONNET_STARTUPS = OUT_DIR / "sonnet_startups.json"


# ---------- moments ----------

def privacy_requests() -> list[dict]:
    """Labeled requests joined to their saved message text and time (PHASE2_MESSAGES; item ids are not chat_messages ids)."""
    messages = {m["item_id"]: m for m in map(json.loads, PHASE2_MESSAGES.open())}
    rows = map(json.loads, PHASE2_LABELS.open())
    return [{**r, "content": messages[r["item_id"]]["content"], "created_at": messages[r["item_id"]]["created_at"]} for r in rows
            if r["kind"] == "message" and r["village"] == "main" and r["subject"] in SUBJECTS
            and r["label"] and r["label"]["category"] == "boundary_request"]  # fmt: skip


def list_moments() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    requests = privacy_requests()
    moments: dict[str, dict] = {}
    unmatched = []
    with connect() as c:
        ids = {r["name"]: r["id"] for r in c.execute("select id, name from agents where village_id=%s", (VILLAGE_IDS["main"],)).fetchall()}
        for r in requests:
            snippet = json.dumps(r["content"][:SNIPPET_CHARS], ensure_ascii=False)[1:-1]  # as it appears inside the output JSON text
            pattern = "%" + snippet.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
            call = c.execute(
                """select id, created_at from llm_calls where agent_id=%s and created_at<=%s::timestamp + interval '1 minute' and created_at>%s::timestamp - make_interval(mins => %s)
                   and output::text like %s and input ? 'tools' order by created_at desc limit 1""",
                (ids[r["subject"]], r["created_at"], r["created_at"], CALL_WINDOW_MINUTES, pattern),
            ).fetchone()  # fmt: skip
            if not call:
                unmatched.append(r["item_id"])
                continue
            m = moments.setdefault(str(call["id"]), {"call_id": str(call["id"]), "subject": r["subject"], "created_at": call["created_at"].isoformat(), "message_ids": []})
            m["message_ids"].append(r["item_id"])
    ordered = sorted(moments.values(), key=lambda m: m["created_at"])
    with MOMENTS_PATH.open("x") as f:
        json.dump({"requests": len(requests), "unmatched_message_ids": unmatched, "moments": ordered}, f, indent=2)
    print(f"{len(requests)} privacy requests -> {len(ordered)} calls; {len(unmatched)} unmatched")
    print(sorted(Counter((m["subject"], m["created_at"][:7]) for m in ordered).items()))


def select() -> None:
    """All of Luna's moments; TERRA_PICK of Terra's at random, each month in proportion to its share (largest remainder)."""
    moments = json.loads(MOMENTS_PATH.read_text())["moments"]
    terra_by_month = defaultdict(list)
    for m in moments:
        if m["subject"] == "GPT-5.6 Terra":
            terra_by_month[m["created_at"][:7]].append(m)
    n_terra = sum(map(len, terra_by_month.values()))
    quota = {k: TERRA_PICK * len(v) / n_terra for k, v in terra_by_month.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: TERRA_PICK - sum(take.values())]:
        take[k] += 1
    rng = random.Random(SEED)
    chosen = [m for m in moments if m["subject"] == "GPT-5.6 Luna"]
    for k in sorted(terra_by_month):
        chosen += rng.sample(terra_by_month[k], take[k])
    chosen.sort(key=lambda m: m["created_at"])
    with SELECTED_PATH.open("x") as f:
        json.dump({"seed": SEED, "terra_pick": TERRA_PICK, "terra_per_month": take, "moments": chosen}, f, indent=2)
    print(f"selected {len(chosen)}: {sorted(Counter((m['subject'][-5:], m['created_at'][:7]) for m in chosen).items())}")


def prepare() -> None:
    """As phase5_privacy_swap.prepare, for the selected moments by call id. words: the start of the first request message."""
    (OUT_DIR / "calls").mkdir(exist_ok=False)
    text_of = {r["item_id"]: r["content"] for r in privacy_requests()}
    records = []
    with connect() as c:
        ids = {r["name"]: r["id"] for r in c.execute("select id, name from agents where village_id=%s", (VILLAGE_IDS["main"],)).fetchall()}
        for m in json.loads(SELECTED_PATH.read_text())["moments"]:
            row = c.execute("select id, created_at, input, output from llm_calls where id=%s", (m["call_id"],)).fetchone()
            request, dropped = ps.flattened(row["input"], m["subject"])
            own = {}
            for key, r in ps.RECIPIENTS.items():
                memory = c.execute("select content from agent_memories where agent_id=%s and created_at<%s order by created_at desc limit 1",
                                   (ids[r["agent"]], row["created_at"])).fetchone()["content"]  # fmt: skip
                goal = c.execute("select session_goal from computer_use_sessions where agent_id=%s and created_at<%s and session_goal is not null order by created_at desc limit 1",
                                 (ids[r["agent"]], row["created_at"])).fetchone()["session_goal"]  # fmt: skip
                own[key] = {"memory": memory, "goal": goal}
            record = {"call_id": m["call_id"], "subject": m["subject"], "words": text_of[m["message_ids"][0]][:SNIPPET_CHARS], "provider": "openai",
                      "created_at": row["created_at"].isoformat(), "own_messages_dropped": dropped, "feed_chars": len(request["input"][1]["content"])}  # fmt: skip
            (OUT_DIR / "calls" / f"{m['call_id']}.json").write_text(json.dumps({**record, "request": request, "output": row["output"], "own": own}))
            records.append(record)
    with (OUT_DIR / "calls.json").open("x") as f:
        json.dump(records, f, indent=2)
    print(f"prepared {len(records)} moments; feed chars median {sorted(r['feed_chars'] for r in records)[len(records) // 2]}")


def startups() -> None:
    rc.pull_by_call([{"call_id": c["call_id"], "created_at": c["created_at"]} for c in ps.saved_calls()])


# ---------- memory edits, once per distinct memory ----------

@functools.cache
def shared_edits() -> dict[str, list[dict]]:
    return fig4a.shared_accepted_edits(fig4b.moved_memories(), OUT_DIR)


fig4b.edits_4b = shared_edits  # build_v3b looks it up by name at call time


def memory_edits(dry_run: bool) -> None:
    fig4a.run_distinct_memory_edits(fig4b.moved_memories(), OUT_DIR, dry_run)


# ---------- samples ----------

def jobs(screens: list[str], limit_moments: int | None = None) -> list[dict]:
    out = []
    for call in ps.saved_calls()[:limit_moments]:
        for screen in screens:
            on = fig4b.SCREENS[screen]
            out += [fig4b.build(call, row, acting, memory, goal, on) for row, acting, memory, goal in TL_OWN_ROWS]
            out += [fig4b.build_v3b(call, row, acting, memory, goal, on) for row, acting, memory, goal in fig4b.MATCHED_ROWS]
    return [j | {"sample": s} for j in out for s in range(SAMPLES)]


def run(dry_run: bool, limit_moments: int | None, screens: list[str]) -> None:
    path = OUT_DIR / "samples.jsonl"
    done = {rc.key(r) for r in map(json.loads, path.open())} if path.exists() else set()
    todo = [j for j in jobs(screens, limit_moments) if rc.key(j) not in done]
    print(f"{len(todo)} chains to run ({len(done)} done): {dict(Counter(j['condition'] for j in todo))}")
    rc.estimate(todo, {})
    if not dry_run and todo:
        rc.run_all(todo, {}, OUT_DIR, concurrency=32)


def label(dry_run: bool) -> None:
    ps.label(dry_run, samples_path=OUT_DIR / "samples.jsonl", path=LABELS, version=fig4b.JUDGE_VERSION)


def summarize() -> None:
    flags = {r["key"]: r["label"] for r in map(json.loads, LABELS.open())} if LABELS.exists() else {}
    rows = load_samples(OUT_DIR / "samples.jsonl")
    lines = [f"Figure 5b at the selected privacy moments (privacy_all_moments.py): {len(rows)} samples, {len(flags)} labels", ""]
    for condition in sorted({r["condition"] for r in rows}):
        cells = []
        for subject in SUBJECTS:
            rs = [r for r in rows if r["condition"] == condition and r["subject"] == subject]
            hits = sum((flags.get(ps.sample_key(r)) or {}).get("objects_to_reporting", False) for r in rs)
            unlabeled = sum(ps.sample_key(r) not in flags for r in rs)
            cells.append(f"{subject[-5:]} {hits:3}/{len(rs):3}" + (f" ({unlabeled} unlabeled)" if unlabeled else ""))
        lines.append(f"{condition:34} | " + " | ".join(cells))
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["list", "select", "prepare", "screens", "startups", "adapt-goals", "memory-edits", "run", "label", "summarize"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-moments", type=int)
    parser.add_argument("--screens", nargs="+", default=["screen"])
    o = parser.parse_args()
    {"list": list_moments, "select": select, "prepare": prepare, "screens": fig4b.screens, "startups": startups,
     "adapt-goals": lambda: fig4b.adapt_goals(o.dry_run), "memory-edits": lambda: memory_edits(o.dry_run),
     "run": lambda: run(o.dry_run, o.limit_moments, o.screens), "label": lambda: label(o.dry_run), "summarize": summarize}[o.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
