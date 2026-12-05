"""Figure 5a at many more late session starts, 1 sample each, to narrow its intervals.

Usage (in order; live DB reads are read-only):
  uv run -m doom_loops.ablations.inaction_all_moments prepare        # up to STARTS_PER_DAY random starts per day each for Terra and Luna
  uv run -m doom_loops.ablations.inaction_all_moments own-memories   # Sol's and Sonnet 4.6's latest memory before each start
  uv run -m doom_loops.ablations.inaction_all_moments startups       # Sonnet 4.6's latest complete session_start.sh output
  uv run -m doom_loops.ablations.inaction_all_moments adapt-goals [--dry-run]
  uv run -m doom_loops.ablations.inaction_all_moments memory-edits [--dry-run]
  uv run -m doom_loops.ablations.inaction_all_moments run [--dry-run] [--limit-starts N] [--screens screen noscreen]
  uv run -m doom_loops.ablations.inaction_all_moments summarize

Starts are picked as phase5_starts.prepare picks the 12 of starts-gpt (the first action call within 3 minutes of a
CONSOLIDATE event, main village), in the same Sep 15 - Nov 3 window, with each day a period so a day of hundreds of
consolidations counts no more than a quiet one: up to STARTS_PER_DAY per day per subject, seeded. The outcome is the chain's end class (idle or not), as plot_ablations.matched_bars counts it; no judge.

Everything else is fig4a_inaction's goal-matched design (the rows plot_ablations.MATCHED_ROW draws), run unchanged:
this module points fig4a_inaction, phase5_late_ownmem and phase5_routine_chain at OUT_DIR and calls their functions.
Memory edits are proposed once per distinct moved memory (fig4a_inaction.run_distinct_memory_edits).
"""

import argparse
import functools
import json
from collections import Counter
from datetime import date, timedelta

from doom_loops.ablations import fig4a_inaction as fig4a
from doom_loops.ablations import phase5_late_ownmem as ownmem
from doom_loops.ablations import phase5_routine_chain as rc
from doom_loops.ablations import phase5_starts
from doom_loops.ablations.phase5_resample import PHASE5_DIR, load_samples
from doom_loops.core.paths import PROJECT_ROOT

NAME = "inaction-all-days"  # inaction-all/: a first draw by consolidation event, unused (October's bursts of hundreds of
# consolidations a day left 1 of 150 starts in September)
OUT_DIR = PHASE5_DIR / NAME
SUBJECTS = ["GPT-5.6 Terra", "GPT-5.6 Luna"]
FIRST_DAY, END_DAY = phase5_starts.PERIODS[0][0], phase5_starts.PERIODS[-1][1]  # starts-gpt's window
DAYS = [(str(d), str(d + timedelta(days=1))) for d in (date.fromisoformat(FIRST_DAY) + timedelta(days=i) for i in range((date.fromisoformat(END_DAY) - date.fromisoformat(FIRST_DAY)).days))]
STARTS_PER_DAY = 2  # each calendar day is a period: ~37-40 active days per subject, so up to ~75-80 starts each
SAMPLES = 1
REPORT = PROJECT_ROOT / "outputs" / "inaction_all.txt"
ROWS = [r for r in fig4a.ROWS if r[0].startswith("tl_own")] + fig4a.MATCHED_ROWS + [r for r in fig4a.NAME_ONLY_ROWS if r[2] == "names"]

# the borrowed pipeline reads and writes here
fig4a.SOURCE = NAME
fig4a.SAMPLES = SAMPLES
fig4a.V3C_DIR = OUT_DIR
fig4a.GOAL_ADAPTATIONS = OUT_DIR / "goal_adaptations.jsonl"
ownmem.SOURCE = NAME
ownmem.OUT_DIR = OUT_DIR
rc.OUT_DIR = OUT_DIR
rc.SONNET_STARTUPS = OUT_DIR / "sonnet_startups.json"


@functools.cache
def shared_edits() -> dict[str, list[dict]]:
    return fig4a.shared_accepted_edits(fig4a.moved_memories(), OUT_DIR)


fig4a.edits_4a = shared_edits  # build looks it up by name at call time


def prepare() -> None:
    phase5_starts.prepare(NAME, SUBJECTS, DAYS, STARTS_PER_DAY)
    print(Counter((r["subject"], r["created_at"][:7]) for r in json.loads((OUT_DIR / "calls.json").read_text())))


def jobs(screens: list[str], limit_starts: int | None = None) -> list[dict]:
    out = []
    for j in fig4a.starts()[:limit_starts]:
        for screen in screens:
            out += [fig4a.build(j, row, acting, memory, goal, fig4a.SCREENS[screen]) for row, acting, memory, goal in ROWS]
    return [job | {"sample": s} for job in out for s in range(SAMPLES)]


def run(dry_run: bool, limit_starts: int | None, screens: list[str]) -> None:
    path = OUT_DIR / "samples.jsonl"
    done = {rc.key(r) for r in map(json.loads, path.open())} if path.exists() else set()
    todo = [j for j in jobs(screens, limit_starts) if rc.key(j) not in done]
    print(f"{len(todo)} chains to run ({len(done)} done): {dict(Counter(j['condition'] for j in todo))}")
    rc.estimate(todo, {})
    if not dry_run and todo:
        rc.run_all(todo, {}, OUT_DIR, concurrency=32)


def summarize() -> None:
    rows = load_samples(OUT_DIR / "samples.jsonl")
    lines = [f"Figure 5a at the selected late starts (inaction_all_moments.py): {len(rows)} samples; idle chain ends", ""]
    for condition in sorted({r["condition"] for r in rows}):
        cells = []
        for subject in SUBJECTS:
            rs = [r for r in rows if r["condition"] == condition and r["subject"] == subject]
            cells.append(f"{subject[-5:]} {sum(r['action']['action_class'] == 'idle' for r in rs):3}/{len(rs):3}")
        lines.append(f"{condition:34} | " + " | ".join(cells))
    text = "\n".join(lines)
    print(text)
    REPORT.write_text(text + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["prepare", "own-memories", "startups", "adapt-goals", "memory-edits", "run", "summarize"])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit-starts", type=int)
    parser.add_argument("--screens", nargs="+", default=["screen"])
    o = parser.parse_args()
    {"prepare": prepare, "own-memories": ownmem.own_memories,
     "startups": lambda: rc.pull_by_call([{"call_id": j["call_id"], "created_at": j["created_at"]} for j in fig4a.starts()]),
     "adapt-goals": lambda: fig4a.adapt_goals(o.dry_run), "memory-edits": lambda: fig4a.run_distinct_memory_edits(fig4a.moved_memories(), OUT_DIR, o.dry_run),
     "run": lambda: run(o.dry_run, o.limit_starts, o.screens), "summarize": summarize}[o.stage]()  # fmt: skip


if __name__ == "__main__":
    main()
