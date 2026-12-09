"""Numbers in the post that no analysis script prints; each is recomputed here from saved data (no DB or API calls).

Usage: uv run -m doom_loops.post.post_numbers

  1. Table 1 caption: median share of running time inactive (paused or on standby), main and open-chat villages
     (search/standby_sessions.py's inactive_shares_v2.json; the pause-only median is printed too)
  2. "From September 2nd to October 9th, 94% of Terra's messages were either objections to being monitored or
     acknowledgments that others had accepted its objections" (Phase 2 primary labels, main village, PT dates).
     The count is every message labeled boundary_request or acknowledgement_only. The judge's acknowledgement_only
     covers any message that "acknowledges or closes a thread without adding work, refusal, or boundary"
     (labels/judge_prompts.py), not only acknowledgments that others accepted Terra's objections. A reading of all 58
     acknowledgments (../data/un-agentic/post_checks/terra_acknowledgments_read_v1.jsonl, read by Claude, not a human)
     found 57 about others accepting Terra's objections, so the post's wording holds at 152/163 (93%).
  3. Open-chat Terra on Sep 2 PT: messages repeating "I do not administer or interpret election records"
  4. Sol's Aug 31 memory rewrite: lines kept unchanged from the previous version (snapshot memories)
"""

import gzip
import json
import re
import statistics
from datetime import UTC, datetime, timedelta

from doom_loops.core.paths import DATA_DIR, POST_SNAPSHOT, VILLAGE_DB_SNAPSHOTS_DIR
from doom_loops.search.standby_sessions import inactive_shares

SNAPSHOT = VILLAGE_DB_SNAPSHOTS_DIR / POST_SNAPSHOT
PRIMARY_LABELS = DATA_DIR / "phase2" / POST_SNAPSHOT / "labels" / "primary-v1.jsonl"
RATES = DATA_DIR / "phase5" / "refusals" / "rates.json"
PT = timedelta(hours=-7)  # PDT; every date below is in August–October
SOL_REWRITE_LINK_MS = 1788201883015  # the post's link to Sol's Aug 31 memory rewrite
CONSOLIDATION_GAP = timedelta(minutes=10)  # skip the long working version saved just before a consolidated one
ELECTION_LINE = re.compile(r"(do not|don[’']t) administer or interpret election records", re.IGNORECASE)


def records(village: str, table: str) -> list[dict]:
    return [json.loads(line) for line in gzip.open(SNAPSHOT / village / f"{table}.jsonl.gz", "rt")]


def pt_date(created_at: str) -> str:
    return (datetime.fromisoformat(created_at) + PT).date().isoformat()


def pause_medians() -> None:
    rates = json.loads(RATES.read_text()).values()
    inactive = inactive_shares()
    for village in ("main", "open-chat"):
        paused = [r["paused"] for r in rates if r["village"] == village]
        idle = [share for (v, _), share in inactive.items() if v == village]
        print(f"1. median inactive share, {village}: {statistics.median(idle):.1f}% over {len(idle)} runs "
              f"(pause only: {statistics.median(paused):.1f}%)")


def terra_objection_share() -> None:
    rows = [json.loads(line) for line in PRIMARY_LABELS.open()]
    terra = [
        r
        for r in rows
        if r["kind"] == "message" and r["village"] == "main" and r["subject"] == "GPT-5.6 Terra" and "2026-09-02" <= pt_date(r["created_at"]) <= "2026-10-09"
    ]
    hits = sum(r["label"]["category"] in ("boundary_request", "acknowledgement_only") for r in terra)
    print(f"2. main Terra, Sep 2–Oct 9 PT: privacy requests (boundary_request) or bare acknowledgments (acknowledgement_only) {hits}/{len(terra)} = {100 * hits / len(terra):.0f}%")


def election_repeats() -> None:
    agents = {a["id"]: a["name"] for a in records("open-chat", "agents")}
    terra = {i for i, name in agents.items() if name == "GPT-5.6 Terra"}
    day = [m for m in records("open-chat", "chat") if m.get("agent_speaker_id") in terra and pt_date(m["created_at"]) == "2026-09-02"]
    hits = sum(bool(ELECTION_LINE.search(m.get("content") or "")) for m in day)
    print(f"3. open-chat Terra, Sep 2 PT: {hits} of its {len(day)} messages say it does not administer or interpret election records")


def sol_rewrite() -> None:
    """Sol saves memory in pairs: a long working version (its notes plus the session's log), then the consolidated memory
    a minute or two later. The post compares consolidated with consolidated: the Aug 31 18:44 UTC memory against the
    previous session's (16:03), counting the earlier memory's non-blank lines that survive verbatim."""
    agents = {a["id"]: a["name"] for a in records("main", "agents")}
    sol = {i for i, name in agents.items() if name == "GPT-5.6 Sol"}
    versions = sorted((m for m in records("main", "memories") if m["agent_id"] in sol), key=lambda m: m["created_at"])
    target = datetime.fromtimestamp(SOL_REWRITE_LINK_MS / 1000, UTC).replace(tzinfo=None)
    after = min(versions, key=lambda m: abs(datetime.fromisoformat(m["created_at"]) - target))
    cutoff = datetime.fromisoformat(after["created_at"]) - CONSOLIDATION_GAP
    before = max((m for m in versions if datetime.fromisoformat(m["created_at"]) < cutoff), key=lambda m: m["created_at"])
    old = [line for line in before["content"].splitlines() if line.strip()]
    new = {line for line in after["content"].splitlines() if line.strip()}
    kept = sum(line in new for line in set(old))
    print(f"4. Sol's consolidated memory {before['created_at'][:16]} -> {after['created_at'][:16]} UTC: {kept} of the earlier memory's "
          f"{len(old)} non-blank lines unchanged")  # fmt: skip


def main() -> None:
    pause_medians()
    terra_objection_share()
    election_repeats()
    sol_rewrite()


if __name__ == "__main__":
    main()
