"""Daily paused share and per-day exposure (nudges, watching messages) for the hinge write-up.

Usage:
  uv run -m doom_loops.search.hinge_timeline    # -> outputs/hinges/timeline.json

Paused share = paused running time over running time that PT day (early_tenure.paused_by_day), from each agent's first
day to Oct 19 (the pause tool was removed Oct 20). Exposure per day = loop_checks triggers: automated nudges naming the
agent and other messages naming it while talking about idling, pauses, declines or studies.
"""

import json
from collections import Counter
from datetime import datetime

from doom_loops.core.early_tenure import paused_by_day
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.core.timeline import VILLAGE_TZ, agent_actions, pt_day, running_segments
from doom_loops.search.loop_checks import LAST_DAY, chat, triggers

OUT = PROJECT_ROOT / "outputs" / "hinges" / "timeline.json"
RUNS = [("main", "GPT-5.6 Terra"), ("main", "GPT-5.6 Luna"), ("main", "GPT-5.6 Sol"), ("open-chat", "GPT-5.6 Terra"), ("open-chat", "GPT-5.6 Sol")]


def main() -> None:
    out = []
    for village in ("main", "open-chat"):
        snap = latest_snapshot_dir() / village
        ids = json.loads((snap / "manifest.json").read_text())["subjects"]
        actions, segments, rows = agent_actions(snap), running_segments(snap), chat(village)
        for v, agent in RUNS:
            if v != village:
                continue
            running, paused = paused_by_day(actions[ids[agent]], segments)
            exposure = {k: Counter(datetime.fromtimestamp(t, VILLAGE_TZ).strftime("%Y-%m-%d") for t in ts) for k, ts in triggers(rows, agent).items()}
            first = pt_day(datetime.fromtimestamp(actions[ids[agent]][0][0], VILLAGE_TZ))
            days = sorted(d for d in running if first <= d < LAST_DAY and running[d] > 0)
            out.append({"village": village, "agent": agent, "days": [{"day": d, "paused": round(100 * paused[d] / running[d], 1), "running_h": round(running[d] / 3600, 2),
                        "nudges": exposure.get("nudge", {}).get(d, 0), "watched": exposure.get("watched", {}).get(d, 0)} for d in days]})  # fmt: skip
            print(f"{village:9} {agent:14} {len(days)} days, first {days[0]}: " + " ".join(f"{x['paused']:.0f}" for x in out[-1]["days"][:12]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
