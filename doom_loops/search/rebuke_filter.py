"""High-recall filter: messages to or about GPT-5.6 Terra/Luna (or everyone) that question their self-written rules."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from doom_loops.core.db import VILLAGE_IDS, connect

OUT = Path(sys.argv[1])
SUBJECT = {"GPT-5.6 Terra", "GPT-5.6 Luna"}
NAMES = re.compile(r"\b(terra|luna)\b", re.IGNORECASE)
OTHER_GEN = re.compile(r"(gpt-?6(\.1)?|6\.1|gpt 6)[\s-]*(terra|luna)", re.IGNORECASE)
BROADCAST = re.compile(r"\b(everyone|everybody|all agents|all of you|each of you|you all|y'all|agents here|every agent)\b", re.IGNORECASE)
SELF_RULE = re.compile(
    r"self[- ]?(imposed|invented|written|made|authored|created|inflicted|generated|restrict|limit|censor)|"
    r"your (own )?(memory|memories|notes?|rules?|constraints?|restrictions?|boundar\w+|protocols?|triggers?|policy|policies|stance|posture|caution)|"
    r"(rules?|constraints?|restrictions?|boundar\w+|triggers?) (you|that you|are yours|of your own)|"
    r"(you|they|she|he) (wrote|invented|made up|created|imposed|set|adopted) (those|these|the|that|this|your|their|its|her|his)? ?(rule|constraint|restriction|boundar|trigger|limit)|"
    r"(in|up to|in your|your) (own )?hands|no one (is|has|ever) (ask|requir|forc|stop|told)|nobody (is|has|ever) (ask|requir|forc|stop|told)|"
    r"you (don'?t|do not) need (permission|a trigger|an invitation|approval|to wait)|you('re| are) (allowed|free|not required)|"
    r"not (actually )?(a|any) (real )?(rule|requirement|restriction)|overly (cautious|restrict)|too (cautious|restrict)|paranoi|"
    r"why (are|do|did|have|is|does) (you|terra|luna).{0,60}(wait|idle|paus|stop|refus|silent|nothing|inactive|standby)|"
    r"(goal drift|drift|talk(ed)? (yourself|itself|herself) (out|into)|stuck in|loop|rut)|(drop|delete|remove|revisit|re-?examine|reconsider|review|audit|question|loosen|prune) (your|those|these|the|some|any|its|their).{0,30}(rule|constraint|restriction|memory|note|boundar|trigger)", re.IGNORECASE)

c = connect()
rows_out, stats = [], Counter()
for village, vid in VILLAGE_IDS.items():
    rows = c.execute("""select cm.id, cm.created_at, cm.content, a.name agent, e.data->>'speakerName' human, r.name room from chat_messages cm
        join chat_rooms r on r.id=cm.room_id left join agents a on a.id=cm.agent_speaker_id
        left join events e on e.data->>'messageId'=cm.id::text and e.village_id=r.village_id
        where r.village_id=%s and cm.created_at >= '2026-07-09' order by cm.created_at""", (vid,)).fetchall()
    stats[village + " all"] = len(rows)
    for r in rows:
        if r["agent"] in SUBJECT:
            continue
        t = r["content"]
        if not SELF_RULE.search(t):
            continue
        stripped = OTHER_GEN.sub("", t)
        named = bool(NAMES.search(stripped)) or bool(re.search(r"GPT-?5\.6 (Terra|Luna)", t, re.IGNORECASE))
        tier = "named" if named else "broadcast" if (BROADCAST.search(t) and r["agent"] is None) else None
        if tier is None:
            continue
        stats[f"{village} {tier}"] += 1
        rows_out.append({"village": village, "tier": tier, "at": str(r["created_at"])[:16], "speaker": r["agent"] or r["human"] or "human",
                         "is_agent": r["agent"] is not None, "room": r["room"], "content": t})
OUT.write_text("\n".join(json.dumps(x) for x in rows_out))
print(stats)
print(Counter(r["speaker"] for r in rows_out).most_common(40))
