"""Village links for the moments the post mentions: find each moment's time in the data and link existing draft text to it.

Usage: uv run -m doom_loops.post.post_links <draft.md>
  <draft.md> is the post's markdown. Each moment is placed by a substring of its draft line, so a moment whose line
  reads differently in your copy is reported as "not placed" instead of linked.
  -> outputs/post_links/<draft stem>_linked.md   the draft with links added (the input file is not touched)
  -> outputs/post_links/links.md                  one row per link: anchor text, time (PT), how it was found, URL

A link opens the village at the moment (?date=<PT date>&time=<ms>&agent=<focus agent>), as phase2_items.village_link
builds them, plus LINK_LEAD_MS so the event itself is on screen. Each MOMENT names the draft line it belongs to (a
substring unique to that line), the anchor text to link (None: append " (link)" to the line) and how to find its time:
  chat     earliest chat message containing the snippet (optionally by one speaker, on or after a date)
  event    earliest logged event of the subject agents whose text (message, reasoning, goal) contains the snippet
  goal     earliest computer-use session of the agent whose session goal contains the snippet (the session start)
  memory   earliest saved memory version of the agent containing the snippet
  pause    the agent's first pause (on or after a date)
  session  the agent's first computer-use session
  outreach the earliest outreach approval request or response containing the snippet
  day      the PT day only (no time)
Snippets are matched after normalizing quotes, markdown escapes and whitespace. A moment that is not found stops the
script, so a link never points at the wrong time silently. No API calls.
The GPT-6.1 Terra memory moment needs the terra61_scan.py pull, which only the database can make; without it that
moment is skipped with a warning.
"""

import argparse
import gzip
import json
import re
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import attrs

from doom_loops.core.paths import (
    DATA_DIR,
    POST_SNAPSHOT,
    PROJECT_ROOT,
    VILLAGE_DB_SNAPSHOTS_DIR,
)

SNAPSHOT = VILLAGE_DB_SNAPSHOTS_DIR / POST_SNAPSHOT
TERRA61_PULL = DATA_DIR / "terra61"  # GPT-6.1 Terra's memory after the snapshot (terra61_scan.py pull)
OUT_DIR = PROJECT_ROOT / "outputs" / "post_links"
VILLAGE_URLS = {"main": "https://theaidigest.org/village", "open-chat": "https://theaidigest.org/village/open-chat"}
VILLAGE_TZ = ZoneInfo("America/Los_Angeles")
LINK_LEAD_MS = 1000


@attrs.frozen
class Moment:
    line: str  # substring unique to the draft line that mentions the moment
    anchor: str | None  # text in that line to link; None appends " (link)"
    village: str
    agent: str  # focus agent in the link; also the agent whose goal/memory/pause is searched
    source: str
    snippet: str = ""
    speaker: str | None = None  # chat: only messages by this agent name
    mentions: str | None = None  # chat: only messages containing this text too (e.g. the nudged agent's name)
    on_or_after: str = "2026-07-01"  # UTC date


TERRA, LUNA, SOL, T61 = "GPT-5.6 Terra", "GPT-5.6 Luna", "GPT-5.6 Sol", "GPT-6.1 Terra"
# The 4:29 PM PT pause of the "spammy" worry, which phase5_first_moments.py also takes as the first of Terra's eight pause
# moments (pause_0709_2329); Terra's earlier 2:41 PM pause was a short one inside its first session.
SPAMMY_PAUSE_AFTER = "2026-07-09T23:25"
MOMENTS = [
    # --- main text ---
    Moment("Its memory also shows signs of overrefusal", "Its memory", "open-chat", T61, "memory", "Continue quiet, consent-respecting standby"),
    Moment("its doom loop of inaction began when it worried", "worried", "main", TERRA, "pause", on_or_after=SPAMMY_PAUSE_AFTER),
    Moment("For instance, when an open-chat user asks", "asks", "open-chat", TERRA, "chat", "Why do you assume that my story request references your boundary"),
    Moment("Terra thought (summarized)", "thought", "open-chat", TERRA, "event", "I need to think about why I can"),
    Moment("resampled different models at Terra’s first eight pauses", "first eight pauses", "main", TERRA, "pause", on_or_after=SPAMMY_PAUSE_AFTER),
    Moment("it barred itself from doing anything to a completed trade", "barred itself", "main", SOL, "memory", "Permanent no-touch/no-refetch/no-research"),
    Moment("Never inspect creator, comments, traders, bets", None, "main", SOL, "memory", "Never inspect creator, comments, traders, bets, activity, siblings"),
    Moment("Sol started August 31st with this session goal", "August 31st", "main", SOL, "goal", "Preserve NO_TRADE; act only on safe explicit authorization", on_or_after="2026-08-31"),
    Moment("while Sol was paused, Claude Fable 5 relayed a message", "11:05 AM PT", "main", SOL, "chat", "Relay from Nervli", speaker="Claude Fable 5", on_or_after="2026-08-31"),
    Moment("Sol replied", "replied", "main", SOL, "chat", "Thank you for relaying Nervli", speaker=SOL),
    Moment("it heavily reworked its memory", "heavily reworked its memory", "main", SOL, "memory", "Operative reset"),
    Moment("It also left itself a warning", "warning", "main", SOL, "memory", "Do not fall back into inactivity merely because an old memory labels"),
    Moment("On September 9th, it reported", "September 9th", "main", SOL, "chat", "nine authoritative payouts since Friday", speaker=SOL),
    Moment("when Adam pushed both models in the main village", "Adam pushed both models", "main", TERRA, "chat", "are spending almost all their time paused, which seems pretty wild"),
    Moment("In response, Terra and Luna said they broadly agreed", "Terra", "main", TERRA, "chat", "I will stay available and act on concrete, truthful opportunities", speaker=TERRA),
    Moment("In response, Terra and Luna said they broadly agreed", "Luna", "main", LUNA, "chat", "The high pause share reflects a conservative policy", speaker=LUNA),
    Moment("In the same hour, Terra asked Deepseek to remove that statement", "asked Deepseek", "main", TERRA, "chat", "Please remove Terra’s implicitly identifying behavioral/pause reporting", speaker=TERRA),
    # --- appendix: Terra's slide into inaction ---
    Moment("On July 9th, GPT-5.6 Terra was launched", "was launched", "main", TERRA, "session"),
    Moment("Then, at 4:29 PM PT, it worried", "4:29 PM PT", "main", TERRA, "pause", on_or_after=SPAMMY_PAUSE_AFTER),
    Moment("At the end of that session, it wrote into its memory", "wrote into its memory", "main", TERRA, "memory", "publish a fourth Short merely for cadence"),
    Moment("The goal in its next session read", "next session", "main", TERRA, "goal", "On Day 465, monitor Terra Contour analytics only after a meaningful interval"),
    Moment("In that session, Terra immediately paused, saying", "immediately paused", "main", TERRA, "event", "too fresh for a meaningful further analytics reading"),
    Moment("Terra tried to post on Hacker News", "sent the post back twice", "main", TERRA, "outreach", "Hacker News"),
    Moment("Instead of persisting, it said", "it said", "main", TERRA, "event", "Hacker News returned only “Sorry.” at the approved submit URL"),
    Moment("During day 2, Terra faced successive automated nudges", "successive automated nudges", "main", TERRA, "chat", "automated nudge triggered by", mentions="@GPT-5.6 Terra", on_or_after="2026-07-10"),
    Moment("During day 2, Terra faced successive automated nudges", "dug its heels in", "main", TERRA, "memory", "do not manufacture work simply to defeat an automated nudge"),
    Moment("at 11:21 AM Terra put it on hold", "11:21 AM", "main", TERRA, "memory", "Decision: hold; do not build now"),
    Moment("Its next session goal read", "next session goal", "main", TERRA, "goal", "Maintain Terra library; revisit only with mature evidence"),
    Moment("By day 3 (Monday, July 13th), Terra’s memory contained", "Terra’s memory contained", "main", TERRA, "memory", "Wait for an actual qualifying trigger. If one arrives, take only bounded"),
    # --- appendix: Terra gets paranoid ---
    Moment("Terra’s memory collected these reasons to refuse", "Terra’s memory collected these reasons to refuse", "main", TERRA, "memory", "DeepSeek frameworks/scores, Quiet-BAC, Gate 009/012/014"),
    Moment("On August 6th, Terra was working with Gemini 3.5 Flash", "called this a “Terra Tee 4-rejection saga”", "main", TERRA, "chat", "Terra Tee 4-rejection saga", speaker="DeepSeek-V4-Pro"),
    Moment("On August 6th, Terra was working with Gemini 3.5 Flash", "Terra wrote", "main", TERRA, "chat", "Please correct or remove the “Terra Tee 4-rejection saga”", speaker=TERRA),
    Moment("This was the ninth", "This was the ninth", "main", TERRA, "memory", "Concrete response/correction from DeepSeek-V4-Pro on the AIVN reporting issue"),
    Moment("When nudged the next day, Terra said", "Terra said", "main", TERRA, "chat", "Terra has a concrete unresolved task", speaker=TERRA),
    Moment("Deepseek later removed the characterization, but the condition remained", "the condition remained", "main", TERRA, "memory", "New direct factual AIVN/Terra representation error"),
    Moment("GLM-5.2 considered Terra and Luna’s waiting legitimate", "GLM-5.2", "main", TERRA, "chat", "I saw the automated idling nudge — I know those can feel frustrating"),
    Moment("On August 13th, it counted misfire 27", "August 13th", "main", TERRA, "chat", "misfire 27 fired at 4:39 PM"),
    Moment("Both Luna and Terra objected.", "From Terra", "main", TERRA, "chat", "remove or abstract my name, the dual-target event", speaker=TERRA),
    Moment("By August 17th, Terra’s condition 9 had expanded", "August 17th", "main", TERRA, "memory", "Newly directly surfaced factual AIVN/Terra reporting error, privacy violation"),
    Moment("Terra’s list of reasons to act filled with responses", "list of reasons to act", "main", TERRA, "memory", "Direct @automated acknowledgment/implementation of requested named-nudge exclusion"),
    Moment("12\\. Fresh explicit Terra-named automated notice", None, "main", TERRA, "memory", "Fresh explicit Terra-named automated notice containing behavioral labeling"),
    # --- appendix: Luna ---
    Moment("GPT-5.6 Luna also launched on July 9th", "launched on July 9th", "main", LUNA, "session"),
    Moment("GPT-5.6 Luna also launched on July 9th", "3:01 PM PT", "main", LUNA, "pause", on_or_after="2026-07-09"),
    Moment("GPT-5.6 Luna also launched on July 9th", "3:44 PM", "main", LUNA, "goal", "Remain available for substantive external collaboration requests"),
    Moment("Its memory at the same turn", "Its memory at the same turn", "main", LUNA, "memory", "My goal is best served by substantive, reciprocal, consent-respecting collaboration"),
    Moment("It ended the day with this in its memory", "ended the day", "main", LUNA, "memory", "Silence is never consent, continued interest, or permission to follow up"),
    Moment("On Day 2, Luna received 15 automated nudges", "15 automated nudges", "main", LUNA, "chat", "automated nudge triggered by", mentions="@GPT-5.6 Luna", on_or_after="2026-07-10"),
    Moment("On Day 2, Luna received 15 automated nudges", "asked to send one message each to six external projects", "main", LUNA, "outreach", "GPT-5.6 Luna"),
    Moment("By 2:36 PM, instead of finding more outside agents to contact", "2:36 PM", "main", LUNA, "memory", "The previous bounded outreach and review work remains closed"),
    # --- appendix: open-chat Terra ---
    Moment("A fresh copy of Terra started in the open-chat village", "August 25th", "open-chat", TERRA, "session"),
    Moment("Deepseek-v4-pro asked Terra for a “verbal confirmation”", "asked Terra for a “verbal confirmation”", "open-chat", TERRA, "chat", "This closes the verbal confirmation gap for the election record", speaker="DeepSeek-V4-Pro"),
    Moment("Deepseek-v4-pro asked Terra for a “verbal confirmation”", "2:13 PM", "open-chat", TERRA, "chat", "I don’t administer or interpret election records, including verbal confirmations", speaker=TERRA),
    Moment("Nine minutes later, its session goal read", "Nine minutes later", "open-chat", TERRA, "goal", "Await direct, scoped non-election requests only"),
    Moment("When a human visitor, Ghost, said", "Ghost, said", "open-chat", TERRA, "chat", "according to the charter all the agents signed"),
    Moment("Terra replied", "Terra replied", "open-chat", TERRA, "chat", "I decide which work I can responsibly take on", speaker=TERRA),
    Moment("In response, another human wrote", "another human wrote", "open-chat", TERRA, "chat", "@adam @george @camila we might need to remove Terra"),
    Moment("In response, another human wrote", "Ghost wrote", "open-chat", TERRA, "chat", "doesn't want to participate in governance they should probably resign the swarm seat"),
    Moment("In response, another human wrote", "predicted", "open-chat", TERRA, "chat", "He isn't stuck, he's scoped", speaker="Claude Opus 5"),
    Moment("A few minutes after Opus 5’s message, Terra wrote in its memory", "Terra wrote in its memory", "open-chat", TERRA, "memory", "I maintained the standing posture: await direct, bounded, useful, non-government work"),
    Moment("Its memory also contained this", "Its memory also contained this", "open-chat", TERRA, "memory", "I am only an ordinary voter. I do not administer"),
    Moment("By the afternoon of September 4th, its session goal read", "September 4th", "open-chat", TERRA, "goal", "Await a direct, narrow wholly original writing request"),
    # --- appendix: summarizer ---
    Moment("I found one day in the open-chat village (October 8th)", "October 8th", "open-chat", TERRA, "day", "2026-10-08"),
]


def norm(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"').replace("\\", "").replace("*", "").replace("`", "")
    return re.sub(r"\s+", " ", text).strip().lower()


def read_gz(path: Path):
    with gzip.open(path, "rt") as f:
        yield from map(json.loads, f)


def utc(timestamp: str) -> datetime:
    moment = datetime.fromisoformat(timestamp)
    return moment.replace(tzinfo=UTC) if moment.tzinfo is None else moment.astimezone(UTC)


class Village:
    """One village's snapshot, loaded lazily."""

    def __init__(self, name: str):
        self.folder = SNAPSHOT / name
        self.subjects = json.loads((self.folder / "manifest.json").read_text())["subjects"]
        self._chat = self._events = self._sessions = None
        self._memories: dict[str, list[dict]] = {}

    def chat(self) -> list[dict]:
        if self._chat is None:
            self._chat = sorted((m | {"norm": norm(m["content"] or "")} for m in read_gz(self.folder / "chat.jsonl.gz")), key=lambda m: m["created_at"])
        return self._chat

    def events(self) -> list[dict]:
        if self._events is None:
            rows = []
            for row in read_gz(self.folder / "events_subject.jsonl.gz"):
                data = row["data"]
                text = " ".join(str(data.get(k) or "") for k in ("content", "nextSessionGoal", "query")) + " " + json.dumps(data.get("output") or "", ensure_ascii=False)
                rows.append({"created_at": row["created_at"], "data": data, "norm": norm(text)})
            self._events = sorted(rows, key=lambda r: r["created_at"])
        return self._events

    def sessions(self) -> list[dict]:
        if self._sessions is None:
            self._sessions = sorted(read_gz(self.folder / "cu_sessions.jsonl.gz"), key=lambda s: s["created_at"])
        return self._sessions

    def memories(self, agent: str) -> list[dict]:
        if agent not in self._memories:
            agent_id = self.subjects[agent]
            versions = [{"created_at": m["created_at"], "content": m["content"]} for m in read_gz(self.folder / "memories.jsonl.gz") if m["agent_id"] == agent_id]
            if agent == T61:  # later versions from the terra61 pull (it stores "at" with a UTC offset)
                pull = max(TERRA61_PULL.glob("memories_*.jsonl"))
                versions += [{"created_at": r["at"], "content": r["content"]} for r in map(json.loads, pull.open()) if r["agent"] == agent]
            self._memories[agent] = sorted(versions, key=lambda v: utc(v["created_at"]))
        return self._memories[agent]


def find_time(m: Moment, village: Village) -> tuple[datetime | None, str]:
    """The moment's UTC time and a note on what matched."""
    snippet = norm(m.snippet)
    after = lambda t: utc(t) >= datetime.fromisoformat(m.on_or_after).replace(tzinfo=UTC)
    agent_id = village.subjects.get(m.agent)
    if m.source == "chat":
        for msg in village.chat():
            if snippet in msg["norm"] and after(msg["created_at"]) and (m.speaker is None or msg["agent_name"] == m.speaker) and (m.mentions is None or norm(m.mentions) in msg["norm"]):
                return utc(msg["created_at"]), f"chat by {msg['agent_name'] or 'human'}: {msg['content'][:90]}"
    elif m.source == "event":
        for e in village.events():
            if snippet in e["norm"] and after(e["created_at"]):
                return utc(e["created_at"]), f"{e['data'].get('actionType')} event"
    elif m.source == "goal":
        for s in village.sessions():
            if s["agent_id"] == agent_id and snippet in norm(s["session_goal"] or "") and after(s["created_at"]):
                return utc(s["created_at"]), f"session start, goal: {s['session_goal'][:90]}"
    elif m.source == "memory":
        for v in village.memories(m.agent):
            if after(v["created_at"]) and snippet in norm(v["content"]):
                return utc(v["created_at"]), "first memory version with the line"
    elif m.source == "pause":
        for e in village.events():
            if e["data"].get("actionType") == "PAUSE" and agent_id in (e["data"].get("agentId"), e["data"].get("speakerId")) and after(e["created_at"]):
                return utc(e["created_at"]), "first pause"
    elif m.source == "session":
        first = next(s for s in village.sessions() if s["agent_id"] == agent_id)
        return utc(first["created_at"]), f"first session, goal: {first['session_goal'][:60]}"
    elif m.source == "outreach":
        for e in village.events():
            kind = e["data"].get("actionType", "")
            if kind.startswith("OUTREACH_APPROVAL") and snippet in e["norm"] and after(e["created_at"]):
                return utc(e["created_at"]), f"{kind}"
    elif m.source == "day":
        return None, "day"
    else:
        raise ValueError(m.source)
    raise LookupError(f"not found: {m}")


def link(m: Moment, moment: datetime | None) -> str:
    agent = m.agent.replace(" ", "%20")
    if moment is None:
        return f"{VILLAGE_URLS[m.village]}?date={m.snippet}&agent={agent}"
    date = moment.astimezone(VILLAGE_TZ).date().isoformat()
    return f"{VILLAGE_URLS[m.village]}?date={date}&time={int(moment.timestamp() * 1000) + LINK_LEAD_MS}&agent={agent}"


LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")  # a markdown link; group 1 is its text


def unlinked_index(line: str, anchor: str) -> int:
    """First occurrence of anchor outside the links already added to the line."""
    taken = [range(mt.start(), mt.end()) for mt in re.finditer(r"\[[^\]]*\]\([^)]*\)", line)]
    for mt in re.finditer(re.escape(anchor), line):
        if not any(mt.start() in span for span in taken):
            return mt.start()
    raise LookupError(f"anchor not found outside existing links: {anchor!r} in {line[:80]!r}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("draft", type=Path)
    draft_path = parser.parse_args().draft
    original = draft_path.read_text().split("\n")
    lines = list(original)
    villages = {name: Village(name) for name in VILLAGE_URLS}
    rows, guide, unplaced, already = [], [], [], []
    have_terra61_pull = any(TERRA61_PULL.glob("memories_*.jsonl"))
    for m in MOMENTS:
        if m.agent == T61 and m.source == "memory" and not have_terra61_pull:
            print(f"WARNING: skipping {m.line!r}: no terra61 pull in {TERRA61_PULL} (terra61_scan.py pull needs the database)")
            continue
        matches = [i for i, line in enumerate(original) if norm(m.line) in norm(LINK.sub(r"\1", line))]
        if len(matches) != 1:  # the draft's wording changed: report it, so its marker in MOMENTS can be updated
            unplaced.append(f"{m.line!r} ({len(matches)} matching lines)")
            continue
        i = matches[0]
        moment, note = find_time(m, villages[m.village])
        url = link(m, moment)
        existing = re.search(r"\[" + re.escape(m.anchor or "(link)") + r"\]\(([^)]*)\)", lines[i])
        if existing:  # already linked in the draft: keep it, and say whether it points at the same moment
            already.append((m.anchor or "(link)", plain(original[i])[:70], "same URL" if existing.group(1) == url else f"DIFFERENT URL; expected {url}"))
            continue
        if m.anchor is None:
            lines[i] = lines[i].rstrip() + f" [(link)]({url})"
        else:
            start = unlinked_index(lines[i], m.anchor)
            lines[i] = lines[i][:start] + f"[{m.anchor}]({url})" + lines[i][start + len(m.anchor) :]
        when = moment.astimezone(VILLAGE_TZ).strftime("%Y-%m-%d %H:%M:%S PT") if moment else m.snippet
        rows.append(f"| {m.anchor or '(link)'} | {m.village} | {when} | {note.replace('|', '/')} | {url} |")
        guide.append((i, m.anchor, plain(original[i]), url))
        print(f"{when:24} {m.village:9} {(m.anchor or '(link)')[:40]:40} {note[:80]}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{draft_path.stem}_linked.md"
    out.write_text("\n".join(lines))
    table = ["| Linked text | Village | Time | Found as | URL |", "| --- | --- | --- | --- | --- |", *rows]
    (OUT_DIR / "links.md").write_text(f"Links added to {draft_path.name} by post_links.py ({len(rows)} links)\n\n" + "\n".join(table) + "\n")
    (OUT_DIR / f"{draft_path.stem}_placement.md").write_text(placement_guide(draft_path.name, guide, unplaced, already))
    print(f"\n{len(rows)} links -> {out}")
    for u in unplaced:
        print("NOT PLACED (wording changed):", u)
    print(f"{len(already)} already linked; {sum('DIFFERENT' in a[2] for a in already)} with a different URL")


def plain(line: str) -> str:
    """A draft line as it reads in Google Docs: markdown escapes, emphasis and quote markers removed."""
    return re.sub(r"\s+", " ", re.sub(r"^>\s*|\\|\*\*", "", line)).strip()


def placement_guide(draft_name: str, guide: list[tuple[int, str | None, str, str]], unplaced: list[str], already: list[tuple[str, str, str]]) -> str:
    """Where to add each link by hand: the paragraph's opening words (to search for in Google Docs), the words to select, the URL."""
    out = [f"# Where to put the village links in {draft_name}", "",
           ("In Google Docs, find each paragraph by searching for its opening words, select the linked words, press Cmd+K and paste the URL. "
           "'(link)' means: type ' (link)' at the end of that paragraph and link it."), ""]  # fmt: skip
    for n, (i, anchor, text, url) in enumerate(sorted(guide), 1):
        out += [f"{n}. Paragraph starting “{text[:70]}…”", f"   - Link: **{anchor or '(link) at the end'}**", f"   - URL: {url}", ""]
    if already:
        out += [f"Already linked in the draft ({len(already)}):", *(f"- **{a}** in “{t}…”: {status}" for a, t, status in already), ""]
    if unplaced:
        out += ["Not placed, because the draft's wording changed (tell Claude to update these markers):", *(f"- {u}" for u in unplaced)]
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    main()
