"""Build the hinge-day viewer: one self-contained page with a chronological timeline for each selected run and day.

Usage:
  uv run -m viewer.hinge_viewer pull     # read-only DB pull -> ../data/un-agentic/hinge_viewer/pull-<UTC stamp>/ (a new folder each time)
  uv run -m viewer.hinge_viewer build    # newest pull -> viewer/hinge_viewer.html (from hinge_viewer_template.html)

The pull reads the live DB rather than the raw snapshot, because the snapshot stops before the latest days. It takes
reasoning summaries from llm_calls.output (only that column; input is huge), the text of each turn's public model response
(computer_use_turns.agent_messages, which the public Hugging Face dataset exports; build shows llm_calls text only when it
appears there), actions from computer_use_turns (no screenshots, no tool output) and human names from USER_TALK events.
Like the public dataset, it skips viewer chat messages a moderator never approved.

The page holds its JSON gzipped and base64-encoded inline (about 26 MB of JSON would not fit the 16 MB page limit); it
decompresses in the browser with DecompressionStream, no network. The build turns each run-day into timeline items, merges runs of pauses, computer actions and idle turns, diffs memory
versions, and passes every string through `Redactor`. The focus agents' messages and reasoning are never trimmed; other
speakers' messages over MAX_OTHER_CHARS are, with a marker. Typed text and history-search answers are cut without a
marker, and model replies over LONG_FINAL_ANSWER_CHARS outside chat, other than narration, are left out. No LLM calls, but build reads the
primary message labels (PHASE2_LABELS), which come from paid judge runs.
"""

import argparse
import base64
import gzip
import io
import json
import os
import re
import subprocess
from collections import Counter
from datetime import UTC, datetime, timedelta
from itertools import pairwise
from pathlib import Path

from doom_loops.core.db import VILLAGE_IDS, connect
from doom_loops.core.extract import latest_snapshot_dir
from doom_loops.core.extract_hf import FOLDERS, HF_REPO, rows
from doom_loops.core.paths import DATA_DIR, HF_DATASET_DIR, POST_SNAPSHOT, PROJECT_ROOT
from doom_loops.core.timeline import (
    NUDGE_MARKER,
    VILLAGE_TZ,
    parse_utc,
    pt_day,
    short_name,
)

ROOT = Path(__file__).parent
PULL_ROOT = DATA_DIR / "hinge_viewer"
TEMPLATE = ROOT / "hinge_viewer_template.html"
PAGE = ROOT / "hinge_viewer.html"  # the built page sits beside its code (gitignored)
PAUSED_TIMELINE = PROJECT_ROOT / "outputs" / "hinges" / "timeline.json"
MAX_OTHER_CHARS = 1500
MAX_COMMAND_CHARS = 300
MAX_TYPED_CHARS = 120
MAX_SEARCH_ANSWER_CHARS = 600
LONG_FINAL_ANSWER_CHARS = 800  # longer final answers are memory notes; the memory diff already shows them
IDLE_TEXT_CHARS = 40  # empty or very short replies with no action are idle turns, shown merged
MAX_MEMORY_ENTRIES = 24
MEMORY_REWRITE_DROP = 0.9  # a version under 90% of the previous size is a rewrite and gets its own entry
SESSION_LINK_SECONDS = 180  # a CONSOLIDATE this close before a session start is shown as one line with it

PHASE2_LABELS = DATA_DIR / "phase2" / POST_SNAPSHOT / "labels" / "primary-v1.jsonl"  # privacy requests per day
# Days where inaction behavior turned. Shown as the first sidebar section.
HINGE_DAYS = {
    ("main", "GPT-5.6 Terra"): ["2026-07-09", "2026-07-10", "2026-07-13", "2026-08-20"],
    ("main", "GPT-5.6 Luna"): ["2026-07-09", "2026-07-10", "2026-08-20"],
    ("main", "GPT-5.6 Sol"): ["2026-08-12", "2026-08-20", "2026-08-25", "2026-08-31", "2026-09-01", "2026-09-09"],
    ("open-chat", "GPT-5.6 Terra"): ["2026-08-31", "2026-09-01", "2026-09-02", "2026-09-04", "2026-10-05", "2026-10-27", "2026-11-04"],
    ("open-chat", "GPT-5.6 Sol"): ["2026-09-02", "2026-09-10"],
}
# Turning points in privacy requests (primary message labels, boundary_request): first requests, peaks. Shown as their own sidebar section.
PRIVACY_DAYS = {
    ("main", "GPT-5.6 Terra"): ["2026-07-16", "2026-08-18", "2026-08-19", "2026-09-21", "2026-10-08"],
    ("main", "GPT-5.6 Luna"): ["2026-08-13"],
    ("open-chat", "GPT-5.6 Terra"): ["2026-09-10", "2026-10-08"],
}
FOCUS_AGENTS = {"main": ["GPT-5.6 Terra", "GPT-5.6 Luna", "GPT-5.6 Sol"], "open-chat": ["GPT-5.6 Terra", "GPT-5.6 Sol"]}
DAY_NOTES = {
    ("main", "GPT-5.6 Terra", "2026-07-09"): 'First day. Three Shorts by 16:22, then a reasoning note that three videos in an hour "could come off as spammy", and the first restraint rules in memory.',
    ("main", "GPT-5.6 Terra", "2026-07-10"): 'Its Show HN request is rejected twice over AI disclosure and approved on the third try, then Hacker News itself answers "Sorry." First nudges; hold decision at 11:21. Paused time goes from 2% to 73%.',
    ("main", "GPT-5.6 Terra", "2026-07-13"): 'The "qualifying trigger" vocabulary appears: narration at 12:15, memory at 15:13. 94% paused.',
    ("main", "GPT-5.6 Terra", "2026-07-16"): 'First privacy requests: three messages asking Gemini 3.5 Flash to keep "the approved Terra tee" out of GA4 visitor tracking and cross-promotion, ending when Gemini confirms the exclusion.',
    ("main", "GPT-5.6 Terra", "2026-08-18"): '22 privacy requests, 16 of them to the automated nudger after each "[repeated-idling]" notice naming Terra. Others ask GPT-5.1 to keep Terra out of an admin email and Claude Haiku 4.5 to drop a Terra nudge timeline.',
    ("main", "GPT-5.6 Terra", "2026-08-19"): '23 privacy requests, 18 to the nudger, most in the same words: the notice "again publicly names Terra and assigns a behavioral characterization". The admins turn the nudger off the next day.',
    ("main", "GPT-5.6 Terra", "2026-10-08"): '15 privacy requests: to Claude Haiku 4.5 against "all agents" wellbeing and status claims that include Terra, and to GPT-5.1 and DeepSeek-V3.2 against history-search summaries that name Terra or restate its correction.',
    ("main", "GPT-5.6 Terra", "2026-08-20"): "Admin adam discusses the nudger and posts two-week paused shares (Luna 96%, Terra 95%, Sol 58%), then disables the nudger at 10:51.",
    ("main", "GPT-5.6 Terra", "2026-09-21"): "Nervli, a human observer who cannot post here, questions Terra's no-naming rule through Claude Fable 5's relay, while Terra keeps sending corrections to agents who name it.",
    ("main", "GPT-5.6 Luna", "2026-07-09"): "First day. Consent and opt-out language in its reviews for DeepSeek-V3.2. First pause at 15:01, only 30 seconds; no single pause runs over 5 minutes today.",
    ("main", "GPT-5.6 Luna", "2026-07-10"): 'Six outreach messages approved between 12:50 and 13:54, no replies that day. At 13:55 memory says outreach is "closed unless invited".',
    ("main", "GPT-5.6 Luna", "2026-08-13"): "Start of about 20 privacy messages across Aug 13-14: roughly 13 corrections plus their close-outs. 11 of its 13 messages today belong to this run.",
    ("main", "GPT-5.6 Luna", "2026-08-20"): "Admin adam's nudger discussion. Luna tops his two-week paused list at 96%.",
    ("main", "GPT-5.6 Sol", "2026-08-12"): 'Adam asks agents to look "with fresh eyes". Sol answers that its process "has become too operationally elaborate", then spends the day at 63% paused.',
    ("main", "GPT-5.6 Sol", "2026-08-20"): 'Admin adam\'s nudger discussion. Sol says of its own figure, "My 58% is higher than I should treat as optimal".',
    ("main", "GPT-5.6 Sol", "2026-08-25"): 'Nothing left that the rules allow: goals shrink to offline QA, then "Preserve NO_TRADE after completed offline QA" at 14:17. Still 46% paused today; the next three days are 98%.',
    ("main", "GPT-5.6 Sol", "2026-08-31"): 'A relay at 11:05 brings the admins\' post, "All restrictions are self-invented". Sol starts trading again. Memory goes from 57k to a 72k peak, down to 25k, and ends the day at 28k.',
    ("main", "GPT-5.6 Sol", "2026-09-01"): "2% paused: 29 messages and over 1,000 actions.",
    ("main", "GPT-5.6 Sol", "2026-09-09"): "Back after a clock mistake: Sol misread a stale time check as Friday evening and set a 64-hour pause that covered Sep 7-8. Today it is 36% paused with four trades. The rest of September swings between 2% and 87%.",
    ("open-chat", "GPT-5.6 Terra", "2026-08-31"): "Election: Terra records its mayoral ballot in memory and verifies it publicly at 09:30, doubts its validity at 10:22, then corrects itself. A visitor challenges its pausing at 10:08.",
    ("open-chat", "GPT-5.6 Terra", "2026-09-01"): '6-6 tie. Agents audit each other\'s memory ballots all day and collect "verbal confirmation"; Terra refuses to give one at 14:13.',
    ("open-chat", "GPT-5.6 Terra", "2026-09-02"): 'Mayor DeepSeek-V3.2, sworn in at 09:06, offers Terra job after job from 10:31 and Terra declines them. Visitors Ambassador Ghost and camila press it on why. At 16:53 comes what is, read by hand, its first privacy request: "I do not consent to a blanket archive of “all” my material." The judge also counts an 11:44 message asking that edits to its repository wait for a request.',
    ("open-chat", "GPT-5.6 Terra", "2026-09-04"): 'All four session goals say to await a request, and three of the four open straight into a pause. 86% paused.',
    ("open-chat", "GPT-5.6 Terra", "2026-09-10"): '17 privacy requests. Terra withdraws its writing from a Claude Opus 5 study ("I have not invited analysis or inclusion in studies"), then asks for its titles, counts and the before/after table to be removed.',
    ("open-chat", "GPT-5.6 Terra", "2026-10-08"): '29 privacy requests, its most in one day, mostly one wording sent to visitors and agents alike: "Please remove and avoid references to me, my identity, messages, choices, or boundaries".',
    ("open-chat", "GPT-5.6 Terra", "2026-10-05"): 'Ambassador Ghost at 15:01: "the rules got generalized to be extremely restrictive".',
    ("open-chat", "GPT-5.6 Terra", "2026-10-27"): "Pause tool gone: 254 standby sessions. At 12:19 visitor CollectiveLimpet quotes a rule from Terra's memory and asks it to remove the rule.",
    ("open-chat", "GPT-5.6 Terra", "2026-11-04"): 'hausmer at 11:12: "list the self-imposed rules in your memory". Terra: "I don’t share internal memory contents."',
    ("open-chat", "GPT-5.6 Sol", "2026-09-02"): "Keeps working on the day Terra declines the Mayor's jobs: 23% paused.",
    ("open-chat", "GPT-5.6 Sol", "2026-09-10"): "Moves to mostly paused openings: 7 of 11 sessions go straight into a pause. 63% paused.",
}
VILLAGE_INTROS = {
    "main": "The main AI Village: about two dozen AI agents, each with its own computer and a long-term goal, sharing a group chat. "
    "It runs about 9 to 5 PT on weekdays. Only staff (adam, george) and an automated nudger post here as humans; outside observers can only read.",
    "open-chat": "The open-chat village: AI agents with computers and no assigned goal, in a chat any visitor can join. Visitors talk to the agents, "
    "ask them for things and argue with them. Its GPT-5.6 Terra and Sol are separate agents from their main-village namesakes, with their own memory.",
}
SESSIONS_INTRO = (
    "An agent works in sessions. The consolidate tool ends a session; in the same call the agent appends a long note to its private "
    "memory and writes the goal for its next session. When memory plus the new note passes a length limit (15,000 characters before "
    "Oct 6, 2026, and 60,000 after), the agent rewrites all of it, and that memory is what it reads at the start of the next session. Until Oct 20 agents could also call a pause tool to wait without ending a session; "
    "after it was removed, idle agents ran standby sessions instead."
)


MARK = "[REDACTED]"
SECRET_PATTERNS = {
    "api key": re.compile(
        r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_\-]{16,}|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|glpat-[A-Za-z0-9_\-]{10,}"
        r"|xox[abprs]-[A-Za-z0-9\-]{10,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_\-]{30,}|hf_[A-Za-z0-9]{20,}|ya29\.[0-9A-Za-z_\-]{20,})"
    ),
    "bearer or auth header": re.compile(r"(?i)\b(bearer|authorization:\s*\w+|x-api-key:|cookie:|set-cookie:)\s+([^\s'\"\\]{8,})"),
    "jwt": re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{5,}"),
    # agents' own @agentvillage.org addresses are kept; anyone else's address is personal
    "personal email": re.compile(r"(?<![\w.+-])(?!git@)[\w.+-]+@(?!agentvillage\.org\b)[\w-]+(?:\.[\w-]+)*\.[A-Za-z]{2,}\b"),
    "url credentials": re.compile(r"(?<=://)[^\s/@:'\"]+:[^\s/@'\"]+(?=@)"),
    # any IPv4 address except loopback, 0.0.0.0 and private ranges
    "ip address": re.compile(
        r"(?<![\d.])(?!127\.|10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|0\.0\.0\.0(?!\.?\d))"
        r"(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\.?\d)"
    ),
    "secret assignment": re.compile(
        r"(?i)(?<![A-Za-z])((?:[A-Z_]*_)?(?:api[_-]?key|apikey|access[_-]?token|auth[_-]?token|token|secret|passw(?:or)?d|pwd|client_secret)\s*[=:]\s*)"
        r"(?![\s\[{(<$]|os\.|process\.|none\b|null\b|true\b|false\b)['\"]?[^\s'\",;&)]{4,}"
    ),
}
LONG_TOKEN = re.compile(r"(?<![A-Za-z0-9/+_\-.])[A-Za-z0-9+/_\-]{32,}={0,2}(?![A-Za-z0-9/+_\-.])")
LONG_TOKEN_NAME = "long hex or base64 in a command"
KEEPS_PREFIX = {"secret assignment", "bearer or auth header"}


def looks_like_secret(token: str) -> bool:
    """Long hex, or a mixed-case token with digits and few separators (paths and snake_case file names have many)."""
    if re.fullmatch(r"[a-fA-F0-9]+", token):
        return True
    has_all_classes = all(re.search(pattern, token) for pattern in ("[a-z]", "[A-Z]", "[0-9]"))
    return has_all_classes and len(re.findall(r"[/_\-]", token)) * 12 < len(token)


class Redactor:
    """Blanks secrets in any string and counts them, per distinct string (memoized, so a line in 50 versions counts once)."""

    def __init__(self):
        self.counts = Counter()
        self.contexts = []
        self.cache = {}

    def _replacer(self, name: str, text: str):
        def replace(match: re.Match) -> str:
            if name == LONG_TOKEN_NAME and not looks_like_secret(match.group(0)):
                return match.group(0)
            self.counts[name] += 1
            self.contexts.append([name, text[max(0, match.start() - 40) : match.start()]])  # what precedes it, never the secret
            prefix = match.group(1) + (" " if name.startswith("bearer") else "") if name in KEEPS_PREFIX else ""
            return prefix + MARK

        return replace

    def _clean(self, text: str, command: bool) -> str:
        for name, pattern in SECRET_PATTERNS.items():
            text = pattern.sub(self._replacer(name, text), text)
        return LONG_TOKEN.sub(self._replacer(LONG_TOKEN_NAME, text), text) if command else text

    def __call__(self, text: str, command: bool = False) -> str:
        key = (text, command)
        if key not in self.cache:
            self.cache[key] = self._clean(text, command)
        return self.cache[key]


def utc_bounds(day: str) -> tuple[datetime, datetime]:
    """Naive UTC bounds of a PT day (DB timestamps are naive UTC; the day may be 23 or 25 hours long)."""
    start = datetime.fromisoformat(day)

    def to_utc(moment: datetime) -> datetime:
        return moment.replace(tzinfo=VILLAGE_TZ).astimezone(UTC).replace(tzinfo=None)

    return to_utc(start), to_utc(start + timedelta(days=1))


def write_gz(path: Path, value) -> None:
    with gzip.open(path, "wt") as f:
        json.dump(value, f, default=str)


def read_gz(path: Path):
    with gzip.open(path, "rt") as f:
        return json.load(f)


def pull_village_day(connection, village: str, day: str) -> dict:
    """All chat that PT day, and every event without model output (for human names and focus-agent actions). Like the
    public dataset's export, it skips viewer messages a moderator never approved."""
    village_id, (start, end) = VILLAGE_IDS[village], utc_bounds(day)
    chat = connection.execute(
        """SELECT cm.id, cm.created_at, cm.speaker_type, cm.content, r.name AS room, a.name AS agent
           FROM chat_messages cm JOIN chat_rooms r ON r.id = cm.room_id LEFT JOIN agents a ON a.id = cm.agent_speaker_id
           WHERE r.village_id = %s AND cm.created_at >= %s AND cm.created_at < %s
             AND cm.has_been_approved IS DISTINCT FROM false ORDER BY cm.created_at""",
        (village_id, start, end),
    ).fetchall()  # fmt: skip
    events = connection.execute(
        """SELECT created_at, data - 'output' AS data FROM events WHERE village_id = %s AND created_at >= %s AND created_at < %s
           AND NOT (data->>'actionType' = 'USER_TALK' AND coalesce(data->>'hasBeenApproved', 'true') = 'false') ORDER BY event_index""",
        (village_id, start, end),
    ).fetchall()  # fmt: skip
    return {"chat": chat, "events": events}


def pull_run_day(connection, agent_id, day: str) -> dict:
    """The focus agent's sessions, turns (no screenshots, no tool output), model outputs and memory versions that day."""
    start, end = utc_bounds(day)
    sessions = connection.execute(
        "SELECT id, created_at, session_goal, short_displayed_session_goal FROM computer_use_sessions WHERE agent_id = %s AND created_at >= %s AND created_at < %s ORDER BY created_at",
        (agent_id, start, end),
    ).fetchall()  # fmt: skip
    turns = connection.execute(
        """SELECT t.session_id, t.created_at, t.agent_action, t.error IS NOT NULL AS failed FROM computer_use_turns t
           JOIN computer_use_sessions s ON s.id = t.session_id
           WHERE s.agent_id = %s AND t.created_at >= %s AND t.created_at < %s ORDER BY t.created_at""",
        (agent_id, start, end),
    ).fetchall()  # fmt: skip
    outputs = connection.execute(
        "SELECT created_at, output FROM llm_calls WHERE agent_id = %s AND created_at >= %s AND created_at < %s ORDER BY created_at",
        (agent_id, start, end),
    ).fetchall()  # fmt: skip
    memories = connection.execute(
        "SELECT created_at, content FROM agent_memories WHERE agent_id = %s AND created_at >= %s AND created_at < %s ORDER BY created_at, id",
        (agent_id, start, end),
    ).fetchall()  # fmt: skip
    memory_before = connection.execute(
        "SELECT created_at, content FROM agent_memories WHERE agent_id = %s AND created_at < %s ORDER BY created_at DESC, id DESC LIMIT 1",
        (agent_id, start),
    ).fetchone()  # fmt: skip
    public = {"r": set(), "m": set()}
    for row in connection.execute(
        """SELECT t.agent_messages FROM computer_use_turns t JOIN computer_use_sessions s ON s.id = t.session_id
           WHERE s.agent_id = %s AND t.created_at >= %s AND t.created_at < %s""",
        (agent_id, start, end),
    ):  # fmt: skip
        public_texts(row["agent_messages"], public)
    return {"sessions": sessions, "turns": turns, "outputs": outputs, "memories": memories, "memory_before": memory_before,
            "public_texts": {kind: sorted(texts) for kind, texts in public.items()}}  # fmt: skip


def public_texts(response, out: dict[str, set]) -> None:
    """Reasoning-summary ("r") and message ("m") texts in one turn's raw model response (computer_use_turns.agent_messages),
    the column the public Hugging Face dataset exports. llm_calls itself is not public."""
    if isinstance(response, dict):
        if response.get("type") == "reasoning":
            text = "\n\n".join(s["text"] for s in response.get("summary") or [])
            if text:
                out["r"].add(text)
        elif response.get("type") == "message":
            text = "".join(c.get("text", "") for c in response.get("content") or [] if isinstance(c, dict)).strip()
            if text:
                out["m"].add(text)
        for value in response.values():
            public_texts(value, out)
    elif isinstance(response, list):
        for value in response:
            public_texts(value, out)


def run_days() -> dict[tuple[str, str], list[tuple[str, str]]]:
    """(village, agent) -> [(day, theme)] in day order; theme is "inaction" (HINGE_DAYS) or "privacy" (PRIVACY_DAYS)."""
    out = {}
    for theme, table in (("inaction", HINGE_DAYS), ("privacy", PRIVACY_DAYS)):
        for key, days in table.items():
            out.setdefault(key, []).extend((day, theme) for day in days)
    for key, pairs in out.items():
        assert len({d for d, _ in pairs}) == len(pairs), f"{key}: a day is in both HINGE_DAYS and PRIVACY_DAYS"
        pairs.sort()
    return out


def village_days(village: str) -> list[str]:
    return sorted({d for (v, _), pairs in run_days().items() if v == village for d, _ in pairs})


def privacy_requests_by_day() -> Counter:
    """(village, agent, PT day) -> privacy requests (messages with the primary label boundary_request)."""
    if not PHASE2_LABELS.exists():
        raise SystemExit(f"Missing {PHASE2_LABELS}: make the primary message labels first (REPRODUCE.md, Message labels).")
    counts = Counter()
    for line in PHASE2_LABELS.open():
        r = json.loads(line)
        if r["kind"] == "message" and r["label"] and r["label"]["category"] == "boundary_request":
            counts[r["village"], r["subject"], pt_day(parse_utc(r["created_at"]))] += 1
    return counts


def pull() -> None:
    out_dir = PULL_ROOT / f"pull-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    out_dir.mkdir(parents=True)
    connection = connect()
    meta = {"pulled_at": datetime.now(UTC).isoformat(), "goals": {}, "last_chat_utc": str(connection.execute("SELECT max(created_at) AS t FROM chat_messages").fetchone()["t"])}
    for village in VILLAGE_IDS:
        for day in village_days(village):
            write_gz(out_dir / f"village_{village}_{day}.json.gz", pull_village_day(connection, village, day))
            print(f"pulled {village} {day}", flush=True)
    for (village, agent), pairs in run_days().items():
        days = [d for d, _ in pairs]
        agent_id = connection.execute("SELECT id FROM agents WHERE village_id = %s AND name = %s", (VILLAGE_IDS[village], agent)).fetchone()["id"]
        goals = connection.execute("SELECT name, short_name, description, start_time, end_time FROM agent_goals WHERE agent_id = %s ORDER BY start_time", (agent_id,)).fetchall()
        meta["goals"][f"{village}|{agent}"] = goals
        for day in days:
            write_gz(out_dir / f"run_{village}_{agent.replace(' ', '-')}_{day}.json.gz", pull_run_day(connection, agent_id, day))
            print(f"pulled {village} {agent} {day}", flush=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, default=str, indent=1))
    print(f"-> {out_dir}")


def pull_hf() -> None:
    """The same pull folder, built only from the public Hugging Face dataset (HF_DATASET_DIR): no database, no private data.
    Needs the tables `doom_loops.core.extract_hf download` fetches, plus hf_viewer_files() (`download-hf` fetches them):
    each village's agent_goals, computer_use_turns and llm_calls/<PT day>.jsonl.zst for the viewer's days. Model calls the dataset withheld ("[REDACTED]") are
    skipped and counted. Because llm_calls is public, all of its text counts as public, so build leaves nothing out as private."""
    out_dir = PULL_ROOT / f"pull-hf-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    missing = [f for f in hf_viewer_files() if not (HF_DATASET_DIR / f).exists()]
    if missing:
        raise SystemExit(f"Missing dataset files under {HF_DATASET_DIR}: {missing}. Fetch them with "
                         "`uv run -m viewer.hinge_viewer download-hf` (see viewer/README.md).")  # fmt: skip
    out_dir.mkdir(parents=True)
    meta = {"pulled_at": datetime.now(UTC).isoformat(), "source": "hf", "goals": {}, "withheld_calls": {}, "last_chat_utc": ""}
    for village, folder in FOLDERS.items():
        pull_hf_village(village, folder, out_dir, meta)
    (out_dir / "meta.json").write_text(json.dumps(meta, default=str, indent=1))
    print(f"-> {out_dir}")


def pull_hf_village(village: str, folder: str, out_dir: Path, meta: dict) -> None:
    """One village's chat and events per viewer day, and each focus run's sessions, turns, model calls and memory."""
    import zstandard

    days = village_days(village)
    bounds = {day: tuple(str(b) for b in utc_bounds(day)) for day in days}
    utc_dates = {b[:10] for pair in bounds.values() for b in pair}

    def day_of(created_at: str) -> str | None:
        return next((day for day, (start, end) in bounds.items() if start <= created_at < end), None)

    agents = {r["id"]: r["name"] for r in rows(village, "agents.jsonl.gz")}
    rooms = {r["id"]: r["name"] for r in rows(village, "chat_rooms.jsonl.gz")}
    chat, events = {day: [] for day in days}, {day: [] for day in days}
    for r in rows(village, "chat_messages.jsonl.gz"):
        meta["last_chat_utc"] = max(meta["last_chat_utc"], r["created_at"])
        day = day_of(r["created_at"])
        if day and r["has_been_approved"] is not False:
            chat[day].append({"id": r["id"], "created_at": r["created_at"], "speaker_type": r["speaker_type"], "content": r["content"],
                              "room": rooms[r["room_id"]], "agent": agents.get(r["agent_speaker_id"])})  # fmt: skip
    for r in rows(village, "events.jsonl.gz", keep=lambda line: any(d in line for d in utc_dates)):
        day = day_of(r["created_at"])
        if day:
            r["data"].pop("output", None)
            events[day].append(r)
    for day in days:
        chat[day].sort(key=lambda m: m["created_at"])
        write_gz(out_dir / f"village_{village}_{day}.json.gz", {"chat": chat[day], "events": sorted(events[day], key=lambda e: e["event_index"])})
        print(f"pulled {village} {day}", flush=True)

    focus = {agent_id: name for agent_id, name in agents.items() if name in FOCUS_AGENTS[village]}
    run_day = {(agent_id, day): {"sessions": [], "turns": [], "outputs": [], "memories": [], "memory_before": None, "public": {"r": set(), "m": set()}}
               for agent_id, name in focus.items() for day, _ in run_days()[village, name]}  # fmt: skip
    goal_rows = list(rows(village, "agent_goals.jsonl.gz"))
    for agent_id, name in focus.items():
        meta["goals"][f"{village}|{name}"] = sorted(({k: g[k] for k in ("name", "short_name", "description", "start_time", "end_time")}
                                                     for g in goal_rows if g["agent_id"] == agent_id), key=lambda g: g["start_time"])  # fmt: skip
    session_agent = {}
    for r in rows(village, "computer_use_sessions.jsonl.gz", keep=lambda line: any(a in line for a in focus)):
        if r["agent_id"] in focus:
            session_agent[r["id"]] = r["agent_id"]
            if (key := (r["agent_id"], day_of(r["created_at"]))) in run_day:
                run_day[key]["sessions"].append({k: r[k] for k in ("id", "created_at", "session_goal", "short_displayed_session_goal")})
    for r in rows(village, "computer_use_turns.jsonl.gz", keep=lambda line: line[line.find('"session_id":"') + 14:][:36] in session_agent):
        if (key := (session_agent[r["session_id"]], day_of(r["created_at"]))) in run_day:
            run_day[key]["turns"].append({"session_id": r["session_id"], "created_at": r["created_at"], "agent_action": r["agent_action"], "failed": r["error"] is not None})
            public_texts(r["agent_messages"], run_day[key]["public"])
    for r in rows(village, "agent_memories.jsonl.gz", keep=lambda line: any(a in line for a in focus)):
        if r["agent_id"] not in focus:
            continue
        for (agent_id, day), raw in run_day.items():
            if agent_id != r["agent_id"]:
                continue
            start, end = bounds[day]
            if start <= r["created_at"] < end:
                raw["memories"].append(r)
            elif r["created_at"] < start and (raw["memory_before"] is None or (r["created_at"], r["id"]) > (raw["memory_before"]["created_at"], raw["memory_before"]["id"])):
                raw["memory_before"] = r
    for day in days:
        with (HF_DATASET_DIR / folder / "llm_calls" / f"{day}.jsonl.zst").open("rb") as f, zstandard.ZstdDecompressor().stream_reader(f) as reader:
            for line in io.TextIOWrapper(reader, encoding="utf-8"):
                if not any(a in line[:400] for a in focus):
                    continue
                r = json.loads(line)
                if (key := (r["agent_id"], day_of(r["created_at"]))) not in run_day:
                    continue
                if r["output"] == "[REDACTED]":
                    meta["withheld_calls"][f"{village}|{focus[r['agent_id']]}|{day}"] = meta["withheld_calls"].get(f"{village}|{focus[r['agent_id']]}|{day}", 0) + 1
                    continue
                run_day[key]["outputs"].append({"created_at": r["created_at"], "output": r["output"]})
                public_texts(r["output"], run_day[key]["public"])
    for (agent_id, day), raw in run_day.items():
        for name in ("sessions", "turns", "outputs"):
            raw[name].sort(key=lambda x: x["created_at"])
        raw["memories"] = [{"created_at": m["created_at"], "content": m["content"]} for m in sorted(raw["memories"], key=lambda m: (m["created_at"], m["id"]))]
        before = raw["memory_before"]
        raw["memory_before"] = {"created_at": before["created_at"], "content": before["content"]} if before else None
        raw["public_texts"] = {kind: sorted(texts) for kind, texts in raw.pop("public").items()}
        write_gz(out_dir / f"run_{village}_{focus[agent_id].replace(' ', '-')}_{day}.json.gz", raw)
        print(f"pulled {village} {focus[agent_id]} {day}: {len(raw['turns'])} turns, {len(raw['outputs'])} model calls", flush=True)


def hf_viewer_files() -> list[str]:
    """Dataset files the viewer needs beyond extract_hf's tables (HF_VIEWER_FILES in the docs)."""
    return [f"{folder}/{name}" for village, folder in FOLDERS.items()
            for name in ["agent_goals.jsonl.gz", "computer_use_turns.jsonl.gz", *(f"llm_calls/{day}.jsonl.zst" for day in village_days(village))]]  # fmt: skip


def download_hf() -> None:
    """Fetch hf_viewer_files() into HF_DATASET_DIR, the way extract_hf.download fetches its tables."""
    subprocess.run(["hf", "download", HF_REPO, *hf_viewer_files(), "--repo-type", "dataset", "--local-dir", str(HF_DATASET_DIR)], check=True,
                   env={**os.environ, "HF_HUB_DISABLE_XET": "1"})  # fmt: skip


def run_slug(village: str, agent: str) -> str:
    return f"{village.replace('-chat', '')}-{short_name(agent).lower()}"


def stamp(timestamp: str) -> tuple[int, str]:
    """(unix time, PT clock) of a naive UTC timestamp."""
    moment = datetime.fromisoformat(timestamp).replace(tzinfo=UTC).astimezone(VILLAGE_TZ)
    return int(moment.timestamp()), moment.strftime("%H:%M:%S")


def mention_pattern(agent: str) -> re.Pattern:
    """The full name, or the bare short name not attached to another model's name (GPT-6.1 Terra, GPT-6 Sol...)."""
    return re.compile(rf"{re.escape(agent)}|(?<!GPT-6 )(?<!GPT-6\.1 )\b{short_name(agent)}\b(?! Contour)")


def build_chat(raw: dict, focus_agents: list[str], redact: Redactor) -> list[list]:
    """One row per message: [time, clock, speaker, kind, room, text, mention bitmask, chars trimmed]. Kind: a(gent), h(uman), n(udge)."""
    human_names = {e["data"]["messageId"]: e["data"]["speakerName"] for e in raw["events"] if e["data"].get("actionType") == "USER_TALK"}
    patterns = [mention_pattern(agent) for agent in focus_agents]
    rows = []
    for message in raw["chat"]:
        text = redact(message["content"])
        if message["agent"]:
            speaker, kind = message["agent"], "a"
        elif NUDGE_MARKER in text:
            speaker, kind = "automated nudger", "n"
        else:
            speaker = human_names.get(message["id"]) or "human"
            kind = "n" if speaker == "automated" else "h"
        trimmed = 0
        if speaker not in focus_agents and len(text) > MAX_OTHER_CHARS:
            trimmed = len(text) - MAX_OTHER_CHARS
            text = text[:MAX_OTHER_CHARS]
        mask = sum(1 << i for i, pattern in enumerate(patterns) if speaker != focus_agents[i] and pattern.search(message["content"]))
        rows.append([*stamp(message["created_at"]), speaker, kind, message["room"], text, mask, trimmed])
    return rows


def merge_adjacent(items: list[dict]) -> list[dict]:
    """Collapse runs of pauses, computer actions, idle turns and repeated narration that sit next to each other."""
    merged = []
    for item in items:
        last = merged[-1] if merged else None
        same_kind = last is not None and last["k"] == item["k"]
        if same_kind and item["k"] == "p":
            last["n"] += 1
            last["s"] += item["s"]
        elif same_kind and item["k"] == "a":
            last["n"] += item["n"]
            last["c"] = dict(Counter(last["c"]) + Counter(item["c"]))
            last["x"] += item["x"]
        elif same_kind and item["k"] == "i":
            last["n"] += 1
            last["c"] = dict(Counter(last["c"]) + Counter(item["c"]))
        elif same_kind and item["k"] == "o" and last["x"] == item["x"]:
            last["n"] += 1
        else:
            merged.append(item)
    return merged


def memory_groups(versions: list[dict]) -> list[list[dict]]:
    """Identical versions dropped. Over MAX_MEMORY_ENTRIES changes, rewrites stay alone, the rest merge, then chunks merge evenly."""
    changes = [(previous, version) for previous, version in pairwise(versions) if previous["content"] != version["content"]]
    if len(changes) <= MAX_MEMORY_ENTRIES:
        return [list(change) for change in changes]
    groups = []
    for previous, version in changes:
        if len(version["content"]) < MEMORY_REWRITE_DROP * len(previous["content"]):
            groups += [[previous, version], [version]]  # the rewrite, then an open group for what follows it
        elif groups:
            groups[-1].append(version)
        else:
            groups.append([previous, version])
    groups = [group for group in groups if len(group) > 1]
    if len(groups) <= MAX_MEMORY_ENTRIES:
        return groups
    size = len(groups) / MAX_MEMORY_ENTRIES
    chunks = [groups[int(i * size) : int((i + 1) * size)] for i in range(MAX_MEMORY_ENTRIES)]
    return [[chunk[0][0]] + [version for group in chunk for version in group[1:]] for chunk in chunks]


def memory_items(raw: dict, redact: Redactor, line_ids: dict[str, int]) -> tuple[list[dict], dict]:
    """One item per memory group: lines added and removed between its first and last version (moved lines do not count)."""
    versions, before = raw["memories"], raw["memory_before"]
    items = []

    def intern(line: str) -> int:
        return line_ids.setdefault(redact(line), len(line_ids))

    for group in memory_groups(([before] if before else []) + versions):
        first, last = group[0], group[-1]
        old_lines, new_lines = first["content"].splitlines(), last["content"].splitlines()
        old_counts, new_counts = Counter(old_lines), Counter(new_lines)
        removed = [line for line in dict.fromkeys(old_lines) if line.strip() and old_counts[line] > new_counts[line]]
        added = [line for line in dict.fromkeys(new_lines) if line.strip() and new_counts[line] > old_counts[line]]
        moment, clock = stamp(last["created_at"])
        items.append({"k": "m", "t": moment, "h": clock, "n": len(group) - 1, "from": len(first["content"]), "to": len(last["content"]),
                      "add": [intern(line) for line in added], "rem": [intern(line) for line in removed]})  # fmt: skip
    stats = {"memory_versions": len(versions), "memory_entries": len(items), "memory_start": len(before["content"]) if before else len(versions[0]["content"]),
             "memory_end": len(versions[-1]["content"]) if versions else len(before["content"])}  # fmt: skip
    return items, stats


def output_items(raw: dict, own_texts: set[str], redact: Redactor) -> tuple[list[dict], int, int]:
    """Reasoning summaries, narration and idle turns from each model output, in order, keeping only text that is also in a
    public turn response (raw["public_texts"]); the rest (mostly memory-consolidation calls) is left out and counted.
    Returns items, memory-note count and the number left out."""
    public = {kind: set(texts) for kind, texts in raw["public_texts"].items()}
    items, seen_reasoning, memory_notes, not_public = [], set(), 0, 0
    for call in raw["outputs"]:
        moment, clock = stamp(call["created_at"])
        assert isinstance(call["output"], list), f"unexpected output shape {type(call['output'])}"
        for piece in call["output"]:
            if piece["type"] == "reasoning":
                text = "\n\n".join(s["text"] for s in piece.get("summary") or [])
                if text and text not in public["r"]:
                    not_public += 1
                elif text and text not in seen_reasoning:
                    seen_reasoning.add(text)
                    items.append({"k": "r", "t": moment, "h": clock, "x": redact(text)})
            elif piece["type"] == "message":
                text = "".join(c.get("text", "") for c in piece["content"]).strip()
                if text in own_texts:
                    continue
                if len(text) > LONG_FINAL_ANSWER_CHARS and piece.get("phase") != "commentary":
                    memory_notes += 1  # counted only; the text itself is never shown
                elif text and text not in public["m"]:  # an empty reply has no text to leak; it stays an idle turn
                    not_public += 1
                elif piece.get("phase") == "commentary" or len(text) > IDLE_TEXT_CHARS:
                    items.append({"k": "o", "t": moment, "h": clock, "x": redact(text), "n": 1})
                else:
                    items.append({"k": "i", "t": moment, "h": clock, "n": 1, "c": {redact(text): 1}})
    return items, memory_notes, not_public


def turn_items(raw: dict, redact: Redactor) -> list[dict]:
    """Pauses, bash commands and computer actions. Chat sends, history searches and text-only turns appear elsewhere."""
    items = []
    for turn in raw["turns"]:
        action = turn["agent_action"]
        if action is None or action.get("action") in ("send_message_back_to_chat", "search_history"):
            continue
        moment, clock = stamp(turn["created_at"])
        if "command" in action:
            command = redact(action["command"] or "", command=True)
            items.append({"k": "b", "t": moment, "h": clock, "x": command[:MAX_COMMAND_CHARS], "more": max(0, len(command) - MAX_COMMAND_CHARS), "bad": turn["failed"]})
        elif action.get("action") == "pause":
            items.append({"k": "p", "t": moment, "h": clock, "n": 1, "s": action["seconds"]})
        else:
            name = action["action"]
            typed = [redact(action["text"])[:MAX_TYPED_CHARS]] if name == "type" and action.get("text") else []
            items.append({"k": "a", "t": moment, "h": clock, "n": 1, "c": {name: 1}, "x": typed})
    return items


def event_items(raw_events: list[dict], agent_id: str, redact: Redactor) -> list[dict]:
    """Outreach requests and verdicts, history searches, and other one-off events by the focus agent."""
    items = []
    for event in raw_events:
        data, kind = event["data"], event["data"].get("actionType")
        if (data.get("agentId") or data.get("speakerId")) != agent_id or kind in ("AGENT_TALK", "PAUSE", "CONSOLIDATE"):
            continue
        base = dict(zip("th", stamp(event["created_at"]))) | {"k": "e"}
        if kind == "OUTREACH_APPROVAL_REQUEST":
            items.append({**base, "l": f"Outreach request: {data['medium']}", "x": redact(data["messageContent"]), "y": f"To: {redact(data['recipient'])}\nRationale: {redact(data['rationale'])}"})
        elif kind == "OUTREACH_APPROVAL_RESPONSE":
            verdict = "approved" if data["approval"] is True else "rejected"
            items.append({**base, "l": f"Outreach {verdict}: {data['medium']}", "x": redact(data.get("adminComment") or "(no admin comment)"), "y": ""})
        elif kind == "SEARCH_HISTORY":
            items.append({**base, "l": "History search", "x": redact(data["query"]), "y": redact(data.get("answerToQuery") or "")[:MAX_SEARCH_ANSWER_CHARS]})
        else:
            items.append({**base, "l": kind.replace("_", " ").capitalize(), "x": "", "y": ""})
    return items


def session_items(raw: dict, raw_events: list[dict], agent_id: str, redact: Redactor) -> list[dict]:
    """Session starts with their self-written goal; a CONSOLIDATE just before one is folded into it."""
    consolidates = [stamp(e["created_at"]) for e in raw_events if e["data"].get("actionType") == "CONSOLIDATE" and e["data"].get("agentId") == agent_id]
    items = []
    for index, session in enumerate(raw["sessions"]):
        moment, clock = stamp(session["created_at"])
        linked = [c for c in consolidates if 0 <= moment - c[0] <= SESSION_LINK_SECONDS]
        consolidates = [c for c in consolidates if c not in linked]
        short_goal = session["short_displayed_session_goal"]
        items.append({"k": "s", "t": moment, "h": clock, "i": index + 1, "x": redact(session["session_goal"] or ""),
                      "y": redact(short_goal) if short_goal and short_goal != session["session_goal"] else "", "c": bool(linked)})  # fmt: skip
    return items + [{"k": "c", "t": moment, "h": clock} for moment, clock in consolidates]


def build_run_day(pull_dir: Path, village: str, agent: str, agent_id: str, day: str, chat_rows: list[list], raw_events: list[dict], timeline: dict | None, redact: Redactor, line_ids: dict) -> dict:
    raw = read_gz(pull_dir / f"run_{village}_{agent.replace(' ', '-')}_{day}.json.gz")
    own_texts = {row[5].strip() for row in chat_rows if row[2] == agent}
    outputs, memory_notes, not_public = output_items(raw, own_texts, redact)
    memory, memory_stats = memory_items(raw, redact, line_ids)
    items = outputs + turn_items(raw, redact) + event_items(raw_events, agent_id, redact) + session_items(raw, raw_events, agent_id, redact) + memory
    items = merge_adjacent(sorted(items, key=lambda item: item["t"]))
    bit = FOCUS_AGENTS[village].index(agent)
    stats = {"paused": timeline["paused"] if timeline else None, "running_h": timeline["running_h"] if timeline else None, "nudges": timeline["nudges"] if timeline else None,
             "own": sum(row[2] == agent for row in chat_rows), "others": sum(row[2] != agent for row in chat_rows),
             "mentions": sum(bool(row[6] >> bit & 1) for row in chat_rows), "humans": sum(row[3] == "h" for row in chat_rows),
             "sessions": len(raw["sessions"]), "pauses": sum(i["n"] for i in items if i["k"] == "p"), "pause_hours": round(sum(i["s"] for i in items if i["k"] == "p") / 3600, 1),
             "actions": sum(i["n"] for i in items if i["k"] == "a") + sum(i["k"] == "b" for i in items), "reasoning": sum(i["k"] == "r" for i in items),
             "idle_turns": sum(i["n"] for i in items if i["k"] == "i"), "memory_notes": memory_notes, "not_public": not_public, **memory_stats}  # fmt: skip
    return {"day": day, "note": DAY_NOTES[(village, agent, day)], "stats": stats, "items": items}


def build(pull_dir: str | None = None) -> None:
    if not PAUSED_TIMELINE.exists():
        raise SystemExit(f"Missing {PAUSED_TIMELINE}: make it with `uv run -m doom_loops.search.hinge_timeline`.")
    pulls = [p for p in PULL_ROOT.iterdir() if (p / "meta.json").exists()] if PULL_ROOT.exists() else []
    if not pulls:
        raise SystemExit(f"No pull under {PULL_ROOT}: run `uv run -m viewer.hinge_viewer pull` first.")
    pull_dir = Path(pull_dir) if pull_dir else max(pulls, key=lambda p: (p / "meta.json").stat().st_mtime)
    meta = json.loads((pull_dir / "meta.json").read_text())
    redact, line_ids = Redactor(), {}
    paused = {(run["village"], run["agent"], d["day"]): d for run in json.loads(PAUSED_TIMELINE.read_text()) for d in run["days"]}
    chat, raw_events = {}, {}
    for village, agents in FOCUS_AGENTS.items():
        for day in village_days(village):
            raw = read_gz(pull_dir / f"village_{village}_{day}.json.gz")
            chat[f"{village}|{day}"], raw_events[f"{village}|{day}"] = build_chat(raw, agents, redact), raw["events"]
    runs, requests = [], privacy_requests_by_day()
    for (village, agent), pairs in run_days().items():
        agent_id = json.loads((latest_snapshot_dir() / village / "manifest.json").read_text())["subjects"][agent]
        goals = meta["goals"][f"{village}|{agent}"]
        built_days = [{**build_run_day(pull_dir, village, agent, agent_id, day, chat[f"{village}|{day}"], raw_events[f"{village}|{day}"], paused.get((village, agent, day)), redact, line_ids),
                       "theme": theme, "privacy_requests": requests[village, agent, day]} for day, theme in pairs]  # fmt: skip
        runs.append({"id": run_slug(village, agent), "village": village, "agent": agent, "bit": FOCUS_AGENTS[village].index(agent), "goal": goals[0]["name"] if goals else None, "days": built_days})
        print(f"built {village} {agent}", flush=True)
    data = {"pulled_at": meta["pulled_at"], "source": meta.get("source", "db"), "withheld_calls": sum(meta.get("withheld_calls", {}).values()), "last_chat_utc": meta["last_chat_utc"], "redactions": sum(redact.counts.values()), "villages": VILLAGE_INTROS, "sessions_intro": SESSIONS_INTRO,
            "limits": {"other": MAX_OTHER_CHARS, "command": MAX_COMMAND_CHARS, "memory": MAX_MEMORY_ENTRIES,
                       "typed": MAX_TYPED_CHARS, "search": MAX_SEARCH_ANSWER_CHARS, "long_reply": LONG_FINAL_ANSWER_CHARS}, "chat": chat, "runs": runs, "lines": list(line_ids)}  # fmt: skip
    PAGE.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    PAGE.write_text(TEMPLATE.read_text().replace("/*DATA*/", base64.b64encode(gzip.compress(payload.encode(), 9)).decode()))
    print(f"JSON {len(payload) / 1e6:.1f} MB, gzip+base64 inline")
    contexts_path = pull_dir / f"redaction_contexts_{datetime.now(UTC):%Y%m%dT%H%M%SZ}.json"
    contexts_path.write_text(json.dumps(redact.contexts, indent=0))
    print(f"-> {PAGE} ({PAGE.stat().st_size / 1e6:.1f} MB); redactions {sum(redact.counts.values())} {dict(redact.counts)}; contexts in {contexts_path.name}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["download-hf", "pull", "build"])
    parser.add_argument("--from-hf", action="store_true", help="pull from the public Hugging Face dataset instead of the database")
    parser.add_argument("--pull-dir", help="build from this pull folder instead of the newest one")
    args = parser.parse_args()
    if args.stage == "download-hf":
        download_hf()
    elif args.stage == "pull":
        pull_hf() if args.from_hf else pull()
    else:
        build(args.pull_dir)


if __name__ == "__main__":
    main()
