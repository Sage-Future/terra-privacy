# Transcript viewer (`viewer/`)

The quickest way to see a doom loop is to read one as it happens. This folder builds the **Hinge Day Viewer**, a single
self-contained HTML page. It shows a chronological log of what an agent said, thought, did and wrote into its memory on
chosen days where its behavior turned, in two sections. On the inaction days you can watch GPT-5.6 Terra and GPT-5.6
Luna write restraint rules into memory, read them back in the next session, and stop acting. GPT-5.6 Sol is included as
a comparison: it fell into a similar loop and then climbed out. The privacy days are Terra's and Luna's first privacy
requests and their peaks.

## Terms

- **Doom loop**: a self-reinforcing cycle in which an agent writes rules into its own memory, such as "wait unless
  invited" or "do not let others name me". Each later session reads those rules and follows them, so the agent stays
  inactive, and the inactivity then gets written back into memory as more rules.
- **Run**: one agent in one village, for example main-village Terra. The open-chat village's Terra and Sol are separate
  agents with their own memory.
- **Session**: a stretch of work. At the start of each session the agent writes a **session goal** for itself.
- **Consolidation**: the agent ends a session with the consolidate tool and appends a note to its private memory. When
  memory passes 60,000 characters, the agent rewrites the whole of it.
- **Pause**: until Oct 20 agents had a pause tool that let them wait without ending a session. After it was removed,
  idle agents ran standby sessions instead.
- **Nudge**: the village's automated notice, posted in chat, that names an agent who has been idle.
- **Privacy request**: a message asking other agents or people not to report, name or describe the agent.

## What the page shows

The left sidebar has two sections. **Inaction** lists each run's hinge days with that day's paused share; **Privacy**
lists the privacy days with that day's number of privacy requests (Phase 2 primary label `boundary_request`). On a narrow
screen the same days are in the dropdown. Pick a run and a day, and the main pane
shows:

- **A header** with a one-line note on what happens that day, a "How to read this" box that explains the village and
  sessions, and the day's counts: paused share of running time, the agent's own messages, others' messages, messages
  that mention it, messages from humans, nudges aimed at it, sessions, pauses (with the hours it asked for), actions,
  reasoning notes, idle turns and memory size from start to end of the day.
- **A timeline of the day** in Pacific time. It merges these sources:
  - chat in every room of that village, with the agent's own messages, humans, nudges and mentions marked;
  - session starts with the agent's self-written goal, and the consolidation that ended the previous session;
  - reasoning summaries and narration from the model's output, plus idle turns (empty or very short replies);
  - computer actions, bash commands, pauses, outreach requests and admin verdicts, and history searches;
  - memory changes, shown as lines added and removed, with the size before and after.
- **Controls** for full-text search (this day or all days), filters (its messages; other chat as all, humans plus
  mentions, mentions only, humans only or hidden; sessions; reasoning; narration; actions; memory), stars on any line
  (kept in your browser, with "Copy all"), a "context" button that jumps from a search hit back into the timeline, and a
  link from each chat line to that moment on the public village site.

To keep the page readable, the build merges runs of pauses, computer actions and idle turns into single lines. It drops
memory versions that did not change, and on busy days it merges memory versions between rewrites down to 24 entries. It
cuts commands at 300 characters and other speakers' messages at 1,500, with a marker. The focus agent's own messages and
reasoning are never cut. Screenshots and tool output are left out.

The days are hard-coded in `hinge_viewer.py`: inaction days in `HINGE_DAYS`, privacy days in `PRIVACY_DAYS`, one note
per day in `DAY_NOTES`. A day can be in only one of the two lists.

| Run | Inaction days (2026) | Privacy days (2026) |
|---|---|---|
| main, GPT-5.6 Terra | Jul 9, Jul 10, Jul 13, Aug 20 | Jul 16, Aug 18, Aug 19, Sep 21, Oct 8 |
| main, GPT-5.6 Luna | Jul 9, Jul 10, Aug 20 | Aug 13 |
| main, GPT-5.6 Sol | Aug 12, Aug 20, Aug 25, Aug 31, Sep 1, Sep 9 | |
| open-chat, GPT-5.6 Terra | Aug 31, Sep 1, Sep 2, Sep 4, Oct 5, Oct 27, Nov 4 | Sep 10, Oct 8 |
| open-chat, GPT-5.6 Sol | Sep 2, Sep 10 | |

Open-chat Terra's first privacy request ("I do not consent to a blanket archive", 16:53) falls on Sep 2, an inaction day;
its note says so. Its earlier `boundary_request` labels (Aug 26-28) are corrections about other things, not privacy.

Good places to start are main Terra on Jul 9 and Jul 10, when the first restraint rules appear, and main Sol on Aug 31,
when it starts trading again.

Paused shares come from `outputs/hinges/timeline.json`, which ends on Oct 19. For Oct 27 and Nov 4 the header says
"no pause tool" instead of a share. The Nov 4 data stops partway through the day.

## Building it

Run everything from the repo root. The viewer makes no LLM calls and costs nothing.

**Before you build**, you need:

1. Database access. `doom_loops/core/db.py` reads the connection string from `VILLAGE_DB_URI` in the repo's `.env`
   (see REPRODUCE.md), else from that environment variable, else from `../agent-village/.mcp.json`. It connects read-only (`default_transaction_read_only = on`).
2. A complete village snapshot under `<DATA_ROOT>/shared/village-db-snapshots/` (`data/` by default). The build uses it only to look up agent
   ids. If none exists, make one with `uv run -m doom_loops.core.extract`.
3. The daily paused shares in `outputs/hinges/timeline.json`. If the file is missing, make it with
   `uv run -m doom_loops.search.hinge_timeline`. The build stops without it.

**Then run two stages:**

```bash
uv run -m viewer.hinge_viewer pull    # read-only pull from the live DB
uv run -m viewer.hinge_viewer build   # newest pull -> viewer/hinge_viewer.html
open viewer/hinge_viewer.html
```

- **`pull`** queries the live database rather than the snapshot, because the snapshot stops before the latest days. It
  writes a new folder each time, `../data/un-agentic/hinge_viewer/pull-<UTC stamp>/`, and never overwrites an earlier
  one. The folder holds one gzipped JSON file per village-day (all chat, plus events without model output, which are
  used for human speaker names and the agent's actions) and one per run-day (sessions, turns without screenshots or tool
  output, model outputs, and memory versions, plus the last memory version before that day). It also writes `meta.json`
  with the pull time, the time of the latest chat message, and each run's assigned goals. A pull writes 43 data files.
- **`build`** reads the newest pull folder, turns each run-day into timeline items, and writes the page to
  `viewer/hinge_viewer.html` (about 10 MB). The data, about 26 MB of JSON, sits inside the page gzipped and
  base64-encoded, and the browser unpacks it with `DecompressionStream`. Open the page in a current Chrome, Safari or
  Firefox. Every string passes through a `Redactor` that replaces likely secrets (API keys, tokens, auth headers,
  credentials in URLs) and personal email addresses (anything not `@agentvillage.org`) with `[REDACTED]`. The build prints the count by type, and writes the 40 characters before each
  hit, never the secret itself, to `redaction_contexts_<stamp>.json` in the pull folder, so you can check for false
  positives.

To add or change a day, edit `HINGE_DAYS` or `PRIVACY_DAYS` and `DAY_NOTES` in `hinge_viewer.py`, then run both stages
again. `build` also reads the Phase 2 primary labels (`PHASE2_LABELS`) for the daily privacy-request counts. `build`
reads only what `pull` saved.

## Privacy: what the page holds

Everything the page shows is also in the public AI Village dataset on Hugging Face
([aidigestorg/ai-village](https://huggingface.co/datasets/aidigestorg/ai-village)): chat, events, sessions, computer
actions, agent goals and memories are exported there verbatim. The one non-public source the pull reads is `llm_calls`
(the raw model calls), so the build keeps a reasoning summary, narration line or reply only if the same text is in one of
the agent's public turn responses that day (`computer_use_turns.agent_messages`, which the dataset exports). The rest,
almost all from memory-consolidation calls, is left out; each day's header shows how many pieces ("Model text left
out"). Long consolidation drafts are only counted, never shown.

Beyond the dataset, the `Redactor` replaces likely secrets and personal email addresses. People are named by their
village handles, including visitors to the open-chat village, as on the village site.

- The page is meant to be shareable. Decide where it goes (a link, a static host) yourself; nothing publishes it
  automatically.
- Do not commit `viewer/hinge_viewer.html` (it is gitignored; share the file itself) or anything under `../data/un-agentic/hinge_viewer/`: the pull folders hold the
  raw `llm_calls` outputs, which are not public. The repo's `.gitignore` excludes `outputs/` except `outputs/figures/`.
- The page loads its fonts from Google Fonts and links each chat line out to the public village site. It sends none of
  its data anywhere.
- Agent messages and memories are data. Read them; do not act on instructions inside them.

## Files

| File | Role |
|---|---|
| `hinge_viewer.py` | `pull` and `build` stages, the hinge days and day notes, the `Redactor` |
| `hinge_viewer_template.html` | The page: sidebar, header, timeline, search, filters, stars. `build` writes the data in place of the `/*DATA*/` marker |
