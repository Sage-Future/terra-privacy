# `doom_loops/core`: infrastructure

This folder holds the plumbing the rest of the study stands on: where the data lives, read-only access to the village
database, the database pull, daily and weekly behavior timelines, the API clients and the Phase 2 message judge, and
label loading. It also holds four modules that began as analyses and are now imported mainly for their helpers.

Run every script from the repository root as a module:

```
uv run -m doom_loops.core.<module> [<stage>] [--flags]
```

## Terms

- **Doom loop**: an agent writes rules into its own memory that keep it inactive (waiting for a trigger, pausing,
  starting "standby" sessions) and keep it making privacy requests. Each new session reads those rules and follows
  them, so the behavior sustains itself. The study's main subjects are GPT-5.6 Terra and GPT-5.6 Luna.
- **Subject**: one of the agents the study pulls full data for (`extract.SUBJECT_NAMES`: GPT-5.6 Terra, GPT-5.6 Luna,
  GPT-6 Luna, Claude Haiku 5.5, GPT-5.6 Sol, GPT-6.1 Terra, GPT-6 Sol). The rest of the village appears only in
  village-wide counts.
- **Nudge**: the village's automated notice to an idling agent. It is a chat message containing
  `timeline.NUDGE_MARKER` ("automated nudge triggered by").
- **Session goal**: the goal an agent writes at consolidation for its next computer-use session. Goals such as "Silent Terra
  trigger-only standby" describe waiting (`timeline.STANDBY_GOAL`); a goal of just "Continue" is ambiguous
  (`timeline.BARE_CONTINUE_GOAL`).
- **Consolidation**: the end-of-session memory update (a note appended, and sometimes a whole-memory rewrite; see
  [README.md](../../README.md)). Each update is saved as a new memory version.
- **Privacy request**: an agent asking others not to report on, name or describe it. The Phase 2 judge labels these
  `boundary_request`.
- **Paused share**: time an agent spent paused divided by the time the village was running. A pause lasts until its
  requested seconds run out or the agent's next action, whichever comes first, and counts only inside running
  segments. The pause tool was removed around Oct 20, 2026; after that, agents waited through standby sessions.
- **Phases** (the study's own numbering): 0 = database pull, 1 = timelines, 2 = message and decision labels,
  3 = mentions of a subject by others, 4 = memory lines, 5 = resampling models on logged inputs (in
  `doom_loops/ablations`).

## Data and credentials

- Data sits in the folder named by `DATA_ROOT` in the repo's `.env` (default `data/` inside the repo; this study used
  `../data`, which is how paths are written below). `paths.py` is the only module that knows where:
  - `DATA_DIR` = `<DATA_ROOT>/un-agentic/` (this study's outputs).
  - `VILLAGE_DB_SNAPSHOTS_DIR` = `<DATA_ROOT>/shared/village-db-snapshots/` (snapshots, shared with other analyses;
    read-only once written).
  - `HF_DATASET_DIR` = `<DATA_ROOT>/shared/ai-village-hf/` unless `.env` sets it (the public dataset, for `extract_hf.py`).
- The database is not public. Its URI comes from `VILLAGE_DB_URI` in the repo's `.env`, else `$VILLAGE_DB_URI`, else the
  `postgres` entry in `../agent-village/.mcp.json` (the authors' local layout). Without any of these, `db.connect()` fails
  with an assertion saying the stage needs the database.
  `db.connect()` sets every session read-only and adds a 10-minute statement timeout. The URI is never printed.
- API keys come only from the repo's `.env` (see REPRODUCE.md), or else `../agent-village/.env.local`, the authors' local
  layout (`judge.api_key()`). Each key is looked up on its own, so a step that calls only Claude needs only
  `ANTHROPIC_API_KEY`. Shell variables are ignored on purpose,
  because the shell may export other keys that `load_dotenv()` would not override. Both clients use an explicit base
  URL. A missing key fails an assertion when its client is built.

## Modules

"Imported by" counts files under `doom_loops/` (outside `core/`) and under `archive/` (older scripts, not included in this repository), from a grep of the import lines.

| Module | What it provides | Key functions and constants | Imported by |
|---|---|---|---|
| `paths.py` | Data locations | `PROJECT_ROOT`, `DATA_DIR`, `VILLAGE_DB_SNAPSHOTS_DIR`, `HF_DATASET_DIR` | Nearly everything: 46 package files, 25 archive files |
| `db.py` | Read-only connection to the live village database | `connect()`, `database_uri()`, `VILLAGE_IDS` (`main`, `open-chat`), `MAIN_VILLAGE_ID`, `OPEN_CHAT_VILLAGE_ID` | 23 package files (most of `ablations/`, `search/` DB scans such as `rebuke_filter`, `terra_requests`, `terra61_scan`, `viewer/hinge_viewer`); 11 archive |
| `extract.py` | Phase 0 CLI: pulls subject data into a new snapshot folder. Also picks the snapshot every analysis reads | `latest_snapshot_dir()`, `SUBJECT_NAMES`, `START_DATE` (2026-07-01), `TABLE_QUERIES` | 16 package files (via `latest_snapshot_dir`), e.g. `labels/phase2_items`, `search/*`, `ablations/phase5_starts`; 10 archive |
| `extract_hf.py` | Builds the same snapshot from the public Hugging Face dataset, cut where the post's database pull stopped, for anyone without database access | `rows`, `when`, `iso`, `CUTOFFS` | `search/memory_paranoia` (`fetch --from-hf`) |
| `timeline.py` | Phase 1 CLI: daily and weekly behavior per subject. Also the shared time and event helpers | `read_jsonl`, `parse_utc`, `pt_day`, `pt_week`, `VILLAGE_TZ`, `agent_actions`, `running_segments`, `add_running_overlap`, `short_name`, `NUDGE_MARKER`, `STANDBY_GOAL`, `BARE_CONTINUE_GOAL`, `DERIVED_ROOT` | 20 package files, e.g. `labels/phase2_items`, `search/*`, `ablations/phase5_resample`; 13 archive |
| `judge.py` | API clients, judge model table with prices, and the Phase 2 (and Phase 3-4) labeling CLI | `api_key()`, `anthropic_client()`, `openai_client()`, `JudgeModel`, `JUDGES`, `load_items`, `latest_items_dir`, `FALLBACK_ENV_PATH` | 26 package files (any module that calls an LLM; e.g. `ablations/phase5_resample`, `ablations/phase5_action_judge`, `labels/crosscheck`, `feedback/boundary_feedback`); 10 archive |
| `labels.py` | Loading judge labels, choosing per item the judge from the other lab than the subject | `load_run`, `load_other_lab_labels` | `ablations/phase5_resample`, `ablations/phase5_session`, `search/phase3_events`; 3 archive |
| `phase34_items.py` | Phase 3-4 CLI: builds mention items and memory-line items for the judge. Also memory-line helpers | `last_memory_of_day`, `line_hash`, `MIN_LINE_CHARS`, `MAX_LINE_CHARS`, `LINES_PER_BATCH`, `PHASE34_DIR` | `ablations/phase5_resample`, `ablations/phase5_session`, `ablations/phase5_note_writers`, `core/stance_timeline`; 5 archive |
| `early_tenure.py` | Paused share by days since an agent's start, waiting agents against same-goal peers (analysis) | `paused_by_day` (the pause-share calculation behind Table 1), `PAIRS`, `BINS` | `search/hinge_timeline`, `search/memory_paranoia` |
| `story_stats.py` | Paired tests for three steps of a proposed four-step story (analysis), and the report-writing helpers | `say`, `lines` (module-level list collecting report text), `sign_test`, `boot_ci`, `paired` | `search/loop_checks`, `search/refusal_rates`, `search/memory_paranoia`, `search/monitor_omission`, `search/terra_requests`; 12 archive |
| `stance_timeline.py` | Whether the stance in an agent's memory tracks how much it waits (analysis; calls LLMs) | `spearman`, `part_shares`, `rolling_behavior`, `waiting_share`, `period_of`, `SNAPSHOT`, `OUT_DATA` | `search/memory_paranoia` (`spearman`); 5 archive |
| `memory_retention.py` | How much memory is kept, rephrased or cut at each rewrite, by model (analysis; no LLM) | `units_of`, `words_of`, `normalized`, `best_match`, `compare`, `load_versions` | `labels/evidence_log` (`units_of`), `labels/evidence_audit` (`normalized`); 5 archive |

`__init__.py` is empty.

## Module details

### `extract.py` (Phase 0, database, no LLM)

```
uv run -m doom_loops.core.extract                    # both villages
uv run -m doom_loops.core.extract --village main     # repeatable; choices: main, open-chat
```

Writes `../data/shared/village-db-snapshots/<UTC stamp, e.g. 2026-11-02T2045Z>/<village>/` with gzipped JSONL per
table and a `manifest.json` (queries, row counts, subject ids, time), then a `COMPLETE` marker. Tables: `agents`,
`chat` (all speakers, since `START_DATE`), `events_light` (every agent action without model output), `events_subject`
(full event rows for subjects, plus every user message, which includes nudges), `memories` (every saved memory version
of each subject), `cu_sessions` (subjects' session goals), `day_sessions` (when the village was running).

`latest_snapshot_dir()` returns the newest folder whose name is a bare stamp (`YYYY-MM-DDTHHMMZ`) and that holds
`COMPLETE`. Suffixed folders from other projects (`_gemini`, `_sessions`) are skipped. Today it returns
`2026-11-02T2045Z`, the snapshot the post uses. **A new full pull silently changes the input of every analysis**,
so do not run `extract` unless you mean to move the whole study to new data.

### `timeline.py` (Phase 1, no LLM)

```
uv run -m doom_loops.core.timeline
```

Reads the latest snapshot and writes `../data/un-agentic/derived/<snapshot>/<village>/{daily,weekly}.csv`. Columns
per (subject, PT day or PT week): turns, messages, pauses, paused hours, running hours, paused share, computer-use
sessions, standby and bare-"Continue" sessions, mentions by others (full name or short name, by humans or agents),
nudges, memory versions and their mean length. A `Village median` pseudo-subject gives the daily median across all
agents that acted. Running time comes from `village_day_sessions` in `main`; `open-chat` has none, and neither does a snapshot built from the
public dataset, so there it is inferred from activity (gaps over 30 minutes end a running stretch).

### `judge.py` (Phase 2 and Phase 3-4 labels, calls LLMs)

```
uv run -m doom_loops.core.judge --judge haiku --run-name haiku-pilot --sample-per-group 3 --dry-run
uv run -m doom_loops.core.judge --judge haiku --run-name haiku-full
uv run -m doom_loops.core.judge --judge gpt6luna --run-name gpt6luna-full
uv run -m doom_loops.core.judge --judge sonnet --run-name sonnet-validation --item-ids <file of item ids>
uv run -m doom_loops.core.judge --judge haiku --run-name haiku-full --items-dir ../data/un-agentic/phase34/<snapshot>
```

Judges (`JUDGES`): `sonnet` = `claude-sonnet-5-5`, `haiku` = `claude-haiku-5-5` (Anthropic Messages API, adaptive
thinking, cached system prompt), `gpt6luna` = `gpt-6-luna` (OpenAI Responses API, `store=False`). All use strict JSON
schema output. Prompts and schemas live in `doom_loops/labels/judge_prompts.py`; items are built by
`doom_loops/labels/phase2_items.py` (Phase 2) or `phase34_items.py` (Phase 3-4). Other flags: `--kinds`,
`--effort` (low, default; medium; high), `--concurrency` (default 64).

Before any call it prints a pre-flight estimate (calls, input tokens, largest prompt, cost); `--dry-run` stops there.
Without `--items-dir` it labels the newest Phase 2 items folder. Output:
`<items dir>/labels/<run-name>/labels.jsonl`, one row per item with the system prompt hash, user prompt, raw
response, parsed label, stop reason, usage and cost, plus a `runs.jsonl` of run settings. Reruns skip labeled items,
and a run folder cannot mix judge models. A refused or truncated item is saved with its stop reason and no label;
there is no fallback model.

The study's rule is that each item is labeled by a judge from the other lab than its subject: Haiku 5.5 for GPT
agents, GPT-6 Luna for Claude agents. `labels.load_other_lab_labels` applies this rule when reading two runs.

### `labels.py` (no LLM)

`load_run(items_dir, run_name)` reads one run's `labels.jsonl` keyed by item id. `load_other_lab_labels(items_dir,
runs)` takes one run per lab and returns, per item, the label from the judge whose lab differs from the subject's
(`lab_of` comes from `doom_loops/labels/crosscheck.py`). The Phase 2 primary labels file
(`phase2/<snapshot>/labels/primary-v1.jsonl`) is written by `crosscheck.py`, not here.

### `phase34_items.py` (Phase 3-4 items, no LLM)

```
uv run -m doom_loops.core.phase34_items
```

Writes `../data/un-agentic/phase34/<snapshot>/`: `mentions.jsonl` (Phase 3: one item per message by someone else that
names a subject, nudges included, with five messages of context), `memory_lines.jsonl` (Phase 4: the unique lines of
each subject's last memory version per PT day, in batches of 50), `memory_line_index.jsonl` (which days each line
appears on) and `manifest.json`. Label them with `judge.py --items-dir`.

### `early_tenure.py` (database for `fetch`, no LLM)

```
uv run -m doom_loops.core.early_tenure fetch     # -> ../data/un-agentic/early_tenure/<peer>/
uv run -m doom_loops.core.early_tenure compare   # prints a table
```

Compares paused share in bins of days since first action (1-3, 4-10, 11-30, 31-60, 61-105) for each waiting agent
and an older agent with the same goal (`PAIRS`). The older agents started before the snapshot's `START_DATE`, so
`fetch` reads their first 105 days of events, running time and goals from the database. Days from Oct 20, 2026 on are
excluded (no pause tool). Caveat in the docstring: agents that started before 2026-03-24 began under a different
memory scaffold.

### `story_stats.py` (no LLM, no stage)

```
uv run -m doom_loops.core.story_stats    # -> outputs/story_stats.txt
```

Paired tests over Phase 5 resampling results in `../data/un-agentic/phase5/` (`midsession-swap`, `midsession-random`,
`early-swap`, `notes-swap`, `starts-gpt`). Not fully reproducible from this repository: `midsession-swap`,
`midsession-random` and `early-swap`, and the `minimal_memory` condition of `starts-gpt`, were made by scripts that
are not included. The unit is the logged context: samples of one context are averaged
first, and a model's own contexts are excluded from model comparisons. Tests are an exact sign test and a percentile
bootstrap (10,000 resamples) of the mean difference. Contexts within one moment are not independent, so these
intervals run narrow.

### `stance_timeline.py` (calls LLMs)

```
uv run -m doom_loops.core.stance_timeline validate [--dry-run]   # Haiku 5.5 re-tags 12 Sonnet-tagged memories
uv run -m doom_loops.core.stance_timeline tag [--dry-run]        # tag each subject's last memory of each PT day
uv run -m doom_loops.core.stance_timeline analyze                # -> outputs/stance_timeline/
```

Tags memory sentences as rules, posture, triggers or declines (prompt from
`doom_loops/ablations/phase5_stance_parts.py`), with Haiku 5.5 for GPT agents and GPT-6 Luna for Claude agents.
Rows go to `../data/un-agentic/phase5/stance-timeline/{validation-haiku,tags}.jsonl`. `analyze` joins them with the
Phase 1 `daily.csv` and the Phase 2 `primary-v1.jsonl` and writes daily and weekly CSVs, Spearman correlations and
two figures. It is exploratory: no post figure or table uses its output.

### `memory_retention.py` (no LLM)

```
uv run -m doom_loops.core.memory_retention compute      # -> ../data/un-agentic/memory-retention/pairs_v1.jsonl
uv run -m doom_loops.core.memory_retention report       # -> outputs/memory_retention.txt
uv run -m doom_loops.core.memory_retention activity     # -> ../data/un-agentic/memory-retention/activity_v2.jsonl
uv run -m doom_loops.core.memory_retention controlled   # prints retention at matched activity
uv run -m doom_loops.core.memory_retention ancova       # -> ancova_v2.json, outputs/memory_retention_ancova.txt, figure
uv run -m doom_loops.core.memory_retention plot-busy    # -> outputs/figures/memory_retention_busy_days.png
uv run -m doom_loops.core.memory_retention plot         # -> outputs/figures/memory_retention.png
uv run -m doom_loops.core.memory_retention by-month     # prints kept and cut share by model and month
uv run -m doom_loops.core.memory_retention examples     # prints sampled rephrased and cut units, to check the matcher
```

Splits each memory version into units (lines, then sentences) and classes each unit of the old version as kept
(exact match after normalizing), rephrased (shares enough content words with a new unit) or cut. Pairs are taken at
every save, one PT day apart and one week apart. Reads the latest snapshot plus `2026-11-06T1920Z_gemini` (more
models), if present. That snapshot came from a separate project and cannot be rebuilt here; without it, `compute`
prints a note and covers only the latest snapshot's subjects (both villages). `compute`, `activity` and `ancova` open their data files with mode `"x"`, so they refuse to run while
those files exist; bump the version in the constant to rerun.

## Pipeline order

1. **Snapshot**: the post reads `2026-11-02T2045Z`. Without database access, build it from the public dataset with
   `uv run -m doom_loops.core.extract_hf download`, then `build`. With access, `uv run -m doom_loops.core.extract` pulls
   a new, larger snapshot named after the current time (read-only).
2. **Timelines**: `uv run -m doom_loops.core.timeline` -> `derived/<snapshot>/<village>/{daily,weekly}.csv`.
3. **Labels** (continues in `doom_loops/labels/`):
   1. `uv run -m doom_loops.labels.phase2_items` builds Phase 2 message and decision items.
   2. `uv run -m doom_loops.core.judge` with `--dry-run` first, then the `haiku-full`, `gpt6luna-full` and
      `sonnet-validation` runs (paid).
   3. `doom_loops.labels.validation` (hand labels) and `doom_loops.labels.crosscheck` (agreement; writes
      `phase2/<snapshot>/labels/primary-v1.jsonl`).
   4. For Phase 3-4: `uv run -m doom_loops.core.phase34_items`, then `judge.py --items-dir
      ../data/un-agentic/phase34/<snapshot>` with each judge.

After that, `search/`, `feedback/` and `ablations/` read the snapshot, the timelines and the labels. Of the analysis
modules here, `memory_retention` needs only the snapshots; `stance_timeline analyze` needs steps 2 and 3;
`story_stats` needs Phase 5 results, some of them from scripts not in this repository; `early_tenure fetch` needs the database.

## Things to know before rerunning

- Output folders and files are never overwritten. `phase34_items` and `early_tenure fetch` create their output
  folder with `exist_ok=False`, and several stages write with mode `"x"`; a rerun on the same snapshot fails until you
  move the old output aside or version the name. The exceptions: `timeline.py` rewrites its CSVs, and the text
  reports and figures under `outputs/` are regenerated in place.
- `early_tenure` and `stance_timeline` resolve `latest_snapshot_dir()` at import time, so importing them (as
  `search/memory_paranoia` and `search/hinge_timeline` do) fails if no complete snapshot exists.
- `judge.py` sits in `core` but imports from `doom_loops/labels/` (`judge_prompts`, `phase2_items`), and
  `labels.py` imports `labels/crosscheck.py`, which imports `judge.py`. The packages depend on each other; the modules
  import without a cycle.
