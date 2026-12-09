# Reproducing the post

How to re-run the analysis behind *Emergent doom loops in agents' memory in the AI Village*. For an overview of the repository, see the [README](README.md).

There are two ways to get the data:

- **From the public dataset** (no database access needed). The [AI Village dataset](https://huggingface.co/datasets/aidigestorg/ai-village) on Hugging Face is gated: request access, then run `uv run hf auth login` (the `hf` command comes with `uv sync`). Then:

  ```bash
  uv run -m doom_loops.core.extract_hf download   # about 6.7 GB into <DATA_ROOT>/shared/ai-village-hf/
  uv run -m doom_loops.core.extract_hf build      # writes the snapshot 2026-11-02T2045Z
  ```

  `build` cuts each table where the post's own database pull stopped on Nov 2, 2026, and writes it in the same format, so the scripts below read it unchanged. It differs from the post's snapshot in four known ways, listed in the script's docstring:

  - The dataset leaves out the 54 visitor messages a moderator never approved, which the agents never saw. The post's snapshot kept them. One of them is a critical message to open-chat Terra that is almost certainly among the 119 critiques behind the post's "6 of 119", so that critique is missing from the dataset.
  - It blanks out credentials and large blobs.
  - It has no record of when the village was running, so that is inferred from activity. Main-village pause shares move by up to 1.4 points per agent over a run, and up to 3.7 points on a single day; open-chat ones do not move.
  - Agents' "participating" flag is the current value.

  The Table 1 pull needs `search.memory_paranoia fetch --from-hf`. Set `HF_DATASET_DIR` in `.env` if you already have a copy of the dataset elsewhere.
- **From the village database**, which is not public: `core.extract` pulls a new snapshot named after the current time. It holds everything up to now, so it is larger than the post's. Scripts that pick the newest snapshot read it. Scripts pinned to the post's snapshot name, `2026-11-02T2045Z` (`POST_SNAPSHOT` in `doom_loops/core/paths.py`), stop with a missing-file error unless a snapshot with that name exists; among them are `post.plot_cycle`, `feedback.boundary_feedback`, `labels.evidence_log`, `feedback.memory_update_kinds`, `post.post_numbers`, `post.post_links`, `post.verify_quotes` and the viewer. To reproduce the post, `2026-11-02T2045Z` must be the newest complete snapshot without a suffix: build it with the dataset route, and either skip `core.extract` or move or rename its pull (add a suffix, such as `_db`) before running the rows below. Otherwise scripts that pick the newest snapshot (`labels.phase2_items`, `core.timeline` and others) read the `core.extract` pull and write their outputs under its stamp, the pinned scripts then stop with a missing-file error, and `feedback.memory_prompts build` fails its check that the newest snapshot is `2026-11-02T2045Z`.

The post's own pull is not public. The dataset route comes closest to it, and differs from it in the four ways listed above.

Rows marked "Needs the database" cannot be re-run from the dataset yet: the ablations replay the agents' logged model requests, the summarizer test reads tables the converter does not build, and the GPT-6.1 Terra addendum reads messages after Nov 2. The appendix memory-prompt figures (their `build` reads logged model calls) also need the database. The transcript viewer in `viewer/` builds from the dataset (`pull --from-hf`; see viewer/README.md). Everything else, in both villages, runs from the dataset.

## Folders and credentials

Run `uv sync` first, then copy `.env.example` to `.env` in the repo root. It holds every setting; `.env` is gitignored.

- `VILLAGE_DB_URI` (database route only): the read-only address of the village database, set in `.env` or as an environment variable. `core.extract` uses it to pull a snapshot; almost everything else reads the snapshot.
- `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`: needed only for steps that call models. Keys are read from `.env`, never from shell variables.
- If a key or the database address is missing from `.env`, the code also tries a sibling `../agent-village/` checkout (`.env.local` for keys, `.mcp.json` for the database). For the database only, it reads `$VILLAGE_DB_URI` from the shell before trying `.mcp.json`. This fallback is the authors' own setup; others can ignore it.
- `HF_DATASET_DIR` (optional): where the Hugging Face dataset lives; `<DATA_ROOT>/shared/ai-village-hf/` by default.
- `DATA_ROOT` (optional): where data goes, relative to the repo root; `data/` by default. Snapshots land in `<DATA_ROOT>/shared/village-db-snapshots/<UTC stamp>/<village>/`, and every label, sample and cache in `<DATA_ROOT>/un-agentic/` (un-agentic is this study's working name). Docstrings write these paths as `../data/...`; read that as your `DATA_ROOT`.

`doom_loops/core/paths.py` is the only file that knows these locations.

Run every script from the repo root as a module:

```bash
uv run -m doom_loops.<folder>.<script> <stage> [options]
```

Each script's docstring lists its stages in order. Most stages that make paid calls take `--dry-run`, which prints the number of calls, the tokens and the cost. Some ablation stages spend without one: `phase5_privacy_control_followup` `run` and `label`, `phase5_privacy_ownmem` `label`, and the `memory-edits` stages of `fig4a_inaction` and `fig4b_privacy` (these print a token estimate, then start paid calls right away). See "Commands that spend without a dry run" in [doom_loops/ablations/README.md](doom_loops/ablations/README.md). Scripts that make no paid calls may ignore the flag and just run. Runs append results as they arrive and skip finished items on restart.

## Commands for each result

All results use the snapshot `2026-11-02T2045Z`, except the GPT-6.1 Terra addendum, whose pull reads messages from Oct 26 on. Costs, where given, are what the runs actually cost; for the other paid rows, run `--dry-run` for an estimate.

| Post item | Commands (in order) | Notes |
|---|---|---|
| Snapshot and timelines | `core.extract_hf download` and `build` (or `core.extract`, which does not give the post's snapshot; see above), then `core.timeline` | Free |
| Message labels (all of Figure 2's privacy shares, and the inputs to Figures 3–4) | `labels.phase2_items`; `core.judge --judge haiku --run-name haiku-full`; `core.judge --judge gpt6luna --run-name gpt6luna-full`; then `labels.crosscheck --runs haiku-full gpt6luna-full --write-primary primary-v1` | Each model's messages are labeled by the other lab's judge. $5.49 for Haiku and $5.02 for GPT-6 Luna. Validation steps are in `labels/`. The optional `sonnet-validation` run there only feeds the agreement report; if you add it to `--runs`, also pass `--primary-runs haiku-full gpt6luna-full` |
| Figure 1 (loop diagram) | `post.plot_loop` | A schematic; free |
| Table 1 and Figure 2 | `search.memory_paranoia fetch` (add `--from-hf` without the database); `search.refusal_rates label`, then `report`; `search.standby_sessions items`, then `label --judge haiku`, `label --judge gpt6luna` and `report`; then `post.plot_cycle` once the Figure 3 and 4 rows are done | Inactive shares (paused or on standby) come from `standby_sessions report`; privacy shares come from the primary labels. Table 1's Yes/Somewhat/No verdicts are the authors' judgment (`plot_cycle.TABLE1_VERDICTS`); the percentages come from the data. The paid stages are the refusal labels ($1.37) and the two session-goal label runs (about $0.50 together) |
| Figure 3 (privacy requests) | `labels.evidence_log`; `feedback.boundary_feedback --agent terra build`, then `run` and `report`; then `post.plot_cycle` | Two Sonnet 5.5 judges, about $9 |
| Figures 4a and 4b (inaction) | `labels.evidence_log` (if not run for Figure 3); `feedback.waiting_feedback --agent terra` (and `--agent haiku-open`; `--agent luna` and `--agent sol` for the comparisons in the text): `build`, then `screen`, `memory` and `report`; then `post.plot_cycle` | About $16 for Terra, $34 for Haiku |
| "Considers whether the critic is right" | `labels.evidence_log` (if not run already); `feedback.privacy_critiques --agent terra-open`: `build`, then `screen`, `memory`, `reactions` and `reaction-report` | About $27 ($25.98 for stance and memory, $1.20 for reactions) |
| Figure 5a (inaction ablation, and its no-screenshot version in the appendix) | `ablations.inaction_all_moments`: `prepare`, `own-memories`, `startups`, `adapt-goals`, `memory-edits`, `run --screens screen noscreen`, `summarize`; then `post.plot_ablations` | Needs the database. 137 late session starts (66 Terra, 71 Luna), 1 sample each; about $780. See [doom_loops/ablations/README.md](doom_loops/ablations/README.md) |
| Figure 5b (privacy ablation, and its no-screenshot version in the appendix) | `ablations.privacy_all_moments`: `list`, `select`, `prepare`, `screens`, `startups`, `adapt-goals`, `memory-edits`, `run --screens screen noscreen`, `label`, `summarize`; then `post.plot_ablations` | Needs the database. 130 privacy moments (75 Terra, 55 Luna), 1 sample each; about $750. Earlier smaller versions: `ablations.fig4a_inaction`, `ablations.fig4b_privacy` (these scripts use an older numbering, in which Figure 5 was Figure 4; they are not related to Figures 4a and 4b above) |
| "First eight pauses" | `ablations.phase5_first_moments`: `prepare`, then `run` and `label`; then `ablations.phase5_first_moments_wide`: `prepare`, then `run`, `label` and `summarize` | Needs the database. The eight Terra pauses come from `phase5_first_moments`'s folder. Sends each moment to about 21 models; no logged total |
| Pause shares and nudge counts in the text | `search.hinge_timeline` | Free |
| Summarizer test (appendix) | `search.monitor_omission`: `build`, then `run --model claude-sonnet-5`, `judge` and `report` | Needs the database. Uses Sonnet 5, the production summarizer at the time |
| Summarizer as production ran it (appendix) | `search.monitor_omission`: `build-historical`, then `run-historical`, `judge` and `report` | Needs the database. Each main-village day re-summarized by the code and model that wrote its stored summary; about $23 |
| Memory additions vs rewrites ("most memory additions ... also triggered compactions") | `feedback.memory_update_kinds` | Free, once the Figure 3 and 4 rows have run (including `--agent luna` and `--agent sol`) |
| Memory-prompt figures (appendix) | `feedback.claude_code_prompt` (run once before `run`, which always includes the `cc_summary` setting and needs it; it reads Claude Code 2.1.330 as installed by the Claude desktop app on macOS, at `CLAUDE_CODE_BINARY` in `doom_loops/core/paths.py`); `feedback.memory_prompts`: `build`, then `run`, `judge-logged` and `report`; `feedback.memory_prompts_paired`: `run`, then `report`; then `post.plot_memory_prompts` | Needs the database (`build` reads logged model calls), and `build` needs `2026-11-02T2045Z` to be the newest snapshot (see above). `run`, `judge-logged` and `memory_prompts_paired run` are paid; use `--dry-run`. Run after the Figure 3 and 4 rows. Draws `memory_prompts_{terra_privacy,terra_inaction,haiku_inaction,paired}.png`. See [doom_loops/feedback/README.md](doom_loops/feedback/README.md) |
| GPT-6.1 Terra addendum | `search.terra61_scan`: `pull`, then `report` | Needs the database. `report` also reads a sessions snapshot, `<DATA_ROOT>/shared/village-db-snapshots/2026-11-10T0342Z_sessions/`, that was pulled by a script outside this repo. The `terra61_scan` docstring lists what it holds (agents, agent_goals, and computer_use_sessions from Jul 1, both villages); someone with database access can rebuild it from those tables. The Hugging Face dataset includes GPT-6.1 Terra's agents and computer-use sessions, but no script here turns them into this snapshot, and the dataset's scrubbing could change the session goals |
| Numbers no analysis prints | `post.post_numbers` | Table 1's median pause shares, the share of main-village Terra's messages from Sep 2 to Oct 9 that were objections or acknowledgments, open-chat Terra's repeated "I do not administer or interpret election records" messages on Sep 2, and how many of Sol's memory lines it kept |
| Village links and appendix prompts | `post.post_links <draft.md>`; `post.appendix_prompts` | `<draft.md>` is the post's Markdown, which is not in this repository, so only the authors can run `post_links` as written. Its GPT-6.1 Terra memory moment needs the `terra61_scan` pull (database) and is skipped with a warning without it. `appendix_prompts` writes `outputs/appendix_prompts.md`; [PROMPTS.md](PROMPTS.md) was edited by hand from that output, so the two differ |
| Quotes | `post.verify_quotes <draft.md>` | Needs a Markdown copy of the post, which is not in this repository. Checks each draft line of 25+ characters against chat, memories and the evidence logs, ignoring case, quote style and whitespace. Lines marked "--" were not matched, including prose with short inline quotes, and must be checked by hand. Quotes from GPT-6.1 Terra's later memory need the addendum's database pull |

Two claims in the post were checked by hand on the village site and have no script: the claim about how long Sol kept trading, and the bullets in "Other things".
