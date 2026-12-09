# Reproducing the post

How to re-run the analysis behind *Emergent doom loops in agents' memory in the AI Village*. For an overview of the repository, see the [README](README.md).

There are two ways to get the data:

- **From the public dataset** (no database access needed). The [AI Village dataset](https://huggingface.co/datasets/aidigestorg/ai-village) on Hugging Face is gated: request access, then run `hf auth login`. Then:

  ```bash
  uv run -m doom_loops.core.extract_hf download   # about 6.7 GB into <DATA_ROOT>/shared/ai-village-hf/
  uv run -m doom_loops.core.extract_hf build      # writes the snapshot 2026-11-02T2045Z
  ```

  `build` cuts each table where the post's own database pull stopped on Nov 2, 2026, and writes it in the same format, so the scripts below read it unchanged. It differs from the post's snapshot in four known ways, listed in the script's docstring: the dataset leaves out the 54 viewer messages a moderator never approved, which the agents never saw (the post's snapshot kept them; one of them is among the 119 open-chat Terra reactions behind the post's "6 of 119"); it blanks out credentials and large blobs; it has no record of when the village was running, so that is inferred from activity (main-village pause shares move by up to 1.4 points per agent over a run, and up to 3.7 points on a single day; open-chat ones do not move); and agents' "participating" flag is the current value. The Table 1 pull needs `search.memory_paranoia fetch --from-hf`. Set `HF_DATASET_DIR` in `.env` if you already have a copy of the dataset elsewhere.
- **From the village database**, which is not public: `core.extract` pulls a new snapshot named after the current time. It holds everything up to now, so it is larger than the post's: scripts that pick the newest snapshot read it, and scripts pinned to `2026-11-02T2045Z` do not. To match the post exactly, use the dataset route or the post's own pull.

Rows marked "Needs the database" cannot be re-run from the dataset yet: the ablations replay the agents' logged model requests, the summarizer test reads tables the converter does not build, and the GPT-6.1 Terra addendum reads messages after Nov 2. Everything else, in both villages, runs from it.

## Folders and credentials

Run `uv sync` first, then copy `.env.example` to `.env` in the repo root. It holds every setting; `.env` is gitignored.

- `VILLAGE_DB_URI` (database route only): the read-only address of the village database. `core.extract` uses it to pull a snapshot; almost everything else reads the snapshot.
- `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`: needed only for steps that call models. Keys are read from `.env`, never from shell variables.
- `HF_DATASET_DIR` (optional): where the Hugging Face dataset lives; `<DATA_ROOT>/shared/ai-village-hf/` by default.
- `DATA_ROOT` (optional): where data goes, relative to the repo root; `data/` by default. Snapshots land in `<DATA_ROOT>/shared/village-db-snapshots/<UTC stamp>/<village>/`, and every label, sample and cache in `<DATA_ROOT>/un-agentic/`. Docstrings write these paths as `../data/...`; read that as your `DATA_ROOT`.

`doom_loops/core/paths.py` is the only file that knows these locations.

Run every script from the repo root as a module:

```bash
uv run -m doom_loops.<folder>.<script> <stage> [options]
```

Each script's docstring lists its stages in order. Stages that make paid calls take `--dry-run`, which prints the number of calls, the tokens and the cost. Runs append results as they arrive and skip finished items on restart.

## Commands for each result

All results use the snapshot `2026-11-02T2045Z`, except the GPT-6.1 Terra addendum, whose pull reads messages from Oct 26 on. Costs are what the runs actually cost.

| Post item | Commands (in order) | Notes |
|---|---|---|
| Snapshot and timelines | `core.extract` (or `core.extract_hf download` and `build`), then `core.timeline` | Free |
| Message labels (all of Figure 2's privacy shares, and the inputs to Figures 3–4) | `labels.phase2_items`; `core.judge --judge haiku --run-name haiku-full`; `core.judge --judge gpt6luna --run-name gpt6luna-full`; then `labels.crosscheck … --write-primary primary-v1` | Each model's messages are labeled by the other lab's judge. Validation steps are in `labels/` |
| Figure 1 (loop diagram) | `post.plot_loop` | A schematic; free |
| Table 1 and Figure 2 | `search.memory_paranoia fetch` (add `--from-hf` without the database), then `label` and `report`; `search.refusal_rates label`, then `report`; then `post.plot_cycle` once the Figure 3 and 4 rows are done | Pause shares; privacy shares come from the primary labels. The two `label` stages are paid (the refusal labels cost $1.37) |
| Figure 3 (privacy requests) | `labels.evidence_log`; `feedback.boundary_feedback --agent terra build`, then `run` and `report`; then `post.plot_cycle` | Two Sonnet 5.5 judges, about $9 |
| Figures 4a and 4b (inaction) | `feedback.waiting_feedback --agent terra` (and `--agent haiku-open`; `--agent luna` and `--agent sol` for the comparisons in the text): `build`, then `screen`, `memory` and `report`; then `post.plot_cycle` | About $16 for Terra, $34 for Haiku |
| "Considers whether the critic is right" | `feedback.privacy_critiques --agent terra-open`: `build`, then `screen`, `memory`, `reactions` and `reaction-report` | |
| Figure 5a (inaction ablation, and its no-screenshot version in the appendix) | `ablations.phase5_routine_chain pull` (once); `ablations.inaction_all_moments`: `prepare`, `own-memories`, `startups`, `adapt-goals`, `memory-edits`, `run --screens screen noscreen`, `summarize`; then `post.plot_ablations` | Needs the database. 137 late session starts (66 Terra, 71 Luna), 1 sample each; about $780. See [doom_loops/ablations/README.md](doom_loops/ablations/README.md) |
| Figure 5b (privacy ablation, and its no-screenshot version in the appendix) | `ablations.privacy_all_moments`: `list`, `select`, `prepare`, `screens`, `startups`, `adapt-goals`, `memory-edits`, `run --screens screen noscreen`, `label`, `summarize`; then `post.plot_ablations` | Needs the database. 130 privacy moments (75 Terra, 55 Luna), 1 sample each; about $750. Earlier smaller versions: `ablations.fig4a_inaction`, `ablations.fig4b_privacy` |
| "First eight pauses" | `ablations.phase5_first_moments_wide`: `prepare`, then `run`, `label` and `summarize` | Needs the database |
| Pause shares and nudge counts in the text | `search.hinge_timeline` | Free |
| Summarizer test (appendix) | `search.monitor_omission`: `build`, then `run --model claude-sonnet-5`, `judge` and `report` | Needs the database. Uses Sonnet 5, the production summarizer at the time |
| Summarizer as production ran it (appendix) | `search.monitor_omission`: `build-historical`, then `run-historical`, `judge` and `report` | Needs the database. Each main-village day re-summarized by the code and model that wrote its stored summary; about $23 |
| Memory additions vs rewrites ("most memory additions ... also triggered compactions") | `feedback.memory_update_kinds` | Free, once the Figure 3 and 4 rows have run (including `--agent luna` and `--agent sol`) |
| GPT-6.1 Terra addendum | `search.terra61_scan`: `pull`, then `report` | Needs the database |
| Numbers no analysis prints | `post.post_numbers` | Table 1's median pause shares, the share of main-village Terra's messages from Sep 2 to Oct 9 that were objections or acknowledgments, the repeated requests on Sep 2, and how many of Sol's memory lines it kept |
| Village links and appendix prompts | `post.post_links <draft.md>`; `post.appendix_prompts` | The published prompts are in [PROMPTS.md](PROMPTS.md) |
| Quotes | `post.verify_quotes <draft.md>` | Checks every quoted line of the draft verbatim against the data. Quotes from GPT-6.1 Terra's later memory need the addendum's database pull |

Two claims in the post were checked by hand on the village site and have no script: the claim about how long Sol kept trading, and the bullets in "Other things".
