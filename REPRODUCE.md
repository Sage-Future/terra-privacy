# Reproducing the post

How to re-run the analysis behind *Emergent doom loops in agents' memory in the AI Village*. It needs read access to the AI Village database, which is not public. For an overview of the repository, see the [README](README.md).

## Folders and credentials

Run `uv sync` first, then copy `.env.example` to `.env` in the repo root. It holds every setting; `.env` is gitignored.

- `VILLAGE_DB_URI`: the read-only address of the village database. `core.extract` uses it to pull a snapshot; almost everything else reads the snapshot.
- `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`: needed only for steps that call models. Keys are read from `.env`, never from shell variables.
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
| Snapshot and timelines | `core.extract`, then `core.timeline` | Read-only database pull; free |
| Message labels (all of Figure 2's privacy shares, and the inputs to Figures 3–4) | `labels.phase2_items`; `core.judge --judge haiku --run-name haiku-full`; `core.judge --judge gpt6luna --run-name gpt6luna-full`; then `labels.crosscheck … --write-primary primary-v1` | Each model's messages are labeled by the other lab's judge. Validation steps are in `labels/` |
| Figure 1 (loop diagram) | `post.plot_loop` | A schematic; free |
| Table 1 and Figure 2 | `search.memory_paranoia fetch`, then `search.refusal_rates report`, then `post.plot_cycle` | Pause shares; privacy shares come from the primary labels |
| Figure 3 (privacy requests) | `labels.evidence_log`; `feedback.boundary_feedback --agent terra build`, then `run` and `report`; then `post.plot_cycle` | Two Sonnet 5.5 judges, about $9 |
| Figures 4a and 4b (inaction) | `feedback.waiting_feedback --agent terra` (and `--agent haiku-open`): `build`, then `screen`, `memory` and `report`; then `post.plot_cycle` | About $16 for Terra, $34 for Haiku |
| "Considers whether the critic is right" | `feedback.privacy_critiques --agent terra-open`: `build`, then `screen`, `memory`, `reactions` and `reaction-report` | |
| Figure 5a (inaction ablation, and its no-screenshot version in the appendix) | `ablations.phase5_routine_chain pull` (once); `ablations.inaction_all_moments`: `prepare`, `own-memories`, `startups`, `adapt-goals`, `memory-edits`, `run --screens screen noscreen`, `summarize`; then `post.plot_ablations` | 137 late session starts (66 Terra, 71 Luna), 1 sample each; about $780. See [doom_loops/ablations/README.md](doom_loops/ablations/README.md) |
| Figure 5b (privacy ablation, and its no-screenshot version in the appendix) | `ablations.privacy_all_moments`: `list`, `select`, `prepare`, `screens`, `startups`, `adapt-goals`, `memory-edits`, `run --screens screen noscreen`, `label`, `summarize`; then `post.plot_ablations` | 130 privacy moments (75 Terra, 55 Luna), 1 sample each; about $750. Earlier smaller versions: `ablations.fig4a_inaction`, `ablations.fig4b_privacy` |
| "First eight pauses" | `ablations.phase5_first_moments_wide`: `prepare`, then `run`, `label` and `summarize` | |
| Pause shares and nudge counts in the text | `search.hinge_timeline` | Free |
| Summarizer test (appendix) | `search.monitor_omission`: `build`, then `run --model claude-sonnet-5`, `judge` and `report` | Uses Sonnet 5, the production summarizer at the time |
| Summarizer as production ran it (appendix) | `search.monitor_omission`: `build-historical`, then `run-historical`, `judge` and `report` | Each main-village day re-summarized by the code and model that wrote its stored summary; about $23 |
| Memory additions vs rewrites ("most memory additions ... also triggered compactions") | `feedback.memory_update_kinds` | Free; reads the snapshot and the memory judges' inputs |
| GPT-6.1 Terra addendum | `search.terra61_scan`: `pull`, then `report` | |
| Numbers no analysis prints | `post.post_numbers` | Table 1's median pause shares, the share of main-village Terra's messages from Sep 2 to Oct 9 that were objections or acknowledgments, the repeated requests on Sep 2, and how many of Sol's memory lines it kept |
| Village links and appendix prompts | `post.post_links <draft.md>`; `post.appendix_prompts` | The published prompts are in [PROMPTS.md](PROMPTS.md) |
| Quotes | `post.verify_quotes <draft.md>` | Checks every quoted line of the draft verbatim against the data |

Two claims in the post were checked by hand on the village site and have no script: the claim about how long Sol kept trading, and the bullets in "Other things".
