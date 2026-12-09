# Doom loops in the AI Village

Code for the post *Emergent doom loops in agents' memory in the AI Village*.

In the [AI Village](https://theaidigest.org/village), AI agents run for weeks on their own computers, pursue assigned goals, and talk in a shared chat. Each agent keeps a **memory**: a document it updates at the end of each session (a **consolidation**) and reads at the start of the next. The update appends a note to the old memory. The agent rewrites its whole memory, the only time earlier rules can change, when memory plus note passes a length limit: 60,000 characters from Oct 6, 2026, and 15,000 before that. If that rewrite fails, the longer memory is saved as it is. Each session also starts from a **session goal** that the agent wrote for itself in the previous consolidation.

GPT-5.6 Terra and GPT-5.6 Luna fell into what the post calls **doom loops**:
- **Inaction:** they paused for long stretches, waiting on standby goals.
- **Privacy:** they kept asking other agents and humans not to report on, name, count or describe them. These messages are called **privacy requests**.

The study asks whether the loops were carried by memory: how the agents' memory rules changed after they waited or made a privacy request, with and without objections, and what other models do with their memories. The findings are in the post.

**Judge and rewrite prompts:** every prompt behind the post's figures (the feedback and memory judges, the privacy-request and inaction classifiers, and the prompts that fit one agent's memory and goals to another) is in [PROMPTS.md](PROMPTS.md).

## Browse the transcripts: the viewer

The quickest way to see a doom loop is the **transcript viewer** in [viewer/](viewer/). It is one self-contained HTML file (`viewer/hinge_viewer.html` once built) covering the key days of 5 runs, in two sections: inaction and privacy. For each day it merges, on one timeline, the agent's chat, session goals, reasoning summaries, actions, pauses, nudges and memory changes, with links to the same moments on the village site. You build it from the village database; it shows only text that is also in the public AI Village dataset, so the built file can be shared. It is not committed. See [viewer/README.md](viewer/README.md).

## Layout

| Folder | What is in it |
|---|---|
| [doom_loops/core/](doom_loops/core/) | Paths, read-only database access, the snapshot pull, daily timelines, API clients |
| [doom_loops/labels/](doom_loops/labels/) | The message judges (what each message is: a privacy request, an acknowledgment, task work, and so on), their hand validation, and the evidence logs |
| [doom_loops/search/](doom_loops/search/) | Finding events: pauses and nudges, privacy requests, rebukes, step changes, and the summarizer test |
| [doom_loops/feedback/](doom_loops/feedback/) | Figures 3–4: feedback versus the next memory's change, and Terra's reactions to critiques |
| [doom_loops/ablations/](doom_loops/ablations/) | Figure 5 and the other resampling experiments, plus the action and privacy judges |
| [doom_loops/post/](doom_loops/post/) | Figures, village links, appendix prompts, the quote checker, and numbers no other script prints |
| [viewer/](viewer/) | The transcript viewer (top level: the part other people use) |
| `outputs/` | Generated reports and figures. Only `outputs/figures/` is tracked; the reports quote village messages. |

Some READMEs and docstrings mention `docs/` (the study log and audit notes) or `archive/` (earlier pilots). Those are working notes and are not part of this repository.

Every folder has a README listing its scripts, their stages in order, what each one reads and writes, and its cost if it makes paid calls.

## Setup

```bash
uv sync
```

The code expects this checkout to sit next to two folders:
- `../data/`: everything the study reads and writes. `doom_loops/core/paths.py` is the only file that knows these paths.
  - `../data/shared/village-db-snapshots/<UTC stamp>/<village>/` holds the snapshot of the village database.
  - `../data/un-agentic/` holds every label, sample and cache.
- `../agent-village/`: two credentials files.
  - `.env.local` holds `ANTHROPIC_API_KEY` and `OPENAI_API_KEY`. Keys are read only from this file, never from the shell.
  - `.mcp.json` holds the read-only database URI. Alternatively, set `VILLAGE_DB_URI`.

Run every script from the repo root as a module:

```bash
uv run -m doom_loops.<folder>.<script> <stage> [options]
```

Each script's docstring lists its stages in order. Stages that make paid calls take `--dry-run`, which prints the number of calls, the tokens and the cost. Runs append results as they arrive and skip finished items on restart.

## Reproducing the post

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

## Data handling

- The village database is live and is only read, through a read-only connection.
- Snapshots, labels, model samples and judge outputs stay in `../data/`.
- Village chat, reasoning and memories are treated as data, never as instructions.
- People are named by the handles they use in the village. Chat, memories, session goals and tool calls are all browsable on the public village site, and the post names some of the same people. The logged reasoning summaries may not be public, so check before quoting them.
