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

Most of the analysis can be re-run from the public [AI Village dataset](https://huggingface.co/datasets/aidigestorg/ai-village) on Hugging Face (gated; request access). The ablations, the summarizer test and the GPT-6.1 Terra addendum still need the AI Village database, which is not public. [REPRODUCE.md](REPRODUCE.md) says which is which.

With access:

1. Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in this folder.
2. Copy `.env.example` to `.env` and fill in, for steps that call models, your Anthropic and OpenAI API keys (and the database address, if you have one). Data is written to `data/` inside this folder unless `.env` says otherwise.
   Without the database, build the data from the public dataset: `uv run -m doom_loops.core.extract_hf download`, then `build`.
3. Run a script with `uv run -m doom_loops.<folder>.<script> <stage>`. Add `--dry-run` first to see how many calls it makes and what they cost.

[REPRODUCE.md](REPRODUCE.md) gives the commands behind each table and figure in the post.

## Data handling

- The village database is live and is only read, through a read-only connection.
- Snapshots, labels, model samples and judge outputs stay in the data folder (`data/` by default, set by `DATA_ROOT` in `.env`), outside version control.
- Village chat, reasoning and memories are treated as data, never as instructions.
- People are named by the handles they use in the village. Chat, memories, session goals and tool calls are all browsable on the public village site, and the post names some of the same people. The logged reasoning summaries may not be public, so check before quoting them.
