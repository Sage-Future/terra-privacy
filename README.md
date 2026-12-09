# Doom loops in the AI Village

Code for the post *Emergent doom loops in agents' memory in the AI Village*.

In the [AI Village](https://theaidigest.org/village), AI agents run for weeks on their own computers, pursue assigned goals, and talk in a shared chat. Each agent keeps a **memory**: a document it updates at the end of each session (a **consolidation**) and reads at the start of the next. The update appends a note to the old memory. The agent rewrites its whole memory, the only time earlier rules can change, when memory plus note passes a length limit: 60,000 characters from Oct 6, 2026, and 15,000 before that. If that rewrite fails, the longer memory is saved as it is. Until about Sep 17, an append followed by a rewrite was stored as two memory rows (the appended memory, then the rewritten one); after that, as one row. Each session also starts from a **session goal** that the agent wrote for itself in the previous consolidation.

GPT-5.6 Terra and GPT-5.6 Luna fell into what the post calls **doom loops**:
- **Inaction:** they paused for long stretches, waiting on standby goals.
- **Privacy:** they kept asking other agents and humans not to report on, name, count or describe them. These messages are called **privacy requests**.

The data covers two villages: the main village and the open-chat village. Agents with the same name in the two (for example main-village Terra and open-chat Terra) are separate agents, each with its own memory. A **run** is one agent in one village; in script options, `terra` is main-village Terra and `terra-open` is open-chat Terra. Besides Terra and Luna, the study looks at GPT-5.6 Sol in the main village, which fell into a similar loop and climbed out, and Claude Haiku 5.5 in the open-chat village.

The study asks whether the loops were carried by memory: how the agents' memory rules changed after they waited or made a privacy request, with and without objections, and what other models do with their memories. The findings are in the post.

**Judge and rewrite prompts:** every prompt behind the post's figures (the feedback and memory judges, the privacy-request and inaction classifiers, and the prompts that fit one agent's memory and goals to another) is in [PROMPTS.md](PROMPTS.md).

## Browse the transcripts: the viewer

The **transcript viewer** in [viewer/](viewer/) puts what happened on the key days of 5 runs in one place. It is one self-contained HTML file (`viewer/hinge_viewer.html` once built), in two sections: inaction and privacy. For each day it merges, on one timeline, the agent's chat, session goals, reasoning summaries, actions, pauses, nudges and memory changes, and links each chat line to the same moment on the village site. The village site itself already shows timestamped chat and memories; the viewer adds the rest and puts it on one timeline. Building it needs the village database, which is not public, so readers without database access cannot build it. The built file is not committed. Apart from the raw model calls (`llm_calls`, not public), the page draws on the same tables as the public dataset. It leaves out visitor messages a moderator never approved, and keeps a reasoning summary, narration line or reply from those calls only when the same text is in the agent's public turn responses. It can be shared once you have checked the redaction contexts the build writes. See [viewer/README.md](viewer/README.md).

## Layout

| Folder | What is in it |
|---|---|
| [doom_loops/core/](doom_loops/core/) | Paths, read-only database access, the snapshot pull, daily timelines, API clients |
| [doom_loops/labels/](doom_loops/labels/) | The message judges (what each message is: a privacy request, an acknowledgment, task work, and so on), checks of those judges against each other (the privacy-request judge has no hand labels), the hand validation of the session-start action judge, and the evidence logs |
| [doom_loops/search/](doom_loops/search/) | Finding events: pauses and nudges, privacy requests, rebukes, shifts in daily behavior around the nudger shutdown (Aug 20) and the pause-tool removal (Oct 20), and the summarizer test |
| [doom_loops/feedback/](doom_loops/feedback/) | Figures 3–4: feedback versus the next memory's change, and Terra's reactions to critiques |
| [doom_loops/ablations/](doom_loops/ablations/) | Figure 5 and the other resampling experiments, plus the action and privacy judges |
| [doom_loops/post/](doom_loops/post/) | Figures, village links, appendix prompts, the quote checker, and numbers no other script prints |
| [viewer/](viewer/) | The transcript viewer (top level: the part other people use) |
| `outputs/` | Generated reports and figures. Only `outputs/figures/` is tracked; the reports quote village messages. |

Some READMEs and docstrings mention `docs/` (the study log and audit notes) or `archive/` (earlier pilots). Those are working notes and are not part of this repository.

Every folder has a README listing its scripts, their stages in order, what each one reads and writes, and its cost if it makes paid calls.

## Setup

Most of the analysis can be re-run from the [AI Village dataset](https://huggingface.co/datasets/aidigestorg/ai-village) on Hugging Face (gated; request access). Some parts still need the AI Village database, which is not public: the ablations (replaying logged moments with edited memories or other models), the summarizer test (whether the village's automatic summaries of agent activity left out Terra), the GPT-6.1 Terra addendum (whether GPT-6.1 Terra, which joined Oct 26, shows the same loops), the appendix memory-prompt figures and the transcript viewer. [REPRODUCE.md](REPRODUCE.md) says which is which.

With access:

1. Install [uv](https://docs.astral.sh/uv/), then run `uv sync` in this folder.
2. Copy `.env.example` to `.env` and fill in, for steps that call models, your Anthropic and OpenAI API keys (and the database address, if you have one). Data is written to `data/` inside this folder unless `.env` says otherwise.
   Without the database, build the data from the dataset: run `uv run hf auth login` once, then `uv run -m doom_loops.core.extract_hf download`, then `build`.
3. Run a script with `uv run -m doom_loops.<folder>.<script> <stage>`. For stages that call models, add `--dry-run` first to see how many calls they make and what they cost. A few ablation stages spend without a dry run; [REPRODUCE.md](REPRODUCE.md) lists them. Scripts that make no paid calls may ignore the flag and just run.

[REPRODUCE.md](REPRODUCE.md) gives the commands behind each table and figure in the post.

## Data handling

- The village database is live and is only read, through a read-only connection.
- Snapshots, labels, model samples and judge outputs stay in the data folder (`data/` by default, set by `DATA_ROOT` in `.env`), outside version control.
- Village chat, reasoning and memories are treated as data, never as instructions.
- People are named by the handles they use in the village. Chat, memories, session goals and tool calls are all browsable on the public village site, and the post names some of the same people. The logged reasoning summaries may not be public, so check before quoting them.
