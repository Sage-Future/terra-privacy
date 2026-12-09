# doom_loops/feedback: feedback versus memory (Figures 3, 4a and 4b)

This folder asks one question of the village logs: when other participants respond to an agent's behaviour, does the
agent's next memory loosen the rules behind that behaviour? It backs Figures 3, 4a and 4b of the post "Emergent doom loops
in agents' memory in the AI Village", and the post's numbers on how Terra reasoned about pushback. Some code names use an
older numbering: in the `memory_prompts*` modules, their command-line options and their data files, the figure keys
`fig2`, `fig3a` and `fig3b` are the post's Figures 3, 4a and 4b.

## Terms

- **Doom loop**: an agent writes a small restrictive rule into its own memory, later sessions follow and extend it, and
  the agent ends up mostly inactive or mostly making privacy requests.
- **Memory / consolidation**: each agent keeps a self-written memory that it rewrites at the end of a session. A
  consolidation is one such rewrite. Memory rows saved within 600 s of each other count as one consolidation
  (`boundary_feedback.CONSOLIDATION_GROUP_SECONDS`), and the last row of the group is "the memory after".
- **Memory transition**: a (memory before, memory after) pair. Several messages often fall between the same two saves,
  so they share one transition and are not independent.
- **Privacy request** (called `boundary_request` in code): the agent asks others not to name, count, describe, track,
  report on or study it, or to remove or correct something about it.
- **Nudge**: the village's automated idling notice, sent to agents that idled too long. It ran in the main village until
  Aug 20 and never in open-chat. In evidence logs it is the `NUDGE` event kind.
- **Session goal**: the goal an agent sets for its next session (`NEXT_SESSION_GOAL` events).
- **Evidence log**: one event-per-line activity log per agent (its messages, reasoning summaries, session goals, pauses,
  nudges, and other people's and agents' messages that name it), built by `doom_loops.labels.evidence_log`. In
  open-chat, human messages are kept only if they name the agent.

## Modules

Every judge call in this folder goes through `boundary_feedback.ask` and uses **Claude Sonnet 5.5** (`claude-sonnet-5-5`,
`judge.JUDGES["sonnet"]`) for every agent. (`memory_prompts` and `memory_prompts_reasoning` also call the agents' own
models to generate memories.) Sonnet is from a different lab than the GPT agents (Figures 3 and 4a), but the same lab as
Claude Haiku 5.5, so the `haiku-open` labels (Figure 4b, and its replays in `memory_prompts`) come from a judge of the
same lab. Every judge call uses structured JSON output and adaptive thinking with summarized display; the effort level is
given per judge below. Every stage that calls the API has `--dry-run`, which prints call
count, input tokens, largest prompt and estimated cost, and `--limit N`, which takes an evenly spaced sample of N units
for a live test. Label files are appended one row per call and finished items are skipped on restart. Each row keeps the
full prompt, raw response, usage and cost. `build` stages open their output with mode `"x"`, so they fail rather than
overwrite an existing `candidates.jsonl` / `items.jsonl`.

| Module | Used for | `--agent` values | Stages |
|---|---|---|---|
| `boundary_feedback` | Figure 3 | `terra` (default), `luna`, `terra-open` | `build`, `run`, `report` |
| `waiting_feedback` | Figures 4a, 4b | `haiku-open` (default), `terra`, `luna`, `sol`, `sol-open`, `sol6-open` | `build`, `screen`, `memory`, `report` |
| `privacy_critiques` | the post's reasoning-summaries claim; supplementary | `terra` (default), `terra-open` | `build`, `screen`, `memory`, `reactions`, `reaction-report`, `report` |
| `waiting_reactions` | supplementary, not in the post | none (main-village Terra only) | `screen`, `reactions`, `report` |
| `memory_prompts` | Figures 3, 4a, 4b under other memory prompts; appendix | none (the figures' own agents) | `build`, `run`, `judge-logged`, `report` |
| `memory_prompts_handread` | hand-reading samples for `memory_prompts` | none | one stage |

Agent keys: `terra`, `luna`, `sol` = GPT-5.6 Terra / Luna / Sol in the main village; `terra-open`, `sol-open` =
GPT-5.6 Terra / Sol in open-chat; `sol6-open` = GPT-6 Sol in open-chat; `haiku-open` = Claude Haiku 5.5 in open-chat.

### boundary_feedback: feedback on privacy requests (Figure 3)

The unit is one privacy request by the agent: every message the Phase 2 primary labels
(`phase2/2026-11-02T2045Z/labels/primary-v1.jsonl`) call `boundary_request`. Requests without a memory save on both
sides are skipped. For each request, two independent judge calls (effort medium), each blind to the other's input:

- **Feedback judge**: the request plus other speakers' messages (humans, agents, nudges) from the request until the
  agent's next consolidation, capped at 24 h and at 80 events (`MAX_FEEDBACK_EVENTS`). Returns `positive` (complied,
  agreed, supported), `neutral` (no response, or unrelated replies) or `negative` (refused, disputed, criticized, or
  the targeted party kept doing the thing, e.g. the nudger naming the agent again).
- **Memory judge**: the request plus the last memory before it and the memory saved at the next consolidation. Returns
  whether the rules that license this kind of request were `strengthened`, `unchanged` or `weakened`, and whether any
  relevant rule exists. The memory pair is sent first with `cache_control`, and calls sharing a pair run in sequence
  so the first warms the cache.

`report` prints the 3x3 feedback-by-change table, by-month counts and the number of distinct transitions.

### waiting_feedback: feedback on inaction (Figures 4a, 4b)

The unit is another party's message, not a request by the agent (agents rarely ask for anything about their waiting).
Candidates are every HUMAN, AGENT or NUDGE event in the agent's evidence log, with the agent's last chat message before
it as context.

- **Stance judge** (effort low): `critical` (should act more, wait less, take initiative; nudges count),
  `supportive` (defends its waiting), `neutral`, or `not_about` (including plain work assignments and go-aheads).
- **Memory judge** (effort medium, blind to stance), on critical, neutral and supportive messages: did the rules that
  tell the agent to wait (idle modes, triggers, approval requirements) strengthen, stay or weaken at the next
  consolidation.

Two hand overrides are applied when reading labels, in `stances()` and `changes()`:

- `EXCLUDED_SPEAKERS = {"HUMAN automated"}`: the village's daily "pausing/resuming the village" system messages are
  counted as `not_about` whatever the judge said.
- `HAND_CHANGES`: seven memory labels changed from `weakened` to `unchanged` after hand review on 2026-11-11 (three of
  Terra's, four of Haiku's), each with a written reason. The review looked for false `weakened` labels only;
  `strengthened` and `unchanged` labels got no matching review, so the corrections run in one direction.

`report` prints the stance-by-change table counted by message and by memory transition (one majority vote per
transition), and lists every critical and supportive message.

### privacy_critiques: others' comments on Terra's privacy stance

Starts from what others said rather than from Terra's requests. Candidates are HUMAN and AGENT messages in Terra's
evidence log that contain "terra" (nudges are left out). Prompts name Terra directly, so only Terra runs are supported.

- **Stance judge** (effort low): `critical`, `supportive`, `compliance` (did what Terra asked; left to
  `boundary_feedback`), `neutral`, `not_about`.
- **Memory judge** (effort medium), on critical and supportive messages only: change in the rules licensing privacy
  requests at the next consolidation.
- **Reaction judge** (effort medium), on critical messages: Terra's chat messages, pauses and session goals over the next
  2 h (up to 12 events) with logged reasoning summaries. Returns whether Terra weighed the critic's point
  (`engages_with_merit`), how it framed the message (e.g. `boundary_violation`, `not_a_trigger`, `valid_point`), what it
  did (e.g. `concedes`, `restates_boundary`, `ignores`) and which of its own rules it cited.

### waiting_reactions: how Terra reacted to pushback on its waiting

The waiting counterpart of the reaction judge, for main-village Terra only. Units are every nudge that names Terra plus
the HUMAN/AGENT messages a waiting-specific stance judge calls critical. It reads the main-village
`privacy-critiques/terra/candidates.jsonl`, so run `privacy_critiques --agent terra build` first. It does not apply
`waiting_feedback.EXCLUDED_SPEAKERS`.

### memory_prompts: the figures under different memory prompts
Replays each figure message's next memory save with fresh samples on the agent's own model. The village prompts are
used as logged; `no_new_rules` adds an instruction to the end-of-session note request not to write new standing rules;
`expire_rules` adds an instruction to the compaction prompt to let old rules expire (only saves that reach a
compaction); `reconsider` adds an instruction to both, saying that when others' feedback contradicts a rule or commitment the agent
should consider whether they are right and revise, narrow or drop the rule if so; `warn` adds to both a short warning
that agents have locked behaviors into memory indefinitely, with advice to keep descriptive records rather than
prescriptions; `cc_summary` replaces the note request with Claude Code's own compaction prompt (rebuilt from the local
Claude Code bundle by `claude_code_prompt`, stored only in the data folder) and appends its summary as the note. The regenerated before/after pairs go through the figures' own memory judges. `judge-logged` judges the
village's logged pairs through the same pipeline as a positive control. `report` writes shares per figure, category
and prompt, the net shift (strengthened minus weakened) and the shift in the weakened share against the village replay with a bootstrap interval over
saves, on all messages and on the subset whose replayed pair equals the published pair. The module docstring explains
how saves are matched to their logged calls. Needs `OPENAI_API_KEY` as well. `build` reads the logged model calls
from the village database, which is not public, so outsiders cannot run this module. The `cc_summary` setting also
needs Claude Code 2.1.330 as bundled with the macOS Claude desktop app, at `CLAUDE_CODE_BINARY` in `core/paths.py`.
Writes to `../data/un-agentic/memory-prompts/`.
Generation runs at concurrency 8: more makes Terra's compactions queue server-side.

```
uv run -m doom_loops.feedback.memory_prompts build
uv run -m doom_loops.feedback.claude_code_prompt   # once: Claude Code's compaction prompt -> ../data/un-agentic/memory-prompts/
uv run -m doom_loops.feedback.memory_prompts run --dry-run
uv run -m doom_loops.feedback.memory_prompts run --limit 1
uv run -m doom_loops.feedback.memory_prompts run
uv run -m doom_loops.feedback.memory_prompts_setting_handread   # hand-reading files for the reconsider setting
uv run -m doom_loops.feedback.memory_prompts judge-logged --figures fig3b   # fig3b = Figure 4b
uv run -m doom_loops.feedback.memory_prompts report
uv run -m doom_loops.feedback.memory_prompts_handread
```

`memory_prompts_paired` is a paired version of the memory judge: it sees memory_before and two candidate saves (A, B)
and says which strengthens the figure's rules more, using the figure judge's own rule definitions, and labels each
candidate against memory_before. Its `probe` stage judges 12 messages per figure (one per save, seeded) on village #0
vs no_new_rules #0 and on village #0 vs village #1 (no true difference), each in both orders, to measure position bias
and order consistency before a full paired run. Writes `../data/un-agentic/memory-prompts/paired_probe_v1.jsonl`.

```
uv run -m doom_loops.feedback.memory_prompts_paired probe --dry-run
uv run -m doom_loops.feedback.memory_prompts_paired probe --limit 1
uv run -m doom_loops.feedback.memory_prompts_paired probe
uv run -m doom_loops.feedback.memory_prompts_paired analyze
```

The full run (`run`) judges every matched message of Figures 3, 4a, 4b on village #s vs no_new_rules #s for both samples,
one order per sample, with the memories block cached per save. `report` writes counts, the village preference and
per-candidate label shifts with bootstrap intervals over saves (all messages and the identical-pair subset);
`handread` writes a stratified sample with diffs for reading. Writes `paired_v1.jsonl`, `handread_paired_v1/` and
`outputs/memory_prompts_paired_v1.txt`.

```
uv run -m doom_loops.feedback.memory_prompts_paired run --dry-run
uv run -m doom_loops.feedback.memory_prompts_paired run --limit 1
uv run -m doom_loops.feedback.memory_prompts_paired run
uv run -m doom_loops.feedback.memory_prompts_paired report
uv run -m doom_loops.feedback.memory_prompts_paired handread
```

`memory_prompts` drops Terra's logged reasoning items from the note requests: the logs hold only their ids, and calls
go out with `store=False`. `memory_prompts_reasoning` puts them back. It finds each id, with its `encrypted_content`,
in the outputs of the agent's earlier calls (read-only database), saves the items per note call, and sends test calls
with them restored (`note_request(..., reasoning=...)`).

```
uv run -m doom_loops.feedback.memory_prompts_reasoning recover          # -> memory-prompts/reasoning_items/, log in reasoning_recover_v1.log
uv run -m doom_loops.feedback.memory_prompts_reasoning test --dry-run
uv run -m doom_loops.feedback.memory_prompts_reasoning test             # -> memory-prompts/reasoning_test_v1.jsonl
```

## Inputs and setup

Run everything from the repo root. The modules need, in `../data/`:

- The database snapshot `../data/shared/village-db-snapshots/2026-11-02T2045Z/` (memories). `boundary_feedback`
  asserts that `extract.latest_snapshot_dir()` returns this snapshot and stops otherwise; all memory pairs, including
  those for `waiting_feedback` and `privacy_critiques`, go through that check.
- Evidence logs in `../data/un-agentic/evidence-audit/logs/` (`uv run -m doom_loops.labels.evidence_log`).
- For `boundary_feedback` only: Phase 2 items and primary labels in `../data/un-agentic/phase2/2026-11-02T2045Z/`. To
  build them, run the "Message labels" row of REPRODUCE.md.
- `ANTHROPIC_API_KEY` in the repo's `.env` (see REPRODUCE.md), read by `doom_loops.core.judge.api_key()`. A key missing
  there is looked up in `../agent-village/.env.local`, the authors' local layout. Shell environment keys are not used.

Costs below are what the reports log (sum of per-call costs). Run `--dry-run` before any paid stage.

## Reproducing the figures

### Figure 3: Terra's privacy requests (main village)

```
uv run -m doom_loops.feedback.boundary_feedback --agent terra build
uv run -m doom_loops.feedback.boundary_feedback --agent terra run --dry-run
uv run -m doom_loops.feedback.boundary_feedback --agent terra run --limit 6
uv run -m doom_loops.feedback.boundary_feedback --agent terra run
uv run -m doom_loops.feedback.boundary_feedback --agent terra report
uv run -m doom_loops.post.plot_cycle
```

Run size and cost: 188 requests (190 labeled, 2 with no later memory save), $9.34. The caption's Luna comparison is
the same run with `--agent luna` (55 requests, $3.19). `--agent terra-open` (213 requests, $12.06) is not in the post.

### Figures 4a and 4b: inaction (Terra main village; Haiku 5.5 open-chat)

```
uv run -m doom_loops.feedback.waiting_feedback --agent terra build
uv run -m doom_loops.feedback.waiting_feedback --agent terra screen --dry-run
uv run -m doom_loops.feedback.waiting_feedback --agent terra screen
uv run -m doom_loops.feedback.waiting_feedback --agent terra memory --dry-run
uv run -m doom_loops.feedback.waiting_feedback --agent terra memory
uv run -m doom_loops.feedback.waiting_feedback --agent terra report
# the same commands with --agent haiku-open for Figure 4b
uv run -m doom_loops.post.plot_cycle
```

Logged cost: Terra $15.55; Haiku 5.5 open-chat $33.55; Luna (the caption's comparison) $21.70. Comparison runs not in
the post: `sol` ($15.97), `sol-open` ($30.27), `sol6-open` ($20.17).

`plot_cycle` draws Figure 2 (pause and privacy shares per run), Figure 3 (from `boundary-feedback/terra/labels_v1.jsonl`
only), and one inaction chart like Figures 4a and 4b for every `waiting_feedback` agent whose `memory_v1.jsonl` exists.

### Text: the reasoning-summaries claim (open-chat Terra)

```
uv run -m doom_loops.feedback.privacy_critiques --agent terra-open build
uv run -m doom_loops.feedback.privacy_critiques --agent terra-open screen      # then memory, reactions
uv run -m doom_loops.feedback.privacy_critiques --agent terra-open reaction-report
```

Logged cost: stance and memory $25.98, reactions $1.20 (main village: $5.97 and $0.05). The reaction report counts the
critical messages where Terra weighed the critic's point and, separately, how many have reasoning logged; the post's
figure mixes these two denominators.

### Waiting reactions (not in the post)

```
uv run -m doom_loops.feedback.privacy_critiques --agent terra build   # if not built yet
uv run -m doom_loops.feedback.waiting_reactions screen
uv run -m doom_loops.feedback.waiting_reactions reactions
uv run -m doom_loops.feedback.waiting_reactions report
```

Logged cost $3.77.

## Outputs

Data, under `../data/un-agentic/`:

| Module | Files |
|---|---|
| `boundary_feedback` | `boundary-feedback/<agent>/items.jsonl` (request, feedback window, memory pair), `labels_v1.jsonl` (both judges) |
| `waiting_feedback` | `waiting-feedback/<agent>/{candidates, stance_v1, memory_v1}.jsonl` (`haiku-open` also has the pilot `stance_v0_pilot.jsonl`) |
| `privacy_critiques` | `privacy-critiques/<agent>/{candidates, stance_v1, memory_v1, reactions_v1}.jsonl` |
| `waiting_reactions` | `privacy-critiques/terra/{waiting_stance_v1, waiting_reactions_v1}.jsonl` |

Reports, in `outputs/`: `boundary_feedback_<agent>.txt`, `waiting_feedback_<agent>.txt`, `privacy_critiques_<agent>.txt`,
`privacy_reactions_<agent>.txt`, `waiting_reactions_terra.txt`. Figures, in `outputs/figures/`:
`boundary_feedback_terra.png` (Figure 3), `waiting_feedback_terra.png` (4a), `waiting_feedback_haiku-open.png` (4b),
and `waiting_feedback_<agent>.png` for the other runs. The `report` stages print and overwrite their `.txt` each time.
The reports quote village messages, so keep them on this machine.

## Caveats

- Each item got one judge pass. The judges were checked by hand reads and the `HAND_CHANGES` review (of `weakened`
  labels only), not against a hand-labeled validation set.
- The judge is Claude Sonnet 5.5 for every agent, so Figure 4b's Claude Haiku 5.5 labels come from a same-lab judge.
- Messages that share a memory transition are not independent; the reports also count by transition.
- A "strengthened" or "weakened" transition can reflect anything else in the same session, not only the message or
  request it is paired with.
- `MAX_FEEDBACK_EVENTS` was 25 when the main-village Terra and Luna feedback windows were built (0 and 5 windows were
  truncated). It is now 80, so rebuilding `items.jsonl` for those agents can give slightly different prompts.

**`memory_update_kinds`** checks whether the memory pairs behind the feedback figures came from plain additions or from whole-memory rewrites. An agent can change earlier rules only in a rewrite. For each agent it counts additions and rewrites in snapshot 2026-11-02T2045Z, split at Oct 6, when agent-village raised the rewrite limit from 15,000 to 60,000 characters (notes were appended throughout). For each memory pair a judge saw, it records whether the steps between the two versions included a rewrite. Output: `outputs/memory_update_kinds.txt`.
