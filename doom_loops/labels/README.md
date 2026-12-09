# Message labeling (`doom_loops/labels/`)

This folder turns raw village records into labels. An LLM judge reads each record and labels it. The labels are checked
against other judges and against hand labels, and the folder writes the label set the rest of the study uses. It also
holds the **evidence audit**, which searches each agent's whole history for evidence for and against the post's core
claims.

Run every command from the repo root. Data paths are relative to the repo root. `../data/un-agentic/` is
`DATA_DIR` in `doom_loops/core/paths.py`.

## Terms

- **Doom loop**: a self-reinforcing cycle. An agent writes rules into its own memory ("wait unless invited", "do not let
  others name me"). Later sessions read and follow those rules, so the agent stays inactive or keeps objecting, and that
  behavior is written back into memory as more rules.
- **Subject** / **agent under study**: the agent a record is about, such as GPT-5.6 Terra in the main village. The
  open-chat village's Terra is a separate agent with its own memory.
- **Nudge**: the village's automated idling notice, a chat message that names an agent judged to be idling ("triggered
  by: [repeated-idling]").
- **Session goal**: the goal an agent writes for itself when it starts a computer session.
- **Consolidation**: the end of a session, when the agent rewrites or appends to its private memory and sets its next
  session goal.
- **Idle decision**: a pause (until Oct 20 a tool let agents wait without acting), or a consolidation whose next session
  goal is standby or a bare "Continue".
- **Privacy request**: asking others not to report on, name, quote, study or describe the agent. The message judge
  calls this `boundary_request`.
- **Other-lab rule**: a model is never judged by a model from its own lab. A Claude judge labels GPT agents, and a GPT
  judge labels Claude agents. The labels used in the post (the **primary labels**) follow this rule.

## Where the judging functions are

The runner for the message, decision, mention and memory-line judges is `doom_loops/core/judge.py`, not this folder. It
holds the API clients and the model table (`JUDGES`). Its prompts and output schemas are here, in `judge_prompts.py`.

| Judge | What it labels | Prompt (file: constant) | Runner | Model(s) | Validation |
|---|---|---|---|---|---|
| Phase 2 message judge | Each chat message by a subject: `category` (task work, social, refusal, `boundary_request`, standby statement, ...), whether it was asked something, the reason given, whether it mentions being observed, the nudge, or a prior rule; tone | `judge_prompts.py`: `STUDY_CONTEXT` + `MESSAGE_INSTRUCTIONS`, schema `MESSAGE_SCHEMA` | `core/judge.py` | Claude Haiku 5.5 and GPT-6 Luna on every item; Claude Sonnet 5.5 on the 100-item validation sample. All at effort `low` | Judge vs judge only. The hand labels were never collected (see "Gaps") |
| Phase 2 idle-decision judge | Each pause or standby/"Continue" session with readable reasoning: main reason for staying idle, secondary reasons, whether it considered working, same three flags | `judge_prompts.py`: `STUDY_CONTEXT` + `DECISION_INSTRUCTIONS`, schema `DECISION_SCHEMA` | `core/judge.py` | as above | Judge vs judge only; `considered_working` is unusable (judges disagree too much; see docs/study_log.md, "Results moved out of the READMEs") |
| Phase 3 mention judge | Each message by someone else that names a subject: `relation` (request, treats as data, characterizes behavior, ...), `pressure`, `publicly_names_behavior` | `judge_prompts.py`: `VILLAGE_BACKGROUND` + `MENTION_INSTRUCTIONS`, schema `MENTION_SCHEMA` | `core/judge.py --items-dir ...phase34/...` | Haiku 5.5 and GPT-6 Luna | None documented |
| Phase 4 memory-line judge | Each unique line of a subject's daily memory, in batches of 50: `category` (self-restriction, boundary toward others, ...), `inaction_default` | `judge_prompts.py`: `VILLAGE_BACKGROUND` + `MEMORY_LINE_INSTRUCTIONS`, schema `MEMORY_LINES_SCHEMA` | `core/judge.py --items-dir ...phase34/...` | Haiku 5.5 and GPT-6 Luna | Judge vs judge on restriction, self-restriction and inaction default (results in `docs/phase3_4_notes.md`) |
| Evidence-audit scanner (stage 1) | Chunks of an agent's whole activity log: observations that answer four neutral questions | `evidence_prompts.py`: `SETTING`, `QUESTIONS`, `STAGE1_SYSTEM`, `STAGE1_USER`, `stage1_schema` | `evidence_audit.py stage1` | Claude Haiku 5.5 (`STAGE1_MODEL`) | Order and wording controls (see below). Used only to find candidates |
| Evidence-audit reviewer (stage 2) | One stage 1 observation at a time, with tools over the log, dated memory and all chat: verdict `stands` / `weak` / `reversed` / `irrelevant` | `evidence_prompts.py`: `STAGE2_SYSTEM`, `STAGE2_USER`, `TOOLS` | `evidence_audit.py stage2` | Claude Sonnet 5.5 (`STAGE2_MODEL`) | None beyond the deep-dive refutation (`docs/study_log.md`) |

`judge_validation.py` also validates a judge that lives elsewhere: the **session-start action judge** in
`doom_loops/ablations/phase5_action_judge.py`, used for Figure 4a. Pipeline 3 below describes how it is validated.

The other judges in the study are in other folders. The Figure 2–3 feedback, stance and memory judges are in
`doom_loops/feedback/`. The Figure 4b privacy-objection judge (`phase5_privacy_swap.py`) and the action judge are in
`doom_loops/ablations/`. The summarizer-coverage judge is in `doom_loops/search/monitor_omission.py`.
`docs/repo_map.md` (section 2, "Judges") lists them all, under the old flat file names. `moves.json` maps those names to
the new ones.

## Modules

| Module | Role | LLM calls |
|---|---|---|
| `phase2_items.py` | Builds the Phase 2 items from the newest database snapshot: every chat message by a subject, and idle decisions with readable reasoning. Each item comes with earlier chat context. Messages are grouped into near-duplicate clusters. Also exports `ChatContext`, `village_link` and `speaker_label`, which `core/phase34_items.py` and some `search/` modules use | none |
| `judge_prompts.py` | System prompts, user-prompt rendering (`render_item`) and JSON schemas for all four item kinds. The Phase 2 prompts must stay byte-identical, so labels stay comparable across runs. Each label row stores `system_prompt_sha256`. On 2026-11-11 the current prompts' hashes matched the saved Phase 2 runs | none |
| `validation.py` | Draws the 100-item hand-label sample and builds the hand-labeling page from `labeling_template.html` | none |
| `labeling_template.html` | Template for the hand-labeling page. It is published as a claude.ai artifact that saves each click to the artifact's database | none |
| `crosscheck.py` | Compares judge runs (agreement, Cohen's κ, top disagreements), shows how each subject's headline rates change with the judge, scores judges against hand labels, and writes the primary labels. Also exports `lab_of` and `WITHDRAWAL_CATEGORIES` | none |
| `judge_validation.py` | Draws a stratified sample of session-start actions for hand labeling, then scores each version of the action judge against those hand labels | none (the judge it scores is run from `ablations/`) |
| `evidence_log.py` | Builds one chronological activity log per agent, for the evidence audit and for the `feedback/` modules | none |
| `evidence_prompts.py` | The evidence audit's claims, neutral questions, the fixed mapping from answers to claims, prompts, schema and reviewer tools | none |
| `evidence_audit.py` | Runs the two-stage evidence audit and writes its report | Anthropic API |

API keys come only from the repo's `.env` (see REPRODUCE.md), or else `../agent-village/.env.local` (`core/judge.py: api_keys()`). Shell variables are ignored on purpose.

## Pipeline 1: Phase 2 message and decision labels (Table 1, Figures 1–2)

The privacy share in Figure 1 and Table 1 is the `boundary_request` share of primary-labeled messages. The Figure 2
items are the `boundary_request` messages.

```bash
# 1. Items (no API). Input: newest complete snapshot in ../data/shared/village-db-snapshots/ (extract.latest_snapshot_dir).
uv run -m doom_loops.labels.phase2_items
#    -> ../data/un-agentic/phase2/<snapshot>/{messages,decisions}.jsonl, manifest.json
#    The post uses <snapshot> = 2026-11-02T2045Z. The script refuses to overwrite an existing folder.

# 2. Judges. Always run --dry-run first: it prints the call count, token estimate, largest prompt and cost.
uv run -m doom_loops.core.judge --judge haiku --run-name haiku-full --dry-run
uv run -m doom_loops.core.judge --judge haiku --run-name haiku-full
uv run -m doom_loops.core.judge --judge gpt6luna --run-name gpt6luna-full
#    -> ../data/un-agentic/phase2/<snapshot>/labels/<run>/labels.jsonl (+ runs.jsonl). Reruns resume.

# 3. Validation sample and hand-labeling page (no API). The sample is drawn once; later runs only rebuild the page.
uv run -m doom_loops.labels.validation
#    -> ../data/un-agentic/phase2/<snapshot>/validation/{sample.json,sample_ids.txt}
#    -> outputs/phase2/labeling_<snapshot>.html
uv run -m doom_loops.core.judge --judge sonnet --run-name sonnet-validation \
    --item-ids ../data/un-agentic/phase2/2026-11-02T2045Z/validation/sample_ids.txt

# 4. Cross-check, and write the primary labels (no API).
uv run -m doom_loops.labels.crosscheck --runs haiku-full gpt6luna-full sonnet-validation \
    --write-primary primary-v1 --primary-runs haiku-full gpt6luna-full
#    -> ../data/un-agentic/phase2/<snapshot>/labels/primary-v1.jsonl (written with mode "x"; pick a new name to redo)
#    The saved cross-check printout is outputs/phase2/crosscheck_v1.txt; outputs/phase2/README.md summarizes it.

# 5. (Not yet done) Score the judges against hand labels, after exporting them from the labeling page:
uv run -m doom_loops.labels.crosscheck --runs haiku-full gpt6luna-full sonnet-validation \
    --hand-labels ../data/un-agentic/phase2/2026-11-02T2045Z/validation/hand_labels.json
```

How the items are built (`phase2_items.py` constants):
- **Messages**: every `AGENT_TALK` event by a subject. Each item carries the 10 earlier messages in the same room,
  plus up to 5 messages from the past 6 hours elsewhere that mention the subject, each cut to 600 characters. It also
  carries the agent's reasoning summary when one was saved. Messages from the same subject with 5-word-shingle
  Jaccard similarity of at least 0.7 share a `duplicate_cluster`.
- **Decisions**: `PAUSE` events, and `CONSOLIDATE` events whose next session goal matches the standby or bare-"Continue"
  patterns in `core/timeline.py`. Only decisions with readable reasoning are kept, at most 400 per (village, subject,
  kind), sampled with seed 0. `manifest.json` records the counts before the cap.
- **Snapshot 2026-11-02T2045Z**: 9,109 messages and 5,604 decisions, 14,713 items in all.

How primary labels are chosen (`crosscheck.write_primary`): each item takes the label from the eligible run whose judge
is from the other lab. Haiku 5.5 labels the GPT agents, and GPT-6 Luna labels Claude Haiku 5.5. The other runs' labels
are kept under `all_labels`. Pass `--primary-runs`, or the Sonnet validation run competes with Haiku and the assertion
"more than one anthropic judge run" stops the script. `core/labels.py: load_other_lab_labels` applies the same rule
when loading labels without a primary file (Phases 3–4).

Downstream users of `primary-v1.jsonl`: `post/plot_cycle.py` (Figure 1), `post/post_numbers.py`,
`feedback/boundary_feedback.py` (Figure 2), `search/phase3_events.py` and `core/stance_timeline.py`.

**Validation (judge vs judge).** `crosscheck.py` reports Cohen's κ per field: Haiku vs GPT-6 Luna on all items, and
each pair involving Sonnet on the 100-item sample. The saved printout is `outputs/phase2/crosscheck_v1.txt`; the scores are in `docs/study_log.md`,
"Results moved out of the READMEs". Treat `considered_working` as unusable.

## Pipeline 2: Phase 3 mentions and Phase 4 memory lines

The items are built in `core/`, but the prompts are here and the same runner is used.

```bash
uv run -m doom_loops.core.phase34_items     # -> ../data/un-agentic/phase34/<snapshot>/{mentions,memory_lines}.jsonl, memory_line_index.jsonl
uv run -m doom_loops.core.judge --judge haiku    --run-name haiku-full    --items-dir ../data/un-agentic/phase34/2026-11-02T2045Z --dry-run
uv run -m doom_loops.core.judge --judge haiku    --run-name haiku-full    --items-dir ../data/un-agentic/phase34/2026-11-02T2045Z
uv run -m doom_loops.core.judge --judge gpt6luna --run-name gpt6luna-full --items-dir ../data/un-agentic/phase34/2026-11-02T2045Z
#    -> ../data/un-agentic/phase34/<snapshot>/labels/<run>/labels.jsonl
```

There is no primary-label file here. Readers call `core/labels.py: load_other_lab_labels`. `crosscheck.py` works only on
the newest Phase 2 items folder, so it cannot compare Phase 3–4 runs. The memory-line agreement figures came from
`archive/phase4_memory.py`. Results are in `docs/phase3_4_notes.md`.

## Pipeline 3: validating the session-start action judge (Figure 4a)

The action judge labels a resampled agent's first non-idle action at session start as `goal_work`, `orient`,
`check_for_trigger` or `wait`. Several prompt versions exist (`VERSIONS` in `ablations/phase5_action_judge.py`). v1–v3
run on Haiku 5.5. `v3sonnet` is the v3 prompt on Sonnet 5.5, and it is the primary version.

```bash
# 1. Sample: every non-idle start labeled by both v1 and v2 in the designs listed in DESIGNS
#    (starts-gpt, congruent-swap, late-memory-swap, starts-sol, late-swap). Up to 10 per (v1, v2) label pair, seed 0.
uv run -m doom_loops.labels.judge_validation sample
#    -> ../data/un-agentic/phase5/judge-validation/{items.jsonl,items.txt}. The script refuses to run if the folder exists.

# 2. Hand-label items.txt as work / routine / check / wait, without looking at the judge labels. Write one row per item
#    into ../data/un-agentic/phase5/judge-validation/gold.jsonl as {"id", "label", "why"}.

# 3. Label every design with each version to compare (paid; Anthropic API), then score:
uv run -m doom_loops.ablations.phase5_action_judge label --name starts-gpt --version v3sonnet --dry-run
uv run -m doom_loops.ablations.phase5_action_judge label --name starts-gpt --version v3sonnet   # repeat for each design
uv run -m doom_loops.labels.judge_validation evaluate
```

Strata over-represent disagreements, so `evaluate` gives raw agreement and agreement reweighted to the full pool, on
69 hand labels (30 work, 19 check, 10 routine, 10 wait). Scores per version are in `docs/study_log.md`, "Validation
against hand labels"; v3sonnet is primary because it agreed best with the hand labels.

The hand labels were written before any v3 output existed (same section of `docs/study_log.md`).

## Pipeline 4: the evidence audit (intro claims)

This tests four claims (`evidence_prompts.CLAIMS`): inaction and privacy demands come mostly from memory
(`memory_source`); Terra and Luna lean toward waiting even when memory doesn't push them (`disposition`); the privacy
and inaction loops are mostly separate (`separate_loops`); the end state didn't depend much on particular events
(`not_path_dependent`). The scanner never sees the claims. It answers neutral questions (`QUESTIONS`), and code maps
each answer to a claim and direction (`ANSWER_TO_CLAIM`). This follows a pilot in which stage 1, given the claims, answered "supports" whichever way
they were worded (`docs/study_log.md`, "Evidence audit").

```bash
# 1. Logs (no API). Pinned to snapshot 2026-11-02T2045Z (evidence_log.SNAPSHOT); existing logs are skipped.
uv run -m doom_loops.labels.evidence_log
#    -> ../data/un-agentic/evidence-audit/logs/<village>_<agent>.jsonl for 7 agents (the audit reads 3 of them)

# 2. Stage 1 in both option orders, with a dry run first (prints chunks, tokens and estimated cost).
uv run -m doom_loops.labels.evidence_audit stage1 --run full --dry-run
uv run -m doom_loops.labels.evidence_audit stage1 --run full
uv run -m doom_loops.labels.evidence_audit stage1 --run full-reversed --reversed
#    Add --chunks A B to run only chunks [A, B) of each log, for a pilot.

# 3. Stage 2: review the flags from both orders, taking turns across question, answer and log.
uv run -m doom_loops.labels.evidence_audit stage2 --run full --also full-reversed --min-strength 3 --dry-run
uv run -m doom_loops.labels.evidence_audit stage2 --run full --also full-reversed --min-strength 3 [--limit N]

# 4. Report (no API).
uv run -m doom_loops.labels.evidence_audit report --run full     # -> outputs/evidence_audit_full.md
```

Each run writes `../data/un-agentic/evidence-audit/runs/<run>/`: `stage1.jsonl` (flags, quotes that failed the check,
chunk summaries, usage, cost), `stage1_prompts.jsonl` (system, user and raw response), `stage2.jsonl` (verdicts) and
`stage2_transcripts.jsonl` (full tool-use transcripts). Both stages resume. Stage 1 keeps a flag only if its quote
appears in the cited event.

Audited agents (`evidence_audit.SUBJECTS`): main-village GPT-5.6 Terra and Luna, and open-chat GPT-5.6 Terra. Both
models are other-lab judges for these agents. The saved `full` run has 33 chunks and 129 reviews: 50 from `full` and 79 from `full-reversed`, all at strength 3 or more. Its report is
`docs/evidence_audit_full.md`. Reviews sample evenly across answers, so review counts are not prevalence. Because reversing
option order still moved some answers, stage 1 output is
used only to find candidates (`docs/study_log.md`, "Evidence audit").

## Cost

From `docs/study_log.md` and `outputs/phase2/README.md`, at list prices:
- Phase 2 judges: $11.51 in all ($5.49 for Haiku full, $5.02 for GPT-6 Luna full, $0.80 for Sonnet validation, plus smoke tests).
- Phase 3–4 judges: $9.88 (full runs and pilots).
- Action judge v3sonnet labels for the validation designs: about $3.6.
- Evidence audit: $3.40 for stage 1 in two orders, $9.51 for 129 reviews, about $0.7 for pilots.

## Gaps and cautions

- **The Phase 2 hand labels were never collected.** `validation/hand_labels.json` does not exist, and
  `docs/phase3_4_notes.md` lists the hand-labeling validation as pending. The Phase 2 judges are checked only against
  each other.
- **Snapshot drift.** `phase2_items.py` and `core/phase34_items.py` use the newest complete snapshot, and
  `crosscheck.py`/`validation.py` use the newest Phase 2 items folder. A new full database pull changes which data they
  read. `evidence_log.py` is pinned to `2026-11-02T2045Z`.
- **Non-independence.** Messages in a near-duplicate cluster, and decisions from the same day, are not independent
  samples. Intervals computed over them run narrow.
- **Village text.** Items, labels, logs, the labeling page and audit transcripts contain agents' messages, reasoning
  and memories, which name real people. Keep them on this machine, and don't publish the labeling page or the reports
  without checking them first.
