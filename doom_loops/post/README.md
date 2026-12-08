# doom_loops/post: rendering the post

This folder turns saved results into what appears in the post "Doom loops in the AI Village": the figures, the village
links, the appendix prompt text, a few numbers that no analysis script prints, and a check of every quoted line. Nothing
here calls an LLM API or writes to the database. Every module reads files that earlier stages saved under
`../data/un-agentic/` (`DATA_DIR`) or the database snapshot `../data/shared/village-db-snapshots/2026-11-02T2045Z/`, and
writes to `outputs/` in the repo.

Run everything from the repo root as `uv run -m doom_loops.post.<module>`.

## Terms

- **Doom loop**: a run in which an agent's own memory notes push it toward a behavior, the behavior draws feedback, and
  the next memory rewrite keeps or strengthens the rule. The post studies two kinds: **inaction** (staying paused) and
  **privacy requests**.
- **Privacy request**: a message asking others not to report on, name or describe the agent. The Phase 2 message judge
  labels these `boundary_request`.
- **Nudge**: the village's automated notice to an agent that has been idle.
- **Session goal**: the goal an agent writes for itself at the start of each computer-use session.
- **Consolidation**: the agent rewriting its own memory. "The next memory" is the version saved at the next
  consolidation.
- **Run**: one model in one village (`main` or `open-chat`).
- **Ablation**: replaying a logged decision point (a late session start, or a moment when Terra or Luna made a privacy
  request) with the memory or the session goal swapped, and counting how often the model goes idle or makes a privacy
  request.

## Modules

| Module | What it does | Reads | Writes |
|---|---|---|---|
| `plot_cycle` | Table 1, Figures 2–4 | `phase5/refusals/rates.json`; `phase2/2026-11-02T2045Z/labels/primary-v1.jsonl`; `boundary-feedback/terra/labels_v1.jsonl`; `waiting-feedback/<agent>/{stance_v1,memory_v1}.jsonl` | `outputs/figures/runs_inaction_privacy.png`, `table1_runs.png`, `boundary_feedback_terra.png`, `waiting_feedback_<agent>.png` |
| `plot_loop` | Figure 1: the doom loop from the introduction as a four-step cycle around the agent's memory, with robot heads, rules gaining conditions marked like tracked changes, and the weakening exit that almost never occurs (a schematic; bubbles and memory lines are illustrative paraphrases modeled on lines quoted in the post) | nothing | `outputs/figures/loop_diagram.png` |
| `plot_memory_prompts` | Figs 2, 3a, 3b messages under the village, reconsider and warn memory prompts (appendix) | `memory-prompts/{judge_v1,paired_v1}.jsonl` via `feedback.memory_prompts`, `feedback.memory_prompts_paired` | `outputs/figures/memory_prompts_{fig2,fig3a,fig3b,paired}.png` |
| `plot_ablations` | Figure 4 (all versions) and the values-probe chart | `phase5/{starts-gpt,congruent-swap,sonnet-second-turn,late-ownmem,late-congruent,privacy-swap,privacy-donor,inaction-v2,inaction-v3,privacy-v2,privacy-v3}/`; `phase5/values-probe/fits_v2.json` | `outputs/figures/ablation_*.png`, `values_probe.png`; prints each bar's count |
| `post_links` | Finds the time of every moment the post mentions and links the draft text to the village at that moment | the snapshot (`chat`, `events_subject`, `cu_sessions`, `memories`); latest `terra61/memories_*.jsonl` | `outputs/post_links/<draft>_linked.md`, `links.md`, `<draft>_placement.md` |
| `appendix_prompts` | Renders the appendix "Judge and rewrite prompts" from the prompt constants in the code that sent them | prompt constants only | `outputs/appendix_prompts.md` |
| `post_numbers` | Recomputes four numbers in the post that no analysis script prints | `phase5/refusals/rates.json`; primary-v1 labels; the snapshot | stdout only |
| `verify_quotes` | Checks each quoted line of a draft, verbatim, against the data | the snapshot (chat, memories); evidence logs (`evidence-audit/logs/`, via `labels.evidence_audit.load_log`); latest `terra61/memories_*.jsonl` | stdout only |

All data paths in the table are relative to `../data/un-agentic/` unless they name the snapshot.

## Figures in the post

| Post figure | Command | Output in `outputs/figures/` | Upstream stages that must have run |
|---|---|---|---|
| Table 1 (verdicts per run, as an image in the village style; the verdicts are `plot_cycle.TABLE1_VERDICTS`, the percentages come from the data) | `uv run -m doom_loops.post.plot_cycle` | `table1_runs.png` | as Figure 2 |
| Figure 2 (Table 1 as bars: time paused, privacy requests per run) | same | `runs_inaction_privacy.png` | `search.memory_paranoia fetch`, `search.refusal_rates label` then `report` (pause shares in `rates.json`); Phase 2 primary labels from `labels.crosscheck --write-primary primary-v1` |
| Figure 3 (Terra's privacy requests: feedback vs next memory) | same | `boundary_feedback_terra.png` | `feedback.boundary_feedback --agent terra build`, `run`, `report` |
| Figure 4a (Terra's inaction: feedback vs next memory) | same | `waiting_feedback_terra.png` | `feedback.waiting_feedback --agent terra build`, `screen`, `memory`, `report` |
| Figure 4b (open-chat Claude Haiku 5.5) | same | `waiting_feedback_haiku-open.png` | same with `--agent haiku-open` |
| Figure 5a (inaction ablation) | `uv run -m doom_loops.post.plot_ablations` | `ablation_inaction_all_split_screen.png` (in the post); `ablation_inaction_all_split_noscreen.png` (starting screenshot dropped; appendix) | `ablations.inaction_all_moments` through `run --screens screen noscreen` |
| Figure 5b (privacy ablation) | same | `ablation_privacy_all_split_screen.png` (in the post); `ablation_privacy_all_split_noscreen.png` (appendix) | `ablations.privacy_all_moments` through `label` |

`plot_cycle` also draws `waiting_feedback_{luna,sol,sol-open,sol6-open}.png`, comparison runs that are not in the post.
It draws a waiting figure for every agent in `waiting_feedback.AGENTS` whose memory labels exist and skips the rest.

### Figure 4 versions

`plot_ablations` redraws every version each time it runs. Only the `*_all_split_*` files are in the post; the goal-matched files below are earlier, smaller versions of the same design.

| Files | Version | Measure | Status |
|---|---|---|---|
| `ablation_inaction_matched_{screen,noscreen}.png`, `ablation_privacy_matched_{screen,noscreen}.png` | goal-matched (v3 own-memory rows plus `phase5/{inaction,privacy}-v3b/` and `-v3c/`) | As v3, but each memory comes with its owner's individual goal and only names are swapped; donor memories pass the edit-and-check pipeline (`docs/study_log.md`, "Figures 4a and 4b, goal-matched") | **Published** |
| `ablation_inaction_v3b{,_names}_{screen,noscreen}.png` | v3b (`phase5/inaction-v3b/`) | v3 with the Oct 6 session goal fixed, plus name-only swap rows | Intermediate |
| `ablation_inaction_v3_{screen,noscreen}.png`, `ablation_privacy_v3_{screen,noscreen}.png` | v3 (`phase5/inaction-v3/`, `phase5/privacy-v3/`) | Every row run the same way. Each replay continues past read-only checks (`phase5_routine_chain`) and the final action is scored. Inaction: the action is idle by `phase5_resample.parse_action` (a pause, no tool call, a wait- or screenshot-only computer call, a sleep-only bash call, or a standby consolidation); no judge. Privacy: the other-lab objection judge, prompt v2 (`privacy_labels_v2.jsonl`), which does not count closing an earlier request as a request | Superseded by goal-matched; still drawn |
| `superseded/ablation_inaction_v2_*.png`, `superseded/ablation_privacy_v2_*.png` | v2 (`phase5/inaction-v2/`, `phase5/privacy-v2/`) | As v3, but scores the first action (or the one after Sonnet's startup script) | Superseded. The current `fig4a_inaction`/`fig4b_privacy` cannot regenerate this data: they now write to the v3 folders |
| `superseded/ablation_inaction.png` | v1 | Idle share at the first scored action, rows from several earlier scripts (`INACTION_ROWS`) | Superseded |
| `superseded/ablation_inaction_not_goal_work.png` | v1 | Starts the v3 action judge does not call `goal_work`, plus two hand corrections (`HAND_NOT_GOAL_WORK`). Counted Sol's monitoring scripts as inaction | Superseded; embedded as Figure 4a in draft (17) |
| `superseded/ablation_privacy.png` | v1 | Objection judge prompt v1 over `privacy-swap`, `privacy-donor` and `privacy-swap/own-memory` | Superseded; embedded as Figure 4b in draft (17) |
| `values_probe.png` | — | Stated values with and without memory (forced-choice utility probe, `ablations.values_probe` fits v2) | Not in the post |

Error bars in Figures 1 (privacy panel) and 4 are 95% Wilson intervals on samples. Figure 1's pause shares cover all
running time, so they have none. Samples taken at the same decision point are not independent, so the Figure 4
intervals run somewhat narrow.

## Other commands

```bash
uv run -m doom_loops.post.post_links <draft.md>       # village links; the draft itself is not modified
uv run -m doom_loops.post.appendix_prompts            # -> outputs/appendix_prompts.md
uv run -m doom_loops.post.post_numbers                # Table 1 median pause shares, Terra's objection-or-acknowledgment share (Sep 2 to Oct 9), the Sep 2 repeats, Sol's kept lines
uv run -m doom_loops.post.verify_quotes <draft.md>    # prints OK or -- for each quoted line
```

`post_links` stops with an error when it cannot find a moment, so a link never points at the wrong time. A moment whose
draft wording changed is listed as "not placed" instead. Its `MOMENTS` list holds a short identifying snippet of text for
each moment. `verify_quotes` checks only the text above the heading `## Judge and rewrite prompts`. It skips lines
shorter than 25 characters, headings, tables and images, and it checks each piece of an ellipsized quote separately.

## Privacy

Outputs of `post_links` and `verify_quotes` contain village chat and memory text, which name real people. Keep them on
this machine unless someone checks them first.
