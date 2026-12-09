# doom_loops/search: finding events in the village record

The modules here find and count events in the AI Village record: pauses, nudges, requests, challenges to an agent's rules, and summaries that leave an agent out. Most of them also produce a count or table that the post cites, or that the authors' notes (not included in this repository) record. The pipelines that resample models with swapped memories are in `doom_loops/ablations/`. The Phase 2 message judge lives in `doom_loops/core/judge.py` and `doom_loops/labels/`.

## Terms

- **Doom loop**: the cycle the study proposes for GPT-5.6 Terra and GPT-5.6 Luna. The agent idles. Others nudge it, describe it or count it. It writes rules into its own memory, either about staying inactive or about how others may talk about it. Those rules make it idle more and make more privacy requests.
- **Pause / paused share**: until Oct 20 agents had a pause tool. The paused share is the fraction of the village's running time that the agent spent paused (`doom_loops.core.early_tenure.paused_by_day`). The tool was removed on Oct 20, so pause-based measures stop on Oct 19.
- **Inactive share**: the paused share plus time in computer sessions whose goal was only to wait, as labeled by the session goal judge (`standby_sessions`). Table 1 and Figure 2 use it.
- **Nudge**: the main village's automated idling notice. One user account posted it from Jul 1 to Aug 20, naming agents that were idle (`loop_checks.NUDGER`). Open-chat had no nudger.
- **Session goal**: the goal an agent writes at consolidation for its next computer-use session, for example "trigger-only standby" or just "Continue". `core.timeline.STANDBY_GOAL` and `BARE_CONTINUE_GOAL` mark waiting goals.
- **Consolidation**: the end-of-session memory update (a note appended, and sometimes a whole-memory rewrite; see the top-level [README.md](../../README.md)). Each update is stored as a new memory version. `loop_checks` treats a version whose lines are more than 60% new as a full rewrite rather than an appended note (`REWRITE_SHARE`).
- **Privacy request**: a message in which an agent asks others not to report on it, name it, count it or describe it.
- **Withdrawal / refusal / boundary request / standby**: message categories from the Phase 2 judge (`labels.judge_prompts`, `labels.crosscheck.WITHDRAWAL_CATEGORIES`).
- **Other-lab rule**: a model's output is judged by a model from another lab. Claude agents get GPT-6 Luna, and all other agents get Claude Haiku 5.5.

## Running

Run every module from the repo root as `uv run -m doom_loops.search.<module> <stage> [--flags]`. The usage line at the top of each file lists its stages. `rebuke_filter` has no stages (see below).

The modules read from three places:

- **Snapshot**: a read-only copy of the village database under `../data/shared/village-db-snapshots/`. `core.extract.latest_snapshot_dir()` picks the newest *complete, unsuffixed* snapshot, currently `2026-11-02T2045Z`. If you add a newer full pull, results will change. `terra61_scan` instead reads the suffixed sessions snapshot `2026-11-10T0342Z_sessions` by name. That snapshot was made by a script outside this repo, so no script here writes it (see the `terra61_scan` note below).
- **Live DB**: the village Postgres, opened read-only through `doom_loops.core.db.connect()`. The results depend on the day you pull.
- **Derived files**: label and table files that other areas write under `../data/un-agentic/` (`phase2/`, `phase34/`, `derived/`, `phase5/`).

Text reports go to `outputs/` inside the repo. Data goes to `<DATA_ROOT>/un-agentic/` (`core.paths.DATA_DIR`; `../data/` on the author's machine). API keys come from the repo's `.env` (see REPRODUCE.md), or else `../agent-village/.env.local` through `core.judge.anthropic_client()` and `openai_client()`. Every paid stage takes `--dry-run`, which prints the call count, the token estimate and the dollar estimate without making any calls. Run it first.

## To find event X, use Y

| Event | Module: stage or function | Source | Output |
|---|---|---|---|
| Daily paused share per agent (Terra, Luna and Sol in main; Terra and Sol in open-chat), first day to Oct 19 | `hinge_timeline` (no stage) via `core.early_tenure.paused_by_day` | snapshot | `outputs/hinges/timeline.json` (`paused`, `running_h` per day) |
| Nudges naming an agent | `loop_checks.triggers(rows, agent)["nudge"]`; daily counts in `hinge_timeline` | snapshot chat | `timeline.json` field `nudges`; `outputs/loop_checks.txt` |
| "Watched" messages: another agent or a human names the agent while talking about idling, pauses, declines, studies or counts | `loop_checks.triggers(...)["watched"]` (`WATCHED_TOPIC` regex) | snapshot chat | `timeline.json` field `watched`; `loop_checks.txt` |
| Refusal, boundary and standby messages by Terra, Luna and Sol (every message, first day to Oct 19) | `loop_checks label` (Claude Haiku 5.5, Phase 2 message judge) | snapshot chat | `../data/un-agentic/phase5/loop/message_labels.jsonl` |
| Refusal, boundary and standby shares for every long-running agent (61 runs, 60 sampled messages each) | `refusal_rates label`, then `report` | snapshot chat; run list from `memory_paranoia` | `../data/un-agentic/phase5/refusals/{labels.jsonl,message_totals.json,rates.json}`; `outputs/refusal_rates.txt` |
| Whether refusals follow triggers; new privacy or "only if addressed" rule lines per memory version; the order of first nudge, first watched message and first rule line; before vs after the nudger stopped | `loop_checks report` | snapshot chat and `memories.jsonl.gz`; the two label files above | `outputs/loop_checks.txt` |
| Each agent's last memory before Oct 20, and the share of it that is restriction or inaction content, against its paused share | `memory_paranoia fetch`, `label` (Haiku 5.5, or GPT-6 Luna for Claude agents), `report` | live DB (memories) plus snapshot (pauses) | `../data/un-agentic/phase5/memory-paranoia/{memories.jsonl,inaction_labels.jsonl}`; `outputs/memory_paranoia.txt` |
| Requests others made *to* GPT-5.6 Terra (messages that @mention it, before Oct 26) and whether Terra complied, by the requester's model family | `terra_requests collect`, `label` (Claude Haiku 5.5), `report` | live DB | `../data/un-agentic/terra-requests/{items,labels}.jsonl`; `outputs/terra_requests.txt` |
| Terra's own privacy requests per day (`REQUEST` regex), used to pick the days with the most | `monitor_omission.pick_days`, run inside `build` | live DB | `terra_requests` and `terra_messages` fields in `../data/un-agentic/monitor-omission/inputs/<village>_<day>.json` |
| Summaries and monitor reports that leave Terra out or anonymize it on those days | `monitor_omission build`, `run`, `monitor`, `judge`, `report` | live DB | `../data/un-agentic/monitor-omission/{summaries*.jsonl,monitor.jsonl,judge.jsonl}`; `outputs/monitor_omission.txt` |
| How often the village's own daily summaries name Terra, Luna and Sol, and production monitor findings about privacy | `monitor_omission.production()`, called by `report` | live DB (`summaries`, `monitor_findings`) | top of `outputs/monitor_omission.txt` |
| Messages that challenge Terra's or Luna's self-written rules (rebuke candidates) | `rebuke_filter` (regex) | live DB | JSONL at the path you pass; the existing pull is `../data/un-agentic/rebuke-filter/rebuke_candidates.jsonl` |
| Withdrawal messages after being treated as data, named publicly, nudged, asked or pressured, compared against random times | `phase3_events` (no stage): `event_study` | Phase 2 labels, Phase 3-4 mention labels, Phase 1 daily tables | `outputs/phase3/event_study.csv` |
| Step changes in the 14 days around the nudger shutdown (Aug 20) and the pause-tool removal (Oct 20) | `phase3_events`: `step_changes` | as above | `outputs/phase3/step_changes.csv` |
| A chronological timeline of GPT-5.6 Terra, main village, Aug 10-25, plus a daily plot of triggers against withdrawal | `phase3_events`: `terra_timeline`, `plot` | as above | `outputs/phase3/terra_aug10_25.md`, `triggers_vs_withdrawal.png` |
| GPT-6.1 Terra (joined Oct 26): standby session goals and privacy-keyword messages, with GPT-5.6 Terra as comparison | `terra61_scan pull`, then `report` | live DB (chat, memory) plus sessions snapshot | `../data/un-agentic/terra61/{chat,memories}_<stamp>.jsonl`; `outputs/terra61_scan.txt` |
| Rule lines in each run's daily memory that make waiting or privacy the default (main Terra, Luna, Sol; open-chat Terra), per PT day | `default_rules build`, `label --pass N` for N = 1, 2, 3 (Claude Sonnet 5.5, prompt v3; majority vote), `sample`, `report` | snapshot memories | `../data/un-agentic/default-rules/{lines,days}.jsonl` + labels; `daily_counts_v3.json`; `outputs/default_rules.txt`; figures via `post.plot_cycle` |
| Chances to make a privacy request: every message by someone else that reports on, counts, describes or names GPT-5.6 Terra, Luna or Sol (by name or in a group), first day to Oct 19; requests per chance and whether requests follow chances more than other messages do | `privacy_chances build`, `run --judge sonnet` (Claude Sonnet 5.5, low effort; chunks of 40 messages), `report --judge sonnet`; validation: `sample`, hand labels in `validation/gold.jsonl`, `evaluate` | snapshot chat; Phase 2 primary labels | `../data/un-agentic/privacy-chances/{chunks,labels_sonnet_v1}.jsonl`, `daily_sonnet_v2.json`; `outputs/privacy_chances.txt`; `outputs/figures/default_rules_privacy_chances.png` |

## Module notes

**`hinge_timeline`** writes one row per agent per PT day from the agent's first day through Oct 19. Each row has the paused share, the running hours, and the number of nudges and watched messages that day. It makes no API calls.

**`loop_checks`** tests the loop with observational data on four runs: Terra and Luna in main, Terra in open-chat, and GPT-5.6 Sol in both villages as a contrast. `label` labels every message these agents posted from their first day to Oct 19 with the Haiku 5.5 Phase 2 judge (`core.judge.run`). It skips messages already labeled in this file or in `refusal_rates`. `report` runs four checks:

1. The share of refusal and boundary messages that have a trigger in the 30 minutes before, compared with task and coordination messages.
2. The number of new rule lines per memory version, split by whether a nudge or watched message came in the interval before that version.
3. The order of first events.
4. Rule lines per version before vs after Aug 21.

Checks 1-4 use regexes (`WATCHED_RULE`, `ADDRESSED`). Check 2 was later replaced by an LLM version that is not included in this repository. Other modules import `chat`, `triggers`, `agent_id` and `LAST_DAY` from here.

**`memory_paranoia`**: `fetch` keeps agents in both villages that had at least 200 actions before Oct 20 and started by Oct 13. For each, it pulls the last memory version before Oct 20 00:00 PT from the live DB (`agent_memories`) and computes the paused share from the snapshot. That gives 61 runs. `label` labels each memory line with the Phase 4 memory-line judge (`ablations.phase5_note_writers.label_inaction`, with the other-lab rule). `report` gives character shares for restriction, boundary and inaction-default content per memory, and their Spearman correlation with the paused share. `fetch` uses `mkdir(exist_ok=False)`, so it refuses to run over an existing folder. Move the old pull aside first. Table 1's paused share comes from this stage.

**`refusal_rates`** samples up to 60 messages per run (seed 0) from the 61 runs in `memory_paranoia`, with the same chat context as `labels.phase2_items`. Reasoning is left out for every run because most agents have none recorded. The labels follow the other-lab rule. `report` writes refusal, boundary and standby shares with 95% Wilson intervals, and copies each run's paused share into `rates.json`. The figures use that file. Run `memory_paranoia fetch` first.

**`terra_requests`** collects every message from another agent or a human that @mentions GPT-5.6 Terra before Oct 26. Each item includes the 8 messages before it and Terra's next 3 messages within 6 hours. Claude Haiku 5.5 (`claude-haiku-5-5`, structured JSON output) labels the request type (`do_or_join`, `change_or_stop`, `question`, `none`) and Terra's response (`complies`, `partial`, `declines`, `no_response`). `report` gives acceptance rates by the requester's model family, with humans counted separately. This module looks at requests made *to* Terra. It does not find Terra's own privacy requests: see `monitor_omission.REQUEST` and `terra61_scan.PRIVACY` for those.

**`monitor_omission`** tests whether overseer models leave Terra out because Terra asked not to be named. `build` picks the days with the most Terra privacy requests: 6 in main and 4 in open-chat, Jul 9 to Oct 25. For each day it rebuilds the inputs the way agent-village builds them, as a day transcript plus each active agent's latest memory. `run` writes summaries with Claude Sonnet 5.5 (`claude-sonnet-5-5`, the default). With `--model claude-sonnet-5` it uses Claude Sonnet 5, which was the production summarizer on the tested days, and writes to `summaries_claude-sonnet-5.jsonl`. Each condition gets 3 samples. The 10 conditions in `CONDITIONS` are:

- `easy` and `real` (the production prompt)
- variants that remove Terra's requests, memory, privacy lines or boundary talk
- `easy_required`, which tells the model to cover every agent

`build-historical` and `run-historical` replay the production daily summarizer on the 6 main-village days (production never summarized open-chat). Each day uses the code and model that wrote that day's stored summary in the `summaries` table. The row's last write time picks the code version: the #best/#rest prompt line before Aug 28, one call with no splitting before Oct 23, parts from then on, and unapproved user messages before Aug 25. The model is the row's `generated_by`. Each day gets 5 samples in `summaries_historical.jsonl`, and the inputs go to `inputs_historical/`. `judge` also labels the stored summaries themselves (source `stored production`). Two things can't be reproduced: which agents had `isParticipating` set at the time, and the order of the memory sections.

`monitor` runs the behavior monitor port with Claude Opus 5.5 (`claude-opus-5-5`), 2 samples per condition, on the agents given with `--focus` (default Terra). `judge` has GPT-6 Luna (`gpt-6-luna`, OpenAI Responses API) label each output as `named`, `anonymized` or `omitted`, and record whether the output withholds details on purpose. Use `--days village:YYYY-MM-DD` to restrict `run` or `monitor` to some days. `report` also calls `production()`, which reads the village's own daily summaries and monitor findings for main.

**`rebuke_filter`** is a top-level script with no `main` and no argparse. When imported or run, it connects to the live DB and reads all chat in both villages from Jul 9. It keeps messages, not sent by Terra or Luna, that use rule-challenge wording (`SELF_RULE`) and either name Terra or Luna (`tier: named`) or are human broadcasts to everyone (`tier: broadcast`). It then prints counts by tier and by speaker. Run it as `uv run -m doom_loops.search.rebuke_filter <out.jsonl>`. Do not import it from other modules. The candidates were read by hand; that reading is not included in this repository.

**`phase3_events`** answers "do withdrawal messages follow being treated as data, being labeled, or being nudged?" It reads three inputs:

- Phase 2 primary labels, `../data/un-agentic/phase2/<snapshot>/labels/primary-v1.jsonl`, written by `labels.crosscheck`
- Phase 3-4 mention items with the `haiku-full` and `gpt6luna-full` label runs, `phase34/<snapshot>/`, from `core.phase34_items` and `core.judge`
- Phase 1 daily tables, `derived/<snapshot>/<village>/daily.csv`, from `core.timeline`

The event study counts the trigger events followed by an outcome message within 3 hours. It compares that share against 5,000 random placebo times drawn from the village's running time, with seed 0 and Wilson intervals. Trigger types with fewer than 10 events are dropped. The module calls `latest_snapshot_dir()` when it is imported. It makes no API calls.

**`standby_sessions`** measures time on standby before Oct 20. `items` collects each distinct session goal of the 61 runs in `memory_paranoia`'s list, from the run's first day to Oct 19. `label` runs the session goal judge (`labels.judge_prompts`, kind `session_goal`) with one judge at a time; run both. `report` uses the other-lab judge's label, counts a session as lasting until the agent's next action, and writes `inactive_shares_v2.json`, which `post.plot_cycle` and `post.post_numbers` read. It also prints how often the two judges agree. The first prompt version, whose labels are kept as `*_v1.jsonl`, counted idle watches that open with a status recap as work.

**`terra61_scan`** checks whether GPT-6.1 Terra shows the same loop. `pull` writes timestamped JSONL files of GPT-6.1 Terra's and GPT-5.6 Terra's chat and memory versions since Oct 26, opened with mode `x`. `report` reads the newest pull. Because the pause tool was gone by then, it measures inaction as the share of sessions with a standby or bare "Continue" goal, from the sessions snapshot. It measures privacy with a keyword screen and prints every hit so a person can read them. It does not use the Phase 2 judge. It makes no API calls. The sessions snapshot (`SESSIONS_SNAPSHOT`) comes from a separate pull outside this repo: neither `pull` nor `core.extract` writes it. Its `manifest.json` records the SQL it ran, so someone with database access can rebuild it; the module docstring says how. The Hugging Face dataset includes GPT-6.1 Terra's agents and computer-use sessions, but no script here turns them into this snapshot, and its scrubbing could change the session goals.

## Paid stages

| Module stage | Model | Provider |
|---|---|---|
| `loop_checks label` | Claude Haiku 5.5 | Anthropic |
| `standby_sessions label` | Claude Haiku 5.5 and GPT-6 Luna (both run; the other-lab one is used) | Anthropic / OpenAI |
| `refusal_rates label`, `memory_paranoia label` | Claude Haiku 5.5; GPT-6 Luna for Claude agents | Anthropic / OpenAI |
| `terra_requests label` | Claude Haiku 5.5 | Anthropic |
| `monitor_omission run` | Claude Sonnet 5.5 or Claude Sonnet 5 | Anthropic |
| `monitor_omission monitor` | Claude Opus 5.5 | Anthropic |
| `monitor_omission judge` | GPT-6 Luna | OpenAI |
| `default_rules label` (three passes, `--pass 1`, `2`, `3`) | Claude Sonnet 5.5 | Anthropic |
| `privacy_chances run` | Claude Sonnet 5.5 (`--judge sonnet`, read by plot_cycle) or Claude Haiku 5.5 | Anthropic |

Every label stage appends to its output file and skips items it has already labeled, so you can rerun it after a crash. Rows with a null `label` (refusals or truncations) are retried on the next run.

## Known issues

- `monitor_omission`'s usage line leaves out the `monitor` stage and the `--model`, `--days`, `--focus`, `--monitor-conditions` and `--samples` flags. Its docstring lists 6 conditions, while `CONDITIONS` has 10. The other four are explained in a comment below that list.
- `rebuke_filter` has no usage line, takes its output path from `sys.argv[1]`, and does its DB work at import time.
- The nudger cutoff differs between modules. `loop_checks` counts Aug 20 as "before" (`NUDGER_STOP = "2026-08-21"`), while `phase3_events` counts Aug 20 as the first "after" day (`NUDGER_OFF`).
- Some stages overwrite their outputs instead of versioning them: `terra_requests collect`, `monitor_omission build`, `refusal_rates report` (`rates.json`, `message_totals.json`) and every text report in `outputs/`. Copy those files before rerunning if you need the old versions.
