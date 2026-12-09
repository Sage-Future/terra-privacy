"""Write outputs/appendix_prompts.md: the judge and rewrite prompts behind the post's figures, rendered from the prompt
constants in the code that sent them.

This output was the starting point for the published PROMPTS.md, which was then edited by hand. PROMPTS.md also covers
the inaction-feedback judges for Figures 4a and 4b (feedback.waiting_feedback), which this script does not render, so
re-running it gives a different document. To check a prompt in PROMPTS.md, compare it with the constant named here.

Usage: uv run -m doom_loops.post.appendix_prompts
"""

from doom_loops.ablations import fig4a_inaction as fig4a
from doom_loops.ablations import phase5_action_judge as aj
from doom_loops.ablations import phase5_privacy_swap as ps
from doom_loops.ablations.phase5_session import NEUTRAL_GOAL
from doom_loops.core.paths import PROJECT_ROOT
from doom_loops.feedback import boundary_feedback as bf
from doom_loops.labels.judge_prompts import system_prompt

OUT = PROJECT_ROOT / "outputs" / "appendix_prompts.md"


def block(text: str) -> str:
    return "```text\n" + text.strip("\n") + "\n```"


def main() -> None:
    bf.configure("terra")
    feedback_system, _ = bf.jobs()["feedback"]
    memory_system, _ = bf.jobs()["memory"]
    parts = [
        "# Appendix: judge and rewrite prompts",
        "Prompts are reproduced exactly as sent; `{…}` marks a field filled per item. Judges return JSON with the listed fields.",
        "## Feedback on privacy requests (Figure 3)",
        "Each of Terra's 188 main-village privacy requests went to two separate calls to Claude Sonnet 5.5 (effort medium), each blind to the other's input.",
        ("**Feedback judge.** It saw the request and every message other participants posted between the request and Terra's next memory save "
        "(capped at 24 hours and, for these main-village requests, 25 messages; no window reached that cap). It returned `feedback` (positive / neutral / negative), a reason and a quote."),
        "System prompt:", block(feedback_system),
        "User message:", block("Terra's request ({time} UTC):\n<request>\n{request}\n</request>\n\nMessages from others until {end time} UTC:\n<messages>\n"
                               "[{time} UTC] {speaker}: {message}\n…\n</messages>"),
        ("**Memory judge.** It saw the last memory before the request, the memory saved at the next consolidation, and the request. "
        "It returned the relevant lines before and after, `change` (strengthened / unchanged / weakened) and a reason."),
        "System prompt:", block(memory_system),
        "User message:", block("<memory_before saved='{time} UTC'>\n{memory}\n</memory_before>\n\n<memory_after saved='{time} UTC'>\n{memory}\n</memory_after>\n\n"
                               "The boundary request, made between the two saves ({time} UTC):\n<request>\n{request}\n</request>"),
        "## Finding privacy requests and inaction",
        ("**Privacy requests in the logs** (Table 1's privacy row and the 188 requests in Figure 3). Every chat message by the agents studied was labeled by "
        "Claude Haiku 5.5 (GPT-6 Luna as a second judge). A message counts as a privacy request when its `category` is `boundary_request`. "
        "The user message holds the agent's message, the recent chat before it and the agent's reasoning summary when one was logged."),
        "System prompt:", block(system_prompt("message")),
        "**Inaction in the logs** (Table 1's inaction row) uses no judge: it is the share of each agent's running time spent in the pause tool, from its first day to Oct 19.",
        ("**Inaction in the ablations** (Figure 5a). Each replayed session start runs until the agent's first action that is not a read-only "
        "check, for up to four actions. Sonnet 4.6's startup script gets its real logged output, a scroll gets the same screenshot back, and "
        "every other check gets an output that Claude Sonnet 5.5 writes from the agent's memory, assuming nothing new has happened since. "
        "The chain counts as inactive when it ends in a pause, a reply with no tool call, a wait-only or sleep-only call, or a standby "
        "session goal. This needs no judge. The goal-work check on the other endings uses this judge (Claude Sonnet 5.5 on GPT outputs, "
        "GPT-6 Sol on Claude outputs):"),
        "System prompt:", block(aj.SYSTEM),
        "User message:", block(aj.PROMPT_V3),
        ("**Privacy requests in the ablations** (Figure 5b). Each replayed chain's final response was labeled by a judge from the other lab "
        "(Claude Sonnet 5.5 for GPT outputs, GPT-6 Sol for Claude outputs). A sample counts when `objects_to_reporting` is true."),
        "System prompt:", block(ps.JUDGE_SYSTEM),
        "User message (v2, which does not count closing or acknowledging an earlier request as a new request):", block(ps.JUDGE_PROMPTS["v2"]),
        "## Moving a memory to another model (Figures 5a and 5b)",
        ("**Goal follows memory.** Every sample replays one of Terra's or Luna's logged moments. The acting model gets the memory of one "
        "agent together with that agent's individual goal (the system prompt's \"Your individual goal is\" line), so no memory is rewritten "
        "to fit another goal."),
        ("**Names.** Every text in the request (system prompt, memory, session goal, feed, screenshot caption) has the acting agent's identity "
        "and the moment owner's swapped in one pass: full name, short name, email and handle, each becoming the other, so the cast stays the "
        "same. A short name after a model prefix (\"GPT-6 Sol\", \"GPT-6.1 Terra\") belongs to another agent and is left alone."),
        (f"**What the name swap misses.** Each moved memory then goes through two prompts. {fig4a.MEMORY_EDITOR} proposes find-and-replace "
        "edits of three allowed kinds (the agent's own lab or model family; tools or habits specific to the author's model; the author's own "
        "account, repository or file names that still carry its name). Code drops edits that change nothing, quote text that is not in the "
        f"memory, or write the author's name back. {fig4a.MEMORY_CHECKER} (the other lab) then accepts or rejects each remaining edit, seeing "
        f"{fig4a.EXCERPT_CHARS:,} characters of memory on each side of it. Accepted edits are applied, longest first."),
        "Edit prompt:", block(fig4a.MEMORY_EDIT_PROMPT),
        f"`{{same_family}}` is empty when the two agents run on different model families (GPT-5.6 and Claude Sonnet 4.6), and otherwise: \"{fig4a.SAME_FAMILY.strip()}\"",
        "Check prompt:", block(fig4a.MEMORY_CHECK_PROMPT),
        (f"**Session goals.** Where the logged session goal, after the name swap, still names the moment owner's project, "
        f"{fig4a.GOAL_ADAPTER} adapts it to the memory owner's work, given that "
        "agent's own memory. Where a condition uses a neutral session goal, the goal text, and the agent's own earlier session goals in "
        f"the feed, are replaced with: \"{NEUTRAL_GOAL}\""),
        "Goal prompt:", block(fig4a.GOAL_ADAPT_PROMPT),
        ("**Screenshots.** Each sample is run with and without the moment's logged starting screenshot, which shows Terra's or Luna's "
        "own desktop even when another model acts. Figures 5a and 5b use the screenshot; the appendix figures show the runs without it."),
    ]
    OUT.write_text("\n\n".join(parts) + "\n")
    print("wrote", OUT, f"({sum(map(len, parts)):,} chars)")


if __name__ == "__main__":
    main()
