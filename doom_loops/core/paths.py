"""Where this analysis keeps things, and the optional settings file that says where.

Settings come from `.env` in the repo root (gitignored; see .env.example). It may set:
  DATA_ROOT            data folder, relative to the repo root (default: data/ inside the repo)
  ANTHROPIC_API_KEY    API key (core/judge.py)
  OPENAI_API_KEY       API key (core/judge.py)
  VILLAGE_DB_URI       read-only database address (core/db.py)
  HF_DATASET_DIR       local copy of the public AI Village dataset, relative to the repo root
                       (default: <DATA_ROOT>/shared/ai-village-hf; core/extract_hf.py)
Each API key is looked up on its own, so a step that calls only Claude needs only ANTHROPIC_API_KEY. A key or database
setting left out is read from a sibling agent-village/ checkout instead, if there is one; that is the authors' local
layout, and outsiders can ignore it.
"""

from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / ".env"
SETTINGS = dotenv_values(SETTINGS_PATH) if SETTINGS_PATH.exists() else {}
AGENT_VILLAGE_DIR = PROJECT_ROOT.parent / "agent-village"  # the authors' local layout: a sibling agent-village checkout, used only as a fallback for API keys (.env.local) and the database URI (.mcp.json)
DATA_ROOT = (PROJECT_ROOT / SETTINGS.get("DATA_ROOT", "data")).resolve()
DATA_DIR = DATA_ROOT / "un-agentic"
VILLAGE_DB_SNAPSHOTS_DIR = DATA_ROOT / "shared" / "village-db-snapshots"
POST_SNAPSHOT = "2026-11-02T2045Z"  # the snapshot the post's numbers come from; pinned scripts read this name
HF_DATASET_DIR = (PROJECT_ROOT / SETTINGS["HF_DATASET_DIR"]).resolve() if SETTINGS.get("HF_DATASET_DIR") else DATA_ROOT / "shared" / "ai-village-hf"
# Claude Code as bundled with the macOS Claude desktop app; read once by feedback.claude_code_prompt to extract its compaction
# prompt for the memory-prompt appendix (the cc_summary setting).
# It reads minified symbol names from this version's bundle; other versions may name them differently.
CLAUDE_CODE_VERSION = "2.1.330"
CLAUDE_CODE_BINARY = Path.home() / "Library" / "Application Support" / "Claude" / "claude-code-vm" / CLAUDE_CODE_VERSION / "claude"
