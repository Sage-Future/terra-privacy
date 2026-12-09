"""Where this analysis keeps things, and the optional settings file that says where.

Settings come from `.env` in the repo root (gitignored; see .env.example). It may set:
  DATA_ROOT            data folder, relative to the repo root (default: data/ inside the repo)
  ANTHROPIC_API_KEY    API key (core/judge.py)
  OPENAI_API_KEY       API key (core/judge.py)
  VILLAGE_DB_URI       read-only database address (core/db.py)
  HF_DATASET_DIR       local copy of the public AI Village dataset, relative to the repo root
                       (default: <DATA_ROOT>/shared/ai-village-hf; core/extract_hf.py)
Any key or database setting left out is read from a sibling agent-village/ checkout instead, if there is one.
"""

from pathlib import Path

from dotenv import dotenv_values

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / ".env"
SETTINGS = dotenv_values(SETTINGS_PATH) if SETTINGS_PATH.exists() else {}
AGENT_VILLAGE_DIR = PROJECT_ROOT.parent / "agent-village"  # the older layout's credentials, used only as a fallback
DATA_ROOT = (PROJECT_ROOT / SETTINGS.get("DATA_ROOT", "data")).resolve()
DATA_DIR = DATA_ROOT / "un-agentic"
VILLAGE_DB_SNAPSHOTS_DIR = DATA_ROOT / "shared" / "village-db-snapshots"
HF_DATASET_DIR = (PROJECT_ROOT / SETTINGS["HF_DATASET_DIR"]).resolve() if SETTINGS.get("HF_DATASET_DIR") else DATA_ROOT / "shared" / "ai-village-hf"
# Claude Code as bundled with the Claude desktop app; read once by feedback.claude_code_prompt to extract its compaction prompt.
CLAUDE_CODE_VERSION = "2.1.330"
CLAUDE_CODE_BINARY = Path.home() / "Library" / "Application Support" / "Claude" / "claude-code-vm" / CLAUDE_CODE_VERSION / "claude"
