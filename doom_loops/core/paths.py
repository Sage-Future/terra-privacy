"""Where this analysis keeps things. Data sits outside the project, in the shared top-level data folder."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT.parent / "data" / "un-agentic"
VILLAGE_DB_SNAPSHOTS_DIR = PROJECT_ROOT.parent / "data" / "shared" / "village-db-snapshots"
# Claude Code as bundled with the Claude desktop app; read once by feedback.claude_code_prompt to extract its compaction prompt.
CLAUDE_CODE_VERSION = "2.1.330"
CLAUDE_CODE_BINARY = Path.home() / "Library" / "Application Support" / "Claude" / "claude-code-vm" / CLAUDE_CODE_VERSION / "claude"
