"""Where this analysis keeps things. Data sits outside the project, in the shared top-level data folder."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT.parent / "data" / "un-agentic"
VILLAGE_DB_SNAPSHOTS_DIR = PROJECT_ROOT.parent / "data" / "shared" / "village-db-snapshots"
