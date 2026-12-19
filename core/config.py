"""Central application paths and non-secret configuration."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
STREAMLIT_DIR = BASE_DIR / ".streamlit"

