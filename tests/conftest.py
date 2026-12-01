"""ThermoRank test suite: sys.path bootstrap + shared fixtures."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
