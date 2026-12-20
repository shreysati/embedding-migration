# so the scripts can import from src/ when run from the project folder
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
