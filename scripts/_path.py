# Lets the scripts import src/ when run as "python scripts/xx.py" from the project folder.
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
