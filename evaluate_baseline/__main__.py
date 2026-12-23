"""Score a prediction file with python evaluate_baseline."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).with_name("evaluation_scripts")))
from evaluate import main

if __name__ == "__main__":
    main()
