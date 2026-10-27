"""
Runner for Workstream C: Unsupervised Discovery
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.workstream_c_unsupervised.composition_clustering import run_workstream_c

if __name__ == "__main__":
    run_workstream_c()
