"""
Runner for Workstream A: Performance Prediction
"""
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.workstream_a_performance.model_comparison import run_workstream_a

if __name__ == "__main__":
    run_workstream_a()
