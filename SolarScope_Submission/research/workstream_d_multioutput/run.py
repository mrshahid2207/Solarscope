"""
Runner for Workstream D: Multi-Output Prediction
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.workstream_d_multioutput.multi_output_modeling import run_workstream_d

if __name__ == "__main__":
    run_workstream_d()
