"""
Runner for Workstream B: Anomaly Detection
"""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from research.workstream_b_anomaly.detect_anomalies import run_workstream_b

if __name__ == "__main__":
    run_workstream_b()
