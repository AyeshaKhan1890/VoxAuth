import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.deepfake_detection.detector import Detector  # noqa: E402

print(json.dumps(Detector().predict(sys.argv[1]), indent=2))