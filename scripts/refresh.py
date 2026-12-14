"""Daily refresh entry point: python scripts/refresh.py [--no-download]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from nbaf import pipeline  # noqa: E402

if __name__ == "__main__":
    print(pipeline.run(download="--no-download" not in sys.argv))
