from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from macro_coach.retrieval import RetrievalIndex


def main() -> None:
    index = RetrievalIndex()
    print(index.image_index_status())


if __name__ == "__main__":
    main()
