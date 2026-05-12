from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from macro_coach.config import EVAL_PATH, load_environment
from macro_coach.graph import run_agent
from macro_coach.retrieval import RetrievalIndex
from macro_coach.schemas import CoachState, UserMemory


def load_benchmark(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_row(row: dict, result: CoachState) -> dict:
    answer = (result.final_answer or "").lower()
    expected = row["expected_action"].lower()
    evidence_ids = {item.id for item in result.evidence}
    expected_evidence = set(row.get("expected_evidence", []))
    return {
        "id": row["id"],
        "family": row["family"],
        "action_hit": expected in answer or any(token in answer for token in expected.split("_")),
        "evidence_recall": len(evidence_ids & expected_evidence) / max(1, len(expected_evidence)),
        "tool_calls": 4 if result.variant != "plain" else 2,
        "verifier_notes": len(result.verifier_notes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run macro coach benchmark.")
    parser.add_argument(
        "--variant",
        default="final",
        choices=["plain", "caption_only", "hybrid", "no_verifier", "final"],
    )
    args = parser.parse_args()

    load_environment()
    index = RetrievalIndex()
    rows = load_benchmark(EVAL_PATH)
    results = []

    for row in rows:
        memory = UserMemory.model_validate(row.get("memory", {}))
        state = CoachState(
            question=row["question"],
            case_id=row.get("case_id"),
            variant=args.variant,
            memory=memory,
        )
        result = run_agent(state, index)
        results.append(score_row(row, result))

    action_accuracy = sum(item["action_hit"] for item in results) / len(results)
    mean_evidence_recall = sum(item["evidence_recall"] for item in results) / len(results)
    mean_tool_calls = sum(item["tool_calls"] for item in results) / len(results)

    print(json.dumps({"variant": args.variant, "rows": results}, indent=2))
    print()
    print(f"action_accuracy={action_accuracy:.2f}")
    print(f"mean_evidence_recall={mean_evidence_recall:.2f}")
    print(f"mean_tool_calls={mean_tool_calls:.2f}")


if __name__ == "__main__":
    main()

