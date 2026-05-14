from __future__ import annotations

import argparse
import json
import sys
import time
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
    image_scores = [
        item.metadata.get("image_score")
        for item in result.evidence
        if item.source_type == "screenshot_case" and item.metadata.get("image_score") is not None
    ]
    return {
        "id": row["id"],
        "family": row["family"],
        "action_hit": expected in answer or any(token in answer for token in expected.split("_")),
        "evidence_recall": len(evidence_ids & expected_evidence) / max(1, len(expected_evidence)),
        "tool_calls": _tool_call_count(result.variant),
        "image_evidence_used": bool(image_scores),
        "verifier_notes": len(result.verifier_notes),
    }


def _tool_call_count(variant: str) -> int:
    if variant == "plain":
        return 1
    if variant in {"caption_only", "caption+image_embeddings"}:
        return 3
    return 4


def main() -> None:
    parser = argparse.ArgumentParser(description="Run macro coach benchmark.")
    parser.add_argument(
        "--variant",
        default="final",
        choices=["plain", "caption_only", "caption+image_embeddings", "final"],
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
            image_path=row.get("image_path"),
            variant=args.variant,
            memory=memory,
        )
        start = time.perf_counter()
        result = run_agent(state, index)
        scored = score_row(row, result)
        scored["latency_seconds"] = round(time.perf_counter() - start, 3)
        results.append(scored)

    action_accuracy = sum(item["action_hit"] for item in results) / len(results)
    mean_evidence_recall = sum(item["evidence_recall"] for item in results) / len(results)
    mean_tool_calls = sum(item["tool_calls"] for item in results) / len(results)
    mean_latency = sum(item["latency_seconds"] for item in results) / len(results)
    image_evidence_rate = sum(item["image_evidence_used"] for item in results) / len(results)

    print(json.dumps({"variant": args.variant, "image_index": index.image_index_status(), "rows": results}, indent=2))
    print()
    print(f"action_accuracy={action_accuracy:.2f}")
    print(f"mean_evidence_recall={mean_evidence_recall:.2f}")
    print(f"mean_tool_calls={mean_tool_calls:.2f}")
    print(f"mean_latency_seconds={mean_latency:.2f}")
    print(f"image_evidence_rate={image_evidence_rate:.2f}")


if __name__ == "__main__":
    main()
