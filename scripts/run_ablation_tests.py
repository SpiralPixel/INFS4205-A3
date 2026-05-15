# This file was generated using AI
# Prompt: Yes that is quite similar to the ablations I plan to do. Currently, the ablation is
# 4 variants (plain LLM, caption_only, captions+image embeddings, final agent)
# Each variant will test 4 query families with varying inputs, each with 5 examples:
# - Factual retrieval: text only
# - Cross-modal retrieval: screenshots + basic text (Use similar examples and macro notes to determine the safest macro action.)
# - Multi-hop synthesis: screenshots + text describing the screenshot
# - Conversational follow-up: text only (with some past queries in the memory)

# In the ablation_test folder, I have included the screenshot examples + query for cross_modal and multi-hop. I want you to include some examples for the remaining 2, factual retrieval and conversational follow-up. Recommend any changes to the current query families
    
# Could you rewrite the examples.json files into proper json and also write the code to perform the ablation tests?

# Response: Done. I converted all four ablation examples.json files into proper JSON arrays and added a new runner:

# scripts/run_ablation_tests.py

# It discovers all ablation_tests/*/examples.json files and runs the full matrix:

# python scripts\run_ablation_tests.py
# That will run 4 variants x 20 examples and write:

# ablation_tests/results/ablation_results.json
# ablation_tests/results/ablation_summary.json
# ablation_tests/results/ablation_summary.csv
# I also added a cheap check mode:

# python scripts\run_ablation_tests.py --dry-run
# Verified successfully:

# conversational_follow_up: 5
# cross_modal_retrieval: 5
# factual_retrieval: 5
# multi_hop_synthesis: 5
# The runner reports per-family/per-variant metrics: action accuracy, expected evidence recall, screenshot-case action retrieval rate, image evidence rate, latency, tool calls, and verifier notes. I also compile-checked the script successfully.

# 6 files changed
# +397
# -0
# Undo

# Review

# ablation_tests/conversational_follow-up/examples.json
# ablation_tests/cross-modal_retrieval/examples.json
# ablation_tests/factual_retrieval/examples.json
# ablation_tests/multi-hop_synthesis/examples.json
# scripts/run_ablation_tests.py
# scripts/run_ablation_tests.py


# Query: I forgot to mention, for the ablation tests, I would like you to evaluate the following metrics:
# Retrieval-oriented metrics: Recall@k, Top-1 Retrieval accuracy
# Answer quality metrics: Action Accuracy, Human Evaluation (let me be able to rate the explanations from 1-5)
# Systems metric: Latency

# Response:

# Updated scripts/run_ablation_tests.py to use your requested metrics:

# recall_at_k: fraction of expected evidence IDs retrieved in the top k
# top_1_retrieval_accuracy: whether the first retrieved item is expected evidence, or a screenshot case with the expected action
# action_accuracy: whether the final answer names the expected macro action
# mean_human_explanation_rating: your 1-5 explanation rating
# mean_latency_seconds: runtime per answer
# Run the full ablation suite:

# python scripts\run_ablation_tests.py
# It writes:

# ablation_tests/results/ablation_results.json
# ablation_tests/results/ablation_summary.json
# ablation_tests/results/ablation_summary.csv
# ablation_tests/results/human_rating_template.csv
# To rate explanations interactively after the run:

# python scripts\run_ablation_tests.py --rate
# That prompts you for a 1-5 rating per answer, writes human_ratings.json, and updates the results/summary files automatically.

# Verified with:

# python -m py_compile scripts\run_ablation_tests.py
# python scripts\run_ablation_tests.py --dry-run
# Dry run found all 20 examples across the 4 query families.

# 1 file changed
# Undo

# Review

# scripts/run_ablation_tests.py







from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from macro_coach.config import load_environment
from macro_coach.graph import run_agent
from macro_coach.retrieval import RetrievalIndex
from macro_coach.schemas import CoachState, UserMemory


VARIANTS = ("plain", "caption_only", "caption+image_embeddings", "final")
DEFAULT_RETRIEVAL_K = 3
ACTION_ALIASES = {
    "catch_wave": ("catch wave", "collect the wave", "farm the wave"),
    "crash_wave": ("crash wave", "push the wave", "shove the wave"),
    "recall": ("recall", "reset", "base"),
    "look_for_pick": ("look for pick", "controlled pick", "pick window", "punish"),
    "stay_mid": ("stay mid", "stay in mid", "hold mid", "do not follow"),
    "move_objective": ("move objective", "move to objective", "move toward river", "objective setup"),
}


def load_examples(examples_dir: Path) -> list[dict]:
    rows: list[dict] = []
    for path in sorted(examples_dir.glob("*/examples.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, list):
            raise ValueError(f"{path} must contain a JSON list of examples.")
        for row in payload:
            row.setdefault("family", path.parent.name.replace("-", "_"))
            row["source_file"] = str(path.relative_to(ROOT))
            rows.append(row)
    return rows


def resolve_optional_path(value: str | None) -> str | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    return str(path)


def score_row(row: dict, result: CoachState, latency_seconds: float, retrieval_k: int) -> dict:
    answer = result.final_answer or ""
    expected_action = row["expected_action"]
    top_evidence = result.evidence[:retrieval_k]
    evidence_ids = [item.id for item in top_evidence]
    expected_evidence = set(row.get("expected_evidence", []))
    evidence_actions = [
        item.metadata.get("recommended_action")
        for item in top_evidence
        if item.source_type == "screenshot_case"
    ]
    image_scores = [
        item.metadata.get("image_score")
        for item in top_evidence
        if item.source_type == "screenshot_case" and item.metadata.get("image_score") is not None
    ]
    top_1 = top_evidence[0] if top_evidence else None

    return {
        "id": row["id"],
        "family": row["family"],
        "variant": result.variant,
        "expected_action": expected_action,
        "action_accuracy": action_hit(answer, expected_action),
        "recall_at_k": len(set(evidence_ids) & expected_evidence) / max(1, len(expected_evidence)),
        "top_1_retrieval_accuracy": top_1_is_correct(top_1, expected_evidence, expected_action),
        "image_evidence_used": bool(image_scores),
        "latency_seconds": round(latency_seconds, 3),
        "human_explanation_rating": None,
        "verifier_notes": len(result.verifier_notes),
        "top_1_evidence_id": top_1.id if top_1 else None,
        "top_evidence_ids": evidence_ids,
        "answer": answer,
    }


def error_row(row: dict, variant: str, exc: Exception) -> dict:
    return {
        "id": row["id"],
        "family": row["family"],
        "variant": variant,
        "expected_action": row["expected_action"],
        "action_accuracy": False,
        "recall_at_k": 0.0,
        "top_1_retrieval_accuracy": False,
        "image_evidence_used": False,
        "latency_seconds": None,
        "human_explanation_rating": None,
        "verifier_notes": None,
        "top_1_evidence_id": None,
        "top_evidence_ids": [],
        "answer": "",
        "error": f"{type(exc).__name__}: {exc}",
    }


def run_with_retries(state: CoachState, index: RetrievalIndex, max_retries: int, retry_delay: float) -> CoachState:
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return run_agent(state, index)
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                break
            wait_seconds = retry_delay * (2**attempt)
            print(
                f"Retrying after {type(exc).__name__}: {exc} "
                f"(attempt {attempt + 1}/{max_retries}, waiting {wait_seconds:.1f}s)"
            )
            time.sleep(wait_seconds)
    raise last_error or RuntimeError("Ablation run failed for an unknown reason.")


def load_existing_results(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def result_key(row: dict) -> tuple[str, str]:
    return (row["variant"], row["id"])


def top_1_is_correct(top_1, expected_evidence: set[str], expected_action: str) -> bool:
    if top_1 is None:
        return False
    if top_1.id in expected_evidence:
        return True
    return (
        top_1.source_type == "screenshot_case"
        and top_1.metadata.get("recommended_action") == expected_action
    )


def action_hit(answer: str, expected_action: str) -> bool:
    normalized = normalize(answer)
    expected = normalize(expected_action)
    if expected in normalized:
        return True
    return any(normalize(alias) in normalized for alias in ACTION_ALIASES.get(expected_action, ()))


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", text.lower())).strip()


def load_human_ratings(path: Path) -> dict[tuple[str, str], int]:
    if not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        (item["variant"], item["id"]): int(item["human_explanation_rating"])
        for item in payload
        if item.get("human_explanation_rating") is not None
    }


def apply_human_ratings(rows: list[dict], ratings: dict[tuple[str, str], int]) -> None:
    for row in rows:
        rating = ratings.get((row["variant"], row["id"]))
        if rating is not None:
            row["human_explanation_rating"] = rating


def mean_optional(values: list[int | float | None]) -> float | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    return round(mean(present), 3)


def ensure_json_file(path: Path, default_payload) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(default_payload, indent=2), encoding="utf-8")


def summarise(rows: list[dict]) -> list[dict]:
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    failures: dict[tuple[str, str], int] = defaultdict(int)
    for row in rows:
        key = (row["variant"], row["family"])
        if row.get("error"):
            failures[key] += 1
        else:
            grouped[key].append(row)

    summary = []
    keys = sorted(set(grouped) | set(failures))
    for variant, family in keys:
        group = grouped.get((variant, family), [])
        if not group:
            summary.append(
                {
                    "variant": variant,
                    "family": family,
                    "n": 0,
                    "failed": failures[(variant, family)],
                    "recall_at_k": None,
                    "top_1_retrieval_accuracy": None,
                    "action_accuracy": None,
                    "mean_human_explanation_rating": None,
                    "mean_latency_seconds": None,
                }
            )
            continue
        summary.append(
            {
                "variant": variant,
                "family": family,
                "n": len(group),
                "failed": failures[(variant, family)],
                "recall_at_k": round(mean(row["recall_at_k"] for row in group), 3),
                "top_1_retrieval_accuracy": round(mean(row["top_1_retrieval_accuracy"] for row in group), 3),
                "action_accuracy": round(mean(row["action_accuracy"] for row in group), 3),
                "mean_human_explanation_rating": mean_optional(
                    [row["human_explanation_rating"] for row in group]
                ),
                "mean_latency_seconds": round(mean(row["latency_seconds"] for row in group), 3),
            }
        )
    return summary


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_human_rating_template(path: Path, rows: list[dict]) -> None:
    fields = [
        "variant",
        "family",
        "id",
        "expected_action",
        "human_explanation_rating",
        "answer",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in fields})


def run_interactive_rating(results_path: Path, ratings_path: Path) -> None:
    if not results_path.exists():
        raise FileNotFoundError(
            f"{results_path} does not exist yet. Run `python scripts\\run_ablation_tests.py` first "
            "to generate ablation outputs before rating explanations."
        )
    ensure_json_file(ratings_path, [])
    rows = json.loads(results_path.read_text(encoding="utf-8"))
    ratings = load_human_ratings(ratings_path)
    updated = [
        {"variant": variant, "id": row_id, "human_explanation_rating": rating}
        for (variant, row_id), rating in sorted(ratings.items())
    ]

    for row in rows:
        key = (row["variant"], row["id"])
        if key in ratings:
            continue
        print()
        print("=" * 80)
        print(f"{row['variant']} | {row['family']} | {row['id']}")
        print(f"Expected action: {row['expected_action']}")
        print()
        print(row["answer"])
        print()
        rating = prompt_rating()
        updated.append(
            {
                "variant": row["variant"],
                "id": row["id"],
                "human_explanation_rating": rating,
            }
        )
        ratings_path.write_text(json.dumps(updated, indent=2), encoding="utf-8")

    final_ratings = load_human_ratings(ratings_path)
    apply_human_ratings(rows, final_ratings)
    results_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    summary = summarise(rows)
    summary_path = results_path.parent / "ablation_summary.json"
    csv_path = results_path.parent / "ablation_summary.csv"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(csv_path, summary)

    print(f"Wrote ratings: {ratings_path}")
    print(f"Updated details: {results_path}")
    print(f"Updated summary: {summary_path}")
    print(f"Updated summary CSV: {csv_path}")


def prompt_rating() -> int:
    while True:
        value = input("Explanation quality rating (1-5): ").strip()
        if value in {"1", "2", "3", "4", "5"}:
            return int(value)
        print("Please enter an integer from 1 to 5.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the full macro coach ablation suite.")
    parser.add_argument("--examples-dir", type=Path, default=ROOT / "ablation_tests")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "ablation_tests" / "results")
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--retrieval-k", type=int, default=DEFAULT_RETRIEVAL_K)
    parser.add_argument("--limit", type=int, default=None, help="Optional number of examples per family for quick smoke tests.")
    parser.add_argument("--dry-run", action="store_true", help="Load examples and print counts without calling the model.")
    parser.add_argument("--ratings-file", type=Path, default=None, help="Optional JSON file containing human explanation ratings.")
    parser.add_argument("--rate", action="store_true", help="Interactively rate explanations from an existing results file.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing successful rows in the output file.")
    parser.add_argument("--max-retries", type=int, default=3, help="Retries per example after transient model/API failures.")
    parser.add_argument("--retry-delay", type=float, default=10.0, help="Initial retry delay in seconds; doubles after each retry.")
    parser.add_argument("--keep-failed", action="store_true", help="Record failed rows instead of raising after retries are exhausted.")
    args = parser.parse_args()

    if args.rate:
        results_path = args.output_dir / "ablation_results.json"
        ratings_path = args.ratings_file or args.output_dir / "human_ratings.json"
        run_interactive_rating(results_path, ratings_path)
        return

    load_environment()
    examples = load_examples(args.examples_dir)
    if args.limit is not None:
        kept: list[dict] = []
        by_family: dict[str, int] = defaultdict(int)
        for example in examples:
            if by_family[example["family"]] < args.limit:
                kept.append(example)
                by_family[example["family"]] += 1
        examples = kept

    if args.dry_run:
        counts: dict[str, int] = defaultdict(int)
        for example in examples:
            counts[example["family"]] += 1
        print(json.dumps({"variants": args.variants, "example_counts": dict(sorted(counts.items()))}, indent=2))
        return

    args.output_dir.mkdir(parents=True, exist_ok=True)
    details_path = args.output_dir / "ablation_results.json"
    summary_path = args.output_dir / "ablation_summary.json"
    csv_path = args.output_dir / "ablation_summary.csv"
    rating_template_path = args.output_dir / "human_rating_template.csv"

    index = RetrievalIndex()
    rows: list[dict] = []
    if args.resume:
        rows = [row for row in load_existing_results(details_path) if not row.get("error")]
    completed = {result_key(row) for row in rows}

    for variant in args.variants:
        for example in examples:
            if (variant, example["id"]) in completed:
                print(f"Skipping completed row: {variant} {example['id']}")
                continue
            memory = UserMemory.model_validate(example.get("memory", {}))
            state = CoachState(
                question=example["query"],
                image_path=resolve_optional_path(example.get("image_path")),
                variant=variant,
                memory=memory,
            )
            start = time.perf_counter()
            try:
                result = run_with_retries(state, index, args.max_retries, args.retry_delay)
                rows.append(score_row(example, result, time.perf_counter() - start, args.retrieval_k))
            except Exception as exc:
                if not args.keep_failed:
                    raise
                rows.append(error_row(example, variant, exc))

            details_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    ratings_path = args.ratings_file or args.output_dir / "human_ratings.json"
    apply_human_ratings(rows, load_human_ratings(ratings_path))

    summary = summarise(rows)
    details_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_csv(csv_path, summary)
    write_human_rating_template(rating_template_path, rows)

    print(json.dumps({"image_index": index.image_index_status(), "retrieval_k": args.retrieval_k, "summary": summary}, indent=2))
    print()
    print(f"Wrote details: {details_path}")
    print(f"Wrote summary: {summary_path}")
    print(f"Wrote summary CSV: {csv_path}")
    print(f"Wrote human rating template: {rating_template_path}")
    print(f"To rate explanations interactively: python scripts\\run_ablation_tests.py --rate")


if __name__ == "__main__":
    main()
