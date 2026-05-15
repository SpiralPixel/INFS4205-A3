from __future__ import annotations

import json
import re
from pathlib import Path

from .config import MACRO_NOTES_DIR, SCREENSHOT_CASES_PATH
from .embeddings import LocalHashEmbedding, cosine_similarity
from .image_index import OpenCLIPImageIndex
from .schemas import MacroNote, RetrievedEvidence, ScreenshotCase

# This was partially generated with AI
# Prompt: Ok can you help setup the base project files?
# Response: 

# Set up the base project at league-macro-coach-agent.

# What’s included:

# README.md with research framing, setup, commands, and ablation plan.
# src/macro_coach/graph.py with a LangGraph workflow and fallback runner.
# src/macro_coach/retrieval.py with caption/case/text retrieval.
# src/macro_coach/tools.py with screenshot-case analysis, retrieval, planning, and verification tools.
# Starter macro notes in data/macro_notes.
# Labelled screenshot-case metadata in data/screenshot_cases/cases.jsonl.
# Evaluation benchmark in eval/benchmark.jsonl.
# I verified:

# Python compile passed.
# Evaluation runs: action_accuracy=1.00, mean_evidence_recall=0.88 on the tiny starter benchmark.
# CLI wrapper works:
# cd "C:\Users\james\OneDrive\Documents\School Work\2026\Semester 1\INFS4205\A3\league-macro-coach-agent"
# python scripts\run_cli.py --question "I'm Lux support, dragon is up soon, low HP, and alone near river. Should I ward or reset?" --case-id case_001
# The next real step is adding your own screenshot cases and macro notes. The current “image” side is case/caption based, which is deliberate: it gives you a clean baseline before adding actual VLM/OCR/image embeddings.


# README.md
# Document · MD
# Open


# objective_setup.md
# Document · MD
# Open


# recall_timing.md
# Document · MD
# Open


# support_vision.md
# Document · MD
# Open

# 19 files changed
# +730
# -1
# Undo

# Review

# league-macro-coach-agent/.env.example
# league-macro-coach-agent/README.md
# league-macro-coach-agent/data/macro_notes/objective_setup.md
# league-macro-coach-agent/data/macro_notes/recall_timing.md
# league-macro-coach-agent/data/macro_notes/support_vision.md
# league-macro-coach-agent/data/screenshot_cases/cases.jsonl
# league-macro-coach-agent/eval/benchmark.jsonl
# league-macro-coach-agent/pyproject.toml
# league-macro-coach-agent/scripts/run_eval.py
# league-macro-coach-agent/src/macro_coach/__init__.py
# league-macro-coach-agent/src/macro_coach/cli.py
# league-macro-coach-agent/src/macro_coach/config.py
# league-macro-coach-agent/src/macro_coach/embeddings.py
# league-macro-coach-agent/src/macro_coach/graph.py
# league-macro-coach-agent/src/macro_coach/retrieval.py
# league-macro-coach-agent/src/macro_coach/schemas.py
# league-macro-coach-agent/src/macro_coach/tools.py
# league-macro-coach-agent/README.md
# league-macro-coach-agent/scripts/run_cli.py





FRONTMATTER_RE = re.compile(r"^---\n(?P<meta>.*?)\n---\n(?P<body>.*)$", re.DOTALL)


def _parse_note(path: Path) -> MacroNote:
    raw = path.read_text(encoding="utf-8")
    match = FRONTMATTER_RE.match(raw)
    metadata: dict[str, str] = {}
    body = raw
    if match:
        body = match.group("body")
        for line in match.group("meta").splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                metadata[key.strip()] = value.strip()
    title = next((line.strip("# ").strip() for line in body.splitlines() if line.startswith("#")), path.stem)
    tags = [tag.strip() for tag in metadata.get("tags", "").split(",") if tag.strip()]
    return MacroNote(id=metadata.get("id", path.stem), title=title, text=body.strip(), tags=tags)


def load_macro_notes(notes_dir: Path = MACRO_NOTES_DIR) -> list[MacroNote]:
    return [_parse_note(path) for path in sorted(notes_dir.glob("*.md"))]


def load_screenshot_cases(cases_path: Path = SCREENSHOT_CASES_PATH) -> list[ScreenshotCase]:
    cases: list[ScreenshotCase] = []
    if not cases_path.exists():
        return cases
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            cases.append(ScreenshotCase.model_validate_json(line))
    return cases


class RetrievalIndex:
    def __init__(self) -> None:
        self.embedder = LocalHashEmbedding()
        self.notes = load_macro_notes()
        self.cases = load_screenshot_cases()
        self._note_vectors = {
            note.id: self.embedder.embed_text(self._note_document(note)) for note in self.notes
        }
        self._case_vectors = {
            case.id: self.embedder.embed_text(self._case_document(case)) for case in self.cases
        }
        self._image_index: OpenCLIPImageIndex | None = None

    def retrieve(
        self,
        query: str,
        *,
        include_notes: bool = True,
        include_cases: bool = True,
        use_image_embeddings: bool = False,
        image_query_path: str | Path | None = None,
        top_k: int = 5,
    ) -> list[RetrievedEvidence]:
        query_vector = self.embedder.embed_text(query)
        evidence: list[RetrievedEvidence] = []
        image_scores = self._image_scores(query, image_query_path, top_k=len(self.cases)) if use_image_embeddings else {}

        if include_notes:
            for note in self.notes:
                score = cosine_similarity(query_vector, self._note_vectors[note.id])
                evidence.append(
                    RetrievedEvidence(
                        id=note.id,
                        source_type="macro_note",
                        text=self._note_document(note),
                        score=score,
                        metadata={"title": note.title, "tags": note.tags},
                    )
                )

        if include_cases:
            for case in self.cases:
                caption_score = cosine_similarity(query_vector, self._case_vectors[case.id])
                image_score = image_scores.get(case.id)
                score = self._fuse_case_scores(caption_score, image_score)
                evidence.append(
                    RetrievedEvidence(
                        id=case.id,
                        source_type="screenshot_case",
                        text=self._case_document(case),
                        score=score,
                        metadata={
                            "image_path": case.image_path,
                            "tags": case.tags,
                            "recommended_action": case.recommended_action,
                            "caption_score": round(caption_score, 4),
                            "image_score": round(image_score, 4) if image_score is not None else None,
                            "retrieval_mode": "caption+image_embeddings" if use_image_embeddings else "caption_only",
                        },
                    )
                )

        return sorted(evidence, key=lambda item: item.score, reverse=True)[:top_k]

    @staticmethod
    def _note_document(note: MacroNote) -> str:
        return f"{note.title}\nTags: {', '.join(note.tags)}\n{note.text}"

    @staticmethod
    def _case_document(case: ScreenshotCase) -> str:
        return (
            f"Screenshot case {case.id}\n"
            f"Caption: {case.caption}\n"
            f"Tags: {', '.join(case.tags)}\n"
            f"Recommended action: {case.recommended_action}\n"
            f"Rationale: {case.rationale}"
        )

    def image_index_status(self) -> str:
        index = self._get_image_index()
        return index.status_message

    def _image_scores(self, query: str, image_query_path: str | Path | None, top_k: int) -> dict[str, float]:
        index = self._get_image_index()
        if not index.available:
            return {}
        return {result.evidence_id: result.score for result in index.search(query, image_path=image_query_path, k=top_k)}

    def _get_image_index(self) -> OpenCLIPImageIndex:
        if self._image_index is None:
            self._image_index = OpenCLIPImageIndex(self.cases)
        return self._image_index

    @staticmethod
    def _fuse_case_scores(caption_score: float, image_score: float | None) -> float:
        if image_score is None:
            return caption_score
        return (0.55 * caption_score) + (0.45 * image_score)


def append_case(cases_path: Path, case: ScreenshotCase) -> None:
    with cases_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(case.model_dump(), ensure_ascii=False) + "\n")
