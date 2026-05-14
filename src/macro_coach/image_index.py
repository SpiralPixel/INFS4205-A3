from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from .config import DATA_DIR, PROJECT_ROOT
from .embeddings import cosine_similarity
from .schemas import ScreenshotCase


@dataclass
class ImageSearchResult:
    evidence_id: str
    filename: str
    score: float


class OpenCLIPImageIndex:
    """OpenCLIP screenshot index for true image-based retrieval.

    The index is optional: if torch/open_clip are unavailable, retrieval falls back to
    caption-only case retrieval and exposes the reason through ``status_message``.
    """

    def __init__(self, cases: list[ScreenshotCase], cache_dir: Path | None = None) -> None:
        self.cases = cases
        self.cache_dir = cache_dir or DATA_DIR / "image_index"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.cache_path = self.cache_dir / "openclip_vit_b_32_cases.npz"
        self.available = False
        self.status_message = "OpenCLIP image retrieval has not been initialised."
        self._ids: list[str] = []
        self._filenames: list[str] = []
        self._embeddings: np.ndarray | None = None
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._torch = None
        self._device = "cpu"

        try:
            self._load_model()
            self._load_or_build_index()
            self.available = True
            self.status_message = f"OpenCLIP ready with {len(self._ids)} indexed screenshots."
        except Exception as exc:
            self.status_message = f"OpenCLIP unavailable: {exc}"

    def search(self, query: str, *, image_path: str | Path | None = None, k: int = 5) -> list[ImageSearchResult]:
        if not self.available or self._embeddings is None or not self._ids:
            return []

        if image_path:
            query_vector = self._embed_image(Path(image_path))
        else:
            query_vector = self._embed_text(query)

        scored = [
            ImageSearchResult(evidence_id=evidence_id, filename=filename, score=cosine_similarity(query_vector, vector))
            for evidence_id, filename, vector in zip(self._ids, self._filenames, self._embeddings)
        ]
        return sorted(scored, key=lambda item: item.score, reverse=True)[:k]

    def _load_model(self) -> None:
        import torch
        import open_clip

        self._torch = torch
        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model, _, self._preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32",
            pretrained="laion2b_s34b_b79k",
        )
        self._model = self._model.to(self._device).eval()
        self._tokenizer = open_clip.get_tokenizer("ViT-B-32")

    def _load_or_build_index(self) -> None:
        case_signature = [f"{case.id}:{case.image_path}" for case in self.cases]
        if self.cache_path.exists():
            cached = np.load(self.cache_path, allow_pickle=True)
            cached_signature = cached["signature"].tolist()
            if cached_signature == case_signature:
                self._ids = cached["ids"].tolist()
                self._filenames = cached["filenames"].tolist()
                self._embeddings = cached["embeddings"].astype(np.float32)
                return

        ids: list[str] = []
        filenames: list[str] = []
        embeddings: list[np.ndarray] = []
        for case in self.cases:
            path = self._resolve_image_path(case.image_path)
            if not path.exists():
                continue
            embeddings.append(self._embed_image(path))
            ids.append(case.id)
            filenames.append(path.name)

        self._ids = ids
        self._filenames = filenames
        self._embeddings = np.vstack(embeddings).astype(np.float32) if embeddings else np.empty((0, 512))
        np.savez_compressed(
            self.cache_path,
            signature=np.array(case_signature, dtype=object),
            ids=np.array(self._ids, dtype=object),
            filenames=np.array(self._filenames, dtype=object),
            embeddings=self._embeddings,
        )

    def _embed_text(self, text: str) -> np.ndarray:
        assert self._torch is not None
        assert self._model is not None
        assert self._tokenizer is not None
        with self._torch.no_grad():
            tokens = self._tokenizer([text]).to(self._device)
            embedding = self._model.encode_text(tokens)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.cpu().numpy()[0].astype(np.float32)

    def _embed_image(self, path: Path) -> np.ndarray:
        assert self._torch is not None
        assert self._model is not None
        assert self._preprocess is not None
        image = Image.open(path).convert("RGB")
        with self._torch.no_grad():
            tensor = self._preprocess(image).unsqueeze(0).to(self._device)
            embedding = self._model.encode_image(tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.cpu().numpy()[0].astype(np.float32)

    @staticmethod
    def _resolve_image_path(image_path: str) -> Path:
        path = Path(image_path)
        return path if path.is_absolute() else PROJECT_ROOT / path
