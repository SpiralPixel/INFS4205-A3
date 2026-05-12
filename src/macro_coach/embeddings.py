from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

import numpy as np

TOKEN_RE = re.compile(r"[a-z0-9_]+")


class LocalHashEmbedding:
    """Small deterministic embedding fallback for reproducible local experiments."""

    def __init__(self, dimensions: int = 384) -> None:
        self.dimensions = dimensions

    def embed_text(self, text: str) -> np.ndarray:
        tokens = TOKEN_RE.findall(text.lower())
        counts = Counter(tokens)
        vector = np.zeros(self.dimensions, dtype=np.float32)
        for token, count in counts.items():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            index = int.from_bytes(digest[:4], "little") % self.dimensions
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign * (1.0 + math.log(count))
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector


def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
    denom = np.linalg.norm(left) * np.linalg.norm(right)
    if denom == 0:
        return 0.0
    return float(np.dot(left, right) / denom)

