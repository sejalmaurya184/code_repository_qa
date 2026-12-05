"""Local embeddings with Sentence Transformers (FR-10). Free, runs on CPU, no API key needed."""
import logging
import threading

import numpy as np
from django.conf import settings

logger = logging.getLogger("repository_qa")

_model = None
_model_name = None
_lock = threading.Lock()
_override = None  # tests can inject a fake embedder


class EmbeddingError(Exception):
    pass


def set_embedder(embedder):
    """Inject an object with .name, .dimension and .encode(list[str]) -> ndarray (used by tests)."""
    global _override
    _override = embedder


def current_model_name():
    return _override.name if _override is not None else settings.QA["EMBEDDING_MODEL"]


def _load():
    global _model, _model_name
    name = settings.QA["EMBEDDING_MODEL"]
    with _lock:
        if _model is not None and _model_name == name:
            return _model
        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading embedding model %s (first run downloads it; needs internet once)...", name)
            model = SentenceTransformer(name, trust_remote_code=settings.QA["EMBEDDING_TRUST_REMOTE_CODE"])
            if settings.QA["EMBEDDING_MAX_SEQ_LENGTH"] > 0:
                model.max_seq_length = settings.QA["EMBEDDING_MAX_SEQ_LENGTH"]
        except Exception as exc:
            logger.exception("Embedding model failed to load")
            raise EmbeddingError(
                f"Could not load embedding model '{name}'. Check your internet connection for the first download "
                f"and that sentence-transformers is installed. ({exc.__class__.__name__})"
            )
        _model, _model_name = model, name
        return model


def model_info():
    if _override is not None:
        return {"name": _override.name, "dimension": _override.dimension, "max_seq_length": None, "library_version": "fake"}
    model = _load()
    try:
        import sentence_transformers

        ver = sentence_transformers.__version__
    except Exception:
        ver = "unknown"
    return {
        "name": settings.QA["EMBEDDING_MODEL"],
        "dimension": int(model.get_sentence_embedding_dimension()),
        "max_seq_length": int(getattr(model, "max_seq_length", 0) or 0),
        "library_version": ver,
    }


def _normalise(vectors):
    vectors = np.asarray(vectors, dtype="float32")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return vectors / norms


def encode(texts, batch_size=None, progress=None):
    """Return L2-normalised float32 vectors (so inner product == cosine similarity)."""
    if not texts:
        return np.zeros((0, 1), dtype="float32")
    batch_size = batch_size or settings.QA["EMBEDDING_BATCH_SIZE"]
    parts = []
    if _override is not None:
        for i in range(0, len(texts), batch_size):
            parts.append(_normalise(_override.encode(texts[i:i + batch_size])))
            if progress:
                progress(min(len(texts), i + batch_size), len(texts))
        return np.vstack(parts)
    model = _load()
    try:
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            vecs = model.encode(batch, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
            parts.append(_normalise(vecs))
            if progress:
                progress(min(len(texts), i + batch_size), len(texts))
    except Exception as exc:
        logger.exception("Embedding failed")
        raise EmbeddingError(f"Embedding failed ({exc.__class__.__name__}).")
    return np.vstack(parts)


def encode_query(question):
    return encode([question])
