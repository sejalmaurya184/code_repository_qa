"""Hybrid retrieval: FAISS dense search + BM25 keyword search fused with Reciprocal Rank Fusion (section 11)."""
import logging
import threading
import time
from pathlib import Path

import numpy as np
from django.conf import settings

from . import embedding_service
from .bm25 import tokenize
from .faiss_service import IndexInvalid, LoadedIndex, load_index

logger = logging.getLogger("repository_qa")

_cache = {}
_cache_lock = threading.Lock()
_CACHE_MAX = 3  # NFR-08: don't keep every repository index in memory
RRF_K = 60


def get_loaded_index(index_dir, expected_model, expected_commit) -> LoadedIndex:
    index_dir = Path(index_dir)
    manifest_path = index_dir / "manifest.json"
    try:
        stamp = manifest_path.stat().st_mtime_ns
    except OSError:
        raise IndexInvalid("Index files are missing.")
    key = (str(index_dir), stamp, expected_model, expected_commit)
    with _cache_lock:
        if key in _cache:
            _cache[key] = _cache.pop(key)  # mark as most recently used
            return _cache[key]
    loaded = load_index(index_dir, expected_model=expected_model, expected_commit=expected_commit)
    with _cache_lock:
        _cache[key] = loaded
        while len(_cache) > _CACHE_MAX:
            _cache.pop(next(iter(_cache)))
    return loaded


def clear_cache():
    with _cache_lock:
        _cache.clear()


def _valid_chunk(chunk, manifest):
    path = chunk.get("file_path", "")
    if not path or path.startswith("/") or ".." in path.split("/") or "\\" in path:
        return False
    s, e = chunk.get("start_line", 0), chunk.get("end_line", 0)
    if not (isinstance(s, int) and isinstance(e, int) and 1 <= s <= e):
        return False
    return chunk.get("commit_sha") == manifest.get("commit_sha")


def _keyword_overlap(question, chunk):
    """True when the keyword search gives real evidence: a query word matches the symbol/file name,
    or at least two distinct query words (one, for a one-word question) appear in the chunk."""
    q = {t for t in tokenize(question) if len(t) >= 3}
    if not q:
        return False
    if q & set(tokenize(chunk["symbol_name"] + " " + chunk["file_path"])):
        return True
    body = set(tokenize(chunk["source_text"] + " " + chunk.get("docstring", "")))
    return len(q & body) >= min(2, len(q))


def retrieve(index_dir, question, expected_model, expected_commit, top_k=None):
    """Return {'results': [...], 'sufficient': bool, 'timings': {...}}.

    Each result is the chunk metadata + dense_score (cosine), bm25_score, fused_score and rank.
    Results below the evidence threshold are dropped so unrelated questions yield "insufficient evidence".
    """
    cfg = settings.QA
    top_k = top_k or cfg["RETRIEVAL_TOP_K"]
    t0 = time.perf_counter()
    loaded = get_loaded_index(index_dir, expected_model, expected_commit)
    n = loaded.faiss_index.ntotal
    cand = min(cfg["RETRIEVAL_CANDIDATES"], n)

    qv = embedding_service.encode_query(question)
    if qv.shape[1] != loaded.faiss_index.d:
        raise IndexInvalid("Query embedding dimension does not match the index.")
    t_embed = time.perf_counter()
    scores, ids = loaded.faiss_index.search(qv, cand)
    dense_rank = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i >= 0]
    dense_scores = dict(dense_rank)

    bm25_rank = loaded.bm25.top(question, cand) if cfg["HYBRID_ENABLED"] else []
    bm25_scores = dict(bm25_rank)

    fused = {}
    for rank, (vid, _) in enumerate(dense_rank, 1):
        fused[vid] = fused.get(vid, 0.0) + 1.0 / (RRF_K + rank)
    for rank, (vid, _) in enumerate(bm25_rank, 1):
        fused[vid] = fused.get(vid, 0.0) + 1.0 / (RRF_K + rank)

    # cosine score for candidates that only the keyword search found
    for vid in fused:
        if vid not in dense_scores:
            vec = loaded.faiss_index.reconstruct(vid).reshape(1, -1)
            dense_scores[vid] = float(np.dot(qv, vec.T)[0][0])

    by_chunk_id = {c["chunk_id"]: i for i, c in enumerate(loaded.chunks)}
    ordered = sorted(fused, key=lambda v: fused[v], reverse=True)

    results, taken = [], []
    for vid in ordered:
        chunk = dict(loaded.chunks[vid])
        dense = dense_scores.get(vid, 0.0)
        bm = bm25_scores.get(vid, 0.0)
        linked = chunk.get("linked_chunk_id")
        if chunk.get("category") == "doc" and linked and linked in by_chunk_id:
            chunk = dict(loaded.chunks[by_chunk_id[linked]])  # show the code that the docstring describes
        keep = dense >= cfg["MIN_DENSE_SCORE"] or (bm > 0 and _keyword_overlap(question, chunk))
        if not keep or not _valid_chunk(chunk, loaded.manifest):
            continue
        overlap = any(
            t["file_path"] == chunk["file_path"] and not (chunk["end_line"] < t["start_line"] or chunk["start_line"] > t["end_line"])
            for t in taken
        )
        if overlap:
            continue
        taken.append(chunk)
        chunk.update(dense_score=round(dense, 4), bm25_score=round(bm, 4), fused_score=round(fused[vid], 5), rank=len(results) + 1)
        results.append(chunk)
        if len(results) >= top_k:
            break
    t_end = time.perf_counter()
    return {
        "results": results,
        "sufficient": bool(results),
        "timings": {"embed_ms": round((t_embed - t0) * 1000, 1), "search_ms": round((t_end - t_embed) * 1000, 1),
                    "total_ms": round((t_end - t0) * 1000, 1)},
    }
