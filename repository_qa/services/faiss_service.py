"""Build / save / load FAISS indexes with a manifest (FR-11, section 13).

Layout of an index directory:  faiss.index  chunks.jsonl  manifest.json
Written to a temporary directory first, then atomically promoted (consistency rules, 13.3).
"""
import datetime
import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np

logger = logging.getLogger("repository_qa")

MANIFEST_VERSION = 1


class IndexInvalid(Exception):
    """Index files missing, corrupt or inconsistent with the manifest / configuration."""


def build_and_save(vectors, chunks, final_dir: Path, manifest_extra: dict):
    """Write the index into ``final_dir`` atomically. Returns the manifest dict."""
    import faiss

    final_dir = Path(final_dir)
    n, dim = vectors.shape
    if n != len(chunks) or n == 0:
        raise IndexInvalid("Vector count does not match chunk count.")
    tmp_dir = final_dir.parent / (final_dir.name + ".tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    try:
        index = faiss.IndexFlatIP(dim)  # exact search; normalised vectors => cosine similarity
        index.add(np.ascontiguousarray(vectors, dtype="float32"))
        faiss.write_index(index, str(tmp_dir / "faiss.index"))
        with open(tmp_dir / "chunks.jsonl", "w", encoding="utf-8") as fh:
            for vector_id, ch in enumerate(chunks):  # FAISS integer id == line number
                rec = dict(ch)
                rec["vector_id"] = vector_id
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "vector_count": n,
            "dimension": dim,
            "index_type": "IndexFlatIP (cosine via L2-normalised vectors)",
            **manifest_extra,
        }
        with open(tmp_dir / "manifest.json", "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, indent=2)
        # promote
        old = None
        if final_dir.exists():
            old = final_dir.parent / (final_dir.name + ".old")
            if old.exists():
                shutil.rmtree(old)
            os.replace(final_dir, old)
        os.replace(tmp_dir, final_dir)
        if old is not None:
            shutil.rmtree(old, ignore_errors=True)
        return manifest
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


class LoadedIndex:
    def __init__(self, faiss_index, chunks, manifest):
        self.faiss_index = faiss_index
        self.chunks = chunks  # list indexed by vector id
        self.manifest = manifest
        self._bm25 = None

    @property
    def bm25(self):
        if self._bm25 is None:
            from .bm25 import BM25, chunk_search_text

            self._bm25 = BM25([chunk_search_text(c) for c in self.chunks])
        return self._bm25


def load_index(index_dir: Path, expected_model=None, expected_commit=None) -> LoadedIndex:
    import faiss

    index_dir = Path(index_dir)
    paths = [index_dir / n for n in ("faiss.index", "chunks.jsonl", "manifest.json")]
    if not all(p.exists() for p in paths):
        raise IndexInvalid("Index files are missing.")
    try:
        manifest = json.loads(paths[2].read_text(encoding="utf-8"))
        chunks = [json.loads(line) for line in paths[1].read_text(encoding="utf-8").splitlines() if line.strip()]
        index = faiss.read_index(str(paths[0]))
    except Exception as exc:
        raise IndexInvalid(f"Index files are corrupt ({exc.__class__.__name__}).")
    if index.ntotal != len(chunks) or index.ntotal != manifest.get("vector_count"):
        raise IndexInvalid("Index and chunk metadata do not match.")
    if index.d != manifest.get("dimension"):
        raise IndexInvalid("Index dimension does not match the manifest.")
    if expected_model and manifest.get("embedding_model") != expected_model:
        raise IndexInvalid(
            f"Index was built with embedding model '{manifest.get('embedding_model')}' but the current model is "
            f"'{expected_model}'. Re-index the repository."
        )
    if expected_commit and manifest.get("commit_sha") != expected_commit:
        raise IndexInvalid("Index commit does not match the active commit.")
    return LoadedIndex(index, chunks, manifest)
