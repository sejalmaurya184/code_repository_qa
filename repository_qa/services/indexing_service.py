"""Indexing pipeline + background execution (FR-18, FR-20, NFR-02, section 8.2).

Indexing runs in a background thread so the web request returns immediately. Status lives in IndexRun
(queued -> processing -> completed/failed) and the status page polls it. Runs that were interrupted by a
server restart are marked failed the first time the app is used again (see ensure_recovered).
"""
import logging
import shutil
import threading
import traceback
from collections import Counter
from pathlib import Path

from django.conf import settings
from django.db import connection, transaction
from django.utils import timezone

from ..models import IndexRun, Repository
from . import embedding_service, faiss_service
from .chunk_service import chunk_file, embedding_text
from .file_discovery import discover_files
from .github_service import RepoIdentity, RepositoryValidationError, fetch_repo_metadata
from .parser_service import CORE_LANGUAGES, parser_versions
from .repository_service import RepositoryCloneError, clone_repository, repository_dir, safe_resolve

logger = logging.getLogger("repository_qa")

_one_at_a_time = threading.Semaphore(1)  # embedding models are memory hungry; index one repo at a time
_recovered = False
_recover_lock = threading.Lock()


class IndexingError(Exception):
    """User-facing indexing failure."""


def ensure_recovered():
    """Mark queued/processing runs left over from a previous server process as failed (once per process)."""
    global _recovered
    with _recover_lock:
        if _recovered:
            return
        _recovered = True
    stale = IndexRun.objects.filter(status__in=[IndexRun.Status.QUEUED, IndexRun.Status.PROCESSING])
    for run in stale:
        run.status = IndexRun.Status.FAILED
        run.error_message = "Indexing was interrupted by a server restart. Please re-index."
        run.completed_at = timezone.now()
        run.save()
        _refresh_repo_status(run.repository)


def _refresh_repo_status(repo):
    repo.refresh_from_db()
    if repo.active_index_id and repo.active_index.status == IndexRun.Status.COMPLETED:
        repo.status = Repository.Status.READY
    elif repo.index_runs.filter(status__in=[IndexRun.Status.QUEUED, IndexRun.Status.PROCESSING]).exists():
        repo.status = Repository.Status.INDEXING
    elif repo.index_runs.exists():
        repo.status = Repository.Status.FAILED
    else:
        repo.status = Repository.Status.NEW
    repo.save(update_fields=["status"])


def config_snapshot():
    cfg = settings.QA
    keys = ["CLASS_MAX_LINES", "CHUNK_MAX_LINES", "CHUNK_WINDOW_OVERLAP", "DOCSTRING_MIN_CHARS", "EMBED_MAX_CHARS",
            "MAX_SOURCE_FILE_MB", "MAX_FILE_LINES", "MAX_FILE_COUNT", "MAX_TOTAL_TEXT_MB"]
    return {k: cfg[k] for k in keys}


def start_indexing(repository: Repository, background=True) -> IndexRun:
    """Create an IndexRun and start it. ``background=False`` runs synchronously (CLI / tests)."""
    ensure_recovered()
    run = IndexRun.objects.create(repository=repository, status=IndexRun.Status.QUEUED, stage="Queued",
                                  config_json=config_snapshot())
    repository.status = Repository.Status.INDEXING
    repository.save(update_fields=["status"])
    if background:
        threading.Thread(target=_thread_main, args=(run.pk,), name=f"index-run-{run.pk}", daemon=True).start()
    else:
        _thread_main(run.pk)
    return run


def _thread_main(run_id):
    try:
        with _one_at_a_time:
            run_indexing(run_id)
    finally:
        connection.close()


def run_indexing(run_id):
    run = IndexRun.objects.select_related("repository").get(pk=run_id)
    repo = run.repository
    work_root = None

    def log(msg):
        logger.info("[run %s] %s", run_id, msg)
        run.add_log(msg)

    def stage(msg):
        run.stage = msg
        run.save()

    try:
        run.status = IndexRun.Status.PROCESSING
        run.started_at = timezone.now()
        run.add_log("Indexing started")
        stage("Validating repository")
        identity = RepoIdentity(repo.owner, repo.name)

        meta = fetch_repo_metadata(identity)  # raises RepositoryValidationError for 404/private
        size_kb, max_mb = meta.get("size_kb"), settings.QA["MAX_REPOSITORY_MB"]
        if size_kb and size_kb / 1024 > max_mb * 1.5:  # API size is the packed size; allow some slack
            raise IndexingError(f"Repository is about {size_kb / 1024:.0f} MB which exceeds the limit of {max_mb} MB.")
        if meta.get("default_branch"):
            repo.default_branch = meta["default_branch"]
        if meta.get("license_spdx"):
            repo.license_spdx = meta["license_spdx"]
        repo.save(update_fields=["default_branch", "license_spdx"])

        stage("Cloning repository (shallow)")
        parent = repository_dir(repo.slug)
        source_dir, sha, branch = clone_repository(identity, parent, repo.default_branch)
        work_root = source_dir.parent
        run.commit_sha = sha
        repo.default_branch = branch or repo.default_branch
        repo.save(update_fields=["default_branch"])
        log(f"Cloned branch '{branch}' at commit {sha}")

        stage("Discovering source files")
        disc = discover_files(source_dir, log=log)
        if not disc.files:
            raise IndexingError("No supported source files were found in this repository "
                                "(supported: Python, JavaScript, TypeScript, Java, C, C++, C#, Go, Rust, README files).")
        run.files_count = len(disc.files)
        run.skipped_json = {"counts": disc.skipped, "examples": disc.skipped_examples}

        stage("Parsing and chunking")
        chunks, lang_counts, parse_errors, notes = [], Counter(), 0, []
        max_chunks = settings.QA["MAX_CHUNKS"]
        for i, f in enumerate(disc.files, 1):
            res = chunk_file(repo.pk, sha, f.rel_path, f.language, f.text)
            lang_counts[f.language] += 1
            if res.parse_error:
                parse_errors += 1
            if res.note:
                notes.append(f"{f.rel_path}: {res.note}")
            chunks.extend(c.to_dict() for c in res.chunks)
            if len(chunks) > max_chunks:
                raise IndexingError(f"Too many chunks (> {max_chunks}). Choose a smaller repository or raise MAX_CHUNKS.")
            if i % 50 == 0:
                stage(f"Parsing and chunking ({i}/{len(disc.files)} files)")
        if not chunks:
            raise IndexingError("Files were found but no chunks could be extracted.")
        run.chunks_count = len(chunks)
        run.languages_json = dict(lang_counts)
        log(f"Extracted {len(chunks)} chunks from {len(disc.files)} files; {parse_errors} files had syntax errors")
        for n in notes[:20]:
            log("note: " + n)
        unsupported_core = [l for l in lang_counts if l not in CORE_LANGUAGES and l != "readme"]
        if unsupported_core:
            log("best-effort languages present: " + ", ".join(sorted(unsupported_core)))

        stage(f"Embedding {len(chunks)} chunks (the first run downloads the embedding model)")
        info = embedding_service.model_info()
        texts = [embedding_text(c) for c in chunks]

        def progress(done, total):
            if done == total or done % (settings.QA["EMBEDDING_BATCH_SIZE"] * 4) == 0:
                stage(f"Embedding chunks {done}/{total}")

        vectors = embedding_service.encode(texts, progress=progress)

        stage("Building FAISS index")
        index_dir = safe_resolve(parent, f"{sha}/index")
        manifest_extra = {
            "repository": f"{repo.owner}/{repo.name}", "repository_id": repo.pk, "commit_sha": sha, "branch": branch,
            "embedding_model": info["name"], "embedding_library_version": info.get("library_version"),
            "embedding_max_seq_length": info.get("max_seq_length"),
            "chunking_config": config_snapshot(), "parser_versions": parser_versions(),
            "languages": dict(lang_counts), "files_count": len(disc.files), "chunks_count": len(chunks),
            "hybrid_search": True,
        }
        faiss_service.build_and_save(vectors, chunks, index_dir, manifest_extra)
        log(f"Index written to {index_dir}")

        if settings.QA["KEEP_CLONED_SOURCE"]:
            keep = safe_resolve(parent, f"{sha}/source")
            if keep.exists():
                shutil.rmtree(keep, ignore_errors=True)
            shutil.move(str(source_dir), str(keep))

        # only now is the index "complete" (NFR-02)
        run.index_dir = str(index_dir)
        run.status = IndexRun.Status.COMPLETED
        run.stage = "Completed"
        run.completed_at = timezone.now()
        run.add_log("Indexing completed")
        with transaction.atomic():
            run.save()
            repo.active_index = run
            repo.current_commit_sha = sha
            repo.save(update_fields=["active_index", "current_commit_sha"])
        _refresh_repo_status(repo)
    except (IndexingError, RepositoryValidationError, RepositoryCloneError, embedding_service.EmbeddingError,
            faiss_service.IndexInvalid) as exc:
        _fail(run, repo, str(exc) or exc.__class__.__name__)
    except Exception as exc:  # unexpected: keep details in the log, show a generic message
        logger.error("Unexpected indexing failure:\n%s", traceback.format_exc())
        run.add_log("Unexpected error: " + traceback.format_exc()[-1500:])
        _fail(run, repo, f"Unexpected error while indexing ({exc.__class__.__name__}). See the run log.")
    finally:
        if work_root is not None:
            shutil.rmtree(work_root, ignore_errors=True)


def _fail(run, repo, message):
    logger.error("[run %s] FAILED: %s", run.pk, message)
    run.status = IndexRun.Status.FAILED
    run.stage = "Failed"
    run.error_message = message
    run.completed_at = timezone.now()
    run.add_log("FAILED: " + message)
    run.save()
    _refresh_repo_status(repo)
