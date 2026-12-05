"""Question-answer pipeline (section 8.3): validate -> retrieve -> Gemini -> validate -> store."""
import logging
from urllib.parse import quote

from django.conf import settings

from ..models import ChatMessage, ChatSession, IndexRun, Repository
from . import embedding_service, gemini_service, retrieval_service
from .faiss_service import IndexInvalid

logger = logging.getLogger("repository_qa")


class QuestionError(Exception):
    def __init__(self, message, code="error", status=400):
        super().__init__(message)
        self.message, self.code, self.status = message, code, status


def get_session(repository):
    """One conversation thread per repository (simple, no session-picker UI needed)."""
    session = repository.chat_sessions.first()
    if session is None:
        session = ChatSession.objects.create(repository=repository, title=f"Chat about {repository}")
    return session


def github_blob_url(repository, commit_sha, path, start, end):
    return f"https://github.com/{repository.owner}/{repository.name}/blob/{commit_sha}/{quote(path)}#L{start}-L{end}"


def _evidence_payload(repository, commit_sha, chunk):
    text = chunk["source_text"]
    truncated = len(text) > 8000
    return {
        "chunk_id": chunk["chunk_id"],
        "file_path": chunk["file_path"],
        "language": chunk["language"],
        "symbol_name": chunk["symbol_name"],
        "symbol_type": chunk["symbol_type"],
        "start_line": chunk["start_line"],
        "end_line": chunk["end_line"],
        "source_text": text[:8000],
        "truncated": truncated,
        "dense_score": chunk.get("dense_score"),
        "bm25_score": chunk.get("bm25_score"),
        "url": github_blob_url(repository, commit_sha, chunk["file_path"], chunk["start_line"], chunk["end_line"]),
    }


def ask_question(repository: Repository, question: str, gemini_client=None):
    question = (question or "").strip()
    max_len = settings.QA["QUESTION_MAX_CHARS"]
    if not question:
        raise QuestionError("Please type a question.", "empty")
    if len(question) > max_len:
        raise QuestionError(f"Question is too long (max {max_len} characters).", "too_long")

    run = repository.active_index
    if run is None or run.status != IndexRun.Status.COMPLETED:
        raise QuestionError("This repository does not have a completed index yet.", "not_indexed", 409)

    try:
        out = retrieval_service.retrieve(
            run.index_dir, question,
            expected_model=embedding_service.current_model_name(),
            expected_commit=run.commit_sha,
        )
    except IndexInvalid as exc:
        repository.status = Repository.Status.INVALID
        repository.save(update_fields=["status"])
        raise QuestionError(f"The search index is invalid: {exc} Please re-index the repository.", "index_invalid", 409)
    except embedding_service.EmbeddingError as exc:
        raise QuestionError(str(exc), "embedding_error", 503)

    gen = gemini_service.generate_answer(question, out["results"], client=gemini_client)
    evidence = [_evidence_payload(repository, run.commit_sha, c) for c in gen["evidence"]]
    retrieved = [_evidence_payload(repository, run.commit_sha, c) for c in out["results"]]

    payload = {
        "answer": gen["answer_text"],
        "used_llm": gen["used_llm"],
        "sufficient_evidence": out["sufficient"],
        "confidence_note": gen.get("confidence_note", ""),
        "limitations": gen.get("limitations", ""),
        "warning": gen.get("error", ""),
        "evidence": evidence,
        "retrieved": retrieved,
        "commit_sha": run.commit_sha,
        "timings": out["timings"],
    }

    session = get_session(repository)
    ChatMessage.objects.create(session=session, role="user", content=question)
    ChatMessage.objects.create(
        session=session, role="assistant", content=payload["answer"],
        retrieval_metadata_json={k: payload[k] for k in
                                 ("evidence", "warning", "confidence_note", "limitations", "commit_sha", "timings",
                                  "sufficient_evidence", "used_llm")},
    )
    return payload
