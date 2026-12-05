import logging

from django.contrib import messages
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_GET, require_POST

from .forms import RepositoryForm
from .models import IndexRun, Repository
from .services import indexing_service
from .services.question_service import QuestionError, ask_question, get_session
from .services.repository_service import remove_repository_data

logger = logging.getLogger("repository_qa")


def home(request):
    indexing_service.ensure_recovered()
    form = RepositoryForm()
    return render(request, "repository_qa/home.html", {"form": form, "repositories": Repository.objects.all()[:12]})


@require_POST
def create_repository(request):
    indexing_service.ensure_recovered()
    form = RepositoryForm(request.POST)
    if not form.is_valid():
        return render(request, "repository_qa/home.html",
                      {"form": form, "repositories": Repository.objects.all()[:12]}, status=400)
    identity = form.identity
    repo, created = Repository.objects.get_or_create(
        url=identity.url, defaults={"owner": identity.owner, "name": identity.name})
    busy = repo.index_runs.filter(status__in=[IndexRun.Status.QUEUED, IndexRun.Status.PROCESSING]).exists()
    if busy:
        messages.info(request, "This repository is already being indexed.")
    elif created or repo.active_index_id is None:
        indexing_service.start_indexing(repo)
        messages.success(request, "Indexing started.")
    else:
        messages.info(request, "This repository is already indexed. Use Re-index to refresh it.")
        return redirect("repository_qa:detail", pk=repo.pk)
    return redirect("repository_qa:status", pk=repo.pk)


def repository_detail(request, pk):
    repo = get_object_or_404(Repository, pk=pk)
    runs = list(repo.index_runs.all()[:10])
    return render(request, "repository_qa/repository_detail.html", {
        "repo": repo, "active": repo.active_index, "runs": runs,
        "busy": any(r.status in (IndexRun.Status.QUEUED, IndexRun.Status.PROCESSING) for r in runs),
    })


@require_POST
def reindex(request, pk):
    repo = get_object_or_404(Repository, pk=pk)
    if repo.index_runs.filter(status__in=[IndexRun.Status.QUEUED, IndexRun.Status.PROCESSING]).exists():
        messages.info(request, "An indexing run is already in progress.")
    else:
        indexing_service.start_indexing(repo)
        messages.success(request, "Re-indexing started. The previous index stays usable until the new one completes.")
    return redirect("repository_qa:status", pk=repo.pk)


@require_POST
def delete_repository(request, pk):
    repo = get_object_or_404(Repository, pk=pk)
    if repo.index_runs.filter(status__in=[IndexRun.Status.QUEUED, IndexRun.Status.PROCESSING]).exists():
        messages.error(request, "Cannot delete while indexing is running.")
        return redirect("repository_qa:detail", pk=pk)
    slug, label = repo.slug, str(repo)
    try:
        remove_repository_data(slug)
    except OSError:
        logger.exception("Could not remove stored data for repository %s", slug)
        messages.error(request, "Could not delete the repository's local data. Check file permissions and try again.")
        return redirect("repository_qa:detail", pk=pk)
    repo.delete()
    messages.success(request, f"Deleted {label} and its stored index.")
    return redirect("repository_qa:home")


def _latest_run(repo):
    return repo.index_runs.first()


def indexing_status(request, pk):
    repo = get_object_or_404(Repository, pk=pk)
    return render(request, "repository_qa/indexing_status.html", {"repo": repo, "run": _latest_run(repo)})


@require_GET
def status_json(request, pk):
    repo = get_object_or_404(Repository, pk=pk)
    run = _latest_run(repo)
    if run is None:
        return JsonResponse({"status": "none"})
    return JsonResponse({
        "status": run.status, "stage": run.stage, "files_count": run.files_count, "chunks_count": run.chunks_count,
        "commit_sha": run.commit_sha, "error": run.error_message,
        "log_tail": "\n".join(run.log.splitlines()[-12:]),
        "detail_url": reverse("repository_qa:detail", args=[repo.pk]),
        "chat_url": reverse("repository_qa:chat", args=[repo.pk]),
        "repo_status": repo.status,
    })


def chat(request, pk):
    repo = get_object_or_404(Repository, pk=pk)
    history = []
    session = repo.chat_sessions.first()
    if session:
        pending = None
        for m in session.messages.all():
            if m.role == "user":
                pending = m.content
            else:
                meta = m.retrieval_metadata_json or {}
                history.append({"question": pending or "", "answer": m.content, "evidence": meta.get("evidence", []),
                                "warning": meta.get("warning", ""), "limitations": meta.get("limitations", ""),
                                "confidence_note": meta.get("confidence_note", ""),
                                "sufficient_evidence": meta.get("sufficient_evidence", True)})
                pending = None
    return render(request, "repository_qa/chat.html", {
        "repo": repo, "active": repo.active_index, "history": history,
        "can_ask": repo.active_index_id is not None and repo.active_index.status == IndexRun.Status.COMPLETED,
    })


@require_POST
def ask(request, pk):
    repo = get_object_or_404(Repository, pk=pk)
    try:
        payload = ask_question(repo, request.POST.get("question", ""))
    except QuestionError as exc:
        return JsonResponse({"error": exc.message, "code": exc.code}, status=exc.status)
    except Exception:
        logger.exception("Unexpected error while answering a question")
        return JsonResponse({"error": "Something went wrong while answering. See the server log.", "code": "internal"}, status=500)
    return JsonResponse(payload)
