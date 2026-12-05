"""Run the 20-question retrieval benchmark (section 17.2/17.3). Retrieval only: Gemini is not called."""
import json
import statistics
from pathlib import Path

from django.conf import settings
from django.core.management.base import BaseCommand, CommandError

from repository_qa.models import Repository
from repository_qa.services import embedding_service, retrieval_service
from repository_qa.services.faiss_service import IndexInvalid


def _hit(result_path, expected):
    return any(result_path == e or result_path.endswith("/" + e) or result_path.endswith(e) for e in expected)


class Command(BaseCommand):
    help = "Evaluate retrieval quality on a benchmark JSON file: top-5 hit rate, top-1 hit rate, MRR, latency."

    def add_arguments(self, parser):
        parser.add_argument("repository_id", type=int)
        parser.add_argument("--file", default=str(Path(settings.BASE_DIR) / "evaluation" / "benchmark.json"))

    def handle(self, *args, **opts):
        try:
            repo = Repository.objects.get(pk=opts["repository_id"])
        except Repository.DoesNotExist:
            raise CommandError("Repository not found.")
        run = repo.active_index
        if run is None:
            raise CommandError("Repository has no completed index.")
        data = json.loads(Path(opts["file"]).read_text(encoding="utf-8"))
        questions = data["questions"]
        todo = [q for q in questions if not q.get("question") or not q.get("expected_files")]
        if todo:
            raise CommandError(f"{len(todo)} benchmark entries are still placeholders. Fill in question + expected_files "
                               f"for every entry in {opts['file']} before running.")
        rows, latencies = [], []
        for q in questions:
            try:
                out = retrieval_service.retrieve(run.index_dir, q["question"], embedding_service.current_model_name(), run.commit_sha)
            except IndexInvalid as exc:
                raise CommandError(f"Index invalid: {exc}")
            paths = [r["file_path"] for r in out["results"]]
            rank = next((i for i, p in enumerate(paths, 1) if _hit(p, q["expected_files"])), None)
            latencies.append(out["timings"]["total_ms"])
            rows.append({"id": q["id"], "question": q["question"], "expected": q["expected_files"],
                         "retrieved": paths, "rank": rank, "insufficient": not out["sufficient"]})
        n = len(rows)
        top5 = sum(1 for r in rows if r["rank"] is not None and r["rank"] <= 5)
        top1 = sum(1 for r in rows if r["rank"] == 1)
        mrr = sum((1 / r["rank"]) for r in rows if r["rank"]) / n
        insufficient = sum(1 for r in rows if r["insufficient"])
        lines = [
            f"# Retrieval evaluation: {repo} @ {run.commit_sha[:10]}",
            "", f"Embedding model: {embedding_service.current_model_name()}",
            "", f"- Top-5 file hit rate: **{top5}/{n} = {100 * top5 / n:.0f}%**",
            f"- Top-1 hit rate: {top1}/{n} = {100 * top1 / n:.0f}%",
            f"- Mean reciprocal rank: {mrr:.3f}",
            f"- Average retrieval latency: {statistics.mean(latencies):.0f} ms (excludes Gemini)",
            f"- Questions answered 'insufficient evidence': {insufficient}",
            "", "| ID | Hit@5 | Rank | Expected | Top results |", "|---|---|---|---|---|",
        ]
        for r in rows:
            ok = "yes" if r["rank"] and r["rank"] <= 5 else "NO"
            lines.append(f"| {r['id']} | {ok} | {r['rank'] or '-'} | {', '.join(r['expected'])} | {', '.join(r['retrieved'][:5])} |")
        report = "\n".join(lines)
        out_path = Path(settings.BASE_DIR) / "evaluation" / f"report_{repo.slug}_{run.commit_sha[:8]}.md"
        out_path.write_text(report, encoding="utf-8")
        self.stdout.write(report)
        self.stdout.write(self.style.SUCCESS(f"\nReport saved to {out_path}"))
