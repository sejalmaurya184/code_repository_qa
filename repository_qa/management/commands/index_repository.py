from django.core.management.base import BaseCommand, CommandError

from repository_qa.models import Repository
from repository_qa.services import indexing_service
from repository_qa.services.github_service import RepositoryValidationError, parse_github_url


class Command(BaseCommand):
    help = "Index a public GitHub repository from the command line (runs in the foreground, prints the log)."

    def add_arguments(self, parser):
        parser.add_argument("url", help="https://github.com/OWNER/REPOSITORY")

    def handle(self, *args, **opts):
        try:
            ident = parse_github_url(opts["url"])
        except RepositoryValidationError as exc:
            raise CommandError(str(exc))
        repo, _ = Repository.objects.get_or_create(url=ident.url, defaults={"owner": ident.owner, "name": ident.name})
        run = indexing_service.start_indexing(repo, background=False)
        run.refresh_from_db()
        self.stdout.write(run.log)
        if run.status != "completed":
            raise CommandError(f"Indexing failed: {run.error_message}")
        self.stdout.write(self.style.SUCCESS(
            f"Done. Repository id={repo.pk}, commit={run.commit_sha}, chunks={run.chunks_count}. "
            f"Open http://127.0.0.1:8000/repositories/{repo.pk}/chat/ after `python manage.py runserver`."))
