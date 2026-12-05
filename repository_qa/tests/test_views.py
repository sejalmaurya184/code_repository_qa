import shutil
import tempfile
from pathlib import Path
from unittest import mock

from django.test import TestCase, override_settings
from django.urls import reverse

from repository_qa.models import IndexRun, Repository
from repository_qa.services import indexing_service


class ViewTests(TestCase):
    def setUp(self):
        indexing_service._recovered = True

    def test_home_renders(self):
        r = self.client.get(reverse("repository_qa:home"))
        self.assertEqual(r.status_code, 200)
        self.assertContains(r, "Index repository")

    def test_invalid_urls_rejected(self):  # TC-02
        for bad in ["https://gitlab.com/a/b", "nonsense", "http://github.com/a/b", "https://github.com/a/b/c/d"]:
            r = self.client.post(reverse("repository_qa:create"), {"github_url": bad})
            self.assertEqual(r.status_code, 400, bad)
        self.assertEqual(Repository.objects.count(), 0)

    def test_valid_url_creates_repo_and_starts_indexing(self):  # TC-01
        with mock.patch("repository_qa.views.indexing_service.start_indexing") as start:
            r = self.client.post(reverse("repository_qa:create"), {"github_url": "https://github.com/demo/shop.git?x=1"})
        repo = Repository.objects.get()
        self.assertEqual(repo.url, "https://github.com/demo/shop")
        start.assert_called_once()
        self.assertRedirects(r, reverse("repository_qa:status", args=[repo.pk]), fetch_redirect_response=False)

    def test_ask_without_index(self):
        repo = Repository.objects.create(owner="a", name="b", url="https://github.com/a/b")
        r = self.client.post(reverse("repository_qa:ask", args=[repo.pk]), {"question": "hi"})
        self.assertEqual(r.status_code, 409)
        self.assertEqual(r.json()["code"], "not_indexed")
        r = self.client.post(reverse("repository_qa:ask", args=[repo.pk]), {"question": ""})
        self.assertEqual(r.status_code, 400)

    def test_ask_requires_post(self):
        repo = Repository.objects.create(owner="a", name="b", url="https://github.com/a/b")
        self.assertEqual(self.client.get(reverse("repository_qa:ask", args=[repo.pk])).status_code, 405)

    def test_pages_and_status_json(self):
        repo = Repository.objects.create(owner="a", name="b", url="https://github.com/a/b")
        IndexRun.objects.create(repository=repo, status="processing", stage="Embedding", files_count=3)
        self.assertEqual(self.client.get(reverse("repository_qa:detail", args=[repo.pk])).status_code, 200)
        self.assertEqual(self.client.get(reverse("repository_qa:status", args=[repo.pk])).status_code, 200)
        self.assertEqual(self.client.get(reverse("repository_qa:chat", args=[repo.pk])).status_code, 200)
        data = self.client.get(reverse("repository_qa:status_json", args=[repo.pk])).json()
        self.assertEqual(data["status"], "processing")
        self.assertEqual(data["files_count"], 3)
        self.assertEqual(self.client.get(reverse("repository_qa:detail", args=[9999])).status_code, 404)

    def test_delete_removes_data(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        with override_settings(DATA_DIR=tmp):
            repo = Repository.objects.create(owner="a", name="b", url="https://github.com/a/b")
            (tmp / "a__b" / "sha" / "index").mkdir(parents=True)
            (tmp / "a__b" / "sha" / "source").mkdir()
            self.client.post(reverse("repository_qa:delete", args=[repo.pk]))
            self.assertFalse((tmp / "a__b").exists())
        self.assertEqual(Repository.objects.count(), 0)

    def test_delete_keeps_repository_if_local_data_cannot_be_removed(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        repo = Repository.objects.create(owner="a", name="b", url="https://github.com/a/b")
        (tmp / "a__b" / "sha" / "index").mkdir(parents=True)
        with override_settings(DATA_DIR=tmp):
            with mock.patch("repository_qa.services.repository_service.shutil.rmtree",
                            side_effect=PermissionError("access denied")):
                response = self.client.post(reverse("repository_qa:delete", args=[repo.pk]))
        self.assertRedirects(response, reverse("repository_qa:detail", args=[repo.pk]), fetch_redirect_response=False)
        self.assertTrue(Repository.objects.filter(pk=repo.pk).exists())
        self.assertTrue(any("Could not delete the repository's local data" in str(m)
                            for m in response.wsgi_request._messages))

    def test_reindex_blocked_while_running(self):
        repo = Repository.objects.create(owner="a", name="b", url="https://github.com/a/b")
        IndexRun.objects.create(repository=repo, status="processing")
        with mock.patch("repository_qa.views.indexing_service.start_indexing") as start:
            self.client.post(reverse("repository_qa:reindex", args=[repo.pk]))
        start.assert_not_called()
