"""URL validation, secrets, file discovery, path safety."""
import tempfile
from pathlib import Path

from django.test import SimpleTestCase

from repository_qa.services.file_discovery import decide_header_language, discover_files
from repository_qa.services.github_service import RepositoryValidationError, parse_github_url
from repository_qa.services.repository_service import safe_resolve
from repository_qa.services.secrets_filter import is_secret_filename, redact_secrets


class UrlValidationTests(SimpleTestCase):
    def test_valid(self):
        for raw in ["https://github.com/pallets/click", "https://github.com/pallets/click/", "https://github.com/pallets/click.git",
                    "https://github.com/pallets/click?tab=readme#top", "  https://github.com/a/b  "]:
            ident = parse_github_url(raw)
            self.assertEqual(ident.url.startswith("https://github.com/"), True)
        self.assertEqual(parse_github_url("https://github.com/pallets/click.git?x=1").name, "click")

    def test_rejected(self):
        bad = ["", "not a url", "http://github.com/a/b", "https://gitlab.com/a/b", "https://github.com/a",
               "https://github.com/a/b/tree/main", "https://user:pw@github.com/a/b", "file:///etc/passwd", "/home/user/repo",
               "git@github.com:a/b.git", "https://github.com.evil.com/a/b", "https://github.com@evil.com/a/b",
               "https://github.com/../b", "https://github.com/a/b c", "ssh://github.com/a/b", "https://github.com:8080/a/b"]
        for raw in bad:
            with self.assertRaises(RepositoryValidationError, msg=raw):
                parse_github_url(raw)


class SecretsTests(SimpleTestCase):
    def test_filenames(self):
        for n in [".env", ".env.production", "server.pem", "id_rsa", "credentials.json", "service-account-prod.json"]:
            self.assertTrue(is_secret_filename(n), n)
        self.assertFalse(is_secret_filename("main.py"))

    def test_redaction(self):
        text = 'aws = "AKIAABCDEFGHIJKLMNOP"\napi_key = "abcdef1234567890abcdef"\nnormal = 5\n' \
               'ghp = "ghp_' + "a" * 36 + '"\n-----BEGIN RSA PRIVATE KEY-----\nMIIabc\n-----END RSA PRIVATE KEY-----'
        out = redact_secrets(text)
        for leaked in ["AKIAABCDEFGHIJKLMNOP", "abcdef1234567890abcdef", "ghp_" + "a" * 36, "MIIabc"]:
            self.assertNotIn(leaked, out)
        self.assertIn("normal = 5", out)


class PathSafetyTests(SimpleTestCase):
    def test_traversal_rejected(self):
        root = Path(tempfile.mkdtemp())
        self.assertEqual(safe_resolve(root, "a/b.py"), (root / "a/b.py").resolve())
        for bad in ["../x", "a/../../x", "/etc/passwd"]:
            with self.assertRaises(ValueError):
                safe_resolve(root, bad)


class DiscoveryTests(SimpleTestCase):
    def test_filtering(self):
        root = Path(tempfile.mkdtemp())
        (root / "src").mkdir()
        (root / "node_modules" / "x").mkdir(parents=True)
        (root / "src" / "a.py").write_text("def a():\n    return 1\n")
        (root / "node_modules" / "x" / "b.js").write_text("function b(){}\n")
        (root / ".env").write_text("SECRET=1\n")
        (root / "secrets.py").write_text("x = 1\n")
        (root / "src" / "bin.py").write_bytes(b"\x00\x01\x02binary")
        (root / "src" / "empty.py").write_text("   \n")
        (root / "app.min.js").write_text("var a=1;")
        (root / "README.md").write_text("# Hi\nSome readme text that is long enough to keep.\n")
        (root / "notes.txt").write_text("ignored, not source\n")
        (root / "a.h").write_text("int add(int a, int b);\n")
        (root / "b.h").write_text("class Foo {\n public:\n  int x;\n};\n")
        res = discover_files(root)
        found = {f.rel_path: f.language for f in res.files}
        self.assertEqual(found.get("src/a.py"), "python")
        self.assertEqual(found.get("README.md"), "readme")
        self.assertEqual(found.get("a.h"), "c")
        self.assertEqual(found.get("b.h"), "cpp")
        for absent in ["node_modules/x/b.js", ".env", "secrets.py", "src/bin.py", "src/empty.py", "app.min.js", "notes.txt"]:
            self.assertNotIn(absent, found)
        self.assertIn("secret/credential file", res.skipped)
        self.assertIn("binary or undecodable", res.skipped)

    def test_header_rule(self):
        self.assertEqual(decide_header_language("namespace x {}"), "cpp")
        self.assertEqual(decide_header_language("#include <stdio.h>\nint f(void);"), "c")
