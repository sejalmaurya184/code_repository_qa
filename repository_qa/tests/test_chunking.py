"""Chunking policy tests: symbols, line numbers, skeletons, windows, docstrings, fallbacks (TC-05)."""
from unittest import mock

from django.conf import settings
from django.test import SimpleTestCase, override_settings

from repository_qa.services.chunk_service import chunk_file, embedding_text, make_chunk_id
from repository_qa.services.parser_service import language_available

from .helpers import SAMPLE_JS, SAMPLE_PY_AUTH, SAMPLE_PY_SHOP, SAMPLE_README


def by_name(chunks, name, stype=None):
    return [c for c in chunks if c.symbol_name == name and (stype is None or c.symbol_type == stype)]


class PythonChunkTests(SimpleTestCase):
    def test_functions_and_line_numbers(self):
        res = chunk_file(1, "abc", "src/auth.py", "python", SAMPLE_PY_AUTH)
        fn = by_name(res.chunks, "validate_password", "function")[0]
        lines = SAMPLE_PY_AUTH.split("\n")
        self.assertEqual(fn.start_line, 4)  # 1-based
        self.assertEqual(fn.end_line, 8)  # inclusive
        self.assertEqual(fn.source_text, "\n".join(lines[fn.start_line - 1:fn.end_line]))
        self.assertTrue(fn.source_text.startswith("def validate_password"))

    def test_docstring_chunk_linked_to_code(self):
        res = chunk_file(1, "abc", "src/auth.py", "python", SAMPLE_PY_AUTH)
        docs = [c for c in res.chunks if c.symbol_type == "docstring"]
        fn = by_name(res.chunks, "validate_password", "function")[0]
        linked = [d for d in docs if d.linked_chunk_id == fn.chunk_id]
        self.assertEqual(len(linked), 1)
        self.assertEqual(linked[0].category, "doc")
        self.assertIn("long enough", linked[0].source_text)

    def test_small_class_is_one_chunk(self):
        res = chunk_file(1, "abc", "src/shop.py", "python", SAMPLE_PY_SHOP)
        cls = [c for c in res.chunks if c.category == "code"]
        self.assertEqual([(c.symbol_type, c.symbol_name) for c in cls], [("class", "Cart")])

    @override_settings(QA={**settings.QA, "CLASS_MAX_LINES": 5})
    def test_large_class_skeleton_plus_methods(self):
        res = chunk_file(1, "abc", "src/shop.py", "python", SAMPLE_PY_SHOP)
        code = [c for c in res.chunks if c.category == "code"]
        kinds = sorted((c.symbol_type, c.symbol_name) for c in code)
        self.assertIn(("class_skeleton", "Cart"), kinds)
        self.assertIn(("method", "Cart.add_item"), kinds)
        self.assertIn(("method", "Cart.total_price"), kinds)
        m = by_name(code, "Cart.add_item")[0]
        self.assertEqual(m.parent_symbol, "Cart")
        skel = by_name(code, "Cart", "class_skeleton")[0]
        self.assertIn("def add_item", skel.source_text)
        self.assertNotIn("self.items.append", skel.source_text)  # bodies are not duplicated

    @override_settings(QA={**settings.QA, "CHUNK_MAX_LINES": 10, "CHUNK_WINDOW_OVERLAP": 2})
    def test_huge_function_is_windowed(self):
        body = "\n".join(f"    x{i} = {i}" for i in range(40))
        src = f"def big():\n{body}\n    return 1\n"
        res = chunk_file(1, "abc", "big.py", "python", src)
        parts = [c for c in res.chunks if c.symbol_name.startswith("big (part")]
        self.assertGreater(len(parts), 3)
        self.assertEqual(parts[0].start_line, 1)
        self.assertEqual(parts[-1].end_line, 42)
        for p in parts:
            self.assertLessEqual(p.end_line - p.start_line + 1, 10)

    def test_syntax_error_tolerated(self):
        src = "def ok():\n    return 1\n\ndef broken(:\n    pass\n"
        res = chunk_file(1, "abc", "bad.py", "python", src)
        self.assertTrue(res.parse_error)
        self.assertTrue(len(res.chunks) >= 1)
        self.assertTrue(by_name(res.chunks, "ok"))

    def test_no_symbols_uses_file_fallback(self):
        res = chunk_file(1, "abc", "script.py", "python", "import os\nprint('hi')\nx = 1\n")
        self.assertEqual([c.symbol_type for c in res.chunks], ["file"])
        self.assertEqual(res.chunks[0].start_line, 1)

    def test_chunk_ids_stable_and_unique(self):
        a = chunk_file(1, "abc", "src/auth.py", "python", SAMPLE_PY_AUTH).chunks
        b = chunk_file(1, "abc", "src/auth.py", "python", SAMPLE_PY_AUTH).chunks
        self.assertEqual([c.chunk_id for c in a], [c.chunk_id for c in b])
        self.assertEqual(len({c.chunk_id for c in a}), len(a))
        c = chunk_file(1, "different-commit", "src/auth.py", "python", SAMPLE_PY_AUTH).chunks
        self.assertNotEqual(a[0].chunk_id, c[0].chunk_id)
        self.assertEqual(make_chunk_id(1, "x", "p", 1, 2, "s", "function"), make_chunk_id(1, "x", "p", 1, 2, "s", "function"))

    def test_embedding_text_has_structure(self):
        ch = by_name(chunk_file(1, "abc", "src/auth.py", "python", SAMPLE_PY_AUTH).chunks, "validate_password", "function")[0]
        text = embedding_text(ch.to_dict())
        for part in ["LANGUAGE: python", "FILE: src/auth.py", "SYMBOL: validate_password (validate password)", "CODE:"]:
            self.assertIn(part, text)

    def test_all_metadata_fields(self):
        ch = chunk_file(7, "sha1", "src/auth.py", "python", SAMPLE_PY_AUTH).chunks[0].to_dict()
        for key in ["chunk_id", "repository_id", "commit_sha", "file_path", "language", "symbol_name", "symbol_type",
                    "start_line", "end_line", "source_text", "parent_symbol", "content_hash"]:
            self.assertIn(key, ch)
        self.assertEqual(ch["repository_id"], 7)
        self.assertEqual(ch["commit_sha"], "sha1")


class JavaScriptChunkTests(SimpleTestCase):
    def test_function_and_arrow(self):
        res = chunk_file(1, "abc", "web.js", "javascript", SAMPLE_JS)
        names = {c.symbol_name for c in res.chunks if c.category == "code"}
        self.assertEqual(names, {"fetchOrders", "formatCurrency"})
        arrow = by_name(res.chunks, "formatCurrency")[0]
        self.assertEqual((arrow.start_line, arrow.end_line), (7, 9))


class MultiLanguageTests(SimpleTestCase):
    """Each supported language parses and yields the expected symbols (M4 exit condition)."""

    CASES = {
        "java": ("A.java", "public class A {\n  public A() {}\n  public int total(int x) { return x; }\n}\n", {"A"}),
        "c": ("a.c", "int add(int a, int b) {\n  return a+b;\n}\n", {"add"}),
        "cpp": ("a.cpp", "class Foo {\n public:\n  int bar() { return 1; }\n};\nint Foo::baz() { return 2; }\n", {"Foo", "Foo::baz"}),
        "csharp": ("A.cs", "public class A {\n  public int F(int x) { return x; }\n}\n", {"A"}),
        "go": ("a.go", "package main\nfunc (s *S) Run() int { return 1 }\nfunc main() {}\n", {"S.Run", "main"}),
        "rust": ("a.rs", "struct S { a: i32 }\nimpl S {\n    fn run(&self) -> i32 { 1 }\n}\nfn main() {}\n", {"S", "impl S", "main"}),
        "typescript": ("a.ts", "export class C { m(): number { return 1 } }\nexport function f(x: number): number { return x }\n", {"C", "f"}),
        "tsx": ("a.tsx", "export function App() { return <div/>; }\n", {"App"}),
    }

    def test_each_language(self):
        for lang, (path, src, expected) in self.CASES.items():
            if not language_available(lang):
                self.skipTest(f"grammar for {lang} not installed")
            res = chunk_file(1, "abc", path, lang, src)
            names = {c.symbol_name for c in res.chunks if c.category == "code"}
            self.assertTrue(expected <= names, f"{lang}: expected {expected} within {names}")
            for c in res.chunks:
                self.assertTrue(1 <= c.start_line <= c.end_line, lang)

    def test_unavailable_grammar_falls_back(self):
        from repository_qa.services.parser_service import ParserUnavailable

        with mock.patch("repository_qa.services.chunk_service.parse_bytes", side_effect=ParserUnavailable("x")):
            res = chunk_file(1, "abc", "a.rs", "rust", "fn main() {}\n")
        self.assertEqual([c.symbol_type for c in res.chunks], ["file"])
        self.assertIn("fallback", res.note)


class ReadmeTests(SimpleTestCase):
    def test_sections(self):
        res = chunk_file(1, "abc", "README.md", "readme", SAMPLE_README)
        titles = [c.symbol_name for c in res.chunks]
        self.assertIn("Demo Project", titles)
        self.assertIn("Installation", titles)
        self.assertTrue(all(c.symbol_type == "readme_section" and c.category == "doc" for c in res.chunks))
