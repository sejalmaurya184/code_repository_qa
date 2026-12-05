"""File discovery and filtering (FR-05, FR-06, section 9.3)."""
import logging
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from django.conf import settings

from .secrets_filter import is_secret_filename

logger = logging.getLogger("repository_qa")

IGNORED_DIRS = {
    ".git", "node_modules", "venv", ".venv", "env", "__pycache__", "dist", "build", "target", "vendor",
    ".tox", ".mypy_cache", ".pytest_cache", ".idea", ".vscode", "bower_components", "site-packages",
    ".gradle", "Pods", "third_party", "third-party", "out", "coverage",
}

# extension -> language key used by the parser registry
EXTENSION_LANGUAGE = {
    ".py": "python",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript", ".cjs": "javascript",
    ".ts": "typescript", ".tsx": "tsx",
    ".java": "java",
    ".c": "c",
    ".cc": "cpp", ".cpp": "cpp", ".cxx": "cpp", ".hpp": "cpp", ".hh": "cpp", ".hxx": "cpp",
    ".cs": "csharp",
    ".go": "go",
    ".rs": "rust",
}
# .h is ambiguous (C or C++): decided per file by decide_header_language()
HEADER_EXT = ".h"
README_NAMES = {"readme.md", "readme.rst", "readme.txt", "readme"}

_CPP_HINT = re.compile(r"(^\s*class\s+\w+|^\s*namespace\s+\w+|template\s*<|\bstd::|^\s*using\s+namespace\b|\bpublic:|\bprivate:)", re.M)


def decide_header_language(text):
    """.h rule: C++ if the header contains obvious C++ constructs, otherwise C."""
    return "cpp" if _CPP_HINT.search(text) else "c"


def is_minified(name, text):
    if ".min." in name.lower() or name.lower().endswith((".bundle.js", ".chunk.js")):
        return True
    lines = text.count("\n") + 1
    return len(text) > 5000 and len(text) / lines > 500  # extremely long average line


@dataclass
class DiscoveredFile:
    rel_path: str
    abs_path: Path
    language: str  # parser language or "readme"
    text: str


@dataclass
class DiscoveryResult:
    files: list = field(default_factory=list)
    skipped: dict = field(default_factory=dict)  # reason -> count
    skipped_examples: dict = field(default_factory=dict)  # reason -> [paths]

    def skip(self, reason, rel):
        self.skipped[reason] = self.skipped.get(reason, 0) + 1
        ex = self.skipped_examples.setdefault(reason, [])
        if len(ex) < 5:
            ex.append(rel)


def _decode(data: bytes):
    if b"\x00" in data[:8192]:
        return None  # binary
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return None


def discover_files(root: Path, log=lambda m: None) -> DiscoveryResult:
    cfg = settings.QA
    max_bytes = int(cfg["MAX_SOURCE_FILE_MB"] * 1024 * 1024)
    max_lines = cfg["MAX_FILE_LINES"]
    max_count = cfg["MAX_FILE_COUNT"]
    max_total = cfg["MAX_TOTAL_TEXT_MB"] * 1024 * 1024
    root = root.resolve()
    result = DiscoveryResult()
    total_bytes = 0

    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in IGNORED_DIRS and not os.path.islink(os.path.join(dirpath, d)))
        for fname in sorted(filenames):
            full = Path(dirpath) / fname
            rel = full.relative_to(root).as_posix()
            ext = full.suffix.lower()
            lower = fname.lower()
            is_readme = lower in README_NAMES
            language = EXTENSION_LANGUAGE.get(ext)
            if ext == HEADER_EXT:
                language = "c"  # refined below once the text is read
            if language is None and not is_readme:
                continue  # not a source file we care about (not counted as skipped)
            if full.is_symlink():
                result.skip("symlink", rel)
                continue
            if is_secret_filename(fname):
                result.skip("secret/credential file", rel)
                continue
            try:
                size = full.stat().st_size
            except OSError:
                result.skip("unreadable", rel)
                continue
            if size > max_bytes:
                result.skip("file too large", rel)
                continue
            if len(result.files) >= max_count:
                result.skip("file count limit reached", rel)
                continue
            try:
                text = _decode(full.read_bytes())
            except OSError:
                result.skip("unreadable", rel)
                continue
            if text is None:
                result.skip("binary or undecodable", rel)
                continue
            if not text.strip():
                result.skip("empty file", rel)
                continue
            if text.count("\n") + 1 > max_lines:
                result.skip("too many lines", rel)
                continue
            if not is_readme and is_minified(fname, text):
                result.skip("minified/generated bundle", rel)
                continue
            total_bytes += size
            if total_bytes > max_total:
                result.skip("total text limit reached", rel)
                continue
            if is_readme:
                language = "readme"
            elif ext == HEADER_EXT:
                language = decide_header_language(text)
            result.files.append(DiscoveredFile(rel, full, language, text))
    log(f"Discovered {len(result.files)} supported files; skipped: {result.skipped or 'none'}")
    return result
