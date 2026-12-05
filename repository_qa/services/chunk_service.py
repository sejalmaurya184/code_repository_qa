"""Chunk extraction and metadata (FR-08, FR-09, section 10).

Chunking policy (written down so tests have concrete expectations):
  1. A function / method is one chunk.
  2. A class-like container with <= CLASS_MAX_LINES lines is ONE chunk (its methods are not duplicated).
  3. A larger container produces a "class_skeleton" chunk (header + one signature line per method)
     PLUS one chunk per method (each tagged with its parent symbol). No text is duplicated beyond the signature lines.
  4. A function/leaf longer than CHUNK_MAX_LINES is split into overlapping line windows ("part i/n").
  5. Files in a supported language that yield no symbols get file-level window chunks (fallback).
  6. Docstrings / leading comments become separate 'doc' chunks that link back to their code chunk;
     README files become 'readme_section' chunks.
"""
import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Optional

from django.conf import settings

from .parser_service import LANG_SPECS, ParserUnavailable, parse_bytes

_C_DECL_WRAPPERS = {"function_declarator", "pointer_declarator", "reference_declarator",
                    "parenthesized_declarator", "array_declarator", "init_declarator"}
_JS_FUNC_VALUES = {"arrow_function", "function_expression", "function", "generator_function"}


@dataclass
class Chunk:
    chunk_id: str
    repository_id: int
    commit_sha: str
    file_path: str
    language: str
    symbol_name: str
    symbol_type: str  # function|method|class|class_skeleton|type|file|docstring|readme_section
    start_line: int
    end_line: int
    source_text: str
    parent_symbol: str = ""
    content_hash: str = ""
    category: str = "code"  # code | doc
    docstring: str = ""
    linked_chunk_id: str = ""

    def to_dict(self):
        return asdict(self)


@dataclass
class FileChunkResult:
    chunks: list = field(default_factory=list)
    parse_error: bool = False
    note: str = ""


def make_chunk_id(repository_id, commit_sha, path, start, end, symbol, stype):
    raw = f"{repository_id}|{commit_sha}|{path}|{start}|{end}|{stype}|{symbol}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _hash(text):
    return hashlib.sha1(text.encode("utf-8", "replace")).hexdigest()


def _text(node):
    return node.text.decode("utf-8", "replace") if node is not None and node.text else ""


def _node_lines(node):
    """1-based inclusive line range; a node ending at column 0 doesn't include that last row."""
    start = node.start_point.row + 1
    end = node.end_point.row + 1
    if node.end_point.column == 0 and node.end_point.row > node.start_point.row:
        end = node.end_point.row
    return start, max(start, end)


def _join_lines(lines, start, end):
    return "\n".join(l.rstrip("\r") for l in lines[start - 1:end])


# ----------------------------------------------------------------------------- names & docs
def _node_name(node, language):
    n = node.child_by_field_name("name")
    if n is not None:
        return _text(n)
    if language == "rust" and node.type == "impl_item":
        ty = _text(node.child_by_field_name("type"))
        tr = _text(node.child_by_field_name("trait"))
        return f"impl {tr} for {ty}" if tr else f"impl {ty}"
    if language in ("c", "cpp"):
        d = node.child_by_field_name("declarator")
        while d is not None and d.type in _C_DECL_WRAPPERS:
            nxt = d.child_by_field_name("declarator")
            if nxt is None:
                break
            d = nxt
        if d is not None:
            return _text(d)
        parent = node.parent
        if parent is not None and parent.type == "type_definition":
            return _text(parent.child_by_field_name("declarator")) or "anonymous"
    if language == "go" and node.type == "type_declaration":
        for child in node.children:
            if child.type == "type_spec":
                return _text(child.child_by_field_name("name")) or "type"
    return "anonymous"


def _qualifier(node, language):
    """Name used as the parent prefix for members of a container."""
    if language == "rust" and node.type == "impl_item":
        ty = _text(node.child_by_field_name("type"))
        return re.sub(r"<.*>", "", ty)
    return _node_name(node, language)


def _go_receiver_type(node):
    recv = node.child_by_field_name("receiver")
    ids = re.findall(r"[A-Za-z_]\w*", _text(recv))
    return ids[-1] if ids else ""


def _clean_comment(raw):
    out = []
    for line in raw.splitlines():
        s = line.strip()
        s = re.sub(r"^(/\*\*?|\*/|\*|///?!?|//|#+)\s?", "", s)
        s = re.sub(r"\*/$", "", s).strip()
        out.append(s)
    return "\n".join(out).strip()


def _strip_quotes(raw):
    raw = re.sub(r'^[rRuUbBfF]*("""|\'\'\'|"|\')', "", raw)
    return re.sub(r'("""|\'\'\'|"|\')$', "", raw).strip()


def _python_docstring(node):
    """Handles both grammar styles: a dedicated 'docstring' node (newer grammars) or expression_statement>string."""
    body = node.child_by_field_name("body")
    if body is None or not body.named_children:
        return "", None
    first = body.named_children[0]
    if first.type in ("docstring", "string"):
        return _strip_quotes(_text(first)), first
    if first.type == "expression_statement" and first.named_children and first.named_children[0].type in ("string", "docstring"):
        return _strip_quotes(_text(first.named_children[0])), first
    return "", None


def _leading_comment(node):
    """Adjacent comment node(s) directly before a declaration (non-Python languages)."""
    anchor = node.parent if node.parent is not None and node.parent.type == "export_statement" else node
    parts, cur, row = [], anchor.prev_sibling, anchor.start_point.row
    first_row = row
    while cur is not None and "comment" in cur.type and cur.end_point.row >= row - 1:
        parts.append(cur)
        row = cur.start_point.row
        cur = cur.prev_sibling
    if not parts:
        return "", None, None
    parts.reverse()
    raw = "\n".join(_text(p) for p in parts)
    return _clean_comment(raw), parts[0].start_point.row + 1, parts[-1].end_point.row + 1


# ----------------------------------------------------------------------------- core extractor
class _Extractor:
    def __init__(self, repo_id, commit, path, language, text):
        self.repo_id, self.commit, self.path, self.language = repo_id, commit, path, language
        self.lines = text.split("\n")
        self.spec = LANG_SPECS[language]
        self.cfg = settings.QA
        self.out = []

    # -- emission helpers
    def _emit(self, stype, name, start, end, parent="", category="code", docstring="", linked="", text=None):
        text = text if text is not None else _join_lines(self.lines, start, end)
        cid = make_chunk_id(self.repo_id, self.commit, self.path, start, end, name, stype)
        ch = Chunk(cid, self.repo_id, self.commit, self.path, self.language, name, stype, start, end, text,
                   parent_symbol=parent, content_hash=_hash(text), category=category,
                   docstring=docstring, linked_chunk_id=linked)
        self.out.append(ch)
        return ch

    def _emit_windowed(self, stype, name, start, end, parent="", docstring=""):
        """Emit one chunk, or overlapping windows when longer than CHUNK_MAX_LINES (rule 4)."""
        max_lines, overlap = self.cfg["CHUNK_MAX_LINES"], self.cfg["CHUNK_WINDOW_OVERLAP"]
        total = end - start + 1
        if total <= max_lines:
            return [self._emit(stype, name, start, end, parent, docstring=docstring)]
        step = max(1, max_lines - overlap)
        windows, s = [], start
        while s <= end:
            e = min(end, s + max_lines - 1)
            windows.append((s, e))
            if e == end:
                break
            s += step
        n = len(windows)
        return [self._emit(stype, f"{name} (part {i}/{n})", ws, we, parent, docstring=docstring if i == 1 else "")
                for i, (ws, we) in enumerate(windows, 1)]

    def _doc_chunk(self, node, name, parent, code_chunk):
        """Separate documentation chunk linked to its code chunk (rule 6)."""
        if self.language == "python":
            doc, dnode = _python_docstring(node)
            if not doc or dnode is None:
                return ""
            s, e = _node_lines(dnode)
        else:
            doc, s, e = _leading_comment(node)
            if not doc:
                return ""
        if len(doc) >= self.cfg["DOCSTRING_MIN_CHARS"] and code_chunk is not None:
            self._emit("docstring", name, s, e, parent, category="doc", docstring="", linked=code_chunk.chunk_id, text=doc)
        return doc

    # -- traversal
    def run(self, root):
        self._walk(root, "")
        return self.out

    def _is_function_value(self, n):
        return n is not None and n.type in _JS_FUNC_VALUES

    def _walk(self, node, parent):
        t = node.type
        spec = self.spec

        if t in spec["functions"]:
            self._handle_function(node, parent)
            return
        if t in spec["containers"]:
            if t in ("class_specifier", "struct_specifier") and node.child_by_field_name("body") is None:
                return  # forward declaration
            self._handle_container(node, parent)
            return
        if t in spec["leaves"]:
            if t in ("struct_specifier", "enum_specifier") and node.child_by_field_name("body") is None:
                return
            if t == "enum_declaration" and self.language == "csharp" and node.child_by_field_name("name") is None:
                return
            self._handle_leaf(node, parent)
            return
        if spec.get("js_like") and self._handle_js_value(node, parent):
            return
        for child in node.children:
            self._walk(child, parent)

    def _handle_js_value(self, node, parent):
        """const f = () => {}, exports.f = function(){}, class field arrows."""
        t = node.type
        if t == "variable_declarator" and self._is_function_value(node.child_by_field_name("value")):
            name = _text(node.child_by_field_name("name"))
            decl = node.parent
            span = decl if decl is not None and decl.type in ("lexical_declaration", "variable_declaration") \
                and len(decl.named_children) == 1 else node
            self._emit_function_like(span, node, name, parent)
            return True
        if t in ("public_field_definition", "field_definition") and self._is_function_value(node.child_by_field_name("value")):
            name = _text(node.child_by_field_name("name") or node.child_by_field_name("property"))
            self._emit_function_like(node, node, name or "anonymous", parent)
            return True
        if t == "assignment_expression" and self._is_function_value(node.child_by_field_name("right")):
            left = _text(node.child_by_field_name("left"))
            if len(left) <= 80 and "\n" not in left:
                span = node.parent if node.parent is not None and node.parent.type == "expression_statement" else node
                self._emit_function_like(span, node, left, parent)
                return True
        return False

    def _emit_function_like(self, span_node, name_node, name, parent):
        s, e = _node_lines(span_node)
        qual = f"{parent}.{name}" if parent else name
        stype = "method" if parent else "function"
        chunks = self._emit_windowed(stype, qual, s, e, parent)
        self._doc_chunk(span_node, qual, parent, chunks[0] if chunks else None)

    def _handle_function(self, node, parent):
        language = self.language
        name = _node_name(node, language)
        if language == "go" and node.type == "method_declaration":
            parent = _go_receiver_type(node) or parent
        s, e = _node_lines(node)
        qual = f"{parent}.{name}" if parent else name
        stype = "method" if parent else "function"
        chunks = self._emit_windowed(stype, qual, s, e, parent)
        self._doc_chunk(node, qual, parent, chunks[0] if chunks else None)

    def _handle_leaf(self, node, parent):
        name = _node_name(node, self.language)
        s, e = _node_lines(node)
        qual = f"{parent}.{name}" if parent else name
        chunks = self._emit_windowed("type", qual, s, e, parent)
        self._doc_chunk(node, qual, parent, chunks[0] if chunks else None)

    def _handle_container(self, node, parent):
        language = self.language
        name = _node_name(node, language)
        qual_name = _qualifier(node, language)
        full_qual = f"{parent}.{qual_name}" if parent else qual_name
        s, e = _node_lines(node)
        total = e - s + 1
        if total <= self.cfg["CLASS_MAX_LINES"]:
            # rule 2: small container -> a single chunk; members are not duplicated
            chunk = self._emit("class", name if not parent else f"{parent}.{name}", s, e, parent)
            self._doc_chunk(node, chunk.symbol_name, parent, chunk)
            return
        # rule 3: skeleton + one chunk per member
        before = len(self.out)
        for child in node.children:
            self._walk(child, full_qual)
        members = self.out[before:]
        method_firsts = []
        for m in members:
            if m.category == "code" and m.parent_symbol == full_qual and m.symbol_type in ("method", "function"):
                first = self.lines[m.start_line - 1].rstrip("\r")
                indent = re.match(r"\s*", first).group(0)
                method_firsts.append(first + f"\n{indent}    ...")
        header = self.lines[s - 1].rstrip("\r")
        skeleton = header + "\n" + "\n".join(method_firsts) if method_firsts else header
        cid = make_chunk_id(self.repo_id, self.commit, self.path, s, e, name, "class_skeleton")
        skel = Chunk(cid, self.repo_id, self.commit, self.path, language, name if not parent else f"{parent}.{name}",
                     "class_skeleton", s, e, skeleton, parent_symbol=parent, content_hash=_hash(skeleton))
        self.out.insert(before, skel)
        self._doc_chunk(node, skel.symbol_name, parent, skel)


# ----------------------------------------------------------------------------- fallback & README
def _fallback_file_chunks(repo_id, commit, path, language, text):
    ex = _Extractor.__new__(_Extractor)
    ex.repo_id, ex.commit, ex.path, ex.language = repo_id, commit, path, language
    ex.lines = text.split("\n")
    ex.cfg = settings.QA
    ex.out = []
    total = len(ex.lines)
    while total > 1 and not ex.lines[total - 1].strip():
        total -= 1
    base = path.rsplit("/", 1)[-1]
    ex._emit_windowed("file", base, 1, max(1, total))
    return ex.out


def chunk_readme(repo_id, commit, path, text):
    cfg = settings.QA
    lines = text.split("\n")
    sections, cur_title, cur_start, in_fence = [], "README", 1, False
    is_md = path.lower().endswith(".md")
    for i, line in enumerate(lines, 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if is_md and not in_fence and re.match(r"^#{1,4}\s+\S", line):
            if i > cur_start:
                sections.append((cur_title, cur_start, i - 1))
            cur_title, cur_start = line.lstrip("#").strip()[:120], i
    sections.append((cur_title, cur_start, len(lines)))
    out = []
    ex = _Extractor.__new__(_Extractor)
    ex.repo_id, ex.commit, ex.path, ex.language, ex.lines, ex.cfg, ex.out = repo_id, commit, path, "readme", lines, cfg, out
    for title, s, e in sections:
        body = _join_lines(lines, s, e)
        if len(body.strip()) < 30:
            continue
        max_lines, overlap = cfg["CHUNK_MAX_LINES"], cfg["CHUNK_WINDOW_OVERLAP"]
        starts = list(range(s, e + 1, max(1, max_lines - overlap))) if e - s + 1 > max_lines else [s]
        for idx, ws in enumerate(starts, 1):
            we = min(e, ws + max_lines - 1)
            name = title if len(starts) == 1 else f"{title} (part {idx}/{len(starts)})"
            ex._emit("readme_section", name, ws, we, category="doc")
            if we == e:
                break
    return out


# ----------------------------------------------------------------------------- public API
def chunk_file(repo_id, commit, path, language, text) -> FileChunkResult:
    """Extract chunks from one file. Never raises for parse problems."""
    if language == "readme":
        return FileChunkResult(chunks=chunk_readme(repo_id, commit, path, text))
    result = FileChunkResult()
    try:
        tree, has_error = parse_bytes(language, text.encode("utf-8"))
    except ParserUnavailable as exc:
        result.note = f"no grammar ({exc}); used file-level fallback"
        result.chunks = _fallback_file_chunks(repo_id, commit, path, language, text)
        return result
    except Exception as exc:  # parser crash must not abort the whole index
        result.note = f"parser error ({exc}); used file-level fallback"
        result.parse_error = True
        result.chunks = _fallback_file_chunks(repo_id, commit, path, language, text)
        return result
    result.parse_error = has_error
    try:
        chunks = _Extractor(repo_id, commit, path, language, text).run(tree.root_node)
    except RecursionError:
        chunks = []
        result.note = "syntax tree too deep; used file-level fallback"
    code_chunks = [c for c in chunks if c.category == "code"]
    if not code_chunks:
        chunks = _fallback_file_chunks(repo_id, commit, path, language, text)
        result.note = result.note or ("syntax errors; used file-level fallback" if has_error else "no symbols found; used file-level fallback")
    # drop exact duplicates (same id)
    seen, unique = set(), []
    for c in chunks:
        if c.chunk_id not in seen:
            seen.add(c.chunk_id)
            unique.append(c)
    result.chunks = unique
    return result


def split_identifier_words(name):
    """validate_password / validatePassword -> 'validate password'."""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", name)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return re.sub(r"[_\W]+", " ", s).strip().lower()


def embedding_text(chunk: dict) -> str:
    """Structured text that is embedded (section 11.1). The original source is stored separately."""
    max_chars = settings.QA["EMBED_MAX_CHARS"]
    sym = chunk["symbol_name"]
    header = [
        f"LANGUAGE: {chunk['language']}",
        f"FILE: {chunk['file_path']}",
        f"SYMBOL: {sym} ({split_identifier_words(sym)})",
        f"TYPE: {chunk['symbol_type']}",
    ]
    if chunk.get("docstring"):
        header.append("DOC: " + chunk["docstring"][:300].replace("\n", " "))
    head = "\n".join(header) + "\nCODE:\n"
    room = max(200, max_chars - len(head))
    return head + chunk["source_text"][:room]
