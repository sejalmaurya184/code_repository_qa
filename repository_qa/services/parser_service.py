"""Tree-sitter language registry and parsing (FR-06, FR-07, section 10.4).

Language-specific extraction rules live in LANG_SPECS. Python, JavaScript/TypeScript and Java are the
"core" (must-work, fully tested) languages; the rest are "best effort" and fall back to file-level
windows when no symbols can be extracted.
"""
import importlib.metadata
import logging
import threading

logger = logging.getLogger("repository_qa")

# language key -> candidate grammar names in the language pack (first one that loads wins)
GRAMMAR_NAMES = {
    "python": ["python"],
    "javascript": ["javascript"],
    "typescript": ["typescript"],
    "tsx": ["tsx", "typescript"],
    "java": ["java"],
    "c": ["c"],
    "cpp": ["cpp"],
    "csharp": ["csharp", "c_sharp"],
    "go": ["go"],
    "rust": ["rust"],
}

CORE_LANGUAGES = {"python", "javascript", "typescript", "tsx", "java"}

_JS_FUNCS = {"function_declaration", "generator_function_declaration", "method_definition"}

LANG_SPECS = {
    "python": dict(functions={"function_definition"}, containers={"class_definition"}, leaves=set()),
    "javascript": dict(functions=_JS_FUNCS, containers={"class_declaration"}, leaves=set(), js_like=True),
    "typescript": dict(functions=_JS_FUNCS, containers={"class_declaration", "abstract_class_declaration", "interface_declaration"},
                       leaves=set(), js_like=True),
    "tsx": dict(functions=_JS_FUNCS, containers={"class_declaration", "abstract_class_declaration", "interface_declaration"},
                leaves=set(), js_like=True),
    "java": dict(functions={"method_declaration", "constructor_declaration"},
                 containers={"class_declaration", "interface_declaration", "enum_declaration", "record_declaration"}, leaves=set()),
    "c": dict(functions={"function_definition"}, containers=set(), leaves={"struct_specifier", "enum_specifier"}),
    "cpp": dict(functions={"function_definition"}, containers={"class_specifier", "struct_specifier"}, leaves={"enum_specifier"}),
    "csharp": dict(functions={"method_declaration", "constructor_declaration"},
                   containers={"class_declaration", "interface_declaration", "struct_declaration", "record_declaration"},
                   leaves={"enum_declaration"}),
    "go": dict(functions={"function_declaration", "method_declaration"}, containers=set(), leaves={"type_declaration"}),
    "rust": dict(functions={"function_item"}, containers={"impl_item", "trait_item"}, leaves={"struct_item", "enum_item"}),
}

_parsers = {}
_lock = threading.Lock()


class ParserUnavailable(Exception):
    pass


def get_parser(language):
    """Return a cached tree-sitter Parser for our language key, or raise ParserUnavailable."""
    with _lock:
        if language in _parsers:
            p = _parsers[language]
            if p is None:
                raise ParserUnavailable(language)
            return p
        try:
            from tree_sitter_language_pack import get_parser as pack_get_parser
        except Exception as exc:  # pragma: no cover - import problem
            _parsers[language] = None
            raise ParserUnavailable(f"tree-sitter-language-pack not importable: {exc}")
        last = None
        for name in GRAMMAR_NAMES.get(language, [language]):
            try:
                parser = pack_get_parser(name)
                _parsers[language] = parser
                return parser
            except Exception as exc:
                last = exc
        logger.warning("No tree-sitter grammar available for %s: %s", language, last)
        _parsers[language] = None
        raise ParserUnavailable(f"{language}: {last}")


def language_available(language):
    try:
        get_parser(language)
        return True
    except ParserUnavailable:
        return False


def parse_bytes(language, source: bytes):
    """Parse source bytes and return (tree, has_error). Tolerates syntax errors."""
    parser = get_parser(language)
    tree = parser.parse(source)
    return tree, bool(tree.root_node.has_error)


def parser_versions():
    versions = {}
    for pkg in ("tree-sitter", "tree-sitter-language-pack"):
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "unknown"
    return versions
