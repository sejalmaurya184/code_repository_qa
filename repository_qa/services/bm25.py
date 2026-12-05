"""Tiny dependency-free BM25 for keyword retrieval of identifiers (the 'hybrid' half of search)."""
import math
import re
from collections import Counter

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_STOP = {
    "the", "a", "an", "of", "to", "in", "is", "are", "and", "or", "for", "how", "where", "what", "does", "do",
    "this", "that", "it", "on", "with", "by", "from", "as", "be", "which", "when", "why", "who", "i", "me", "my",
    "can", "we", "code", "function", "file", "repo", "repository", "implemented", "defined", "used", "handled",
}


def _stem(tok):
    """Very light, consistent stemming (applied to both documents and queries): signatures -> signatur."""
    if len(tok) > 4:
        for suf in ("ing", "ed", "es", "s"):
            if tok.endswith(suf) and not tok.endswith("ss") and len(tok) - len(suf) >= 4:
                tok = tok[: -len(suf)]
                break
    if len(tok) > 4 and tok.endswith("e"):
        tok = tok[:-1]
    return tok


def tokenize(text, keep_stop=False):
    """Split identifiers: validatePassword / validate_password -> validate, password (+ the whole identifier)."""
    tokens = []
    for word in _WORD.findall(text):
        low = word.lower()
        pieces = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", word)
        pieces = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", pieces)
        parts = [p.lower() for p in re.split(r"[_\s]+", pieces) if p]
        if len(parts) > 1:
            tokens.append(low)  # keep full identifier for exact matches
        tokens.extend(parts)
    if keep_stop:
        return [_stem(t) for t in tokens]
    return [_stem(t) for t in tokens if t not in _STOP and len(t) > 1]


def chunk_search_text(chunk):
    """Text that BM25 indexes: symbol name weighted x3, path, parent, docstring and code."""
    sym = chunk["symbol_name"]
    path = chunk["file_path"]
    return " ".join([sym, sym, sym, path, chunk.get("parent_symbol", ""), chunk.get("docstring", ""), chunk["source_text"]])


class BM25:
    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.doc_tokens = [tokenize(d) for d in documents]
        self.doc_len = [len(t) for t in self.doc_tokens]
        self.avgdl = (sum(self.doc_len) / len(self.doc_len)) if self.doc_len else 0.0
        self.tf = [Counter(t) for t in self.doc_tokens]
        df = Counter()
        for t in self.tf:
            df.update(t.keys())
        n = len(self.doc_tokens)
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query):
        q = [t for t in tokenize(query) if t in self.idf]
        out = [0.0] * len(self.doc_tokens)
        if not q:
            return out
        for i, tf in enumerate(self.tf):
            dl = self.doc_len[i] or 1
            s = 0.0
            for term in q:
                f = tf.get(term, 0)
                if f:
                    s += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / (self.avgdl or 1)))
            out[i] = s
        return out

    def top(self, query, k):
        sc = self.scores(query)
        order = sorted(range(len(sc)), key=lambda i: sc[i], reverse=True)
        return [(i, sc[i]) for i in order[:k] if sc[i] > 0]
