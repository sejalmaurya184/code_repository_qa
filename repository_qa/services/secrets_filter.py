"""Secret detection / redaction (section 16). Used both when picking files and before sending text to Gemini."""
import fnmatch
import re

SECRET_FILE_PATTERNS = [
    ".env", ".env.*", "*.pem", "*.key", "*.p12", "*.pfx", "*.jks", "*.keystore", "id_rsa", "id_dsa", "id_ecdsa",
    "id_ed25519", "*.ppk", "credentials", "credentials.json", "secrets.*", "*.secret", "*.secrets", ".npmrc",
    ".pypirc", ".netrc", "service-account*.json", "*.kdbx",
]

_REDACTED = "[REDACTED]"

# (compiled regex, replacement)
_PATTERNS = [
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.S), _REDACTED),
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), _REDACTED),  # AWS access key id
    (re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"), _REDACTED),  # Google API key
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b"), _REDACTED),  # GitHub tokens
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{50,}\b"), _REDACTED),
    (re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}\b"), _REDACTED),  # Slack
    (re.compile(r"\bsk_(?:live|test)_[0-9a-zA-Z]{16,}\b"), _REDACTED),  # Stripe
    (re.compile(r"\bsk-[A-Za-z0-9]{32,}\b"), _REDACTED),
    (re.compile(r"eyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}"), _REDACTED),  # JWT
    # key = "long-literal" assignments with a suspicious variable name
    (re.compile(
        r"""(?ix)((?:api[_-]?key|secret|passwd|password|token|auth[_-]?key|private[_-]?key|access[_-]?key)
        ['"]?\s*[:=]\s*['"])([^'"\s]{12,})(['"])"""
    ), r"\1" + _REDACTED + r"\3"),
]


def is_secret_filename(filename):
    low = filename.lower()
    return any(fnmatch.fnmatch(low, pat) for pat in SECRET_FILE_PATTERNS)


def redact_secrets(text):
    for pattern, repl in _PATTERNS:
        text = pattern.sub(repl, text)
    return text
