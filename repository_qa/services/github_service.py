"""GitHub URL validation and (optional) metadata lookup via the public REST API."""
import json
import logging
import re
import urllib.error
import urllib.request
from dataclasses import dataclass
from urllib.parse import urlparse

from django.conf import settings

logger = logging.getLogger("repository_qa")

_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,100}$")


class RepositoryValidationError(Exception):
    """User-facing validation error."""


@dataclass
class RepoIdentity:
    owner: str
    name: str

    @property
    def url(self):
        return f"https://github.com/{self.owner}/{self.name}"

    @property
    def slug(self):
        return f"{self.owner}__{self.name}"


def parse_github_url(raw):
    """Validate and normalise a public GitHub HTTPS URL (FR-01, FR-02, section 9.1)."""
    if not raw or not isinstance(raw, str):
        raise RepositoryValidationError("Please enter a GitHub repository URL.")
    raw = raw.strip()
    if len(raw) > 300 or any(c in raw for c in ("\n", "\r", "\x00", " ")):
        raise RepositoryValidationError("The URL contains invalid characters.")
    try:
        parsed = urlparse(raw)
    except ValueError:
        raise RepositoryValidationError("The URL could not be parsed.")
    if parsed.scheme != "https":
        raise RepositoryValidationError("Only https:// GitHub URLs are supported (no local paths, ssh or http).")
    if parsed.username or parsed.password or "@" in parsed.netloc:
        raise RepositoryValidationError("URLs with embedded credentials are not allowed.")
    if (parsed.hostname or "").lower() != "github.com" or parsed.port not in (None, 443):
        raise RepositoryValidationError("Only repositories on github.com are supported.")
    # query string and fragment are stripped, not trusted
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) != 2:
        raise RepositoryValidationError("Use the form https://github.com/OWNER/REPOSITORY.")
    owner, name = parts
    if name.endswith(".git"):
        name = name[:-4]
    for part in (owner, name):
        if part in (".", "..") or not _NAME_RE.match(part):
            raise RepositoryValidationError("The owner or repository name contains invalid characters.")
    return RepoIdentity(owner=owner, name=name)


def fetch_repo_metadata(identity):
    """Best-effort metadata from the GitHub REST API.

    Returns a dict (possibly empty). Never raises: cloning does not require the API, so a rate-limit or
    network problem here only means we have less metadata. A 404 is reported as not found.
    """
    url = f"https://api.github.com/repos/{identity.owner}/{identity.name}"
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "code-repo-qa-assistant"}
    token = settings.QA.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RepositoryValidationError("Repository not found, or it is private. Only public repositories work.")
        if exc.code in (403, 429):
            logger.warning("GitHub API rate limited (retry-after=%s, reset=%s); continuing without metadata.",
                           exc.headers.get("retry-after"), exc.headers.get("x-ratelimit-reset"))
            return {}
        logger.warning("GitHub API HTTP %s; continuing without metadata.", exc.code)
        return {}
    except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
        logger.warning("GitHub API unreachable (%s); continuing without metadata.", exc)
        return {}

    if data.get("private"):
        raise RepositoryValidationError("Private repositories are not supported.")
    lic = (data.get("license") or {}).get("spdx_id") or ""
    return {
        "default_branch": data.get("default_branch") or "",
        "license_spdx": lic if lic != "NOASSERTION" else "",
        "size_kb": data.get("size"),
        "full_name": data.get("full_name") or "",
    }
