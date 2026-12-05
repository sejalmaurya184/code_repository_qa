"""Safe cloning of a public GitHub repository. Repository code is NEVER executed (FR-03, NFR-03)."""
import logging
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from django.conf import settings

from .github_service import RepoIdentity

logger = logging.getLogger("repository_qa")


class RepositoryCloneError(Exception):
    """User-facing clone failure."""


def _git_env():
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"  # never hang on a credentials prompt
    env["GIT_ASKPASS"] = "echo"
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _run_git(args, cwd=None, timeout=60):
    """Run git with a hard timeout; the whole process is killed if it expires."""
    cmd = ["git"] + args
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, env=_git_env(), capture_output=True, text=True, timeout=timeout,
        )
    except FileNotFoundError:
        raise RepositoryCloneError("Git is not installed or not on PATH. Install Git and restart the server.")
    except subprocess.TimeoutExpired:
        raise RepositoryCloneError(f"Git timed out after {timeout} seconds.")
    return proc


def dir_size_bytes(path, skip_git=True):
    total = 0
    for root, dirs, files in os.walk(path):
        if skip_git and ".git" in dirs:
            dirs.remove(".git")
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return total


def clone_repository(identity: RepoIdentity, dest_parent: Path, default_branch=""):
    """Shallow-clone into a fresh directory under ``dest_parent``.

    Returns (source_dir, commit_sha, branch). Raises RepositoryCloneError.
    Hardening: only https allowed, hooks disabled, no submodules, no LFS smudge, timeout enforced.
    """
    dest_parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="clone-", dir=dest_parent))
    source_dir = work / "source"
    timeout = settings.QA["CLONE_TIMEOUT_SECONDS"]
    args = [
        "-c", "protocol.allow=never", "-c", "protocol.https.allow=always",
        "-c", "core.hooksPath=" + os.devnull,
        "-c", "filter.lfs.smudge=", "-c", "filter.lfs.required=false",
        "-c", "core.symlinks=false",
        "clone", "--depth", "1", "--single-branch", "--no-tags", "--no-recurse-submodules",
        identity.url + ".git", str(source_dir),
    ]
    try:
        proc = _run_git(args, timeout=timeout)
        if proc.returncode != 0:
            msg = (proc.stderr or "").strip().splitlines()
            logger.error("git clone failed: %s", "\n".join(msg[-5:]))
            low = (proc.stderr or "").lower()
            if "not found" in low or "repository" in low and "exist" in low:
                raise RepositoryCloneError("Repository not found or not public.")
            if "could not resolve host" in low or "unable to access" in low:
                raise RepositoryCloneError("Network problem while contacting GitHub. Check your internet connection.")
            raise RepositoryCloneError("Git clone failed. See server logs for details.")

        max_mb = settings.QA["MAX_REPOSITORY_MB"]
        size_mb = dir_size_bytes(source_dir) / (1024 * 1024)
        if size_mb > max_mb:
            raise RepositoryCloneError(
                f"Repository is {size_mb:.0f} MB which exceeds the limit of {max_mb} MB (MAX_REPOSITORY_MB)."
            )

        rev = _run_git(["rev-parse", "HEAD"], cwd=source_dir, timeout=30)
        sha = (rev.stdout or "").strip()
        if rev.returncode != 0 or len(sha) != 40:
            raise RepositoryCloneError("Could not determine the commit SHA of the cloned repository.")
        br = _run_git(["rev-parse", "--abbrev-ref", "HEAD"], cwd=source_dir, timeout=30)
        branch = (br.stdout or "").strip() or default_branch
        return source_dir, sha, branch
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise


def safe_resolve(root: Path, rel_path: str) -> Path:
    """Resolve rel_path under root; reject anything that escapes it (path traversal)."""
    root = root.resolve()
    candidate = (root / rel_path).resolve()
    if candidate != root and root not in candidate.parents:
        raise ValueError(f"Path escapes workspace: {rel_path}")
    return candidate


def repository_dir(identity_slug: str) -> Path:
    return safe_resolve(settings.DATA_DIR, identity_slug)


def remove_repository_data(identity_slug: str):
    target = repository_dir(identity_slug)
    if target.exists():
        shutil.rmtree(target)
