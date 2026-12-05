"""Django settings. All secrets / environment-specific values come from env vars (FR-22)."""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


def env_bool(name, default=False):
    return os.environ.get(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return int(default)


def env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return float(default)


SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "dev-only-insecure-key-change-me")
DEBUG = env_bool("DJANGO_DEBUG", True)
ALLOWED_HOSTS = [h.strip() for h in os.environ.get("DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost").split(",") if h.strip()]

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "repository_qa",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "data" / "db.sqlite3",
        # indexing runs in a background thread; give SQLite time to release locks
        "OPTIONS": {"timeout": 30},
    }
}

AUTH_PASSWORD_VALIDATORS = []
LANGUAGE_CODE = "en-us"
TIME_ZONE = "Asia/Kolkata"
USE_I18N = False
USE_TZ = True
STATIC_URL = "static/"
DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# ---------------------------------------------------------------- logging (diagnostics)
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)
LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {"std": {"format": "%(asctime)s %(levelname)s %(name)s: %(message)s"}},
    "handlers": {
        "console": {"class": "logging.StreamHandler", "formatter": "std"},
        "file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(LOG_DIR / "app.log"),
            "maxBytes": 2_000_000,
            "backupCount": 3,
            "formatter": "std",
            "encoding": "utf-8",
        },
    },
    "loggers": {"repository_qa": {"handlers": ["console", "file"], "level": "INFO", "propagate": False}},
}

if not DEBUG:
    SESSION_COOKIE_SECURE = env_bool("DJANGO_SECURE_COOKIES", False)
    CSRF_COOKIE_SECURE = env_bool("DJANGO_SECURE_COOKIES", False)

# ---------------------------------------------------------------- application settings
DATA_DIR = Path(os.environ.get("REPOSITORY_DATA_DIR", BASE_DIR / "data" / "repositories")).resolve()
DATA_DIR.mkdir(parents=True, exist_ok=True)

QA = {
    # Gemini (free tier from Google AI Studio is enough for this project)
    "GEMINI_API_KEY": os.environ.get("GEMINI_API_KEY", ""),
    "GEMINI_MODEL": os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite"),
    "GEMINI_TIMEOUT_SECONDS": env_int("GEMINI_TIMEOUT_SECONDS", 45),
    # Embeddings (local, free)
    "EMBEDDING_MODEL": os.environ.get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
    "EMBEDDING_TRUST_REMOTE_CODE": env_bool("EMBEDDING_TRUST_REMOTE_CODE", False),
    "EMBEDDING_MAX_SEQ_LENGTH": env_int("EMBEDDING_MAX_SEQ_LENGTH", 0),  # 0 = model default
    "EMBEDDING_BATCH_SIZE": env_int("EMBEDDING_BATCH_SIZE", 32),
    "EMBED_MAX_CHARS": env_int("EMBED_MAX_CHARS", 1500),
    # Retrieval
    "RETRIEVAL_TOP_K": env_int("RETRIEVAL_TOP_K", 5),
    "RETRIEVAL_CANDIDATES": env_int("RETRIEVAL_CANDIDATES", 25),
    "MIN_DENSE_SCORE": env_float("MIN_DENSE_SCORE", 0.25),
    "HYBRID_ENABLED": env_bool("HYBRID_ENABLED", True),
    # Limits
    "MAX_REPOSITORY_MB": env_int("MAX_REPOSITORY_MB", 100),
    "MAX_SOURCE_FILE_MB": env_float("MAX_SOURCE_FILE_MB", 2),
    "MAX_FILE_LINES": env_int("MAX_FILE_LINES", 8000),
    "MAX_FILE_COUNT": env_int("MAX_FILE_COUNT", 5000),
    "MAX_TOTAL_TEXT_MB": env_int("MAX_TOTAL_TEXT_MB", 50),
    "MAX_CHUNKS": env_int("MAX_CHUNKS", 40000),
    "CLONE_TIMEOUT_SECONDS": env_int("CLONE_TIMEOUT_SECONDS", 180),
    # Chunking policy
    "CLASS_MAX_LINES": env_int("CLASS_MAX_LINES", 60),
    "CHUNK_MAX_LINES": env_int("CHUNK_MAX_LINES", 120),
    "CHUNK_WINDOW_OVERLAP": env_int("CHUNK_WINDOW_OVERLAP", 10),
    "DOCSTRING_MIN_CHARS": env_int("DOCSTRING_MIN_CHARS", 40),
    # Prompt size limits
    "PROMPT_MAX_CHUNK_CHARS": env_int("PROMPT_MAX_CHUNK_CHARS", 5000),
    "PROMPT_MAX_TOTAL_CHARS": env_int("PROMPT_MAX_TOTAL_CHARS", 24000),
    "QUESTION_MAX_CHARS": env_int("QUESTION_MAX_CHARS", 500),
    # Misc
    "GITHUB_TOKEN": os.environ.get("GITHUB_TOKEN", ""),  # optional, free; only raises API rate limit
    "KEEP_CLONED_SOURCE": env_bool("KEEP_CLONED_SOURCE", False),
}
