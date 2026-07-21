"""Runtime configuration, read from the environment at call time.

Every setting is exposed as a FUNCTION rather than a module-level constant. A constant
is frozen at import time, which makes the value depend on import order and makes tests
that monkey-patch the environment silently ineffective. A reader function is evaluated
when the value is actually needed, so `BEGOOD_DATA_DIR=/tmp/x` set by a test fixture or
by a shell wrapper is always honoured.

Each reader has a `DEFAULT_*` constant next to it, so the fallback is greppable and
documented in one place. Nothing here has a default that would be a secret — there are
no secrets in this app, and if one is added later it must fail loudly when unset rather
than fall back to something.

Engine selection (`BEGOOD_LIGHT_ENGINE` / `BEGOOD_HEAVY_ENGINE`) is deliberately NOT
read here: `protocol_quality.registry` owns that choice, and duplicating the lookup in
the web layer would create a second source of truth for which engine is running.
"""

from __future__ import annotations

import os
from pathlib import Path

#: Repository root — the parent of the `webapp` package. Everything else is derived
#: from this so a checkout works with no environment set at all.
REPO_ROOT: Path = Path(__file__).resolve().parent.parent

DEFAULT_DATA_DIR: Path = REPO_ROOT / "data"
DEFAULT_DICTIONARY_FILENAME = "dictionary.json"
DEFAULT_FORM_SCHEMA_FILENAME = "form_schema.json"
DEFAULT_PROTOCOLS_DIRNAME = "protocols"
DEFAULT_FRONTEND_DIST: Path = REPO_ROOT / "webapp" / "frontend" / "dist"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000
DEFAULT_MAX_UPLOAD_BYTES = 5 * 1024 * 1024
#: Vite's dev server. In production the SPA is served from this same origin and CORS
#: is not involved at all.
DEFAULT_CORS_ORIGINS: tuple[str, ...] = (
    "http://localhost:5173",
    "http://127.0.0.1:5173",
)


def _path_env(name: str, default: Path) -> Path:
    """Read a path from the environment, expanding `~` and resolving to absolute.

    An empty string is treated as unset: `BEGOOD_DATA_DIR=` in a .env file means "I did
    not configure this", not "use the current directory".
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    return Path(raw).expanduser().resolve()


def _int_env(name: str, default: int) -> int:
    """Read an integer from the environment, falling back on anything unparseable.

    A malformed port must not take the server down: the default is always serviceable.
    """
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def data_dir() -> Path:
    """Root of all on-disk data: dictionary, form schema and stored protocols."""
    return _path_env("BEGOOD_DATA_DIR", DEFAULT_DATA_DIR)


def dictionary_path() -> Path:
    """The closed defect dictionary. Overridable on its own so an alternative
    vocabulary can be pointed at without moving the whole data directory."""
    raw = os.environ.get("BEGOOD_DICTIONARY_PATH", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return data_dir() / DEFAULT_DICTIONARY_FILENAME


def form_schema_path() -> Path:
    """The protocol form definition."""
    raw = os.environ.get("BEGOOD_FORM_SCHEMA_PATH", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return data_dir() / DEFAULT_FORM_SCHEMA_FILENAME


def protocols_dir() -> Path:
    """Directory holding one sub-directory per stored protocol, plus `index.json`."""
    raw = os.environ.get("BEGOOD_PROTOCOLS_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return data_dir() / DEFAULT_PROTOCOLS_DIRNAME


def frontend_dist() -> Path:
    """Built SPA directory (`index.html` + `assets/`). May not exist in dev, where
    Vite serves the frontend itself and proxies `/api` here."""
    return _path_env("BEGOOD_FRONTEND_DIST", DEFAULT_FRONTEND_DIST)


def host() -> str:
    """Bind address. Defaults to loopback: a demo laptop should not expose patient
    documentation to the conference wifi unless asked to."""
    return os.environ.get("BEGOOD_HOST", "").strip() or DEFAULT_HOST


def port() -> int:
    """Bind port."""
    return _int_env("BEGOOD_PORT", DEFAULT_PORT)


def max_upload_bytes() -> int:
    """Hard cap on an imported file. Protects the process from a body large enough to
    exhaust memory before any parser has had a chance to reject it."""
    return _int_env("BEGOOD_MAX_UPLOAD_BYTES", DEFAULT_MAX_UPLOAD_BYTES)


def cors_origins() -> list[str]:
    """Origins allowed to call the API cross-origin, comma-separated in the env."""
    raw = os.environ.get("BEGOOD_CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


__all__ = [
    "DEFAULT_CORS_ORIGINS",
    "DEFAULT_DATA_DIR",
    "DEFAULT_FRONTEND_DIST",
    "DEFAULT_HOST",
    "DEFAULT_MAX_UPLOAD_BYTES",
    "DEFAULT_PORT",
    "REPO_ROOT",
    "cors_origins",
    "data_dir",
    "dictionary_path",
    "form_schema_path",
    "frontend_dist",
    "host",
    "max_upload_bytes",
    "port",
    "protocols_dir",
]
