"""Test package for the protocol quality-control app.

This file is a package marker *and* the one place shared test helpers live. There is
deliberately no `conftest.py`: everything below is a plain function, so a reader can
follow an import instead of hunting for an implicitly injected fixture.

The suites test PURE FUNCTIONS AND CONTRACTS ONLY. None of them asserts "this protocol
yields N defects" — the stub engines that would satisfy such a test are due to be
replaced by real ones, and a suite coupled to their heuristics would have to be
rewritten on the day the real engine lands. What is tested instead is the shape of the
boundary: path resolution, score arithmetic, dictionary validity, storage atomicity and
the HTTP contract.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from protocol_quality.contracts import Dictionary

#: Repository root — `tests/` sits directly beneath it.
REPO_ROOT = Path(__file__).resolve().parent.parent

#: Committed data: the dictionary, the form schema and the contract fixtures.
DATA_DIR = REPO_ROOT / "data"

FIXTURES_DIR = DATA_DIR / "fixtures"


def load_json(path: Path) -> Any:
    """Read a UTF-8 JSON document. Explicit encoding because every payload in this
    project is Cyrillic and a Windows default of cp1251 would corrupt it silently."""
    return json.loads(path.read_text(encoding="utf-8"))


def real_dictionary_raw() -> dict[str, Any]:
    """The shipped `data/dictionary.json`, as raw JSON.

    Suites that need to synthesise a *broken* dictionary start from this and mutate a
    copy, so the only difference from a valid document is the defect under test.
    """
    return load_json(DATA_DIR / "dictionary.json")


def real_dictionary() -> Dictionary:
    """The shipped dictionary parsed into contract objects.

    Built through `Dictionary.from_dict` rather than the loader module, so scoring tests
    depend on the contracts alone and do not fail for a reason that belongs to the
    dictionary loader's own suite.
    """
    return Dictionary.from_dict(real_dictionary_raw())


def example_protocol_values() -> dict[str, Any]:
    """`values` from the committed example protocol — a realistic, fully populated
    document covering all six field types."""
    return dict(load_json(FIXTURES_DIR / "protocol.example.json")["values"])


__all__ = [
    "DATA_DIR",
    "FIXTURES_DIR",
    "REPO_ROOT",
    "example_protocol_values",
    "load_json",
    "real_dictionary",
    "real_dictionary_raw",
]
