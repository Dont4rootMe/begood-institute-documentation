"""File-backed persistence for protocols and their analysis reports.

Layout — one directory per protocol, plus a single index:

    data/protocols/
        index.json                  <- every card the history list needs
        p_1a2b3c4d/
            protocol.json
            report.json             <- absent until the protocol has been analysed

The index exists so that listing protocols is ONE file read rather than a directory
walk that opens every protocol on every request. It is derived data: `rebuild_index()`
reconstructs it from the protocol directories, and every read path falls back to a
rebuild when the index is missing or unreadable, so losing it is an inconvenience and
never a data loss.

WHY A CLASS. `Store` is bound to its root directory at construction rather than reading
it from the environment on every call. Persistence is the one part of this app with real
state, and a test — or a second data set — should be able to hold an isolated one
without mutating the process environment. The web layer constructs exactly one, at
startup, from `settings.protocols_dir()`.

WRITES ARE ATOMIC. `_atomic_write` creates its temporary file *inside the destination
directory* (so `os.replace` stays within one filesystem and is therefore atomic),
fsyncs before replacing, and removes the temporary file on any failure. A half-written
protocol.json is the one corruption a demo cannot recover from, so this discipline is
applied to every JSON file this module writes, including the index.

HONEST LIMITS — stated out loud rather than discovered later:

  * There is NO file locking. Two processes writing the same protocol concurrently can
    interleave; the last `os.replace` wins and the other write is lost silently.
  * Within a single writer process the model is last-write-wins, with one guard:
    `save_protocol` performs an optimistic-concurrency check on `updated_at`, so the
    common two-browser-tabs case is REPORTED (`StaleWriteError` -> HTTP 409) instead of
    clobbering. That check is a compare-then-write, not an atomic compare-and-swap, so
    it narrows the race rather than eliminating it.
  * SINGLE NODE only. The index is a local file; running two servers over one data
    directory will produce index drift (recoverable by `rebuild_index`).

For a hackathon with one server process and one specialist at a keyboard, this is
correct. For anything else, this module is the seam where a real database goes.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import secrets
import shutil
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Mapping

from protocol_quality.contracts import SCHEMA_VERSION, AnalysisReport, ProtocolDoc
from webapp.models import ProtocolCard

logger = logging.getLogger(__name__)

PROTOCOL_FILENAME = "protocol.json"
REPORT_FILENAME = "report.json"
INDEX_FILENAME = "index.json"

#: Ids must be safe to interpolate into a filesystem path. Anything outside this
#: alphabet is rejected before it can be joined onto the store root, which is what keeps
#: `GET /api/protocols/..%2f..%2fetc%2fpasswd` from resolving anywhere.
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

#: Generated ids: short enough to read aloud, long enough that a collision needs ~2^16
#: protocols before it is even worth thinking about — and we check for one anyway.
_ID_PREFIX = "p_"
_ID_BYTES = 4


class StoreError(Exception):
    """Base class for every failure this module raises deliberately."""


class ProtocolNotFoundError(StoreError):
    """No protocol with that id exists. The HTTP layer turns this into a 404."""

    def __init__(self, protocol_id: str) -> None:
        super().__init__(f"protocol {protocol_id!r} not found")
        self.protocol_id = protocol_id


class StaleWriteError(StoreError):
    """A save carried an `updated_at` older than the stored one.

    Raised instead of overwriting, so a second tab's save is reported to the user
    (HTTP 409) rather than silently discarding the first tab's work. `current` is the
    token the client must reconcile against.
    """

    def __init__(self, protocol_id: str, expected: str, current: str) -> None:
        super().__init__(
            f"protocol {protocol_id!r} was modified: expected {expected!r}, stored {current!r}"
        )
        self.protocol_id = protocol_id
        self.expected = expected
        self.current = current


# --- Primitives ---------------------------------------------------------------


def now_iso() -> str:
    """Current local time as an aware ISO-8601 string, always with microseconds.

    The precision is not cosmetic and neither is the `timespec`: `updated_at` doubles as
    the optimistic-concurrency token and is compared as a string, so every token must be
    formatted identically. Python omits the microseconds field when it happens to be
    zero, which would make one token in a million sort out of order against its
    neighbours.
    """
    return datetime.now().astimezone().isoformat(timespec="microseconds")


def _after(previous: str) -> str:
    """A timestamp strictly later than `previous`.

    Microseconds make a collision unlikely, not impossible, and a clock that steps
    backwards makes one certain. Either way the consequence is the same: a new token
    equal to the old one means the client's very next save is refused as stale and the
    autosave loop jams. Monotonicity is cheap to guarantee here, so it is guaranteed.
    """
    stamp = datetime.now().astimezone()
    try:
        earlier = datetime.fromisoformat(previous)
    except ValueError:
        return stamp.isoformat(timespec="microseconds")
    if stamp <= earlier:
        stamp = earlier + timedelta(microseconds=1)
    return stamp.isoformat(timespec="microseconds")


def content_hash(values: Mapping[str, Any]) -> str:
    """Stable hash of a protocol's values — the identity of "the text as it stands".

    Canonicalised with sorted keys and no insignificant whitespace so that a hash
    depends on the CONTENT and not on dict ordering or on how the JSON was formatted.
    Comparing a tier's recorded hash to this yields fresh|stale, which is the whole
    mechanism preventing a defect chip from claiming a problem already fixed.
    """
    canonical = json.dumps(values, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _atomic_write(path: Path, data: Any) -> None:
    """Serialise `data` to `path` atomically.

    The temporary file is created in the DESTINATION DIRECTORY, not in the system temp
    directory: `os.replace` is only atomic within a single filesystem, and /tmp is
    routinely a different one. flush + fsync before the replace is what makes the
    durability claim true rather than merely likely — without it the rename can reach
    disk before the bytes do, leaving an empty file after a crash.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=".json")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        # BaseException, not Exception: a KeyboardInterrupt mid-write must not leave a
        # .tmp-* file behind either.
        try:
            tmp_path.unlink()
        except OSError:
            pass
        raise


def _read_json(path: Path) -> Any | None:
    """Read a JSON file, returning None when it is missing, empty or corrupt.

    Corruption is logged and swallowed on purpose: one unreadable report must degrade
    to "this protocol has not been analysed", not to a 500 on the history page.
    """
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        logger.warning("cannot read %s: %s", path, exc)
        return None
    if not raw.strip():
        return None
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        logger.warning("corrupt JSON in %s: %s", path, exc)
        return None


def _valid_id(protocol_id: str) -> bool:
    return bool(_ID_RE.match(protocol_id))


def _default_title() -> str:
    return f"Протокол от {datetime.now().astimezone():%d.%m.%Y}"


# --- Index entries ------------------------------------------------------------
#
# An index entry is INTERNAL — it is not the wire shape. It carries two extra facts
# beyond `ProtocolCard` so that staleness can be answered without opening any protocol
# or report file:
#     content_hash   hash of the protocol's values as currently stored
#     report_hashes  the content hashes each tier of the stored report ran against
# `stale` is then simply "some tier ran against different text than we now hold".


def _report_facts(report: AnalysisReport | None) -> tuple[dict[str, Any] | None, int, list[str]]:
    """Project a report down to the three facts the index keeps about it."""
    if report is None:
        return None, 0, []
    hashes = [report.light.content_hash]
    if report.heavy is not None:
        hashes.append(report.heavy.content_hash)
    return report.score.to_dict(), len(report.defects), hashes


def _entry(doc: ProtocolDoc, report: AnalysisReport | None) -> dict[str, Any]:
    score, defect_count, hashes = _report_facts(report)
    return {
        "id": doc.id,
        "title": doc.title,
        "created_at": doc.created_at,
        "updated_at": doc.updated_at,
        "content_hash": content_hash(doc.values),
        "score": score,
        "defect_count": defect_count,
        "report_hashes": hashes,
    }


def _entry_is_stale(entry: Mapping[str, Any]) -> bool:
    hashes: Iterable[str] = entry.get("report_hashes") or ()
    current = entry.get("content_hash")
    return any(h != current for h in hashes)


def _to_card(entry: Mapping[str, Any]) -> ProtocolCard:
    """Index entry -> the `ProtocolCard` the history list renders."""
    return ProtocolCard(
        id=str(entry["id"]),
        title=str(entry.get("title") or ""),
        updated_at=str(entry.get("updated_at") or ""),
        score=entry.get("score"),
        defect_count=int(entry.get("defect_count") or 0),
        stale=_entry_is_stale(entry),
    )


# --- The store ----------------------------------------------------------------


class Store:
    """Protocols and reports on disk, rooted at one directory.

    Every method is safe to call on a root that does not exist yet; the first write
    creates it. Ids are validated before they touch the filesystem, so a hostile id can
    only ever resolve to "not found".
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)

    # --- Paths ---

    def _protocol_dir(self, protocol_id: str) -> Path:
        return self.root / protocol_id

    def _protocol_path(self, protocol_id: str) -> Path:
        return self._protocol_dir(protocol_id) / PROTOCOL_FILENAME

    def _report_path(self, protocol_id: str) -> Path:
        return self._protocol_dir(protocol_id) / REPORT_FILENAME

    def _index_path(self) -> Path:
        return self.root / INDEX_FILENAME

    def _new_id(self) -> str:
        """A short, url-safe, collision-checked id.

        The check is against the filesystem rather than the index, because the directory
        is the authority: an index that has drifted must never hand out an id that would
        overwrite an existing protocol.
        """
        for _ in range(64):
            candidate = _ID_PREFIX + secrets.token_hex(_ID_BYTES)
            if not self._protocol_dir(candidate).exists():
                return candidate
        # 64 consecutive collisions means something is systematically wrong (a
        # clock-seeded RNG, a read-only mount reporting every path as existing); widen
        # rather than loop forever.
        return _ID_PREFIX + secrets.token_hex(_ID_BYTES * 2)

    # --- Index ---

    def _write_index(self, entries: Mapping[str, dict[str, Any]]) -> None:
        _atomic_write(
            self._index_path(),
            {"schema_version": SCHEMA_VERSION, "protocols": list(entries.values())},
        )

    def _load_index(self) -> dict[str, dict[str, Any]]:
        """Read the index, rebuilding it from disk if it is missing or unusable."""
        raw = _read_json(self._index_path())
        if isinstance(raw, dict) and isinstance(raw.get("protocols"), list):
            entries: dict[str, dict[str, Any]] = {}
            for item in raw["protocols"]:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    entries[item["id"]] = item
            return entries
        return self.rebuild_index()

    def _patch_entry(self, protocol_id: str, patch: Mapping[str, Any]) -> None:
        """Merge `patch` into one index entry and persist the index.

        When the entry is absent (fresh protocol, or index drift) it is reconstructed
        from disk first, so a patch can never create a half-populated card.
        """
        entries = self._load_index()
        entry = entries.get(protocol_id)
        if entry is None:
            try:
                doc = self.load_protocol(protocol_id)
            except ProtocolNotFoundError:
                return
            entry = _entry(doc, self.get_report(protocol_id))
        entries[protocol_id] = {**entry, **patch}
        self._write_index(entries)

    def rebuild_index(self) -> dict[str, dict[str, Any]]:
        """Reconstruct the index by scanning the protocol directories, and persist it.

        This is the recovery path, not the read path: it opens every protocol and every
        report, which is exactly the per-request cost the index exists to avoid.
        """
        entries: dict[str, dict[str, Any]] = {}
        if self.root.is_dir():
            for child in sorted(self.root.iterdir()):
                if not child.is_dir() or not _valid_id(child.name):
                    continue
                raw = _read_json(child / PROTOCOL_FILENAME)
                if not isinstance(raw, dict):
                    continue
                try:
                    doc = ProtocolDoc.from_dict(raw)
                except (KeyError, TypeError, ValueError) as exc:
                    logger.warning("skipping unreadable protocol %s: %s", child.name, exc)
                    continue
                entries[doc.id] = _entry(doc, self.get_report(doc.id))
        self._write_index(entries)
        logger.info("rebuilt protocol index: %d protocol(s)", len(entries))
        return entries

    # --- Protocols ---

    def create_protocol(
        self,
        title: str | None = None,
        values: Mapping[str, Any] | None = None,
    ) -> ProtocolDoc:
        """Create a protocol and return it. `values` seeds an imported document."""
        protocol_id = self._new_id()
        stamp = now_iso()
        doc = ProtocolDoc(
            id=protocol_id,
            title=(title or "").strip() or _default_title(),
            created_at=stamp,
            updated_at=stamp,
            values=dict(values or {}),
        )
        _atomic_write(self._protocol_path(protocol_id), doc.to_dict())
        self._patch_entry(protocol_id, _entry(doc, None))
        return doc

    def load_protocol(self, protocol_id: str) -> ProtocolDoc:
        """Load a protocol, or raise `ProtocolNotFoundError`.

        Raising rather than returning None is deliberate, and it is the opposite of the
        choice `get_report` makes: a protocol that is not there is a 404, whereas a
        report that is not there is the normal state of a document nobody has checked
        yet. The signatures say which is which.

        A file that exists but cannot be parsed is reported as missing, because that is
        what the caller can act on — but the reason is logged rather than lost.
        """
        if not _valid_id(protocol_id):
            raise ProtocolNotFoundError(protocol_id)
        raw = _read_json(self._protocol_path(protocol_id))
        if not isinstance(raw, dict):
            raise ProtocolNotFoundError(protocol_id)
        try:
            return ProtocolDoc.from_dict(raw)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("unreadable protocol %s: %s", protocol_id, exc)
            raise ProtocolNotFoundError(protocol_id) from exc

    def save_protocol(
        self,
        protocol_id: str,
        values: Mapping[str, Any],
        updated_at: str,
        title: str | None = None,
    ) -> ProtocolDoc:
        """Persist edited values under optimistic concurrency.

        `updated_at` is the token the client last received. A mismatch means someone else
        saved in between, and we raise rather than overwrite — a reported conflict is
        recoverable, a silent clobber is not. The check runs before any write, so a
        refused save leaves the stored document byte-for-byte as it was.
        """
        doc = self.load_protocol(protocol_id)
        if doc.updated_at != updated_at:
            raise StaleWriteError(protocol_id, expected=updated_at, current=doc.updated_at)

        doc.values = dict(values)
        if title is not None and title.strip():
            doc.title = title.strip()
        doc.updated_at = _after(doc.updated_at)
        _atomic_write(self._protocol_path(protocol_id), doc.to_dict())
        # Only the protocol changed; the stored report's score and defect count still
        # describe the older text, and updating `content_hash` alone is what flips the
        # card to stale.
        self._patch_entry(
            protocol_id,
            {
                "title": doc.title,
                "updated_at": doc.updated_at,
                "content_hash": content_hash(doc.values),
            },
        )
        return doc

    def list_protocols(self) -> list[ProtocolCard]:
        """Every protocol as a card, newest first.

        One file read. Sorting is by `updated_at` descending, which is a plain string
        comparison because the timestamps are ISO-8601 with a fixed field width —
        lexical order equals chronological order as long as the offset is the same, and
        a mixed-offset tie only reorders two cards in a list.
        """
        cards = [_to_card(entry) for entry in self._load_index().values()]
        cards.sort(key=lambda card: card.updated_at, reverse=True)
        return cards

    def delete_protocol(self, protocol_id: str) -> bool:
        """Remove a protocol and its report. True if something was actually deleted.

        Idempotent: deleting an unknown id is not an error, it is a no-op — the caller's
        intent ("this should not exist") is already satisfied. The whole directory goes,
        so a report can never outlive the protocol it describes.
        """
        if not _valid_id(protocol_id):
            return False
        directory = self._protocol_dir(protocol_id)
        existed = directory.is_dir()
        if existed:
            shutil.rmtree(directory, ignore_errors=True)
        entries = self._load_index()
        if entries.pop(protocol_id, None) is not None or existed:
            self._write_index(entries)
        return existed

    # --- Reports ---

    def save_report(self, protocol_id: str, report: AnalysisReport) -> None:
        """Persist the latest analysis for a protocol and refresh its card.

        A missing protocol is a no-op rather than an error: `POST /api/analyze` can race
        a delete in another tab, and losing a report is not worth failing the analysis
        the user is watching — nor worth resurrecting a deleted protocol's directory.
        """
        if not _valid_id(protocol_id) or not self._protocol_path(protocol_id).is_file():
            logger.info("not storing report for unknown protocol %r", protocol_id)
            return
        _atomic_write(self._report_path(protocol_id), report.to_dict())
        score, defect_count, hashes = _report_facts(report)
        self._patch_entry(
            protocol_id,
            {"score": score, "defect_count": defect_count, "report_hashes": hashes},
        )

    def get_report(self, protocol_id: str) -> AnalysisReport | None:
        """The stored report, or None when there is none or it is unreadable.

        None is an ordinary answer: most protocols have never been analysed. See
        `load_protocol` for why that one raises instead.
        """
        if not _valid_id(protocol_id):
            return None
        raw = _read_json(self._report_path(protocol_id))
        if not isinstance(raw, dict):
            return None
        try:
            return AnalysisReport.from_dict(raw)
        except (KeyError, TypeError, ValueError) as exc:
            logger.warning("unreadable report for %s: %s", protocol_id, exc)
            return None


__all__ = [
    "INDEX_FILENAME",
    "PROTOCOL_FILENAME",
    "REPORT_FILENAME",
    "ProtocolNotFoundError",
    "StaleWriteError",
    "Store",
    "StoreError",
    "content_hash",
    "now_iso",
]
