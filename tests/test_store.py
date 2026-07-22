"""Protocol persistence: atomicity, round-tripping, concurrency and the index.

The store is a directory of JSON files. That is a deliberate choice for v1 — no database
— and it buys simplicity at the cost of having to get four unglamorous things right by
hand:

  * **Atomicity.** A protocol is saved on a debounce while the doctor types. A crash or a
    full disk mid-write must not leave a half-written JSON file where a protocol used to
    be. The fix is write-to-temp-then-rename, and its observable consequence is that no
    temporary file is ever left lying around.
  * **Optimistic concurrency.** `updated_at` doubles as the write token. Two tabs on one
    protocol is a realistic demo accident, and the second save must be refused rather
    than allowed to silently discard the first.
  * **Index consistency.** The history list is served from an index. If it drifts from
    the files on disk, the landing screen shows protocols that no longer exist — or
    hides ones that do.
  * **Staleness.** A card carries the score of the last analysis. Once the protocol is
    edited that score describes older text, and the card has to say so. This is the
    per-tier fresh|stale marker applied to the history list.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from protocol_quality.contracts import (
    SCHEMA_VERSION,
    AnalysisReport,
    CriterionResult,
    Defect,
    Score,
    TierInfo,
)
from webapp.store import (
    INDEX_FILENAME,
    PROTOCOL_FILENAME,
    REPORT_FILENAME,
    ProtocolNotFoundError,
    StaleWriteError,
    Store,
    content_hash,
    now_iso,
)
from tests import real_dictionary


@pytest.fixture()
def store(tmp_path: Path) -> Store:
    return Store(tmp_path)


def files_under(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_file())


def make_report(protocol_id: str, values: dict[str, Any], defects: int = 0) -> AnalysisReport:
    """A minimal but contract-valid report for a set of values.

    Built by hand rather than by running an engine: this suite is about storage, and a
    report produced by whichever stub is plugged in today would couple it to that stub.
    The one thing that must be real is `content_hash`, because staleness is decided by
    comparing it against the store's own hash of the protocol.
    """
    dictionary = real_dictionary()
    definition = next(d for d in dictionary.defects if d.severity == "красный")
    findings = tuple(
        Defect(
            id=f"d-{i}",
            code=definition.code,
            criterion_id=definition.criterion_id,
            severity=definition.severity,
            tier="light",
            message="тестовая находка",
        )
        for i in range(defects)
    )
    hit = {f.criterion_id for f in findings}
    return AnalysisReport(
        schema_version=SCHEMA_VERSION,
        protocol_id=protocol_id,
        dictionary_version=dictionary.schema_version,
        score=Score(total=100, band="good") if not hit else Score(total=65, band="medium"),
        criteria=tuple(
            CriterionResult(
                id=c.id,
                label=c.label,
                weight=c.weight,
                status="defect" if c.id in hit else "norm",
                earned=0 if c.id in hit else c.weight,
                defect_ids=tuple(f.id for f in findings if f.criterion_id == c.id),
            )
            for c in dictionary.criteria
        ),
        defects=findings,
        light=TierInfo(
            engine="test",
            generated_at=now_iso(),
            content_hash=content_hash(values),
            status="fresh",
        ),
    )


# --- Round trip ---------------------------------------------------------------


def test_a_created_protocol_can_be_loaded_back(store: Store) -> None:
    created = store.create_protocol(title="Приём терапевта")
    loaded = store.load_protocol(created.id)

    assert loaded.id == created.id
    assert loaded.title == "Приём терапевта"
    assert loaded.created_at == created.created_at


def test_a_created_protocol_gets_a_default_title(store: Store) -> None:
    """«Создать с нуля» sends no title, and an untitled row in the history list is
    unusable — the specialist has nothing to recognise it by."""
    assert store.create_protocol().title.strip()


def test_a_blank_title_falls_back_to_the_default(store: Store) -> None:
    assert store.create_protocol(title="   ").title.strip()


def test_created_protocols_get_distinct_ids(store: Store) -> None:
    assert len({store.create_protocol().id for _ in range(5)}) == 5


def test_saved_values_survive_a_round_trip(store: Store) -> None:
    """All three value shapes at once — scalar, list and table — because a serialiser
    that flattened one of them would still pass a scalars-only test."""
    created = store.create_protocol()
    values: dict[str, Any] = {
        "complaints_text": "Головная боль в затылочной области.",
        "allergies": ["Пенициллин — крапивница"],
        "medications_list": [
            {"drug": "Периндоприл", "dose": "5 мг", "route": "oral"},
            {"drug": "Индапамид", "dose": "", "route": "oral"},
        ],
    }

    store.save_protocol(created.id, values, created.updated_at)

    assert store.load_protocol(created.id).values == values


def test_saving_advances_the_write_token(store: Store) -> None:
    created = store.create_protocol()
    saved = store.save_protocol(created.id, {"icd10_code": "I10"}, created.updated_at)

    assert saved.updated_at != created.updated_at
    assert store.load_protocol(created.id).updated_at == saved.updated_at


def test_consecutive_saves_work_with_the_returned_token(store: Store) -> None:
    """The autosave loop in the client: save, keep the token you got back, save again.

    If two saves landing in the same microsecond produced an identical token, every
    second keystroke-triggered save in the app would be rejected as stale. The token has
    to be strictly monotonic, not merely "the current time".
    """
    created = store.create_protocol()
    token = created.updated_at

    for code in ("I10", "I11", "I12"):
        saved = store.save_protocol(created.id, {"icd10_code": code}, token)
        assert saved.updated_at > token
        token = saved.updated_at

    assert store.load_protocol(created.id).values == {"icd10_code": "I12"}


def test_loading_an_unknown_protocol_raises(store: Store) -> None:
    with pytest.raises(ProtocolNotFoundError):
        store.load_protocol("p_deadbeef")


def test_an_id_that_could_escape_the_root_is_refused(store: Store) -> None:
    """Ids are interpolated into a filesystem path, so anything outside the safe alphabet
    must resolve to "not found" rather than to a real file somewhere else on the disk."""
    for hostile in ("../../etc/passwd", "..", "a/b", ""):
        with pytest.raises(ProtocolNotFoundError):
            store.load_protocol(hostile)
        assert store.get_report(hostile) is None
        assert store.delete_protocol(hostile) is False


def test_saving_an_unknown_protocol_raises(store: Store) -> None:
    with pytest.raises(ProtocolNotFoundError):
        store.save_protocol("p_deadbeef", {}, now_iso())


# --- Optimistic concurrency ---------------------------------------------------


def test_a_stale_write_token_is_refused(store: Store) -> None:
    created = store.create_protocol()
    store.save_protocol(created.id, {"icd10_code": "I10"}, created.updated_at)

    # A second tab, still holding the token from before that save.
    with pytest.raises(StaleWriteError):
        store.save_protocol(created.id, {"icd10_code": "I50"}, created.updated_at)


def test_a_refused_write_does_not_touch_the_stored_values(store: Store) -> None:
    """The point of refusing is to preserve the other tab's work. A store that raised
    *after* writing would be worse than one that never checked."""
    created = store.create_protocol()
    store.save_protocol(created.id, {"icd10_code": "I10"}, created.updated_at)

    with pytest.raises(StaleWriteError):
        store.save_protocol(created.id, {"icd10_code": "I50"}, created.updated_at)

    assert store.load_protocol(created.id).values == {"icd10_code": "I10"}


def test_the_conflict_carries_the_token_the_client_must_reconcile_against(
    store: Store,
) -> None:
    """"Someone else saved" is not actionable on its own. The current token is what lets
    the client decide whether to reload or to overwrite."""
    created = store.create_protocol()
    saved = store.save_protocol(created.id, {"icd10_code": "I10"}, created.updated_at)

    with pytest.raises(StaleWriteError) as excinfo:
        store.save_protocol(created.id, {"icd10_code": "I50"}, created.updated_at)

    assert excinfo.value.current == saved.updated_at
    assert excinfo.value.expected == created.updated_at


# --- Atomicity ----------------------------------------------------------------


def test_no_temporary_files_are_left_behind(store: Store) -> None:
    """Every file the store leaves on disk must be a JSON document it means to keep.

    A leftover temp file is the visible symptom of a write that was not atomic, and it is
    what turns a directory scan into a source of phantom protocols. The store names its
    temporaries `.tmp-*.json`, so the hidden-file check below is the one that bites.
    """
    created = store.create_protocol()
    token = created.updated_at
    for i in range(5):
        token = store.save_protocol(created.id, {"icd10_code": f"I{i}"}, token).updated_at
    store.save_report(created.id, make_report(created.id, {"icd10_code": "I4"}))

    written = files_under(store.root)

    assert written, "ожидались файлы на диске"
    assert [p for p in written if p.name.startswith(".")] == []
    assert [p for p in written if p.suffix != ".json"] == []


def test_a_stored_protocol_is_readable_after_every_save(store: Store) -> None:
    """Reading back through the public API after each write is the cheapest available
    proof that no save ever published a partial file."""
    created = store.create_protocol()
    token = created.updated_at

    for i in range(5):
        token = store.save_protocol(
            created.id, {"complaints_text": "боль " * (i + 1)}, token
        ).updated_at
        assert store.load_protocol(created.id).updated_at == token


def test_a_corrupt_protocol_file_reads_as_missing_rather_than_crashing(
    store: Store,
) -> None:
    """One truncated file must not take the history page down for every other protocol."""
    created = store.create_protocol()
    (store.root / created.id / PROTOCOL_FILENAME).write_text('{"id": ', encoding="utf-8")

    with pytest.raises(ProtocolNotFoundError):
        store.load_protocol(created.id)


# --- The index ----------------------------------------------------------------


def test_the_index_starts_empty(store: Store) -> None:
    assert store.list_protocols() == []


def test_a_created_protocol_appears_in_the_index(store: Store) -> None:
    created = store.create_protocol(title="Первичный приём")
    cards = store.list_protocols()

    assert [c.id for c in cards] == [created.id]
    assert cards[0].title == "Первичный приём"


def test_a_never_analysed_protocol_has_no_score(store: Store) -> None:
    """`score is None` is what the landing screen renders as «не проверен». Zero would be
    a lie — it is not a bad protocol, it is an unexamined one."""
    store.create_protocol()
    card = store.list_protocols()[0]

    assert card.score is None
    assert card.defect_count == 0
    assert card.stale is False


def test_the_index_tracks_the_write_token(store: Store) -> None:
    created = store.create_protocol()
    saved = store.save_protocol(created.id, {"icd10_code": "I10"}, created.updated_at)

    card = next(c for c in store.list_protocols() if c.id == created.id)
    assert card.updated_at == saved.updated_at


def test_the_index_stays_consistent_across_creates_and_deletes(store: Store) -> None:
    ids = [store.create_protocol(title=f"Протокол {i}").id for i in range(4)]
    assert {c.id for c in store.list_protocols()} == set(ids)

    store.delete_protocol(ids[1])
    store.delete_protocol(ids[3])

    remaining = {ids[0], ids[2]}
    assert {c.id for c in store.list_protocols()} == remaining

    added = store.create_protocol(title="Протокол 5").id
    assert {c.id for c in store.list_protocols()} == remaining | {added}


def test_the_index_survives_a_fresh_store_over_the_same_directory(tmp_path: Path) -> None:
    """The index is state on disk, not state in a process. Restarting the server must not
    lose the history list — which is exactly what happens if it is only held in memory."""
    first = Store(tmp_path)
    created = first.create_protocol(title="Пережить перезапуск")
    first.save_protocol(created.id, {"icd10_code": "I10"}, created.updated_at)

    second = Store(tmp_path)

    assert [c.id for c in second.list_protocols()] == [created.id]
    assert second.load_protocol(created.id).values == {"icd10_code": "I10"}


def test_a_lost_index_is_rebuilt_from_the_protocol_directories(store: Store) -> None:
    """The index is derived data. Losing it must be an inconvenience, never a data loss —
    otherwise one corrupt file empties the specialist's entire history."""
    ids = {store.create_protocol(title=f"Протокол {i}").id for i in range(3)}
    (store.root / INDEX_FILENAME).unlink()

    assert {c.id for c in store.list_protocols()} == ids


def test_a_corrupt_index_is_rebuilt_rather_than_believed(store: Store) -> None:
    ids = {store.create_protocol(title=f"Протокол {i}").id for i in range(3)}
    (store.root / INDEX_FILENAME).write_text("{ not json", encoding="utf-8")

    assert {c.id for c in store.list_protocols()} == ids


def test_rebuild_ignores_directories_that_are_not_protocols(store: Store) -> None:
    kept = store.create_protocol().id
    (store.root / "not-a-protocol!").mkdir()
    (store.root / "p_empty").mkdir()

    assert list(store.rebuild_index()) == [kept]


def test_the_history_list_is_newest_first(store: Store) -> None:
    older = store.create_protocol(title="Старый")
    newer = store.create_protocol(title="Новый")
    # Touching the older one has to move it to the top: the list is ordered by last
    # change, not by creation.
    store.save_protocol(older.id, {"icd10_code": "I10"}, older.updated_at)

    assert [c.id for c in store.list_protocols()] == [older.id, newer.id]


# --- Reports and staleness ----------------------------------------------------


def test_a_report_round_trips(store: Store) -> None:
    created = store.create_protocol()
    values = {"icd10_code": "I10"}
    store.save_protocol(created.id, values, created.updated_at)
    store.save_report(created.id, make_report(created.id, values, defects=2))

    loaded = store.get_report(created.id)

    assert loaded is not None
    assert len(loaded.criteria) == 7
    assert len(loaded.defects) == 2
    assert loaded.light.content_hash == content_hash(values)


def test_a_stored_report_populates_the_card(store: Store) -> None:
    created = store.create_protocol()
    values = {"icd10_code": "I10"}
    store.save_protocol(created.id, values, created.updated_at)
    report = make_report(created.id, values, defects=2)
    store.save_report(created.id, report)

    card = store.list_protocols()[0]

    assert card.score is not None
    assert card.score.total == report.score.total
    assert card.defect_count == 2
    assert card.stale is False


def test_editing_a_protocol_marks_its_card_stale(store: Store) -> None:
    """The failure this whole product exists to prevent, in miniature: a score that keeps
    describing text the user has already changed. The card must say the number is old
    rather than quietly presenting it as current."""
    created = store.create_protocol()
    values = {"icd10_code": "I10"}
    saved = store.save_protocol(created.id, values, created.updated_at)
    store.save_report(created.id, make_report(created.id, values, defects=1))

    assert store.list_protocols()[0].stale is False

    store.save_protocol(created.id, {"icd10_code": "I50"}, saved.updated_at)

    assert store.list_protocols()[0].stale is True


def test_a_report_for_an_unknown_protocol_is_not_stored(store: Store) -> None:
    """`POST /api/analyze` can name a protocol another tab has just deleted. Dropping the
    report is the right outcome; resurrecting a deleted protocol's directory is not."""
    store.save_report("p_deadbeef", make_report("p_deadbeef", {}))

    assert store.get_report("p_deadbeef") is None
    assert store.list_protocols() == []


def test_a_corrupt_report_reads_as_never_analysed(store: Store) -> None:
    created = store.create_protocol()
    store.save_report(created.id, make_report(created.id, {}))
    (store.root / created.id / REPORT_FILENAME).write_text("{", encoding="utf-8")

    assert store.get_report(created.id) is None
    assert store.load_protocol(created.id) is not None


# --- Deletion -----------------------------------------------------------------


def test_deleting_removes_the_protocol_from_disk_and_from_the_index(store: Store) -> None:
    created = store.create_protocol()

    assert store.delete_protocol(created.id) is True
    assert store.list_protocols() == []
    with pytest.raises(ProtocolNotFoundError):
        store.load_protocol(created.id)


def test_deleting_an_unknown_id_is_a_no_op(store: Store) -> None:
    """Idempotent on purpose: DELETE is the one verb a client retries after a timeout,
    and the second attempt must not be an error."""
    kept = store.create_protocol()

    assert store.delete_protocol("p_deadbeef") is False
    assert store.delete_protocol("p_deadbeef") is False
    assert [c.id for c in store.list_protocols()] == [kept.id]


def test_deleting_twice_is_a_no_op(store: Store) -> None:
    created = store.create_protocol()

    assert store.delete_protocol(created.id) is True
    assert store.delete_protocol(created.id) is False
    assert store.list_protocols() == []


def test_deleting_leaves_no_orphaned_files(store: Store) -> None:
    """A protocol owns a directory containing its document and its report. Deleting the
    document but not the report leaves a report that can never be reached and can never
    be cleaned up."""
    created = store.create_protocol()
    store.save_protocol(created.id, {"icd10_code": "I10"}, created.updated_at)
    store.save_report(created.id, make_report(created.id, {"icd10_code": "I10"}))

    store.delete_protocol(created.id)

    assert [p for p in files_under(store.root) if created.id in str(p)] == []


# --- content_hash -------------------------------------------------------------


def test_the_content_hash_ignores_key_order() -> None:
    """Freshness is decided by comparing hashes. If the hash depended on dict ordering, a
    report would flip to stale because of a JSON round trip rather than because of an
    edit."""
    assert content_hash({"a": "1", "b": "2"}) == content_hash({"b": "2", "a": "1"})


def test_the_content_hash_changes_when_the_content_changes() -> None:
    assert content_hash({"a": "1"}) != content_hash({"a": "2"})
    # "never filled in" and "filled in and then cleared" are different documents.
    assert content_hash({}) != content_hash({"a": ""})
