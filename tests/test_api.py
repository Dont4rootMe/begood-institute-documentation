"""The HTTP contract, exercised end to end over a temporary data directory.

Everything here is a statement about the *wire*, because the wire is what the frontend
and the AI team code against. Not one test asserts how many defects a protocol has:
the engines behind `/api/analyze` are stubs this week and real next week, and a suite
that pinned their output would have to be rewritten on the day the product works.

What is pinned instead:
  * `/api/bootstrap` answers the whole first frame in one round trip;
  * a protocol survives create -> save -> analyze -> get without losing a value;
  * a save carrying an out-of-date token is refused with 409 rather than silently
    overwriting whatever the other tab wrote;
  * a report always carries all seven criteria, whatever the engine found;
  * rejections are in Russian, because a doctor reads them.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Iterator

import pytest
from fastapi.testclient import TestClient

from tests import DATA_DIR, FIXTURES_DIR, load_json
from webapp.importers import supported_extensions

CRITERION_IDS = [
    "medications",
    "main_diagnosis",
    "examination",
    "anamnesis",
    "lab",
    "instrumental",
    "complaints",
]


def has_cyrillic(text: str) -> bool:
    return any("Ѐ" <= ch <= "ӿ" for ch in text)


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    """A TestClient over an isolated data directory.

    The committed vocabulary and form schema are copied in so the app finds them wherever
    it looks, while protocols created by a test land in `tmp_path` and never touch the
    developer's own `data/protocols/`.

    `webapp.app` is imported *inside* the fixture, after the environment is set, because
    settings resolved at import time would otherwise capture the real data directory
    before the test could redirect it.
    """
    shutil.copy(DATA_DIR / "dictionary.json", tmp_path / "dictionary.json")
    shutil.copy(DATA_DIR / "form_schema.json", tmp_path / "form_schema.json")

    monkeypatch.setenv("BEGOOD_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("BEGOOD_LIGHT_ENGINE", "stub")
    monkeypatch.setenv("BEGOOD_HEAVY_ENGINE", "stub")
    # Keep the suite offline: the heavy tier now runs the LLM «как исправить» advisor,
    # and no test may reach for a model. Cache-only is the deterministic default here.
    monkeypatch.setenv("BEGOOD_FIX_ADVICE_LLM", "0")

    from webapp.app import create_app

    with TestClient(create_app()) as test_client:
        yield test_client


def create(client: TestClient, title: str | None = None) -> str:
    body: dict[str, Any] = {} if title is None else {"title": title}
    response = client.post("/api/protocols", json=body)
    assert response.status_code == 200, response.text
    return response.json()["id"]


def token_of(client: TestClient, protocol_id: str) -> str:
    return client.get(f"/api/protocols/{protocol_id}").json()["protocol"]["updated_at"]


# --- Bootstrap ----------------------------------------------------------------


def test_bootstrap_returns_everything_the_first_frame_needs(client: TestClient) -> None:
    """One call, not four. The landing screen cannot render until it has the vocabulary,
    the form definition, the history and the list of formats its file picker offers, so
    shipping them separately would put four round trips in front of the first frame."""
    payload = client.get("/api/bootstrap").json()

    assert set(payload) == {
        "dictionary",
        "form_schema",
        "protocols",
        "upload_extensions",
    }
    assert payload["protocols"] == []


def test_bootstrap_advertises_exactly_what_the_registry_can_parse(
    client: TestClient,
) -> None:
    """The client builds its `accept` attribute, its hint text and its rejection message
    from this list. If it disagrees with the registry, the UI starts refusing a format
    the server would have accepted — which is the bug that hardcoding the list in the
    frontend used to guarantee."""
    payload = client.get("/api/bootstrap").json()

    assert payload["upload_extensions"] == list(supported_extensions())
    assert {".csv", ".json", ".xlsx"} <= set(payload["upload_extensions"])


def test_bootstrap_serves_the_committed_dictionary_verbatim(client: TestClient) -> None:
    """Every criterion, status, band and defect reaches the client exactly as committed.

    The `_note*` keys are excluded: they are editorial comments addressed to whoever
    edits `dictionary.json` (how it is generated, the справочник/датасет discrepancy,
    the 59-point gap in the ТЗ) and are deliberately not part of the vocabulary the API
    publishes. Everything that IS vocabulary must match character for character —
    the defect formulations especially, since they are compared as strings.
    """
    committed = {
        key: value
        for key, value in load_json(DATA_DIR / "dictionary.json").items()
        if not key.startswith("_")
    }

    payload = client.get("/api/bootstrap").json()

    assert payload["dictionary"] == committed


def test_bootstrap_serves_the_committed_form_schema_verbatim(client: TestClient) -> None:
    payload = client.get("/api/bootstrap").json()
    assert payload["form_schema"] == load_json(DATA_DIR / "form_schema.json")


def test_bootstrap_lists_created_protocols(client: TestClient) -> None:
    created = {create(client, f"Протокол {i}") for i in range(3)}
    payload = client.get("/api/bootstrap").json()

    assert {p["id"] for p in payload["protocols"]} == created


def test_a_protocol_card_carries_every_key_the_list_renders(client: TestClient) -> None:
    create(client, "Первичный приём")
    card = client.get("/api/protocols").json()["protocols"][0]

    assert set(card) == {"id", "title", "updated_at", "score", "defect_count", "stale"}
    assert card["score"] is None  # never analysed — not "scored zero"
    assert card["defect_count"] == 0
    assert card["stale"] is False


# --- The main round trip ------------------------------------------------------


def test_create_save_analyze_get_round_trip(client: TestClient) -> None:
    protocol_id = create(client, "Морозова Е. В.")
    values = load_json(FIXTURES_DIR / "protocol.example.json")["values"]

    saved = client.put(
        f"/api/protocols/{protocol_id}",
        json={"values": values, "updated_at": token_of(client, protocol_id)},
    )
    assert saved.status_code == 200, saved.text

    analyzed = client.post(
        "/api/analyze",
        json={"protocol_id": protocol_id, "values": values, "tiers": ["light", "heavy"]},
    )
    assert analyzed.status_code == 200, analyzed.text

    detail = client.get(f"/api/protocols/{protocol_id}").json()

    assert detail["protocol"]["values"] == values
    assert detail["protocol"]["title"] == "Морозова Е. В."
    # The report was persisted because `protocol_id` was supplied.
    assert detail["report"] is not None
    assert detail["report"]["protocol_id"] == protocol_id


def test_all_six_field_types_survive_a_save(client: TestClient) -> None:
    """Scalars, a list field and a table field in one payload. A serialiser that
    collapsed `list[str]` into a string would still pass a scalars-only test."""
    protocol_id = create(client)
    values = {
        "protocol_number": "АМБ-2026-004871",
        "icd10": "2026-07-14",
        "sex": "therapist",
        "complaints": "Головная боль в затылочной области.",
        "anamnesis": ["Пенициллин — крапивница", "Пыльца берёзы — ринит"],
        "medications": [
            {"drug": "Периндоприл", "dose": "5 мг", "route": "oral"},
            {"drug": "Индапамид", "dose": "", "route": "oral"},
        ],
    }

    client.put(
        f"/api/protocols/{protocol_id}",
        json={"values": values, "updated_at": token_of(client, protocol_id)},
    )

    assert client.get(f"/api/protocols/{protocol_id}").json()["protocol"]["values"] == values


def test_a_new_protocol_has_no_report(client: TestClient) -> None:
    protocol_id = create(client)
    assert client.get(f"/api/protocols/{protocol_id}").json()["report"] is None


def test_an_unknown_protocol_is_a_404_in_russian(client: TestClient) -> None:
    response = client.get("/api/protocols/p-does-not-exist")

    assert response.status_code == 404
    assert has_cyrillic(response.json()["detail"])


def test_delete_removes_the_protocol_and_is_idempotent(client: TestClient) -> None:
    protocol_id = create(client)

    assert client.delete(f"/api/protocols/{protocol_id}").json() == {"ok": True}
    assert client.get(f"/api/protocols/{protocol_id}").status_code == 404
    # Retried after a timeout — must not become an error.
    assert client.delete(f"/api/protocols/{protocol_id}").json() == {"ok": True}
    assert client.get("/api/protocols").json()["protocols"] == []


# --- Optimistic concurrency ---------------------------------------------------


def test_a_stale_save_is_refused_with_409(client: TestClient) -> None:
    protocol_id = create(client)
    stale_token = token_of(client, protocol_id)

    first = client.put(
        f"/api/protocols/{protocol_id}",
        json={"values": {"icd10": "I10"}, "updated_at": stale_token},
    )
    assert first.status_code == 200

    second = client.put(
        f"/api/protocols/{protocol_id}",
        json={"values": {"icd10": "I50"}, "updated_at": stale_token},
    )

    assert second.status_code == 409
    assert has_cyrillic(second.json()["detail"])


def test_a_refused_save_leaves_the_stored_values_intact(client: TestClient) -> None:
    protocol_id = create(client)
    stale_token = token_of(client, protocol_id)

    client.put(
        f"/api/protocols/{protocol_id}",
        json={"values": {"icd10": "I10"}, "updated_at": stale_token},
    )
    client.put(
        f"/api/protocols/{protocol_id}",
        json={"values": {"icd10": "I50"}, "updated_at": stale_token},
    )

    detail = client.get(f"/api/protocols/{protocol_id}").json()
    assert detail["protocol"]["values"] == {"icd10": "I10"}


def test_the_token_returned_by_a_save_is_immediately_usable(client: TestClient) -> None:
    """The autosave loop: save, keep the token, save again. If this failed, every second
    keystroke-triggered save in the app would 409."""
    protocol_id = create(client)
    token = token_of(client, protocol_id)

    for code in ("I10", "I11", "I12"):
        response = client.put(
            f"/api/protocols/{protocol_id}",
            json={"values": {"icd10": code}, "updated_at": token},
        )
        assert response.status_code == 200, response.text
        token = response.json()["updated_at"]

    assert client.get(f"/api/protocols/{protocol_id}").json()["protocol"]["values"] == {
        "icd10": "I12"
    }


# --- Analysis -----------------------------------------------------------------


def test_a_report_always_carries_all_seven_criteria(client: TestClient) -> None:
    """Whatever the engine found — including nothing at all. An empty green row is
    information ("checked, and it is fine"); a missing row is ambiguous."""
    for values in ({}, load_json(FIXTURES_DIR / "protocol.example.json")["values"]):
        report = client.post(
            "/api/analyze", json={"values": values, "tiers": ["light"]}
        ).json()["report"]

        assert [c["id"] for c in report["criteria"]] == CRITERION_IDS


def test_a_report_scores_within_range_and_lands_in_a_declared_band(
    client: TestClient,
) -> None:
    bands = {b["id"]: b for b in load_json(DATA_DIR / "dictionary.json")["bands"]}

    report = client.post("/api/analyze", json={"values": {}, "tiers": ["light"]}).json()[
        "report"
    ]
    score = report["score"]

    assert 0 <= score["total"] <= 100
    band = bands[score["band"]]
    assert band["min"] <= score["total"] <= band["max"]


def test_the_total_equals_the_sum_of_earned_points(client: TestClient) -> None:
    """The frontend renders this number and never recomputes it, so the server has to
    be internally consistent about it."""
    values = load_json(FIXTURES_DIR / "protocol.example.json")["values"]
    report = client.post(
        "/api/analyze", json={"values": values, "tiers": ["light", "heavy"]}
    ).json()["report"]

    assert report["score"]["total"] == sum(c["earned"] for c in report["criteria"])


_MEDS_WITH_DEFECTS = (
    "Париет по 1 таблетке 2 раза в день, 4 недели.\n"
    "Нексиум 1 раз в день, 4 недели."
)


def test_the_real_solution_deep_tier_uses_the_rag_engine() -> None:
    """«Реальное решение» обещает «правила + RAG + LLM», значит тяжёлый тир этого режима
    должен быть RAG-движком (retrieval из КР/ГРЛС), а не LLM без заземления."""
    from protocol_quality import registry
    from webapp.app import _REAL_ENGINE

    assert _REAL_ENGINE["heavy"] == "rag-heavy"
    assert _REAL_ENGINE["light"] == "light-plus"  # детерминированные модули 1–2 RAG-плана

    heavy = registry.resolve_engine("heavy", override=_REAL_ENGINE["heavy"])
    assert heavy.name == "rag-heavy"
    assert heavy.tier == "heavy"


def test_heavy_analysis_carries_llm_fix_suggestions(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The heavy tier («Проверить») runs the LLM advisor, and its per-defect «как
    исправить» hint reaches the wire on `fix_suggestion`. The advisor is stubbed so the
    test asserts the plumbing, not the model."""
    from dataclasses import replace as dc_replace

    import webapp.app as app_mod

    seen: list[bool] = []

    def fake_annotate(defects, values, dictionary, *, run_llm, **_kw):  # noqa: ANN001
        seen.append(run_llm)
        return [dc_replace(d, fix_suggestion=f"FIX:{d.code}") for d in defects]

    monkeypatch.setattr(app_mod.fix_advice, "annotate", fake_annotate)

    report = client.post(
        "/api/analyze",
        json={"values": {"medications": _MEDS_WITH_DEFECTS}, "tiers": ["light", "heavy"]},
    ).json()["report"]

    assert seen == [True]  # advisor called once, told the heavy tier ran
    assert report["defects"], "the demo therapy must produce at least one defect to tag"
    assert all(d["fix_suggestion"] == f"FIX:{d['code']}" for d in report["defects"])


def test_light_only_analysis_does_not_run_the_advisor(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Per-keystroke light analysis must NOT touch the LLM advisor — no fix hints there."""
    import webapp.app as app_mod

    def forbidden(*_a, **_k):
        raise AssertionError("the advisor must not run for a light-only analysis")

    monkeypatch.setattr(app_mod.fix_advice, "annotate", forbidden)

    report = client.post(
        "/api/analyze",
        json={"values": {"medications": _MEDS_WITH_DEFECTS}, "tiers": ["light"]},
    ).json()["report"]

    assert all(d["fix_suggestion"] is None for d in report["defects"])


def test_every_reported_defect_uses_a_code_from_the_closed_dictionary(
    client: TestClient,
) -> None:
    """The whole premise of the case: the engine may not invent codes."""
    known = {d["code"] for d in load_json(DATA_DIR / "dictionary.json")["defects"]}
    values = load_json(FIXTURES_DIR / "protocol.example.json")["values"]

    report = client.post(
        "/api/analyze", json={"values": values, "tiers": ["light", "heavy"]}
    ).json()["report"]

    for defect in report["defects"]:
        assert defect["code"] in known


def test_criterion_defect_ids_resolve_into_the_flat_defect_list(
    client: TestClient,
) -> None:
    """`defects` is flat *beside* the nested `criteria` so the UI never walks a tree.
    That only works if the join is total in both directions: no dangling id, no
    orphaned defect."""
    values = load_json(FIXTURES_DIR / "protocol.example.json")["values"]
    report = client.post(
        "/api/analyze", json={"values": values, "tiers": ["light", "heavy"]}
    ).json()["report"]

    by_id = {d["id"]: d for d in report["defects"]}
    referenced: set[str] = set()

    for criterion in report["criteria"]:
        for defect_id in criterion["defect_ids"]:
            assert defect_id in by_id, defect_id
            assert by_id[defect_id]["criterion_id"] == criterion["id"]
            referenced.add(defect_id)

    assert referenced == set(by_id)


def test_a_light_only_analysis_leaves_the_heavy_tier_null(client: TestClient) -> None:
    """`tiers.heavy = null` means "the expensive tier has not run", which is different
    from "it ran and found nothing". The UI needs to tell those apart to decide whether
    to offer the «Проверить» button."""
    report = client.post("/api/analyze", json={"values": {}, "tiers": ["light"]}).json()[
        "report"
    ]

    assert report["tiers"]["light"]["status"] in {"fresh", "stale", "error"}
    assert report["tiers"]["heavy"] is None


def test_a_full_analysis_reports_both_tiers(client: TestClient) -> None:
    report = client.post(
        "/api/analyze", json={"values": {}, "tiers": ["light", "heavy"]}
    ).json()["report"]

    assert report["tiers"]["heavy"] is not None
    for tier in ("light", "heavy"):
        assert report["tiers"][tier]["content_hash"]
        assert report["tiers"][tier]["generated_at"]
        assert report["tiers"][tier]["engine"]


def test_analysis_without_a_protocol_id_persists_nothing(client: TestClient) -> None:
    """Unsaved edits must be checkable. The debounced light call runs against values the
    user has not committed yet, and storing a report for them would attach a score to a
    document that does not exist."""
    protocol_id = create(client)

    client.post("/api/analyze", json={"values": {"icd10": "I10"}, "tiers": ["light"]})

    assert client.get(f"/api/protocols/{protocol_id}").json()["report"] is None
    assert client.get("/api/protocols").json()["protocols"][0]["score"] is None


def test_analysis_with_a_protocol_id_updates_the_history_card(client: TestClient) -> None:
    protocol_id = create(client)
    values = load_json(FIXTURES_DIR / "protocol.example.json")["values"]

    client.put(
        f"/api/protocols/{protocol_id}",
        json={"values": values, "updated_at": token_of(client, protocol_id)},
    )
    report = client.post(
        "/api/analyze",
        json={"protocol_id": protocol_id, "values": values, "tiers": ["light", "heavy"]},
    ).json()["report"]

    card = client.get("/api/protocols").json()["protocols"][0]

    assert card["score"] == report["score"]
    assert card["defect_count"] == len(report["defects"])


def test_analysis_for_an_unknown_protocol_is_a_404(client: TestClient) -> None:
    response = client.post(
        "/api/analyze",
        json={"protocol_id": "p-nope", "values": {}, "tiers": ["light"]},
    )
    assert response.status_code == 404


def test_an_empty_tier_list_is_rejected(client: TestClient) -> None:
    """Analysing with no tiers is a caller bug, not a request for an empty report."""
    response = client.post("/api/analyze", json={"values": {}, "tiers": []})
    assert response.status_code == 422


# --- Import -------------------------------------------------------------------


def test_a_json_protocol_can_be_imported(client: TestClient) -> None:
    document = load_json(FIXTURES_DIR / "protocol.example.json")
    payload = json.dumps(document, ensure_ascii=False).encode("utf-8")

    response = client.post(
        "/api/protocols/import",
        files={"file": ("protocol.json", payload, "application/json")},
    )
    assert response.status_code == 200, response.text

    imported = client.get(f"/api/protocols/{response.json()['id']}").json()["protocol"]
    # Сверяем с самой фикстурой, а не с записанным литералом: фикстура пересобирается
    # из датасета, и зашитое значение протухает при каждой пересборке.
    assert imported["values"]["icd10"] == document["values"]["icd10"]
    assert imported["values"]["anamnesis"] == document["values"]["anamnesis"]


def test_an_imported_protocol_gets_a_fresh_id(client: TestClient) -> None:
    """Importing the same file twice must produce two protocols, not overwrite one. The
    id in the uploaded document belongs to whatever system exported it."""
    payload = json.dumps(
        load_json(FIXTURES_DIR / "protocol.example.json"), ensure_ascii=False
    ).encode("utf-8")

    first = client.post(
        "/api/protocols/import",
        files={"file": ("protocol.json", payload, "application/json")},
    ).json()["id"]
    second = client.post(
        "/api/protocols/import",
        files={"file": ("protocol.json", payload, "application/json")},
    ).json()["id"]

    assert first != second
    assert len(client.get("/api/protocols").json()["protocols"]) == 2


def test_an_unsupported_extension_is_rejected_in_russian(client: TestClient) -> None:
    """.docx and PDF are explicitly out of scope for v1, so the refusal has to say so in
    a way the person holding the .docx can act on."""
    response = client.post(
        "/api/protocols/import",
        files={"file": ("протокол.docx", b"PK\x03\x04 not really a docx", "application/octet-stream")},
    )

    assert response.status_code in {400, 415}
    detail = response.json()["detail"]
    assert has_cyrillic(detail)
    assert client.get("/api/protocols").json()["protocols"] == []


def test_malformed_json_is_rejected_in_russian(client: TestClient) -> None:
    response = client.post(
        "/api/protocols/import",
        files={"file": ("protocol.json", b'{"values": ', "application/json")},
    )

    assert response.status_code in {400, 422}
    assert has_cyrillic(response.json()["detail"])


def test_an_oversized_upload_is_rejected(client: TestClient) -> None:
    """An unbounded upload endpoint is a way to fill the disk with one request. The
    exact ceiling is a policy the server owns; that there *is* one is the contract."""
    oversized = b'{"values": {"complaints": "' + b"a" * (20 * 1024 * 1024) + b'"}}'

    response = client.post(
        "/api/protocols/import",
        files={"file": ("protocol.json", oversized, "application/json")},
    )

    assert response.status_code in {400, 413}
    assert has_cyrillic(response.json()["detail"])
    assert client.get("/api/protocols").json()["protocols"] == []


def test_a_partial_import_returns_its_warnings(client: TestClient) -> None:
    """A partial parse is the designed-for outcome, not a failure — but it is only a
    feature if the specialist is told what did not arrive. Logging the warnings
    server-side and returning nothing leaves them with a half-empty form and no
    explanation, which is silent data loss wearing a success message."""
    body = json.dumps(
        {"icd10": "I10", "совершенно неизвестное поле": "значение"}
    ).encode("utf-8")
    response = client.post(
        "/api/protocols/import",
        files={"file": ("p.json", body, "application/json")},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["id"]
    assert any("неизвестное поле" in w.lower() for w in payload["warnings"])


def test_a_clean_import_returns_no_warnings(client: TestClient) -> None:
    body = json.dumps({"icd10": "I10"}).encode("utf-8")
    response = client.post(
        "/api/protocols/import",
        files={"file": ("p.json", body, "application/json")},
    )

    assert response.json()["warnings"] == []


def test_creating_a_blank_protocol_returns_no_warnings(client: TestClient) -> None:
    assert client.post("/api/protocols", json={}).json()["warnings"] == []
