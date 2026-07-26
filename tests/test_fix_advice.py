"""LLM «как исправить» комментарии: контракт дефекта и пост-обработка `fix_advice`.

Тесты не ходят в сеть: LLM представлен фейковым клиентом с методом `json(...)`.
"""

from __future__ import annotations

from pathlib import Path

from protocol_quality.contracts import Anchor, Defect


def _defect(**over: object) -> Defect:
    base: dict[str, object] = dict(
        id="l-d29-abc12345",
        code="D29",
        criterion_id="medications",
        severity="жёлтый",
        tier="light",
        message="назначение указано только торговым наименованием: Париет",
        anchor=Anchor(field_id="medications", start=0, end=6, quote="Париет"),
    )
    base.update(over)
    return Defect(**base)  # type: ignore[arg-type]


def test_defect_round_trips_fix_suggestion() -> None:
    d = _defect(fix_suggestion="Укажите МНН в скобках: Париет (рабепразол).")
    back = Defect.from_dict(d.to_dict())
    assert back.fix_suggestion == "Укажите МНН в скобках: Париет (рабепразол)."
    assert back == d


def test_defect_fix_suggestion_defaults_to_none_for_legacy_reports() -> None:
    """A report persisted before this field existed has no `fix_suggestion` key."""
    legacy = {
        "id": "x",
        "code": "D29",
        "criterion_id": "medications",
        "severity": "жёлтый",
        "tier": "light",
        "message": "m",
        "anchor": None,
        "data": {},
    }
    assert Defect.from_dict(legacy).fix_suggestion is None


# --- The advisor -------------------------------------------------------------

from protocol_quality.dictionary import load_dictionary
from protocol_quality.heavy.fix_advice import FixCache, attach_fix_suggestions

_DICT = load_dictionary(Path("data/dictionary.json"))
_MEDS = "Париет по 1 таблетке 2 раза в день, 4 недели.\nНексиум 1 раз в день, 4 недели."


class FakeClient:
    """Stands in for `heavy.llm_client.Client` — records prompts, returns canned recs."""

    def __init__(self, replies: dict[str, str]) -> None:
        self.replies = replies
        self.calls: list[dict[str, object]] = []

    def json(self, prompt, schema, **kwargs):  # noqa: ANN001
        self.calls.append({"prompt": prompt, "schema": schema, "kwargs": kwargs})
        recs = [{"id": did, "рекомендация": txt} for did, txt in self.replies.items()]
        return {"рекомендации": recs}, 12.3


def test_attach_fills_fix_suggestion_from_the_client() -> None:
    d = _defect(id="l-d29-1")
    client = FakeClient({"l-d29-1": "Укажите МНН в скобках: Париет (рабепразол)."})
    out = attach_fix_suggestions([d], {"medications": _MEDS}, _DICT, client=client, cache=FixCache())

    assert out[0].fix_suggestion == "Укажите МНН в скобках: Париет (рабепразол)."
    assert len(client.calls) == 1  # ONE batched call, not one per defect


def test_cache_hit_skips_the_client_entirely() -> None:
    d = _defect(id="l-d29-1")
    cache = FixCache()
    cache.set(d, "из кэша")
    client = FakeClient({"l-d29-1": "новое"})
    out = attach_fix_suggestions([d], {"medications": _MEDS}, _DICT, client=client, cache=cache)

    assert out[0].fix_suggestion == "из кэша"
    assert client.calls == []  # nothing asked of the model


def test_no_client_and_cold_cache_leaves_fix_suggestion_none() -> None:
    d = _defect(id="l-d29-1")
    out = attach_fix_suggestions([d], {"medications": _MEDS}, _DICT, client=None, cache=FixCache())
    assert out[0].fix_suggestion is None


def test_cache_persists_to_disk_and_reloads(tmp_path: Path) -> None:
    path = tmp_path / "fix_cache.json"
    d = _defect(id="l-d29-1")
    client = FakeClient({"l-d29-1": "совет"})
    attach_fix_suggestions(
        [d], {"medications": _MEDS}, _DICT, client=client, cache=FixCache(path)
    )
    # A fresh cache from the same file serves the answer with no client.
    reloaded = FixCache(path)
    out = attach_fix_suggestions([d], {"medications": _MEDS}, _DICT, client=None, cache=reloaded)
    assert out[0].fix_suggestion == "совет"


def test_a_suggestion_that_only_echoes_the_flagged_word_is_dropped() -> None:
    """«Подсказка: вертиго» под дефектом про обрезанное слово «вертиго» бесполезна —
    модель просто повторила флаг. Такой эхо-ответ гасится: лучше пусто, чем шум."""
    d = _defect(
        id="l-d61-1",
        code="D61",
        criterion_id="complaints",
        message="слова обрезаны до основы, флексия потеряна: «вертиго», «С.» — всего 2",
        anchor=Anchor(field_id="complaints", start=0, end=7, quote="вертиго"),
    )
    client = FakeClient({"l-d61-1": "вертиго"})
    out = attach_fix_suggestions([d], {"complaints": "… вертиго нет …"}, _DICT, client=client, cache=FixCache())
    assert out[0].fix_suggestion is None


def test_a_real_expansion_is_not_mistaken_for_an_echo() -> None:
    d = _defect(
        id="l-d39-1",
        code="D39",
        criterion_id="examination",
        message="слова обрезаны до основы, флексия потеряна: «ПЖК» — всего 1",
        anchor=Anchor(field_id="examination", start=0, end=3, quote="ПЖК"),
    )
    client = FakeClient({"l-d39-1": "подкожно-жировая клетчатка"})
    out = attach_fix_suggestions([d], {"examination": "… ПЖК развита …"}, _DICT, client=client, cache=FixCache())
    assert out[0].fix_suggestion == "подкожно-жировая клетчатка"


def test_prompt_carries_the_inn_hint_for_a_trade_name_defect() -> None:
    """A D29 fix must be specific — the prompt must offer «Париет → рабепразол»."""
    d = _defect(id="l-d29-1")
    client = FakeClient({"l-d29-1": "ok"})
    attach_fix_suggestions([d], {"medications": _MEDS}, _DICT, client=client, cache=FixCache())
    prompt = str(client.calls[0]["prompt"])
    assert "рабепразол" in prompt.lower()


# --- annotate(): the lazy-session wrapper the webapp calls ---------------------

from protocol_quality.heavy.fix_advice import annotate


def test_annotate_serves_a_warm_cache_without_touching_a_model() -> None:
    """With the demo cache pre-warmed there are no misses, so no session is opened even
    though run_llm=True — this is what makes the pitch demo bulletproof and offline-safe."""
    d = _defect(id="l-d29-1")
    cache = FixCache()
    cache.set(d, "совет из прогретого кэша")
    out = annotate([d], {"medications": _MEDS}, _DICT, run_llm=True, cache=cache)
    assert out[0].fix_suggestion == "совет из прогретого кэша"


def test_annotate_skips_the_advisor_when_heavy_did_not_run() -> None:
    d = _defect(id="l-d29-1")
    out = annotate([d], {"medications": _MEDS}, _DICT, run_llm=False, cache=FixCache())
    assert out[0].fix_suggestion is None


def test_annotate_uses_an_injected_client_for_misses() -> None:
    d = _defect(id="l-d29-1")
    client = FakeClient({"l-d29-1": "живой совет"})
    out = annotate(
        [d], {"medications": _MEDS}, _DICT, run_llm=True, cache=FixCache(), client=client
    )
    assert out[0].fix_suggestion == "живой совет"
