"""Детекторы RAG-плана: модули 1–4 и композитные движки.

Тесты проверяют КОНТРАКТ и ПОЛИТИКУ (закрытый словарь, шлюз пустоты, детерминизм,
разведение дублей), а не «N дефектов на протоколе» — качество меряется на базовом
датасете отдельно. Индекс и LLM подменяются синтетикой/фейком, чтобы CI шёл без Ollama.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pytest

from protocol_quality.contracts import Defect, Dictionary, ProtocolDoc
from protocol_quality.dictionary import load_dictionary
from protocol_quality.rag.bm25 import BM25, tokenize
from protocol_quality.rag.cr_rules import CrRulesCheck
from protocol_quality.rag.grls_rag import GrlsRagEngine
from protocol_quality.rag.index import Index
from protocol_quality.rag.retrieve import Retriever
from protocol_quality.rag.schema import Chunk
from protocol_quality.rag.standard_rules import StandardRulesCheck

REPO_ROOT = Path(__file__).resolve().parents[1]
STAMP = "2026-07-23T00:00:00Z"


@pytest.fixture(scope="module")
def dictionary() -> Dictionary:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return load_dictionary(REPO_ROOT / "data" / "dictionary.json")


def _doc(**values) -> ProtocolDoc:
    return ProtocolDoc(id="t", title="t", created_at=STAMP, updated_at=STAMP, values=values)


def _codes(defects: list[Defect]) -> set[str]:
    return {d.code for d in defects}


def _assert_closed_vocab(defects: list[Defect], dictionary: Dictionary) -> None:
    legal = {d.code for d in dictionary.defects}
    for d in defects:
        assert d.code in legal, f"код {d.code} вне закрытого словаря"
        definition = next(x for x in dictionary.defects if x.code == d.code)
        assert d.criterion_id == definition.criterion_id
        assert d.severity == definition.severity


# --- Модуль 1: standard_rules -------------------------------------------------


def test_standard_oncomarkers_trigger_d52(dictionary: Dictionary) -> None:
    check = StandardRulesCheck()
    defects = check.run(_doc(lab="Общий анализ крови; онкомаркеры СА 19-9, РЭА"), dictionary)
    assert "D52" in _codes(defects)
    _assert_closed_vocab(defects, dictionary)


def test_standard_off_profile_only_is_red_d54(dictionary: Dictionary) -> None:
    """Только непрофильное, без ЭГДС → всё необоснованно (красный D54)."""
    defects = StandardRulesCheck().run(_doc(instrumental="УЗИ щитовидной железы"), dictionary)
    assert "D54" in _codes(defects)
    assert "D57" not in _codes(defects)


def test_standard_off_profile_alongside_egds_is_yellow_d57(dictionary: Dictionary) -> None:
    defects = StandardRulesCheck().run(
        _doc(instrumental="ЭГДС с биопсией; УЗИ щитовидной железы"), dictionary
    )
    assert "D57" in _codes(defects)
    assert "D54" not in _codes(defects)


def test_standard_does_not_emit_presence_owned_codes(dictionary: Dictionary) -> None:
    """D48/D53 — дефекты пустого раздела (владеет presence). Модуль их НЕ трогает."""
    # Непустые, но без ядра разделы: модуль не должен подменять presence.
    defects = StandardRulesCheck().run(
        _doc(lab="Общий анализ крови", instrumental="ЭГДС с биопсией"), dictionary
    )
    assert _codes(defects).isdisjoint({"D48", "D51", "D53", "D56"})


def test_standard_empty_sections_stay_silent(dictionary: Dictionary) -> None:
    """Пустой раздел — забота presence; модуль молчит через шлюз."""
    gate = lambda criterion, text: not text.strip()  # noqa: E731
    defects = StandardRulesCheck(is_absent=gate).run(_doc(lab="", instrumental="", medications=""), dictionary)
    assert defects == []


def test_standard_incomplete_eradication_d16(dictionary: Dictionary) -> None:
    # Два антибактериальных без ИПП — однозначно эрадикация без кислотосупрессии.
    defects = StandardRulesCheck().run(
        _doc(medications="Амоксициллин 1000 мг 2 раза; Кларитромицин 500 мг 2 раза 14 дней"),
        dictionary,
    )
    assert "D16" in _codes(defects)


def test_standard_single_antibiotic_does_not_trigger_d16(dictionary: Dictionary) -> None:
    """Один антибиотик — не признак эрадикации, D16 не ставим (иначе шквал ложных)."""
    defects = StandardRulesCheck().run(
        _doc(medications="Омепразол 20 мг; Амоксициллин 1000 мг 2 раза в день 14 дней"),
        dictionary,
    )
    assert "D16" not in _codes(defects)


def test_standard_complete_triple_therapy_no_d16(dictionary: Dictionary) -> None:
    """Дексилант (ИПП, но вне короткого списка) + 2 антибиотика — полная схема, без D16."""
    defects = StandardRulesCheck().run(
        _doc(medications=(
            "Декслансопразол (Дексилант) 30 мг; Амоксициллин 1000 мг 2 раза; "
            "Кларитромицин 500 мг 2 раза 14 дней"
        )),
        dictionary,
    )
    assert "D16" not in _codes(defects)


def test_standard_pediatric_contraindication_d18(dictionary: Dictionary) -> None:
    defects = StandardRulesCheck().run(
        _doc(age="3", medications="Омепразол 10 мг 1 раз в день"), dictionary
    )
    assert "D18" in _codes(defects)  # ИПП разрешён с 12 лет


def test_standard_is_deterministic(dictionary: Dictionary) -> None:
    doc = _doc(lab="ОАК; онкомаркеры РЭА", instrumental="ЭГДС; УЗИ щитовидной")
    first = StandardRulesCheck().run(doc, dictionary)
    second = StandardRulesCheck().run(doc, dictionary)
    assert [d.id for d in first] == [d.id for d in second]


# --- Модуль 2: cr_rules -------------------------------------------------------


def test_cr_rules_diagnosis_without_course_triggers_d04(dictionary: Dictionary) -> None:
    defects = CrRulesCheck().run(_doc(main_diagnosis="Хронический гастрит."), dictionary)
    assert "D04" in _codes(defects)
    _assert_closed_vocab(defects, dictionary)


def test_cr_rules_diagnosis_with_course_is_clean(dictionary: Dictionary) -> None:
    defects = CrRulesCheck().run(
        _doc(main_diagnosis="Хронический гастрит, в стадии обострения."), dictionary
    )
    assert "D04" not in _codes(defects)


def test_cr_rules_empty_diagnosis_silent(dictionary: Dictionary) -> None:
    gate = lambda criterion, text: not text.strip()  # noqa: E731
    assert CrRulesCheck(is_absent=gate).run(_doc(main_diagnosis=""), dictionary) == []


# --- Модуль 3: grls_rag (синтетический индекс, без сети) ----------------------


def _grls_index() -> Index:
    chunks = [
        Chunk(id="om#0", doc_id="omeprazol", doc_type="грлс", section="Взаимодействие",
              population="any", drug="омепразол",
              text=("Одновременный прием препарата Омепразол с эрлотинибом или "
                    "позаконазолом противопоказан.")),
        Chunk(id="om#1", doc_id="omeprazol", doc_type="грлс", section="Противопоказания",
              population="any", drug="омепразол",
              text="Противопоказания: детский возраст до 2 лет; повышенная чувствительность."),
        Chunk(id="om#2", doc_id="omeprazol", doc_type="грлс", section="Взаимодействие",
              population="any", drug="омепразол",
              text=("Взаимодействие с клопидогрелом: клиническая значимость этого "
                    "взаимодействия не ясна.")),
        Chunk(id="om#3", doc_id="omeprazol", doc_type="грлс", section="Показания",
              population="any", drug="омепразол",
              text="Показания: гастрит, язвенная болезнь, рефлюкс-эзофагит, эрадикация H. pylori."),
    ]
    vectors = np.zeros((len(chunks), 4), dtype=np.float32)
    return Index(vectors=vectors, chunks=chunks, bm25=BM25([tokenize(c.text) for c in chunks]))


def _grls_engine() -> GrlsRagEngine:
    return GrlsRagEngine(retriever=Retriever(_grls_index()))


def test_grls_flags_contraindicated_combination_d13(dictionary: Dictionary) -> None:
    defects = _grls_engine().analyze(
        _doc(medications="Омепразол 20 мг; Эрлотиниб 150 мг в день"), dictionary
    )
    assert "D13" in _codes(defects)
    assert any(d.data.get("citation") for d in defects if d.code == "D13")
    _assert_closed_vocab(defects, dictionary)


def test_grls_silent_on_merely_monitored_combination(dictionary: Dictionary) -> None:
    """Омепразол+клопидогрел — «значимость не ясна», НЕ противопоказано → без D13 (§10)."""
    defects = _grls_engine().analyze(
        _doc(medications="Омепразол 20 мг; Клопидогрел 75 мг"), dictionary
    )
    assert "D13" not in _codes(defects)


def test_grls_defers_pediatric_d18_to_standard_rules(dictionary: Dictionary) -> None:
    """Омепразол — препарат с зашитым порогом в модуле 1, поэтому педиатрический D18 отдаём
    ему, а не дублируем здесь (иначе D18 задваивается light+heavy)."""
    defects = _grls_engine().analyze(
        _doc(age="1", medications="Омепразол 10 мг"), dictionary
    )
    assert "D18" not in _codes(defects)


def test_grls_unknown_drug_is_a_miss_not_an_accusation(dictionary: Dictionary) -> None:
    """Препарата нет в корпусе → пропуск, а не ложное обвинение (§10)."""
    defects = _grls_engine().analyze(
        _doc(medications="Рабепразол 20 мг; Эрлотиниб 150 мг"), dictionary
    )
    assert defects == []


def test_grls_normal_ppi_for_gastritis_is_clean(dictionary: Dictionary) -> None:
    defects = _grls_engine().analyze(
        _doc(age="45", icd10="K29.5", main_diagnosis="Хронический гастрит",
             medications="Омепразол 20 мг 1 раз в день 4 недели"),
        dictionary,
    )
    assert defects == []


def test_grls_clinical_dangerous_pairs_d13(dictionary: Dictionary) -> None:
    """Клинические опасные пары ловятся БЕЗ корпуса ГРЛС (робастное правило пар)."""
    eng = _grls_engine()
    for meds in ("Домперидон (Мотилиум) 10 мг; Итоприд (Ганатон) 50 мг",
                 "Диклофенак 50 мг; Варфарин 5 мг",
                 "Кларитромицин 500 мг; Симвастатин 20 мг"):
        assert "D13" in _codes(eng.analyze(_doc(medications=meds), dictionary)), meds


def test_grls_safe_combination_no_d13(dictionary: Dictionary) -> None:
    eng = _grls_engine()
    defects = eng.analyze(_doc(medications="Омепразол 20 мг; Ребамипид 100 мг"), dictionary)
    assert "D13" not in _codes(defects)


# --- Сокращения в разделах (D50 лаб, D05 диагноз) -----------------------------


def _section_abbrev(dictionary: Dictionary, **values):
    from protocol_quality.rag.cr_rules import SectionAbbrevCheck

    return {d.code for d in SectionAbbrevCheck().run(_doc(**values), dictionary)}


def test_section_abbrev_lab_d50(dictionary: Dictionary) -> None:
    codes = _section_abbrev(dictionary, lab="ОАК; иссл. кала на скрытую кровь")
    assert "D50" in codes  # усечение «иссл.»


def test_section_abbrev_diagnosis_d05(dictionary: Dictionary) -> None:
    codes = _section_abbrev(dictionary, main_diagnosis="Хр. гастрит, обострение")
    assert "D05" in codes  # усечение «Хр.»


def test_section_abbrev_ignores_standard_initialisms(dictionary: Dictionary) -> None:
    """ОАК/ЭГДС/УЗИ — стандартная запись, не сокращения-усечения → не фолсим."""
    assert _section_abbrev(dictionary, lab="Общий анализ крови развёрнутый") == set()


def test_section_abbrev_does_not_touch_prose_anamnesis(dictionary: Dictionary) -> None:
    """Анамнез намеренно вне охвата: точки конца предложений ловились бы как усечения."""
    codes = _section_abbrev(dictionary, anamnesis="Болен около месяца. Лечился дома.")
    assert "D45" not in codes and codes == set()


# --- Модуль 4: clinical_rag (фейковый клиент, без сети) -----------------------


class _FakeClient:
    """Отдаёт заранее заданные ответы судьи по ключевому слову в промпте."""

    def __init__(self, answers: dict[str, dict]) -> None:
        self.answers = answers
        self.model = "fake"

    def embed(self, inputs, **kw):
        items = [inputs] if isinstance(inputs, str) else list(inputs)
        return [[0.0, 0.0, 0.0, 0.0] for _ in items]

    def json(self, prompt, schema, **kw):
        for key, answer in self.answers.items():
            if key in prompt:
                return answer, 1.0
        return {"оценка": "обоснован", "уверенность": "высокая", "цитата_протокола": ""}, 1.0


def _kr_index() -> Index:
    chunks = [
        Chunk(id="kr#0", doc_id="kr", doc_type="кр", section="Диагностика",
              population="adults", drug="",
              text="Диагноз гастрита — морфологический, основан на гистологии и тесте на H. pylori."),
        Chunk(id="kr#1", doc_id="kr", doc_type="кр", section="Жалобы", population="adults",
              drug="",
              text="Жалобы детализируют: локализация, характер, связь с приёмом пищи, длительность."),
    ]
    vectors = np.zeros((len(chunks), 4), dtype=np.float32)
    return Index(vectors=vectors, chunks=chunks, bm25=BM25([tokenize(c.text) for c in chunks]))


def _clinical_engine():
    from protocol_quality.rag.clinical_rag import ClinicalRagEngine

    # Ретривер с фейковым эмбеддером — плотный канал не ходит в сеть; ранжирует BM25.
    retriever = Retriever(_kr_index(), client=_FakeClient({}))
    return ClinicalRagEngine(_retriever=retriever)


def test_clinical_fires_d02_only_at_high_confidence(dictionary: Dictionary) -> None:
    """D02 (красный) выпускается лишь при ВЫСОКОЙ уверенности; средняя — отсекается (§10)."""
    from protocol_quality.rag.clinical_rag import DIAGNOSIS

    eng = _clinical_engine()
    eng.targets = (DIAGNOSIS,)
    doc = _doc(main_diagnosis="Хронический гастрит", complaints="боль в колене", age="40")

    high = eng.analyze_with_client(
        doc, dictionary,
        _FakeClient({"Основной диагноз": {"оценка": "не обоснован", "уверенность": "высокая",
                                          "цитата_протокола": "Хронический гастрит"}}),
    )
    assert "D02" in _codes(high)
    assert all(d.data.get("suspicion") for d in high)  # подаётся как подозрение

    low = eng.analyze_with_client(
        doc, dictionary,
        _FakeClient({"Основной диагноз": {"оценка": "не обоснован", "уверенность": "средняя",
                                          "цитата_протокола": "Хронический гастрит"}}),
    )
    assert "D02" not in _codes(low)  # средняя < высокая → не выпускаем


def test_clinical_partial_justification_is_d10(dictionary: Dictionary) -> None:
    from protocol_quality.rag.clinical_rag import DIAGNOSIS

    eng = _clinical_engine()
    eng.targets = (DIAGNOSIS,)
    defects = eng.analyze_with_client(
        _doc(main_diagnosis="Хронический гастрит", age="40"), dictionary,
        _FakeClient({"Основной диагноз": {"оценка": "частично", "уверенность": "средняя",
                                          "цитата_протокола": "Хронический гастрит"}}),
    )
    assert "D10" in _codes(defects)
    _assert_closed_vocab(defects, dictionary)


def test_clinical_clean_diagnosis_no_defect(dictionary: Dictionary) -> None:
    from protocol_quality.rag.clinical_rag import DIAGNOSIS

    eng = _clinical_engine()
    eng.targets = (DIAGNOSIS,)
    defects = eng.analyze_with_client(
        _doc(main_diagnosis="Хронический гастрит", age="40"), dictionary,
        _FakeClient({"Основной диагноз": {"оценка": "обоснован", "уверенность": "высокая",
                                          "цитата_протокола": ""}}),
    )
    assert defects == []


# --- Композитные движки -------------------------------------------------------


def test_registry_resolves_composites() -> None:
    import os

    from protocol_quality import registry

    assert "light-plus" in registry.ENGINE_REGISTRY
    assert "rag-heavy" in registry.ENGINE_REGISTRY
    os.environ["BEGOOD_LIGHT_ENGINE"] = "light-plus"
    assert registry.resolve_engine("light").tier == "light"
    os.environ["BEGOOD_HEAVY_ENGINE"] = "rag-heavy"
    assert registry.resolve_engine("heavy").tier == "heavy"
    del os.environ["BEGOOD_LIGHT_ENGINE"], os.environ["BEGOOD_HEAVY_ENGINE"]


def test_light_plus_emits_only_closed_vocab_light_tier(dictionary: Dictionary) -> None:
    from protocol_quality.rag.engines import LightPlusEngine

    doc = _doc(
        complaints="боль в эпигастрии, связь с едой, 2 месяца",
        anamnesis="болен год, лечился омепразолом",
        examination="язык обложен, живот мягкий, болезненный в эпигастрии, печень не увеличена",
        main_diagnosis="Хронический гастрит.",
        lab="ОАК; онкомаркеры РЭА", instrumental="УЗИ щитовидной железы",
        medications="Омепразол 20 мг 1 раз в день",
    )
    defects = LightPlusEngine().analyze(doc, dictionary)
    _assert_closed_vocab(defects, dictionary)
    assert all(d.tier == "light" for d in defects)
    # композит объединяет master и модули 1–2
    assert "D04" in _codes(defects)  # cr_rules
    assert _codes(defects) & {"D52", "D54"}  # standard_rules
