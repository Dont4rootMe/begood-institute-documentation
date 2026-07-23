"""Модуль 3 — `grls_rag`. RAG по инструкциям ГРЛС + детерминированное «правило пар».

Единственное место, где RAG по ГРЛС оправдан: препаратов много, инструкции — открытый
растущий корпус. Структура инструкции стабильна (одинаковые заголовки), поэтому ретрив
фильтрует по препарату и разделу и достаёт нужный фрагмент как ЦИТАТУ-ОБОСНОВАНИЕ.

## Решает ПРАВИЛО, а не модель

Это НЕ LLM-судья (тот в модуле 4). Здесь ретрив находит фрагмент, а вердикт выносит
детерминированное правило над его текстом — отсюда объяснимость и отсутствие выдумок:

| дефект | правило |
|---|---|
| D13 опасная комбинация | со-препарат назван в разделе «Взаимодействие/Противопоказания» рядом с «противопоказан»/«не рекомендуется» |
| D18 противопоказанный | «детский возраст до N лет» из «Противопоказаний» против возраста; беременность |
| D17 часть необоснованно | диагноз не пересекается с «Показаниями» препарата |

## Ограничение корпуса — это ПРОПУСК, а не ложное обвинение

Сейчас в корпусе 2 препарата (омепразол, пантопразол). Для незнакомого препарата детект
не сработает — и это приемлемо (§10 ТЗ: пропуск дешевле ложного обвинения). По мере
пополнения `data/knowledge/drugs/` покрытие растёт без единой правки кода: OCR + reindex.

## Сервер не нужен

Запросы — точные имена препаратов, для них достаточно BM25 (`sparse_only=True`), а
эмбеддер (Ollama) не поднимается. Тяжёлый уровень здесь тяжёл не вычислением, а тем, что
работает по кнопке «Проверить», а не на каждое нажатие.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any, Callable, Iterable, Mapping

from protocol_quality.anchors import make_anchor
from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId
from protocol_quality.light import meds_vocab

logger = logging.getLogger(__name__)

TIER: TierId = "heavy"

MEDICATIONS = "medications"

#: Маркеры однозначного запрета комбинации — для D13 (красный).
_CONTRA_MARKERS = ("противопоказан", "не рекомендуется", "запрещен", "запрещён",
                   "нельзя одновременно", "не следует применять одновременно")

#: Любое кириллическое слово-кандидат в МНН (≥6 букв). Отбор — по суффиксу ниже.
_WORD = re.compile(r"\b([а-яё]{6,})\b")
#: Суффиксы МНН — по ним слово опознаётся как название препарата.
_DRUG_SUFFIXES = (
    "тиниб", "иниб", "навир", "азол", "прил", "сартан", "статин", "циклин",
    "дипин", "мицин", "коназол", "тизин", "глифлозин", "градин", "празол",
    "тидин", "фловир", "цловир",
)

#: «детский возраст до N лет» в «Противопоказаниях» — порог для D18.
_AGE_LIMIT = re.compile(r"детск\w*\s+возраст\w*\s+до\s+(\d+)\s+лет")

#: Термины, покрывающие профиль K29 в «Показаниях» — для проверки обоснованности (D17).
_GASTRO_INDICATION = ("гастрит", "дуоденит", "язв", "рефлюкс", "гэрб", "эзофагит",
                      "диспепси", "helicobacter", "хеликобактер", "эрадикац",
                      "кислотозавис", "желудка")


PresenceGate = Callable[[str, str], bool]


def _blank(criterion: str, text: str) -> bool:
    return not text.strip()


def _text(values: Mapping[str, Any], field: str) -> str:
    value = values.get(field)
    return value if isinstance(value, str) else ""


def _is_child(age_text: str) -> tuple[bool, int | None]:
    low = age_text.lower()
    m = re.search(r"\d+", low)
    if not m:
        return (False, None)
    number = int(m.group())
    if ("мес" in low or "месяц" in low) and "лет" not in low and "год" not in low:
        return (True, 0)
    return (number < 18, number)


def _codrugs_near_markers(passages: Iterable[str]) -> dict[str, str]:
    """Со-препараты, названные рядом с маркером запрета. МНН → фрагмент-цитата.

    Берём предложения с маркером и вытаскиваем из них слова с лекарственными суффиксами.
    Своё имя препарата инструкции (омепразол/…) сюда не попадает: оно не в списке
    суффиксов запрета, а если и попадёт — отфильтруется вызывающим по != corpus_drug.
    """
    found: dict[str, str] = {}
    for passage in passages:
        low = passage.lower()
        for sentence in re.split(r"(?<=[.;])\s+", low):
            if not any(m in sentence for m in _CONTRA_MARKERS):
                continue
            for word in _WORD.findall(sentence):
                # Инфикс, а не окончание: инструкция склоняет имена («эрлотинибОМ»,
                # «позаконазолОМ»), и суффикс МНН оказывается в середине словоформы.
                if any(suf in word for suf in _DRUG_SUFFIXES):
                    found.setdefault(word, passage.strip())
    return found


class GrlsRagEngine:
    """RAG по ГРЛС + правило пар. Реализует `QualityEngine` (тяжёлый уровень).

    Индекс и ретривер грузятся лениво при первом `analyze` и кешируются. Нет индекса —
    возвращаем пусто (пропуск), а не падаем: корпус может быть ещё не собран.
    """

    name = "grls-rag"
    version = "1.0.0"
    tier: TierId = TIER

    def __init__(self, retriever: Any | None = None, is_absent: PresenceGate = _blank) -> None:
        self._retriever = retriever
        self._is_absent = is_absent
        self._drugs: set[str] | None = None

    def _ensure_retriever(self) -> Any | None:
        if self._retriever is None:
            try:
                from protocol_quality.rag import index as index_mod
                from protocol_quality.rag.retrieve import Retriever

                self._retriever = Retriever(index_mod.load())
            except Exception:
                logger.warning("grls-rag: индекс недоступен, детект пропущен", exc_info=True)
                return None
        # Множество препаратов корпуса — из индекса ретрива (в т.ч. переданного извне).
        if self._drugs is None:
            chunks = getattr(self._retriever.index, "chunks", [])
            self._drugs = {c.drug for c in chunks if c.doc_type == "грлс" and c.drug}
        return self._retriever

    def analyze(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        meds = _text(values, MEDICATIONS)
        if self._is_absent(MEDICATIONS, meds):
            return []
        retriever = self._ensure_retriever()
        if retriever is None:
            return []

        entries = meds_vocab.parse_prescriptions(meds)
        prescribed = {e.key: e for e in entries if e.key}
        corpus = self._drugs or set()
        present_corpus = [k for k in prescribed if k in corpus]
        if not present_corpus:
            return []  # ни одного препарата из корпуса — честный пропуск

        defects: list[Defect] = []
        for drug in present_corpus:
            defects += self._interactions(retriever, values, meds, drug, prescribed, dictionary)
            defects += self._contraindications(retriever, values, meds, drug, dictionary)
            defects += self._indication(retriever, values, meds, drug, dictionary)
        return defects

    # --- D13: опасная комбинация ----------------------------------------------

    def _interactions(
        self, retriever: Any, values: Mapping[str, Any], meds: str, drug: str,
        prescribed: Mapping[str, Any], dictionary: Dictionary,
    ) -> list[Defect]:
        hits = retriever.retrieve(
            f"{drug} взаимодействие противопоказан совместное применение",
            drug=drug, doc_type="грлс",
            section=("Взаимодействие", "Противопоказания"),
            k=6, sparse_only=True,
        )
        codrugs = _codrugs_near_markers(h.chunk.text for h in hits)
        low_meds = meds.lower()
        defects: list[Defect] = []
        for codrug, citation in codrugs.items():
            if codrug.startswith(drug[:5]):
                continue  # это сам препарат в косвенном падеже, а не со-препарат
            if codrug[:6] not in low_meds:  # со-препарат реально назначен вместе
                continue
            quote = _quote_at(meds, codrug)
            defects.append(self._finding(
                dictionary, "D13",
                f"Потенциально опасная комбинация: «{drug}» и «{codrug}» — по инструкции "
                f"их совместное применение противопоказано/не рекомендуется.",
                anchor=make_anchor(values, MEDICATIONS, quote),
                data={"drug": drug, "codrug": codrug, "citation": citation[:400]},
                discriminator=f"interaction|{drug}|{codrug}",
            ))
        return defects

    # --- D18: противопоказан пациенту -----------------------------------------

    def _contraindications(
        self, retriever: Any, values: Mapping[str, Any], meds: str, drug: str,
        dictionary: Dictionary,
    ) -> list[Defect]:
        # Разграничение владения (см. standard.py, «Разведение D18 с модулем 3»): детский
        # порог по возрасту принадлежит модулю 1 для препаратов, которые он знает наизусть.
        # Модуль 3 читает порог из инструкции ТОЛЬКО для препаратов вне этого списка —
        # иначе на педиатрическом протоколе D18 задваивается (light + heavy).
        from protocol_quality.rag.standard_rules import _age_threshold as _std_age

        if _std_age(drug) is not None:
            return []

        hits = retriever.retrieve(
            f"{drug} противопоказания детский возраст беременность",
            drug=drug, doc_type="грлс", section="Противопоказания",
            k=4, sparse_only=True,
        )
        text = "\n".join(h.chunk.text for h in hits)
        is_child, age = _is_child(_text(values, "age"))
        defects: list[Defect] = []
        if is_child and age is not None:
            limits = [int(m) for m in _AGE_LIMIT.findall(text)]
            if limits and age < max(limits):
                quote = _quote_at(meds, drug)
                defects.append(self._finding(
                    dictionary, "D18",
                    f"Препарат «{drug}» противопоказан в возрасте {age} лет: по инструкции "
                    f"не применяется у детей до {max(limits)} лет.",
                    anchor=make_anchor(values, MEDICATIONS, quote),
                    data={"drug": drug, "age": age, "limit": max(limits),
                          "citation": _sentence_with(text, "детск")[:400]},
                    discriminator=f"contra_age|{drug}|{age}",
                ))
        return defects

    # --- D17: часть препаратов необоснованно (по показаниям) ------------------

    def _indication(
        self, retriever: Any, values: Mapping[str, Any], meds: str, drug: str,
        dictionary: Dictionary,
    ) -> list[Defect]:
        # Обоснованность проверяем только для гастритного профиля протокола: диагноз
        # относится к K29, а показания препарата его НЕ покрывают → назначение под вопрос.
        diagnosis = (_text(values, "main_diagnosis") + " " + _text(values, "icd10")).lower()
        if not any(t in diagnosis for t in ("гастрит", "дуоденит", "k29", "к29")):
            return []
        hits = retriever.retrieve(
            f"{drug} показания к применению", drug=drug, doc_type="грлс",
            section="Показания", k=4, sparse_only=True,
        )
        if not hits:
            return []
        indications = " ".join(h.chunk.text for h in hits).lower()
        if any(t in indications for t in _GASTRO_INDICATION):
            return []  # показания покрывают ЖКТ-профиль — обосновано
        quote = _quote_at(meds, drug)
        return [self._finding(
            dictionary, "D17",
            f"Назначение «{drug}» не подтверждается его показаниями при гастрите (K29): "
            f"в инструкции профильные показания не найдены.",
            anchor=make_anchor(values, MEDICATIONS, quote),
            data={"drug": drug, "citation": hits[0].chunk.text[:400]},
            discriminator=f"indication|{drug}",
        )]

    # --- Сборка ---------------------------------------------------------------

    def _finding(
        self, dictionary: Dictionary, code: str, message: str, *,
        anchor: Anchor | None = None, data: Mapping[str, Any] | None = None,
        discriminator: str = "",
    ) -> Defect:
        definition = next((d for d in dictionary.defects if d.code == code), None)
        if definition is None:
            raise KeyError(f"Код дефекта «{code}» отсутствует в словаре")
        digest = hashlib.sha1(f"{TIER}|{code}|{discriminator}".encode("utf-8")).hexdigest()[:8]
        return Defect(
            id=f"h-{code.lower()}-{digest}",
            code=code,
            criterion_id=definition.criterion_id,
            severity=definition.severity,
            tier=TIER,
            message=message,
            anchor=anchor,
            data=dict(data or {}),
        )


def _quote_at(text: str, needle: str) -> str:
    i = text.lower().find(needle.lower())
    return text[i : i + len(needle)] if i >= 0 else needle


def _sentence_with(text: str, marker: str) -> str:
    for sentence in re.split(r"(?<=[.;])\s+", text):
        if marker in sentence.lower():
            return sentence.strip()
    return text[:200]


__all__ = ["GrlsRagEngine"]
