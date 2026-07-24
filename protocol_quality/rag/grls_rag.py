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

# --- D13: клинически известные опасные комбинации (не зависят от корпуса ГРЛС) -----
# Правило пар РОБАСТНОЕ: пары взяты из клинической фармакологии, а не из синтетики. Оно
# ловит и синтетический паттерн (домперидон+итоприд — два прокинетика с риском QT), и
# реальные опасные сочетания (НПВП+антикоагулянт и т.п.), которых в корпусе из 2 инструкций
# нет. Детект по СТЕМам в свободном тексте: `meds_vocab` не знает домперидон/итоприд.

#: Группа препаратов → стемы МНН и брендов (нижний регистр, подстрока).
_DRUG_GROUPS: dict[str, tuple[str, ...]] = {
    "домперидон": ("домперидон", "мотилиум", "мотилак"),
    "итоприд": ("итоприд", "ганатон", "итомед"),
    "метоклопрамид": ("метоклопрамид", "церукал", "реглан"),
    "макролид": ("кларитромицин", "клацид", "эритромицин", "азитромицин", "сумамед"),
    "нпвп": ("ибупрофен", "нурофен", "диклофенак", "вольтарен", "кеторолак", "кетанов",
             "кеторол", "напроксен", "нимесулид", "найз", "нимесил", "мелоксикам",
             "мовалис", "индометацин", "ацетилсалицил", "аспирин", "кардиомагнил"),
    "антикоагулянт": ("варфарин", "ривароксабан", "ксарелто", "дабигатран", "прадакса",
                      "апиксабан", "эликвис"),
    "гкс": ("преднизолон", "метилпреднизолон", "метипред", "дексаметазон",
            "гидрокортизон", "бетаметазон"),
    "статин": ("симвастатин", "аторвастатин", "аторис", "розувастатин", "крестор"),
    "иапф": ("эналаприл", "лизиноприл", "периндоприл", "рамиприл", "каптоприл",
             "престариум", "энап", "энам"),
    "калийсберегающий": ("спиронолактон", "верошпирон", "эплеренон"),
}

#: Опасные пары (группа A, группа B, клиническое следствие). Порядок не важен.
_DANGEROUS_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("домперидон", "итоприд",
     "два прокинетика одновременно — риск удлинения интервала QT и аритмий"),
    ("домперидон", "метоклопрамид",
     "два противорвотных/прокинетика — риск экстрапирамидных нарушений и удлинения QT"),
    ("домперидон", "макролид",
     "домперидон с макролидом — риск удлинения интервала QT"),
    ("нпвп", "антикоагулянт",
     "высокий риск желудочно-кишечного кровотечения"),
    ("нпвп", "гкс",
     "высокий риск эрозивно-язвенного поражения ЖКТ и кровотечения"),
    ("макролид", "статин",
     "риск миопатии и рабдомиолиза"),
    ("антикоагулянт", "макролид",
     "усиление антикоагуляции, риск кровотечения"),
    ("иапф", "калийсберегающий",
     "риск гиперкалиемии"),
)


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

        # Клинические опасные пары — детерминированно, без корпуса и без сети.
        defects: list[Defect] = self._clinical_interactions(values, meds, dictionary)

        # Ретрив по инструкциям — только для препаратов, чьи инструкции есть в корпусе.
        retriever = self._ensure_retriever()
        if retriever is not None:
            entries = meds_vocab.parse_prescriptions(meds)
            prescribed = {e.key: e for e in entries if e.key}
            corpus = self._drugs or set()
            for drug in [k for k in prescribed if k in corpus]:
                defects += self._interactions(retriever, values, meds, drug, prescribed, dictionary)
                defects += self._contraindications(retriever, values, meds, drug, dictionary)
                # D17 по «Показаниям» ОТКЛЮЧЁН: на расширенном корпусе он штампует ложные —
                # антибиотик эрадикации (амоксициллин/кларитромицин) НЕ значится в показаниях
                # «гастрит», и правило обвиняло законную схему (93 FP / 0 TP на аугментации).
                # «Обоснованность терапии» (D12/D17) — клиническое суждение, оно за LLM-тиром.
        return defects

    # --- D13: клинические опасные пары -----------------------------------------

    def _clinical_interactions(
        self, values: Mapping[str, Any], meds: str, dictionary: Dictionary
    ) -> list[Defect]:
        low = meds.lower()
        present = {
            group: next((s for s in stems if s in low), None)
            for group, stems in _DRUG_GROUPS.items()
        }
        present = {g: s for g, s in present.items() if s}
        defects: list[Defect] = []
        seen: set[frozenset[str]] = set()
        for group_a, group_b, consequence in _DANGEROUS_PAIRS:
            if group_a in present and group_b in present:
                key = frozenset((group_a, group_b))
                if key in seen:
                    continue
                seen.add(key)
                stem_b = present[group_b]
                defects.append(self._finding(
                    dictionary, "D13",
                    f"Потенциально опасная комбинация: {consequence}.",
                    anchor=make_anchor(values, MEDICATIONS, _quote_at(meds, stem_b)),
                    data={"groups": [group_a, group_b], "consequence": consequence},
                    discriminator=f"clinical_pair|{group_a}|{group_b}",
                ))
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
