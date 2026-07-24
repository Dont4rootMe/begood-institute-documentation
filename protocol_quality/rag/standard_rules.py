"""Модуль 1 — `standard_rules`. Детерминированное сравнение множеств со стандартом K29.

Лучший ROI из всего плана: стандарт медпомощи задаёт ЗАКРЫТЫЙ перечень, поэтому «что из
обязательного не назначено» и «что назначено вне перечня» решаются сравнением множеств —
без ретрива, объяснимо дословно, < 1 мс. RAG здесь не нужен (см. README, «RAG нужен НЕ
везде»).

## Что извлекаем и с чем сравниваем

Поля протокола — СВОБОДНЫЙ ТЕКСТ, не таблицы. Поэтому «назначенное» распознаётся
подстрочным сопоставлением с синонимами услуг (лаб/инстр) и разбором препаратов через
`meds_vocab.parse_prescriptions` (МНН, бренд→МНН уже собраны там — второй словарь плодить
незачем). Эталон — `data/knowledge/standard_gastritis.json`, обязательное ядро отсекается
по частоте (см. `standard.OBLIGATORY_FREQ`).

## Что этот модуль НЕ трогает (разделение владения)

* **D48 (лаб не назначены) и D53 (инстр не назначены)** — это PRESENCE-дефекты пустого
  раздела: их уже ставит `light.presence` через шлюз пустоты (проверено: пустой lab →
  D48, пустой instrumental → D53). Здесь они не дублируются — модуль заходит только в
  НЕПУСТОЙ раздел и оценивает СОДЕРЖИМОЕ.
* **D51/D56 (не все необходимые)** в эталоне заказчика не встречаются ни разу (0/609) —
  не эмитируем, чтобы не флудить UI мимо разметки.

## Калибровка под эталон + §10 ТЗ (ложное обвинение дороже пропуска)

Правила выведены из РАЗМЕТКИ базового датасета (эталон в колонке «Дефекты»), не из
общих соображений:

* **D52 (часть лаб необоснованно, жёлт).** Триггер — ОНКОМАРКЕРЫ (СА 19-9, РЭА) в рутинном
  обследовании при гастрите: в эталоне ими помечены все 71 случай D52 (recall по триггеру
  1.0), клинически это низкоценное назначение вне показаний. Биохимия/ферритин/железо НЕ
  триггерят — они клинически законны и в эталоне D52 не дают.
* **D54 (инстр необоснованно целиком, красн) / D57 (часть, жёлт).** Триггер — ЯВНО
  непрофильные для K29 исследования (МСКТ грудной клетки, УЗИ щитовидной, ЭКГ,
  колоноскопия…) по закрытому списку, выведенному из эталона. УЗИ органов БРЮШНОЙ полости
  из списка ИСКЛЮЧЕНО: в разметке оно чаще обосновано (ppv 0.20), это ЖКТ-смежное. Если
  непрофильное — единственное содержимое → D54 (красн); если оно рядом с профильным
  (ЭГДС/тест на HP) → D57 (жёлт).
* **H. pylori и биопсия** засчитываются как профильные из ОБОИХ разделов (лаб и инстр):
  быстрый уреазный тест и эндоскопическая биопсия часто записаны в «Инструментальных».

## Разделение D18 с модулем 3

D18 (противопоказанный препарат) здесь — ТОЛЬКО детский по возрасту (пороги
детерминированы: амоксициллин ≥5, метронидазол ≥6, ИПП ≥12, висмут ≥4, тетрациклин ≥8).
Взрослые противопоказания (по диагнозу/беременности) — за модулем 3 (RAG по ГРЛС). Разные
основания, разные якоря — пересечения по одному препарату не будет.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Callable, Iterable, Mapping

from protocol_quality.anchors import make_anchor
from protocol_quality.contracts import Anchor, Defect, Dictionary, ProtocolDoc, TierId
from protocol_quality.light import meds_vocab
from protocol_quality.rag import standard

TIER: TierId = "light"

LAB = "lab"
INSTRUMENTAL = "instrumental"
MEDICATIONS = "medications"

# --- Синонимы услуг -----------------------------------------------------------

#: Онкомаркеры — триггер D52 (необоснованные лаб при рутинном гастрите). Двухбуквенное
#: латинское «af» убрано намеренно: оно ловило любой латинский токен с «af» внутри.
_ONCOMARKERS = ("онкомаркер", "са 19-9", "са19-9", "са-19-9", "рэа", "афп")

#: Оговорки, при которых онкомаркеры названы ОБОСНОВАННО (по показаниям/при подозрении) или
#: явно НЕ назначены. Тогда D52 (обвинение в рутинном скрининге) не ставится.
_ONCO_QUALIFIERS = (
    "не показ", "не назнач", "не требу", "не проводил", "не рекоменд", "отказ",
    "при подозрен", "при необходим", "по показани", "при выявлен",
)

#: Профильные для K29 инструментальные + тесты на H. pylori. Их наличие переводит
#: непрофильное из D54 (красн, всё необоснованно) в D57 (жёлт, часть).
_PROFILE_INSTR = (
    "эгдс", "фгдс", "фэгдс", "эзофагогастродуоденоскоп", "гастродуоденоскоп",
    "гастроскоп", "видеогастроскоп", "эзофагогастроскоп", "биопси",
    # тесты на H. pylori
    "хеликобактер", "helicobacter", "pylori", "уреазн", "13с", "13 с",
    "дыхательный тест", "на антиген", "хелик",
)

#: Явно НЕПРОФИЛЬНЫЕ для K29 исследования (маркеры → ярлык). Список выведен из эталона:
#: помечены как D54/D57 в разметке. УЗИ органов БРЮШНОЙ полости сюда НЕ входит — оно
#: ЖКТ-смежное и в эталоне чаще обосновано; ловим только конкретные внепрофильные зоны УЗИ.
_OFF_PROFILE: tuple[tuple[tuple[str, ...], str], ...] = (
    (("мскт", "кт органов грудной", "кт грудной клетк", "кт грудн"), "КТ грудной клетки"),
    (("узи щитовид",), "УЗИ щитовидной железы"),
    (("узи молочн",), "УЗИ молочных желёз"),
    (("узи малого таза", "узи органов малого таза"), "УЗИ малого таза"),
    (("узи почек", "узи мочевыдел"), "УЗИ почек"),
    (("узи мягких тканей",), "УЗИ мягких тканей"),
    (("узи вен", "узи артерий", "узи сосуд", "дуплексн", "триплексн"), "УЗДГ сосудов"),
    (("узи слюнных",), "УЗИ слюнных желёз"),
    (("узи предстательн", "трузи"), "УЗИ предстательной железы"),
    (("колоноскоп",), "колоноскопия"),
    (("ректороманоскоп", "ректоскоп", "ректосигмоскоп"), "ректоскопия"),
    (("ирригоскоп", "ирригограф"), "ирригоскопия"),
    (("мрт", "магнитно-резонанс"), "МРТ"),
    (("рентген", "флюорограф", "рентгеноскоп"), "рентгенография"),
    (("эхокг", "эхокардиограф"), "ЭхоКГ"),
    (("экг", "электрокардиограф"), "ЭКГ"),
    (("маммограф",), "маммография"),
    (("денситометр",), "денситометрия"),
    (("сцинтиграф",), "сцинтиграфия"),
    (("спирометр", "функция внешнего дыхан", "фвд"), "спирометрия"),
    (("холтер", "суточное мониторирован"), "холтеровское мониторирование"),
)

# --- Препараты ----------------------------------------------------------------

#: Минимальный возраст (лет) для препарата/группы — детский D18. Из КР837/инструкций.
_AGE_MIN_BY_INN: dict[str, int] = {
    "амоксициллин": 5,
    "метронидазол": 6,
    "тетрациклин": 8,
    "кларитромицин": 3,
    "джозамицин": 3,
    "омепразол": 12,
    "пантопразол": 12,
    "эзомепразол": 12,
    "рабепразол": 12,
    "лансопразол": 12,
    "висмута трикалия дицитрат": 4,
    "висмут": 4,
}

PresenceGate = Callable[[str, str], bool]


def _blank(criterion: str, text: str) -> bool:
    return not text.strip()


def _text(values: Mapping[str, Any], field: str) -> str:
    value = values.get(field)
    return value if isinstance(value, str) else ""


def _has(haystack: str, needles: Iterable[str]) -> bool:
    low = haystack.lower()
    return any(n in low for n in needles)


def _first_present(haystack: str, needles: Iterable[str]) -> str | None:
    low = haystack.lower()
    best: tuple[int, str] | None = None
    for n in needles:
        i = low.find(n)
        if i >= 0 and (best is None or i < best[0]):
            best = (i, n)
    return None if best is None else best[1]


def _quote_at(text: str, needle: str) -> str:
    i = text.lower().find(needle.lower())
    return text[i : i + len(needle)] if i >= 0 else needle


def _is_child(age_text: str) -> tuple[bool, int | None]:
    """Ребёнок ли пациент и его возраст в годах.

    «10 мес» без «лет»/«год» — младенец (0 лет для порогов). Возраст неизвестен → не
    ребёнок (не выдумываем педиатрический контекст).
    """
    low = age_text.lower()
    match = re.search(r"\d+", low)
    if not match:
        return (False, None)
    number = int(match.group())
    if ("мес" in low or "месяц" in low) and "лет" not in low and "год" not in low:
        return (True, 0)
    return (number < 18, number)


class StandardRulesCheck:
    """Сравнение назначенного со стандартом K29. Реализует интерфейс `Check`.

    Три раздела за один проход, каждый под своим шлюзом пустоты: пустой раздел отдаёт
    ровно один presence-дефект, а сюда не заходит. Возрастная развилка (дети/взрослые)
    решается по полю `age`.
    """

    name = "standard_rules"

    def __init__(self, is_absent: PresenceGate = _blank) -> None:
        self._is_absent = is_absent
        self._standard = standard.load()

    def run(self, protocol: ProtocolDoc, dictionary: Dictionary) -> list[Defect]:
        values: Mapping[str, Any] = protocol.values or {}
        lab = _text(values, LAB)
        instr = _text(values, INSTRUMENTAL)
        meds = _text(values, MEDICATIONS)

        defects: list[Defect] = []
        if not self._is_absent(LAB, lab):
            defects += self._lab(values, lab, dictionary)
        if not self._is_absent(INSTRUMENTAL, instr):
            defects += self._instrumental(values, instr, dictionary)
        if not self._is_absent(MEDICATIONS, meds):
            defects += self._medications(values, meds, dictionary)
        return defects

    # --- Лаборатория ----------------------------------------------------------

    def _lab(
        self, values: Mapping[str, Any], lab: str, dictionary: Dictionary
    ) -> list[Defect]:
        marker = _first_present(lab, _ONCOMARKERS)
        if marker is None:
            return []
        # Оговорка рядом с упоминанием («по показаниям», «не показаны») снимает обвинение:
        # врач заказал онкомаркеры обоснованно или, наоборот, явно от них отказался.
        low = lab.lower()
        pos = low.find(marker)
        window = low[max(0, pos - 25) : pos + len(marker) + 45]
        if any(q in window for q in _ONCO_QUALIFIERS):
            return []
        quote = _quote_at(lab, marker)
        return [self._finding(
            dictionary, "D52",
            "Онкомаркеры назначены вне показаний: при гастрите как рутинный скрининг они "
            "не обоснованы (нужны при подозрении на опухоль).",
            anchor=make_anchor(values, LAB, quote),
            discriminator="lab_oncomarkers",
        )]

    # --- Инструментальные -----------------------------------------------------

    def _instrumental(
        self, values: Mapping[str, Any], instr: str, dictionary: Dictionary
    ) -> list[Defect]:
        off = self._off_profile_hits(instr)
        if not off:
            return []
        has_profile = _has(instr, _PROFILE_INSTR)

        if not has_profile:
            # Всё содержимое раздела — непрофильное: назначено необоснованно целиком (красн).
            first_marker, label = off[0]
            labels = ", ".join(sorted({l for _, l in off}))
            return [self._finding(
                dictionary, "D54",
                f"Инструментальные исследования не профильны для гастрита (K29): "
                f"{labels}. Профильного (ЭГДС) нет.",
                anchor=make_anchor(values, INSTRUMENTAL, _quote_at(instr, first_marker)),
                discriminator=f"instr_all_off_profile|{labels}",
            )]

        # Профильное есть, но рядом непрофильное — часть необоснованна (жёлт).
        defects: list[Defect] = []
        for marker, label in off:
            defects.append(self._finding(
                dictionary, "D57",
                f"Исследование «{label}» вне профиля гастрита (K29); требуется "
                f"обоснование или уточнение сопутствующего диагноза.",
                anchor=make_anchor(values, INSTRUMENTAL, _quote_at(instr, marker)),
                discriminator=f"instr_off_profile|{label}",
            ))
        return defects

    def _off_profile_hits(self, instr: str) -> list[tuple[str, str]]:
        low = instr.lower()
        hits: list[tuple[str, str]] = []
        seen: set[str] = set()
        for markers, label in _OFF_PROFILE:
            for marker in markers:
                if marker in low and label not in seen:
                    hits.append((marker, label))
                    seen.add(label)
                    break
        return hits

    # --- Лекарственные средства -----------------------------------------------

    def _medications(
        self, values: Mapping[str, Any], meds: str, dictionary: Dictionary
    ) -> list[Defect]:
        entries = meds_vocab.parse_prescriptions(meds)
        defects: list[Defect] = []

        # D16 — неполная схема эрадикации. Фиксируем ТОЛЬКО однозначный признак: ДВА и
        # более антибактериальных (это заведомо попытка эрадикации) БЕЗ ингибитора протонной
        # помпы — отсутствует кислотосупрессия. Один антибиотик под D16 НЕ заводим: он может
        # быть назначен вне эрадикации, и на синтетике это давало 49 ложных при 0 верных.
        # «Часть необходимых не назначена» в широком смысле — клиническое суждение, его
        # оставляем тяжёлому уровню, а не narrow-правилу (§10: точность важнее полноты).
        antibacterials = [e for e in entries if e.drug_class == "антибиотик"]
        has_ipp = any(e.drug_class == "ИПП" for e in entries)
        if len(antibacterials) >= 2 and not has_ipp:
            defects.append(self._finding(
                dictionary, "D16",
                "Схема эрадикации H. pylori неполна: назначены антибактериальные "
                "препараты без ингибитора протонной помпы (нет кислотосупрессии).",
                discriminator="eradication_no_ipp",
            ))

        # D18 — детский противопоказанный по возрасту.
        is_child, age = _is_child(_text(values, "age"))
        if is_child and age is not None:
            for entry in entries:
                key = entry.key
                if not key:
                    continue
                threshold = _age_threshold(key)
                if threshold is not None and age < threshold:
                    name = entry.inn or entry.brand or key
                    quote = _quote_at(meds, name)
                    defects.append(self._finding(
                        dictionary, "D18",
                        f"Препарат «{name}» противопоказан в возрасте {age} лет "
                        f"(разрешён с {threshold} лет).",
                        anchor=make_anchor(values, MEDICATIONS, quote),
                        discriminator=f"pediatric_contraindication|{key}|{age}",
                    ))
        return defects

    # --- Сборка дефекта -------------------------------------------------------

    def _finding(
        self,
        dictionary: Dictionary,
        code: str,
        message: str,
        *,
        anchor: Anchor | None = None,
        data: Mapping[str, Any] | None = None,
        discriminator: str = "",
    ) -> Defect:
        definition = next((d for d in dictionary.defects if d.code == code), None)
        if definition is None:
            raise KeyError(f"Код дефекта «{code}» отсутствует в словаре")
        digest = hashlib.sha1(f"{TIER}|{code}|{discriminator}".encode("utf-8")).hexdigest()[:8]
        return Defect(
            id=f"l-{code.lower()}-{digest}",
            code=code,
            criterion_id=definition.criterion_id,
            severity=definition.severity,
            tier=TIER,
            message=message,
            anchor=anchor,
            data=dict(data or {}),
        )


def _age_threshold(inn: str) -> int | None:
    """Порог возраста для МНН, в т.ч. по подстроке (висмута трикалия дицитрат → висмут)."""
    if inn in _AGE_MIN_BY_INN:
        return _AGE_MIN_BY_INN[inn]
    for stem, threshold in _AGE_MIN_BY_INN.items():
        if stem in inn:
            return threshold
    return None


__all__ = ["StandardRulesCheck"]
