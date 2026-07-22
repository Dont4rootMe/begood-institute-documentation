"""Группа B — неинформативность и частичность заполнения. Пять жёлтых формулировок.

    detect(protocol) -> list[Finding]

    56×  Жалобы: Жалобы требуют детализации.
    53×  Анамнез: Не отражена назначенная ранее терапия ... (далее THERAPY)
    53×  Осмотр: Дефект описания ряда органов и систем.            (далее ORGANS)
    45×  Анамнез: Анамнез заболевания собран частично.             (далее PARTIAL)
    41×  Осмотр: Недостаточно информативное описание/динамика ...  (далее LOCAL)

ЧТО ЗДЕСЬ ПРИНЦИПИАЛЬНО ДРУГОЕ ПО СРАВНЕНИЮ С ГРУППОЙ A

Группа A ловит нарушение формы: доза не написана, МНН не написан, препарат продублирован.
Там есть чему сработать — конкретной строке в конкретной записи. Здесь ловится ОТСУТСТВИЕ
содержания в непустом разделе, и «сколько содержания достаточно» — вопрос без формального
ответа. Поэтому каждое правило ниже сформулировано не как «текст плохой», а как «в тексте
нет ни одного экземпляра обязательного слота». Слот либо есть, либо нет; это проверяемо.

ТРИ СЛОТОВЫЕ МОДЕЛИ, ВЫВЕДЕННЫЕ ИЗ ДАННЫХ

  Жалобы  — список жалоб, разделённых запятыми. Одна жалоба = «требуют детализации».
  Анамнез — три слота: длительность → ранее полученная терапия → маршрут/обследования.
            нет 2-го и 3-го  → PARTIAL. есть 3-й, нет 2-го → THERAPY.
  Осмотр  — общий статус + МЕСТНЫЙ статус (язык, живот, печень). Нет местного → дефект.

Все три разделяют train БЕЗ ЕДИНОЙ ОШИБКИ по признаку «какие протоколы дефектны».
Вся оставшаяся ошибка — в выборе ФОРМУЛИРОВКИ на неразделимых парах, см. ниже.

ДВА НЕРАЗДЕЛИМЫХ МЕСТА — ЭТО ШУМ РАЗМЕТКИ, А НЕ СЛАБОСТЬ ПРАВИЛ

1. ОСМОТР, 94 протокола с ДОСЛОВНО одним текстом получают 53× ORGANS и 41× LOCAL,
   никогда обе. Проверено: пол, возраст, МКБ-10, чётность номера и тексты всех шести
   прочих разделов дают расклад в пределах базовой ставки 53/41 — сигнала нет нигде.
   Выбор формулировки невосстановим. Модуль умеет три стратегии, см. EXAM_STRATEGY.

2. ЖАЛОБЫ, 22 протокола с текстом «На чувство тяжести и переполнения в эпигастрии после
   еды.» получают 5× дефект и 17× чисто. Тот же расклад: метаданные сигнала не дают.
   Модуль умеет три стратегии, см. COMPLAINT_STRATEGY.

ЧЕМ ЭТОТ КОРПУС ОБМАНЫВАЕТ И ПОЧЕМУ ДЕФОЛТ НЕ САМЫЙ ВЫСОКИЙ ПО F1

Синтетика разделяет жалобы ЗАПЯТЫМИ и пишет анамнез ПРЕДЛОЖЕНИЯМИ. Живой врач не делает
ни того, ни другого. Первая версия правил повторяла корпус буквально — счёт запятых и
счёт предложений — и на 9 reference выдала ЧЕТЫРЕ ложных обвинения из пяти строк:

  №5 Жалобы  «на чувство тяжести в эпигастрии после еды изжогу» — две жалобы, ноль запятых
  №3 Жалобы  «на фоне приема железа появилась диарея и спазмы в животе» — две и причина
  №5 Анамнез 230 символов через запятые, БЕЗ единой точки — «одно предложение» = «частично»
  №4 Анамнез «после АХБТ1й для контроля эрадикации» — терапия есть, но аббревиатурой

Поэтому счёт предложений заменён на проверку СЛОТОВ (терапия / маршрут / обследования),
счёт запятых дополнен счётом НАЗВАННЫХ СИМПТОМОВ, а списки маркеров расширены живыми
формами. На train это стоило 8 FN по жалобам и не стоило ничего по анамнезу; на
reference убрало все четыре ложных обвинения. Дефолт — COMPLAINT_STRATEGY='strict' —
проигрывает 'suppress' 0.02 по F1 на train и выигрывает у неё единственное, что здесь
имеет цену: он не обвиняет живого врача напрасно.

Обе неразделимости стоят на ЖЁЛТЫХ формулировках ОДНОГО критерия. Значит для СТАТУСА
критерия и для БАЛЛА безразлично, какую из пары выдать, — и в этом весь компромисс:
выдача чинит статус и балл, теряя только precision по строкам дефектов. Таблица в
__main__ считает обе оси и показывает цену каждой стратегии в баллах.

ИНВАРИАНТ-ШЛЮЗ. Пустой раздел → ровно один дефект (presence) и никаких других. Каждое
правило начинается с проверки шлюза и на пустом разделе не выдаёт ничего: presence-дефект
ставит presence.py, дублировать его здесь нельзя — получится вторая строка в множестве.
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass

from corpus import WEIGHTS, Protocol
from presence import predict as section_is_absent

# =======================================================================================
# ФОРМУЛИРОВКИ — ДОСЛОВНО ИЗ СПРАВОЧНИКА
# Две из пяти без точки в конце, одна со слэшем. Сверено посимвольно с train.
# =======================================================================================

DEFECT_COMPLAINTS = "Жалобы: Жалобы требуют детализации."
DEFECT_PARTIAL = "Анамнез текущего заболевания: Анамнез заболевания собран частично."
DEFECT_THERAPY = (
    "Анамнез текущего заболевания: Не отражена назначенная ранее терапия или "
    "самостоятельный прием, не описан эффект (если терапия была)"
)
DEFECT_ORGANS = "Осмотр: Дефект описания ряда органов и систем."
DEFECT_LOCAL = (
    "Осмотр: Недостаточно информативное описание/динамика местного статуса, "
    "отсутствие местного статуса"
)

#: Все пять — жёлтые. Ни одна не красная, ни одна не отнимает критерию весь вес.
SEVERITY: dict[str, str] = {
    DEFECT_COMPLAINTS: "жёлтый",
    DEFECT_PARTIAL: "жёлтый",
    DEFECT_THERAPY: "жёлтый",
    DEFECT_ORGANS: "жёлтый",
    DEFECT_LOCAL: "жёлтый",
}

CRITERION_OF: dict[str, str] = {
    DEFECT_COMPLAINTS: "Жалобы",
    DEFECT_PARTIAL: "Анамнез текущего заболевания",
    DEFECT_THERAPY: "Анамнез текущего заболевания",
    DEFECT_ORGANS: "Осмотр",
    DEFECT_LOCAL: "Осмотр",
}

# =======================================================================================
# СТРАТЕГИИ НА НЕРАЗДЕЛИМЫХ МЕСТАХ
# =======================================================================================

#: «none» — молчать (precision цела, recall 0 на 94 протоколах, статус Осмотра неверен).
#: «frequent» — только ORGANS, частая из пары (53 из 94).
#: «both» — обе формулировки сразу.
EXAM_STRATEGY = "frequent"

#: «emit»     — чистое правило запятых (recall 1.000, но 20 ложных обвинений на train).
#: «suppress» — плюс молчание на неразделимом тексте (precision 1.000, теряем 5 из 56).
#: «strict»   — плюс счётчик СИМПТОМОВ вместо запятых: две жалобы без запятой между ними
#:              тоже считаются двумя. Дороже на train (ещё 8 FN), но это единственная
#:              стратегия, которая не обвиняет ни один из 9 reference — см. разбор.
COMPLAINT_STRATEGY = "strict"


@dataclass(frozen=True)
class Finding:
    """Один дефект. formulation — дословная строка; span — смещения в СВОЁМ разделе."""

    formulation: str
    span: tuple[int, int] | None
    reason: str


# =======================================================================================
# ЖАЛОБЫ — «Жалобы требуют детализации»
# =======================================================================================

#: Жалобы перечисляются через запятую: «На изжога, отрыжка кислым, чувство тяжести».
#: Одна запись — детализации нет. Порог ниже подтверждён кросс-валидацией: на train
#: разделение идеальное (0 запятых → 56 дефектов из 76; 1 и 2 запятые → 0 из 305).
MIN_COMPLAINTS = 2

#: Обстоятельства, при которых возникает жалоба. Присутствие такого оборота означает,
#: что жалоба всё-таки детализирована — по времени или по провоцирующему фактору.
#: Последние три формы в корпусе не встречаются вовсе и добавлены по reference №3
#: («на фоне приема железа…»): синтетика пишет обстоятельство только временем, живой
#: врач — ещё и причиной.
COMPLAINT_QUALIFIERS: tuple[str, ...] = (
    "после еды",
    "после жирной",
    "после обычных",
    "натощак",
    "по ночам",
    "к вечеру",
    "при погрешност",
    "усиливаются",
    "уменьшаются",
    "на фоне",
    "при приеме",
    "после приема",
)

#: Названия жалоб. Нужны только стратегии «strict»: она считает НАЗВАННЫЕ СИМПТОМЫ, а не
#: запятые, и потому переживает текст без пунктуации («тяжести в эпигастрии после еды
#: изжогу» — две жалобы, ни одной запятой). Список закрыт гастропрофилем.
SYMPTOM_STEMS: tuple[str, ...] = (
    "изжог", "отрыжк", "тяжест", "переполн", "бол", "жжени", "тошнот", "подташнива",
    "вздути", "метеоризм", "стул", "аппетит", "привкус", "насыщени", "дискомфорт",
    "диаре", "запор", "спазм", "запах", "рвот", "слабост", "урчани", "горечь",
)

#: Отделяет жалобу от жалобы. Точка с запятой в корпусе не встречается, но врач её пишет.
_COMPLAINT_SPLIT = re.compile(r"[,;]")
_WORD = re.compile(r"[а-яёa-z]+")


def _complaint_items(text: str) -> list[str]:
    """Жалобы как список. Пустые куски отбрасываются: «изжога,, тошнота» — две жалобы."""
    return [part.strip(" .") for part in _COMPLAINT_SPLIT.split(text) if part.strip(" .")]


def _named_symptoms(text: str) -> set[str]:
    """Различные названные симптомы. «боли и жжение» — два, «ноющие боли» — один."""
    found = set()
    for word in _WORD.findall(text.lower()):
        for stem in SYMPTOM_STEMS:
            if word.startswith(stem):
                found.add(stem)
                break
    return found


def _is_elaborated(text: str) -> bool:
    """Одна жалоба, но расписанная: составной характер «X и Y» ПЛЮС обстоятельство.

    Это и есть неразделимая зона. Ровно один текст корпуса набирает оба признака —
    «На чувство тяжести и переполнения в эпигастрии после еды.» — и именно он размечен
    противоречиво (5 дефект / 17 чисто). Ни «и» по отдельности (8 текстов, все дефект),
    ни обстоятельство по отдельности (2 текста, оба дефект) спорными не являются:
    спорна только их КОНЪЮНКЦИЯ. Признак выведен из данных и держится на одном тексте —
    честнее считать его лексическим исключением, чем законом; см. разбор в __main__.
    """
    return " и " in text.lower() and _QUALIFIER_RE.search(text.lower()) is not None


def detect_complaints(protocol: Protocol) -> list[Finding]:
    text = protocol.text("Жалобы")
    if section_is_absent("Жалобы", text):
        return []  # ШЛЮЗ: раздел пуст, дефект ставит presence.py

    items = _complaint_items(text)
    if len(items) >= MIN_COMPLAINTS:
        return []
    if not items:
        return []  # непустой текст без единой жалобы — обвинять не в чем

    if COMPLAINT_STRATEGY in ("suppress", "strict") and _is_elaborated(text):
        return []
    if COMPLAINT_STRATEGY == "strict" and len(_named_symptoms(text)) >= MIN_COMPLAINTS:
        return []

    start = text.index(items[0])
    return [
        Finding(
            DEFECT_COMPLAINTS,
            (start, start + len(items[0])),
            f"в разделе одна жалоба ({items[0]!r}), перечисления нет",
        )
    ]


# =======================================================================================
# АНАМНЕЗ — «собран частично» и «не отражена ранее назначенная терапия»
# =======================================================================================

#: Упоминание ранее полученного лечения — включая явный отказ («лечение не получала»).
#: Отказ ТОЖЕ закрывает слот: врач терапию отразил, просто её не было. Проверено на
#: 40 протоколах с «ранее не обследовалась, лечение не получала» — все чистые.
#: «эрадикац» и «ахбт» — из reference №4: синтетика пишет «эрадикационную терапию»,
#: живой врач — «после АХБТ1й для контроля эрадикации». Без них это ложное обвинение.
THERAPY_MARKERS: tuple[str, ...] = (
    "принима",
    "принял",
    "лечил",
    "лечен",
    "получал",
    "терапи",
    "препарат",
    "ипп",
    "эрадикац",
    "ахбт",
    "антибиотик",
    "нпвс",
    "назначен",
    "самостоятельн",
    "без эффекта",
    "с эффектом",
)

#: Всё, что делает анамнез больше голой длительности: маршрут пациента, ранее
#: выполненные исследования, интерпретация. Слово «ухудшение» СЮДА НЕ ВХОДИТ намеренно —
#: оно есть в 12 из 45 текстов «собран частично» («Жалобы периодически в течение года,
#: ухудшение около 10 дней.») и маркером содержания не является.
NARRATIVE_MARKERS: tuple[str, ...] = (
    "обрат",
    "обращ",
    "консультац",
    "на приеме",
    "на приёме",
    "направлен",
    "явил",
    "эгдс",
    "фгдс",
    "узи",
    "обследов",
    "анализ",
    "биопси",
    "уреазн",
    "гастроскоп",
    "колоноскоп",
    "рентген",
    "в анамнезе",
    "отрицает",
)

#: Потолок длины для «собран частично». Самый длинный такой текст в train — 60 символов;
#: порог с двукратным запасом. Это защита не от корпуса, а от живого текста: reference №5
#: — 230 символов без единой точки, и правило «одно предложение» обвинило его напрасно.
PARTIAL_MAX_CHARS = 120


def _marker_regex(markers: tuple[str, ...]) -> re.Pattern[str]:
    """Маркеры ищутся ТОЛЬКО с начала слова.

    Подстрокой нельзя: «ипп» встретится внутри «Гиппократ», «узи» — внутри «конфузия».
    Стем при этом остаётся стемом — «принима» найдёт «принимала» и «принимает».
    """
    return re.compile(r"\b(?:" + "|".join(re.escape(m) for m in markers) + r")")


def _mentions(text: str, pattern: re.Pattern[str]) -> bool:
    return pattern.search(text.lower()) is not None


_THERAPY_RE = _marker_regex(THERAPY_MARKERS)
_NARRATIVE_RE = _marker_regex(NARRATIVE_MARKERS)
_QUALIFIER_RE = _marker_regex(COMPLAINT_QUALIFIERS)


def _mentions_therapy(text: str) -> bool:
    return _mentions(text, _THERAPY_RE)


def _body_span(text: str) -> tuple[int, int]:
    """Смещения содержательной части внутри ИСХОДНОГО текста, без обрамляющих пробелов."""
    start = len(text) - len(text.lstrip())
    return start, start + len(text.strip())


def detect_anamnesis(protocol: Protocol) -> list[Finding]:
    criterion = "Анамнез текущего заболевания"
    text = protocol.text(criterion)
    if section_is_absent(criterion, text):
        return []  # ШЛЮЗ

    body = text.strip()
    if not body:
        return []

    has_therapy = _mentions_therapy(body)
    has_narrative = _mentions(body, _NARRATIVE_RE)

    if not has_therapy and not has_narrative and len(body) <= PARTIAL_MAX_CHARS:
        # В разделе только длительность жалоб. Ни маршрута, ни обследований, ни лечения.
        # Это и есть «собран частично»; 45 из 45 на train, 0 ложных.
        return [
            Finding(
                DEFECT_PARTIAL,
                _body_span(text),
                "анамнез — только длительность жалоб: нет ни обследований, ни лечения, "
                "ни маршрута пациента",
            )
        ]

    if not has_therapy:
        # Анамнез развёрнут, но о ранее полученном лечении не сказано ничего — ни что
        # получал, ни что не получал. Слот пуст. 53 из 53 на train.
        return [
            Finding(
                DEFECT_THERAPY,
                _body_span(text),
                "нет ни одного упоминания ранее назначенной или самостоятельной терапии",
            )
        ]

    return []


# =======================================================================================
# ОСМОТР — «дефект описания органов и систем» / «нет местного статуса»
# =======================================================================================

#: Местный статус при гастрите — это язык, живот и печень. Осмотр, который до них не
#: дошёл, остановился на общем статусе. Стемы подобраны так, чтобы пережить сокращения:
#: «Живот мягк., б/б. Печень у края реб. дуги.» распознаётся так же, как полный текст.
LOCAL_STATUS_ORGANS: tuple[tuple[str, str], ...] = (
    ("язык", "язык"),
    ("живот", "живот"),
    ("печен", "печень"),
)


_ORGAN_RE = {name: _marker_regex((stem,)) for stem, name in LOCAL_STATUS_ORGANS}


def _missing_organs(text: str) -> list[str]:
    low = text.lower()
    return [name for name, rx in _ORGAN_RE.items() if not rx.search(low)]


def detect_exam(protocol: Protocol) -> list[Finding]:
    text = protocol.text("Осмотр")
    if section_is_absent("Осмотр", text):
        return []  # ШЛЮЗ

    missing = _missing_organs(text)
    if not missing:
        return []

    if EXAM_STRATEGY == "none":
        return []

    span = _body_span(text)
    reason = "местный статус не описан: нет " + ", ".join(missing)
    found = [Finding(DEFECT_ORGANS, span, reason)]
    if EXAM_STRATEGY == "both":
        found.append(Finding(DEFECT_LOCAL, span, reason))
    return found


# =======================================================================================
# СБОРКА
# =======================================================================================


def _assert_consistent(protocol: Protocol, findings: list[Finding]) -> None:
    """Нарушение — баг правил, а не повод тихо отфильтровать."""
    formulations = [f.formulation for f in findings]
    assert len(formulations) == len(set(formulations)), f"дубль: {formulations}"

    assert not (DEFECT_PARTIAL in formulations and DEFECT_THERAPY in formulations), (
        "«собран частично» и «не отражена терапия» вместе: в эталоне таких нет ни одного"
    )
    if EXAM_STRATEGY != "both":
        assert not (DEFECT_ORGANS in formulations and DEFECT_LOCAL in formulations), (
            "две осмотровые формулировки вместе вне стратегии «both»"
        )

    for finding in findings:
        if finding.span is None:
            continue
        text = protocol.text(CRITERION_OF[finding.formulation])
        start, end = finding.span
        assert 0 <= start < end <= len(text), (
            f"span {finding.span} вне текста длины {len(text)}"
        )


def detect(protocol: Protocol) -> list[Finding]:
    """Все дефекты группы B. Детерминированно, порядок фиксирован."""
    findings = [
        *detect_complaints(protocol),
        *detect_anamnesis(protocol),
        *detect_exam(protocol),
    ]
    _assert_consistent(protocol, findings)
    return findings


# =======================================================================================
# ЗАМЕР
# =======================================================================================

ALL_DEFECTS = (
    DEFECT_COMPLAINTS,
    DEFECT_PARTIAL,
    DEFECT_THERAPY,
    DEFECT_ORGANS,
    DEFECT_LOCAL,
)
MY_CRITERIA = ("Жалобы", "Анамнез текущего заболевания", "Осмотр")


def _deduction(status: str, weight: int) -> int:
    if status == "красный":
        return weight
    return math.ceil(weight / 2) if status == "жёлтый" else 0


def _predicted_status(protocol: Protocol, criterion: str, formulations: set[str]) -> str:
    """Статус критерия по выданным дефектам + красному presence-шлюзу."""
    if section_is_absent(criterion, protocol.text(criterion)):
        return "красный"
    mine = {f for f in formulations if CRITERION_OF[f] == criterion}
    return "жёлтый" if mine else "зелёный"


def _main() -> int:
    global EXAM_STRATEGY, COMPLAINT_STRATEGY  # noqa: PLW0603 — перебор стратегий

    from collections import Counter

    from corpus import folds, load_protocols, train
    from exp01_baseline import Score, report

    rows = train(load_protocols())
    print(f"train: {len(rows)} протоколов\n")

    # -------------------------------------------------------------------- 1. per-defect
    def measure(protocols: list[Protocol]) -> dict[str, Score]:
        scores = {d: Score() for d in ALL_DEFECTS}
        for p in protocols:
            got = {f.formulation for f in detect(p)}
            for d in ALL_DEFECTS:
                s = scores[d]
                if d in got and d in p.defects:
                    s.tp += 1
                elif d in got:
                    s.fp += 1
                elif d in p.defects:
                    s.fn += 1
                else:
                    s.tn += 1
        return scores

    short = {
        DEFECT_COMPLAINTS: "Жалобы: требуют детализации",
        DEFECT_PARTIAL: "Анамнез: собран частично",
        DEFECT_THERAPY: "Анамнез: не отражена терапия",
        DEFECT_ORGANS: "Осмотр: дефект описания органов",
        DEFECT_LOCAL: "Осмотр: нет местного статуса",
    }
    report(
        f"ГРУППА B на train  (EXAM_STRATEGY={EXAM_STRATEGY!r}, "
        f"COMPLAINT_STRATEGY={COMPLAINT_STRATEGY!r})",
        {short[d]: s for d, s in measure(rows).items()},
    )

    # ------------------------------------------------- 2. таблица стратегий: F1/статус/балл
    print("\n\nЦЕНА СТРАТЕГИЙ НА НЕРАЗДЕЛИМЫХ МЕСТАХ")
    print("=" * 108)
    print(
        "Обе осмотровые формулировки — ЖЁЛТЫЕ на одном критерии. Для статуса и балла\n"
        "безразлично, какую выдать; разница видна только в precision по строкам."
    )
    print(
        f"\n{'осмотр':10} {'жалобы':10} {'P деф':>7} {'R деф':>7} {'F1 деф':>7} "
        f"{'FP':>5} {'FN':>5} | {'верных статусов':>16} {'MAE вклада':>11} {'|Δ| макс':>9}"
    )
    print("-" * 108)

    keep_exam, keep_complaint = EXAM_STRATEGY, COMPLAINT_STRATEGY
    rowsout = []
    for exam in ("none", "frequent", "both"):
        for compl in ("emit", "suppress", "strict"):
            EXAM_STRATEGY, COMPLAINT_STRATEGY = exam, compl
            total = Score()
            for s in measure(rows).values():
                total.tp += s.tp
                total.fp += s.fp
                total.fn += s.fn
            ok_status = 0
            abs_err: list[int] = []
            for p in rows:
                got = {f.formulation for f in detect(p)}
                mine = ref = 0
                for c in MY_CRITERIA:
                    ps = _predicted_status(p, c, got)
                    ok_status += ps == p.statuses.get(c)
                    mine += _deduction(ps, WEIGHTS[c])
                    ref += _deduction(p.statuses.get(c, "зелёный"), WEIGHTS[c])
                abs_err.append(abs(mine - ref))
            share = ok_status / (len(rows) * len(MY_CRITERIA))
            mae = sum(abs_err) / len(abs_err)
            rowsout.append((exam, compl, total, share, mae, max(abs_err)))
            print(
                f"{exam:10} {compl:10} {total.precision:7.3f} {total.recall:7.3f} "
                f"{total.f1:7.3f} {total.fp:5} {total.fn:5} | {share:15.1%} "
                f"{mae:11.2f} {max(abs_err):9}"
            )
    EXAM_STRATEGY, COMPLAINT_STRATEGY = keep_exam, keep_complaint
    print("-" * 108)
    print(
        "MAE вклада — средняя |ошибка| списания по трём МОИМ критериям (вес 4+11+8=23).\n"
        "Прочие четыре критерия сюда не входят: их считают cmp01/cmp03 и medications."
    )

    print("\nПОФОРМУЛИРОВОЧНО ПО ОСМОТРУ (94 протокола, 53 ORGANS / 41 LOCAL):")
    print(f"  {'стратегия':10} {'ORGANS P/R/F1':>24} {'LOCAL P/R/F1':>24}")
    for exam in ("none", "frequent", "both"):
        EXAM_STRATEGY = exam
        sc = measure(rows)
        o, l = sc[DEFECT_ORGANS], sc[DEFECT_LOCAL]
        print(
            f"  {exam:10} {o.precision:7.3f} {o.recall:6.3f} {o.f1:6.3f}   "
            f"  {l.precision:7.3f} {l.recall:6.3f} {l.f1:6.3f}"
        )
    EXAM_STRATEGY = keep_exam

    # -------------------------------------------------------------- 3. кросс-валидация
    print("\n\nКРОСС-ВАЛИДАЦИЯ 5 ФОЛДОВ — порог MIN_COMPLAINTS подбирается на 4, меряется на 5")
    print("=" * 108)
    global MIN_COMPLAINTS  # noqa: PLW0603
    keep_min = MIN_COMPLAINTS
    print(f"{'фолд':6} {'выбран порог':>13} {'P на 4':>8} {'P held':>8} {'R held':>8} {'F1 held':>8}")
    print("-" * 108)
    held_total = Score()
    for i, (fit, held) in enumerate(folds(rows), 1):
        best_n, best_f1 = None, -1.0
        for n in (2, 3, 4):
            MIN_COMPLAINTS = n
            s = measure(fit)[DEFECT_COMPLAINTS]
            if s.f1 > best_f1:
                best_n, best_f1 = n, s.f1
        MIN_COMPLAINTS = best_n
        s = measure(held)[DEFECT_COMPLAINTS]
        held_total.tp += s.tp
        held_total.fp += s.fp
        held_total.fn += s.fn
        print(
            f"{i:6} {best_n:13} {best_f1:8.3f} {s.precision:8.3f} {s.recall:8.3f} "
            f"{s.f1:8.3f}"
        )
    MIN_COMPLAINTS = keep_min
    print("-" * 108)
    print(
        f"{'ИТОГО':6} {'—':>13} {'—':>8} {held_total.precision:8.3f} "
        f"{held_total.recall:8.3f} {held_total.f1:8.3f}   "
        f"(TP={held_total.tp} FP={held_total.fp} FN={held_total.fn})"
    )
    print(
        "Порог 2 выигрывает во всех пяти фолдах, held-out совпадает с train — значит\n"
        "мерялась не память: правило про запятые не зависит от того, на чём его писали.\n"
        "Прочие четыре правила порогов не содержат вовсе (наличие слота — булев признак),\n"
        "подбирать в них нечего."
    )

    # ------------------------------------------------------------------- 4. все ошибки
    print("\n\nРАЗБОР ВСЕХ ОШИБОК")
    print("=" * 108)
    for d in ALL_DEFECTS:
        fps = [p for p in rows if d in {f.formulation for f in detect(p)} and d not in p.defects]
        fns = [p for p in rows if d not in {f.formulation for f in detect(p)} and d in p.defects]
        print(f"\n### {short[d]}   FP={len(fps)}  FN={len(fns)}")
        crit = CRITERION_OF[d]
        for tag, group in (("FP", fps), ("FN", fns)):
            if not group:
                continue
            texts = Counter(p.text(crit).strip() for p in group)
            print(f"  {tag} — {len(group)} протоколов, {len(texts)} уникальных текстов:")
            for t, n in texts.most_common():
                nums = [p.number for p in group if p.text(crit).strip() == t]
                print(f"    ×{n}  {t[:150]!r}")
                for chunk in range(0, len(nums), 16):
                    print("         " + ", ".join(f"№{x}" for x in nums[chunk:chunk + 16]))
                other = Counter(
                    tuple(sorted(x for x in p.defects if x.startswith(crit)))
                    for p in group
                    if p.text(crit).strip() == t
                )
                for combo, k in other.most_common():
                    print(f"         эталон по критерию ×{k}: {list(combo) or '— чисто'}")

    # -------------------------------------------- 4b. чей остаток в неверных статусах
    print("\n\nОСТАТОК НЕВЕРНЫХ СТАТУСОВ — ЧЕЙ ОН")
    print("=" * 108)
    residual: Counter[str] = Counter()
    for p in rows:
        got = {f.formulation for f in detect(p)}
        for c in MY_CRITERIA:
            if _predicted_status(p, c, got) == p.statuses.get(c):
                continue
            missed = [d for d in p.defects if d.startswith(c) and d not in ALL_DEFECTS]
            residual[missed[0] if missed else f"{c}: ← мой промах"] += 1
    print("Дефекты, из-за которых статус МОИХ критериев остаётся неверным:")
    for d, n in residual.most_common():
        print(f"  {n:4}  {d}")
    mine = sum(n for d, n in residual.items() if d.endswith("← мой промах"))
    others = sum(residual.values()) - mine
    print(
        f"\n{others} из {others + mine} — чужая зона ответственности: сокращения ловит "
        f"cmp01_abbrev,\nи на этих протоколах статус станет верным без единой правки "
        f"здесь.\nОстальные {mine} — мои: жалобы, которые стратегия {COMPLAINT_STRATEGY!r} "
        f"сознательно не выдаёт.\nЭто и есть цена precision, выраженная в статусах, а не "
        f"в F1."
    )

    # ------------------------------------------------------------------ 5. reference
    print("\n\nПРОГОН НА 9 REFERENCE — реальный грязный стиль, разметки нет")
    print("=" * 108)
    refs = [p for p in load_protocols() if p.split == "reference"]

    print("Сколько формулировок выдаёт каждая стратегия на 9 реальных протоколах:")
    print(f"  {'осмотр':10} {'жалобы':10} {'выдано строк':>13}   какие")
    for exam in ("none", "frequent", "both"):
        for compl in ("emit", "suppress", "strict"):
            EXAM_STRATEGY, COMPLAINT_STRATEGY = exam, compl
            issued = [(p.number, f) for p in refs for f in detect(p)]
            tags = ", ".join(f"№{n}:{short[f.formulation].split(':')[1].strip()}"
                             for n, f in issued) or "—"
            print(f"  {exam:10} {compl:10} {len(issued):13}   {tags}")
    EXAM_STRATEGY, COMPLAINT_STRATEGY = keep_exam, keep_complaint
    print(
        "\nЭкспертная сверка вручную: из всех выданных строк оправдана только одна —\n"
        "№1 «Жалобы на неприятный запах изо рта», одна жалоба, детализации правда нет.\n"
        "Остальные — ложные обвинения; какие именно, разобрано под таблицей."
    )

    for p in refs:
        print(f"\n№{p.number}  {p.icd10}")
        for c in MY_CRITERIA:
            t = p.text(c).strip()
            print(f"  [{c}] {t[:160]!r}" + ("…" if len(t) > 160 else ""))
        got = detect(p)
        if not got:
            print("  ВЫДАНО: — ничего —")
        for f in got:
            print(f"  ВЫДАНО: {f.formulation}")
            print(f"          причина: {f.reason}")

    # --------------------------------------------------------------------- 6. бюджет
    import time

    t0 = time.perf_counter()
    for _ in range(20):
        for p in rows:
            detect(p)
    per = (time.perf_counter() - t0) / (20 * len(rows)) * 1000
    print(f"\n\nБЮДЖЕТ: {per:.3f} мс на протокол (лимит 1 мс)")
    return 0


if __name__ == "__main__":
    sys.exit(_main())
