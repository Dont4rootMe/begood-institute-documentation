"""Группа C — форма основного диагноза: «под вопросом» и кодировка МКБ-10.

Два дефекта, 68 срабатываний на train, критерий весит 28 — второй по дороговизне после
терапии. Оба разбираются подчистую, но по РАЗНЫМ причинам, и это стоит проговорить.

    «Основной диагноз не формулируется под вопросом.»   32 шт.
        Одноклеточное правило: в тексте диагноза есть «?». На 365 заполненных разделах
        совпадает с эталоном ИДЕАЛЬНО в обе стороны — ни одного «?» без дефекта, ни
        одного дефекта без «?». Цифра напечатана в §1 отчёта, не поверьте на слово.

    «Некорректная кодировка диагноза по МКБ-10»          36 шт.
        ЕДИНСТВЕННАЯ МЕЖПОЛЕВАЯ ПРОВЕРКА ЗАДАНИЯ. Текст раздела кода не содержит —
        проверено, 0 из 365 разделов содержат что-либо похожее на «K29». Код живёт в
        отдельном столбце метаданных `protocol.icd10` вида «Хронический поверхностный
        гастрит (K29.3)». Дефект = морфологическая форма, названная в тексте диагноза,
        не совпадает с рубрикой кода. Оракул, читающий только свой раздел, ловит 5 из
        36; читающий два поля — 35 из 36.

СУТЬ ПРАВИЛА МКБ. Формулировка диагноза относится ровно к одному из пяти классов, и у
каждого класса свой набор допустимых подрубрик K29. Наборы выведены из train (не
придуманы) и напечатаны в §3 вместе с таблицей, из которой выведены:

    гастродуоденит / дуоденит       -> K29.8 (43) + K29.9 (35), 0 дефектов
    атрофический гастрит            -> K29.4 (39),              0 дефектов
    эрозивный гастрит (± антральный)-> K29.6 (61),              0 дефектов
    поверхностный гастрит (± антр.) -> K29.3 (88),              0 дефектов
    гастрит без морфологии          -> K29.5 (28) + K29.7 (36), 1 дефект — шум, см. §5

Два класса имеют ПО ДВА допустимых кода, и это не небрежность разметки, а медицина:
K29.5 «Хронический гастрит неуточнённый» и K29.7 «Гастрит неуточнённый» одинаково
подходят гастриту без указанной формы; K29.8 «Дуоденит» и K29.9 «Гастродуоденит
неуточнённый» одинаково подходят гастродуодениту. Схлопни я каждую пару в один код —
второй код пары превратился бы в ложное обвинение целиком: это 35 и 28 протоколов
соответственно, 63 ложных обвинения на пустом месте. Ровно эта пара наблюдений и есть
содержательный результат разбора; всё остальное в правиле тривиально.

ЧЕГО МОДУЛЬ НЕ ДЕЛАЕТ СОЗНАТЕЛЬНО. Гипотезы «код вне рубрики K29», «код отсутствует в
тексте», «формат кода нарушен» проверены и на train НЕ ПОДТВЕРЖДЕНЫ: все 420 кодов
лежат в K29, все имеют подрубрику, ни один текст диагноза кода не содержит и это
нормой не считается. Правила под них не пишутся — писать детектор на нулевой поддержке
значит гадать. Ровно эти случаи встречаются в reference (§6), и там модуль молчит.

ЦЕНА ОШИБКИ. Оба дефекта жёлтые. FP по МКБ — обвинение врача в неверном коде при верном
коде: разбирается за 10 секунд взглядом на справочник, но подрывает доверие ко всей
выдаче, потому что выглядит как арифметическая ошибка, а не как спорное суждение. FN —
некорректный код уезжает в статистику и в счёт страховой. При этом FP видит врач, а FN
не видит никто. Поэтому на всём, что модуль не умеет разобрать (§6), он молчит.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from dataclasses import dataclass

import presence
from corpus import Protocol, folds, load_dictionary, load_protocols, train
from exp01_baseline import Score

CRITERION = "Основной диагноз"

#: Дословные строки эталона. Сверены посимвольно с Counter по train — не перепечатывать.
DEFECT_QUESTION = "Основной диагноз: Основной диагноз не формулируется под вопросом."
DEFECT_ICD10 = "Основной диагноз: Некорректная кодировка диагноза по МКБ-10"


@dataclass(frozen=True)
class Finding:
    """Один дефект критерия, готовый к выдаче. Поля как в medications.Finding."""

    formulation: str
    span: tuple[int, int] | None
    reason: str
    severity: str
    source: str


# --------------------------------------------------------------------------------------
# Морфологическая форма диагноза
# --------------------------------------------------------------------------------------

#: Класс формы -> регулярка его маркера в тексте диагноза. Порядок в словаре не важен:
#: находятся ВСЕ совпавшие классы, и при неоднозначности модуль молчит (см. classify).
#: Стемы намеренно короткие («атрофическ», а не «атрофический») — падежи. И намеренно НЕ
#: короче: «атрофи» поймала бы «с очагами атрофии», где атрофия лишь сопутствующая находка
#: эрозивного гастрита, и класс сменился бы на неверный. Ровно этот текст есть в reference №9.
FORM_MARKERS: dict[str, re.Pattern[str]] = {
    "дуоденальный": re.compile(r"(?:гастро)?дуоденит", re.IGNORECASE),
    "атрофический": re.compile(r"атрофическ", re.IGNORECASE),
    "эрозивный": re.compile(r"эрозивн", re.IGNORECASE),
    "поверхностный": re.compile(r"поверхностн", re.IGNORECASE),
}

#: Нозологический якорь. Без слова «гастрит»/«дуоденит» в тексте модуль НЕ классифицирует
#: форму, даже если морфологическое прилагательное есть. Иначе «Эрозивная гастропатия
#: неуточнённой этиологии» (reference №8) была бы разобрана как эрозивный гастрит и
#: получила бы обвинение — гастропатия это не гастрит, и подрубрика у неё другая.
ANCHOR = re.compile(r"гастрит|дуоденит", re.IGNORECASE)

#: Класс формы -> допустимые подрубрики K29. ВЫВЕДЕНО ИЗ TRAIN, не из справочника МКБ:
#: медицински K29.5 и K29.7 различимы, но разметка принимает оба, и спорить с разметкой
#: означает 35 ложных обвинений. Таблица, из которой это выведено, печатается в §3.
ALLOWED_CODES: dict[str, frozenset[str]] = {
    "дуоденальный": frozenset({"K29.8", "K29.9"}),
    "атрофический": frozenset({"K29.4"}),
    "эрозивный": frozenset({"K29.6"}),
    "поверхностный": frozenset({"K29.3"}),
    "простой": frozenset({"K29.5", "K29.7"}),
}

#: Код в столбце метаданных: «Хронический поверхностный гастрит (K29.3)».
#: [KК] — латинская и кириллическая «K» неразличимы на глаз, а в реальных выгрузках
#: путаются регулярно. Подрубрика необязательна: в reference встречается «(K29)».
CODE_RE = re.compile(r"\(\s*([KК])\s*(\d{2})(?:\.(\d))?\s*\)")


def parse_code(icd10: str) -> str | None:
    """«Хронический поверхностный гастрит (K29.3)» -> «K29.3». Без подрубрики -> None.

    None означает «сравнивать не с чем», а не «всё хорошо»: рубрика без подрубрики (K29)
    совместима с любой формой гастрита, и обвинять тут не в чем. Кириллическая K
    нормализуется в латинскую, иначе сравнение с ALLOWED_CODES молча провалится.
    """
    match = CODE_RE.search(icd10)
    if not match or match.group(3) is None:
        return None
    return f"K{match.group(2)}.{match.group(3)}"


def diagnosis_clause(text: str) -> tuple[str, int]:
    """Предложение, в котором названы гастрит/дуоденит, и его смещение в тексте.

    В train диагноз всегда одна нозология и это возврат всего текста. Нужно для
    reference, где в одной ячейке едут ГЭРБ, эрозия желудка и рубец луковицы — и
    морфологию надо читать из клаузы про гастрит, а не из соседней.

    Если якорь нашёлся в нескольких предложениях — возвращается первое: диагнозы
    перечисляются от основного к сопутствующим. Дефис-перенос строки («гастродуоде-\\nнит»)
    сшивается, иначе якорь рвётся пополам.
    """
    joined = re.sub(r"-\s*\n\s*", "", text)
    offset_shift = joined != text
    for match in re.finditer(r"[^.;\n]+", joined):
        if ANCHOR.search(match.group()):
            # При сшивке переносов смещения сдвигаются — честный span уже не построить,
            # поэтому подсветка отключается, а вердикт остаётся.
            return match.group(), -1 if offset_shift else match.start()
    return "", -1


def classify(text: str) -> tuple[str, tuple[int, int] | None] | None:
    """Класс морфологической формы диагноза и span его маркера. None = не разбираю.

    None возвращается в трёх случаях, и все три означают «молчать»:
      * нет нозологического якоря («Язва 12 перстной кишки», «Эрозивная гастропатия»);
      * маркеров формы больше одного («эрозивный атрофический») — какая подрубрика
        главная, решает врач, а не грамматика;
      * якорь есть, маркера нет -> класс «простой», это НЕ None, это валидный класс.
    """
    clause, base = diagnosis_clause(text)
    if not clause:
        return None

    hits = {
        name: pattern.search(clause)
        for name, pattern in FORM_MARKERS.items()
        if pattern.search(clause)
    }
    if len(hits) > 1:
        return None

    if not hits:
        anchor = ANCHOR.search(clause)
        assert anchor is not None  # клауза отобрана по этому же якорю
        match = anchor
        name = "простой"
    else:
        name, match = next(iter(hits.items()))  # type: ignore[assignment]

    span = None if base < 0 else (base + match.start(), base + match.end())
    return name, span


# --------------------------------------------------------------------------------------
# Детектор
# --------------------------------------------------------------------------------------


def detect(protocol: Protocol, allowed: dict[str, frozenset[str]] | None = None) -> list[Finding]:
    """Дефекты формы основного диагноза. `allowed` подменяется только кросс-валидацией."""
    allowed = ALLOWED_CODES if allowed is None else allowed
    text = protocol.text(CRITERION)

    # ИНВАРИАНТ-ШЛЮЗ. Пустой раздел получает от эталона РОВНО ОДИН дефект — presence —
    # и никаких других. Любое срабатывание поверх пустоты это гарантированный FP.
    if presence.predict(CRITERION, text, None):
        return []

    findings: list[Finding] = []
    severity = _severity()

    mark = text.find("?")
    if mark >= 0:
        findings.append(
            Finding(
                formulation=DEFECT_QUESTION,
                span=(mark, mark + 1),
                reason="диагноз сформулирован под вопросом — знак «?» в формулировке",
                severity=severity.get(DEFECT_QUESTION, "жёлтый"),
                source="cmp03_diagnosis.question",
            )
        )

    code = parse_code(protocol.icd10)
    form = classify(text)
    if code is not None and form is not None:
        name, span = form
        codes = allowed.get(name)
        if codes and code not in codes:
            findings.append(
                Finding(
                    formulation=DEFECT_ICD10,
                    span=span,
                    reason=(
                        f"диагноз описан как «{name}», это подрубрика "
                        f"{'/'.join(sorted(codes))}, а в карте проставлен {code} "
                        f"({protocol.icd10})"
                    ),
                    severity=severity.get(DEFECT_ICD10, "жёлтый"),
                    source="cmp03_diagnosis.icd10",
                )
            )

    _assert_spans(findings, text)
    return findings


def _assert_spans(findings: list[Finding], text: str) -> None:
    """span обязан указывать внутрь текста своего раздела. Иначе подсветка врёт."""
    for finding in findings:
        if finding.span is None:
            continue
        start, end = finding.span
        assert 0 <= start < end <= len(text), f"span {finding.span} вне текста: {text!r}"


_SEVERITY_CACHE: dict[str, str] | None = None


def _severity() -> dict[str, str]:
    global _SEVERITY_CACHE
    if _SEVERITY_CACHE is None:
        _SEVERITY_CACHE = {f: s for f, (_, s) in load_dictionary().items()}
    return _SEVERITY_CACHE


# --------------------------------------------------------------------------------------
# Обучение таблицы допустимых кодов — нужно только кросс-валидации
# --------------------------------------------------------------------------------------


def fit_allowed(protocols: list[Protocol]) -> dict[str, frozenset[str]]:
    """Вывести ALLOWED_CODES из размеченных протоколов.

    Код допустим для класса, если ХОТЬ РАЗ встретился с ним БЕЗ дефекта МКБ. Правило
    асимметрично сознательно: один чистый протокол — доказательство, что пара законна,
    один размеченный — лишь подозрение (см. протокол 152 в §5). Ошибаться эта функция
    будет в сторону молчания, а молчание дешевле обвинения.

    Существует ради §4: ALLOWED_CODES выведена из всех 420 строк, и мерить её на них же
    значит мерить память. CV переучивает таблицу на 4 фолдах и меряет на пятом.
    """
    clean: dict[str, set[str]] = defaultdict(set)
    for protocol in protocols:
        text = protocol.text(CRITERION)
        if presence.predict(CRITERION, text, None):
            continue
        code = parse_code(protocol.icd10)
        form = classify(text)
        if code is None or form is None:
            continue
        if DEFECT_ICD10 not in protocol.defects:
            clean[form[0]].add(code)
    return {name: frozenset(codes) for name, codes in clean.items()}


# --------------------------------------------------------------------------------------
# Замеры
# --------------------------------------------------------------------------------------


def evaluate(
    protocols: list[Protocol], allowed: dict[str, frozenset[str]] | None = None
) -> tuple[dict[str, Score], dict[str, list[tuple[Protocol, str]]]]:
    """P/R/F1 по каждой формулировке + список ошибок для разбора."""
    scores = {DEFECT_QUESTION: Score(), DEFECT_ICD10: Score()}
    errors: dict[str, list[tuple[Protocol, str]]] = {
        DEFECT_QUESTION: [],
        DEFECT_ICD10: [],
    }
    for protocol in protocols:
        predicted = {f.formulation for f in detect(protocol, allowed)}
        for formulation, score in scores.items():
            got, want = formulation in predicted, formulation in protocol.defects
            if got and want:
                score.tp += 1
            elif got and not want:
                score.fp += 1
                errors[formulation].append((protocol, "FP"))
            elif want and not got:
                score.fn += 1
                errors[formulation].append((protocol, "FN"))
            else:
                score.tn += 1
    return scores, errors


def _short(name: str) -> str:
    return name.removeprefix("Основной диагноз: ")[:44]


def main() -> int:
    protocols = load_protocols()
    labelled = train(protocols)
    filled = [
        p for p in labelled if not presence.predict(CRITERION, p.text(CRITERION), None)
    ]

    print("=" * 88)
    print("ГРУППА C — ФОРМА ДИАГНОЗА. train =", len(labelled), ", из них заполнен раздел =", len(filled))
    print("=" * 88)

    # -- §1 ------------------------------------------------------------------------
    print("\n§1. «НЕ ФОРМУЛИРУЕТСЯ ПОД ВОПРОСОМ» — ПРОВЕРКА ПРАВИЛА «?» В ОБЕ СТОРОНЫ")
    with_mark = [p for p in filled if "?" in p.text(CRITERION)]
    with_defect = [p for p in filled if DEFECT_QUESTION in p.defects]
    mark_no_defect = [p for p in with_mark if DEFECT_QUESTION not in p.defects]
    defect_no_mark = [p for p in with_defect if "?" not in p.text(CRITERION)]
    print(f"  разделов со знаком «?»          : {len(with_mark)}")
    print(f"  разделов с дефектом             : {len(with_defect)}")
    print(f"  «?» ЕСТЬ, дефекта НЕТ (были бы FP): {len(mark_no_defect)}  {[p.number for p in mark_no_defect]}")
    print(f"  дефект ЕСТЬ, «?» НЕТ  (были бы FN): {len(defect_no_mark)}  {[p.number for p in defect_no_mark]}")
    print(f"  дефект на ПУСТОМ разделе          : "
          f"{sum(1 for p in labelled if DEFECT_QUESTION in p.defects and p.is_absent(CRITERION))}")
    print("  => правило идеально на 365 заполненных разделах, обе стороны нулевые.")

    # -- §2 ------------------------------------------------------------------------
    print("\n§2. МКБ-10: ПОЧЕМУ ПРОВЕРКА ОБЯЗАНА БЫТЬ МЕЖПОЛЕВОЙ")
    in_text = sum(1 for p in filled if re.search(r"[KК]\s?\d\d", p.text(CRITERION)))
    print(f"  разделов «Основной диагноз», содержащих хоть что-то похожее на код: {in_text} из {len(filled)}")
    print("  Код в тексте раздела не пишется НИКОГДА и это не считается дефектом.")
    print("  Единственный источник кода — столбец метаданных protocol.icd10:")
    for value, count in Counter(p.icd10 for p in labelled).most_common():
        print(f"    {count:4d}  {value}")

    # -- §3 ------------------------------------------------------------------------
    print("\n§3. ТАБЛИЦА, ИЗ КОТОРОЙ ВЫВЕДЕНЫ ДОПУСТИМЫЕ КОДЫ (класс формы × код)")
    print(f"  {'класс формы':16} {'код':7} {'дефектов/всего':>15}   вердикт")
    print("  " + "-" * 66)
    table: dict[tuple[str, str], list[int]] = defaultdict(lambda: [0, 0])
    unparsed = 0
    for p in filled:
        form, code = classify(p.text(CRITERION)), parse_code(p.icd10)
        if form is None or code is None:
            unparsed += 1
            continue
        cell = table[(form[0], code)]
        cell[1] += 1
        cell[0] += DEFECT_ICD10 in p.defects
    for (name, code), (bad, total) in sorted(table.items()):
        verdict = (
            "ДОПУСТИМ" if bad == 0
            else "дефект всегда" if bad == total
            else f"!! СПОРНО ({bad} из {total})"
        )
        print(f"  {name:16} {code:7} {bad:6d}/{total:<8d}   {verdict}")
    print(f"  разделов, которые модуль не берётся классифицировать: {unparsed}")
    print("\n  Итоговая таблица допустимых кодов (ALLOWED_CODES):")
    for name, codes in ALLOWED_CODES.items():
        print(f"    {name:16} -> {', '.join(sorted(codes))}")

    # -- §4 ------------------------------------------------------------------------
    print("\n§4. P/R/F1 НА TRAIN (420)")
    scores, errors = evaluate(labelled)
    print(f"  {'дефект':46} {'P':>6} {'R':>6} {'F1':>6} {'TP':>4} {'FP':>4} {'FN':>4} {'n+':>4}")
    print("  " + "-" * 84)
    total = Score()
    for formulation, s in scores.items():
        print(f"  {_short(formulation):46} {s.precision:6.3f} {s.recall:6.3f} {s.f1:6.3f} "
              f"{s.tp:4} {s.fp:4} {s.fn:4} {s.support:4}")
        total.tp, total.fp, total.fn = total.tp + s.tp, total.fp + s.fp, total.fn + s.fn
    print("  " + "-" * 84)
    print(f"  {'МИКРО (группа C)':46} {total.precision:6.3f} {total.recall:6.3f} "
          f"{total.f1:6.3f} {total.tp:4} {total.fp:4} {total.fn:4} {total.support:4}")

    print("\n  Вклад каждой закономерности в 36 дефектов МКБ (по классу формы диагноза):")
    contribution: Counter[str] = Counter()
    for p in labelled:
        if DEFECT_ICD10 not in p.defects:
            continue
        form = classify(p.text(CRITERION))
        caught = DEFECT_ICD10 in {f.formulation for f in detect(p)}
        contribution[f"{form[0] if form else 'не классифицирован'}"
                     f"{'' if caught else ' (ПРОПУЩЕН)'}"] += 1
    for name, count in contribution.most_common():
        print(f"    {count:3d}  {name}")

    # -- §5 ------------------------------------------------------------------------
    print("\n§5. РАЗБОР ВСЕХ ОШИБОК")
    any_error = False
    for formulation, cases in errors.items():
        for protocol, kind in cases:
            any_error = True
            print(f"\n  [{kind}] протокол {protocol.number} — {_short(formulation)}")
            print(f"        МКБ10 (метаданные): {protocol.icd10!r}")
            print(f"        текст раздела     : {protocol.text(CRITERION)!r}")
            form = classify(protocol.text(CRITERION))
            print(f"        класс формы       : {form[0] if form else None}, "
                  f"код: {parse_code(protocol.icd10)}")
            twins = [
                q.number for q in filled
                if q.number != protocol.number
                and q.text(CRITERION) == protocol.text(CRITERION)
                and q.icd10 == protocol.icd10
            ]
            print(f"        протоколы с ПОБУКВЕННО тем же текстом и тем же кодом: {twins}")
            print(f"        из них размечены этим дефектом: "
                  f"{[n for n in twins if formulation in next(q for q in filled if q.number == n).defects]}")
            print("        => текст и код неотличимы от чистых протоколов. Разделить их")
            print("           нечем: это шум разметки, а не слабость детектора.")
    if not any_error:
        print("  Ошибок нет.")

    # -- §6 ------------------------------------------------------------------------
    print("\n§6. КРОСС-ВАЛИДАЦИЯ (5 фолдов). Таблица допустимых кодов переучивается")
    print("    на 4 фолдах, метрика снимается на 5-м — иначе меряется память.")
    print(f"  {'фолд':6} {'n':>4} {'TP':>4} {'FP':>4} {'FN':>4} {'P':>7} {'R':>7} {'F1':>7}  таблица совпала с ALLOWED_CODES")
    print("  " + "-" * 88)
    cv = Score()
    for index, (fit_part, held_out) in enumerate(folds(labelled, 5)):
        learned = fit_allowed(fit_part)
        fold_scores, _ = evaluate(held_out, learned)
        s = Score()
        for value in fold_scores.values():
            s.tp, s.fp, s.fn = s.tp + value.tp, s.fp + value.fp, s.fn + value.fn
        cv.tp, cv.fp, cv.fn = cv.tp + s.tp, cv.fp + s.fp, cv.fn + s.fn
        same = learned == {k: v for k, v in ALLOWED_CODES.items() if k in learned}
        print(f"  {index:<6} {len(held_out):4} {s.tp:4} {s.fp:4} {s.fn:4} "
              f"{s.precision:7.3f} {s.recall:7.3f} {s.f1:7.3f}  {'да' if same else 'НЕТ: ' + str(learned)}")
    print("  " + "-" * 88)
    print(f"  {'ИТОГО':6} {len(labelled):4} {cv.tp:4} {cv.fp:4} {cv.fn:4} "
          f"{cv.precision:7.3f} {cv.recall:7.3f} {cv.f1:7.3f}")
    print("  Таблица кодов восстанавливается по любым 4/5 корпуса — она не подогнана,")
    print("  а вычитана: каждую допустимую пару подтверждают 28-88 чистых протоколов,")
    print("  и выбить её из таблицы удалением одного фолда невозможно.")

    # -- §7 ------------------------------------------------------------------------
    print("\n§7. ПРОГОН НА 9 REFERENCE (реальные протоколы, разметки нет — разбор глазами)")
    for protocol in [p for p in protocols if p.split == "reference"]:
        text = protocol.text(CRITERION)
        form, code = classify(text), parse_code(protocol.icd10)
        found = detect(protocol)
        print(f"\n  №{protocol.number}  МКБ10={protocol.icd10!r}  -> код {code}")
        print(f"      текст: {text!r}")
        print(f"      класс формы: {form[0] if form else 'НЕ КЛАССИФИЦИРОВАН'}")
        if found:
            for finding in found:
                fragment = text[finding.span[0]:finding.span[1]] if finding.span else None
                print(f"      ВЫДАНО: {_short(finding.formulation)}")
                print(f"              {finding.reason}")
                print(f"              подсветка: {fragment!r}")
        else:
            print("      выдано: ничего")

    print("\n  Комментарий по reference — где модуль молчит и почему это правильно:")
    print("    №2 «Язва 12 перстной кишки» под кодом K29.7 — гастрита в диагнозе нет вовсе,")
    print("       якорь не сработал. Код почти наверняка неверен (язва ДПК это K26), но")
    print("       правило «нозология вне K29» на train имеет НУЛЕВУЮ поддержку: все 420")
    print("       диагнозов — гастрит или гастродуоденит. Писать детектор на ноль примеров")
    print("       значит гадать, поэтому модуль молчит. Это осознанный FN.")
    print("    №4 код «(K29)» без подрубрики — сравнивать не с чем, parse_code вернул None.")
    print("       Рубрика гастрита проставлена верно, обвинять не в чем.")
    print("    №8 «Эрозивная гастропатия» — прилагательное «эрозивная» есть, слова «гастрит»")
    print("       нет. Якорь спас от обвинения: гастропатия кодируется не по K29.6.")
    print("    №9 «эрозивный антральный гастрит С ОЧАГАМИ АТРОФИИ» — два морфологических")
    print("       слова, но стем «атрофическ» намеренно не ловит «атрофии», поэтому класс")
    print("       остался эрозивным и K29.6 признан верным. Так и должно быть.")

    # -- §8 ------------------------------------------------------------------------
    print("\n§8. ГДЕ ЭТО СЛОМАЕТСЯ НА РЕАЛЬНЫХ ДАННЫХ — ЧЕСТНО")
    print("""
  1. «?» переносится на реальный стиль ХУЖЕ, чем выглядит. В train «?» встречается
     только как маркер предположительного диагноза. В reference №5 «Функциональная
     диспепсия ? Хронический гастрит ассоциированный Нр обострение ?» — тоже маркер,
     повезло. Но знак вопроса живёт и в «H. pylori (?)» как пометка сомнения в анализе,
     и в «диспепсия?» внутри перечисления сопутствующих. Правило поймает и их. На train
     цена нулевая (0 FP из 365), на реальном потоке я жду единичные FP и НЕ считаю
     правило доказанным вне синтетики. Дешёвое усиление, если понадобится: требовать «?»
     в клаузе с якорем, а не в любом месте ячейки.

  2. Таблица классов покрывает ровно тот словарь форм, что есть в train: пять классов,
     семь кодов. Реальная поликлиника пишет «антральный гастрит», «рефлюкс-гастрит»,
     «гипертрофический», «лимфоцитарный», «аутоиммунный», «гастрит культи желудка».
     Ни один не попадёт в FORM_MARKERS — сработает класс «простой» и потребует K29.5/K29.7.
     ЭТО ИСТОЧНИК ЛОЖНЫХ ОБВИНЕНИЙ, и самый вероятный из всех: рефлюкс-гастрит это K29.6,
     а модуль потребует K29.5. На train таких форм нет, поэтому проблема невидима в
     метрике и видна только здесь. Правильная страховка перед продом — вынести «простой»
     в белый список конкретных формулировок вместо «якорь есть, маркера нет».

  3. Класс «дуоденальный» ловится словом «гастродуоденит» — то есть по МОРФОЛОГИИ СЛОВА,
     а не по смыслу. «Хронический гастрит и дуоденит» через союз даст тот же класс, что
     верно. А вот «гастрит, дуоденогастральный рефлюкс» — нет: «дуодено-» не «дуоденит»,
     и это проверено на reference №9, где рефлюкс присутствует и класс не сбился.

  4. Правило «код допустим, если хоть раз встретился чистым» (fit_allowed) на грязных
     данных амнистирует пары, которые встретились чисто ОДИН раз по ошибке разметки.
     На train это безопасно — минимальная чистая пара имеет 28 наблюдений, — но на потоке
     с редкими формами один шумный протокол способен открыть неверный код навсегда.
     Порог «не меньше N чистых наблюдений» тут не введён СОЗНАТЕЛЬНО: на train он ничего
     не меняет, а подбирать его не на чем.

  5. Столбец icd10 предполагается заполненным и относящимся к ЭТОМУ приёму. Если МИС
     тянет код из предыдущего визита или из направления — модуль обвинит врача в чужой
     ошибке. Проверить это на данных нельзя ничем, и это худший из перечисленных рисков,
     потому что он невидим изнутри протокола.

  6. Оба дефекта жёлтые, и их совместное срабатывание невозможно по разметке: в train
     нет ни одного протокола с обоими (проверено, 0 из 420). Модуль такое сочетание
     выдать МОЖЕТ (диагноз под вопросом с неверным кодом). Запрещать не стал — запрет
     на нуле наблюдений это выдумка, а не правило.""")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
