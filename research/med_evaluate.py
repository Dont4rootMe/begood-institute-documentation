"""Замер критерия «Лекарственные средства» и СКВОЗНЫХ метрик §11.

Три вопроса, три раздела, и ни один из них не отвечает за другой:

  А. Семь формулировок класса A — P/R/F1 на train. Это цифра модуля.
  Б. СТАТУС критерия на 420 протоколах. Это цифра, которую видит эксперт: ему всё равно,
     какая именно формулировка сработала, ему важен цвет.
  В. СКВОЗНЫЕ метрики §11 — F1 дефектов, доля верных статусов, MAE балла, доля верных
     уровней — ДО и ПОСЛЕ. «До» = только presence.py по семи критериям. «После» = то же
     самое плюс полный критерий «Лекарственные средства».

Правило вычета проверено на данных, а не взято на веру: красный списывает весь вес,
жёлтый — ceil(вес/2), балл = 100 − сумма списаний. На всех 420 размеченных строках
формула воспроизводит «Балл СКК» без единого расхождения (печатается ниже).
"""

from __future__ import annotations

import collections
import math
import sys
import time

from corpus import CRITERIA, PRESENCE_DEFECT, WEIGHTS, Protocol, load_protocols, train
from exp01_baseline import Score
from meds import DATASET_ONLY
from medications import (
    ALL_SEVERITY,
    CRITERION,
    deduction,
    detect_medication_defects,
    status,
)
from presence import detect_absence

#: Семь формулировок класса A — ровно те, что перечислены в задании, в порядке частоты.
CLASS_A: tuple[str, ...] = (
    "Лекарственные средства: Продолжительность курса указана не для всех препаратов.",
    "Лекарственные средства: Современные стандарты лечения не предполагают назначения "
    "гомеопатических препаратов.",
    "Лекарственные средства: При назначении лекарственных препаратов необходимо указать "
    "их МНН.",
    "Лекарственные средства: Нецелесообразно одновременное применение 2 препаратов с "
    "одинаковым действием.",
    "Лекарственные средства: Кратность приёма указана некорректно/не указана для части "
    "препаратов.",
    "Лекарственные средства: Доза указана некорректно/не указана для части препаратов.",
    "Лекарственные средства: Не указана продолжительность терапии ни для одного "
    "препарата.",
)

#: Пороги уровня. Выведены из train, а не из ТЗ: «плохой» ≤58, «средний» 60–86,
#: «хороший» ≥94. Границы попадают в разрывы, поэтому 90 и 60 — ВЫБОР, а не факт;
#: на train он даёт 420/420, но протокола с баллом 87..93 в корпусе просто нет.
LEVEL_CUTS: tuple[tuple[int, str], ...] = ((90, "хороший"), (60, "средний"), (0, "плохой"))


def level_of(score: int) -> str:
    for cut, name in LEVEL_CUTS:
        if score >= cut:
            return name
    return "плохой"


def gold_status(protocol: Protocol, criterion: str) -> str:
    return protocol.statuses[criterion]


# ═══════════════════════════════════════════════════════════════════════════════════════
# ДВИЖОК
# ═══════════════════════════════════════════════════════════════════════════════════════


def engine(protocol: Protocol, with_medications: bool) -> dict[str, list[str]]:
    """Дефекты, которые движок выдаёт по протоколу, по критериям.

    `with_medications=False` — базлайн §11: только детекция пустоты по семи критериям.
    `with_medications=True`  — то же, но критерий «Лекарственные средства» отдан
    полному конвейеру `medications.py` (шлюз пустоты внутри него же).
    """
    out: dict[str, list[str]] = {}
    for criterion in CRITERIA:
        text = protocol.text(criterion)
        if with_medications and criterion == CRITERION:
            out[criterion] = [f.formulation for f in detect_medication_defects(text)]
        else:
            out[criterion] = (
                [PRESENCE_DEFECT[criterion]] if detect_absence(criterion, text).absent else []
            )
    return out


def severity_of(formulation: str) -> str:
    """Тяжесть формулировки. Presence-дефекты все красные, дефекты критерия — по
    справочнику. Две строки DATASET_ONLY в справочнике отсутствуют; жёлтая тяжесть для
    них ПОДТВЕРЖДЕНА разметкой (см. ассерт в `_check_severity_assumption`)."""
    if formulation in ALL_SEVERITY:
        return ALL_SEVERITY[formulation]
    return "красный" if formulation in PRESENCE_DEFECT.values() else "жёлтый"


def scorecard(predicted: dict[str, list[str]]) -> tuple[dict[str, str], int, str]:
    """Статусы, балл и уровень из набора выданных дефектов."""
    statuses: dict[str, str] = {}
    for criterion in CRITERIA:
        severities = {severity_of(f) for f in predicted[criterion]}
        statuses[criterion] = (
            "красный" if "красный" in severities
            else "жёлтый" if severities
            else "зелёный"
        )
    score = 100 - sum(deduction(statuses[c], WEIGHTS[c]) for c in CRITERIA)
    return statuses, score, level_of(score)


# ═══════════════════════════════════════════════════════════════════════════════════════
# ПРОВЕРКИ ДОПУЩЕНИЙ
# ═══════════════════════════════════════════════════════════════════════════════════════


def _check_scoring_rule(rows: list[Protocol]) -> tuple[int, int]:
    """Правило вычета против «Балл СКК» эталона. Расхождений должно быть 0."""
    bad = 0
    for p in rows:
        expected = 100 - sum(deduction(p.statuses[c], WEIGHTS[c]) for c in CRITERIA)
        if expected != p.score:
            bad += 1
    return len(rows) - bad, len(rows)


def _check_level_rule(rows: list[Protocol]) -> tuple[int, int]:
    return sum(level_of(p.score) == p.level for p in rows), len(rows)


def _check_severity_assumption(rows: list[Protocol]) -> tuple[int, int]:
    """Статус критерия, восстановленный из ЭТАЛОННЫХ дефектов, против эталонного статуса.

    Проверяет ровно одно допущение: что две строки DATASET_ONLY — жёлтые. В справочнике
    их нет, тяжесть взята из того, что протоколы, где только они и стоят, размечены
    жёлтым. Если допущение неверно, здесь будут расхождения.

    Тяжесть берётся ИЗ САМОГО СПРАВОЧНИКА (reference.xlsx), а не из `severity_of`:
    иначе проверка мерила бы полноту нашей таблицы по шести чужим критериям, а не то
    допущение, ради которого она написана.
    """
    from corpus import load_dictionary

    dictionary = load_dictionary()

    def severity(formulation: str) -> str:
        entry = dictionary.get(formulation)
        if entry is not None:
            return entry[1]
        # Нет в справочнике — это ровно две строки DATASET_ONLY. Допущение: жёлтые.
        assert formulation in DATASET_ONLY, f"неизвестная формулировка: {formulation!r}"
        return "жёлтый"

    ok = 0
    for p in rows:
        for c in CRITERIA:
            mine = {severity(d) for d in p.defects if d.startswith(c + ":")}
            derived = (
                "красный" if "красный" in mine else "жёлтый" if mine else "зелёный"
            )
            ok += derived == p.statuses[c]
    return ok, len(rows) * len(CRITERIA)


def _check_gate(rows: list[Protocol]) -> tuple[int, int]:
    """Инвариант шлюза: у протокола с дефектом пустоты терапии эталон не ставит ничего
    ещё по этому критерию."""
    empty = [p for p in rows if PRESENCE_DEFECT[CRITERION] in p.defects]
    leaks = [
        p for p in empty
        if len([d for d in p.defects if d.startswith(CRITERION + ":")]) > 1
    ]
    return len(empty), len(leaks)


# ═══════════════════════════════════════════════════════════════════════════════════════
# РАЗДЕЛ А — СЕМЬ ФОРМУЛИРОВОК
# ═══════════════════════════════════════════════════════════════════════════════════════


def per_defect(rows: list[Protocol]) -> tuple[dict[str, Score], dict[str, list[str]]]:
    scores = {f: Score() for f in CLASS_A}
    errors: dict[str, list[str]] = collections.defaultdict(list)
    for p in rows:
        got = {f.formulation for f in detect_medication_defects(p.text(CRITERION))}
        want = {d for d in p.defects if d.startswith(CRITERION + ":")}
        for formulation in CLASS_A:
            s = scores[formulation]
            if formulation in got and formulation in want:
                s.tp += 1
            elif formulation in got:
                s.fp += 1
                errors[formulation].append(f"FP №{p.number}")
            elif formulation in want:
                s.fn += 1
                errors[formulation].append(f"FN №{p.number}")
            else:
                s.tn += 1
    return scores, errors


# ═══════════════════════════════════════════════════════════════════════════════════════
# РАЗДЕЛ В — СКВОЗНЫЕ МЕТРИКИ
# ═══════════════════════════════════════════════════════════════════════════════════════


class EndToEnd:
    """Четыре числа §11 по одному прогону движка."""

    def __init__(self, rows: list[Protocol], with_medications: bool) -> None:
        self.defect = Score()
        status_ok = 0
        protocol_status_ok = 0
        level_ok = 0
        abs_error = 0

        for p in rows:
            predicted = engine(p, with_medications)
            flat = {f for defects in predicted.values() for f in defects}
            gold = set(p.defects)

            self.defect.tp += len(flat & gold)
            self.defect.fp += len(flat - gold)
            self.defect.fn += len(gold - flat)

            statuses, score, level = scorecard(predicted)
            per_criterion = sum(statuses[c] == p.statuses[c] for c in CRITERIA)
            status_ok += per_criterion
            protocol_status_ok += per_criterion == len(CRITERIA)
            level_ok += level == p.level
            abs_error += abs(score - (p.score or 0))

        n = len(rows)
        self.status_rate = status_ok / (n * len(CRITERIA))
        self.protocol_status_rate = protocol_status_ok / n
        self.level_rate = level_ok / n
        self.mae = abs_error / n


# ═══════════════════════════════════════════════════════════════════════════════════════
# ОТЧЁТ
# ═══════════════════════════════════════════════════════════════════════════════════════

W = 100


def rule(char: str = "=") -> None:
    print(char * W)


def main() -> int:
    rows = train(load_protocols())

    rule()
    print("КРИТЕРИЙ «ЛЕКАРСТВЕННЫЕ СРЕДСТВА» — ИТОГОВЫЙ ЗАМЕР")
    rule()
    print(f"train: {len(rows)} размеченных протоколов, вес критерия {WEIGHTS[CRITERION]} из 100")

    # ── допущения ────────────────────────────────────────────────────────────────────
    print("\nДОПУЩЕНИЯ, ПРОВЕРЕННЫЕ НА ДАННЫХ (не на веру)")
    ok, total = _check_scoring_rule(rows)
    print(f"  правило вычета воспроизводит «Балл СКК»          {ok}/{total}")
    ok, total = _check_level_rule(rows)
    print(f"  пороги уровня воспроизводят «Оценка СКК»         {ok}/{total}")
    ok, total = _check_severity_assumption(rows)
    print(f"  тяжесть (вкл. две строки DATASET_ONLY = жёлтый)  {ok}/{total} решений")
    empty, leaks = _check_gate(rows)
    print(f"  инвариант шлюза: пустых разделов {empty}, из них с лишними дефектами {leaks}")

    # ── А ────────────────────────────────────────────────────────────────────────────
    print()
    rule("─")
    print("А. СЕМЬ ФОРМУЛИРОВОК КЛАССА A — P/R/F1 НА TRAIN")
    rule("─")
    scores, errors = per_defect(rows)
    print(f"{'формулировка':64} {'тяж.':>7} {'P':>6} {'R':>6} {'F1':>6} {'TP':>4} {'FP':>4} {'FN':>4}")
    print("-" * W)
    micro = Score()
    for formulation in CLASS_A:
        s = scores[formulation]
        short = formulation.split(": ", 1)[1]
        mark = " *" if formulation in DATASET_ONLY else ""
        print(
            f"{(short + mark)[:64]:64} {ALL_SEVERITY[formulation]:>7} "
            f"{s.precision:6.3f} {s.recall:6.3f} {s.f1:6.3f} {s.tp:4} {s.fp:4} {s.fn:4}"
        )
        micro.tp += s.tp
        micro.fp += s.fp
        micro.fn += s.fn
    print("-" * W)
    print(
        f"{'МИКРО (семь формулировок)':64} {'':>7} "
        f"{micro.precision:6.3f} {micro.recall:6.3f} {micro.f1:6.3f} "
        f"{micro.tp:4} {micro.fp:4} {micro.fn:4}"
    )
    print("  * — формулировки, которых нет в закрытом справочнике (meds.DATASET_ONLY),")
    print("      выдаются дословно как в датасете; правится в одном месте.")

    if any(errors.values()):
        print("\n  ОШИБКИ ПОИМЁННО")
        for formulation, items in errors.items():
            if items:
                print(f"    {formulation.split(': ', 1)[1][:70]}")
                print(f"      {', '.join(items[:20])}")
    else:
        print("\n  ошибок на train нет — и это НЕ доказательство качества:")
        print("  синтетика собрана вырезанием слота из шаблонов, детекторы писались,")
        print("  глядя на неё. Честная оценка — в med_holdout.py и на reference.")

    # ── Б ────────────────────────────────────────────────────────────────────────────
    print()
    rule("─")
    print("Б. СТАТУС КРИТЕРИЯ «ЛЕКАРСТВЕННЫЕ СРЕДСТВА» — ДОЛЯ ВЕРНЫХ ИЗ 420")
    rule("─")
    matrix: dict[tuple[str, str], int] = collections.Counter()
    for p in rows:
        got = status(detect_medication_defects(p.text(CRITERION)))
        matrix[(p.statuses[CRITERION], got)] += 1
    colours = ("зелёный", "жёлтый", "красный")
    print(f"{'эталон \\ движок':>18}" + "".join(f"{c:>10}" for c in colours) + f"{'всего':>10}")
    for want in colours:
        row = [matrix[(want, got)] for got in colours]
        print(f"{want:>18}" + "".join(f"{v:10}" for v in row) + f"{sum(row):10}")
    correct = sum(matrix[(c, c)] for c in colours)
    print(f"\n  верных статусов: {correct}/{len(rows)} = {correct / len(rows):.3f}")

    # ── В ────────────────────────────────────────────────────────────────────────────
    print()
    rule("─")
    print("В. СКВОЗНЫЕ МЕТРИКИ §11 — ДО И ПОСЛЕ")
    rule("─")
    before = EndToEnd(rows, with_medications=False)
    after = EndToEnd(rows, with_medications=True)
    print(f"{'метрика':46}{'ДО (только presence)':>24}{'ПОСЛЕ':>16}{'Δ':>12}")
    print("-" * W)

    def line(name: str, a: float, b: float, fmt: str = "{:.3f}", better_up: bool = True) -> None:
        delta = b - a
        sign = "+" if delta >= 0 else ""
        good = (delta > 0) == better_up and delta != 0
        mark = "  ↑" if good else ("  ↓" if delta and not good else "   ")
        print(f"{name:46}{fmt.format(a):>24}{fmt.format(b):>16}{sign + fmt.format(delta):>12}{mark}")

    line("F1 дефектов (микро, все 7 критериев)", before.defect.f1, after.defect.f1)
    line("  precision", before.defect.precision, after.defect.precision)
    line("  recall", before.defect.recall, after.defect.recall)
    line("доля верных статусов (протокол×критерий)", before.status_rate, after.status_rate)
    line("доля протоколов со ВСЕМИ верными статусами",
         before.protocol_status_rate, after.protocol_status_rate)
    line("MAE балла СКК", before.mae, after.mae, "{:.1f}", better_up=False)
    line("доля верных уровней", before.level_rate, after.level_rate)
    print("-" * W)
    print(f"  TP/FP/FN дефектов  ДО:    {before.defect.tp}/{before.defect.fp}/{before.defect.fn}")
    print(f"  TP/FP/FN дефектов  ПОСЛЕ: {after.defect.tp}/{after.defect.fp}/{after.defect.fn}")

    # ── бюджет ───────────────────────────────────────────────────────────────────────
    texts = [p.text(CRITERION) for p in rows]
    start = time.perf_counter()
    for _ in range(3):
        for text in texts:
            detect_medication_defects(text)
    micros = (time.perf_counter() - start) / (3 * len(texts)) * 1e6
    print()
    rule("─")
    print(
        f"БЮДЖЕТ: {micros:.0f} мкс на протокол (лимит 1000) — "
        f"{'УКЛАДЫВАЕТСЯ' if micros < 1000 else 'НЕ УКЛАДЫВАЕТСЯ'}"
    )
    print("  весь критерий целиком: шлюз presence + один разбор поля + три детектора")

    # ── span ─────────────────────────────────────────────────────────────────────────
    print()
    rule("─")
    print("ПОДСВЕТКА: проверка span на ВСЕХ протоколах корпуса (609)")
    rule("─")
    everything = load_protocols()
    total_findings = with_span = degenerate = 0
    for p in everything:
        text = p.text(CRITERION)
        for f in detect_medication_defects(text):
            total_findings += 1
            if f.span is None:
                continue
            with_span += 1
            fragment = text[f.span[0]:f.span[1]]
            # Осмысленный фрагмент: непуст, без ведущих/хвостовых пробелов, содержит букву.
            if (
                not fragment.strip()
                or fragment != fragment.strip()
                or not any(ch.isalpha() for ch in fragment)
            ):
                degenerate += 1
                print(f"  ⚠ №{p.number}: вырожденный span {f.span} → {fragment!r}")
    print(f"  findings: {total_findings}, из них со span: {with_span}")
    print(f"  вырожденных (пустой / с краевыми пробелами / без букв): {degenerate}")
    print("  границы внутри текста проверяются ассертом в medications._assert_consistent")

    return 0


if __name__ == "__main__":
    sys.exit(main())
