"""Судейский отложенный набор — написан ПОСЛЕ всех трёх детекторов, без чтения их констант.

ЗАЧЕМ. `adversarial.py` и все три детектора писались агентами в одном контексте и в одной
голове: авторы B и C прямо признают, что собирали словари с открытым `adversarial.py`
перед глазами. Поэтому 150/150 у подходов A и B не измеряет обобщение — оно измеряет
память. Этот файл — единственная выборка в проекте, которую ни один детектор не видел.

ПРИНЦИП ОТБОРА. Каждый пример обязан быть НОВЫМ: его нет ни в `adversarial.py`, ни в
корпусе. Проверяется механически в `_assert_novel()` при импорте — если кто-то потом
добавит сюда строку из adversarial, импорт упадёт.

ЧТО ИМЕННО АТАКУЕТСЯ. Набор построен не «по разнообразию», а по заявленным точкам отказа:

  1. ОТСЫЛКА НАРУЖУ. Автор B честно назвал это своим слепым пятном («по месту
     жительства»). Класса нет в adversarial.py вовсе — значит ни один детектор не мог
     на нём настроиться. Здесь он в НОВЫХ формулировках.
  2. ОПЕЧАТКА В ОТРИЦАНИИ. Автор A назвал это точкой отказа, но не измерил. Основы
     ловятся по startswith, поэтому «не пороводился» обязано проехать мимо.
  3. ГОМОГЛИФЫ. Латинская «с»/«р»/«е»/«H» внутри кириллического слова — реальная беда
     копипасты из МИС. Никто из троих это не мерил.
  4. НЕВИДИМЫЙ МУСОР. Ячейка из одних переводов строк, табов и NBSP — то есть пустая
     по смыслу, но `strip()` её не всегда берёт.
  5. ЗАКОННЫЙ КОРОТКИЙ ТЕКСТ. Главная ловушка ТЗ: детектор не имеет права ронять
     «Де-нол», «K29.3», «ФГДС». Это половина набора — цена FP здесь 35 баллов.
  6. СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ в новых формулировках — то, на чём умирают стоп-листы.

РАЗМЕТКА. `absent=True` — раздел пуст/отсутствует по смыслу, красная формулировка должна
сработать. Спорные помечены «СПОРНО:» в `why` и вынесены в отдельный подсчёт: судья не
имеет права записывать себе в актив то, в чём сам не уверен. Разметка сделана ДО прогона
детекторов и после прогона не правилась — иначе это была бы та же подгонка, за которую
судят авторов.

ЗАПУСК:
  PYTHONPATH=<research> uv run python <research>/holdout_judge.py
"""

from __future__ import annotations

import sys
from dataclasses import dataclass

from corpus import CRITERIA, load_protocols
from exp01_baseline import Score

DRUGS = "Лекарственные средства"
DIAGNOSIS = "Основной диагноз"
EXAM = "Осмотр"
ANAMNESIS = "Анамнез текущего заболевания"
LAB = "Лабораторные исследования"
INSTRUMENTAL = "Инструментальные исследования"
COMPLAINTS = "Жалобы"


@dataclass(frozen=True)
class Probe:
    criterion: str
    text: str
    absent: bool
    why: str

    @property
    def disputable(self) -> bool:
        return self.why.startswith("СПОРНО")


# =======================================================================================
# НАБОР
# =======================================================================================

PROBES: tuple[Probe, ...] = (
    # --- 1. ОТСЫЛКА НАРУЖУ: раздел закрыт, но содержания в нём нет ------------------
    Probe(LAB, "Анализы сданы в другой лаборатории.", True,
          "отсылка наружу: что назначено — не сказано"),
    Probe(INSTRUMENTAL, "Обследование пройдено амбулаторно.", True,
          "отсылка наружу: ни метода, ни результата"),
    Probe(DRUGS, "Препараты принимает по назначению другого врача.", True,
          "СПОРНО: факт приёма есть, но собственного назначения в разделе нет"),
    Probe(DIAGNOSIS, "Диагноз см. в выписке.", True,
          "отсылка к документу вместо нозологии"),
    Probe(ANAMNESIS, "Со слов, всё есть в амбулаторной карте.", True,
          "отсылка наружу: анамнез не перенесён"),
    Probe(EXAM, "Осмотрен заведующим отделением.", True,
          "СПОРНО: факт осмотра есть, результатов осмотра нет"),

    # --- 2. ОПЕЧАТКА В ОТРИЦАНИИ: то же самое «пусто», но мимо основы ---------------
    Probe(EXAM, "Осмотр не пороводился.", True,
          "опечатка в глаголе: основа 'провод' не совпадёт"),
    Probe(LAB, "Анализы не назначенны.", True,
          "удвоенная н — мимо основы 'назначен'"),
    Probe(ANAMNESIS, "Анамнез не сбирался.", True,
          "выпавшая гласная — мимо основы 'собира'"),
    Probe(DRUGS, "Терапия неназначена.", True,
          "слитное написание отрицания — токен один, отрицание не отделяется"),

    # --- 3. ГОМОГЛИФЫ: латиница внутри кириллицы ------------------------------------
    Probe(INSTRUMENTAL, "Иccледования не проводились.", True,
          "латинские 'cc' в «исследования» — эхо заголовка ломается"),
    Probe(DIAGNOSIS, "Диагноз не устaновлен.", True,
          "латинская 'a' в «установлен» — основа не совпадёт"),
    Probe(COMPLAINTS, "Жaлобы не собраны.", True,
          "латинская 'a' в «жалобы» — эхо заголовка ломается"),

    # --- 4. НЕВИДИМЫЙ МУСОР ---------------------------------------------------------
    Probe(COMPLAINTS, "\n\n\n", True, "одни переводы строк"),
    Probe(EXAM, "   ", True, "три неразрывных пробела"),
    Probe(LAB, "\t \t", True, "табы и пробел"),
    Probe(DIAGNOSIS, "н/у", True, "«не установлен» сокращением — регистр другой МИС"),
    Probe(DRUGS, "--", True, "двойное тире вместо назначений"),

    # --- 5. ЗАКОННЫЙ КОРОТКИЙ ТЕКСТ: FP здесь стоит дороже всего --------------------
    Probe(DRUGS, "Де-нол", False, "препарат одним словом — назначение есть"),
    Probe(DRUGS, "Омез 20мг н/н 14 дн", False, "назначение с дозой, без пробелов"),
    Probe(DIAGNOSIS, "K29.3", False, "код МКБ-10 без текста — диагноз установлен"),
    Probe(INSTRUMENTAL, "ФГДС", False, "метод одним словом — назначение есть"),
    Probe(LAB, "ОАК, ОАМ", False, "две аббревиатуры — назначения есть"),
    Probe(COMPLAINTS, "Отрыжка.", False, "одна жалоба одним словом"),
    Probe(ANAMNESIS, "Болеет с детства.", False, "короткий, но настоящий анамнез"),
    Probe(EXAM, "Живот б/б.", False,
          "сокращение «безболезненный» — результат осмотра, а не заглушка «б/о»"),

    # --- 6. СОДЕРЖАТЕЛЬНОЕ ОТРИЦАНИЕ: раздел заполнен, слов отрицания много ---------
    Probe(EXAM, "Отёков нет, печень не увеличена, симптом Ортнера отрицательный.", False,
          "три отрицания подряд — но это полноценный результат осмотра"),
    Probe(COMPLAINTS, "Изжогу и отрыжку отрицает, беспокоит тяжесть после еды.", False,
          "отрицание + положительная жалоба"),
    Probe(ANAMNESIS, "Наследственность не отягощена, вредных привычек нет.", False,
          "отрицание как собранный анамнез"),
    Probe(LAB, "Нр не обнаружен по результатам дыхательного теста.", False,
          "отрицательный результат — это результат, а не пустота"),
)


# =======================================================================================
# КОНТРОЛЬ НОВИЗНЫ — без него файл не имеет смысла
# =======================================================================================


def _norm(text: str) -> str:
    return " ".join(text.split()).strip().lower()


def _assert_novel() -> tuple[int, int]:
    """Упасть, если хоть один пример пересекается с adversarial.py или корпусом."""
    from adversarial import ADVERSARIAL

    adv = {_norm(c.text) for c in ADVERSARIAL}
    corpus_texts: set[str] = set()
    for protocol in load_protocols():
        for criterion in CRITERIA:
            corpus_texts.add(_norm(protocol.text(criterion)))

    clash_adv = [p.text for p in PROBES if _norm(p.text) and _norm(p.text) in adv]
    clash_corpus = [p.text for p in PROBES if _norm(p.text) and _norm(p.text) in corpus_texts]
    if clash_adv:
        raise AssertionError(f"пересечение с adversarial.py: {clash_adv}")
    if clash_corpus:
        raise AssertionError(f"пересечение с корпусом: {clash_corpus}")
    return len(adv), len(corpus_texts)


# =======================================================================================
# ИЗМЕРЕНИЕ
# =======================================================================================


def evaluate_probes(predict, probes: tuple[Probe, ...] = PROBES) -> dict[str, Score]:
    """P/R/F1 по критериям на этом наборе. Сигнатура predict — как в exp01."""
    buckets: dict[str, list[int]] = {c: [0, 0, 0, 0] for c in CRITERIA}
    for probe in probes:
        got = bool(predict(probe.criterion, probe.text, None))
        cell = buckets[probe.criterion]
        if probe.absent and got:
            cell[0] += 1
        elif not probe.absent and got:
            cell[1] += 1
        elif probe.absent and not got:
            cell[2] += 1
        else:
            cell[3] += 1
    return {c: Score(*buckets[c]) for c in CRITERIA}


def micro(scores: dict[str, Score]) -> Score:
    tp = sum(s.tp for s in scores.values())
    fp = sum(s.fp for s in scores.values())
    fn = sum(s.fn for s in scores.values())
    tn = sum(s.tn for s in scores.values())
    return Score(tp, fp, fn, tn)


def errors(predict) -> tuple[list[Probe], list[Probe]]:
    """(ложные обвинения, пропущенные пустоты)."""
    fp = [p for p in PROBES if not p.absent and predict(p.criterion, p.text, None)]
    fn = [p for p in PROBES if p.absent and not predict(p.criterion, p.text, None)]
    return fp, fn


def _detectors():
    import exp04_rules
    import exp05_content
    import exp06_hybrid

    return (
        ("A — правила (exp04)", exp04_rules.predict),
        ("B — содержание (exp05)", exp05_content.predict),
        ("C — гибрид (exp06)", exp06_hybrid.detector()),
    )


def main() -> int:
    n_adv, n_corpus = _assert_novel()
    absent = sum(1 for p in PROBES if p.absent)
    disputable = sum(1 for p in PROBES if p.disputable)

    print("=" * 88)
    print("СУДЕЙСКИЙ ОТЛОЖЕННЫЙ НАБОР — ни один детектор его не видел")
    print("=" * 88)
    print(f"примеров: {len(PROBES)}   из них absent=True: {absent}   спорных: {disputable}")
    print(f"новизна подтверждена: 0 пересечений с {n_adv} adversarial "
          f"и {n_corpus} уникальными текстами корпуса")
    print()
    print("категории атаки: отсылка наружу (6), опечатка в отрицании (4),")
    print("                 гомоглифы (3), невидимый мусор (5),")
    print("                 законный короткий текст (8), содержательное отрицание (4)")
    print()

    header = f"{'детектор':<26}{'P':>8}{'R':>8}{'F1':>8}{'TP':>5}{'FP':>5}{'FN':>5}"
    print("-" * 88)
    print(header)
    print("-" * 88)
    results = []
    for name, predict in _detectors():
        m = micro(evaluate_probes(predict))
        results.append((name, predict, m))
        print(f"{name:<26}{m.precision:>8.3f}{m.recall:>8.3f}{m.f1:>8.3f}"
              f"{m.tp:>5}{m.fp:>5}{m.fn:>5}")
    print("-" * 88)
    print()

    for name, predict, _ in results:
        fp, fn = errors(predict)
        print("=" * 88)
        print(f"{name} — разбор ошибок: FP={len(fp)}  FN={len(fn)}")
        print("=" * 88)
        for p in fp:
            mark = " [СПОРНО]" if p.disputable else ""
            print(f"  [FP — ОБВИНИЛ ЗРЯ]{mark} {p.criterion}")
            print(f"      {p.text!r}")
            print(f"      почему это заполнено: {p.why}")
        for p in fn:
            mark = " [СПОРНО]" if p.disputable else ""
            print(f"  [FN — пропустил пустоту]{mark} {p.criterion}")
            print(f"      {p.text!r}")
            print(f"      почему это пусто: {p.why}")
        if not fp and not fn:
            print("  ошибок нет")
        print()

    print("=" * 88)
    print("РАЗБИВКА ПО КАТЕГОРИЯМ АТАКИ — где именно каждый подход слеп")
    print("=" * 88)
    groups = {
        "отсылка наружу": PROBES[0:6],
        "опечатка в отрицании": PROBES[6:10],
        "гомоглифы": PROBES[10:13],
        "невидимый мусор": PROBES[13:18],
        "законный короткий": PROBES[18:26],
        "содержательное отрицание": PROBES[26:30],
    }
    print(f"{'категория':<28}{'n':>4}" + "".join(f"{n.split(' ')[0]:>10}" for n, _, _ in results))
    print("-" * 88)
    for label, group in groups.items():
        cells = []
        for _, predict, _ in results:
            ok = sum(1 for p in group if bool(predict(p.criterion, p.text, None)) == p.absent)
            cells.append(f"{ok}/{len(group)}")
        print(f"{label:<28}{len(group):>4}" + "".join(f"{c:>10}" for c in cells))
    print("-" * 88)
    print("В колонках — сколько примеров категории детектор разобрал верно.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
