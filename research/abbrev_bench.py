"""Общий стенд для сравнения подходов к детекции сокращений.

Каждый кандидат (морфология, токенизатор, автомат, свои правила) меряется ОДНИМ И ТЕМ ЖЕ
кодом на ОДНИХ И ТЕХ ЖЕ данных, иначе цифры несопоставимы.

Меряем ДВЕ вещи, и вторая не менее важна первой:
  * КАЧЕСТВО — P/R/F1 по двум формулировкам эталона;
  * СКОРОСТЬ — микросекунды на раздел, потому что это уходит в лёгкий уровень движка,
    который срабатывает на каждое нажатие клавиши. Библиотека, дающая +0.02 F1 ценой
    50 мс на вызов, для нас бесполезна.

Отдельно меряется ХОЛОДНЫЙ СТАРТ: морфологические словари грузятся секундами, и если
это происходит при первом запросе, первый пользователь ждёт. Для сервера это решается
прогревом на старте, но цифру надо знать.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Callable, Iterable

from corpus import Protocol, load_protocols, train

#: Две формулировки эталона, ради которых всё. Берутся из данных, не перепечатываются.
ABBREV_DEFECTS = {
    "Жалобы": "Жалобы: В разделе жалобы присутствуют сокращения.",
    "Осмотр": "Осмотр: В разделе данные осмотра присутствуют сокращения.",
}

#: Predicate: текст раздела -> есть ли в нём сокращения.
Detector = Callable[[str], bool]


@dataclass
class Result:
    name: str
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0
    usec_per_call: float = 0.0
    usec_p95: float = 0.0
    cold_start_sec: float = 0.0
    install_note: str = ""

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0


def cases(protocols: Iterable[Protocol] | None = None) -> list[tuple[str, str, bool]]:
    """(критерий, текст, есть_ли_сокращения) по всем непустым разделам Жалоб и Осмотра.

    Пустые разделы исключены: там срабатывает presence-шлюз и до этой проверки дело не
    доходит вовсе, поэтому включать их в знаменатель значило бы завышать точность.
    """
    rows = list(protocols) if protocols is not None else train(load_protocols())
    out: list[tuple[str, str, bool]] = []
    for protocol in rows:
        for criterion, formulation in ABBREV_DEFECTS.items():
            text = protocol.text(criterion).strip()
            if not text:
                continue
            out.append((criterion, text, formulation in protocol.defects))
    return out


def benchmark(
    name: str,
    detector: Detector,
    *,
    cold_start_sec: float = 0.0,
    install_note: str = "",
    repeats: int = 3,
) -> Result:
    """Прогнать детектор по стенду и замерить качество со скоростью."""
    data = cases()
    result = Result(name=name, cold_start_sec=cold_start_sec, install_note=install_note)

    # Один прогрев, чтобы не мерить ленивую инициализацию внутри детектора.
    detector(data[0][1])

    timings: list[float] = []
    for _ in range(repeats):
        for _criterion, text, _truth in data:
            start = time.perf_counter()
            detector(text)
            timings.append((time.perf_counter() - start) * 1e6)

    for _criterion, text, truth in data:
        predicted = detector(text)
        if predicted and truth:
            result.tp += 1
        elif predicted and not truth:
            result.fp += 1
        elif not predicted and truth:
            result.fn += 1
        else:
            result.tn += 1

    result.usec_per_call = statistics.mean(timings)
    result.usec_p95 = sorted(timings)[int(len(timings) * 0.95)]
    return result


def report(results: list[Result]) -> None:
    data = cases()
    positives = sum(1 for _, _, truth in data if truth)
    print(f"стенд: {len(data)} непустых разделов, из них с сокращениями {positives}")
    print(f"       (Жалобы и Осмотр, train=420; пустые исключены — их снимает presence)\n")
    header = (
        f"{'подход':34} {'P':>6} {'R':>6} {'F1':>6} {'FP':>4} {'FN':>4} "
        f"{'мкс':>8} {'p95':>8} {'старт,с':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in sorted(results, key=lambda x: -x.f1):
        print(
            f"{r.name:34} {r.precision:6.3f} {r.recall:6.3f} {r.f1:6.3f} "
            f"{r.fp:4} {r.fn:4} {r.usec_per_call:8.1f} {r.usec_p95:8.1f} "
            f"{r.cold_start_sec:8.2f}"
        )
    print("\nбюджет лёгкого уровня — 1000 мкс на ВЕСЬ протокол (7 разделов),")
    print("то есть на одну проверку раздела разумно тратить не больше ~100 мкс.")
    for r in results:
        if r.install_note:
            print(f"  {r.name}: {r.install_note}")


def errors(detector: Detector, limit: int = 8) -> None:
    """Показать ошибки детектора дословно — это ценнее итогового балла."""
    fps: list[tuple[str, str]] = []
    fns: list[tuple[str, str]] = []
    for criterion, text, truth in cases():
        predicted = detector(text)
        if predicted and not truth:
            fps.append((criterion, text))
        elif not predicted and truth:
            fns.append((criterion, text))
    print(f"\n  FP — обвинили зря ({len(fps)}):")
    for criterion, text in fps[:limit]:
        print(f"     [{criterion}] {text[:105]!r}")
    print(f"  FN — пропустили ({len(fns)}):")
    for criterion, text in fns[:limit]:
        print(f"     [{criterion}] {text[:105]!r}")


if __name__ == "__main__":
    data = cases()
    positives = sum(1 for _, _, truth in data if truth)
    print(f"стенд готов: {len(data)} разделов, {positives} с сокращениями")
    by_criterion: dict[str, tuple[int, int]] = {}
    for criterion, _text, truth in data:
        total, pos = by_criterion.get(criterion, (0, 0))
        by_criterion[criterion] = (total + 1, pos + int(truth))
    for criterion, (total, pos) in by_criterion.items():
        print(f"  {criterion:10} всего {total:4}, с сокращениями {pos:4}")

    # Наивная нижняя планка: точка после короткого слова.
    import re

    naive = re.compile(r"\b[А-Яа-яЁё]{2,5}\.")
    result = benchmark("наивно: точка после слова ≤5", lambda t: bool(naive.search(t)))
    report([result])
    errors(lambda t: bool(naive.search(t)))
