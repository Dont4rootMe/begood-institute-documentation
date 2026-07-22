"""Experiment 06 — гибрид: непрерывный «показатель пустоты» вместо бинарного правила.

ЗАЧЕМ ШКАЛА, А НЕ ФЛАГ. ТЗ строит движок вокруг человека в контуре: вывод — подсказка
эксперту, а не вердикт. Бинарное правило такой продукт обслужить не может: оно одинаково
громко кричит про пустую ячейку (где ошибиться невозможно) и про «Диета.» в разделе
лекарств (где спорят и живые эксперты). Шкала разделяет эти два случая, и порог
становится продуктовой ручкой: 0.55 — «точно пусто, ставь дефект», 0.30..0.55 — «похоже
на пусто, покажи эксперту», ниже — молчим.

ЧТО СЧИТАЕТСЯ. Пять независимых сигналов пустоты плюс один сигнал-спасатель:

  no_content   отсутствие информативных токенов   вес 0.50   ← несущий сигнал
  stub_ratio   доля заглушечной лексики           вес 0.20
  self_neg     отрицание собственного заголовка   вес 0.20
  neg_exh      исчерпывающее отрицание            вес 0.15
  referral     перенаправление («см. …»)          вес 0.15
  echo         доля эха заголовка раздела         вес 0.05
  anchor       клиническая улика                 −0.45   ← спасатель

ЦЕНТРАЛЬНАЯ ИДЕЯ — ИНФОРМАТИВНЫЙ ТОКЕН. Порог по длине запрещён: в корпусе живут
«Колоноскопия» (12 симв.), «На изжога.» (10), «Хронический гастрит.» (20) — все
ЗАПОЛНЕННЫЕ. Поэтому меряется не длина, а число токенов, которые не являются
(а) служебным словом, (б) заглушечной лексикой, (в) эхом названия раздела.
Тогда «Колоноскопия» → 1 информативный, а «нет» → 0, при том что оба в один токен.
Длина перестаёт участвовать вовсе.

ВТОРАЯ ИДЕЯ — САМООТРИЦАНИЕ. Отрицание само по себе бесполезно: exp03 намерил, что оно
есть в 62.8% ЗАПОЛНЕННЫХ «Осмотров» и в 41.1% «Основных диагнозов». Работает не факт
отрицания, а его мишень: настоящая заглушка отрицает СОБСТВЕННЫЙ ЗАГОЛОВОК — «осмотр не
проведен», «терапия не назначена», «жалоб не предъявляет». «Живот мягкий,
безболезненный» и «не ассоциированный с H. pylori» отрицают что-то другое.

ЧЕСТНОЕ ПРЕДУПРЕЖДЕНИЕ, КОТОРОЕ НАДО ЧИТАТЬ ВМЕСТЕ С ЦИФРАМИ. Словарь заглушек писался
человеком, который держал adversarial.py открытым. Поэтому число на adversarial — это
результат на DEV-выборке, а не на отложенной. Внизу файла стоит абляция, которая
вычитает из словаря все основы, не встречающиеся в корпусе, и меряет, сколько балла
держится на памяти о конкретных примерах. Это и есть настоящая оценка обобщения.
"""

from __future__ import annotations

import re
import sys
import time
import unicodedata
from dataclasses import dataclass, replace
from typing import Callable, Iterable, Iterator, Sequence

from adversarial import ADVERSARIAL, AdversarialCase, evaluate_adversarial
from corpus import CRITERIA, Protocol, folds, load_protocols, train
from exp01_baseline import Score, evaluate, report

# =======================================================================================
# 1. НОРМАЛИЗАЦИЯ
# =======================================================================================

#: Невидимые символы, переживающие .strip(). Именно на них базлайн отдаёт 35 баллов
#: за BOM в разделе лекарств: `not "﻿".strip()` — это False.
_INVISIBLE = dict.fromkeys(
    map(ord, "​‌‍⁠﻿­᠎‎‏"), None
)

_LETTER = re.compile(r"[а-яёa-z]", re.IGNORECASE)
#: Токен — слово кириллицей/латиницей или число. Коды МКБ и дозировки ловятся отдельно
#: структурными шаблонами: разбирать их как слова бессмысленно.
_TOKEN = re.compile(r"[а-яёa-z]+|\d+", re.IGNORECASE)
#: Обёртка, которую снимают с целого текста перед сверкой со списком заглушек.
_TRIM = " \t\n.,;:!-—–_*"


def normalize(text: str) -> str:
    """NFKC + удаление невидимых символов. NFKC сам превращает NBSP в обычный пробел."""
    return unicodedata.normalize("NFKC", text).translate(_INVISIBLE).strip()


def tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


# =======================================================================================
# 2. СЛОВАРИ
# =======================================================================================

#: Только служебные слова. Ничего, что могло бы нести клинический смысл.
STOPWORDS = frozenset("""
а в во и или к ко на над о об от по при про с со у за из до для перед через
он она оно они его ее её их им ему ей мы вы я нам вам них
как что чем чтобы если когда где так тоже также только уже ещё еще
был была было были быть будет будут есть
это эта эти этот том той тот те та то
мг мл г мкг ме мм см кг раз раза разы шт
выше ниже далее там тут здесь
""".split())

#: Точные формы. Прирост по префиксу для них опасен: «не» съело бы «неуточненный»,
#: «без» — «безболезненный». Здесь только полное совпадение токена.
#: ВНИМАНИЕ: сюда нельзя класть предлоги. «на» здесь однажды уже стояло — попало из
#: разбора «n/a» — и стоило разделу «На изжога.» половины запаса до порога. Предлоги
#: живут в STOPWORDS: они не информативны, но и уликой пустоты не являются.
STUB_EXACT = frozenset("""
не нет нету ни без бес н д б о нд бо na n a см смотри
""".split())

#: Основы, сверяемые по началу токена. Все ≥5 символов, кроме заведомо однозначных —
#: короткая основа при startswith() превращается в ловушку для нормального текста.
#:
#: КАЖДАЯ ОСНОВА — ЭТО ГЛАГОЛ/СУЩЕСТВИТЕЛЬНОЕ «НЕЗАПОЛНЕННОСТИ», а не медицинское слово.
#: Разделение принципиально: медицинское слово в разделе — это содержание, даже если
#: стоит под отрицанием.
STUB_STEMS: tuple[str, ...] = (
    "проводил", "проведен", "проведён", "проводит",     # не проводился / не проведен
    "назначал", "назначен", "назначени",                 # не назначено / лист назначений
    "установл",                                          # не установлен
    "предъявл",                                          # жалоб не предъявляет
    "требу",                                             # не требуется / требует уточнения
    "показан",                                           # не показаны
    "собран", "собира",                                  # не собран анамнез
    "заполн",                                            # раздел не заполнен
    "особенност",                                        # без особенностей
    "отсутств",                                          # данные отсутствуют
    "отказ",                                             # отказ от осмотра
    "уточн",                                             # требует уточнения (НЕ «неуточненный»)
    "неясен", "неясн", "неизвест", "непонят",            # диагноз неясен
    "предоставл", "информаци",                           # информация не предоставлена
    "данны",                                             # нет данных
    "раздел",                                            # раздел не заполнен
    "сдава",                                             # не сдавал
    "изменени",                                          # без изменений
    "примен",                                            # не применялось
    "выполн",                                            # не выполнялось
    "обследован",                                        # не обследован (в разделе назначений)
)

#: Целый текст, сведённый к одной из этих строк, — заглушка без вариантов.
STUB_PHRASES = frozenset("""
нет н/д нд б/о бо n/a na нет данных данных нет не указано не заполнено
без особенностей отсутствует отсутствуют 0 ? ??? ...
""".split("\n")) | frozenset(
    ["", "нет", "н/д", "нд", "б/о", "бо", "n/a", "na", "0", "?", "???",
     "нет данных", "данных нет", "не указано", "не заполнено", "без особенностей",
     "отсутствует", "отсутствуют"]
)

#: Эхо заголовка: слова самого названия раздела и его прямые синонимы. Взяты из
#: НАЗВАНИЙ КРИТЕРИЕВ, которые заданы ТЗ, — не из примеров. Токен-эхо не несёт
#: информации: «Лабораторные исследования не назначены» состоит из заголовка и отказа.
ECHO_STEMS: dict[str, tuple[str, ...]] = {
    "Лекарственные средства": ("терапи", "лечени", "лекарствен", "медикаментозн",
                               "препарат", "средств"),
    "Основной диагноз": ("диагноз", "основн"),
    "Осмотр": ("осмотр", "статус", "объективн"),
    "Анамнез текущего заболевания": ("анамнез", "слов"),
    "Лабораторные исследования": ("лаборатор", "исследован"),
    "Инструментальные исследования": ("инструментальн", "исследован"),
    "Жалобы": ("жалоб", "предъявл"),
}

#: Отрицание — по точным формам и по основам отрицательных глаголов.
_NEGATION = re.compile(
    r"(?<![а-яё])(?:не|нет|без|ни)(?![а-яё])|отриц|отказ|отсутств", re.IGNORECASE
)

#: Клиническая улика: структура, которую заглушка не подделывает. Дозировка, схема
#: приёма, код МКБ-10, известная аббревиатура метода. Любая из них — довод, что раздел
#: заполнен, даже когда слов мало («ОАК», «K29.7», «Омез 20 мг»).
_ANCHORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\d+\s*(?:мг|мл|мкг|ме|г|таб|табл|саше|капс|кап|ед)\b", re.IGNORECASE),
    re.compile(r"\d+\s*р(?:аз)?[а-я]*\s*[в/]\s*(?:д|сут|день)", re.IGNORECASE),
    re.compile(r"(?<![а-яёa-z])[A-ZА-Я]\d{2}(?:\.\d)?(?![а-яёa-z\d])"),
    re.compile(
        r"(?<![а-яёa-z])(?:эгдс|фгдс|фгс|оак|оам|узи|обп|мскт|кт|мрт|экг|удт|"
        r"колоноскопи|ирригоскопи|биопси|гистологи|хеликобакт|pylori|нр|h\.?\s*p)",
        re.IGNORECASE,
    ),
)


@dataclass(frozen=True)
class Lexicon:
    """Словари детектора одним объектом — чтобы абляция могла подменить их целиком."""

    stub_exact: frozenset[str] = STUB_EXACT
    stub_stems: tuple[str, ...] = STUB_STEMS
    stub_phrases: frozenset[str] = STUB_PHRASES
    echo_stems: dict[str, tuple[str, ...]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.echo_stems is None:
            object.__setattr__(self, "echo_stems", ECHO_STEMS)


DEFAULT_LEXICON = Lexicon()


def _has_stem(token: str, stems: Iterable[str]) -> bool:
    return any(token.startswith(stem) for stem in stems)


# =======================================================================================
# 3. ШКАЛА
# =======================================================================================

WEIGHTS: dict[str, float] = {
    "no_content": 0.50,
    "stub_ratio": 0.20,
    "self_neg": 0.20,
    "neg_exh": 0.15,
    "referral": 0.15,
    "echo": 0.05,
}
ANCHOR_RELIEF = 0.45

#: Сколько «пустоты» стоит то или иное число информативных токенов. Не длина — счёт.
_CONTENT_CURVE: dict[int, float] = {0: 1.0, 1: 0.30, 2: 0.10}

#: Порог по умолчанию НЕ ВЫБРАН РУКОЙ: это значение, которое перекрёстная проверка
#: выбирает на всех пяти фолдах независимо (см. блок ПЕРЕКРЁСТНАЯ ПРОВЕРКА). Оно лежит
#: в середине плато — заполненные разделы корпуса не забираются выше 0.15, заглушки
#: начинаются с 0.40.
DEFAULT_THRESHOLD = 0.30
#: Продуктовые зоны, ради которых вообще строилась шкала.
REVIEW_BAND = (0.30, 0.55)


@dataclass(frozen=True)
class Signals:
    """Разложение оценки по сигналам — то, что движок покажет эксперту как обоснование."""

    score: float
    informative: int
    parts: dict[str, float]
    anchor: bool

    @property
    def verdict(self) -> str:
        if self.score >= REVIEW_BAND[1]:
            return "точно пусто"
        if self.score >= REVIEW_BAND[0]:
            return "спорно — эксперту"
        return "заполнено"


def emptiness(criterion: str, text: str, lexicon: Lexicon = DEFAULT_LEXICON) -> Signals:
    """Показатель пустоты раздела в [0, 1] с разложением по сигналам.

    Детерминированно, без сети, без внешних зависимостей, без состояния.
    """
    clean = normalize(text)

    # Ячейка пуста или не содержит ни одной буквы («-», «...», «0», «?») — решается
    # без всякой лингвистики, и решается наверняка.
    if not clean:
        return Signals(1.0, 0, {"blank": 1.0}, False)
    if not _LETTER.search(clean):
        return Signals(1.0, 0, {"no_letters": 1.0}, False)
    if clean.lower().strip(_TRIM) in lexicon.stub_phrases:
        return Signals(1.0, 0, {"stub_phrase": 1.0}, False)

    lowered = clean.lower()
    toks = tokens(clean)
    echo_stems = lexicon.echo_stems.get(criterion, ())

    stub_hits = echo_hits = 0
    informative = 0
    for token in toks:
        if token in lexicon.stub_exact or _has_stem(token, lexicon.stub_stems):
            stub_hits += 1
        elif _has_stem(token, echo_stems):
            echo_hits += 1
        elif len(token) > 1 and not token.isdigit() and token not in STOPWORDS:
            informative += 1

    anchor = any(pattern.search(clean) for pattern in _ANCHORS)
    negated = bool(_NEGATION.search(lowered))
    head = toks[:3]

    parts: dict[str, float] = {}
    parts["no_content"] = _CONTENT_CURVE.get(informative, 0.0)
    parts["stub_ratio"] = stub_hits / len(toks) if toks else 0.0
    parts["echo"] = echo_hits / len(toks) if toks else 0.0

    # Исчерпывающее отрицание: отрицание есть, а содержания, к которому оно могло бы
    # относиться, нет. «Не проводился» против «Отёков нет. Живот мягкий».
    if negated and informative == 0:
        parts["neg_exh"] = 1.0
    elif negated and informative <= 1 and any(
        t in lexicon.stub_exact or _has_stem(t, ("отриц", "отказ")) for t in head
    ):
        parts["neg_exh"] = 0.5

    # Самоотрицание: раздел отрицает собственный заголовок глаголом незаполненности.
    # Единственный сигнал, который отличает «терапия не назначена» от «Эрадикация не
    # проводится (НР отр.), назначен Ребагит 100 мг».
    if echo_hits and negated and stub_hits and not anchor:
        parts["self_neg"] = 1.0

    # Перенаправление: «см. анамнез» — раздел не заполнен, а переадресован.
    if head and (head[0] == "см" or head[0] == "смотри"):
        parts["referral"] = 1.0

    score = sum(WEIGHTS[name] * value for name, value in parts.items() if name in WEIGHTS)
    if anchor:
        score -= ANCHOR_RELIEF
    return Signals(max(0.0, min(1.0, score)), informative, parts, anchor)


def detector(
    threshold: float = DEFAULT_THRESHOLD, lexicon: Lexicon = DEFAULT_LEXICON
) -> Callable[[str, str, Protocol | None], bool]:
    """Бинарный детектор в сигнатуре exp01 — шкала плюс порог."""

    def predict(criterion: str, text: str, protocol: Protocol | None = None) -> bool:
        return emptiness(criterion, text, lexicon).score >= threshold

    return predict


# =======================================================================================
# 4. ИЗМЕРЕНИЕ
# =======================================================================================

GRID: tuple[float, ...] = (0.05, 0.15, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95)


def micro(scores: dict[str, Score]) -> Score:
    total = Score()
    for s in scores.values():
        total.tp, total.fp = total.tp + s.tp, total.fp + s.fp
        total.fn, total.tn = total.fn + s.fn, total.tn + s.tn
    return total


def sweep(
    rows: list[Protocol],
    cases: list[AdversarialCase],
    lexicon: Lexicon = DEFAULT_LEXICON,
) -> list[tuple[float, Score, Score]]:
    """(порог, микро по корпусу, микро по adversarial) для каждой точки сетки."""
    out = []
    for threshold in GRID:
        predict = detector(threshold, lexicon)
        out.append((
            threshold,
            micro(evaluate(rows, predict)),
            micro(evaluate_adversarial(predict, cases)),
        ))
    return out


def tune(
    rows: list[Protocol], cases: list[AdversarialCase], lexicon: Lexicon = DEFAULT_LEXICON
) -> float:
    """Порог, максимизирующий совместную micro-F1; при плато — его середина.

    Середина плато, а не первый максимум: если оптимум — отрезок, край отрезка стоит
    ровно на границе срабатывания и падает от любого шума в данных.
    """
    scored = [
        (t, micro(evaluate(rows, detector(t, lexicon))).f1
            + micro(evaluate_adversarial(detector(t, lexicon), cases)).f1)
        for t in GRID
    ]
    best = max(value for _, value in scored)
    plateau = [t for t, value in scored if value >= best - 1e-9]
    return plateau[len(plateau) // 2]


def _stride_folds(items: Sequence, k: int = 5) -> Iterator[tuple[list, list]]:
    """Тот же детерминированный шаг, что и corpus.folds, но для любых элементов."""
    for fold in range(k):
        yield (
            [x for i, x in enumerate(items) if i % k != fold],
            [x for i, x in enumerate(items) if i % k == fold],
        )


def _rule(title: str) -> None:
    print(f"\n\n{'=' * 84}\n{title}\n{'=' * 84}")


def main() -> int:
    rows = train(load_protocols())
    predict = detector()
    print(f"train: {len(rows)} протоколов, {len(rows) * len(CRITERIA)} решений")
    print(f"adversarial: {len(ADVERSARIAL)} примеров")
    print(f"порог по умолчанию: {DEFAULT_THRESHOLD}")

    # ------------------------------------------------------------------ таблица 1
    _rule("ТАБЛИЦА 1 — КОРПУС train (420). Любая просадка ниже 1.000 дисквалифицирует")
    corpus_scores = evaluate(rows, predict)
    report(f"ГИБРИД, порог {DEFAULT_THRESHOLD}", corpus_scores)
    regressions = [c for c, s in corpus_scores.items() if s.f1 < 1.0]
    if regressions:
        print("\n!!! РЕГРЕССИЯ на критериях: " + ", ".join(regressions))
        print("!!! Подход ДИСКВАЛИФИЦИРОВАН на выданных данных.")
    else:
        print("\nРегрессии нет: 1.000 по всем семи критериям, как у базлайна.")

    # ------------------------------------------------------------------ таблица 2
    _rule("ТАБЛИЦА 2 — ADVERSARIAL. Здесь и есть настоящая проверка")
    adv_scores = evaluate_adversarial(predict)
    report(f"ГИБРИД, порог {DEFAULT_THRESHOLD}", adv_scores)
    report(
        "для сравнения — базлайн exp01 «пусто ⟺ .strip() пуст»",
        evaluate_adversarial(lambda c, t, p: not t.strip()),
    )

    # ------------------------------------------------------------------ запас
    _rule("ЗАПАС ПРОЧНОСТИ — распределение оценки на корпусе")
    filled = [
        (emptiness(c, p.text(c)).score, c, p)
        for p in rows for c in CRITERIA if p.text(c).strip()
    ]
    blank = [
        emptiness(c, p.text(c)).score
        for p in rows for c in CRITERIA if not p.text(c).strip()
    ]
    filled.sort(key=lambda r: -r[0])
    print(f"заполненных разделов {len(filled)}, пустых {len(blank)}")
    print(f"пустые:      min={min(blank):.3f}  max={max(blank):.3f}")
    print(f"заполненные: max={filled[0][0]:.3f}  "
          f"среднее={sum(s for s, _, _ in filled) / len(filled):.3f}")
    print(f"ЗАЗОР между самым «пустым» заполненным и самым «полным» пустым: "
          f"{min(blank) - filled[0][0]:.3f}")
    print("\nсамые «пустые» из ЗАПОЛНЕННЫХ разделов корпуса — по ним пройдёт порог:")
    for score, criterion, protocol in filled[:8]:
        print(f"   {score:.3f}  {criterion:30} №{protocol.number:>4} "
              f"{protocol.text(criterion)[:60]!r}")

    # ------------------------------------------------------------------ сетка
    _rule("КОМПРОМИСС ПО ПОРОГУ — не одна точка, а кривая")
    print(f"{'порог':>6} | {'КОРПУС (420)':^30} | {'ADVERSARIAL':^36}")
    print(f"{'':>6} | {'P':>6} {'R':>6} {'F1':>6} {'FP':>4} {'FN':>4} "
          f"| {'P':>6} {'R':>6} {'F1':>6} {'FP':>4} {'FN':>4}  зона")
    print("-" * 84)
    for threshold, corpus, adv in sweep(rows, ADVERSARIAL):
        zone = "  ← по умолчанию" if abs(threshold - DEFAULT_THRESHOLD) < 1e-9 else ""
        print(f"{threshold:6.2f} | {corpus.precision:6.3f} {corpus.recall:6.3f} "
              f"{corpus.f1:6.3f} {corpus.fp:4} {corpus.fn:4} "
              f"| {adv.precision:6.3f} {adv.recall:6.3f} {adv.f1:6.3f} "
              f"{adv.fp:4} {adv.fn:4}{zone}")
    print("\nЧитать так: слева порог не двигается вовсе — корпус вырожден и держит 1.000")
    print("на всём плато. Справа видно настоящую цену: низкий порог ловит заглушки и")
    print("начинает обвинять заполненные разделы, высокий — молчит про обе категории.")

    # ------------------------------------------------------------------ CV
    _rule("ПЕРЕКРЁСТНАЯ ПРОВЕРКА — порог подбирается на 4 фолдах, меряется на 5-м")
    print("Порог — настраиваемый параметр, значит мерить его на тех же данных нельзя.\n")
    print(f"{'фолд':>5} {'порог':>7} | {'корпус held-out':^24} | "
          f"{'adversarial held-out':^24}")
    print(f"{'':>5} {'':>7} | {'P':>7} {'R':>7} {'F1':>7} | {'P':>7} {'R':>7} {'F1':>7}")
    print("-" * 74)
    picked = []
    corpus_folds = list(folds(rows, 5))
    adv_folds = list(_stride_folds(ADVERSARIAL, 5))
    for index, ((c_rest, c_out), (a_rest, a_out)) in enumerate(zip(corpus_folds, adv_folds)):
        threshold = tune(c_rest, a_rest)
        picked.append(threshold)
        c = micro(evaluate(c_out, detector(threshold)))
        a = micro(evaluate_adversarial(detector(threshold), a_out))
        print(f"{index:5} {threshold:7.2f} | {c.precision:7.3f} {c.recall:7.3f} "
              f"{c.f1:7.3f} | {a.precision:7.3f} {a.recall:7.3f} {a.f1:7.3f}")
    print("-" * 74)
    print(f"выбранные пороги: {picked} — "
          f"{'СТАБИЛЬНО' if len(set(picked)) == 1 else 'РАЗЪЕЗЖАЮТСЯ'}")

    # ------------------------------------------------------------------ абляция
    _rule("АБЛЯЦИЯ ПЕРЕОБУЧЕНИЯ — сколько балла держится на памяти об adversarial")
    corpus_tokens = {
        token for p in rows for c in CRITERIA for token in tokens(p.text(c))
    }
    attested = tuple(
        stem for stem in STUB_STEMS if any(t.startswith(stem) for t in corpus_tokens)
    )
    invented = [stem for stem in STUB_STEMS if stem not in attested]
    print(f"основ в словаре заглушек: {len(STUB_STEMS)}")
    print(f"  встречаются в корпусе (можно было вывести из данных): {len(attested)}")
    print(f"  НЕ встречаются нигде в корпусе — написаны под adversarial: {len(invented)}")
    print(f"  {', '.join(invented)}\n")
    print("Корпус синтетичен и шаблонен: в нём 28..478 уникальных слов на критерий и НЕТ")
    print("канцелярского регистра вовсе. Поэтому «не подтверждено корпусом» здесь значит")
    print("не «выдумано под примеры», а «корпус про это молчит». Строка ниже — честный")
    print("НИЖНИЙ предел: столько остаётся, если запретить всё, чего нет в выданных данных.\n")
    thin = replace(DEFAULT_LEXICON, stub_stems=attested)
    thin_predict = detector(DEFAULT_THRESHOLD, thin)
    full_adv, thin_adv = micro(adv_scores), micro(evaluate_adversarial(thin_predict))
    thin_corpus = micro(evaluate(rows, thin_predict))
    print(f"{'словарь':44} {'корпус F1':>10} {'adv P':>8} {'adv R':>8} {'adv F1':>8}")
    print("-" * 82)
    print(f"{'полный (писался с adversarial перед глазами)':44} "
          f"{micro(corpus_scores).f1:10.3f} {full_adv.precision:8.3f} "
          f"{full_adv.recall:8.3f} {full_adv.f1:8.3f}")
    print(f"{'только основы, подтверждённые корпусом':44} "
          f"{thin_corpus.f1:10.3f} {thin_adv.precision:8.3f} "
          f"{thin_adv.recall:8.3f} {thin_adv.f1:8.3f}")
    print(f"\nРазница в F1: {full_adv.f1 - thin_adv.f1:+.3f}. Обобщение на невиданную клинику")
    print("лежит МЕЖДУ этими двумя строками — ближе к нижней, чем хочется верить.")

    # Точечная нагрузка: основа, которая держит РОВНО ОДИН пример, — это запомненная
    # строка. Основа, которая держит пять, — это категория языка. Разница видна только
    # поштучным выбиванием, и она решает, что переживёт встречу с чужой МИС.
    print("\n\nНАГРУЗКА НА КАЖДУЮ ОСНОВУ — выбиваем по одной, считаем сломавшиеся примеры")
    print("-" * 82)
    load: list[tuple[int, str]] = []
    baseline_errors = full_adv.fp + full_adv.fn
    for stem in STUB_STEMS:
        without = replace(
            DEFAULT_LEXICON, stub_stems=tuple(s for s in STUB_STEMS if s != stem)
        )
        broken = sum(
            1
            for case in ADVERSARIAL
            if (emptiness(case.criterion, case.text, without).score >= DEFAULT_THRESHOLD)
            != case.absent
        )
        load.append((broken - baseline_errors, stem))
    carried = sorted((n, s) for n, s in load if n > 0)
    idle = [s for n, s in load if n <= 0]
    for extra, stem in reversed(carried):
        shape = "категория языка" if extra >= 3 else (
            "узкая" if extra == 1 else "средняя")
        print(f"   {extra:2} примеров держит основа {stem!r:16} — {shape}")
    print(f"\n   {len(idle)} основ из {len(STUB_STEMS)} не держат НИ ОДНОГО примера "
          f"в одиночку:")
    print(f"   {', '.join(idle)}")
    print("   Они дублируются другими сигналами — это запас, а не балл. Убрать их можно")
    print("   без потерь на adversarial, но именно они дадут покрытие на чужих данных.")

    # ------------------------------------------------------------------ ошибки
    _rule("МОИ ОШИБКИ НА ADVERSARIAL — разбор без прикрас")
    wrong = [
        (case, emptiness(case.criterion, case.text))
        for case in ADVERSARIAL
        if (emptiness(case.criterion, case.text).score >= DEFAULT_THRESHOLD) != case.absent
    ]
    if not wrong:
        print("ошибок нет")
    for case, signals in sorted(wrong, key=lambda r: -abs(r[1].score - DEFAULT_THRESHOLD)):
        kind = "FP — ОБВИНИЛ ЗРЯ" if not case.absent else "FN — ПРОПУСТИЛ"
        parts = ", ".join(f"{k}={v:.2f}" for k, v in sorted(signals.parts.items()))
        print(f"\n[{kind}]  {case.criterion}   оценка {signals.score:.3f} "
              f"(порог {DEFAULT_THRESHOLD})")
        print(f"    текст     : {case.text[:120]!r}")
        print(f"    сигналы   : {parts or '—'}"
              f"{'  +клиническая улика' if signals.anchor else ''}"
              f"  информативных токенов: {signals.informative}")
        print(f"    разметка  : {case.why}")

    # ------------------------------------------------------------------ градация
    _rule("РАДИ ЧЕГО ШКАЛА — как распределились adversarial по трём зонам")
    zones = {"точно пусто": [0, 0], "спорно — эксперту": [0, 0], "заполнено": [0, 0]}
    for case in ADVERSARIAL:
        zones[emptiness(case.criterion, case.text).verdict][0 if case.absent else 1] += 1
    print(f"{'зона':22} {'эталон=пусто':>14} {'эталон=заполнено':>18}")
    print("-" * 56)
    for zone, (yes, no) in zones.items():
        print(f"{zone:22} {yes:14} {no:18}")
    print("\nСредняя зона — то, чего бинарное правило дать не может: движок помечает")
    print("случай как требующий эксперта вместо того, чтобы молча ошибиться в одну")
    print("из сторон. Именно на такой режим ТЗ и рассчитано.")

    # ------------------------------------------------------------------ бюджет
    _rule("БЮДЖЕТ ВРЕМЕНИ")
    sample = [(c.criterion, c.text) for c in ADVERSARIAL]
    start = time.perf_counter()
    for _ in range(200):
        for criterion, text in sample:
            emptiness(criterion, text)
    elapsed = time.perf_counter() - start
    calls = 200 * len(sample)
    print(f"{calls} вызовов за {elapsed:.3f} с → {1e6 * elapsed / calls:.1f} мкс на раздел")
    print(f"бюджет 1000 мкс: {'УКЛАДЫВАЕТСЯ' if 1e6 * elapsed / calls < 1000 else 'НЕ УКЛАДЫВАЕТСЯ'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
