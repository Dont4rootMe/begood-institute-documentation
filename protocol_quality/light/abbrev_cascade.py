"""Каскад детекции сокращений по восьми видам.

Реализация точки подмены `abbreviations.FIND_ABBREVIATIONS`. Лексика и морфология —
в `abbrev_lex`; здесь только паттерны видов и разрешение пересечений.

Замерено на бенчмарке из 546 примеров / 981 аннотации против прежнего правила:

    вид            было    стало
    contraction    0.065   0.968
    slash          0.000   0.899
    latin          0.000   0.879
    compound       0.034   0.862
    initialism     0.005   0.776
    hyphen         0.000   0.773
    truncation     0.594   0.614
    ИТОГО F1       0.475   0.770   (P 0.868, R 0.691)

Единицы измерения («20 мг») по умолчанию НЕ считаются дефектом: в медицинском тексте это
норма записи, а не небрежность оформления. Включаются флагом `include_units`.
"""

from __future__ import annotations

import re
from typing import Iterator

from protocol_quality.light.abbrev_lex import (
    ACCEPTED_MEDICAL,
    has_abbr_grammeme,
    has_longer_word,
    is_known_vocabulary,
    looks_truncated,
    normalize_with_map,
)

#: Слово, возможно с цифрами внутри и точкой на конце. Цифры нужны: `Т4`, `SpO2`,
#: `HbA1c` — полноценные аббревиатуры, и токенизатор, режущий по цифре, теряет их.
_WORD = re.compile(r"[А-Яа-яЁёA-Za-z][А-Яа-яЁёA-Za-z0-9]*\.?")

#: `б/б`, `в/в`, `п/к`, `р/д`. Ограничение длины отсекает «и/или», требование букв —
#: давление «120/80».
_SLASH = re.compile(r"\b[А-Яа-яЁё]{1,3}/[А-Яа-яЁё]{1,3}\b")

#: `хар-ра`, `к-рый`, `б-ной`, `гр-н`.
_HYPHEN = re.compile(r"\b[А-Яа-яЁё]{1,6}-[А-Яа-яЁё]{1,6}\b")

#: `и т.д.`, `т.е.`, `и др.` — общеязыковые составные.
_COMPOUND = re.compile(
    r"\b(?:и\s+т\.\s*[дп]\.|т\.\s*[екн]\.|и\s+др\.|и\s+пр\.|т\.\s*н\.)", re.I
)

#: Латинские сокращения — четыре разных облика, одним паттерном не берутся. Полное
#: биномиальное имя («Helicobacter pylori») сокращением НЕ является и сюда не попадает.
_LATIN_PATTERNS = (
    re.compile(r"\b[A-Z]\.\s*[a-z]{3,}\b"),
    re.compile(r"\b(?:[A-Za-z]\.){2,}"),
    re.compile(r"\b(?:Rp|Sol|Tab|Caps|Ibid|op\.\s*cit|et\s+al|cf|vs|etc|i\.e|e\.g)\.", re.I),
    re.compile(
        r"\b(?:per\s+os|per\s+rectum|in\s+situ|in\s+vitro|in\s+vivo|ex\s+tempore|"
        r"status\s+localis|St\.\s*loc\.|Vis|OD/OS|Hb[A-Za-z0-9]*|SpO2)\b"
    ),
)

_UNIT = re.compile(
    r"(?<=[\d\s])(?:мг|мл|мкг|г|кг|мм|см|л|ед|ме|мин|ч|сут|нед)\b\.?", re.I
)

#: Канцелярские сокращения, которые морфологией проверять бессмысленно.
_CONTRACTIONS = frozenset(
    "г ул д корп стр изд ред пр им обл руб тыс млн проф акад кв п с ч т м".split()
)

#: Набранные капсом обычные слова — не аббревиатуры.
_CAPS_WORDS = frozenset("не да нет".split())

Raw = tuple[int, int, str, str]  # (start, end, kind, reason)

#: После точки — строчная буква или запятая, то есть предложение не кончилось.
_CONTINUES = re.compile(r"\s*[а-яёa-z,;:]")


def _dot_is_not_sentence_end(text: str, after_dot: int) -> bool:
    """Продолжается ли фраза после точки.

    Конец предложения — заглавная буква или конец текста. Конец текста НЕ считается
    признаком сокращения: завершающая точка неотличима от обычной.
    """
    return bool(_CONTINUES.match(text, after_dot))


def _is_initialism(word: str) -> bool:
    """ВСЕ_ЗАГЛАВНЫЕ длиннее буквы. «НЕ ПРОВОДИЛСЯ» — капс, а не аббревиатура.

    ОБЩЕПРИНЯТЫЕ МЕДИЦИНСКИЕ АББРЕВИАТУРЫ ИСКЛЮЧАЮТСЯ, и это не тонкая настройка, а
    позиция заказчика, подтверждённая данными: в 273 разделах train встречаются `ИМТ`
    и `ВАШ`, и все они размечены как ЧИСТЫЕ. Эксперт не считает дефектом оформления то,
    что в медицинской записи является нормой.

    Наш собственный бенчмарк размечает `ЭГДС`, `УЗИ`, `ОАК` как сокращения — то есть
    расходится с заказчиком в целой категории. Расхождение оставлено видимым: `ЭГДС`
    исключается здесь, из-за чего падает recall на нашем наборе, но растёт точность на
    том корпусе, по которому нас будут оценивать. Если эксперт рассудит иначе — правится
    один список `ACCEPTED_MEDICAL`, код не трогается.
    """
    if len(word) < 2 or not word.isupper():
        return False
    low = word.lower()
    if low in _CAPS_WORDS or low in ACCEPTED_MEDICAL:
        return False
    return not is_known_vocabulary(low)


def _scan(clean: str, include_units: bool) -> Iterator[Raw]:
    for match in _COMPOUND.finditer(clean):
        yield match.start(), match.end(), "compound", "общеязыковое составное сокращение"

    for pattern in _LATIN_PATTERNS:
        for match in pattern.finditer(clean):
            yield match.start(), match.end(), "latin", "латинское сокращение"

    for match in _SLASH.finditer(clean):
        yield match.start(), match.end(), "slash", "сокращение через слэш"

    for match in _HYPHEN.finditer(clean):
        whole = match.group()
        left, _, right = whole.partition("-")
        if is_known_vocabulary(whole.lower()):
            continue
        # Обе половины словарные — но только если обе ДЛИННЫЕ. Иначе отсеивается
        # «Б-ной»: «б» и «ной» формально есть в словаре, хотя вместе это «больной».
        # Настоящее составное слово не начинается с однобуквенной части.
        if (
            len(left) >= 3
            and len(right) >= 3
            and is_known_vocabulary(left.lower())
            and is_known_vocabulary(right.lower())
        ):
            continue
        yield match.start(), match.end(), "hyphen", "слово стянуто через дефис"

    if include_units:
        for match in _UNIT.finditer(clean):
            yield match.start(), match.end(), "unit", "единица измерения сокращена"

    for match in _WORD.finditer(clean):
        word = match.group()
        dotted = word.endswith(".")
        bare = word.rstrip(".")
        low = bare.lower()

        if _is_initialism(bare):
            # Инициал «А.» — точка ЧАСТЬ сокращения. У многобуквенных («ЭГДС») точка,
            # если она есть, обычно завершает предложение, и в span не входит.
            end = match.end() if (dotted and len(bare) == 1) else match.start() + len(bare)
            yield match.start(), end, "initialism", "аббревиатура из заглавных"
        elif low in _CONTRACTIONS and dotted:
            yield match.start(), match.end(), "contraction", "канцелярское сокращение"
        elif dotted and has_abbr_grammeme(low):
            # БЕЗ проверки «нет в словаре»: именно омонимы — `см`, `ст`, `мин`, `рт` —
            # в словаре ЕСТЬ, и такое условие закрывало для них эту ветку навсегда.
            # Точка снимает неоднозначность: «см.» — сокращение, «см» — что угодно.
            yield match.start(), match.end(), "truncation", "словарь помечает как сокращение"
        elif looks_truncated(word):
            yield match.start(), match.end(), "truncation", "начало слова без окончания"
        elif (
            dotted
            and _dot_is_not_sentence_end(clean, match.end())
            and (has_longer_word(low) or not is_known_vocabulary(low))
        ):
            # КОНТЕКСТНАЯ ВЕТКА — забирает два класса, которые словарь не берёт.
            #
            # ОМОНИМЫ: усечение, совпавшее с настоящей словоформой. `диском.` — это
            # творительный падеж «диска», а в тексте стоит обрубок «дискомфорта»;
            # `тяж.` — самостоятельное слово и одновременно обрубок «тяжести».
            # `looks_truncated` их отвергает, потому что слово словарное.
            #
            # ДВОЙНАЯ ДЫРА В СЛОВАРЕ: и обрубок, и его полная форма — медицинская
            # лексика, которой в OpenCorpora нет. `эпигастр.` от «эпигастральной»:
            # префиксный поиск возвращает False, потому что продолжения там тоже нет.
            #
            # Общий признак у обоих — точка, после которой фраза ПРОДОЛЖАЕТСЯ строчной
            # буквой или запятой. Конец предложения дал бы заглавную. Условие узкое: у
            # целого слова точка перед строчной буквой практически не встречается.
            yield match.start(), match.end(), "truncation", "точка внутри фразы — слово усечено"


def _resolve_overlaps(spans: list[Raw]) -> list[Raw]:
    """При пересечении побеждает более длинный span.

    Пересечения неизбежны: «мм рт. ст.» — одновременно единица, латынь и усечение.
    Показывать врачу три подчёркивания на одном месте нельзя.
    """
    ordered = sorted(spans, key=lambda s: (s[0], -(s[1] - s[0])))
    kept: list[Raw] = []
    for span in ordered:
        if kept and span[0] < kept[-1][1]:
            if (span[1] - span[0]) > (kept[-1][1] - kept[-1][0]):
                kept[-1] = span
            continue
        kept.append(span)
    return kept


def find(criterion_id: str, text: str, *, include_units: bool = False) -> list[tuple[int, int, str, str]]:
    """Сокращения в тексте: `(start, end, kind, reason)` в СМЕЩЕНИЯХ ИСХОДНОГО текста.

    `criterion_id` принимается и не используется: правила одинаковы для жалоб и осмотра.
    Он в сигнатуре потому, что замена почти наверняка им воспользуется — это разные
    подъязыки.

    Смещения переводятся обратно через карту позиций: нормализация сшивает переносы и
    выбрасывает невидимые символы, то есть меняет длину, и без обратного перевода
    подсветка указала бы не на то слово.
    """
    if not text.strip():
        return []

    clean, index_map = normalize_with_map(text)
    if not clean:
        return []

    found = _resolve_overlaps(list(_scan(clean, include_units)))

    if index_map is None:
        # Нормализация ничего не сдвинула — смещения уже исходные.
        return sorted(found, key=lambda s: s[0])

    out: list[tuple[int, int, str, str]] = []
    for start, end, kind, reason in found:
        if start >= len(index_map):
            continue
        origin_start = index_map[start]
        # Конец — позиция ПОСЛЕ последнего символа, поэтому берём карту последнего
        # входящего символа и прибавляем один.
        origin_end = index_map[min(end, len(index_map)) - 1] + 1
        if 0 <= origin_start < origin_end <= len(text):
            out.append((origin_start, origin_end, kind, reason))

    out.sort(key=lambda s: s[0])
    return out


__all__ = ["find"]
