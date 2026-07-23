"""Стандарт медпомощи → машинный перечень. Данные модуля 1 (`standard_rules`).

Стандарт (приказ Минздрава №49н) задаёт ЗАКРЫТЫЙ перечень услуг и препаратов при K29 с
усреднённой частотой предоставления. Отсюда — детерминированное сравнение множеств: что
из обязательного ядра не назначено (D48/D53) и что назначено вне перечня (D49/D57). RAG
здесь не нужен: перечень закрыт, вывод объясним дословно.

## Почему парсер текста, а не `extract_tables`

Таблицы в этом PDF ПОЗИЦИОННЫЕ (без линий), и `page.extract_tables()` возвращает 0.
Зато `extract_text` даёт каждую строку услуги целиком: `КОД НАИМЕНОВАНИЕ ЧАСТОТА КРАТНОСТЬ`.
Парсим построчно.

## Две ловушки, проверенные на этом файле

* коды услуг РАЗНОЙ формы: `A07.16.006` (2·2·3), `B03.016.002` (2·3·3),
  `A08.16.002.001` (2·2·3·3). Жёсткий шаблон «две-две-три цифры» теряет ОАК — а это
  красное ядро. Отсюда гибкая группа цифр в регулярке ниже.
* коды АТХ в PDF набраны с КИРИЛЛИЧЕСКИМИ двойниками: `A02ВС` — это латинская `A` и
  кириллические `В`,`С`. Настоящий код — `A02BC`. Нормализуем двойники в латиницу, иначе
  сравнение с МНН/группой развалится.

Результат сохраняется в `data/knowledge/standard_gastritis.json` и коммитится: это
курируемый производный артефакт, а не индекс (тот в .gitignore).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from protocol_quality.rag.ingest import KNOWLEDGE_DIR

STANDARD_PDF = KNOWLEDGE_DIR / "standards" / "standard_gastritis_adults.pdf"
STANDARD_JSON = KNOWLEDGE_DIR / "standard_gastritis.json"

SCHEMA = 1

#: Частота предоставления, с которой услуга считается ОБЯЗАТЕЛЬНЫМ ядром. В этом стандарте
#: максимум — 0.77 (ОАК), поэтому порог относительный: 0.5 отсекает ядро (ОАК 0.77,
#: гистология 0.72, ЭГДС 0.76, биопсия 0.72, уреазный тест 0.56) от «по показаниям»
#: (гастрин 0.13, антиген в кале 0.15, ИГХ 0.06).
OBLIGATORY_FREQ = 0.5

#: Строка услуги: код, наименование, частота (дробь через запятую), кратность.
_SERVICE = re.compile(r"^([A-ZА-Я]\d{2}(?:\.\d{2,3})+)\s+(.*?)\s+(\d+,\d+)\s+(\d+)\s*$")
#: Заголовок группы АТХ, приклеенный к названию группы: `A02ВСИнгибиторы протонного насоса`.
_ATX = re.compile(r"^([A-ZА-Я]\d{2}[A-ZА-Я]{2})(.*)$")
#: Строка препарата: наименование, частота, единица, ССД, СКД.
_DRUG = re.compile(
    r"^([А-ЯЁ][А-Яа-яёA-Za-z +/-]+?)\s+(\d+,\d+)\s+(мг|г|мл|мкг|ЕД|МЕ)\s+([\d +]+)\s+([\d +]+)\s*$"
)

#: Кириллические двойники латинских букв, встречающиеся в кодах АТХ этого PDF.
_CYR2LAT = str.maketrans("АВСЕНКМОРТХ", "ABCEHKMOPTX")

#: Префикс кода услуги → тип. Гистология биоптата (A08) — лабораторное (морфология); ЭГДС
#: (A03.16) и эндоскопическая биопсия (A11.16) — инструментальное.
_TYPE_BY_PREFIX: tuple[tuple[str, str], ...] = (
    ("A03.16", "instr"),
    ("A11.16", "instr"),
    ("A04", "instr"),
    ("A05", "instr"),
    ("A06", "instr"),
    ("B01", "consult"),
    ("A13", "nonmed"),
    ("A19", "nonmed"),
    ("A21", "nonmed"),
    ("A07", "lab"),
    ("A08", "lab"),
    ("A09", "lab"),
    ("A26", "lab"),
    ("B03", "lab"),
)

#: Класс препарата по префиксу АТХ — для правила эрадикации (D16) и перечня (D17).
_DRUG_CLASS: tuple[tuple[str, str], ...] = (
    ("A02BC", "ипп"),
    ("A02BX", "гастропротектор"),
    ("A03", "прокинетик"),
    ("J01", "антибактериальный"),
    ("P01AB", "антибактериальный"),
)


def _lat(code: str) -> str:
    return code.translate(_CYR2LAT)


def _classify_service(code: str) -> str:
    for prefix, kind in _TYPE_BY_PREFIX:
        if code.startswith(prefix):
            return kind
    return "lab"


def _classify_drug(atc: str) -> str:
    for prefix, klass in _DRUG_CLASS:
        if atc.startswith(prefix):
            return klass
    return "прочее"


def build_from_pdf(path: Path = STANDARD_PDF) -> dict[str, Any]:
    """Разобрать стандарт в машинный перечень. По коду берём МАКСИМАЛЬНУЮ частоту.

    Одна и та же услуга встречается и в разделе диагностики (высокая частота), и в разделе
    лечения/контроля (низкая, повторно). Обязательность решает диагностический максимум,
    поэтому берём наибольшую частоту по коду.
    """
    import pdfplumber

    with pdfplumber.open(str(path)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]

    services: dict[str, dict[str, Any]] = {}
    for text in pages:
        for line in text.splitlines():
            match = _SERVICE.match(line.strip())
            if not match:
                continue
            code = _lat(match.group(1))
            freq = float(match.group(3).replace(",", "."))
            name = match.group(2).strip()
            existing = services.get(code)
            if existing is None or freq > existing["freq"]:
                services[code] = {
                    "code": code,
                    "name": name,
                    "type": _classify_service(code),
                    "freq": freq,
                }

    drugs: list[dict[str, Any]] = []
    current_atx = ""
    for text in pages:
        for line in text.splitlines():
            stripped = line.strip()
            atx_match = _ATX.match(stripped)
            if atx_match and len(atx_match.group(1)) == 5:
                current_atx = _lat(atx_match.group(1))
                continue
            drug_match = _DRUG.match(stripped)
            # Комбинации («Домперидон + Омепразол») переносятся на две строки и парсятся с
            # мусорной дозой; для закрытого множества они не нужны — их компоненты уже в
            # списке по отдельности. Отбрасываем по «+» в названии.
            if drug_match and current_atx and "+" not in drug_match.group(1):
                drugs.append(
                    {
                        "atc": current_atx,
                        "name": drug_match.group(1).strip(),
                        "class": _classify_drug(current_atx),
                        "freq": float(drug_match.group(2).replace(",", ".")),
                        "unit": drug_match.group(3),
                        "ssd": drug_match.group(4).strip(),
                        "skd": drug_match.group(5).strip(),
                    }
                )

    return {
        "schema": SCHEMA,
        "icd": "K29",
        "source": path.name,
        "obligatory_freq": OBLIGATORY_FREQ,
        "services": sorted(services.values(), key=lambda s: (-s["freq"], s["code"])),
        "drugs": drugs,
    }


def save(data: dict[str, Any] | None = None, path: Path = STANDARD_JSON) -> dict[str, Any]:
    data = data or build_from_pdf()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), "utf-8")
    return data


def load(path: Path = STANDARD_JSON) -> dict[str, Any]:
    """Прочитать машинный перечень. Собрать из PDF, если файла ещё нет."""
    if not path.exists():
        return save(path=path)
    return json.loads(path.read_text("utf-8"))


def main() -> int:
    data = save()
    print(f"services: {len(data['services'])}, drugs: {len(data['drugs'])}")
    print(f"→ {STANDARD_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
