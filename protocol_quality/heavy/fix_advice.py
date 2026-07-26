"""LLM-советник «как исправить»: короткая подсказка по каждому дефекту.

Это ПОСТ-ОБРАБОТКА над уже собранным списком дефектов, а не детектор. Причина в том,
что самые частые дефекты лекарств (D29 «только торговое наименование», D24 «не указана
доза», DS01 «нет длительности», D14 «два препарата одного действия») детерминированы и
приходят из лёгкого тира — тяжёлый LLM их не переэмитит, поэтому навесить на них совет
может только отдельный проход, читающий финальный список.

    attach_fix_suggestions(defects, values, dictionary, *, client=None, cache=None)
        -> list[Defect]   # те же дефекты, но с проставленным `fix_suggestion`, где он известен

Контракт вокруг него держит систему предсказуемой:

  * ОДИН батч-вызов модели на все промахи кэша, а не по вызову на дефект (латентность:
    тяжёлый тир и без того делает ~7 обращений на протокол);
  * `temperature=0` у вызывающего — один и тот же дефект даёт один и тот же совет, иначе
    текст «прыгает» между прогонами и React-ключи в UI текут;
  * кэш по `(код, цитата)` на диске — «Проверить» дозаполняет его, а демо прогревается
    заранее, поэтому подсказки показываются мгновенно и не зависят от запущенной модели;
  * без клиента ИЛИ при промахе без модели `fix_suggestion` остаётся `None` — UI просто
    не рисует строку. Совет никогда не выдумывает код/тяжесть — только текст-подсказку.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from protocol_quality.contracts import Defect, Dictionary

logger = logging.getLogger(__name__)

#: Каталог/файл кэша по умолчанию — рядом со словарём, чтобы прогретый кэш ехал с репой.
DEFAULT_CACHE_PATH = Path(__file__).resolve().parents[2] / "data" / "fix_advice_cache.json"

#: JSON Schema для structured output: массив {id, рекомендация}.
_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "рекомендации": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "рекомендация": {"type": "string"},
                },
                "required": ["id", "рекомендация"],
            },
        }
    },
    "required": ["рекомендации"],
}

_SYSTEM = (
    "Ты помогаешь врачу быстро дозаполнить протокол. По каждому дефекту дай ГОТОВУЮ "
    "подсказку — конкретное значение или формулировку, которую врач сразу подставит в "
    "текст, а НЕ инструкцию вида «укажите / замените / добавьте». По-русски, коротко "
    "(до 12 слов), без вступлений и без markdown. Не оценивай тяжесть и не выдумывай новых "
    "дефектов.\n"
    "Отвечай ЗНАЧЕНИЕМ, а не действием:\n"
    "  • нет МНН, «Париет»            → «Париет (рабепразол)»\n"
    "  • нет дозы, «Нексиум»          → «Нексиум 20 мг» (типовая доза)\n"
    "  • нет длительности, «Де-нол»   → «курс 4–8 недель»\n"
    "  • два препарата одного действия → «достаточно одного ИПП: Париет»\n"
    "  • обрезанные/сокращённые слова → раскрой КАЖДОЕ по контексту поля в полную "
    "форму: «ПЖК» → «подкожно-жировая клетчатка», «см.» → «сантиметров»; несколько — "
    "через «; ». Слово, которое уже полное (напр. «вертиго»), не трогай и не повторяй.\n"
    "Отвечай строго JSON по схеме."
)


def _quote(defect: Defect) -> str:
    """Опора для ключа кэша: точная цитата, а при её отсутствии — сам текст находки."""
    if defect.anchor is not None and defect.anchor.quote:
        return defect.anchor.quote
    return defect.message


class FixCache:
    """Кэш подсказок по ключу `sha1(код|цитата)`, опционально с файлом на диске."""

    def __init__(self, path: Path | None = None, data: Mapping[str, str] | None = None) -> None:
        self.path = path
        self._data: dict[str, str] = dict(data or {})
        if path is not None and path.exists():
            try:
                loaded = json.loads(path.read_text("utf-8"))
                if isinstance(loaded, dict):
                    self._data.update({str(k): str(v) for k, v in loaded.items()})
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("не смог прочитать кэш подсказок %s: %s", path, exc)

    @staticmethod
    def key(defect: Defect) -> str:
        return hashlib.sha1(f"{defect.code}|{_quote(defect)}".encode("utf-8")).hexdigest()

    def get(self, defect: Defect) -> str | None:
        return self._data.get(self.key(defect))

    def set(self, defect: Defect, text: str) -> None:
        self._data[self.key(defect)] = text

    def save(self) -> None:
        if self.path is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(
                json.dumps(self._data, ensure_ascii=False, indent=2, sort_keys=True), "utf-8"
            )
        except OSError as exc:
            logger.warning("не смог записать кэш подсказок %s: %s", self.path, exc)


def _norm(text: str) -> str:
    """Fold to a comparable form for the echo check: case + punctuation are noise."""
    return re.sub(r"[^\w]+", " ", text.lower()).strip()


def _is_echo(suggestion: str, defect: Defect) -> bool:
    """True when the «suggestion» merely repeats the flagged text and helps no one.

    A defect about a truncated word can carry a false positive — «вертиго» is a complete
    word the abbreviation detector still flags — and a weak model then echoes it back as
    the fix. Showing «Подсказка: вертиго» is worse than showing nothing, so an answer that
    equals the anchored quote or one of the «…»-quoted fragments in the message is dropped.
    """
    value = _norm(suggestion)
    if not value:
        return True
    if defect.anchor is not None and defect.anchor.quote and value == _norm(defect.anchor.quote):
        return True
    fragments = {_norm(f) for f in re.findall(r"«([^»]+)»", defect.message)}
    return value in fragments


def _label_of(dictionary: Dictionary, code: str) -> str:
    """Каноническая формулировка правила из закрытого словаря (для контекста промпта)."""
    for d in dictionary.defects:
        if d.code == code:
            return d.label
    return code


def _inn_hints(values: Mapping[str, Any]) -> dict[str, str]:
    """Бренд → МНН для препаратов, названных только торговым именем.

    Позволяет модели дать КОНКРЕТНЫЙ совет по D29 («Париет (рабепразол)»), а не общий.
    Best-effort: любая осечка парсера — пустой словарь, а не падение советника.
    """
    try:
        from protocol_quality.light.meds_vocab import (
            BRAND_TO_INN,
            FIELD_ID,
            normalize,
            parse_prescriptions,
        )

        text = values.get(FIELD_ID)
        if not isinstance(text, str) or not text.strip():
            return {}
        hints: dict[str, str] = {}
        for entry in parse_prescriptions(text):
            brand = getattr(entry, "brand", None)
            if getattr(entry, "brand_only", False) and brand:
                inn = BRAND_TO_INN.get(normalize(brand))
                if inn:
                    hints[brand] = inn
        return hints
    except Exception as exc:  # noqa: BLE001 — enrichment must never break the advisor
        logger.debug("INN-подсказки недоступны: %s", exc)
        return {}


def _build_prompt(
    defects: Sequence[Defect], values: Mapping[str, Any], dictionary: Dictionary
) -> str:
    lines = [
        "Для каждого дефекта верни его id и ГОТОВУЮ подсказку — конкретное "
        "значение/формулировку для вставки, не инструкцию:",
        "",
    ]
    for d in defects:
        lines.append(f"- id: {d.id}")
        lines.append(f"  правило: {_label_of(dictionary, d.code)}")
        lines.append(f"  найдено: {d.message}")
        if d.anchor is not None and d.anchor.quote:
            lines.append(f"  фрагмент: {d.anchor.quote}")
        # The field's text as context: a truncated word can only be expanded («ПЖК» →
        # «подкожно-жировая клетчатка») from what surrounds it, so the raw fragment alone
        # is not enough — without this the model can only echo the flagged word back.
        field = (d.anchor.field_id if d.anchor is not None else None) or d.criterion_id
        text = values.get(field)
        if isinstance(text, str) and text.strip():
            snippet = " ".join(text.split())[:400]
            lines.append(f"  контекст: {snippet}")
    hints = _inn_hints(values)
    if hints:
        pairs = "; ".join(f"{brand} → {inn}" for brand, inn in hints.items())
        lines.append("")
        lines.append(f"МНН для препаратов без международного наименования: {pairs}.")
    return "\n".join(lines)


def attach_fix_suggestions(
    defects: Sequence[Defect],
    values: Mapping[str, Any],
    dictionary: Dictionary,
    *,
    client: Any | None = None,
    cache: FixCache | None = None,
) -> list[Defect]:
    """Навесить `fix_suggestion` на дефекты: из кэша, иначе — одним вызовом модели.

    Возвращает НОВЫЙ список (дефекты неизменяемы). Дефект, для которого подсказка не
    нашлась и не сгенерирована, возвращается с `fix_suggestion=None`.
    """
    if not defects:
        return []
    cache = cache if cache is not None else FixCache()

    resolved: dict[str, str] = {}
    # Уже готовая подсказка (например, из сохранённого отчёта) сохраняется и не переспрашивается.
    for d in defects:
        if d.fix_suggestion:
            resolved[d.id] = d.fix_suggestion
    for d in defects:
        if d.id not in resolved:
            cached = cache.get(d)
            if cached:
                resolved[d.id] = cached

    misses = [d for d in defects if d.id not in resolved]
    if misses and client is not None:
        by_id = {d.id: d for d in misses}
        try:
            obj, _ms = client.json(
                _build_prompt(misses, values, dictionary),
                _SCHEMA,
                system=_SYSTEM,
                temperature=0.0,
                max_tokens=800,
            )
        except Exception as exc:  # noqa: BLE001 — a model outage must not fail analysis
            logger.warning("советник не смог обратиться к модели: %s", exc)
            obj = {}
        for item in (obj or {}).get("рекомендации") or []:
            if not isinstance(item, Mapping):
                continue
            target = by_id.get(str(item.get("id", "")))
            text = str(item.get("рекомендация", "")).strip()
            if target is not None and text and not _is_echo(text, target):
                resolved[target.id] = text
                cache.set(target, text)
        cache.save()

    return [replace(d, fix_suggestion=resolved.get(d.id)) for d in defects]


# --- Orchestration the webapp calls -------------------------------------------


def _cache_path() -> Path:
    """Where the persistent hint cache lives — overridable so a demo/test can redirect it."""
    override = os.environ.get("BEGOOD_FIX_CACHE", "").strip()
    return Path(override) if override else DEFAULT_CACHE_PATH


def _llm_enabled() -> bool:
    """Kill-switch for the LIVE model call (cache still served). `BEGOOD_FIX_ADVICE_LLM=0`
    keeps the advisor cache-only — useful for offline demos and hermetic tests."""
    return os.environ.get("BEGOOD_FIX_ADVICE_LLM", "1").strip() not in {"0", "false", "no"}


def annotate(
    defects: Sequence[Defect],
    values: Mapping[str, Any],
    dictionary: Dictionary,
    *,
    run_llm: bool,
    cache: FixCache | None = None,
    client: Any | None = None,
) -> list[Defect]:
    """Attach fix hints for the webapp: cache first, a live model only when needed.

    `run_llm` is True only when the heavy tier ran (the «Проверить» path). A session is
    opened LAZILY and ONLY when there are cache misses, so a warm cache — the demo case —
    costs nothing and needs no model. Ollama being down degrades to cache-only, never an
    error: analysis must survive a missing model.
    """
    if not defects:
        return []
    cache = cache if cache is not None else FixCache(_cache_path())

    if client is None and run_llm and _llm_enabled():
        misses = [d for d in defects if not d.fix_suggestion and cache.get(d) is None]
        if misses:
            try:
                from protocol_quality.heavy import llm_client

                with llm_client.session(model=llm_client.heavy_model()) as live:
                    return attach_fix_suggestions(
                        defects, values, dictionary, client=live, cache=cache
                    )
            except Exception as exc:  # noqa: BLE001 — no model? serve the cache, don't fail
                logger.warning("советник: живой LLM недоступен (%s) — только кэш", exc)

    return attach_fix_suggestions(defects, values, dictionary, client=client, cache=cache)


__all__ = ["DEFAULT_CACHE_PATH", "FixCache", "annotate", "attach_fix_suggestions"]
