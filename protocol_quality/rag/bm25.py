"""Свой разреженный поиск BM25 — ~50 строк чистого Python, без зависимостей.

## Зачем свой, а не только эмбеддинги

Плотный поиск (bge-m3) размывает ТОЧНЫЕ ЯКОРЯ: код АТХ `A02BC`, `K29.3`, `H. pylori`,
торговое название препарата. Для запроса «противопоказан ли омепразол при беременности»
важно, чтобы «омепразол» и «беременность» встретились дословно, а не «примерно рядом в
смысловом пространстве». BM25 это держит; гибрид (RRF в `retrieve`) берёт лучшее из двух.

## Токенизация

Приводим к нижнему регистру и режем на алфавитно-цифровые последовательности, СОХРАНЯЯ
точки ВНУТРИ кода: `k29.3` остаётся одним токеном, `a02bc` — одним, `13с-уреазный`
распадается на `13с` и `уреазный` (дефис — граница). Так дословные коды ищутся как
единое целое, а морфология («омепразол/омепразола») страдает — но это забота плотного
канала, а не разреженного.

## Хранение

Сериализуем СЫРЫЕ токены документов, а не предпосчитанные веса: корпус маленький (сотни
чанков), idf пересчитывается при загрузке за миллисекунды, зато формат тривиальный и
переживает смену параметров k1/b без инвалидции индекса.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable, Sequence

#: Токен = буквенно-цифровой прогон, возможно с точками ВНУТРИ (код `k29.3`, `a02bc`).
#: Точка на конце/в начале в токен не входит.
_TOKEN_RE = re.compile(r"[a-zа-яё0-9]+(?:\.[a-zа-яё0-9]+)*")

DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


def tokenize(text: str) -> list[str]:
    """Разбить текст на токены BM25. Детерминированно, без внешних словарей."""
    return _TOKEN_RE.findall(text.lower())


class BM25:
    """Okapi BM25 над списком уже токенизированных документов.

    Индекс документов совпадает по позиции с матрицей эмбеддингов и `meta.jsonl`, поэтому
    `score` возвращает баллы в том же порядке, что и плотный канал, и оба сливаются по
    индексу без перекладывания.
    """

    def __init__(
        self,
        docs: Sequence[Sequence[str]],
        *,
        k1: float = DEFAULT_K1,
        b: float = DEFAULT_B,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.docs: list[list[str]] = [list(d) for d in docs]
        self.doc_len = [len(d) for d in self.docs]
        self.n = len(self.docs)
        self.avgdl = (sum(self.doc_len) / self.n) if self.n else 0.0

        # Частота документов для каждого терма и предпосчитанные частоты в документе.
        self.df: dict[str, int] = {}
        self.tf: list[dict[str, int]] = []
        for tokens in self.docs:
            freqs: dict[str, int] = {}
            for tok in tokens:
                freqs[tok] = freqs.get(tok, 0) + 1
            self.tf.append(freqs)
            for tok in freqs:
                self.df[tok] = self.df.get(tok, 0) + 1

        # idf по классической форме BM25 с +1 внутри логарифма — неотрицательный.
        self.idf: dict[str, float] = {
            tok: math.log(1 + (self.n - freq + 0.5) / (freq + 0.5))
            for tok, freq in self.df.items()
        }

    def score(self, query: str | Iterable[str]) -> list[float]:
        """Балл BM25 каждого документа для запроса. Длина = числу документов."""
        terms = tokenize(query) if isinstance(query, str) else list(query)
        scores = [0.0] * self.n
        if not terms or self.n == 0:
            return scores
        for i in range(self.n):
            freqs = self.tf[i]
            length = self.doc_len[i]
            denom_norm = self.k1 * (1 - self.b + self.b * length / (self.avgdl or 1))
            total = 0.0
            for term in terms:
                tf = freqs.get(term)
                if not tf:
                    continue
                total += self.idf.get(term, 0.0) * (tf * (self.k1 + 1)) / (tf + denom_norm)
            scores[i] = total
        return scores

    def top(self, query: str | Iterable[str], k: int) -> list[tuple[int, float]]:
        """Топ-k (индекс, балл) по убыванию, только с положительным баллом."""
        scored = [(i, s) for i, s in enumerate(self.score(query)) if s > 0]
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:k]

    def to_dict(self) -> dict[str, Any]:
        return {"k1": self.k1, "b": self.b, "docs": self.docs}

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BM25":
        return cls(raw["docs"], k1=raw.get("k1", DEFAULT_K1), b=raw.get("b", DEFAULT_B))


__all__ = ["BM25", "tokenize"]
