"""Единица корпуса — `Chunk`. Только данные, никакой логики.

Чанк — это фрагмент документа с метаданными, по которым ретрив фильтрует ДО ранжирования
(«запрос про противопоказания идёт в ГРЛС нужного препарата, а не в весь корпус»). Поля
метаданных закрыты и совпадают с тем, что описано в README, раздел «Метаданные чанка».

`to_dict`/`from_dict` держат формат `meta.jsonl` в индексе стабильным: одна строка JSON
на чанк, порядок строк совпадает с порядком строк матрицы `vectors.npy`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

#: Тип документа. Закрытый набор — по нему фильтруется ретрив.
DocType = Literal["кр", "стандарт", "грлс"]

#: Возрастная модель пациента, к которой относится фрагмент. «any» — общий текст
#: (инструкция ГРЛС, шапка стандарта), подходит и взрослым, и детям.
Population = Literal["adults", "children", "any"]


@dataclass(frozen=True, slots=True)
class Chunk:
    """Фрагмент корпуса знаний с метаданными для фильтрации.

    `id` стабилен и детерминирован: `f"{doc_id}#{ordinal}"`. `doc_id` — имя файла без
    расширения. `section` — заголовок раздела, к которому фрагмент относится (для ГРЛС
    это «Противопоказания», «Взаимодействие» и т.п.; для КР — ближайший вышестоящий
    заголовок). `drug` — МНН для инструкций ГРЛС, пустая строка для остального.
    """

    id: str
    doc_id: str
    doc_type: DocType
    section: str
    population: Population
    drug: str
    text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "section": self.section,
            "population": self.population,
            "drug": self.drug,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "Chunk":
        return cls(
            id=str(raw["id"]),
            doc_id=str(raw["doc_id"]),
            doc_type=raw["doc_type"],
            section=str(raw.get("section", "")),
            population=raw.get("population", "any"),
            drug=str(raw.get("drug", "")),
            text=str(raw["text"]),
        )


__all__ = ["Chunk", "DocType", "Population"]
