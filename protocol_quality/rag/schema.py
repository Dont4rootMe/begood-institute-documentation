"""Единица корпуса — `Chunk`. Только данные, никакой логики.

Чанк — это фрагмент документа с метаданными, по которым ретрив фильтрует ДО ранжирования
(«запрос про противопоказания идёт в ГРЛС нужного препарата, а не в весь корпус»). Поля
метаданных закрыты и совпадают с тем, что описано в README, раздел «Метаданные чанка».

`to_dict`/`from_dict` держат формат `meta.jsonl` в индексе стабильным: одна строка JSON
на чанк, порядок строк совпадает с порядком строк матрицы `vectors.npy`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

#: Тип документа. Закрытый набор — по нему фильтруется ретрив.
DocType = Literal["кр", "стандарт", "грлс", "fact"]

#: Возрастная модель пациента, к которой относится фрагмент. «any» — общий текст
#: (инструкция ГРЛС, шапка стандарта), подходит и взрослым, и детям.
Population = Literal["adults", "children", "any"]

ChunkType = Literal[
    "source_passage",
    "semantic_fact",
    "defect_evidence",
    "standard_atomic",
    "drug_section",
]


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
    chunk_type: ChunkType = "source_passage"
    section_kind: str = ""
    page_start: int | None = None
    page_end: int | None = None
    source_path: str = ""
    fact_key: str = ""
    defect_codes: tuple[str, ...] = ()
    icd_codes: tuple[str, ...] = ()
    mnn: str = ""
    atc: str = ""
    keywords: tuple[str, ...] = ()
    defect_scopes: tuple[str, ...] = ("train_defects", "full_defects")
    is_noise: bool = False
    source_quote: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "doc_id": self.doc_id,
            "doc_type": self.doc_type,
            "section": self.section,
            "population": self.population,
            "drug": self.drug,
            "text": self.text,
            "chunk_type": self.chunk_type,
            "section_kind": self.section_kind,
            "page_start": self.page_start,
            "page_end": self.page_end,
            "source_path": self.source_path,
            "fact_key": self.fact_key,
            "defect_codes": list(self.defect_codes),
            "icd_codes": list(self.icd_codes),
            "mnn": self.mnn,
            "atc": self.atc,
            "keywords": list(self.keywords),
            "defect_scopes": list(self.defect_scopes),
            "is_noise": self.is_noise,
            "source_quote": self.source_quote,
            "metadata": dict(self.metadata),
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
            chunk_type=raw.get("chunk_type", "source_passage"),
            section_kind=str(raw.get("section_kind", "")),
            page_start=_optional_int(raw.get("page_start")),
            page_end=_optional_int(raw.get("page_end")),
            source_path=str(raw.get("source_path", "")),
            fact_key=str(raw.get("fact_key", "")),
            defect_codes=tuple(str(x) for x in raw.get("defect_codes") or ()),
            icd_codes=tuple(str(x) for x in raw.get("icd_codes") or ()),
            mnn=str(raw.get("mnn", "")),
            atc=str(raw.get("atc", "")),
            keywords=tuple(str(x) for x in raw.get("keywords") or ()),
            defect_scopes=tuple(
                str(x)
                for x in raw.get("defect_scopes")
                or ("train_defects", "full_defects")
            ),
            is_noise=bool(raw.get("is_noise", False)),
            source_quote=str(raw.get("source_quote", "")),
            metadata=dict(raw.get("metadata") or {}),
        )


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


__all__ = ["Chunk", "ChunkType", "DocType", "Population"]
