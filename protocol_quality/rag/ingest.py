"""PDF → чанки с метаданными. Две ветки извлечения, одна нарезка.

## Две ветки, потому что корпус неоднородный

* **КР и стандарт** — PDF с текстовым слоем. `pdfplumber` отдаёт текст напрямую (проверено:
  КР708 — 69 страниц с текстом, стандарт — таблицы позиционные, но `extract_text` берёт
  всё вместе с частотами).
* **ГРЛС** — СКАНЫ без текстового слоя. `pdftotext`/`pdfplumber`/`PyMuPDF.get_text` дают
  0 символов. Только OCR: достаём исходный JPEG через `doc.extract_image(xref)` и гоним
  `tesseract -l rus --psm 3` (проверено: 1773 чистых символа со страницы). ВАЖНО: OCR по
  ИСХОДНОМУ JPEG, а не по grayscale-рендеру — `-l rus+eng` по серому молча даёт 0.

## Нарезка

Секционно-оконная. Сначала текст режется на РАЗДЕЛЫ по заголовкам (для ГРЛС структура
стабильна — «Показания», «Противопоказания», «Взаимодействие»…; для КР/стандарта —
нумерованные заголовки). Затем длинный раздел окном ~700 символов с перекрытием, чтобы
факт не разрывался посредине. Метка раздела едет в метаданные чанка — по ней ретрив
фильтрует до ранжирования.
"""

from __future__ import annotations

import io
import json
import re
import warnings
from pathlib import Path
from typing import Callable, Iterable

from protocol_quality.rag.schema import Chunk, DocType, Population

warnings.filterwarnings("ignore", category=UserWarning, module="pdfplumber")

#: Каталог корпуса относительно корня репозитория.
REPO_ROOT = Path(__file__).resolve().parents[2]
KNOWLEDGE_DIR = REPO_ROOT / "data" / "knowledge"

#: Подкаталог → тип документа. Единственный источник правды про doc_type.
DIR_DOC_TYPE: dict[str, DocType] = {
    "clinical_recommendations": "кр",
    "standards": "стандарт",
    "drugs": "грлс",
}

WINDOW_CHARS = 700
WINDOW_OVERLAP = 120
SEMANTIC_CHUNKS_FILE = KNOWLEDGE_DIR / "semantic_chunks.jsonl"

# --- Извлечение текста --------------------------------------------------------


def _pages_text(path: Path) -> list[str]:
    """Текст постранично из PDF с текстовым слоем."""
    import pdfplumber

    pages: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text() or "")
    return pages


def _ocr_image(image_bytes: bytes) -> str:
    import pytesseract
    from PIL import Image

    with Image.open(io.BytesIO(image_bytes)) as img:
        # `--psm 3` — полная автосегментация страницы, `rus` по ИСХОДНОМУ изображению.
        return pytesseract.image_to_string(img, lang="rus", config="--psm 3")


def _pages_ocr(path: Path) -> list[str]:
    """Текст постранично из скана через OCR.

    Сначала пробуем вытащить встроенный JPEG (это и есть скан страницы целиком).
    Если картинок на странице нет — рендерим страницу в растр и OCR-им его: подстраховка
    на случай нестандартной инструкции.
    """
    import fitz  # PyMuPDF

    pages: list[str] = []
    with fitz.open(str(path)) as doc:
        for page in doc:
            images = page.get_images(full=True)
            if images:
                text_parts: list[str] = []
                for image in images:
                    xref = image[0]
                    base = doc.extract_image(xref)
                    text_parts.append(_ocr_image(base["image"]))
                pages.append("\n".join(text_parts))
            else:
                pixmap = page.get_pixmap(dpi=200)
                pages.append(_ocr_image(pixmap.tobytes("png")))
    return pages


# --- Метаданные ---------------------------------------------------------------

#: Маркеры детского документа. КР для детей насыщена ими; КР для взрослых — почти нет.
_CHILD_MARKERS = ("у детей", "детей", "детск", "ребён", "ребен", "педиатр", "подростк")
_ADULT_MARKERS = ("у взрослых", "взросл")


def _detect_population(text: str, filename: str) -> Population:
    """Adults / children по имени файла и содержимому.

    Имя файла — первый сигнал (`_adults`, `_children`), но оно ненадёжно, поэтому решает
    ПЕРЕВЕС маркеров в первых страницах. Детская КР упоминает детей десятки раз, взрослая
    — единицы; на этом перевесе и держится решение. Ничья или пусто → adults (основной
    контингент амбулаторного гастрита), чтобы фрагмент не выпал из ретрива для взрослых.
    """
    low_name = filename.lower()
    if "child" in low_name or "_дет" in low_name or "pediatr" in low_name:
        return "children"
    if "adult" in low_name or "взросл" in low_name:
        return "adults"

    head = text[:6000].lower()
    child = sum(head.count(m) for m in _CHILD_MARKERS)
    adult = sum(head.count(m) for m in _ADULT_MARKERS)
    return "children" if child > adult else "adults"


#: МНН из шапки инструкции ГРЛС. Строка «Международное непатентованное наименование: X».
_MNN_RE = re.compile(
    r"непатентованное\s+наименование[:\s]*([А-Яа-яЁё\- ]{3,60})", re.IGNORECASE
)
#: Транслит имён файлов ГРЛС → МНН, как запасной вариант, если OCR шапки не разобрался.
_DRUG_BY_STEM: dict[str, str] = {
    "omeprazol": "омепразол",
    "pantoprazol": "пантопразол",
    "esomeprazol": "эзомепразол",
    "rabeprazol": "рабепразол",
    "lansoprazol": "лансопразол",
    "claritromicyn": "кларитромицин",
    "claritromicin": "кларитромицин",
    "amoxicilin": "амоксициллин",
    "amoxicillin": "амоксициллин",
    "metronidasol": "метронидазол",
    "metronidazol": "метронидазол",
    "domperidon": "домперидон",
    "itoprid": "итоприд",
    "rebamipid": "ребамипид",
    "trimebutin": "тримебутин",
    "vismut": "висмута трикалия дицитрат",
}


def _detect_drug(text: str, filename: str) -> str:
    """МНН препарата инструкции: сначала из OCR шапки, потом из имени файла."""
    match = _MNN_RE.search(text)
    if match:
        name = match.group(1).strip().strip(".:").split("\n")[0].strip()
        if 3 <= len(name) <= 60:
            return name.lower()
    stem = Path(filename).stem.lower()
    for key, mnn in _DRUG_BY_STEM.items():
        if key in stem:
            return mnn
    return stem


# --- Заголовки разделов -------------------------------------------------------

HeaderMatcher = Callable[[str], str | None]

#: Канонические разделы инструкции ГРЛС и обрывки, по которым OCR-строка опознаётся как
#: заголовок. Порядок не важен — сопоставляется каждая строка.
_GRLS_SECTIONS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Показания", ("показания к применению", "показания")),
    ("Противопоказания", ("противопоказания",)),
    ("С осторожностью", ("с осторожностью",)),
    ("Беременность", ("применение при беременности", "беременность и период")),
    ("Взаимодействие", ("взаимодействие с другими", "взаимодействие")),
    ("Способ применения и дозы", ("способ применения и дозы", "способ применения")),
    ("Побочное действие", ("побочное действие", "нежелательные реакции")),
    ("Передозировка", ("передозировка",)),
    ("Особые указания", ("особые указания",)),
    ("Фармакология", ("фармакологические свойства", "фармакодинамика", "фармакокинетика")),
    ("Форма выпуска", ("форма выпуска",)),
    ("Состав", ("состав",)),
)

_GRLS_SECTION_KIND = {
    "Показания": "drug_indications",
    "Противопоказания": "drug_contraindications",
    "С осторожностью": "drug_cautions",
    "Взаимодействие": "drug_interactions",
    "Способ применения и дозы": "drug_dosage",
}

_NOISE_MARKERS = (
    "библиограф",
    "список литературы",
    "оглавление",
    "содержание",
    "приложение",
    "сокращени",
)

#: Нумерованный заголовок КР/стандарта: «1.», «1.4», «2.1.», «3.1.2» в начале строки.
_NUMBERED_HEADING = re.compile(r"^\s*(\d+(?:\.\d+){0,3})\.?\s+(\S.*)$")


def _grls_header(line: str) -> str | None:
    stripped = line.strip().lower().rstrip(":").strip()
    if len(stripped) > 60:
        return None
    for canonical, patterns in _GRLS_SECTIONS:
        for pat in patterns:
            if stripped == pat or stripped.startswith(pat):
                return canonical
    return None


def _numbered_header(line: str) -> str | None:
    stripped = line.strip()
    if not (3 <= len(stripped) <= 120):
        return None
    match = _NUMBERED_HEADING.match(stripped)
    if match:
        return stripped
    # ЗАГЛАВНЫЕ строки заголовочной длины — тоже раздел (шапки «ПЕРЕЧЕНЬ ЛЕКАРСТВЕННЫХ…»).
    letters = [c for c in stripped if c.isalpha()]
    if letters and len(letters) >= 6 and all(c.isupper() for c in letters):
        return stripped
    return None


# --- Нарезка ------------------------------------------------------------------


def _window(text: str, size: int = WINDOW_CHARS, overlap: int = WINDOW_OVERLAP) -> list[str]:
    """Разбить длинный текст на окна, стараясь резать по границе предложения/слова."""
    text = re.sub(r"[ \t]+", " ", text).strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start + size // 2, end)
            if boundary <= start:
                boundary = text.rfind(" ", start + size // 2, end)
            if boundary > start:
                end = boundary + 1
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def _sectioned_chunks(
    pages: Iterable[str],
    *,
    doc_id: str,
    doc_type: DocType,
    population: Population,
    drug: str,
    header: HeaderMatcher,
    source_path: str = "",
) -> list[Chunk]:
    """Собрать чанки: строки → разделы по заголовкам → окна внутри раздела."""
    sections: list[tuple[str, list[str], list[int]]] = [("—", [], [])]
    for page_number, page in enumerate(pages, 1):
        for raw_line in page.splitlines():
            label = header(raw_line)
            if label is not None:
                sections.append((label, [], [page_number]))
            else:
                sections[-1][1].append(raw_line)
                sections[-1][2].append(page_number)

    chunks: list[Chunk] = []
    ordinal = 0
    for label, lines, page_numbers in sections:
        body = _clean_text("\n".join(lines))
        if not body:
            continue
        section_kind = _section_kind(doc_type, label, body)
        scopes = _defect_scopes(doc_type, section_kind)
        codes = _defect_codes(doc_type, section_kind)
        noise = _is_noise(label, body)
        for piece in _window(body):
            chunks.append(
                Chunk(
                    id=f"{doc_id}#{ordinal}",
                    doc_id=doc_id,
                    doc_type=doc_type,
                    section=label,
                    population=population,
                    drug=drug,
                    text=piece,
                    chunk_type="drug_section" if doc_type == "грлс" else "source_passage",
                    section_kind=section_kind,
                    page_start=min(page_numbers) if page_numbers else None,
                    page_end=max(page_numbers) if page_numbers else None,
                    source_path=source_path,
                    defect_codes=codes,
                    mnn=drug,
                    defect_scopes=scopes,
                    is_noise=noise,
                    source_quote=piece,
                )
            )
            ordinal += 1
    return chunks


def _clean_text(text: str) -> str:
    """Убрать типовой PDF/OCR-мусор, сохранив клинические формулировки."""
    lines: list[str] = []
    previous = ""
    for raw in text.splitlines():
        line = re.sub(r"\s+", " ", raw).strip()
        if not line or re.fullmatch(r"(?:стр\.?\s*)?\d{1,3}", line, re.IGNORECASE):
            continue
        if line == previous:
            continue
        if sum(ch.isalnum() for ch in line) < 3:
            continue
        lines.append(line)
        previous = line
    return "\n".join(lines)


def _is_noise(section: str, text: str) -> bool:
    low = f"{section} {text[:200]}".lower()
    return any(marker in low for marker in _NOISE_MARKERS)


def _section_kind(doc_type: DocType, section: str, text: str) -> str:
    if doc_type == "грлс":
        return _GRLS_SECTION_KIND.get(section, "drug_other")
    low = f"{section} {text[:300]}".lower()
    if any(marker in low for marker in ("диагност", "морфолог", "критерии установления")):
        return "diagnosis"
    if any(marker in low for marker in ("инструмент", "эгдс", "эндоскоп")):
        return "instrumental"
    if any(marker in low for marker in ("лаборатор", "анализ", "h. pylori")):
        return "labs"
    if any(marker in low for marker in ("лечени", "терап", "эрадикац")):
        return "treatment"
    if "жалоб" in low:
        return "complaints"
    if "анамнез" in low:
        return "anamnesis"
    return "standard_service" if doc_type == "стандарт" else "other"


def _defect_scopes(doc_type: DocType, section_kind: str) -> tuple[str, ...]:
    if doc_type == "грлс" and section_kind in {
        "drug_indications",
        "drug_contraindications",
        "drug_cautions",
        "drug_interactions",
        "drug_age_limits",
        "drug_duration",
        "drug_other",
    }:
        return ("full_defects",)
    return ("train_defects", "full_defects")


def _defect_codes(doc_type: DocType, section_kind: str) -> tuple[str, ...]:
    mapping = {
        "diagnosis": ("D02", "D10"),
        "instrumental": ("D53", "D54", "D57"),
        "labs": ("D48", "D52"),
        "treatment": ("D14", "D15", "D24"),
        "standard_service": ("D48", "D52", "D53", "D54", "D57"),
        "drug_indications": ("D12", "D17"),
        "drug_contraindications": ("D18",),
        "drug_cautions": ("D18",),
        "drug_interactions": ("D13",),
        "drug_dosage": ("D20", "D24", "D26", "D27", "D31", "D32", "D33"),
    }
    return mapping.get(section_kind, ())


_SERVICE_CODE_RE = re.compile(r"\bA\d{2}(?:\.\d{2,3}){1,3}\b", re.IGNORECASE)


def _standard_atomic_chunks(
    pages: list[str], *, doc_id: str, source_path: str
) -> list[Chunk]:
    chunks: list[Chunk] = []
    ordinal = 0
    for page_number, page in enumerate(pages, 1):
        for raw in page.splitlines():
            line = _clean_text(raw)
            if not line or not _SERVICE_CODE_RE.search(line):
                continue
            chunks.append(
                Chunk(
                    id=f"{doc_id}#atomic-{ordinal}",
                    doc_id=doc_id,
                    doc_type="стандарт",
                    section="Атомарная строка стандарта",
                    population="adults",
                    drug="",
                    text=line,
                    chunk_type="standard_atomic",
                    section_kind=(
                        "standard_instrumental"
                        if any(x in line.lower() for x in ("эгдс", "эндоскоп", "узи"))
                        else "standard_laboratory"
                    ),
                    page_start=page_number,
                    page_end=page_number,
                    source_path=source_path,
                    defect_codes=("D48", "D52", "D53", "D54", "D57"),
                    defect_scopes=("train_defects", "full_defects"),
                    source_quote=line,
                )
            )
            ordinal += 1
    return chunks


# --- Точки входа --------------------------------------------------------------


def ingest_file(path: Path) -> list[Chunk]:
    """Один PDF → его чанки. Ветка извлечения выбирается по типу документа."""
    doc_type = DIR_DOC_TYPE.get(path.parent.name)
    if doc_type is None:
        return []
    doc_id = path.stem

    if doc_type == "грлс":
        # Инструкции ГРЛС бывают и с текстовым слоем, и сканами. Сначала пробуем текст
        # (быстро, чисто), и только если слоя нет — OCR. Порог 200 символов на документ:
        # у скана `extract_text` даёт 0, у текстового — тысячи.
        pages = _pages_text(path)
        if sum(len(p) for p in pages) < 200:
            pages = _pages_ocr(path)
        text = "\n".join(pages)
        return _sectioned_chunks(
            pages,
            doc_id=doc_id,
            doc_type=doc_type,
            population="any",
            drug=_detect_drug(text, path.name),
            header=_grls_header,
            source_path=str(path.relative_to(REPO_ROOT)),
        )

    pages = _pages_text(path)
    text = "\n".join(pages)
    population: Population = "adults" if doc_type == "стандарт" else _detect_population(
        text, path.name
    )
    chunks = _sectioned_chunks(
        pages,
        doc_id=doc_id,
        doc_type=doc_type,
        population=population,
        drug="",
        header=_numbered_header,
        source_path=str(path.relative_to(REPO_ROOT)),
    )
    if doc_type == "стандарт":
        atomic = _standard_atomic_chunks(
            pages, doc_id=doc_id, source_path=str(path.relative_to(REPO_ROOT))
        )
        if atomic:
            chunks.extend(atomic)
    return chunks


def source_files(knowledge_dir: Path | None = None) -> list[Path]:
    """Все PDF корпуса в детерминированном порядке."""
    root = knowledge_dir or KNOWLEDGE_DIR
    files: list[Path] = []
    for sub in sorted(DIR_DOC_TYPE):
        files.extend(sorted((root / sub).glob("*.pdf")))
    return files


def ingest_all(knowledge_dir: Path | None = None) -> list[Chunk]:
    """Весь корпус → чанки, порядок стабилен (сортировка файлов)."""
    chunks: list[Chunk] = []
    for path in source_files(knowledge_dir):
        chunks.extend(ingest_file(path))
    return chunks


def load_semantic_chunks(path: Path = SEMANTIC_CHUNKS_FILE) -> list[Chunk]:
    """Загрузить ручные/экспертные fact и defect-evidence cards."""
    if not path.exists():
        return []
    chunks: list[Chunk] = []
    for line_number, line in enumerate(path.read_text("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            chunks.append(Chunk.from_dict(json.loads(line)))
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_number}: некорректный semantic chunk: {exc}") from exc
    return chunks


def ingest_semantic_all(
    scope: str,
    knowledge_dir: Path | None = None,
    *,
    include_pdf: bool = True,
) -> list[Chunk]:
    chunks = ingest_all(knowledge_dir) if include_pdf else []
    chunks.extend(load_semantic_chunks((knowledge_dir or KNOWLEDGE_DIR) / "semantic_chunks.jsonl"))
    return [
        chunk
        for chunk in chunks
        if scope in chunk.defect_scopes and not chunk.is_noise
    ]


__all__ = [
    "KNOWLEDGE_DIR",
    "ingest_all",
    "ingest_file",
    "ingest_semantic_all",
    "load_semantic_chunks",
    "source_files",
]
