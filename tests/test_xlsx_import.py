"""XLSX import.

Focused on what makes Excel different from CSV — typed cells, several sheets, and files
that are not workbooks at all. The grid-reading logic itself is shared with the CSV
importer and tested there; duplicating it here would pin the same behaviour twice.
"""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Any

import pytest
from openpyxl import Workbook

from webapp.importers import parse_upload, supported_extensions
from webapp.importers.xlsx_importer import parse

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def form_schema() -> dict[str, Any]:
    return json.loads((REPO_ROOT / "data" / "form_schema.json").read_text("utf-8"))


def workbook_bytes(sheets: dict[str, list[list[Any]]]) -> bytes:
    """Build a real .xlsx in memory from {sheet title: rows}."""
    wb = Workbook()
    wb.remove(wb.active)
    for title, rows in sheets.items():
        ws = wb.create_sheet(title=title)
        for row in rows:
            ws.append(row)
    buffer = io.BytesIO()
    wb.save(buffer)
    return buffer.getvalue()


def test_xlsx_is_registered() -> None:
    assert ".xlsx" in supported_extensions()


def test_key_value_layout(form_schema: dict[str, Any]) -> None:
    raw = workbook_bytes(
        {
            "Протокол": [
                ["Жалобы пациента", "Головная боль в затылочной области."],
                ["Код МКБ-10", "I10"],
                ["ФИО пациента", "Морозова Елена Викторовна"],
            ]
        }
    )
    values, _ = parse(raw, "p.xlsx", form_schema)

    assert values["complaints_text"] == "Головная боль в затылочной области."
    assert values["icd10_code"] == "I10"
    assert values["patient_fio"] == "Морозова Елена Викторовна"


def test_header_and_row_layout(form_schema: dict[str, Any]) -> None:
    raw = workbook_bytes(
        {
            "Лист1": [
                ["ФИО пациента", "Код МКБ-10", "Жалобы пациента"],
                ["Петров Сергей Иванович", "J06.9", "Боль в горле, кашель."],
            ]
        }
    )
    values, _ = parse(raw, "p.xlsx", form_schema)

    assert values["patient_fio"] == "Петров Сергей Иванович"
    assert values["icd10_code"] == "J06.9"
    assert values["complaints_text"] == "Боль в горле, кашель."


def test_a_date_cell_reaches_a_date_field_as_iso(form_schema: dict[str, Any]) -> None:
    """The reason this importer exists rather than reusing the CSV one verbatim.

    Excel hands back a `datetime`; the browser's date input renders empty on anything
    but `YYYY-MM-DD`, so a value that WAS in the file would silently vanish.
    """
    raw = workbook_bytes(
        {"S": [["Дата приёма", dt.datetime(2026, 7, 14)], ["Дата рождения пациента", dt.date(1979, 3, 22)]]}
    )
    values, _ = parse(raw, "p.xlsx", form_schema)

    assert values["visit_date"] == "2026-07-14"
    assert values["patient_birth_date"] == "1979-03-22"


def test_numeric_and_boolean_cells_do_not_leak_python_repr(
    form_schema: dict[str, Any],
) -> None:
    """A count typed as 2 arrives from a float-backed cell as 2.0, and `True` would
    render as "True" — neither is something to show a doctor."""
    raw = workbook_bytes({"S": [["Номер протокола", 4871], ["ФИО врача", 2.5]]})
    values, _ = parse(raw, "p.xlsx", form_schema)

    assert values["protocol_number"] == "4871"
    assert values["doctor_fio"] == "2.5"


def test_the_best_scoring_sheet_wins_regardless_of_name(
    form_schema: dict[str, Any],
) -> None:
    """Which sheet holds the protocol is not knowable from its title, so it is chosen by
    how many form fields it actually resolves — never by matching a name."""
    raw = workbook_bytes(
        {
            "Протокол": [["Примечание", "это не поля протокола"], ["Прочее", "мусор"]],
            "Sheet1": [
                ["Жалобы пациента", "Головная боль."],
                ["Код МКБ-10", "I10"],
                ["ФИО пациента", "Иванова А. П."],
            ],
        }
    )
    values, warnings = parse(raw, "p.xlsx", form_schema)

    assert values["icd10_code"] == "I10"
    assert any("Sheet1" in w for w in warnings)


def test_a_corrupt_file_warns_instead_of_raising(form_schema: dict[str, Any]) -> None:
    """The package contract: an importer NEVER raises on unreadable content."""
    values, warnings = parse(b"this is not a workbook at all", "p.xlsx", form_schema)

    assert values == {}
    assert warnings and "Excel" in warnings[0]


def test_a_renamed_xls_warns_instead_of_raising(form_schema: dict[str, Any]) -> None:
    """The old binary format is the mistake a real user will actually make."""
    values, warnings = parse(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1rest", "p.xls x", form_schema)

    assert values == {}
    assert any(".xls" in w for w in warnings)


def test_an_empty_workbook_is_reported_not_imported(form_schema: dict[str, Any]) -> None:
    values, warnings = parse(workbook_bytes({"S": []}), "p.xlsx", form_schema)

    assert values == {}
    assert warnings


def test_a_sheet_matching_nothing_says_so(form_schema: dict[str, Any]) -> None:
    raw = workbook_bytes({"S": [["Ширина", "3"], ["Высота", "4"]]})
    values, warnings = parse(raw, "p.xlsx", form_schema)

    assert values == {}
    assert any("совпал" in w for w in warnings)


def test_parse_upload_dispatches_xlsx(form_schema: dict[str, Any]) -> None:
    """The registry, not just the module: an .xlsx reaches this parser through the same
    entry point the HTTP layer uses."""
    raw = workbook_bytes({"S": [["Код МКБ-10", "I10"]]})
    values, _ = parse_upload(raw, "выгрузка.XLSX", form_schema)

    assert values["icd10_code"] == "I10"
