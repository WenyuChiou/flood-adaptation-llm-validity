from docx import Document
import pytest


@pytest.fixture(autouse=True)
def synthetic_prompt_household(monkeypatch, synthetic_survey):
    monkeypatch.setattr("floodllm.personas.load_survey",
                        lambda: synthetic_survey.copy())

from floodllm import config
from floodllm.backends import _FORMAT_SYSTEM
from paper.build_prompts_table import (
    CAPTION,
    NOTES,
    _render,
    display_rows,
    sync_manuscript,
    table_rows,
)


def test_table_one_shows_actual_full_scale_sonnet_prompt():
    rows = table_rows()
    assert rows[0][1] == _FORMAT_SYSTEM
    measurement = rows[2][1]
    assert measurement.startswith("---\n\n")
    assert rows[3][1].startswith("---\n\n")
    assert config.INSURANCE_SURVEY_SCALE in measurement
    assert sum(line[:1].isdigit() and ') "' in line
               for line in measurement.splitlines()) == len(config.CONSTRUCT_ITEMS_FULL["TP"])
    assert "Output exactly 11 lines" in measurement
    assert config.INSURANCE_SURVEY_SCALE in rows[3][1]


def test_render_is_readable_while_raw_prompt_stays_unchanged(tmp_path):
    raw = table_rows()
    rows = display_rows(raw)
    path = tmp_path / "table.docx"
    _render(rows, path, emphasize_variables=True)
    table = Document(path).tables[0]
    for i, row in enumerate(rows, 1):
        assert table.cell(i, 1).text == row[1]
    attribute = next(p for p in table.cell(2, 1).paragraphs
                     if p.text.startswith("- You are between"))
    assert attribute.runs[0].bold and attribute.runs[0].italic
    fixed_instruction = table.cell(1, 1).paragraphs[0].runs[0]
    assert not fixed_instruction.bold and fixed_instruction.italic
    assert "---" in raw[2][1] and "<number>" in raw[2][1]
    assert all(token not in table.cell(3, 1).text for token in ("---", "<", ">", "|"))
    assert "Consolas" not in {run.font.name for row in table.rows for cell in row.cells
                             for p in cell.paragraphs for run in p.runs}


def test_sync_manuscript_keeps_other_paragraphs(tmp_path):
    source = tmp_path / "source.docx"
    destination = tmp_path / "updated.docx"
    doc = Document()
    doc.add_paragraph("Before the table")
    doc.add_paragraph("Table 1. Old caption")
    table = doc.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Prompt type"
    table.cell(0, 1).text = "Example"
    doc.add_paragraph("")
    doc.add_paragraph("After the table")
    doc.save(source)
    sync_manuscript(source, destination)

    original = Document(source)
    updated = Document(destination)
    assert original.paragraphs[0].text == updated.paragraphs[0].text
    assert original.paragraphs[-1].text == updated.paragraphs[-1].text
    assert updated.paragraphs[1].text == "Table 1. " + CAPTION
    assert updated.paragraphs[2].text == "Notes: " + NOTES
    assert len(updated.tables[0].rows) == 5
