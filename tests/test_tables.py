import re

from ocr_tool.pipeline import _html_tables_to_markdown


def _rows(markdown):
    return [line for line in markdown.splitlines() if line.startswith("|")]


def _columns(row):
    """Split on real column boundaries, ignoring escaped pipes inside cell text."""
    return [c for c in re.split(r"(?<!\\)\|", row)[1:-1]]


def test_pipe_in_cell_is_escaped():
    """A literal | in cell text must not be read as a column boundary."""
    out = _html_tables_to_markdown(
        "<table><tr><th>A</th><th>B|C</th></tr><tr><td>1</td><td>2</td></tr></table>"
    )
    header, divider, body = _rows(out)
    assert r"B\|C" in header
    # every row agrees on the column count
    assert len(_columns(header)) == len(_columns(divider)) == len(_columns(body)) == 2


def test_br_and_newlines_collapse_to_spaces():
    """Multi-line cell content would otherwise break the row onto two lines."""
    out = _html_tables_to_markdown("<table><tr><td>1<br>2</td><td>x\ny</td></tr></table>")
    assert "<br>" not in out
    assert len(_rows(out)) == 2  # one data row plus the divider
    assert "1 2" in out
    assert "x y" in out


def test_inline_tags_stripped_and_entities_decoded():
    out = _html_tables_to_markdown(
        "<table><tr><td><b>bold</b></td><td>a &amp; b</td></tr></table>"
    )
    assert "<b>" not in out
    assert "bold" in out
    assert "a & b" in out


def test_ragged_rows_are_padded():
    out = _html_tables_to_markdown(
        "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td></tr></table>"
    )
    rows = _rows(out)
    assert all(len(_columns(r)) == 2 for r in rows)


def test_table_without_rows_is_left_alone():
    src = "<table></table>"
    assert _html_tables_to_markdown(src) == src


def test_surrounding_markdown_is_untouched():
    out = _html_tables_to_markdown("# Title\n\n<table><tr><td>x</td></tr></table>\n\ntail")
    assert out.startswith("# Title")
    assert out.endswith("tail")
