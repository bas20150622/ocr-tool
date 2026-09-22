import pytest
from click.testing import CliRunner

from ocr_tool import cli


@pytest.fixture
def pages(tmp_path):
    for name in ("page1.png", "page2.png", "page3.png"):
        (tmp_path / name).touch()
    return tmp_path


@pytest.fixture(autouse=True)
def stub_model(monkeypatch):
    """Keep the tests off the real VLM — no model download, no inference."""
    monkeypatch.setattr(
        cli, "load_model", lambda model_id=None: ("model", "processor", "config", "stub-id")
    )


def _run(pages, tmp_path, ocr_page):
    monkeypatch = pytest.MonkeyPatch()
    monkeypatch.setattr(cli, "ocr_page", ocr_page)
    out_file = tmp_path / "out.md"
    try:
        result = CliRunner().invoke(cli.main, [str(pages), "-o", str(out_file)])
    finally:
        monkeypatch.undo()
    return result, out_file.read_text(encoding="utf-8")


def test_one_bad_page_does_not_lose_the_others(pages, tmp_path):
    def ocr_page(model, processor, config, image_path, *args):
        if image_path.name == "page2.png":
            raise RuntimeError("boom")
        return f"text of {image_path.name}", "stop"

    result, text = _run(pages, tmp_path, ocr_page)

    assert "text of page1.png" in text
    assert "text of page3.png" in text
    assert "OCR FAILED for page2.png" in text
    # the failed page still occupies its slot, so pages stay aligned with sources
    assert text.index("page1.png") < text.index("OCR FAILED") < text.index("text of page3.png")
    assert result.exit_code == 1


def test_all_pages_succeed_exits_zero(pages, tmp_path):
    result, text = _run(pages, tmp_path, lambda *a: ("ok", "stop"))
    assert result.exit_code == 0
    assert text.count("ok") == 3


def test_error_text_cannot_terminate_the_html_comment(pages, tmp_path):
    def ocr_page(model, processor, config, image_path, *args):
        raise RuntimeError("bad --> injected")

    _, text = _run(pages, tmp_path, ocr_page)

    # the only "-->" on each marker line is the one we wrote
    for line in text.splitlines():
        if "OCR FAILED" in line:
            assert line.count("-->") == 1


def test_keyboard_interrupt_is_not_swallowed_as_a_page_failure(pages, tmp_path):
    """Ctrl-C must abort the whole run, not get logged as one bad page."""

    def ocr_page(*args):
        raise KeyboardInterrupt

    result, text = _run(pages, tmp_path, ocr_page)

    assert result.exit_code != 0
    assert "OCR FAILED" not in text
    # aborted during the first page, so no page content was ever written
    assert "<!-- source:" not in text


def test_truncated_page_is_marked_and_named_in_the_output(pages, tmp_path):
    """A page cut off at max_tokens must say so, next to the image it came from."""

    def ocr_page(model, processor, config, image_path, *args):
        if image_path.name == "page2.png":
            return "text that stops mid-sen", "length"
        return f"text of {image_path.name}", "stop"

    result, text = _run(pages, tmp_path, ocr_page)

    assert "<!-- INCOMPLETE: page2.png hit the 4096-token limit" in text
    assert "finish_reason: length" in text
    # the marker sits inside page2's own section, after its source comment
    section = text.split("<!-- source: page2.png -->")[1]
    assert "INCOMPLETE" in section.split("<!-- source:")[0]
    # truncation is reported but is not a hard failure
    assert "OCR FAILED" not in text
    assert result.exit_code == 0


def test_clean_pages_carry_no_incomplete_marker(pages, tmp_path):
    _, text = _run(pages, tmp_path, lambda *a: ("ok", "stop"))
    assert "INCOMPLETE" not in text


def test_missing_finish_reason_is_treated_as_clean(pages, tmp_path):
    """Older mlx_vlm builds may not populate finish_reason at all."""
    _, text = _run(pages, tmp_path, lambda *a: ("ok", None))
    assert "INCOMPLETE" not in text
