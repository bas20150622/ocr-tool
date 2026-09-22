from ocr_tool.pipeline import _normalize_math_delimiters

BS = chr(92)


def test_display_brackets_become_double_dollars():
    """The 7B emits \\[..\\]; the 32B emits $$..$$. Reconcile on the latter."""
    src = "before " + BS + "[\na_n = a_1" + BS + "cdot k\n" + BS + "] after"
    out = _normalize_math_delimiters(src)
    assert out == "before $$\na_n = a_1" + BS + "cdot k\n$$ after"


def test_inline_parens_become_single_dollars():
    src = "Hvis " + BS + "(k " + BS + "neq 1" + BS + ") er"
    assert _normalize_math_delimiters(src) == "Hvis $k " + BS + "neq 1$ er"


def test_inner_latex_commands_are_preserved():
    src = BS + "[" + BS + "frac{k^n - 1}{k - 1}" + BS + "]"
    out = _normalize_math_delimiters(src)
    assert BS + "frac{k^n - 1}{k - 1}" in out
    assert out.startswith("$$") and out.endswith("$$")


def test_existing_dollar_math_is_left_alone():
    src = "$$a_n = k$$ and $x$"
    assert _normalize_math_delimiters(src) == src


def test_markdown_links_are_not_touched():
    src = "see [the docs](https://example.com) and ![img](x.png)"
    assert _normalize_math_delimiters(src) == src


def test_multiple_blocks_on_one_page():
    src = BS + "[a" + BS + "] text " + BS + "[b" + BS + "]"
    assert _normalize_math_delimiters(src) == "$$a$$ text $$b$$"
