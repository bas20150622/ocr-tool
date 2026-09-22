from ocr_tool.pipeline import (
    DEFAULT_MODEL,
    MODEL_TIERS,
    OCR_PROMPT_LARGE,
    OCR_PROMPT_SMALL,
    _is_large_model,
)


def test_unspecified_model_uses_the_small_prompt():
    """None means the caller did not say, and the default model is the small tier."""
    assert _is_large_model(None) is False


def test_default_model_uses_the_small_prompt():
    assert _is_large_model(DEFAULT_MODEL) is False


def test_large_tier_models_use_the_large_prompt():
    large = [model_id for _, model_id, _ in MODEL_TIERS if model_id != DEFAULT_MODEL]
    assert large, "expected at least one non-default tier"
    assert all(_is_large_model(m) for m in large)


def test_prompts_are_distinct():
    assert OCR_PROMPT_SMALL != OCR_PROMPT_LARGE
