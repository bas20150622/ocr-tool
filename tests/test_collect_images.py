import pytest

from ocr_tool.cli import collect_images


def _touch(directory, *names):
    for name in names:
        (directory / name).touch()


def test_pages_sort_numerically_not_alphabetically(tmp_path):
    _touch(tmp_path, "page1.png", "page2.png", "page10.png", "page20.png")
    assert [p.name for p in collect_images(tmp_path)] == [
        "page1.png",
        "page2.png",
        "page10.png",
        "page20.png",
    ]


def test_mixed_prefixes_and_case(tmp_path):
    _touch(tmp_path, "B2.png", "a10.png", "a2.png")
    assert [p.name for p in collect_images(tmp_path)] == ["a2.png", "a10.png", "B2.png"]


def test_non_image_files_are_ignored(tmp_path):
    _touch(tmp_path, "scan1.png", "notes.txt", ".DS_Store")
    assert [p.name for p in collect_images(tmp_path)] == ["scan1.png"]


def test_single_file_passes_through(tmp_path):
    target = tmp_path / "one.jpg"
    target.touch()
    assert collect_images(target) == [target]


def test_directory_without_images_is_rejected(tmp_path):
    (tmp_path / "notes.txt").touch()
    with pytest.raises(Exception, match="No image files found"):
        collect_images(tmp_path)
