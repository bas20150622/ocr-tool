import re
import sys
import time
from datetime import date
from pathlib import Path

import click

from ocr_tool.pipeline import load_model, ocr_page

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".webp", ".bmp", ".heic", ".heif"}


def _natural_key(path):
    """Sort key that orders page2 before page10."""
    return [
        int(part) if part.isdigit() else part.lower()
        for part in re.split(r"(\d+)", path.name)
    ]


def collect_images(input_path):
    path = Path(input_path)

    if path.is_file():
        return [path]

    if not path.is_dir():
        raise click.BadParameter(f"Path does not exist: {path}")

    images = sorted(
        (p for p in path.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS),
        key=_natural_key,
    )

    if not images:
        raise click.BadParameter(f"No image files found in: {path}")

    return images


def _safe_comment(exc):
    """Neutralise "--" so an error string cannot terminate the HTML comment early."""
    return str(exc).replace("--", "- -")


@click.command()
@click.argument("input_path", type=click.Path(exists=True))
@click.option("-o", "--output", type=click.Path(), default=None, help="Output file (default: stdout)")
@click.option("-m", "--model", default=None, help="HuggingFace model ID (auto-selects based on RAM if omitted)")
@click.option("--max-tokens", default=4096, help="Max tokens per page")
@click.option("--temperature", default=0.1, help="Sampling temperature")
@click.option("--separator", default="\n\n---\n\n", help="Separator between pages")
def main(input_path, output, model, max_tokens, temperature, separator):
    """Local OCR for document pages using VLM on Apple Silicon."""
    images = collect_images(input_path)
    total = len(images)

    model_obj, processor, config, model_id = load_model(model_id=model)

    print(f"Processing {total} image(s)...", file=sys.stderr)

    out = open(output, "w", encoding="utf-8") if output else sys.stdout
    failures = []
    truncated = []

    try:
        out.write(
            f"---\n"
            f"tool: ocr-tool\n"
            f"date: {date.today().isoformat()}\n"
            f"warning: VLM-generated OCR — text, formatting, and especially chart/figure data may contain errors. Verify against the source before relying on specific values.\n"
            f"---\n\n"
        )
        out.flush()

        for i, image_path in enumerate(images):
            print(f"Page {i + 1}/{total}: {image_path.name} ... ", end="", file=sys.stderr, flush=True)
            start = time.time()

            try:
                markdown, finish_reason = ocr_page(
                    model_obj, processor, config, image_path, model_id, max_tokens, temperature
                )
            except Exception as exc:
                elapsed = time.time() - start
                print(f"FAILED ({elapsed:.1f}s): {exc}", file=sys.stderr)
                failures.append(image_path.name)
                markdown = f"<!-- OCR FAILED for {image_path.name}: {_safe_comment(exc)} -->"
            else:
                elapsed = time.time() - start
                if finish_reason == "length":
                    print(f"TRUNCATED ({elapsed:.1f}s)", file=sys.stderr)
                    truncated.append(image_path.name)
                    markdown += (
                        f"\n\n<!-- INCOMPLETE: {_safe_comment(image_path.name)} hit the "
                        f"{max_tokens}-token limit (finish_reason: {finish_reason}). "
                        f"The text above stops mid-page. Re-run this page with a higher "
                        f"--max-tokens. -->"
                    )
                else:
                    print(f"done ({elapsed:.1f}s)", file=sys.stderr)

            if i > 0:
                out.write(separator)
            out.write(f"<!-- source: {image_path.name} -->\n\n")
            out.write(markdown)
            out.flush()

        out.write("\n")
    finally:
        if output:
            out.close()

    if truncated:
        print(
            f"{len(truncated)} of {total} page(s) truncated at --max-tokens "
            f"{max_tokens}: {', '.join(truncated)}",
            file=sys.stderr,
        )

    if failures:
        print(
            f"{len(failures)} of {total} page(s) failed: {', '.join(failures)}",
            file=sys.stderr,
        )
        raise SystemExit(1)
