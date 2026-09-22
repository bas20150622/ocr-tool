# ocr-tool

Local OCR tool for document pages using VLM inference on Apple Silicon.

Converts page images (scans, phone photos) to structured markdown. Handles headings, paragraphs, tables, lists, and figures. Runs entirely on-device — no cloud APIs, no data leaves your machine.

## Requirements

- Apple Silicon Mac (M1 or later)
- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager
- 16GB+ RAM (see [Adaptive model selection](#adaptive-model-selection) for tier details)

## Install

```bash
git clone <repo-url>
cd ocr
uv venv
uv pip install -e .
```

## Usage

```bash
# Single image to stdout
uv run ocr-tool page.jpg

# Save to file
uv run ocr-tool page.jpg -o output.md

# Process a directory of images (natural sort: page2 before page10)
uv run ocr-tool ./pages/ -o book.md

# Custom separator between pages
uv run ocr-tool ./pages/ --separator "\n\n<!-- page break -->\n\n"
```

## Supported formats

PNG, JPEG, TIFF, WebP, BMP, HEIC, HEIF

## Options

| Option | Default | Description |
|---|---|---|
| `-o, --output` | stdout | Output file path |
| `-m, --model` | auto-detected | HuggingFace model ID (overrides auto-selection) |
| `--max-tokens` | 4096 | Max tokens generated per page |
| `--temperature` | 0.1 | Sampling temperature |
| `--separator` | `\n\n---\n\n` | Separator between pages in batch mode |

## Output

Each output file includes YAML frontmatter with provenance metadata:

```yaml
---
tool: ocr-tool
date: 2026-06-30
warning: VLM-generated OCR — text, formatting, and especially chart/figure data may contain errors. Verify against the source before relying on specific values.
---
```

Each source image is preceded by a comment: `<!-- source: filename.png -->`

If a page fails to process, the run continues and that page is replaced with
`<!-- OCR FAILED for filename.png: reason -->`, keeping output aligned with the source images.
The command exits `1` when any page failed.

If a page hits `--max-tokens` the text is cut off mid-page, so the page is followed by
`<!-- INCOMPLETE: filename.png hit the N-token limit (finish_reason: length) ... -->`.
Truncation is reported on stderr but does not fail the run — re-run those pages with a higher
`--max-tokens`.

Structured markdown with:

- Headings (`#`, `##`, `###`) based on visual prominence
- Bold and italic formatting
- Markdown pipe tables
- Lists
- Figure/chart placeholders: `![IMAGE: detailed description](<!-- TODO -->)`
- Math as LaTeX: `$...$` inline, `$$...$$` display

Both model tiers emit LaTeX, but the 7B uses `\[...\]` and ignores prompt instructions to do
otherwise, so delimiters are normalised to the `$$...$$` form after generation.

## Adaptive model selection

The tool auto-selects the best model for your hardware at startup:

| RAM | Model | Size | Prompt tier |
|---|---|---|---|
| 64GB+ | [Qwen2.5-VL-72B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-VL-72B-Instruct-4bit) | ~36GB | Detailed |
| 32GB+ | [Qwen2.5-VL-32B-Instruct-4bit](https://huggingface.co/mlx-community/Qwen2.5-VL-32B-Instruct-4bit) | ~18GB | Detailed |
| <32GB | [olmOCR-2-7B-6bit](https://huggingface.co/richardyoung/olmOCR-2-7B-1025-MLX-6bit) | ~6.4GB | Concise |

Larger models produce better formatting (headings, bold, italics) and more accurate chart/figure descriptions. The 7B olmOCR model is OCR-specialized but has limited instruction-following capacity. The 32B/72B Qwen2.5-VL models are general-purpose VLMs with strong instruction following.

Override with `-m <model_id>` to force a specific model.

## Performance

Tested on Apple M5 Pro 48GB (32B model):

| Metric | 7B (olmOCR) | 32B (Qwen2.5-VL) |
|---|---|---|
| Time per page | 5-8s | 15-30s |
| Peak memory | ~8GB | ~22GB |

## Development

```bash
uv sync --group dev
uv run pytest
```

## Porting to Windows/Linux

This tool uses MLX for inference, which is Apple Silicon only. To run on other platforms, replace the inference backend in `ocr_tool/pipeline.py`. Everything else (CLI, preprocessing, HTML table conversion) is cross-platform.

**What to swap:** the `load_model` and `ocr_page` functions — specifically the `mlx_vlm` calls.

**Recommended backends:**

| Backend | Install | Model format | Notes |
|---|---|---|---|
| [llama-cpp-python](https://github.com/abetlen/llama-cpp-python) | `pip install llama-cpp-python` | GGUF | Best option. Use [olmOCR-2-7B GGUF Q4_K_M](https://huggingface.co/bartowski/allenai_olmOCR-2-7B-1025-GGUF) (~4.7GB). Supports CUDA, ROCm, Vulkan, CPU. |
| [Ollama](https://ollama.com) | Separate install | Ollama format | Simplest setup. `ollama pull richardyoung/olmocr2`. Call via HTTP API from Python. |
| [vLLM](https://github.com/vllm-project/vllm) | `pip install vllm` | Safetensors | Best for NVIDIA GPUs with large VRAM. Supports the original olmOCR model directly. |

## References

- [olmOCR](https://github.com/allenai/olmocr) by Allen AI — the project that inspired this tool and the source of the olmOCR-2-7B model used in the small model tier
