import os
import platform
import re
import subprocess
import sys
import tempfile
from html import unescape
from pathlib import Path

from PIL import Image
from pillow_heif import register_heif_opener

register_heif_opener()

from mlx_vlm import load, generate
from mlx_vlm.prompt_utils import apply_chat_template
from mlx_vlm.utils import load_config

MODEL_TIERS = [
    (64, "mlx-community/Qwen2.5-VL-72B-Instruct-4bit", "72B-4bit"),
    (32, "mlx-community/Qwen2.5-VL-32B-Instruct-4bit", "32B-4bit"),
    (0, "richardyoung/olmOCR-2-7B-1025-MLX-6bit", "7B-6bit"),
]
DEFAULT_MODEL = MODEL_TIERS[-1][1]
TARGET_LONG_EDGE = 1288
PATCH_SIZE = 28
EDGE_PADDING = 20


def get_system_ram_gb():
    try:
        if platform.system() == "Darwin":
            out = subprocess.check_output(["sysctl", "-n", "hw.memsize"]).decode().strip()
            return int(out) / (1024 ** 3)
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / (1024 ** 2)
    except (subprocess.SubprocessError, OSError):
        pass
    return 0


def select_model_id():
    ram_gb = get_system_ram_gb()
    for min_ram, model_id, label in MODEL_TIERS:
        if ram_gb >= min_ram:
            return model_id, label, ram_gb
    return DEFAULT_MODEL, MODEL_TIERS[-1][2], ram_gb

OCR_PROMPT_SMALL = (
    "Below is an image of a page from a document. "
    "Return the full content of this page in markdown format. "
    "Use # headings for titles, **bold** for bold text, *italics* for italic text. "
    "Use markdown pipe tables for tables. "
    "For any chart, graph, diagram, or figure, output "
    "`![IMAGE: detailed description of the visual](<!-- TODO -->)` "
    "with data values, labels, and legend entries in the description. "
    "Transcribe only text visible in the image — include partial sentences at edges exactly as they appear, "
    "never complete or skip them."
    " Write all mathematics as LaTeX: $...$ for inline math "
    "(including single variables in running text), $$...$$ for display equations."
    " No commentary."
)

OCR_PROMPT_LARGE = (
    "Below is an image of a page from a document. "
    "Return the full content of this page as clean markdown. "
    "Do NOT wrap the output in ```markdown``` code fences. Output raw markdown only.\n\n"
    "Formatting rules:\n"
    "- Use # for main titles, ## for section headings, ### for subsections. "
    "Apply heading levels based on visual size and prominence.\n"
    "- Use **bold** for text that appears bold within a paragraph or as a label. "
    "Do not use bold for headings — use # headings instead.\n"
    "- Use *italics* for text that appears italicized (subtitles, captions, emphasis).\n"
    "- Include ALL text visible on the page, including headers, footers, page numbers, "
    "footnotes, captions, labels, and small annotations. Nothing should be omitted.\n"
    "- If text is cut off at the edge of the image, stop exactly where the visible text ends. "
    "Never complete partial words or sentences beyond what is visible in the image. "
    "If the page starts mid-sentence, include that partial text exactly as visible.\n"
    "- Use markdown pipe tables for tabular data.\n"
    "- Write all mathematics as LaTeX: $...$ for inline math, including single "
    "variables and symbols that appear in running text. Use $$...$$ on its own "
    "lines for display equations.\n\n"
    "Figures and charts:\n"
    "- For every chart, graph, diagram, figure, or illustration, output a placeholder: "
    "`![IMAGE: detailed description](<!-- TODO -->)`\n"
    "- The description must include: type of visualization, axis labels, all data values, "
    "legend entries, percentages, and key comparisons shown.\n"
    "- Always include the placeholder even when you also extract text from the figure.\n\n"
    "Do not add any commentary, explanation, or text that is not on the page."
)


def _is_large_model(model_id):
    return model_id is not None and model_id != DEFAULT_MODEL


def load_model(model_id=None):
    if model_id is None:
        model_id, label, ram_gb = select_model_id()
        print(f"Detected {ram_gb:.0f}GB RAM — selected {label} model", file=sys.stderr)
    from huggingface_hub import try_to_load_from_cache
    cached = try_to_load_from_cache(model_id, "config.json")
    print(f"Loading model: {model_id}", file=sys.stderr)
    if not isinstance(cached, str):
        print("(First run will download the model — this may take a few minutes)", file=sys.stderr)
    model, processor = load(model_id)
    config = load_config(model_id)
    print("Model loaded.", file=sys.stderr)
    return model, processor, config, model_id


def preprocess_image(path):
    img = Image.open(path).convert("RGB")

    w, h = img.size
    padded = Image.new("RGB", (w + 2 * EDGE_PADDING, h + 2 * EDGE_PADDING), (255, 255, 255))
    padded.paste(img, (EDGE_PADDING, EDGE_PADDING))
    img = padded

    w, h = img.size
    long_edge = max(w, h)

    if long_edge > TARGET_LONG_EDGE:
        scale = TARGET_LONG_EDGE / long_edge
        new_w = round(w * scale)
        new_h = round(h * scale)
        img = img.resize((new_w, new_h), Image.LANCZOS)

    w, h = img.size
    pad_w = (PATCH_SIZE - (w % PATCH_SIZE)) % PATCH_SIZE
    pad_h = (PATCH_SIZE - (h % PATCH_SIZE)) % PATCH_SIZE

    if pad_w > 0 or pad_h > 0:
        aligned = Image.new("RGB", (w + pad_w, h + pad_h), (255, 255, 255))
        aligned.paste(img, (0, 0))
        img = aligned

    return img


def ocr_page(model, processor, config, image_path, model_id=None, max_tokens=4096, temperature=0.1):
    """Return (markdown, finish_reason). finish_reason is "length" when the
    model hit max_tokens and the page is therefore cut short."""
    prompt = OCR_PROMPT_LARGE if _is_large_model(model_id) else OCR_PROMPT_SMALL
    img = preprocess_image(image_path)

    # mlx_vlm only accepts image paths here, so the page goes via a temp file.
    # The descriptor is closed before PIL writes to the path: leaving it open
    # means two handles on one file, which fails on Windows.
    fd, tmp_path = tempfile.mkstemp(suffix=".png")
    os.close(fd)

    try:
        img.save(tmp_path)
        formatted_prompt = apply_chat_template(
            processor, config, prompt, num_images=1
        )
        output = generate(
            model,
            processor,
            formatted_prompt,
            [tmp_path],
            max_tokens=max_tokens,
            temperature=temperature,
            verbose=False,
        )
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    text = output.text
    text = re.sub(r"^```(?:markdown)?\s*\n", "", text)
    text = re.sub(r"\n```\s*$", "", text)
    text = _normalize_math_delimiters(text)

    return _html_tables_to_markdown(text), getattr(output, "finish_reason", None)


_DISPLAY_MATH_RE = re.compile(r"\\\[(.*?)\\\]", re.DOTALL)
_INLINE_MATH_RE = re.compile(r"\\\((.*?)\\\)", re.DOTALL)


def _normalize_math_delimiters(text):
    """Fold LaTeX \\[..\\] and \\(..\\) onto the $$..$$ / $..$ style.

    The 7B model emits the bracket form and ignores prompt instructions to do
    otherwise, so the two tiers are reconciled here instead of in the prompt.
    """
    text = _DISPLAY_MATH_RE.sub(lambda m: f"$${m.group(1)}$$", text)
    return _INLINE_MATH_RE.sub(lambda m: f"${m.group(1)}$", text)


_BR_RE = re.compile(r"<br\s*/?>", re.IGNORECASE)
_TAG_RE = re.compile(r"<[^>]+>")


def _clean_cell(cell):
    cell = _BR_RE.sub(" ", cell)
    cell = _TAG_RE.sub("", cell)
    cell = unescape(cell)
    cell = " ".join(cell.split())
    return cell.replace("|", r"\|")


def _html_tables_to_markdown(text):
    def _convert_table(match):
        html = match.group(0)
        rows = []
        for tr in re.finditer(r"<tr[^>]*>(.*?)</tr>", html, re.DOTALL):
            cells = re.findall(r"<(?:td|th)[^>]*>(.*?)</(?:td|th)>", tr.group(1), re.DOTALL)
            rows.append([_clean_cell(c) for c in cells])
        if not rows:
            return html
        widths = [
            max(len(rows[r][c]) if c < len(rows[r]) else 0 for r in range(len(rows)))
            for c in range(max(len(r) for r in rows))
        ]
        lines = []
        for i, row in enumerate(rows):
            padded = [
                (row[c] if c < len(row) else "").ljust(widths[c])
                for c in range(len(widths))
            ]
            lines.append("| " + " | ".join(padded) + " |")
            if i == 0:
                lines.append("| " + " | ".join("-" * w for w in widths) + " |")
        return "\n".join(lines)

    return re.sub(r"<table[^>]*>.*?</table>", _convert_table, text, flags=re.DOTALL)
