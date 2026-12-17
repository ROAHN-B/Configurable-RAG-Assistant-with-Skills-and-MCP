from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from docling_core.types.doc import SectionHeaderItem, TableItem, TextItem, TitleItem
from docling.document_converter import DocumentConverter, PdfFormatOption
from docling.datamodel.base_models import InputFormat
from docling.datamodel.pipeline_options import PdfPipelineOptions, RapidOcrOptions

DOCLING_SUFFIXES = {".pdf", ".docx", ".md", ".markdown", ".html", ".htm"}
SUPPORTED_SUFFIXES = DOCLING_SUFFIXES | {".txt"}


@dataclass(frozen=True)
class Block:
    text: str
    page: int | None        # None for formats without pages (md, html, txt)
    heading: str | None     # breadcrumb such as "Leave Policy > Sick Leave"
    kind: str               # "text" or "table"; tables must never be split mid-row later


@lru_cache
def _converter() -> DocumentConverter:
    # Building the converter is slow (it prepares the layout models), so do it once.
    options = PdfPipelineOptions()
    options.do_formula_enrichment = True  # recover equations as LaTeX instead of dropping them
    # ONNX backend: the default PyTorch OCR weights fail to load on torch >= 2.6 (weights_only=True).
    options.ocr_options = RapidOcrOptions(backend="onnxruntime")
    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=options)}
    )


def parse_document(path: str | Path) -> list[Block]:
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        raise ValueError(
            f"Unsupported file type '{suffix}' for {path.name}. "
            f"Supported: {', '.join(sorted(SUPPORTED_SUFFIXES))}"
        )
    if not path.is_file():
        raise FileNotFoundError(path)
    if suffix == ".txt":
        return _parse_txt(path)
    return _parse_with_docling(path)


def _parse_txt(path: Path) -> list[Block]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    paragraphs = [p.strip() for p in raw.split("\n\n")]
    return [Block(p, None, None, "text") for p in paragraphs if p]


def _parse_with_docling(path: Path) -> list[Block]:
    doc = _converter().convert(path).document
    blocks: list[Block] = []
    headings: list[tuple[int, str]] = []  # (level, text), shallowest first

    for item, _ in doc.iterate_items():
        page = item.prov[0].page_no if getattr(item, "prov", None) else None

        if isinstance(item, TitleItem):
            headings = [(0, item.text.strip())]
        elif isinstance(item, SectionHeaderItem):
            level = item.level
            while headings and headings[-1][0] >= level:
                headings.pop()
            headings.append((level, item.text.strip()))
        elif isinstance(item, TableItem):
            # Markdown keeps rows and the header together, which an LLM reads well.
            text = item.export_to_markdown(doc=doc).strip()
            if text:
                blocks.append(Block(text, page, _crumb(headings), "table"))
        elif isinstance(item, TextItem):
            text = item.text.strip()
            if text:
                blocks.append(Block(text, page, _crumb(headings), "text"))
        # Pictures and other items are skipped: no text to retrieve (vision is a stretch goal).

    return blocks


def _crumb(headings: list[tuple[int, str]]) -> str | None:
    return " > ".join(text for _, text in headings) or None