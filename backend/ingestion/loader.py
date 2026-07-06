
"""
ingestion/loader.py
--------------------
Reads raw files and returns a list of page/section dicts.

Why have a separate loader?
  Each file type (PDF, TXT, MD) needs different parsing logic.
  Isolating it here means the rest of the pipeline doesn't care
  about file formats — it just gets a clean list of text blocks.

Output format (for every file type):
    List of dicts, each with keys:
        page    : int or None
        title   : str
        section : str
        text    : str
"""
import re
from pathlib import Path
from typing import Any, Dict, List

from pypdf import PdfReader


# ── Text cleaning ─────────────────────────────────────────────────────────────

def normalize_whitespace(text: str) -> str:
    """
    Light cleanup — removes weird unicode spaces, collapses excess whitespace.

    We do LIGHT normalization on purpose.
    Aggressive cleaning can destroy document structure
    (e.g. bullet points, table formatting) which hurts chunking quality.
    """
    text = text.replace("\u00a0", " ")          # non-breaking space → regular space
    text = re.sub(r"[ \t]+", " ", text)         # multiple spaces/tabs → one space
    text = re.sub(r"\n{3,}", "\n\n", text)      # 3+ newlines → 2 newlines
    return text.strip()


# ── Main loader class ─────────────────────────────────────────────────────────

class DocumentLoader:
    """
    Dispatch loading based on file extension.
    Supported: .pdf, .txt, .md, .rst
    """

    @staticmethod
    def load_file(path: Path) -> List[Dict[str, Any]]:
        suffix = path.suffix.lower()

        if suffix == ".pdf":
            return DocumentLoader._load_pdf(path)

        if suffix in {".txt", ".md", ".rst"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            return [{
                "page"   : None,
                "title"  : path.stem,
                "section": "",
                "text"   : normalize_whitespace(text),
            }]

        raise ValueError(f"Unsupported file type: {path.suffix!r}")

    @staticmethod
    def _load_pdf(path: Path) -> List[Dict[str, Any]]:
        """
        Load PDF page by page.

        Why page-wise?
          - Preserves page numbers → better citations
          - Prevents one giant text block that's hard to chunk cleanly
          - Each page is a natural semantic unit

        Limitation:
          pypdf works for text-based PDFs.
          Scanned/image PDFs need OCR (e.g. pytesseract) — not handled here.
        """
        reader = PdfReader(str(path))
        pages: List[Dict[str, Any]] = []

        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            text = normalize_whitespace(text)

            if not text:
                continue  # skip blank pages

            pages.append({
                "page"   : i + 1,
                "title"  : path.stem,
                "section": "",
                "text"   : text,
            })

        return pages