"""Step 3 — Page-Level PDF Text Extraction.

Uses PyMuPDF (fitz) to read uploaded PDF files page by page, strictly maintaining
1-indexed page numbers paired with raw extracted text.
"""

from pathlib import Path
from typing import Any, Dict, List, Union
import pymupdf


class PDFExtractor:
    """Extracts raw text page by page from PDF documents."""

    @staticmethod
    def extract_pages(pdf_path: Union[str, Path]) -> List[Dict[str, Any]]:
        """Read a PDF document page by page and return page-indexed dictionaries.

        Args:
            pdf_path: File path to the PDF document.

        Returns:
            List of dictionaries:
            [
                {"page_number": 1, "raw_text": "..."},
                {"page_number": 2, "raw_text": "..."}
            ]
        """
        path_obj = Path(pdf_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"PDF file not found at: {path_obj}")

        pages_data: List[Dict[str, Any]] = []

        # Open PDF via PyMuPDF
        doc = pymupdf.open(str(path_obj))
        try:
            total_pages = len(doc)
            for page_idx in range(total_pages):
                page = doc.load_page(page_idx)
                # 1-indexed page number
                page_number = page_idx + 1
                raw_text = page.get_text("text") or ""
                pages_data.append({
                    "page_number": page_number,
                    "raw_text": raw_text,
                })
        finally:
            doc.close()

        return pages_data


# Global extractor helper
pdf_extractor = PDFExtractor()
