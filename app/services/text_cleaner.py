"""Step 4 — Document Text Cleaning.

Processes raw extracted text across all pages of a PDF to remove:
1. Extra spaces (collapses multiple horizontal spaces/tabs into single space).
2. Blank lines (collapses multiple consecutive newlines).
3. Unwanted characters (strips non-printable control characters, zero-width spaces,
   form feeds, and table-of-contents leader dots like '.......').
4. Repeated headers/footers: Analyzes the top 2 and bottom 2 lines across all pages,
   detecting repeated header/footer lines and page-number patterns (e.g. 'Page X of Y')
   and stripping them before chunking.
"""

import re
from collections import Counter
from typing import Any, Dict, List, Set


class TextCleaner:
    """Cleans and standardizes extracted text across document pages."""

    # Regex for TOC leader dots: 3 or more dots or dots with spaces
    DOT_LEADERS_RE = re.compile(r"(\.\s*){3,}")
    # Regex for zero-width spaces, byte order marks, and control characters (excluding newline \n and tab \t)
    CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200d\uFEFF]")
    # Regex for page numbering patterns: "Page 1 of 66", "Page 4", "- 4 -", etc.
    PAGE_NUMBER_RE = re.compile(
        r"^(page\s+\d+(\s+of\s+\d+)?|\d+\s+of\s+\d+|-\s*\d+\s*-|\d+)$",
        re.IGNORECASE,
    )

    def detect_repetitive_headers_and_footers(self, pages: List[Dict[str, Any]]) -> Set[str]:
        """Analyze top 2 and bottom 2 lines of every page to detect repetitive headers/footers."""
        total_pages = len(pages)
        if total_pages < 2:
            return set()

        header_counter: Counter = Counter()
        footer_counter: Counter = Counter()

        for page in pages:
            raw_text = page.get("raw_text", "")
            lines = [ln.strip() for ln in raw_text.splitlines() if ln.strip()]
            if not lines:
                continue

            # Top 2 lines
            top_lines = lines[:2]
            for ln in top_lines:
                normalized = self._normalize_line_for_comparison(ln)
                if len(normalized) >= 4:
                    header_counter[normalized] += 1

            # Bottom 2 lines
            bottom_lines = lines[-2:] if len(lines) >= 2 else []
            for ln in bottom_lines:
                normalized = self._normalize_line_for_comparison(ln)
                if len(normalized) >= 4:
                    footer_counter[normalized] += 1

        repetitive_lines: Set[str] = set()
        threshold = max(2, int(total_pages * 0.3))

        for line, count in header_counter.items():
            if count >= threshold:
                repetitive_lines.add(line)

        for line, count in footer_counter.items():
            if count >= threshold:
                repetitive_lines.add(line)

        return repetitive_lines

    def _normalize_line_for_comparison(self, line: str) -> str:
        """Strip variable page digits/dates for robust header/footer equality checking."""
        collapsed = re.sub(r"\s+", " ", line).strip()
        # Remove dynamic numbers like "Page 1 of 13" -> "page of"
        stripped = re.sub(r"\d+", "", collapsed).strip().lower()
        return stripped

    def clean_page_text(
        self,
        raw_text: str,
        repetitive_lines: Set[str],
    ) -> str:
        """Clean a single page's text using all cleaning rules."""
        if not raw_text:
            return ""

        # 1. Replace form feeds and unwanted control characters
        text = self.CONTROL_CHARS_RE.sub(" ", raw_text)

        # 2. Strip TOC leader dots (e.g. ........ 14)
        text = self.DOT_LEADERS_RE.sub(" ", text)

        # 3. Process line-by-line to strip headers, footers, and page-number patterns
        lines = text.splitlines()
        filtered_lines: List[str] = []

        total_lines = len(lines)
        for idx, line in enumerate(lines):
            stripped_line = line.strip()
            if not stripped_line:
                filtered_lines.append("")
                continue

            # Check if this line is in the top 2 or bottom 2 positions
            is_top = idx < 3
            is_bottom = idx >= max(0, total_lines - 3)

            # Strip standard page number lines
            if (is_top or is_bottom) and self.PAGE_NUMBER_RE.match(stripped_line):
                continue

            # Strip repetitive headers/footers
            normalized_line = self._normalize_line_for_comparison(stripped_line)
            if (is_top or is_bottom) and normalized_line in repetitive_lines:
                continue

            # Collapse horizontal spaces/tabs into a single space
            collapsed_line = re.sub(r"[^\S\r\n]+", " ", stripped_line)
            filtered_lines.append(collapsed_line)

        # 4. Collapse blank lines (multiple consecutive newlines -> max 2)
        joined_text = "\n".join(filtered_lines)
        text = re.sub(r"\n{3,}", "\n\n", joined_text)

        # 5. Final horizontal whitespace cleanup
        text = re.sub(r"[^\S\r\n]+", " ", text)

        return text.strip()

    def clean_document_pages(self, pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Clean all pages of a document and return page-indexed clean text dictionaries.

        Args:
            pages: List of page dicts [{"page_number": 1, "raw_text": "..."}]

        Returns:
            List of page dicts [{"page_number": 1, "clean_text": "..."}]
        """
        repetitive_lines = self.detect_repetitive_headers_and_footers(pages)
        cleaned_pages: List[Dict[str, Any]] = []

        for p in pages:
            page_num = p["page_number"]
            clean_text = self.clean_page_text(p.get("raw_text", ""), repetitive_lines)
            cleaned_pages.append({
                "page_number": page_num,
                "clean_text": clean_text,
            })

        return cleaned_pages


# Global cleaner instance
text_cleaner = TextCleaner()
