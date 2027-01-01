"""Downloader script for real Travel Policy PDFs.

Downloads the 3 real, publicly accessible Travel Policy PDFs specified in the mandate:
1. trinity_travel_policy.pdf
2. us_ed_travel_handbook.pdf
3. chapel_hill_travel_policy.pdf

Handles existing local copies in `Docs/`, direct HTTP requests with standard browser
headers, retry logic, timeout handling, and fallback mirrors.
"""

import os
import shutil
import time
import sys
from pathlib import Path
from typing import Dict, List, Optional
import httpx

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings

# PDF definitions mapped to their primary URLs and known local fallbacks
PDF_DEFINITIONS: List[Dict[str, str]] = [
    {
        "filename": "trinity_travel_policy.pdf",
        "primary_url": "https://policies.trinity.edu/737d8ede-754d-42e6-9dc3-c0b5560c55fe.pdf",
        "fallback_url": "https://policies.trinity.edu/737d8ede-754d-42e6-9dc3-c0b5560c55fe.pdf",
        "docs_source": "Doc2.pdf",
        "description": "Trinity University Travel Policy (Airfare booking, travel advances, 20% gratuity limit)",
    },
    {
        "filename": "us_ed_travel_handbook.pdf",
        "primary_url": "https://www.ed.gov/media/document/acshbocfo5pdf-56406.pdf",
        "fallback_url": "https://web.archive.org/web/20250308205156if_/https://www.ed.gov/media/document/acshbocfo5pdf-56406.pdf",
        "docs_source": "Doc1.pdf",
        "description": "US Dept of Education Travel Handbook (Handbook OCFO-05, 35-mile radius, E2 system)",
    },
    {
        "filename": "chapel_hill_travel_policy.pdf",
        "primary_url": "https://www.chapelhillnc.gov/files/assets/town/v/1/hr/documents/website-bmd-01-travel-policy-and-procedures-9-9-new-template-2.pdf",
        "fallback_url": "https://www.chapelhillnc.gov/files/assets/town/v/1/hr/documents/website-bmd-01-travel-policy-and-procedures-9-9-new-template-2.pdf",
        "docs_source": "Doc3.pdf",
        "description": "Town of Chapel Hill Travel Policy and Procedures (Director of Business Management)",
    },
]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/pdf,text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}


def is_valid_pdf(file_path: Path) -> bool:
    """Check if the target path exists and begins with PDF magic bytes."""
    if not file_path.exists() or file_path.stat().st_size < 1000:
        return False
    try:
        with open(file_path, "rb") as f:
            header = f.read(5)
            return header.startswith(b"%PDF-")
    except Exception:
        return False


def copy_from_docs_if_available(docs_filename: str, dest_path: Path) -> bool:
    """Check project's Docs/ directory and copy if present."""
    base_dir = settings.BASE_DIR
    candidates = [
        base_dir / "Docs" / docs_filename,
        base_dir / "docs" / docs_filename,
    ]
    for candidate in candidates:
        if candidate.exists() and is_valid_pdf(candidate):
            shutil.copy2(candidate, dest_path)
            print(f"[CACHE] Copied {candidate.name} -> {dest_path.name} ({dest_path.stat().st_size:,} bytes)")
            return True
    return False


def download_single_pdf(def_item: Dict[str, str], target_dir: Path) -> Path:
    """Download or copy a single PDF using retries and fallbacks."""
    filename = def_item["filename"]
    dest_path = target_dir / filename

    if is_valid_pdf(dest_path):
        print(f"[EXISTS] {filename} is already present ({dest_path.stat().st_size:,} bytes). Skipping.")
        return dest_path

    # Check Docs folder first
    if copy_from_docs_if_available(def_item["docs_source"], dest_path):
        return dest_path

    urls_to_try = [def_item["primary_url"]]
    if def_item.get("fallback_url") and def_item["fallback_url"] != def_item["primary_url"]:
        urls_to_try.append(def_item["fallback_url"])

    with httpx.Client(timeout=45.0, follow_redirects=True, headers=HEADERS) as client:
        for url in urls_to_try:
            print(f"[DOWNLOADING] {filename} from {url}...")
            for attempt in range(1, 4):
                try:
                    resp = client.get(url)
                    if resp.status_code == 200 and resp.content.startswith(b"%PDF-"):
                        with open(dest_path, "wb") as f:
                            f.write(resp.content)
                        print(f"[SUCCESS] Downloaded {filename} ({len(resp.content):,} bytes).")
                        return dest_path
                    else:
                        print(f"  Attempt {attempt}: HTTP {resp.status_code}, content-type={resp.headers.get('content-type')}")
                except Exception as err:
                    print(f"  Attempt {attempt} failed: {err}")
                time.sleep(1.0)

    if not is_valid_pdf(dest_path):
        raise RuntimeError(f"Failed to acquire valid PDF for {filename} from all sources.")

    return dest_path


def download_all_sample_pdfs() -> List[Path]:
    """Download all 3 travel policy PDFs into data/sample_pdfs/."""
    target_dir = settings.SAMPLE_PDFS_DIR
    target_dir.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print("Downloading 3 Real Travel Policy PDFs to:", target_dir)
    print("==================================================================")

    downloaded: List[Path] = []
    for item in PDF_DEFINITIONS:
        path = download_single_pdf(item, target_dir)
        downloaded.append(path)

    print("==================================================================")
    print(f"Successfully verified all {len(downloaded)} PDFs in {target_dir}")
    print("==================================================================")
    return downloaded


if __name__ == "__main__":
    download_all_sample_pdfs()
