"""Step 2 — Document Registry & Sequential ID Management.

Manages saving uploaded PDF files to `data/uploads/`, assigning sequential
Document IDs (`DOC001`, `DOC002`, `DOC003`, ...), and persisting metadata
in `data/documents_registry.json`.
"""

import json
import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from fastapi import UploadFile

from app.config import settings


class DocumentRegistry:
    """Registry for tracking uploaded documents and assigning sequential IDs."""

    def __init__(self, registry_path: Optional[Path] = None, uploads_dir: Optional[Path] = None):
        self.registry_path = registry_path or settings.REGISTRY_PATH
        self.uploads_dir = uploads_dir or settings.UPLOADS_DIR
        self._lock = threading.Lock()
        self._ensure_storage()

    def _ensure_storage(self) -> None:
        """Ensure uploads directory and registry JSON file exist."""
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.registry_path.exists():
            with open(self.registry_path, "w", encoding="utf-8") as f:
                json.dump([], f, indent=2)

    def _load_registry_unlocked(self) -> List[Dict[str, Any]]:
        """Load document records from JSON without acquiring the lock."""
        try:
            with open(self.registry_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []

    def _save_registry_unlocked(self, records: List[Dict[str, Any]]) -> None:
        """Write document records to JSON without acquiring the lock."""
        temp_path = self.registry_path.with_suffix(".tmp")
        with open(temp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2)
        temp_path.replace(self.registry_path)

    def get_next_document_id(self) -> str:
        """Generate the next sequential Document ID (e.g. DOC001, DOC002)."""
        with self._lock:
            records = self._load_registry_unlocked()
            max_id = 0
            for r in records:
                doc_id = r.get("document_id", "")
                if doc_id.startswith("DOC") and doc_id[3:].isdigit():
                    num = int(doc_id[3:])
                    if num > max_id:
                        max_id = num
            next_num = max_id + 1
            return f"DOC{next_num:03d}"

    def register_document(
        self,
        document_id: str,
        filename: str,
        page_count: int,
        chunk_count: int,
        storage_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Persist document metadata into the registry JSON file."""
        now_iso = datetime.now(timezone.utc).isoformat()
        record = {
            "document_id": document_id,
            "filename": filename,
            "upload_timestamp": now_iso,
            "page_count": page_count,
            "chunk_count": chunk_count,
            "storage_path": storage_path or str(self.uploads_dir / f"{document_id}_{filename}"),
        }

        with self._lock:
            records = self._load_registry_unlocked()
            # If document_id already exists, update it; otherwise append
            updated = False
            for idx, item in enumerate(records):
                if item.get("document_id") == document_id:
                    records[idx] = record
                    updated = True
                    break
            if not updated:
                records.append(record)
            self._save_registry_unlocked(records)

        return record

    def list_documents(self) -> List[Dict[str, Any]]:
        """Return all registered documents in the system."""
        with self._lock:
            return self._load_registry_unlocked()

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve metadata for a specific document by ID."""
        with self._lock:
            records = self._load_registry_unlocked()
            for r in records:
                if r.get("document_id") == document_id:
                    return r
            return None

    def save_uploaded_file(self, upload_file: UploadFile, document_id: str) -> Path:
        """Save a FastAPI UploadFile to the uploads directory with a prefixed name."""
        clean_filename = Path(upload_file.filename).name if upload_file.filename else "document.pdf"
        target_path = self.uploads_dir / f"{document_id}_{clean_filename}"

        with open(target_path, "wb") as buffer:
            shutil.copyfileobj(upload_file.file, buffer)

        return target_path

    def save_local_file(self, source_path: Path, document_id: str) -> Path:
        """Copy a local PDF file (e.g., during CLI seeding) into the uploads directory."""
        clean_filename = Path(source_path).name
        target_path = self.uploads_dir / f"{document_id}_{clean_filename}"
        shutil.copy2(source_path, target_path)
        return target_path

    def delete_document(self, document_id: str) -> bool:
        """Remove document record from registry JSON and delete saved file from disk."""
        target_record = None
        with self._lock:
            records = self._load_registry_unlocked()
            remaining = []
            for r in records:
                if r.get("document_id") == document_id:
                    target_record = r
                else:
                    remaining.append(r)
            if not target_record:
                return False
            self._save_registry_unlocked(remaining)

        # Remove physical file from uploads directory if present
        if target_record:
            storage_path = Path(target_record.get("storage_path", ""))
            if storage_path.exists():
                try:
                    storage_path.unlink()
                except Exception:
                    pass

        return True


# Global registry singleton
document_registry = DocumentRegistry()
