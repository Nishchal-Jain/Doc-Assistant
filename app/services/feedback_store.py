"""User Feedback Persistence Store.

Stores and aggregates user ratings (like / dislike) on generated answers.
Supports updating/toggling ratings by `message_id` and persists feedback
to `data/user_feedback.json` atomically.
"""

import json
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from app.config import settings


class FeedbackStore:
    """Manages thumbs-up and thumbs-down feedback for generated RAG answers."""

    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = storage_path or (settings.DATA_DIR / "user_feedback.json")
        self._lock = Lock()
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.storage_path.exists():
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_file([])

    def _read_file(self) -> List[Dict[str, Any]]:
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_file(self, records: List[Dict[str, Any]]) -> None:
        tmp_path = self.storage_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, ensure_ascii=False)
        tmp_path.replace(self.storage_path)

    def record_feedback(
        self,
        question: str,
        answer: str,
        rating: str,
        message_id: Optional[str] = None,
        document_id: Optional[str] = None,
        comment: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Record or update a like/dislike entry (upserts by message_id when provided)."""
        rating_norm = rating.lower().strip()
        now = datetime.now(timezone.utc).isoformat()

        with self._lock:
            records = self._read_file()

            existing = None
            if message_id:
                existing = next((r for r in records if r.get("message_id") == message_id), None)

            if existing:
                existing["rating"] = rating_norm
                existing["updated_at"] = now
                if comment is not None:
                    existing["comment"] = comment
            else:
                entry = {
                    "id": f"fb_{len(records) + 1:04d}",
                    "message_id": message_id,
                    "timestamp": now,
                    "question": question,
                    "answer_preview": answer[:180] + "..." if len(answer) > 180 else answer,
                    "rating": rating_norm,
                    "document_id": document_id,
                    "session_id": session_id,
                    "comment": comment,
                }
                records.append(entry)

            self._write_file(records)

        return self.get_stats()

    def get_stats(self) -> Dict[str, Any]:
        """Calculate aggregated feedback statistics."""
        with self._lock:
            records = self._read_file()
            total = len(records)
            likes = sum(1 for r in records if r.get("rating") == "like")
            dislikes = sum(1 for r in records if r.get("rating") == "dislike")
            satisfaction = round((likes / total * 100.0), 1) if total > 0 else 100.0

            return {
                "total_feedback": total,
                "likes": likes,
                "dislikes": dislikes,
                "satisfaction_rate": satisfaction,
            }


feedback_store = FeedbackStore()
