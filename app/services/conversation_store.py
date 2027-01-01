"""Persistent Conversation History Store.

Manages multi-turn conversation sessions across browser refreshes and server restarts,
storing each session's turns, sources, evaluation metrics, follow-up questions, and
user feedback ratings in `data/conversations.json` atomically.
"""

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from app.config import settings
from app.schemas import (
    ConversationDetailResponse,
    ConversationSummary,
    ConversationTurn,
    EvaluationMetrics,
    SourceCitation,
)


class ConversationStore:
    """Thread-safe persistent store for multi-turn Q&A conversation sessions."""

    def __init__(self, storage_path: Optional[Path] = None):
        self.storage_path = storage_path or (settings.DATA_DIR / "conversations.json")
        self._lock = Lock()
        self._ensure_file()

    def _ensure_file(self) -> None:
        if not self.storage_path.exists():
            self.storage_path.parent.mkdir(parents=True, exist_ok=True)
            self._write_file({})

    def _read_file(self) -> Dict[str, Dict[str, Any]]:
        try:
            with open(self.storage_path, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def _write_file(self, data: Dict[str, Dict[str, Any]]) -> None:
        tmp_path = self.storage_path.with_suffix(".tmp")
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        tmp_path.replace(self.storage_path)

    def _make_title(self, question: str) -> str:
        clean = " ".join(question.strip().split())
        if len(clean) <= 56:
            return clean
        return clean[:53].rstrip() + "..."

    def append_turn(
        self,
        session_id: Optional[str],
        question: str,
        answer: str,
        sources: List[SourceCitation],
        evaluation: Optional[EvaluationMetrics],
        follow_up_questions: List[str],
        document_id: Optional[str] = None,
        standalone_question: Optional[str] = None,
        elapsed_ms: Optional[int] = None,
        message_id: Optional[str] = None,
        response_type: str = "answer",
        improved: bool = False,
    ) -> Dict[str, str]:
        """Create or update a conversation session with a completed Q&A turn."""
        now = datetime.now(timezone.utc).isoformat()
        sid = session_id or f"conv_{uuid.uuid4().hex[:12]}"
        mid = message_id or f"msg_{uuid.uuid4().hex[:10]}"

        turn_dict = {
            "message_id": mid,
            "timestamp": now,
            "question": question,
            "standalone_question": standalone_question,
            "answer": answer,
            "sources": [s.model_dump() for s in sources],
            "evaluation": evaluation.model_dump() if evaluation else None,
            "follow_up_questions": list(follow_up_questions or []),
            "document_id": document_id,
            "feedback": None,
            "feedback_comment": None,
            "elapsed_ms": elapsed_ms,
            "response_type": response_type,
            "improved": improved,
        }

        with self._lock:
            sessions = self._read_file()
            if sid not in sessions:
                sessions[sid] = {
                    "session_id": sid,
                    "title": self._make_title(question),
                    "created_at": now,
                    "updated_at": now,
                    "document_id": document_id,
                    "turns": [],
                }
            session = sessions[sid]
            session["updated_at"] = now
            if document_id is not None:
                session["document_id"] = document_id
            session["turns"].append(turn_dict)
            self._write_file(sessions)

        return {"session_id": sid, "message_id": mid}

    def list_sessions(self) -> List[ConversationSummary]:
        """List all saved conversations ordered newest first."""
        with self._lock:
            sessions = self._read_file()
            summaries: List[ConversationSummary] = []
            for sid, s in sessions.items():
                turns = s.get("turns", [])
                last_q = turns[-1]["question"] if turns else None
                summaries.append(
                    ConversationSummary(
                        session_id=sid,
                        title=s.get("title", "Untitled Conversation"),
                        created_at=s.get("created_at", ""),
                        updated_at=s.get("updated_at", ""),
                        turn_count=len(turns),
                        document_id=s.get("document_id"),
                        last_question=last_q,
                    )
                )
            summaries.sort(key=lambda x: x.updated_at, reverse=True)
            return summaries

    def get_session(self, session_id: str) -> Optional[ConversationDetailResponse]:
        """Fetch full turn history for a given session_id."""
        with self._lock:
            sessions = self._read_file()
            s = sessions.get(session_id)
            if not s:
                return None

            turns: List[ConversationTurn] = []
            for t in s.get("turns", []):
                sources = [SourceCitation(**src) for src in t.get("sources", [])]
                ev = EvaluationMetrics(**t["evaluation"]) if t.get("evaluation") else None
                turns.append(
                    ConversationTurn(
                        message_id=t["message_id"],
                        timestamp=t.get("timestamp", ""),
                        question=t["question"],
                        standalone_question=t.get("standalone_question"),
                        answer=t["answer"],
                        sources=sources,
                        evaluation=ev,
                        follow_up_questions=t.get("follow_up_questions", []),
                        document_id=t.get("document_id"),
                        feedback=t.get("feedback"),
                        feedback_comment=t.get("feedback_comment"),
                        elapsed_ms=t.get("elapsed_ms"),
                        response_type=t.get("response_type", "answer"),
                        improved=bool(t.get("improved", False)),
                    )
                )

            return ConversationDetailResponse(
                session_id=session_id,
                title=s.get("title", "Conversation"),
                created_at=s.get("created_at", ""),
                updated_at=s.get("updated_at", ""),
                document_id=s.get("document_id"),
                turns=turns,
            )

    def get_history_messages(self, session_id: Optional[str], limit_turns: int = 6) -> List[Dict[str, str]]:
        """Return recent user/assistant message pairs for LangGraph history hydration."""
        if not session_id:
            return []
        with self._lock:
            sessions = self._read_file()
            s = sessions.get(session_id)
            if not s:
                return []
            msgs: List[Dict[str, str]] = []
            for t in s.get("turns", [])[-limit_turns:]:
                msgs.append({"role": "user", "content": t.get("question", "")})
                msgs.append({"role": "assistant", "content": t.get("answer", "")})
            return msgs

    def update_turn_feedback(
        self,
        session_id: Optional[str],
        message_id: Optional[str],
        rating: str,
        comment: Optional[str] = None,
    ) -> bool:
        """Persist user like/dislike directly onto the matching conversation turn."""
        if not session_id or not message_id:
            return False
        with self._lock:
            sessions = self._read_file()
            s = sessions.get(session_id)
            if not s:
                return False
            updated = False
            for t in s.get("turns", []):
                if t.get("message_id") == message_id:
                    t["feedback"] = rating.lower()
                    if comment is not None:
                        t["feedback_comment"] = comment
                    updated = True
                    break
            if updated:
                self._write_file(sessions)
            return updated

    def update_turn_answer(
        self,
        session_id: Optional[str],
        message_id: Optional[str],
        answer: str,
        sources: List[SourceCitation],
        evaluation: Optional[EvaluationMetrics],
        follow_up_questions: List[str],
        standalone_question: Optional[str] = None,
        response_type: str = "answer",
        elapsed_ms: Optional[int] = None,
    ) -> bool:
        """Replace an existing turn's answer with an improved regeneration in-place."""
        if not session_id or not message_id:
            return False
        now = datetime.now(timezone.utc).isoformat()
        with self._lock:
            sessions = self._read_file()
            s = sessions.get(session_id)
            if not s:
                return False
            updated = False
            for t in s.get("turns", []):
                if t.get("message_id") == message_id:
                    t["answer"] = answer
                    t["sources"] = [src.model_dump() for src in sources]
                    t["evaluation"] = evaluation.model_dump() if evaluation else None
                    t["follow_up_questions"] = list(follow_up_questions or [])
                    if standalone_question is not None:
                        t["standalone_question"] = standalone_question
                    t["response_type"] = response_type
                    t["improved"] = True
                    if elapsed_ms is not None:
                        t["elapsed_ms"] = elapsed_ms
                    updated = True
                    break
            if updated:
                s["updated_at"] = now
                self._write_file(sessions)
            return updated

    def delete_session(self, session_id: str) -> bool:
        """Delete a saved conversation session."""
        with self._lock:
            sessions = self._read_file()
            if session_id not in sessions:
                return False
            del sessions[session_id]
            self._write_file(sessions)
            return True


conversation_store = ConversationStore()
