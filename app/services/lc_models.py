"""LangChain BaseChatModel Implementation for Grounded Document Q&A.

Provides `GroundedPolicyChatModel(BaseChatModel)` so that LangChain LCEL chains
(`ChatPromptTemplate | chat_model | StrOutputParser()`) work seamlessly across:
1. OpenAI-compatible Cloud APIs (Groq, xAI Grok, OpenAI)
2. Local Ollama chat/generate endpoints
3. Grounded deterministic fallback when LLMs are offline or unconfigured
"""

from typing import Any, Dict, List, Optional
import httpx
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from app.config import settings


def _messages_to_openai_dicts(messages: List[BaseMessage]) -> List[Dict[str, str]]:
    """Convert LangChain BaseMessage objects to OpenAI/Ollama chat message dictionaries."""
    role_map = []
    for msg in messages:
        if isinstance(msg, SystemMessage):
            role = "system"
        elif isinstance(msg, AIMessage):
            role = "assistant"
        else:
            role = "user"
        content = msg.content if isinstance(msg.content, str) else str(msg.content)
        role_map.append({"role": role, "content": content})
    return role_map


class GroundedPolicyChatModel(BaseChatModel):
    """Custom LangChain BaseChatModel supporting Cloud APIs, Ollama, and deterministic fallback."""

    model_name: str = Field(default_factory=lambda: settings.LLM_MODEL)
    temperature: float = Field(default_factory=lambda: settings.LLM_TEMPERATURE)
    max_tokens: int = Field(default=700)
    fallback_question: Optional[str] = Field(default=None)
    fallback_chunks: List[Dict[str, Any]] = Field(default_factory=list)
    fallback_max_sentences: int = Field(default=2)
    fallback_critique: Optional[str] = Field(default=None)
    allow_fallback: bool = Field(default=True)

    @property
    def _llm_type(self) -> str:
        return "grounded-policy-chat"

    def _call_cloud_api(self, chat_messages: List[Dict[str, str]]) -> Optional[str]:
        """Dispatch structured chat messages to Groq, xAI Grok, or OpenAI."""
        if not settings.OPENAI_API_KEY:
            return None

        base_url = (settings.OPENAI_API_BASE or "https://api.openai.com/v1").rstrip("/")
        url = f"{base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
            "Content-Type": "application/json",
        }

        model = self.model_name
        if model == "llama3":
            if "groq.com" in base_url:
                model = "qwen/qwen3.8-27b"
            elif "x.ai" in base_url:
                model = "grok-2-latest"
            else:
                model = "gpt-4o-mini"

        payload = {
            "model": model,
            "messages": chat_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }

        try:
            with httpx.Client(timeout=30.0) as client:
                resp = client.post(url, headers=headers, json=payload)
                if resp.status_code == 200:
                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    return content.strip() if content else None
        except Exception:
            pass

        return None

    def _call_ollama_api(self, chat_messages: List[Dict[str, str]]) -> Optional[str]:
        """Dispatch structured chat messages to local Ollama /api/chat endpoint."""
        base_url = settings.OLLAMA_BASE_URL.rstrip("/")
        chat_url = f"{base_url}/api/chat"
        payload = {
            "model": self.model_name,
            "messages": chat_messages,
            "stream": False,
            "options": {"temperature": self.temperature},
        }
        try:
            with httpx.Client(timeout=40.0) as client:
                resp = client.post(chat_url, json=payload)
                if resp.status_code == 200:
                    msg = resp.json().get("message", {}).get("content", "")
                    if msg and msg.strip():
                        return msg.strip()
        except Exception:
            pass

        # Fallback to legacy /api/generate if /api/chat unsupported
        flat_prompt = "\n\n".join(f"{m['role'].title()}: {m['content']}" for m in chat_messages)
        try:
            with httpx.Client(timeout=40.0) as client:
                resp = client.post(
                    f"{base_url}/api/generate",
                    json={
                        "model": self.model_name,
                        "prompt": flat_prompt,
                        "stream": False,
                        "options": {"temperature": self.temperature},
                    },
                )
                if resp.status_code == 200:
                    out = resp.json().get("response", "").strip()
                    return out if out else None
        except Exception:
            pass
        return None

    def _generate(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Execute LLM generation across Cloud -> Ollama -> Grounded Deterministic Engine."""
        chat_dicts = _messages_to_openai_dicts(messages)

        # Tier 1: Cloud LLM (Groq / Grok / OpenAI)
        text = self._call_cloud_api(chat_dicts)
        provider_used = "cloud-llm"

        # Tier 2: Local Ollama LLM
        if not text:
            text = self._call_ollama_api(chat_dicts)
            provider_used = "ollama"

        # Tier 3: Grounded deterministic fallback
        if not text and self.allow_fallback:
            from app.services.rag_engine import rag_engine

            q_text = self.fallback_question
            if not q_text:
                # Extract last HumanMessage text
                for m in reversed(messages):
                    if isinstance(m, HumanMessage):
                        q_text = str(m.content)
                        break
            text = rag_engine._extractive_fallback_answer(
                question=q_text or "",
                retrieved_chunks=self.fallback_chunks,
                max_sentences=self.fallback_max_sentences,
                critique_reason=self.fallback_critique,
            )
            provider_used = "grounded-extractive-fallback"

        if not text:
            text = ""

        ai_msg = AIMessage(
            content=text,
            response_metadata={"provider": provider_used, "model": self.model_name},
        )
        return ChatResult(generations=[ChatGeneration(message=ai_msg)])
