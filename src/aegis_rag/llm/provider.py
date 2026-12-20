"""Pluggable async LLM providers: deterministic offline grounded mode & OpenAI-compatible HTTP client."""

from __future__ import annotations

import re
from typing import Protocol

import httpx

from aegis_rag.models import RetrievedChunk
from aegis_rag.retrieval.tokenizer import tokenize

_SENTENCE_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")


class LLMProvider(Protocol):
    """Protocol for generation backends."""

    async def generate_direct(self, query: str) -> str: ...

    async def generate_grounded(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        strict_mode: bool = False,
    ) -> str: ...

    async def rewrite_query(self, query: str, attempt: int) -> str: ...


class OfflineGroundedLLM:
    """Deterministic extractive-synthesis LLM for zero-key local development, testing, and CI.

    Selects the highest-evidence sentences from graded chunks and attaches strict `[chunk_id]`
    citations so every claim is verifiable by the hallucination guardrail.
    """

    async def generate_direct(self, query: str) -> str:
        q_lower = query.lower().strip()
        if any(g in q_lower for g in ("hello", "hi", "hey", "你好", "您好")):
            return (
                "Hello! I am AegisRAG, an enterprise Agentic RAG assistant. "
                "Ask me about cloud architecture, incident runbooks, security policies, "
                "API rate limits, SLA downtime budgets, or live incident tickets."
            )
        return (
            "I am AegisRAG (Enterprise Agentic RAG Engine). For knowledge-base questions, "
            "I run hybrid BM25 + dense retrieval with reranking, citation verification, and "
            "calibrated abstention. How can I assist you today?"
        )

    async def generate_grounded(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        strict_mode: bool = False,
    ) -> str:
        if not chunks:
            return "Insufficient evidence in the indexed knowledge base to answer this question."

        q_tokens = set(tokenize(query))
        scored_sentences: list[tuple[float, str, str]] = []

        for item in chunks:
            body_lines = item.chunk.content.splitlines()
            # Drop the synthetic `[Heading > Path]` prefix line when extracting prose sentences.
            if body_lines and body_lines[0].startswith("[") and body_lines[0].endswith("]"):
                raw_body = "\n".join(body_lines[1:])
            else:
                raw_body = item.chunk.content

            for sent in _SENTENCE_RE.split(raw_body):
                cleaned = sent.strip().lstrip("-* ").strip()
                if len(cleaned) < 12:
                    continue
                s_tokens = set(tokenize(cleaned))
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens) / max(len(q_tokens), 1)
                # Combine sentence lexical match with upstream chunk rerank score.
                score = 0.65 * overlap + 0.35 * min(1.0, item.score)
                scored_sentences.append((score, cleaned, item.chunk.chunk_id))

        if not scored_sentences:
            top = chunks[0]
            snippet = top.chunk.content.replace("\n", " ")[:240].strip()
            return f"{snippet} [{top.chunk.chunk_id}]"

        scored_sentences.sort(key=lambda t: t[0], reverse=True)
        max_sentences = 2 if strict_mode else 4
        selected: list[str] = []
        seen_text: set[str] = set()

        for _, sentence, chunk_id in scored_sentences:
            key = sentence.lower()
            if key in seen_text:
                continue
            seen_text.add(key)
            if not sentence.endswith((".", "!", "?", "。", "！", "？")):
                sentence = f"{sentence}."
            selected.append(f"{sentence} [{chunk_id}]")
            if len(selected) >= max_sentences:
                break

        return " ".join(selected)

    async def rewrite_query(self, query: str, attempt: int) -> str:
        expansions = {
            "rpo": "recovery point objective failover replication",
            "rto": "recovery time objective failover switchover",
            "sla": "service level agreement uptime availability downtime credit",
            "jwt": "json web token authentication oidc rotation",
            "kms": "key management service aes-256 encryption rotation",
            "429": "rate limit token bucket burst throttle retry-after",
            "p0": "severity critical outage incident war room escalation",
            "rag": "retrieval hybrid bm25 rerank hallucination evaluation",
        }
        q_lower = query.lower()
        extras: list[str] = []
        for abbr, expanded in expansions.items():
            if abbr in q_lower:
                extras.append(expanded)
        if extras:
            return f"{query} {' '.join(extras)}"
        if attempt == 1:
            return f"{query} policy architecture specification procedure"
        return f"{query} enterprise guideline troubleshooting limit"


class OpenAICompatibleLLM:
    """Async OpenAI-compatible Chat Completions client (OpenAI, DeepSeek, Qwen, vLLM, SiliconFlow)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4o-mini",
        timeout: float = 30.0,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout
        self._fallback = OfflineGroundedLLM()

    async def _chat(self, system_prompt: str, user_prompt: str, temperature: float = 0.1) -> str:
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "temperature": temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            resp.raise_for_status()
            return str(resp.json()["choices"][0]["message"]["content"]).strip()

    async def generate_direct(self, query: str) -> str:
        return await self._chat(
            "You are AegisRAG, a concise and helpful enterprise AI assistant.",
            query,
            temperature=0.3,
        )

    async def generate_grounded(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        strict_mode: bool = False,
    ) -> str:
        context_blocks = [
            f"CHUNK [{item.chunk.chunk_id}] ({item.chunk.heading_path}):\n{item.chunk.content}"
            for item in chunks
        ]
        strict_rule = (
            "STRICT MODE: Only restate facts explicitly verbatim in the chunks. "
            "Every single sentence MUST end with a valid [chunk_id] citation."
            if strict_mode
            else "Cite supporting chunks inline using [chunk_id] format."
        )
        system_prompt = (
            "You are AegisRAG, an enterprise knowledge assistant. "
            "Answer ONLY using the provided evidence chunks. Never invent facts or citations. "
            f"{strict_rule} If the evidence does not answer the question, state that clearly."
        )
        user_prompt = f"Question: {query}\n\nEvidence:\n\n" + "\n\n---\n\n".join(context_blocks)
        return await self._chat(system_prompt, user_prompt, temperature=0.0 if strict_mode else 0.1)

    async def rewrite_query(self, query: str, attempt: int) -> str:
        try:
            return await self._chat(
                "Rewrite the user search query to maximize recall against enterprise technical docs. "
                "Expand acronyms and include key technical synonyms. Return ONLY the rewritten query.",
                f"Original query (retry {attempt}): {query}",
                temperature=0.2,
            )
        except Exception:
            return await self._fallback.rewrite_query(query, attempt)
