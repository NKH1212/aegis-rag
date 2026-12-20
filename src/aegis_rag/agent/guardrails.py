"""Pre-generation Retrieval Grader (CRAG) and Post-generation Hallucination & Citation Guardrail."""

from __future__ import annotations

import re

from aegis_rag.models import CitationCheck, RetrievedChunk
from aegis_rag.retrieval.tokenizer import tokenize

_CITATION_RE = re.compile(r"\[([a-zA-Z0-9_.\-]+#\d+)\]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n+")


class RetrievalGrader:
    """Evaluates whether retrieved chunks actually contain evidence relevant to the query.

    Used inside the Corrective RAG (CRAG) loop to prune low-signal noise chunks and trigger
    query rewriting or calibrated abstention when evidence is missing.
    """

    def __init__(self, relevance_threshold: float = 0.22) -> None:
        self.relevance_threshold = relevance_threshold

    def grade(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Score each chunk and split into `(relevant_chunks, all_graded_chunks)`."""
        q_tokens = set(tokenize(query))
        if not q_tokens or not chunks:
            return [], chunks

        graded: list[RetrievedChunk] = []
        relevant: list[RetrievedChunk] = []

        for item in chunks:
            c_tokens = set(tokenize(f"{item.chunk.title} {item.chunk.heading_path} {item.chunk.content}"))
            overlap = len(q_tokens & c_tokens) / len(q_tokens)
            # Normalize upstream score safely into [0, 1]
            norm_retrieval = min(1.0, item.score) if item.score <= 1.0 else min(1.0, item.score / 10.0)
            grade_score = round(0.75 * overlap + 0.25 * norm_retrieval, 4)
            min_overlap = 0.25 if len(q_tokens) >= 3 else 0.5
            is_rel = grade_score >= self.relevance_threshold and overlap >= min_overlap

            updated = item.model_copy(
                update={"relevance_grade": grade_score, "is_relevant": is_rel}
            )
            graded.append(updated)
            if is_rel:
                relevant.append(updated)

        return relevant, graded


class HallucinationGuardrail:
    """Post-generation citation integrity and claim-level faithfulness verifier.

    Checks two production failure modes:
    1. **Fabricated Citations**: every `[chunk_id]` in the generated answer MUST exist in the
       provided retrieved chunks.
    2. **Unsupported Claims (Hallucinations)**: computes sentence-level lexical grounding of
       every claim against the evidence context.
    """

    def __init__(self, faithfulness_threshold: float = 0.45) -> None:
        self.faithfulness_threshold = faithfulness_threshold

    def verify(
        self,
        answer: str,
        chunks: list[RetrievedChunk],
    ) -> CitationCheck:
        """Audit generated answer for citation validity and factual grounding."""
        valid_pool = {item.chunk.chunk_id: item.chunk.content for item in chunks}
        cited_ids = list(dict.fromkeys(_CITATION_RE.findall(answer)))
        valid_cited = [cid for cid in cited_ids if cid in valid_pool]
        invalid_cited = [cid for cid in cited_ids if cid not in valid_pool]

        evidence_tokens: set[str] = set()
        for text in valid_pool.values():
            evidence_tokens.update(tokenize(text))

        sentences = [
            s.strip()
            for s in _SENTENCE_SPLIT_RE.split(answer)
            if len(s.strip()) >= 8
        ]
        if not sentences:
            return CitationCheck(
                cited_ids=cited_ids,
                valid_cited_ids=valid_cited,
                invalid_cited_ids=invalid_cited,
                faithfulness_score=0.0,
                passed=False,
                unsupported_claims=["Empty answer"],
            )

        sentence_scores: list[float] = []
        unsupported: list[str] = []

        for sent in sentences:
            cleaned = _CITATION_RE.sub("", sent).strip()
            sent_tokens = set(tokenize(cleaned))
            if not sent_tokens:
                continue

            # If the sentence cites specific valid chunks, verify against those chunks first.
            sent_cites = [c for c in _CITATION_RE.findall(sent) if c in valid_pool]
            if sent_cites:
                local_tokens: set[str] = set()
                for cid in sent_cites:
                    local_tokens.update(tokenize(valid_pool[cid]))
                support_ratio = len(sent_tokens & local_tokens) / len(sent_tokens)
            else:
                support_ratio = len(sent_tokens & evidence_tokens) / len(sent_tokens)

            sentence_scores.append(support_ratio)
            if support_ratio < self.faithfulness_threshold:
                unsupported.append(cleaned)

        faithfulness = (
            round(sum(sentence_scores) / len(sentence_scores), 4)
            if sentence_scores
            else 0.0
        )
        passed = (
            len(invalid_cited) == 0
            and len(valid_cited) > 0
            and faithfulness >= self.faithfulness_threshold
        )

        return CitationCheck(
            cited_ids=cited_ids,
            valid_cited_ids=valid_cited,
            invalid_cited_ids=invalid_cited,
            faithfulness_score=faithfulness,
            passed=passed,
            unsupported_claims=unsupported,
        )

    @staticmethod
    def strip_invalid_citations(answer: str, invalid_ids: list[str]) -> str:
        """Remove fabricated chunk IDs from an answer before returning to the user."""
        cleaned = answer
        for bad_id in invalid_ids:
            cleaned = cleaned.replace(f"[{bad_id}]", "")
        return re.sub(r"\s{2,}", " ", cleaned).strip()
