"""Heading-aware Markdown/text chunker with content-hash deduplication."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

from aegis_rag.models import Chunk, Document

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])\s+|\n{2,}")


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.strip().encode("utf-8")).hexdigest()[:16]


class HeadingAwareChunker:
    """Splits documents along Markdown heading boundaries while preserving section trails.

    Each emitted chunk keeps:
    - `heading_path`: breadcrumb of ancestor headings (e.g. `Security > Encryption > KMS`)
    - `content_hash`: deterministic SHA-256 prefix for idempotent deduplication
    - `chunk_id`: `<doc_id>#<chunk_index>` for verifiable citation references
    """

    def __init__(self, chunk_size: int = 450, chunk_overlap: int = 80) -> None:
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(self, doc: Document) -> list[Chunk]:
        """Split a single Document into deduplicated, heading-aware Chunks."""
        sections = self._extract_sections(doc.content, doc.title)
        chunks: list[Chunk] = []
        seen_hashes: set[str] = set()
        chunk_idx = 0

        for heading_path, body in sections:
            cleaned = body.strip()
            if not cleaned:
                continue

            windows = self._split_section_text(cleaned)
            for window in windows:
                enriched = f"[{heading_path}]\n{window}" if heading_path else window
                content_hash = _sha256_text(f"{doc.tenant_id}:{doc.doc_id}:{enriched}")
                if content_hash in seen_hashes:
                    continue
                seen_hashes.add(content_hash)

                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#{chunk_idx}",
                        doc_id=doc.doc_id,
                        title=doc.title,
                        heading_path=heading_path,
                        content=enriched,
                        content_hash=content_hash,
                        tenant_id=doc.tenant_id,
                        chunk_index=chunk_idx,
                        metadata={**doc.metadata, "source": doc.source},
                    )
                )
                chunk_idx += 1

        return chunks

    def _extract_sections(self, content: str, fallback_title: str) -> list[tuple[str, str]]:
        """Parse Markdown into `(heading_path, section_body)` pairs."""
        lines = content.splitlines()
        heading_stack: list[tuple[int, str]] = []
        sections: list[tuple[str, str]] = []
        buffer: list[str] = []

        def flush() -> None:
            if not buffer:
                return
            path = " > ".join(title for _, title in heading_stack) or fallback_title
            sections.append((path, "\n".join(buffer)))
            buffer.clear()

        for line in lines:
            match = _HEADING_RE.match(line)
            if match:
                flush()
                level = len(match.group(1))
                title = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
            else:
                buffer.append(line)

        flush()
        return sections

    def _split_section_text(self, text: str) -> list[str]:
        """Split a section into overlapping character windows respecting sentence boundaries."""
        if len(text) <= self.chunk_size:
            return [text]

        units = [u.strip() for u in _SENTENCE_SPLIT_RE.split(text) if u.strip()]
        if not units:
            return [text]

        windows: list[str] = []
        current: list[str] = []
        current_len = 0

        for unit in units:
            # Handle a single oversized unit by hard-slicing with overlap.
            if len(unit) > self.chunk_size:
                if current:
                    windows.append(" ".join(current))
                    current = []
                    current_len = 0
                step = max(1, self.chunk_size - self.chunk_overlap)
                for start in range(0, len(unit), step):
                    piece = unit[start : start + self.chunk_size].strip()
                    if piece:
                        windows.append(piece)
                continue

            projected = current_len + len(unit) + (1 if current else 0)
            if projected > self.chunk_size and current:
                windows.append(" ".join(current))
                # Carry trailing units within overlap budget.
                overlap_buf: list[str] = []
                overlap_len = 0
                for prev_unit in reversed(current):
                    if overlap_len + len(prev_unit) + (1 if overlap_buf else 0) <= self.chunk_overlap:
                        overlap_buf.insert(0, prev_unit)
                        overlap_len += len(prev_unit) + (1 if len(overlap_buf) > 1 else 0)
                    else:
                        break
                current = overlap_buf
                current_len = sum(len(u) for u in current) + max(0, len(current) - 1)

            current.append(unit)
            current_len += len(unit) + (1 if len(current) > 1 else 0)

        if current:
            windows.append(" ".join(current))

        return windows


def load_markdown_directory(
    directory: Path,
    tenant_id: str = "default",
) -> list[Document]:
    """Load all `.md` and `.txt` files from a directory into Document objects."""
    if not directory.exists():
        raise FileNotFoundError(f"Knowledge base directory not found: {directory}")

    docs: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        raw = path.read_text(encoding="utf-8")
        first_heading = ""
        for line in raw.splitlines():
            m = _HEADING_RE.match(line)
            if m:
                first_heading = m.group(2).strip()
                break
        doc_id = path.stem
        title = first_heading or doc_id.replace("_", " ").replace("-", " ").title()
        docs.append(
            Document(
                doc_id=doc_id,
                title=title,
                content=raw,
                source=str(path.as_posix()),
                tenant_id=tenant_id,
                metadata={"category": path.stem.split("_")[0]},
            )
        )
    return docs
